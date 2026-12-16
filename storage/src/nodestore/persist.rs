// Copyright (C) 2023, Ava Labs, Inc. All rights reserved.
// See the file LICENSE.md for licensing terms.

//! # Persist Module
//!
//! This module handles all persistence operations for the nodestore, including writing
//! headers, nodes, and metadata to storage with support for different I/O backends.
//!
//! ## I/O Backend Support
//!
//! This module contains no conditional compilation of its own. It batches node
//! writes and hands them to [`WritableStorage::write_batch`], and the backend is
//! chosen by whichever implementation of that method is compiled in:
//!
//! - **Standard I/O** — the trait's default `write_batch`, which issues one
//!   positioned write per node.
//! - **io-uring** — an override on
//!   [`FileBacked`](crate::linear::filebacked::FileBacked) that submits the
//!   whole batch to a ring, reducing syscall overhead on high-throughput
//!   workloads.
//!
//! The io-uring override is compiled in only under `cfg(io_uring)`, which
//! requires both the `io-uring` feature and a Linux target. The feature is not
//! enabled by default on any platform.
//!
//! ## Performance Considerations
//!
//! - Nodes are written in batches to minimize I/O overhead
//! - Metrics are collected for flush operation timing
//! - Memory-efficient serialization with pre-allocated buffers

use std::iter::FusedIterator;
use std::time::Instant;

use bumpalo::Bump;
use firewood_metrics::GaugeExt;
use firewood_metrics::firewood_gauge;
use firewood_metrics::firewood_histogram;

use super::Committed;
use super::NodeStore;
#[cfg(not(test))]
use super::RootReader;
use super::alloc::NodeAllocator;
use super::header::NodeStoreHeader;
use crate::HashMode;
use crate::MaybePersistedNode;
use crate::NodeReader;
#[cfg(test)]
use crate::RootReader;
use crate::WritableStorage;
use crate::linear::FileIoError;

impl NodeStoreHeader {
    /// Persist this header to storage.
    ///
    /// # Errors
    ///
    /// Returns a [`FileIoError`] if the header cannot be written.
    pub fn flush_to<S: WritableStorage>(&self, storage: &S) -> Result<(), FileIoError> {
        let header_bytes = bytemuck::bytes_of(self);
        storage.write(0, header_bytes)?;
        Ok(())
    }
}

/// Iterator that returns unpersisted nodes in depth first order.
///
/// Visit physical children before parents so address fixups stay local.
struct UnPersistedNodeIterator<'a, N> {
    store: &'a N,
    stack: Vec<(MaybePersistedNode, bool)>,
}

impl<N: NodeReader + RootReader> FusedIterator for UnPersistedNodeIterator<'_, N> {}

impl<'a, N: NodeReader + RootReader> UnPersistedNodeIterator<'a, N> {
    fn new(store: &'a N) -> Self {
        Self {
            store,
            stack: store
                .root_as_maybe_persisted_node()
                .into_iter()
                .map(|r| (r, false))
                .collect(),
        }
    }
}

impl<N: NodeReader + RootReader> Iterator for UnPersistedNodeIterator<'_, N> {
    type Item = MaybePersistedNode;
    fn next(&mut self) -> Option<Self::Item> {
        while let Some((node, visited)) = self.stack.pop() {
            if visited {
                return Some(node);
            }
            if node.unpersisted().is_none() {
                continue;
            }
            self.stack.push((node.clone(), true));
            if let Some(pack) = node.packed() {
                self.stack.extend(
                    pack.links
                        .iter()
                        .rev()
                        .filter_map(|(_, c)| c.unpersisted().map(|n| (n.clone(), false))),
                );
            } else if let Some(b) = node
                .as_shared_node(self.store)
                .expect("unpersisted")
                .as_branch()
            {
                for n in crate::PathComponent::ALL.into_iter().rev() {
                    if let Some(c) = &b.children[n]
                        && let Some(n) = c.unpersisted()
                    {
                        self.stack.push((n.clone(), false));
                    }
                }
            }
        }
        None
    }
}

/// Helper function to serialize a node into a bump allocator and allocate storage for it
///
/// # Errors
///
/// Returns a [`FileIoError`] if the node cannot be allocated in storage.
fn serialize_node_to_bump<'a, H: HashMode>(
    bump: &'a bumpalo::Bump,
    shared_node: &crate::SharedNode,
    node_allocator: &mut NodeAllocator<'_, impl WritableStorage>,
) -> Result<(&'a [u8], crate::LinearAddress, usize), FileIoError> {
    let mut bytes = bumpalo::collections::Vec::new_in(bump);
    let area_size_index = shared_node
        .as_bytes::<H, _>(&mut bytes)
        .map_err(|e| node_allocator.io_error(e, 0, Some("allocate_node".to_owned())))?;
    let (persisted_address, _) = node_allocator.allocate_node(bytes.as_slice())?;
    bytes.shrink_to_fit();
    let slice = bytes.into_bump_slice();
    Ok((slice, persisted_address, area_size_index.size() as usize))
}

impl<S: WritableStorage, H: HashMode> NodeStore<Committed, S, H> {
    /// Persist all the nodes of a proposal to storage, updating the header with new allocations.
    ///
    /// # Errors
    ///
    /// Returns a [`FileIoError`] if any node cannot be written to storage.
    #[fastrace::trace(short_name = true)]
    fn flush_nodes(&self, header: &mut NodeStoreHeader) -> Result<(), FileIoError> {
        let flush_start = Instant::now();

        let mut node_allocator = NodeAllocator::new(self.storage.as_ref(), header);
        let mut bump = Bump::with_capacity(super::INITIAL_BUMP_SIZE);

        self.process_unpersisted_nodes(&mut bump, &mut node_allocator, super::INITIAL_BUMP_SIZE)?;

        firewood_histogram!(cheap: FLUSH_DURATION_SECONDS)
            .record(flush_start.elapsed().as_secs_f64());
        firewood_gauge!(DATABASE_SIZE_BYTES).set_integer(header.size());

        Ok(())
    }

    /// Helper function to process unpersisted nodes with batching and overflow detection
    ///
    /// This function iterates through all unpersisted nodes, serializes them into a bump allocator,
    /// and flushes them in batches when the bump allocator is about to overflow.
    ///
    /// # Errors
    ///
    /// Returns a [`FileIoError`] if any node cannot be serialized, allocated, or written to storage.
    fn process_unpersisted_nodes(
        &self,
        bump: &mut bumpalo::Bump,
        node_allocator: &mut NodeAllocator<'_, S>,
        bump_size_limit: usize,
    ) -> Result<(), FileIoError> {
        let mut allocated_objects = Vec::new();
        let mut allocated_len = 0_usize;

        // Process each unpersisted node directly from the iterator
        for node in UnPersistedNodeIterator::new(self) {
            let (slice, persisted_address, idx_size) = if let Some(pack) = node.packed() {
                let bytes = pack.serialize(bump).map_err(crate::pack::error)?;
                let (addr, _) = node_allocator.allocate_node(bytes)?;
                let index =
                    crate::AreaIndex::for_pack(bytes.len() as u64).map_err(crate::pack::error)?;
                (bytes, addr, index.size() as usize)
            } else {
                let shared = node.as_shared_node(self)?;
                serialize_node_to_bump::<H>(bump, &shared, node_allocator)?
            };

            // NOTE(#1488): we need to set the address so that the parent node can
            // reference it when they are serialized within the same batch.
            node.allocate_at(persisted_address);
            allocated_len = allocated_len.saturating_add(idx_size);
            allocated_objects.push((slice, persisted_address, node));

            // we pause if we can't allocate another node of the same size as the last one
            // This isn't a guarantee that we won't exceed bump_size_limit
            // but it's a good enough approximation
            let might_overflow = allocated_len > bump_size_limit.saturating_sub(idx_size);
            if might_overflow {
                // must persist freelist before writing anything
                node_allocator.flush_freelist()?;
                self.write_batch(allocated_objects)?;
                #[expect(
                    clippy::new_instead_of_clear,
                    reason = "false positive: vec was consumed and ends bump borrow"
                )]
                {
                    allocated_objects = Vec::new();
                }
                bump.reset();
                allocated_len = 0;
            }
        }

        if !allocated_objects.is_empty() {
            // Flush the freelist using the node_allocator before the final write
            node_allocator.flush_freelist()?;
            self.write_batch(allocated_objects)?;
        }

        Ok(())
    }

    /// Write a batch of serialized nodes to storage
    ///
    /// # Errors
    ///
    /// Returns a [`FileIoError`] if any node cannot be written to storage.
    fn write_batch(
        &self,
        allocated_objects: Vec<(&[u8], crate::LinearAddress, MaybePersistedNode)>,
    ) -> Result<(), FileIoError> {
        self.storage.write_batch(
            allocated_objects
                .iter()
                .map(|&(data, addr, _)| (addr.get(), data)),
        )?;

        if self.storage.retain_allocated_nodes() {
            return Ok(());
        }
        if H::ALGORITHM.is_ethereum() {
            for (_, addr, node) in allocated_objects {
                node.persist_at(addr);
            }
            return Ok(());
        }
        self.storage
            .write_cached_nodes(allocated_objects.into_iter().map(|(_, _, node)| node))?;

        Ok(())
    }

    /// Persist the entire nodestore to storage.
    ///
    /// This method performs a complete persistence operation by:
    /// 1. Flushing all nodes to storage (updates header with allocations)
    /// 2. Setting the root address in the header
    /// 3. Flushing the header to storage
    ///
    /// # Errors
    ///
    /// Returns a [`FileIoError`] if any of the persistence operations fail.
    #[fastrace::trace(short_name = true)]
    pub fn persist(&self, header: &mut NodeStoreHeader) -> Result<(), FileIoError> {
        // First persist all the nodes
        self.flush_nodes(header)?;

        // Set the root address in the header based on the persisted root
        let root_location = self.kind.root.as_ref().and_then(|child| {
            let (addr, hash) = child.persist_info()?;
            Some((addr, hash.clone().into_triehash()))
        });
        header.set_root_location(root_location);

        // Finally persist the header
        header.flush_to(self.storage.as_ref())?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use firewood_macros::hash_mode;

    use super::*;
    use crate::Child;
    use crate::Children;
    use crate::DeletedNodeTracking;
    use crate::EthHash;
    use crate::HashMode;
    use crate::HashType;
    use crate::ImmutableProposalNodeStore;
    use crate::LinearAddress;
    use crate::MerkleDbHash;
    use crate::NodeStore;
    use crate::NodeStoreHeader;
    use crate::Path;
    use crate::PathComponent;
    use crate::SharedNode;
    use crate::linear::memory::MemStore;
    use crate::node::BranchNode;
    use crate::node::LeafNode;
    use crate::node::Node;
    use crate::nodestore::MutableProposalNodeStore;

    fn into_committed<H: HashMode>(
        ns: ImmutableProposalNodeStore<MemStore, H>,
        header: &mut NodeStoreHeader,
    ) -> NodeStore<Committed, MemStore, H> {
        let ns = ns.as_committed();
        ns.persist(header).unwrap();
        ns
    }

    /// Helper to create a test node store with a specific root
    fn create_test_store_with_root<H: HashMode>(
        root: Node,
    ) -> MutableProposalNodeStore<MemStore, H> {
        let mem_store = MemStore::new(Vec::new()).into();
        let mut store = NodeStore::new_empty_proposal(mem_store, DeletedNodeTracking::Enabled);
        store.root_mut().replace(root);
        store
    }

    /// Helper to create a leaf node
    fn create_leaf(path: &[u8], value: &[u8]) -> Node {
        Node::Leaf(LeafNode {
            partial_path: Path::from(path),
            value: value.to_vec().into_boxed_slice(),
        })
    }

    /// Helper to create a branch node with children
    fn create_branch(
        path: &[u8],
        value: Option<&[u8]>,
        children: Vec<(PathComponent, Node)>,
    ) -> Node {
        let mut branch = BranchNode {
            partial_path: Path::from(path),
            value: value.map(|v| v.to_vec().into_boxed_slice()),
            children: Children::new(),
        };

        for (index, child) in children {
            let shared_child = SharedNode::new(child);
            let maybe_persisted = MaybePersistedNode::from(shared_child);
            let hash = HashType::empty();
            branch.children[index] = Some(Child::MaybePersisted(maybe_persisted, hash));
        }

        Node::Branch(Box::new(branch))
    }

    #[hash_mode]
    #[test]
    fn test_empty_nodestore<H: HashMode>() {
        let mem_store = MemStore::new(Vec::new()).into();
        let store: MutableProposalNodeStore<_, H> =
            NodeStore::new_empty_proposal(mem_store, DeletedNodeTracking::Enabled);
        let mut iter = UnPersistedNodeIterator::new(&store);

        assert!(iter.next().is_none());
    }

    #[hash_mode]
    #[test]
    fn test_single_leaf_node<H: HashMode>() {
        let leaf = create_leaf(&[1, 2, 3], &[4, 5, 6]);
        let store = create_test_store_with_root::<H>(leaf.clone());
        let mut iter =
            UnPersistedNodeIterator::new(&store).map(|node| node.as_shared_node(&store).unwrap());

        // Should return the leaf node
        let node = iter.next().unwrap();
        assert_eq!(*node, leaf);

        // Should be exhausted
        assert!(iter.next().is_none());
    }

    #[hash_mode]
    #[test]
    fn test_branch_with_single_child<H: HashMode>() {
        let leaf = create_leaf(&[7, 8], &[9, 10]);
        let branch = create_branch(
            &[1, 2],
            Some(&[3, 4]),
            vec![(PathComponent::ALL[5], leaf.clone())],
        );
        let store = create_test_store_with_root::<H>(branch.clone());
        let mut iter =
            UnPersistedNodeIterator::new(&store).map(|node| node.as_shared_node(&store).unwrap());

        // Should return child first (depth-first)
        let node = iter.next().unwrap();
        assert_eq!(*node, leaf);

        // Then the branch
        let node = iter.next().unwrap();
        assert_eq!(&*node, &branch);

        assert!(iter.next().is_none());

        // verify iterator is fused
        assert!(iter.next().is_none());
    }

    #[hash_mode]
    #[test]
    fn test_branch_with_multiple_children<H: HashMode>() {
        let leaves = [
            create_leaf(&[1], &[10]),
            create_leaf(&[2], &[20]),
            create_leaf(&[3], &[30]),
        ];
        let branch = create_branch(
            &[0],
            None,
            vec![
                (PathComponent::ALL[1], leaves[0].clone()),
                (PathComponent::ALL[5], leaves[1].clone()),
                (PathComponent::ALL[10], leaves[2].clone()),
            ],
        );
        let store = create_test_store_with_root::<H>(branch.clone());

        // Collect all nodes
        let nodes: Vec<_> = UnPersistedNodeIterator::new(&store)
            .map(|node| node.as_shared_node(&store).unwrap())
            .collect();

        // Should have 4 nodes total (3 leaves + 1 branch)
        assert_eq!(nodes.len(), 4);

        // The branch should be last (depth-first)
        assert_eq!(&*nodes[3], &branch);

        // Children should come first - verify all expected leaf nodes are present
        let children_nodes = &nodes[0..3];
        assert!(children_nodes.iter().any(|n| **n == leaves[0]));
        assert!(children_nodes.iter().any(|n| **n == leaves[1]));
        assert!(children_nodes.iter().any(|n| **n == leaves[2]));
    }

    #[hash_mode]
    #[test]
    fn test_nested_branches<H: HashMode>() {
        let leaves = [
            create_leaf(&[1], &[100]),
            create_leaf(&[2], &[200]),
            create_leaf(&[3], &[255]),
        ];

        // Create a nested structure: root -> branch1 -> leaf[0]
        //                                -> leaf[1]
        //                                -> branch2 -> leaf[2]
        let inner_branch = create_branch(
            &[10],
            Some(&[50]),
            vec![(PathComponent::ALL[0], leaves[2].clone())],
        );

        let mut children = Children::new();
        for (value, (_, slot)) in [
            // unpersisted leaves
            Child::MaybePersisted(
                MaybePersistedNode::from(SharedNode::new(leaves[0].clone())),
                HashType::empty(),
            ),
            Child::MaybePersisted(
                MaybePersistedNode::from(SharedNode::new(leaves[1].clone())),
                HashType::empty(),
            ),
            // unpersisted branch
            Child::MaybePersisted(
                MaybePersistedNode::from(SharedNode::new(inner_branch.clone())),
                HashType::empty(),
            ),
            // persisted branch
            Child::MaybePersisted(
                MaybePersistedNode::from(LinearAddress::new(42).unwrap()),
                HashType::empty(),
            ),
        ]
        .into_iter()
        .zip(children.iter_mut())
        {
            slot.replace(value);
        }

        let root_branch: Node = BranchNode {
            partial_path: Path::new(),
            value: None,
            children,
        }
        .into();

        let store = create_test_store_with_root::<H>(root_branch.clone());

        // Collect all nodes
        let nodes: Vec<_> = UnPersistedNodeIterator::new(&store)
            .map(|node| node.as_shared_node(&store).unwrap())
            .collect();

        // Should have 5 nodes total (3 leaves + 2 branches)
        assert_eq!(nodes.len(), 5);

        // The root branch should be last (depth-first)
        assert_eq!(**nodes.last().unwrap(), root_branch);

        // Find positions of some nodes
        let root_pos = nodes.iter().position(|n| **n == root_branch).unwrap();
        let inner_branch_pos = nodes.iter().position(|n| **n == inner_branch).unwrap();
        let leaf3_pos = nodes.iter().position(|n| **n == leaves[2]).unwrap();

        // Verify depth-first ordering: leaf3 should come before inner_branch,
        // inner_branch should come before root_branch
        assert!(leaf3_pos < inner_branch_pos);
        assert!(inner_branch_pos < root_pos);
    }

    #[hash_mode]
    #[test]
    fn test_into_committed_with_generic_storage<H: HashMode>() {
        // Create a base committed store with MemStore
        let mem_store = MemStore::new(Vec::new());
        let mut header = NodeStoreHeader::new(H::ALGORITHM);
        let base_committed: Arc<NodeStore<Committed, _, H>> = Arc::new(
            NodeStore::new_empty_committed(mem_store.into(), DeletedNodeTracking::Enabled),
        );

        // Create a mutable proposal from the base
        let mut mutable_store = NodeStore::new(&base_committed).unwrap();

        // Add some nodes to the mutable store
        let leaf1 = create_leaf(&[1, 2, 3], b"value1");
        let leaf2 = create_leaf(&[4, 5, 6], b"value2");
        let branch = create_branch(
            &[0],
            Some(b"branch_value"),
            vec![
                (PathComponent::ALL[1], leaf1.clone()),
                (PathComponent::ALL[2], leaf2.clone()),
            ],
        );

        mutable_store.root_mut().replace(branch.clone());

        // Convert to immutable proposal
        let immutable_store: ImmutableProposalNodeStore<_, H> = mutable_store.try_into().unwrap();

        // Commit the immutable store
        let committed_store = into_committed(immutable_store, &mut header);

        // Verify the committed store has the expected values
        let root = committed_store.kind.root.as_ref().unwrap();
        let root_maybe_persisted = root.as_maybe_persisted_node();
        let root_node = root_maybe_persisted
            .as_shared_node(&committed_store)
            .unwrap();
        assert_eq!(*root_node.partial_path(), Path::from(&[0]));
        assert_eq!(root_node.value(), Some(&b"branch_value"[..]));
        assert!(root_node.is_branch());
        let root_branch = root_node.as_branch().unwrap();
        assert_eq!(root_branch.children.count(), 2);

        let child1 = root_branch.children[PathComponent::ALL[1]]
            .as_ref()
            .unwrap();
        let child1_maybe_persisted = child1.as_maybe_persisted_node();
        let child1_node = child1_maybe_persisted
            .as_shared_node(&committed_store)
            .unwrap();
        assert_eq!(*child1_node.partial_path(), Path::from(&[1, 2, 3]));
        assert_eq!(child1_node.value(), Some(&b"value1"[..]));

        let child2 = root_branch.children[PathComponent::ALL[2]]
            .as_ref()
            .unwrap();
        let child2_maybe_persisted = child2.as_maybe_persisted_node();
        let child2_node = child2_maybe_persisted
            .as_shared_node(&committed_store)
            .unwrap();
        assert_eq!(*child2_node.partial_path(), Path::from(&[4, 5, 6]));
        assert_eq!(child2_node.value(), Some(&b"value2"[..]));
    }
}
