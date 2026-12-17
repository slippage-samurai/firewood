// See the file LICENSE.md for licensing terms.

//! A physical area holds a sorted cut of the Ethereum trie. Logical paths and
//! hashes are unchanged. Only the references crossing the cut need addresses.
#![expect(
    clippy::disallowed_methods,
    reason = "copies use fixed-width slices matching the integer or header, nibble pairs have constant width two"
)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "header validation bounds the directory, rows and nibble depths before indexing"
)]

use std::io;
use std::io::Read;

use crate::AreaIndex;
use crate::BranchNode;
use crate::Child;
use crate::Children;
use crate::EthHash;
use crate::FileIoError;
use crate::HashMode;
use crate::HashType;
use crate::LeafNode;
use crate::LinearAddress;
use crate::MaybePersistedNode;
use crate::Node;
use crate::Path;
use crate::PathComponent;
use crate::SharedNode;
use crate::eth_encoding::nibbles_to_eth_compact;
use crate::hash_node;
use crate::rlp::EMPTY_TRIE_ROOT;
use crate::rlp::RlpItem;
use crate::rlp::RlpList;
use crate::rlp::encode_list;
use crate::rlp::replace_list_field;

pub(crate) const LIMIT: usize = 16 * 1024;
pub(crate) const LIVE_LIMIT: usize = 4096;

// Keep the snapshot cut until an update visits it. Live writes hash every
// row of a dirty pack. Account edits also pay for each contract's storage
// root, so split account branches earlier. All readers accept both sizes.
const fn write_limit(end: usize) -> usize {
    if cfg!(feature = "dense-snapshots") {
        LIMIT
    } else if end == 64 {
        1024
    } else {
        LIVE_LIMIT
    }
}
const HEADER: usize = 6;
const STORAGE: u16 = 0x8000;

/// Result of one physical read during an exact lookup.
#[derive(Debug)]
pub enum Lookup {
    /// An ordinary trie node.
    Node(SharedNode),
    /// Continue at an on-disk child after consuming the prefix and edge.
    Address(LinearAddress, usize),
    /// A packed account points to its storage child. Skip this many nibbles.
    Next(MaybePersistedNode, usize),
    /// A complete hit or miss.
    Value(Option<Box<[u8]>>),
}

pub(crate) fn skip_hash(data: &[u8]) -> io::Result<&[u8]> {
    let (&length, rest) = data.split_first().ok_or_else(invalid)?;
    let len = match length {
        0 => 32,
        1..=31 => usize::from(length),
        _ => return Err(invalid()),
    };
    rest.get(len..).ok_or_else(invalid)
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid Firewood pack")
}
pub(crate) fn error(e: io::Error) -> FileIoError {
    FileIoError::from_generic_no_file(e, "packed subtree")
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Pack {
    pub(crate) bytes: Box<[u8]>,
    // Unflushed storage roots remain live across proposals. Never publish
    // their assigned addresses to readers before the write completes.
    pub(crate) links: Vec<(usize, MaybePersistedNode)>,
}

struct Plan<'a> {
    end: usize,
    stride: usize,
    size: usize,
    rows: usize,
    leaves: Vec<&'a LeafNode>,
}

impl<'a> Plan<'a> {
    fn visit(&mut self, node: &'a mut Node, depth: usize) -> Option<()> {
        let here = depth + node.partial_path().len();
        if here == self.end {
            let value = node.value()?;
            self.size += self.stride + value.len();
            // Most storage roots are already canonical. Normalize a changed
            // leaf once for both serialization and its Ethereum preimage.
            let update = if here == 64
                && !RlpList::parse(value)
                    .and_then(|r| r.nth_bytes(2))
                    .is_ok_and(|field| field == EMPTY_TRIE_ROOT)
            {
                replace_list_field(value, 2, &EMPTY_TRIE_ROOT).ok()
            } else {
                None
            };
            if let Some(new_value) = &update {
                self.size += new_value.len().saturating_sub(value.len());
            }
            match node {
                Node::Branch(b) => {
                    if here != 64 || b.children.count() == 0 {
                        return None;
                    }
                    self.size += 2 + 41 * b.children.count();
                }
                Node::Leaf(leaf) => {
                    if let Some(new_value) = update {
                        leaf.value = new_value;
                    }
                    self.leaves.push(leaf);
                }
            }
            self.rows += 1;
            return (self.size <= write_limit(self.end)).then_some(());
        }
        let Node::Branch(b) = node else { return None };
        if here > self.end || b.value.is_some() || b.children.count() < 2 {
            return None;
        }
        for (_, edge) in &mut b.children {
            let Some(child) = edge else { continue };
            // A clean reference belongs to another area. Never absorb it
            // without retiring that area in the revision's deleted list.
            let Child::Node(n) = child else { return None };
            crate::ensure_stack(|| self.visit(n, here + 1))?;
        }
        Some(())
    }

    fn hashes(&self) -> std::vec::IntoIter<HashType> {
        let preimages: Vec<_> = self
            .leaves
            .iter()
            .map(|n| {
                let compact = nibbles_to_eth_compact(n.partial_path.as_components(), true);
                encode_list(&[RlpItem::Bytes(&compact), RlpItem::Bytes(&n.value)])
            })
            .collect();
        let long: Vec<_> = preimages
            .iter()
            .map(AsRef::as_ref)
            .filter(|p: &&[u8]| p.len() >= 32)
            .collect();
        let mut digests = vec![[0u8; 32]; long.len()];
        crate::pack_hash::batch(&long, &mut digests);
        let mut iter = digests.into_iter();
        preimages
            .iter()
            .map(|p| {
                if p.len() < 32 {
                    HashType::Rlp(smallvec::SmallVec::from_slice(p))
                } else {
                    HashType::from(iter.next().expect("one digest per long preimage"))
                }
            })
            .collect::<Vec<_>>()
            .into_iter()
    }
}

pub(crate) struct Builder {
    pub(crate) end: usize,
    suffix: usize,
    directory: usize,
    bytes: Vec<u8>,
    links: Vec<(usize, MaybePersistedNode)>,
    hashes: std::vec::IntoIter<HashType>,
}

impl Builder {
    pub(crate) fn plan(node: &mut Node, depth: usize) -> Option<Self> {
        if depth == 0 || depth >= 128 || depth == 64 || !matches!(node, Node::Branch(_)) {
            return None;
        }
        let end = if depth < 64 { 64 } else { 128 };
        if depth + node.partial_path().len() >= end {
            return None;
        }
        let suffix = end - depth;
        let stride = suffix.div_ceil(2) + 2;
        let mut plan = Plan {
            end,
            stride,
            size: HEADER,
            rows: 0,
            leaves: Vec::new(),
        };
        plan.visit(node, depth)?;
        if plan.rows < 2 {
            return None;
        }
        let mut bytes = Vec::with_capacity(plan.size);
        bytes.resize(HEADER + stride * plan.rows, 0);
        bytes[1] = u8::try_from(depth).ok()?;
        bytes[4..6].copy_from_slice(&u16::try_from(plan.rows).ok()?.to_le_bytes());
        Some(Self {
            end,
            suffix,
            directory: HEADER,
            bytes,
            links: Vec::new(),
            hashes: plan.hashes(),
        })
    }
    pub(crate) fn leaf_hash(&mut self) -> HashType {
        self.hashes.next().expect("same DFS as plan")
    }
    pub(crate) fn push(&mut self, node: &Node, prefix: &Path) -> io::Result<()> {
        let partial = node.partial_path();
        let start = (prefix.len() + partial.len())
            .checked_sub(self.suffix)
            .ok_or_else(invalid)?;
        let mut key = prefix[start..].iter().chain(partial.iter());
        while let Some(&high) = key.next() {
            self.bytes[self.directory] = (high << 4) | key.next().copied().unwrap_or_default();
            self.directory += 1;
        }
        let mut flags = 0;
        if let Node::Branch(b) = node {
            flags = STORAGE;
            let mask = b
                .children
                .iter_present()
                .fold(0u16, |mask, (n, _)| mask | (1 << n.as_u8()));
            self.bytes.extend_from_slice(&mask.to_le_bytes());
            for (_, child) in b.children.iter_present() {
                let addr = match child {
                    Child::AddressWithHash(a, _) => a.get(),
                    Child::MaybePersisted(n, _) => {
                        if let Some(a) = n.persisted_address() {
                            a.get()
                        } else {
                            self.links.push((self.bytes.len(), n.clone()));
                            0
                        }
                    }
                    Child::Node(_) => return Err(invalid()),
                };
                self.bytes.extend_from_slice(&addr.to_le_bytes());
                EthHash::write_child_hash(child.hash().ok_or_else(invalid)?, &mut self.bytes)?;
            }
        }
        self.bytes
            .extend_from_slice(node.value().ok_or_else(invalid)?);
        let offset = u16::try_from(self.bytes.len()).map_err(|_| invalid())? | flags;
        self.bytes[self.directory..self.directory + 2].copy_from_slice(&offset.to_le_bytes());
        self.directory += 2;
        Ok(())
    }
    pub(crate) fn finish(mut self) -> io::Result<Pack> {
        let len = u16::try_from(self.bytes.len()).map_err(|_| invalid())?;
        self.bytes[0] = AreaIndex::for_pack(u64::from(len))?.get();
        self.bytes[2..4].copy_from_slice(&len.to_le_bytes());
        Ok(Pack {
            bytes: self.bytes.into_boxed_slice(),
            links: self.links,
        })
    }
}

impl Pack {
    pub(crate) fn read(index: AreaIndex, reader: &mut impl Read) -> io::Result<Self> {
        let mut header = [index.get(); HEADER];
        reader.read_exact(&mut header[1..])?;
        let len = length(&header, index)?;
        let mut bytes = vec![0; len];
        bytes[..HEADER].copy_from_slice(&header);
        reader.read_exact(&mut bytes[HEADER..])?;
        Ok(Self {
            bytes: bytes.into_boxed_slice(),
            links: Vec::new(),
        })
    }

    pub(crate) fn lookup(&self, key: &[u8]) -> io::Result<Lookup> {
        View::new(&self.bytes, &self.links)?.lookup(key)
    }
    pub(crate) fn expand(&self, mutable: bool) -> io::Result<Node> {
        let view = View::new(&self.bytes, &self.links)?;
        let mut keys = Vec::with_capacity(view.count);
        for i in 0..view.count {
            let packed = view.key(i);
            if (i > 0 && view.key(i - 1) >= packed)
                || (view.suffix % 2 == 1 && packed.last().is_some_and(|b| b & 15 != 0))
            {
                return Err(invalid());
            }
            let mut key = Path::new();
            key.0.extend(
                packed
                    .iter()
                    .flat_map(|b| [b >> 4, b & 15])
                    .take(view.suffix),
            );
            keys.push(key);
        }
        view.tree(&keys, 0, 0, mutable)
    }
    pub(crate) fn serialize<'a>(&self, bump: &'a bumpalo::Bump) -> io::Result<&'a [u8]> {
        let bytes = bump.alloc_slice_copy(&self.bytes);
        for (offset, child) in &self.links {
            let addr = child.as_linear_address().ok_or_else(invalid)?;
            bytes[*offset..*offset + 8].copy_from_slice(&addr.get().to_le_bytes());
        }
        Ok(bytes)
    }
}

fn length(bytes: &[u8], index: AreaIndex) -> io::Result<usize> {
    let used = usize::from(u16::from_le_bytes([bytes[2], bytes[3]]));
    if !index.is_pack() || !(HEADER..=LIMIT).contains(&used) || used as u64 > index.size() {
        return Err(invalid());
    }
    Ok(used)
}

struct View<'a> {
    bytes: &'a [u8],
    links: &'a [(usize, MaybePersistedNode)],
    depth: usize,
    suffix: usize,
    stride: usize,
    count: usize,
}

pub(crate) fn lookup(bytes: &[u8], key: &[u8]) -> io::Result<Lookup> {
    View::new(bytes, &[])?.lookup(key)
}
type Row<'a> = (&'a [u8], Option<Children<Option<Child>>>);

impl<'a> View<'a> {
    fn new(bytes: &'a [u8], links: &'a [(usize, MaybePersistedNode)]) -> io::Result<Self> {
        if bytes.len() < HEADER {
            return Err(invalid());
        }
        let len = length(bytes, AreaIndex::try_from(bytes[0])?)?;
        let bytes = bytes.get(..len).ok_or_else(invalid)?;
        let depth = usize::from(bytes[1]);
        if depth == 0 || depth >= 128 || depth == 64 {
            return Err(invalid());
        }
        let suffix = if depth < 64 { 64 - depth } else { 128 - depth };
        let stride = suffix.div_ceil(2) + 2;
        let count = usize::from(u16::from_le_bytes([bytes[4], bytes[5]]));
        if count < 2 || HEADER + stride * count > len {
            return Err(invalid());
        }
        let view = Self {
            bytes,
            links,
            depth,
            suffix,
            stride,
            count,
        };
        if usize::from(view.offset(count - 1) & !STORAGE) != len {
            return Err(invalid());
        }
        Ok(view)
    }
    fn key(&self, i: usize) -> &[u8] {
        let p = HEADER + i * self.stride;
        &self.bytes[p..p + self.stride - 2]
    }
    const fn offset(&self, i: usize) -> u16 {
        let p = HEADER + (i + 1) * self.stride;
        u16::from_le_bytes([self.bytes[p - 2], self.bytes[p - 1]])
    }
    fn payload(&self, i: usize) -> io::Result<(&'a [u8], u16, usize)> {
        let base = HEADER + self.count * self.stride;
        let start = if i == 0 {
            base
        } else {
            usize::from(self.offset(i - 1) & !STORAGE)
        };
        let offset = self.offset(i);
        let end = usize::from(offset & !STORAGE);
        if start < base {
            return Err(invalid());
        }
        let data = self.bytes.get(start..end).ok_or_else(invalid)?;
        if offset & STORAGE == 0 {
            return Ok((data, 0, end));
        }
        if self.depth > 64 {
            return Err(invalid());
        }
        let (bits, data) = data.split_first_chunk::<2>().ok_or_else(invalid)?;
        let mask = u16::from_le_bytes(*bits);
        if mask == 0 {
            return Err(invalid());
        }
        Ok((data, mask, end))
    }

    fn row(&self, i: usize) -> io::Result<Row<'a>> {
        let (mut data, mask, end) = self.payload(i)?;
        if mask == 0 {
            return Ok((data, None));
        }
        let mut children = Children::new();
        for n in PathComponent::ALL {
            if mask & (1 << n.as_u8()) == 0 {
                continue;
            }
            let pos = end - data.len();
            let mut addr = [0; 8];
            data.read_exact(&mut addr)?;
            let hash = EthHash::read_child_hash(&mut data)?;
            children[n] = Some(
                if let Some(a) = LinearAddress::new(u64::from_le_bytes(addr)) {
                    Child::AddressWithHash(a, hash)
                } else {
                    let idx = self
                        .links
                        .binary_search_by_key(&pos, |(p, _)| *p)
                        .map_err(|_| invalid())?;
                    Child::MaybePersisted(self.links[idx].1.clone(), hash)
                },
            );
        }
        Ok((data, Some(children)))
    }
    fn lookup(&self, key: &[u8]) -> io::Result<Lookup> {
        let Some((prefix, tail)) = key.split_at_checked(self.suffix) else {
            return Ok(Lookup::Value(None));
        };
        let mut packed = [0u8; 32];
        for (byte, pair) in packed.iter_mut().zip(prefix.chunks(2)) {
            *byte = (pair[0] << 4) | pair.get(1).copied().unwrap_or_default();
        }
        let needle = &packed[..self.stride - 2];
        let (mut lo, mut hi) = (0, self.count);
        while lo < hi {
            let mid = usize::midpoint(lo, hi);
            match self.key(mid).cmp(needle) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    let (mut data, mut mask, end) = self.payload(mid)?;
                    let wanted = tail.first().copied();
                    if let Some(n) = wanted
                        && (n >= 16 || mask & (1 << n) == 0)
                    {
                        break;
                    }
                    while mask != 0 {
                        let pos = end - data.len();
                        let (raw, rest) = data.split_first_chunk::<8>().ok_or_else(invalid)?;
                        data = skip_hash(rest)?;
                        if wanted.is_some_and(|n| u32::from(n) == mask.trailing_zeros()) {
                            if let Some(addr) = LinearAddress::new(u64::from_le_bytes(*raw)) {
                                return Ok(Lookup::Address(addr, self.suffix + 1));
                            }
                            let idx = self
                                .links
                                .binary_search_by_key(&pos, |(p, _)| *p)
                                .map_err(|_| invalid())?;
                            return Ok(Lookup::Next(self.links[idx].1.clone(), self.suffix + 1));
                        }
                        mask &= mask - 1;
                    }
                    if wanted.is_none() {
                        return Ok(Lookup::Value(Some(data.into())));
                    }
                    break;
                }
            }
        }
        Ok(Lookup::Value(None))
    }

    fn tree(&self, keys: &[Path], first: usize, pos: usize, mutable: bool) -> io::Result<Node> {
        let left = &keys[0];
        if keys.len() == 1 {
            let partial_path = Path::from(&left[pos..]);
            let (value, links) = self.row(first)?;
            return Ok(match links {
                None => Node::Leaf(LeafNode {
                    partial_path,
                    value: value.into(),
                }),
                Some(children) => Node::Branch(Box::new(BranchNode {
                    partial_path,
                    children,
                    value: Some(value.into()),
                })),
            });
        }
        let right = &keys[keys.len() - 1];
        let split = pos
            + left[pos..]
                .iter()
                .zip(&right[pos..])
                .take_while(|(a, b)| a == b)
                .count();
        let mut children = Children::new();
        let mut offset = 0;
        for group in keys.chunk_by(|a, b| a[split] == b[split]) {
            let n = PathComponent::try_new(group[0][split]).ok_or_else(invalid)?;
            let child =
                crate::ensure_stack(|| self.tree(group, first + offset, split + 1, mutable))?;
            children[n] = Some(if mutable {
                Child::Node(child)
            } else {
                // Only the length of the prefix contributes to EthHash.
                let prefix = Path::from(&[0; 128][..=self.depth + split]);
                let hash = hash_node::<EthHash>(&child, &prefix);
                Child::MaybePersisted(SharedNode::new(child).into(), hash)
            });
            offset += group.len();
        }
        Ok(Node::Branch(Box::new(BranchNode {
            partial_path: Path::from(&left[pos..split]),
            children,
            value: None,
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(value_len: usize) -> Node {
        let mut children = Children::new();
        for i in [0u8, 15] {
            children[PathComponent::try_new(i).unwrap()] =
                Some(Child::Node(Node::Leaf(LeafNode {
                    partial_path: Path::new(),
                    value: vec![i; value_len].into_boxed_slice(),
                })));
        }
        Node::Branch(Box::new(BranchNode {
            partial_path: Path::new(),
            value: None,
            children,
        }))
    }

    fn encode(node: &Node) -> Pack {
        let mut builder = Builder::plan(&mut node.clone(), 127).unwrap();
        for (n, child) in node.as_branch().unwrap().children.iter_present() {
            let Child::Node(leaf) = child else {
                unreachable!()
            };
            let mut prefix = Path::from([0; 127]);
            prefix.0.push(n.as_u8());
            builder.push(leaf, &prefix).unwrap();
            assert_eq!(builder.leaf_hash(), hash_node::<EthHash>(leaf, &prefix));
        }
        builder.finish().unwrap()
    }

    #[test]
    fn full_pack_splits_and_shrinks() {
        let max = (write_limit(128) - HEADER - 6) / 2;
        let root = pair(max);
        let large = encode(&root);
        assert_eq!(large.bytes.len(), write_limit(128));
        assert_eq!(large.expand(true).unwrap(), root);
        assert!(Builder::plan(&mut pair(max + 1), 127).is_none());
        let small = encode(&pair(2));
        assert!(small.bytes[0] < large.bytes[0]);
        for pack in [small, large] {
            assert!(matches!(pack.lookup(&[15]).unwrap(),Lookup::Value(Some(v)) if v[0]==15));
            assert!(matches!(pack.lookup(&[7]).unwrap(), Lookup::Value(None)));
            assert!(matches!(pack.lookup(&[0, 0]).unwrap(), Lookup::Value(None)));
            let read = Pack::read(
                AreaIndex::try_from(pack.bytes[0]).unwrap(),
                &mut &pack.bytes[1..],
            )
            .unwrap();
            assert_eq!(pack, read);
        }
    }

    #[test]
    fn reject_invalid_directory_and_truncated_payload() {
        let mut pack = encode(&pair(1));
        for cut in 0..pack.bytes.len() {
            assert!(lookup(&pack.bytes[..cut], &[0]).is_err());
        }
        for (idx, byte) in [
            (1, 255),
            (4, 255),
            (6, 0xf0),
            (7, 1),
            (8, 0x80),
            (9, 0xf1),
            (10, 0),
        ] {
            let old = std::mem::replace(&mut pack.bytes[idx], byte);
            assert!(pack.expand(true).is_err(), "accepted invalid byte {idx}");
            pack.bytes[idx] = old;
        }
    }
}
