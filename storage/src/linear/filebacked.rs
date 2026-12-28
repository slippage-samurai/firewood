// Copyright (C) 2023, Ava Labs, Inc. All rights reserved.
// See the file LICENSE.md for licensing terms.

#![expect(
    clippy::arithmetic_side_effects,
    reason = "Found 5 occurrences after enabling the lint."
)]
#![expect(
    clippy::indexing_slicing,
    reason = "Found 3 occurrences after enabling the lint."
)]
#![expect(
    clippy::missing_errors_doc,
    reason = "Found 1 occurrences after enabling the lint."
)]

mod mapped;
pub use mapped::expect_cold_reads;

use std::fs::File;
use std::fs::OpenOptions;
use std::io::Read;
use std::mem::DropGuard;
use std::num::NonZero;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::OnceLock;

use firewood_metrics::GaugeExt;
use firewood_metrics::firewood_counter;
use firewood_metrics::firewood_gauge;
use firewood_metrics::firewood_histogram;
use lru::LruCache as EntryLruCache;
use lru_mem::LruCache as MemLruCache;
use parking_lot::Mutex;

use self::mapped::Mappings;
use super::FileIoError;
use super::OffsetReader;
use super::ReadableStorage;
use super::WritableStorage;
use crate::CacheReadStrategy;
use crate::CachedNode;
use crate::LinearAddress;
use crate::MaybePersistedNode;
use crate::SharedNode;
use crate::linear::ReadableNodeMode;

/// A [`ReadableStorage`] and [`WritableStorage`] backed by a single on-disk file.
///
/// This is the persistent storage backend for a node store. It owns the open
/// file handle — which can be advisory-locked via [`Self::lock`] to stop another
/// process from opening the same database — along with two in-memory LRU caches
/// that sit in front of it: one for trie nodes and one for free-list links.
///
/// Locking enables scoped reads of mapped node ranges. Header reads, tails
/// beyond the mapped range, and unlocked inspection tools use positioned I/O.
/// Other processes must respect the advisory lock, including on truncation.
#[derive(Debug)]
pub struct FileBacked {
    /// Path of the on-disk database file.
    filename: PathBuf,
    /// In-memory cache of trie nodes keyed by their on-disk [`LinearAddress`].
    ///
    /// This cache is *memory-bounded* (its capacity is a byte budget, not an
    /// entry count) and sits on the hot read path: every node lookup checks it
    /// before falling back to disk. Reads populate it according to
    /// [`Self::cache_read_strategy`]; writes always populate it.
    cache: Mutex<MemLruCache<LinearAddress, CachedNode>>,
    /// In-memory cache of free-list links, mapping a freed node's
    /// [`LinearAddress`] to the address of the next free node in that list
    /// ([`None`] marks the end of the list).
    ///
    /// This cache accelerates node allocation by avoiding a disk read to walk
    /// the free list. A lookup is destructive: a cache hit pops the entry, since
    /// allocating from the free list consumes it.
    ///
    /// The cache is entry-count bounded, with the bound derived from a memory
    /// budget (see [`FREE_LIST_CACHE_ENTRY_SIZE`]). Nothing is preallocated: the
    /// budget is an upper bound that is only reached once that many nodes have
    /// been freed.
    free_list_cache: Mutex<EntryLruCache<LinearAddress, Option<LinearAddress>>>,
    /// Policy controlling which reads get inserted into [`Self::cache`]
    /// (no reads, branch reads only, or all reads). Writes are always cached
    /// regardless of this setting.
    cache_read_strategy: CacheReadStrategy,
    /// `io_uring` proxy used to submit batched writes to the file
    /// (see [`WritableStorage::write_batch`]). The proxy owns only the
    /// `io_uring` instance, not the descriptor — `fd` is passed by `RawFd` into
    /// each `write_batch` call.
    ///
    /// Present only under `cfg(io_uring)`, that is on Linux with the `io-uring`
    /// feature enabled.
    ///
    /// Declared before `fd` so that it is dropped first (struct fields are
    /// dropped in declaration order).
    #[cfg(io_uring)]
    ring: super::io_uring::IoUringProxy,
    /// Mappings must drop before the file lock. Unlocked handles never map.
    mappings: OnceLock<Mappings>,
    lock_init: Mutex<()>,
    /// The open file handle backing this storage, wrapped so that the advisory
    /// lock taken by [`Self::lock`] is released when the handle is dropped.
    fd: UnlockOnDrop,
}

/// Approximate heap cost, in bytes, of a single entry in the free-list cache.
///
/// Each entry is a boxed LRU node holding the key, the value and the two list
/// links, plus a hash-map slot holding a pointer to the key and a pointer to
/// the node.
pub const FREE_LIST_CACHE_ENTRY_SIZE: usize =
    size_of::<LinearAddress>() + size_of::<Option<LinearAddress>>() + 4 * size_of::<usize>();

/// Convert a free-list cache memory budget in kibibytes into the entry count
/// that fits in it, rounded down but never below one entry.
pub(crate) fn freelist_entries_for_kb(memory_limit_kb: NonZero<usize>) -> NonZero<usize> {
    let entries = memory_limit_kb.get().saturating_mul(1024) / FREE_LIST_CACHE_ENTRY_SIZE;
    NonZero::new(entries).unwrap_or(NonZero::<usize>::MIN)
}

impl FileBacked {
    /// Acquire an advisory lock on the underlying file to prevent multiple processes
    /// from accessing it simultaneously
    pub fn lock(&self) -> Result<(), FileIoError> {
        self.locked_mappings().map(|_| ())
    }

    fn locked_mappings(&self) -> Result<&Mappings, FileIoError> {
        if let Some(maps) = self.mappings.get() {
            return Ok(maps);
        }
        let _init = self.lock_init.lock();
        if let Some(maps) = self.mappings.get() {
            return Ok(maps);
        }
        self.fd.try_lock().map_err(|e| {
            let context =
                "unable to obtain advisory lock: database may be opened by another instance"
                    .to_owned();
            // Convert TryLockError to a generic IO error for our FileIoError
            let io_error = std::io::Error::new(std::io::ErrorKind::WouldBlock, e);
            self.file_io_error(io_error, 0, Some(context))
        })?;
        let len = self.size()?;
        Ok(self.mappings.get_or_init(|| Mappings::new(len)))
    }

    /// Create or open a file at a given path
    pub fn new(
        path: PathBuf,
        node_cache_memory_limit: NonZero<usize>,
        freelist_memory_limit_kb: NonZero<usize>,
        truncate: bool,
        create: bool,
        cache_read_strategy: CacheReadStrategy,
    ) -> Result<Self, FileIoError> {
        let fd = OpenOptions::new()
            .read(true)
            .write(true)
            .create(create)
            .open(&path)
            .map_err(|e| FileIoError {
                inner: e,
                filename: Some(path.clone()),
                offset: 0,
                context: Some("file open".to_owned()),
            })?;

        #[cfg(io_uring)]
        let ring = super::io_uring::IoUringProxy::new().map_err(|err| FileIoError {
            inner: err,
            filename: Some(path.clone()),
            offset: 0,
            context: Some("io_uring setup".to_owned()),
        })?;

        let storage = Self {
            cache: Mutex::new(MemLruCache::new(node_cache_memory_limit.get())),
            free_list_cache: Mutex::new(EntryLruCache::new(freelist_entries_for_kb(
                freelist_memory_limit_kb,
            ))),
            cache_read_strategy,
            filename: path,
            #[cfg(io_uring)]
            ring,
            mappings: OnceLock::new(),
            lock_init: Mutex::new(()),
            fd: DropGuard::new(fd, unlock),
        };
        // O_TRUNC would destroy a different handle's live mappings before
        // we even get a chance to acquire its advisory lock.
        if truncate {
            storage.set_len(0)?;
        }
        Ok(storage)
    }

    /// Set the length of this file.
    pub fn set_len(&self, size: u64) -> Result<(), FileIoError> {
        self.locked_mappings()?
            .set_len(&self.fd, size)
            .map_err(|e| self.file_io_error(e, 0, Some("set_len".to_owned())))
    }
}

impl ReadableStorage for FileBacked {
    /// Keep the callback read-only. Writing or resizing this file while the
    /// same thread holds a mapped borrow could wait on its own range guard.
    fn with_mapped_prefix<R>(
        &self,
        addr: LinearAddress,
        len: usize,
        read: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        self.mappings.get()?.read(&self.fd, addr.get(), len, read)
    }

    fn stream_from(&self, addr: u64) -> Result<impl OffsetReader, FileIoError> {
        firewood_counter!(READ_NODE, "from" => "file").increment(1);
        firewood_counter!(IO_READ_COUNT).increment(1);
        Ok(PredictiveReader::new(self, addr))
    }

    fn size(&self) -> Result<u64, FileIoError> {
        Ok(self
            .fd
            .metadata()
            .map_err(|e| self.file_io_error(e, 0, Some("size".to_owned())))?
            .len())
    }

    fn read_cached_node(&self, addr: LinearAddress, mode: ReadableNodeMode) -> Option<SharedNode> {
        // BLOCKING: mutex lock on the node LRU cache. This is in the hot read path; every
        // node lookup acquires this lock. Under concurrent readers the lock becomes a serialization
        // point — all trie traversals contend here. Impact scales with reader concurrency.
        let mut guard = self.cache.lock();
        let cached = guard.get(&addr).map(|cached_node| cached_node.0.clone());
        firewood_counter!(CACHE_NODE, "mode" => mode.as_str(), "type" => if cached.is_some() { "hit" } else { "miss" }).increment(1);
        cached
    }

    fn take_cached_node(&self, addr: LinearAddress) -> Option<SharedNode> {
        let mut guard = self.cache.lock();
        guard.remove_entry(&addr).map(|(_, cached)| cached.0)
    }

    fn free_list_cache(&self, addr: LinearAddress) -> Option<Option<LinearAddress>> {
        // BLOCKING: mutex lock on the free-list LRU cache. Called during node allocation on
        // every proposal/commit. Contends with writes that also update the free-list cache.
        let mut guard = self.free_list_cache.lock();
        let cached = guard.pop(&addr);
        firewood_counter!(CACHE_FREELIST, "type" => if cached.is_some() { "hit" } else { "miss" })
            .increment(1);
        firewood_gauge!(FREELIST_CACHE_SIZE).set_integer(guard.len());
        cached
    }

    fn cache_read_strategy(&self) -> &CacheReadStrategy {
        &self.cache_read_strategy
    }

    fn cache_node(&self, addr: LinearAddress, node: SharedNode) {
        match self.cache_read_strategy {
            CacheReadStrategy::WritesOnly => {
                // we don't cache reads
            }
            CacheReadStrategy::All => {
                // BLOCKING: cache mutex on read path (only when CacheReadStrategy::All is set).
                let mut guard = self.cache.lock();
                CachedNode(node).insert_into_cache(&mut guard, addr);
            }
            CacheReadStrategy::BranchReads => {
                if !node.is_leaf() {
                    // BLOCKING: cache mutex on branch-read path (CacheReadStrategy::BranchReads).
                    let mut guard = self.cache.lock();
                    CachedNode(node).insert_into_cache(&mut guard, addr);
                }
            }
        }
    }

    fn filename(&self) -> Option<PathBuf> {
        Some(self.filename.clone())
    }
}

impl WritableStorage for FileBacked {
    fn write(&self, offset: u64, object: &[u8]) -> Result<usize, FileIoError> {
        // BLOCKING: `write_all_at` is a blocking pwrite(2) syscall. Duration depends on I/O
        // scheduler, storage device latency, and page-cache pressure. On a cold page cache or
        // slow device this can be tens of milliseconds. Called per-node on the non-io-uring path.
        self.locked_mappings()?
            .write(&self.fd, offset, object.len(), || {
                self.fd.write_all_at(object, offset)
            })
            .map(|()| {
                firewood_counter!(IO_WRITE_COUNT).increment(1);
                firewood_counter!(IO_BYTES_WRITTEN).increment(object.len() as u64);
                object.len()
            })
            .map_err(|e| self.file_io_error(e, offset, Some("write".to_owned())))
    }

    /// Overrides the serial [`WritableStorage::write_batch`] default with a
    /// single batched ring submission. Compiled in only under `cfg(io_uring)`;
    /// otherwise the trait default applies.
    #[cfg(io_uring)]
    fn write_batch<'a, I: IntoIterator<Item = (u64, &'a [u8])> + Clone>(
        &self,
        writes: I,
    ) -> Result<usize, FileIoError> {
        use std::os::fd::AsRawFd;
        self.locked_mappings()?
            .write_batch(&self.fd, || {
                self.ring.write_batch(self.fd.as_raw_fd(), writes)
            })
            .map_err(|err| err.into_file_io_error(Some(self.filename.clone())))
    }

    fn write_cached_nodes(
        &self,
        nodes: impl IntoIterator<Item = MaybePersistedNode>,
    ) -> Result<(), FileIoError> {
        // BLOCKING: cache mutex held while inserting every node in the batch. This is the write
        // path after a persist; the lock is held for the entire batch iteration, blocking all
        // concurrent reads that need the cache. Larger batches mean longer hold times.
        let mut guard = self.cache.lock();
        for maybe_persisted_node in nodes {
            // Since we know the node is in Allocated state, we can get both address and shared node
            let (addr, shared_node) = maybe_persisted_node
                .allocated_info()
                .expect("node should be allocated");

            CachedNode(shared_node).insert_into_cache(&mut guard, addr);
            // The node can now be read from the general cache, so we can delete the local copy
            maybe_persisted_node.persist_at(addr);
        }
        Ok(())
    }

    fn invalidate_cached_nodes<'a>(&self, nodes: impl Iterator<Item = &'a MaybePersistedNode>) {
        // BLOCKING: cache mutex held while evicting all invalidated nodes. Same concern as
        // `write_cached_nodes` — blocks concurrent reads for the duration of the loop.
        let mut guard = self.cache.lock();
        for addr in nodes.filter_map(MaybePersistedNode::as_linear_address) {
            guard.remove(&addr);
        }
        // Update cache metrics after removals
        CachedNode::update_cache_metrics(&guard);
    }

    fn add_to_free_list_cache(&self, addr: LinearAddress, next: Option<LinearAddress>) {
        // BLOCKING: free-list cache mutex. Called once per freed node during reap; contends
        // with concurrent readers calling `free_list_cache()`.
        let mut guard = self.free_list_cache.lock();
        guard.put(addr, next);
        firewood_gauge!(FREELIST_CACHE_SIZE).set_integer(guard.len());
    }
}

const PREDICTIVE_READ_BUFFER_SIZE: usize = 1024;

/// A reader that can predictively read from a file, avoiding reading past boundaries, but reading in 1k chunks
struct PredictiveReader<'a> {
    storage: &'a FileBacked,
    buffer: [u8; PREDICTIVE_READ_BUFFER_SIZE],
    offset: u64,
    len: usize,
    pos: usize,
    bytes_read: u64,
    started: std::time::Instant,
}

impl<'a> PredictiveReader<'a> {
    fn new(fb: &'a FileBacked, start: u64) -> Self {
        Self {
            storage: fb,
            buffer: [0u8; PREDICTIVE_READ_BUFFER_SIZE],
            offset: start,
            len: 0,
            pos: 0,
            bytes_read: 0,
            started: std::time::Instant::now(),
        }
    }
}

impl Drop for PredictiveReader<'_> {
    fn drop(&mut self) {
        firewood_histogram!(cheap: IO_READ_DURATION_SECONDS)
            .record(self.started.elapsed().as_secs_f64());
        firewood_counter!(IO_BYTES_READ).increment(self.bytes_read);
    }
}

impl Read for PredictiveReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, std::io::Error> {
        if self.len == self.pos {
            let mapped = self.storage.mappings.get().and_then(|maps| {
                maps.read(&self.storage.fd, self.offset, self.buffer.len(), |bytes| {
                    #[expect(
                        clippy::disallowed_methods,
                        reason = "the prefix fits the requested buffer and both slices have equal length"
                    )]
                    self.buffer[..bytes.len()].copy_from_slice(bytes);
                    bytes.len()
                })
            });
            let read = match mapped {
                Some(len) => len,
                None => self.storage.fd.read_at(&mut self.buffer, self.offset)?,
            };
            self.offset += read as u64;
            self.len = read;
            self.pos = 0;
        }
        let max_to_return = std::cmp::min(buf.len(), self.len - self.pos);
        #[expect(
            clippy::disallowed_methods,
            reason = "both slices are exactly max_to_return long"
        )]
        buf[..max_to_return].copy_from_slice(&self.buffer[self.pos..self.pos + max_to_return]);
        self.pos += max_to_return;
        self.bytes_read += max_to_return as u64;
        Ok(max_to_return)
    }
}

impl OffsetReader for PredictiveReader<'_> {
    fn offset(&self) -> u64 {
        self.offset - self.len as u64 + self.pos as u64
    }
}

/// A file handle that releases its advisory lock when dropped.
type UnlockOnDrop = DropGuard<File, fn(File)>;

fn unlock(file: File) {
    // ignore the error, we might not have ever called `lock`
    _ = file.unlock();
}

#[cfg(test)]
mod test {
    use std::io::Write;

    use nonzero_ext::nonzero;
    use tempfile::NamedTempFile;

    use super::*;

    #[test]
    fn freelist_entries_from_memory_limit() {
        // one entry per FREE_LIST_CACHE_ENTRY_SIZE bytes of budget
        assert_eq!(
            freelist_entries_for_kb(nonzero!(4096usize)).get(),
            4096 * 1024 / FREE_LIST_CACHE_ENTRY_SIZE
        );
        // the smallest budget still holds several entries
        assert_eq!(
            freelist_entries_for_kb(nonzero!(1usize)).get(),
            1024 / FREE_LIST_CACHE_ENTRY_SIZE
        );
        // and the entry count never overflows for absurd budgets
        assert_eq!(
            freelist_entries_for_kb(NonZero::<usize>::MAX).get(),
            usize::MAX / FREE_LIST_CACHE_ENTRY_SIZE
        );
    }

    fn open(tf: &NamedTempFile, truncate: bool) -> Result<FileBacked, FileIoError> {
        FileBacked::new(
            tf.path().to_owned(),
            nonzero!(10usize),
            nonzero!(10usize),
            truncate,
            false,
            CacheReadStrategy::WritesOnly,
        )
    }

    #[test]
    fn lock_precedes_truncate_and_maps_track_recycled_areas() {
        let tf = NamedTempFile::new().unwrap();
        let fb = open(&tf, false).unwrap();
        let addr = LinearAddress::new(4096).unwrap();
        tf.as_file().write_all_at(b"old", addr.get()).unwrap();
        let value = || fb.with_mapped_prefix(addr, 3, <[u8]>::to_vec);
        assert_eq!(value(), None);
        fb.lock().unwrap();
        assert_eq!(value().as_deref(), Some(b"old".as_slice()));
        assert_eq!(
            open(&tf, true).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        assert_eq!(value().as_deref(), Some(b"old".as_slice()));
        assert_eq!(
            fb.with_mapped_prefix(addr, usize::MAX, <[u8]>::len),
            Some(3)
        );
        assert_eq!(
            fb.with_mapped_prefix(LinearAddress::new(16).unwrap(), 1, |_| ()),
            None
        );

        // During a write, pread remains available but the mapping must not be borrowed.
        let maps = fb.locked_mappings().unwrap();
        maps.write(&fb.fd, addr.get(), 3, || assert_eq!(value(), None));
        maps.write_batch(&fb.fd, || assert_eq!(value(), None));
        fb.write(addr.get(), b"new").unwrap();
        assert_eq!(value().as_deref(), Some(b"new".as_slice()));
        fb.set_len(addr.get()).unwrap();
        assert_eq!(value(), None);
        fb.set_len(addr.get() + 3).unwrap();
        assert_eq!(value(), Some(vec![0; 3]));
    }

    #[test]
    fn in_flight_borrow_excludes_area_reuse() {
        let tf = NamedTempFile::new().unwrap();
        let fb = open(&tf, true).unwrap();
        let addr = LinearAddress::new(4096).unwrap();
        fb.set_len(8192).unwrap();
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::sync_channel(0);
            let writer = &fb;
            fb.with_mapped_prefix(addr, 4096, |old| {
                scope.spawn(move || {
                    tx.send(()).unwrap();
                    writer.write(addr.get(), &[7; 4096]).unwrap();
                });
                rx.recv().unwrap();
                assert_eq!(old, &[0; 4096]);
            })
            .unwrap();
        });
        fb.with_mapped_prefix(addr, 4096, |new| assert_eq!(new, &[7; 4096]))
            .unwrap();
    }

    #[test]
    fn growth_and_segment_boundaries() {
        let tf = NamedTempFile::new().unwrap();
        let fb = open(&tf, true).unwrap();
        fb.lock().unwrap();
        let boundary = mapped::SEGMENT;
        let start = LinearAddress::new(boundary - 16).unwrap();
        let end = LinearAddress::new(boundary).unwrap();
        let data = [42u8; 32];
        fb.write(start.get(), &data).unwrap();
        assert_eq!(fb.with_mapped_prefix(start, 32, <[u8]>::len), Some(16));
        for addr in [start, end] {
            assert_eq!(
                fb.with_mapped_prefix(addr, 16, <[u8]>::to_vec),
                Some(vec![42; 16])
            );
        }
        let mut buf = [0; 32];
        fb.stream_from(start.get())
            .unwrap()
            .read_exact(&mut buf)
            .unwrap();
        assert_eq!(buf, data);

        // A small new tail is readable before it is worth remapping.
        fb.write(boundary + 16, &data).unwrap();
        assert_eq!(fb.with_mapped_prefix(end, 48, <[u8]>::len), Some(16));
        let mut from_tail = [0; 48];
        fb.stream_from(boundary)
            .unwrap()
            .read_exact(&mut from_tail)
            .unwrap();
        assert_eq!(from_tail, [42; 48]);
        fb.write(boundary + (2 << 20), &data).unwrap();
        assert_eq!(
            fb.with_mapped_prefix(end, 48, <[u8]>::to_vec),
            Some(vec![42; 48])
        );
    }

    #[test]
    fn basic_reader_test() {
        let mut tf = NamedTempFile::new().unwrap();
        let path = tf.path().to_path_buf();
        let output = tf.as_file_mut();
        write!(output, "hello world").unwrap();

        // whole thing at once, this is always less than 1K so it should
        // read the whole thing in
        let fb = FileBacked::new(
            path,
            nonzero!(10usize),
            nonzero!(10usize),
            false,
            true,
            CacheReadStrategy::WritesOnly,
        )
        .unwrap();

        let mut reader = fb.stream_from(0).unwrap();
        let mut buf: String = String::new();
        assert_eq!(reader.read_to_string(&mut buf).unwrap(), 11);
        assert_eq!(buf, "hello world".to_owned());
        assert_eq!(0, reader.read(&mut [0u8; 1]).unwrap());

        // byte at a time
        let mut reader = fb.stream_from(0).unwrap();
        for ch in b"hello world" {
            let mut buf = [0u8; 1];
            let read = reader.read(&mut buf).unwrap();
            assert_eq!(read, 1);
            assert_eq!(buf[0], *ch);
        }
        assert_eq!(0, reader.read(&mut [0u8; 1]).unwrap());

        // with offset
        let mut reader = fb.stream_from(6).unwrap();
        buf.clear();
        assert_eq!(reader.read_to_string(&mut buf).unwrap(), 5);
        assert_eq!(buf, "world".to_owned());
    }

    #[test]
    fn big_file() {
        let mut tf = NamedTempFile::new().unwrap();
        let path = tf.path().to_path_buf();
        let output = tf.as_file_mut();
        for _ in 0..1000 {
            write!(output, "hello world").unwrap();
        }

        let fb = FileBacked::new(
            path,
            nonzero!(10usize),
            nonzero!(10usize),
            false,
            true,
            CacheReadStrategy::WritesOnly,
        )
        .unwrap();

        let mut reader = fb.stream_from(0).unwrap();
        let mut buf: String = String::new();
        assert_eq!(reader.read_to_string(&mut buf).unwrap(), 11000);
        assert_eq!(buf.len(), 11000);
    }
}
