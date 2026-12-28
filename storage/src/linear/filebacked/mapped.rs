// See the file LICENSE.md for licensing terms.

//! Read-only, demand-faulted views of a growing database. A map owns only
//! address space. The kernel decides which pages stay resident.

use std::cell::Cell;
use std::fs::File;
use std::io;
use std::sync::OnceLock;

use memmap2::Advice;
use memmap2::MmapOptions;
use memmap2::MmapRaw;
use parking_lot::RwLock;

use crate::NodeStoreHeader;

pub(super) const SEGMENT: u64 = 128 << 20;
const GROWTH: u64 = 1 << 20;
// Avoid an unbounded directory on unusually large sparse files. Beyond 8 TiB
// the ordinary positioned reader is still available.
const MAX_MAPPED: u64 = 65536 * SEGMENT;

// A mapping may coexist with a pwrite, but a borrowed slice of the overwritten
// area may not. Only take the range lock for the duration of the callback.
type Segment = RwLock<OnceLock<Option<MmapRaw>>>;

thread_local!(static COLD: Cell<bool> = const { Cell::new(false) });

/// Without kernel read-ahead a cold pack faults page by page. While set, this thread asks
/// for the whole node first. That is a system call per lookup, 2.5 times the price of a
/// lookup already in memory, so only set it where reads are known to hit the disk.
pub fn expect_cold_reads(on: bool) {
    COLD.set(on);
}

#[derive(Debug, Default)]
struct Directory {
    segments: Vec<Segment>,
    len: u64,
}

impl Directory {
    fn resize(&mut self, len: u64) {
        let len = len.min(MAX_MAPPED);
        // Drop the old partial tail. A new mapping must use the new file limit.
        self.segments
            .truncate((self.len.min(len) / SEGMENT) as usize);
        self.segments
            .resize_with(len.div_ceil(SEGMENT) as usize, Segment::default);
        self.len = len;
    }

    fn refresh(&mut self, file: &File) {
        if let Ok(meta) = file.metadata()
            && meta.len().saturating_sub(self.len) >= GROWTH
        {
            self.resize(meta.len());
        }
    }
}

/// Only created while holding the file's exclusive advisory lock. Readers
/// racing a write fall back to pread, just like an unlocked inspection tool.
#[derive(Debug)]
pub(super) struct Mappings(RwLock<Directory>);

impl Mappings {
    pub(super) fn new(len: u64) -> Self {
        let mut dir = Directory::default();
        dir.resize(len);
        Self(RwLock::new(dir))
    }

    pub(super) fn read<R>(
        &self,
        file: &File,
        offset: u64,
        len: usize,
        read: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        if offset < NodeStoreHeader::SIZE || len == 0 {
            return None;
        }
        let dir = self.0.try_read()?;
        let base = offset - offset % SEGMENT;
        let extent = dir.len.checked_sub(base)?.min(SEGMENT);
        let start = (offset % SEGMENT) as usize;
        let len = len.min((extent as usize).saturating_sub(start));
        if len == 0 {
            return None;
        }
        let segment = dir.segments.get((base / SEGMENT) as usize)?.try_read()?;
        let map = segment
            .get_or_init(|| {
                MmapOptions::new()
                    .offset(base)
                    .len(extent as usize)
                    .map_raw_read_only(file)
                    .ok()
                    .inspect(|map| {
                        // Trie lookups land anywhere. Kernel read-ahead turned one node into
                        // 264 KiB of disk traffic on a volume with an 8 MiB window.
                        let _ = map.advise(Advice::Random);
                    })
            })
            .as_ref()?;

        if COLD.get() {
            let _ = map.advise_range(Advice::WillNeed, start, len.min(crate::pack::LIMIT));
        }

        // SAFETY: the extent is within the file and the range within the map.
        // The directory guard excludes truncation, remapping and batched writes.
        // The segment guard excludes all overlapping single writes including
        // reaping and allocation reuse. The callback cannot return this borrow.
        // As with the database itself, external users must honor the file lock.
        #[expect(unsafe_code, reason = "borrow just the guarded range of a raw mapping")]
        let bytes = unsafe { std::slice::from_raw_parts(map.as_ptr().add(start), len) };
        Some(read(bytes))
    }

    pub(super) fn set_len(&self, file: &File, len: u64) -> io::Result<()> {
        let mut dir = self.0.write();
        file.set_len(len)?;
        dir.resize(len);
        Ok(())
    }

    pub(super) fn write<T>(
        &self,
        file: &File,
        offset: u64,
        len: usize,
        write: impl FnOnce() -> T,
    ) -> T {
        let dir = self.0.read();
        let end = offset.saturating_add(len as u64);
        let grow = dir.len < MAX_MAPPED && end.saturating_sub(dir.len) >= GROWTH;
        // Appends past the mapped limit and header writes cannot intersect a
        // borrowed range. Keep the directory pinned until the write finishes.
        if !grow && (offset >= dir.len || end <= NodeStoreHeader::SIZE) {
            return write();
        }
        if !grow && len as u64 <= SEGMENT - offset % SEGMENT {
            let _exclusive = dir
                .segments
                .get((offset / SEGMENT) as usize)
                .map(Segment::write);
            return write();
        }
        drop(dir);
        self.write_batch(file, write)
    }

    // A cross-segment write, growing tail or io_uring batch may touch several
    // segments. Keep slices out until every write has completed, including errors.
    pub(super) fn write_batch<T>(&self, file: &File, write: impl FnOnce() -> T) -> T {
        let mut dir = self.0.write();
        let result = write();
        dir.refresh(file);
        result
    }
}
