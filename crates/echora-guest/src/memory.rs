use crate::Trap;
use crate::host_memory::HostMemory;
use serde::Serialize;
use std::collections::BTreeMap;

/// LSE read-modify-write selectors other than ADD (see `atomic_rmw_single_thread`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum AtomicOp {
    Clear,
    ExclusiveOr,
    Set,
    SignedMax,
    SignedMin,
    UnsignedMax,
    UnsignedMin,
    Swap,
}

pub const PAGE_SIZE: u64 = 0x1000;
pub const READ: u8 = 1;
pub const WRITE: u8 = 2;
pub const EXECUTE: u8 = 4;
pub const STATE_FREE: u32 = 0;
pub const STATE_CODE: u32 = 3;
pub const STATE_CODE_DATA: u32 = 4;
pub const STATE_NORMAL: u32 = 5;
/// Horizon MemoryState::Shared (KMemoryState_Shared).
pub const STATE_SHARED: u32 = 6;
pub const STATE_ALIAS_CODE_DATA: u32 = 9;
pub const STATE_STACK: u32 = 0x0b;
pub const STATE_TLS: u32 = 0x0c;
pub const STATE_INACCESSIBLE: u32 = 0x10;
/// Horizon MemoryAttribute::PermissionLocked.
pub const ATTRIBUTE_PERMISSION_LOCKED: u32 = 0x10;
pub const ATTRIBUTE_LOCKED: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Mapping {
    pub base: u64,
    pub size: u64,
    pub state: u32,
    pub permissions: u8,
    pub attributes: u32,
    pub label: String,
}

/// Memory-side MapMemory failures. The SVC wrapper additionally validates the
/// destination's configured stack region and the kernel's error precedence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapMemoryError {
    InvalidAddress,
    InvalidSize,
    InvalidCurrentMemory,
}

/// One destination range references canonical source pages. Source permissions
/// stay locked while this exists, so supported mappings cannot form chains.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StackAlias {
    source: u64,
    size: u64,
}

impl Mapping {
    fn end(&self) -> u64 {
        self.base + self.size
    }
}

/// Mappings are disjoint and ordered by base. If the last mapping
/// starting before `end` finishes at or before `start`, all earlier ones do too.
fn overlaps_mapping(mappings: &BTreeMap<u64, Mapping>, start: u64, end: u64) -> bool {
    debug_assert!(start < end);
    mappings
        .range(..end)
        .next_back()
        .is_some_and(|(_, m)| m.end() > start)
}

/// A dense scratch mapping can be released and recreated in a loop.
/// Punching a hole in the memfd each time drops the physical pages, so
/// the next host write takes a fault per page. Keep at most one bounded
/// range zeroed in place. Sparse and one-off releases still punch holes.
#[cfg(target_os = "linux")]
#[derive(Default)]
struct BackingReuse {
    previous: Option<(u64, u64)>,
    retained: Option<(u64, u64)>,
}

#[cfg(target_os = "linux")]
impl BackingReuse {
    /// Visit the free parts of a former scratch range. A live page in it
    /// may be protected, or still back an alias. Its mapping remains in
    /// the tree in either case. Both ends of the range may cut a mapping.
    fn gaps(
        mappings: &BTreeMap<u64, Mapping>,
        start: u64,
        end: u64,
        mut release: impl FnMut(u64, u64),
    ) {
        if start >= end {
            return;
        }
        let mut cursor = start;
        if let Some((_, prior)) = mappings.range(..start).next_back() {
            cursor = cursor.max(prior.end());
        }
        for (&base, mapping) in mappings.range(start..end) {
            if cursor < base {
                release(cursor, base);
            }
            cursor = mapping.end();
        }
        if cursor < end {
            release(cursor, end);
        }
    }

    fn clear_if_repeated(
        &mut self,
        host: &mut HostMemory,
        mappings: &BTreeMap<u64, Mapping>,
        start: u64,
        end: u64,
        written: usize,
    ) -> bool {
        let length = end - start;
        const MIN_SIZE: u64 = 256 << 10;
        const MAX_SIZE: u64 = 16 << 20;
        if !(MIN_SIZE..=MAX_SIZE).contains(&length)
            || written as u64 * PAGE_SIZE * 4 < length * 3
            || (!cfg!(test) && std::env::var_os("ECHORA_REUSE_PAGES").is_some_and(|v| v == "0"))
        {
            return false;
        }
        let range = (start, end);
        if self.previous.replace(range) != Some(range) && self.retained != Some(range) {
            return false;
        }
        if let Some((old_start, old_end)) = self.retained
            && (old_start, old_end) != range
        {
            // A single small allocation inside the old range used to
            // prevent reuse anywhere else until that allocation went away.
            // Leave both live mappings and the new scratch range intact.
            Self::gaps(mappings, old_start, old_end.min(start), |lo, hi| {
                host.release(lo, hi)
            });
            Self::gaps(mappings, old_start.max(end), old_end, |lo, hi| {
                host.release(lo, hi)
            });
        }
        self.retained = Some(range);
        for page in (start..end).step_by(PAGE_SIZE as usize) {
            host.page_mut(page).fill(0);
        }
        true
    }
}

/// Sparse guest pages, independent of host virtual addresses.
pub struct Memory {
    address_space_end: u64,
    mappings: BTreeMap<u64, Mapping>,
    pages: Pages,
    #[cfg(target_os = "linux")]
    reuse: BackingReuse,
    stack_aliases: BTreeMap<u64, StackAlias>,
    translated_ranges: Vec<(u64, u64)>,
    exclusive: Option<ExclusiveReservation>,
    /// Software TLB: guest page -> backing page storage and the access the
    /// full checks would allow there. A cache only: every mapping, alias,
    /// protection or page-set change flushes it, and anything it cannot
    /// answer takes the full path.
    tlb: Box<[std::cell::Cell<TlbEntry>; TLB_ENTRIES]>,
}

/// One TLB entry. `tag` is the guest page address (u64::MAX when empty);
/// `page` is the host address of the backing page's storage (boxed pages
/// never move), valid until the page is removed (removals flush the TLB).
/// Holding the address, not a slot index, saves two dependent loads on
/// every fast access.
#[derive(Clone, Copy)]
struct TlbEntry {
    tag: u64,
    page: usize,
    access: u8,
}

/// One bit per host-written backing page. Only nonempty words have
/// entries, so releasing a large sparse range visits just its live words.
#[derive(Default, PartialEq, Eq)]
struct ResidentPages {
    words: BTreeMap<u64, u64>,
    count: usize,
}

impl ResidentPages {
    fn contains(&self, address: u64) -> bool {
        let page = address / PAGE_SIZE;
        self.words
            .get(&(page / 64))
            .is_some_and(|bits| bits & (1 << (page % 64)) != 0)
    }

    fn insert(&mut self, address: u64) -> bool {
        let page = address / PAGE_SIZE;
        self.mark(page / 64, 1 << (page % 64)) != 0
    }

    /// Return the newly resident bits for TLB invalidation.
    fn mark(&mut self, word: u64, mask: u64) -> u64 {
        let bits = self.words.entry(word).or_default();
        let added = mask & !*bits;
        *bits |= mask;
        self.count += added.count_ones() as usize;
        added
    }

    /// Mask of page indices in [first, end) within an intersecting word.
    fn mask(word: u64, first: u64, end: u64) -> u64 {
        let low = first.saturating_sub(word * 64);
        let high = (end - word * 64).min(64);
        (u64::MAX << low) & (u64::MAX >> (64 - high))
    }

    fn forget(&mut self, start: u64, end: u64) -> usize {
        let first = start / PAGE_SIZE;
        let end = end / PAGE_SIZE;
        if first >= end {
            return 0;
        }
        let mut empty = Vec::new();
        let before = self.count;
        for (&word, bits) in self.words.range_mut(first / 64..=(end - 1) / 64) {
            let removed = *bits & Self::mask(word, first, end);
            self.count -= removed.count_ones() as usize;
            *bits ^= removed;
            if *bits == 0 {
                empty.push(word);
            }
        }
        for word in empty {
            self.words.remove(&word);
        }
        before - self.count
    }

    fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.words
            .iter()
            .flat_map(|(&word, &bits)| Self::pages(word, bits).map(|page| page * PAGE_SIZE))
    }

    fn pages(word: u64, mut bits: u64) -> impl Iterator<Item = u64> {
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let page = word * 64 + u64::from(bits.trailing_zeros());
            bits &= bits - 1;
            Some(page)
        })
    }
}

/// Guest page storage: page contents live in the memory file at their
/// backing address (`HostMemory`), so every page reads as zero until
/// written and generated code can reach it through the guest view. The
/// resident set records the pages the host wrote, for reports and tests;
/// stores through the guest view are not tracked.
struct Pages {
    host: HostMemory,
    resident: ResidentPages,
}

impl Pages {
    fn new(size: u64) -> Self {
        Self {
            host: HostMemory::new(size),
            resident: Default::default(),
        }
    }

    fn len(&self) -> usize {
        self.resident.count
    }

    /// The host-written page at backing address `page` (its "slot" is that
    /// address): the TLB serves only those, so host writes to new pages take
    /// the slow path that records them as resident. Every other page still
    /// reads through the physical view.
    fn slot_of(&self, page: u64) -> Option<usize> {
        self.resident.contains(page).then_some(page as usize)
    }

    /// Host address of a slot's page storage (stable for the file's life).
    fn slot_address(&self, slot: usize) -> usize {
        self.host.page_address(slot as u64)
    }

    #[cfg(test)]
    fn get_or_insert(&mut self, page: u64) -> &mut [u8; PAGE_SIZE as usize] {
        self.resident.insert(page);
        self.host.page_mut(page)
    }

    /// Forget host writes, even when retaining the zeroed storage.
    /// Callers flush the TLB.
    fn forget(&mut self, start: u64, end: u64) -> usize {
        self.resident.forget(start, end)
    }

    #[cfg(all(test, any(target_os = "linux", windows)))]
    fn contains_key(&self, page: &u64) -> bool {
        self.resident.contains(*page)
    }

    #[cfg(all(test, any(target_os = "linux", windows)))]
    fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.resident.iter()
    }
}

#[cfg(test)]
impl Clone for Pages {
    fn clone(&self) -> Self {
        let mut copy = Pages::new(TEST_CLONE_SIZE);
        for page in self.resident.iter() {
            copy.get_or_insert(page)
                .copy_from_slice(self.host.page(page));
        }
        copy
    }
}

/// Size of the memory file behind a cloned page set (tests only).
#[cfg(test)]
const TEST_CLONE_SIZE: u64 = 1 << 39;

impl PartialEq for Pages {
    fn eq(&self, other: &Self) -> bool {
        self.resident == other.resident
            && self
                .resident
                .iter()
                .all(|page| self.host.page(page) == other.host.page(page))
    }
}

impl Eq for Pages {}

impl std::fmt::Debug for Pages {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_map()
            .entries(self.resident.iter().map(|page| (page, "<page>")))
            .finish()
    }
}

impl std::ops::Index<&u64> for Pages {
    type Output = [u8; PAGE_SIZE as usize];

    fn index(&self, page: &u64) -> &Self::Output {
        self.host.page(*page)
    }
}

const TLB_ENTRIES: usize = 4096;
const EMPTY_TLB_ENTRY: TlbEntry = TlbEntry {
    tag: u64::MAX,
    page: 0,
    access: 0,
};

/// The one guest PE's local exclusive monitor in Exclusive Access state.
///
/// Arm ARM (DDI0487) B2.9 marks the accessed address and size. `backing` is
/// the canonical sparse-page byte address, so stores through a stack alias of
/// the same storage are recognized. No global monitor or second PE exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ExclusiveReservation {
    address: u64,
    backing: u64,
    bytes: u8,
}

impl Memory {
    pub fn new(address_space_end: u64) -> Self {
        Self {
            address_space_end,
            mappings: BTreeMap::new(),
            pages: Pages::new(address_space_end),
            #[cfg(target_os = "linux")]
            reuse: BackingReuse::default(),
            stack_aliases: BTreeMap::new(),
            translated_ranges: Vec::new(),
            exclusive: None,
            // A fixed-size array, so indexing needs no bounds check.
            tlb: (0..TLB_ENTRIES)
                .map(|_| std::cell::Cell::new(EMPTY_TLB_ENTRY))
                .collect::<Box<[_]>>()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
        }
    }

    /// Layout changes. Each runs the change, then brings the guest view of
    /// the ranges it may have touched up to date, whatever the result.
    pub fn map(
        &mut self,
        base: u64,
        size: u64,
        permissions: u8,
        state: u32,
        label: impl Into<String>,
    ) -> Result<(), Trap> {
        let result = self.map_unsynced(base, size, permissions, state, label);
        self.sync_guest_view(&[(base, size)]);
        result
    }

    pub fn map_stack_alias(
        &mut self,
        destination: u64,
        source: u64,
        size: u64,
    ) -> Result<(), MapMemoryError> {
        let result = self.map_stack_alias_unsynced(destination, source, size);
        self.sync_guest_view(&[(destination, size), (source, size)]);
        result
    }

    pub fn unmap_stack_alias(
        &mut self,
        destination: u64,
        source: u64,
        size: u64,
    ) -> Result<(), MapMemoryError> {
        let result = self.unmap_stack_alias_unsynced(destination, source, size);
        self.sync_guest_view(&[(destination, size), (source, size)]);
        result
    }

    pub fn protect_translated_code(&mut self, base: u64, size: u64) -> Result<(), Trap> {
        let result = self.protect_translated_code_unsynced(base, size);
        self.sync_guest_view(&[(base, size)]);
        result
    }

    pub fn unmap_exact(&mut self, base: u64, size: u64) -> Result<(), Trap> {
        let result = self.unmap_exact_unsynced(base, size);
        self.sync_guest_view(&[(base, size)]);
        result?;
        // The guest view is already inaccessible. Clear all backing,
        // including pages written only through the guest view.
        let end = base + size;
        let _written = self.pages.forget(base, end);
        #[cfg(target_os = "linux")]
        if self
            .reuse
            .clear_if_repeated(&mut self.pages.host, &self.mappings, base, end, _written)
        {
            return Ok(());
        }
        self.pages.host.release(base, end);
        Ok(())
    }

    pub fn resize_heap(&mut self, base: u64, old_size: u64, new_size: u64) -> Result<(), Trap> {
        self.resize_heap_unsynced(base, old_size, new_size)?;
        let changed = old_size.abs_diff(new_size);
        if changed != 0 {
            self.sync_guest_view(&[(base + old_size.min(new_size), changed)]);
        }
        Ok(())
    }

    pub fn lock_range(
        &mut self,
        address: u64,
        size: u64,
        states: &[u32],
        required: u8,
        permissions: u8,
        attribute: u32,
    ) -> Result<bool, Trap> {
        let result =
            self.lock_range_unsynced(address, size, states, required, permissions, attribute);
        self.sync_guest_view(&[(address, size)]);
        result
    }

    pub fn unlock_range(
        &mut self,
        address: u64,
        size: u64,
        attribute: u32,
        permissions: u8,
    ) -> Result<(), Trap> {
        let result = self.unlock_range_unsynced(address, size, attribute, permissions);
        self.sync_guest_view(&[(address, size)]);
        result
    }

    pub fn set_permissions(
        &mut self,
        address: u64,
        size: u64,
        permissions: u8,
    ) -> Result<(), Trap> {
        let result = self.set_permissions_unsynced(address, size, permissions);
        self.sync_guest_view(&[(address, size)]);
        result
    }

    pub fn set_attributes(
        &mut self,
        address: u64,
        size: u64,
        mask: u32,
        value: u32,
    ) -> Result<(), Trap> {
        let result = self.set_attributes_unsynced(address, size, mask, value);
        self.sync_guest_view(&[(address, size)]);
        result
    }

    /// Remap the guest view over `(base, size)` ranges from the mappings:
    /// each page maps its backing page with the access `fill_tlb` would
    /// grant (READ/WRITE), and unmapped pages become inaccessible.
    /// Neighbouring pages with the same access and contiguous backing map
    /// as one run.
    fn sync_guest_view(&mut self, ranges: &[(u64, u64)]) {
        for &(base, size) in ranges {
            let start = base & !(PAGE_SIZE - 1);
            let end = base
                .saturating_add(size)
                .min(self.address_space_end)
                .next_multiple_of(PAGE_SIZE);
            let mut runs: Vec<(u64, u64, Option<u64>, u8)> = Vec::new();
            let mut page = start;
            while page < end {
                let (backing, access, next) = self.guest_view_run(page, end);
                let length = next - page;
                match runs.last_mut() {
                    Some((_, run_length, run_backing, run_access))
                        if *run_access == access
                            && match (*run_backing, backing) {
                                (Some(first), Some(backing)) => first + *run_length == backing,
                                (None, None) => true,
                                _ => false,
                            } =>
                    {
                        *run_length += length;
                    }
                    _ => runs.push((page, length, backing, access)),
                }
                page = next;
            }
            for (address, length, backing, access) in runs {
                self.pages.host.map_guest(address, length, backing, access);
            }
        }
    }

    /// The backing and access over a run of pages in the guest view.
    fn guest_view_run(&self, page: u64, end: u64) -> (Option<u64>, u8, u64) {
        let Some(mapping) = self.mapping_at(page) else {
            let next = self
                .mappings
                .range((std::ops::Bound::Excluded(page), std::ops::Bound::Unbounded))
                .next();
            let next_page = next.map_or(end, |(&base, _)| base.next_multiple_of(PAGE_SIZE));
            return (None, 0, next_page.min(end));
        };
        let mapped_end = end.min(mapping.end() & !(PAGE_SIZE - 1));
        if mapped_end <= page {
            return (None, 0, page + PAGE_SIZE);
        }
        if mapping.state == STATE_FREE {
            return (None, 0, mapped_end);
        }
        let (backing, mapped_end) = self.backing_span(page, mapped_end);
        let access = mapping.permissions & (READ | WRITE);
        let backing_end = backing + (mapped_end - page);
        if access & WRITE != 0
            && self.translated_ranges.iter().any(|&(start, stop)| {
                (page < stop && start < mapped_end) || (backing < stop && start < backing_end)
            })
        {
            // A range of translated code can start or end within the run.
            // Apply its existing per-page protection there, including aliases.
            let (backing, access) = self.guest_view_page(page).expect("mapped page");
            return (Some(backing), access, page + PAGE_SIZE);
        }
        (Some(backing), access, mapped_end)
    }

    /// The backing page and READ/WRITE access of guest page `page` in the
    /// guest view, or None when unmapped.
    fn guest_view_page(&self, page: u64) -> Option<(u64, u8)> {
        let mapping = self.mapping_at(page)?;
        if mapping.state == STATE_FREE || mapping.end() < page + PAGE_SIZE {
            return None;
        }
        let backing = self.backing_page(page);
        let mut access = mapping.permissions & (READ | WRITE);
        let end = page + PAGE_SIZE;
        if self.translated_ranges.iter().any(|(start, stop)| {
            (page < *stop && *start < end) || (backing < *stop && *start < backing + PAGE_SIZE)
        }) {
            access &= !WRITE;
        }
        Some((backing, access))
    }

    fn flush_tlb(&self) {
        for entry in self.tlb.iter() {
            entry.set(EMPTY_TLB_ENTRY);
        }
    }

    /// Whether the 4-byte instruction at `pc` is known executable without a
    /// lookup: its page is in the TLB with execute permission. False means
    /// "check fully", not "not executable".
    #[inline(always)]
    pub fn executable_fast(&self, pc: u64) -> bool {
        let page = pc & !(PAGE_SIZE - 1);
        let entry = self.tlb[(page / PAGE_SIZE) as usize % TLB_ENTRIES].get();
        entry.tag == page && entry.access & EXECUTE != 0
    }

    /// Host storage for an access of `size` bytes at `address` within one
    /// page with every `mask` permission, from the TLB (filled on a miss).
    /// None sends the access down the full path: page crossings, missing
    /// permissions, unmapped or never-written pages, translated code (for
    /// writes) and anything else the full checks handle.
    /// The page a TLB entry's host address names.
    #[inline(always)]
    #[allow(unsafe_code)]
    fn tlb_page(&self, page: usize) -> &[u8; PAGE_SIZE as usize] {
        // SAFETY: `page` came from a live TLB entry: the address of a boxed
        // page owned by `self.pages`, which is not removed while cached.
        unsafe { &*(page as *const [u8; PAGE_SIZE as usize]) }
    }

    #[inline(always)]
    #[allow(unsafe_code)]
    fn tlb_page_mut(&mut self, page: usize) -> &mut [u8; PAGE_SIZE as usize] {
        // SAFETY: as in `tlb_page`; `&mut self` makes the access exclusive.
        unsafe { &mut *(page as *mut [u8; PAGE_SIZE as usize]) }
    }

    #[inline(always)]
    fn fast_page(&self, address: u64, size: usize, mask: u8) -> Option<(usize, usize)> {
        let page = address & !(PAGE_SIZE - 1);
        let offset = (address - page) as usize;
        if offset + size > PAGE_SIZE as usize {
            return None;
        }
        let slot = &self.tlb[(page / PAGE_SIZE) as usize % TLB_ENTRIES];
        let mut entry = slot.get();
        if entry.tag != page {
            entry = self.fill_tlb(page)?;
            slot.set(entry);
        }
        (entry.access & mask == mask).then_some((entry.page, offset))
    }

    /// TLB slot for a store that may skip `write_pages`: the page is
    /// writable (TLB write access already excludes translated code) and, with
    /// a reservation open, no alias could reach it from another address.
    /// The caller performing the store must then call `note_fast_store`.
    #[inline(always)]
    fn fast_store(&self, address: u64, size: usize) -> Option<(usize, usize)> {
        if self.exclusive.is_some() && !self.stack_aliases.is_empty() {
            return None;
        }
        self.fast_page(address, size, WRITE)
    }

    /// A fast store overlapping the reservation's addresses clears it.
    #[inline(always)]
    fn note_fast_store(&mut self, address: u64, size: usize) {
        if let Some(reservation) = self.exclusive
            && address < reservation.address + u64::from(reservation.bytes)
            && reservation.address < address + size as u64
        {
            self.exclusive = None;
        }
    }

    /// TLB slot for an atomic read-modify-write: readable and fast-storable.
    #[inline(always)]
    fn fast_rmw(&self, address: u64, size: usize) -> Option<(usize, usize)> {
        self.fast_page(address, size, READ)?;
        self.fast_store(address, size)
    }

    #[cold]
    fn fill_tlb(&self, page: u64) -> Option<TlbEntry> {
        let mapping = self.mapping_at(page)?;
        if mapping.state == STATE_FREE || mapping.end() < page + PAGE_SIZE {
            return None;
        }
        let backing = self.backing_page(page);
        let mut access = mapping.permissions & (READ | WRITE | EXECUTE);
        // A page never written reads as zeros from the memory file, so it
        // is cached for reads; its first write takes the full path, which
        // makes it resident.
        if self.pages.slot_of(backing).is_none() {
            access &= !WRITE;
        }
        let end = page + PAGE_SIZE;
        if self.translated_ranges.iter().any(|(start, stop)| {
            (page < *stop && *start < end) || (backing < *stop && *start < backing + PAGE_SIZE)
        }) {
            access &= !WRITE;
        }
        Some(TlbEntry {
            tag: page,
            page: self.pages.slot_address(backing as usize),
            access,
        })
    }

    /// The mapping containing `address`, without copying it.
    fn mapping_at(&self, address: u64) -> Option<&Mapping> {
        if address >= self.address_space_end {
            return None;
        }
        self.mappings
            .range(..=address)
            .next_back()
            .map(|(_, mapping)| mapping)
            .filter(|mapping| address < mapping.end())
    }

    /// Return the local monitor to Open Access (CLREX, exception return, or a
    /// conservative clear). Store-Exclusive is permitted to fail spuriously,
    /// so extra clears are architecturally safe; missing clears are not.
    pub fn clear_exclusive(&mut self) {
        self.exclusive = None;
    }

    /// Numeric (address, size) of the live reservation, for tests/reports.
    pub fn exclusive_reservation(&self) -> Option<(u64, u8)> {
        self.exclusive.map(|r| (r.address, r.bytes))
    }

    pub fn address_space_end(&self) -> u64 {
        self.address_space_end
    }

    /// A handle on the guest view for generated code (one per guest
    /// thread). It stays valid while this `Memory` lives.
    pub fn view(&self) -> crate::view::GuestView {
        crate::view::GuestView::new(self.pages.host.guest_access(), self.address_space_end)
    }

    pub fn mappings(&self) -> impl Iterator<Item = &Mapping> {
        self.mappings.values()
    }

    pub fn resident_bytes(&self) -> u64 {
        self.pages.len() as u64 * PAGE_SIZE
    }

    /// Numeric-only alias metadata: (destination, canonical source, byte size).
    /// This does not expose page contents or add a second physical allocation.
    pub fn stack_aliases(&self) -> impl Iterator<Item = (u64, u64, u64)> + '_ {
        self.stack_aliases
            .iter()
            .map(|(&destination, alias)| (destination, alias.source, alias.size))
    }

    fn range_end(&self, address: u64, size: u64, access: &str) -> Result<u64, Trap> {
        match address.checked_add(size) {
            Some(end) if end <= self.address_space_end => Ok(end),
            _ => Err(Trap::MemoryFault {
                address,
                access: format!("{access}: address range overflows guest space"),
            }),
        }
    }

    fn map_unsynced(
        &mut self,
        base: u64,
        size: u64,
        permissions: u8,
        state: u32,
        label: impl Into<String>,
    ) -> Result<(), Trap> {
        self.flush_tlb();
        // Layout changes conservatively end any reservation (spurious STXR
        // failure is permitted), even if the request is later rejected.
        self.clear_exclusive();
        let end = self.range_end(base, size, "map")?;
        if size == 0 || !base.is_multiple_of(PAGE_SIZE) || !size.is_multiple_of(PAGE_SIZE) {
            return Err(Trap::InvalidState {
                message: "mapping requires a nonempty page-aligned range".into(),
            });
        }
        if permissions & !7 != 0 {
            return Err(Trap::InvalidState {
                message: "invalid guest memory permissions".into(),
            });
        }
        if overlaps_mapping(&self.mappings, base, end) {
            return Err(Trap::InvalidState {
                message: format!("overlapping guest mapping at {base:#x}"),
            });
        }
        self.mappings.insert(
            base,
            Mapping {
                base,
                size,
                state,
                permissions,
                attributes: 0,
                label: label.into(),
            },
        );
        Ok(())
    }

    /// Alias a uniform RW data range into a free destination, retaining the
    /// same sparse backing. The SVC wrapper must check stack-region containment.
    ///
    /// Pinned Atmosphere 6b0c077 / Eden 1a6d7d4 KPageTableBase::MapMemory checks
    /// CanAlias + UserReadWrite + no attributes, then Free destination. The
    /// supported CanAlias states are CodeData, Normal and AliasCodeData. It
    /// retains source state with user permission None/Locked, and maps the
    /// destination as Stack/RW/no attributes using the same page group.
    ///
    /// All metadata construction precedes publication. No data pages are copied
    /// or allocated here; even an untouched zero page has stable source identity.
    /// UnmapMemory and alias teardown are not implemented in this milestone.
    fn map_stack_alias_unsynced(
        &mut self,
        destination: u64,
        source: u64,
        size: u64,
    ) -> Result<(), MapMemoryError> {
        self.flush_tlb();
        // Layout changes conservatively end any reservation (spurious STXR
        // failure is permitted), even if the request is later rejected.
        self.clear_exclusive();
        if !destination.is_multiple_of(PAGE_SIZE) || !source.is_multiple_of(PAGE_SIZE) {
            return Err(MapMemoryError::InvalidAddress);
        }
        if size == 0 || !size.is_multiple_of(PAGE_SIZE) {
            return Err(MapMemoryError::InvalidSize);
        }
        let source_end = source
            .checked_add(size)
            .filter(|end| *end <= self.address_space_end)
            .ok_or(MapMemoryError::InvalidCurrentMemory)?;
        let destination_end = destination
            .checked_add(size)
            .filter(|end| *end <= self.address_space_end)
            .ok_or(MapMemoryError::InvalidCurrentMemory)?;
        let first = self.query(source);
        if !matches!(
            first.state,
            STATE_CODE_DATA | STATE_NORMAL | STATE_ALIAS_CODE_DATA
        ) {
            return Err(MapMemoryError::InvalidCurrentMemory);
        }
        let mut cursor = source;
        while cursor < source_end {
            let mapping = self.query(cursor);
            // The kernel requires the entire range's full state to match, not
            // just each constituent block independently carrying CanAlias.
            if mapping.state != first.state
                || mapping.permissions != (READ | WRITE)
                || mapping.attributes != 0
            {
                return Err(MapMemoryError::InvalidCurrentMemory);
            }
            cursor = mapping.end().min(source_end);
        }
        if overlaps_mapping(&self.mappings, destination, destination_end) {
            return Err(MapMemoryError::InvalidCurrentMemory);
        }

        let mut mappings = self.mappings.clone();
        Self::split_mapping_at(&mut mappings, source);
        Self::split_mapping_at(&mut mappings, source_end);
        for (_, mapping) in mappings.range_mut(source..source_end) {
            mapping.permissions = 0;
            mapping.attributes = ATTRIBUTE_LOCKED;
        }
        mappings.insert(
            destination,
            Mapping {
                base: destination,
                size,
                state: STATE_STACK,
                permissions: READ | WRITE,
                attributes: 0,
                label: "stack alias".into(),
            },
        );
        let mut aliases = self.stack_aliases.clone();
        aliases.insert(destination, StackAlias { source, size });
        self.mappings = mappings;
        self.stack_aliases = aliases;
        Ok(())
    }

    /// UnmapMemory for a whole MapMemory alias: the destination must be the
    /// exact alias of `source` with `size`. The alias mapping is removed and
    /// the source returns to read-write and unlocked, re-merged with its
    /// neighbors. Pages stay in canonical source storage, so no data moves.
    fn unmap_stack_alias_unsynced(
        &mut self,
        destination: u64,
        source: u64,
        size: u64,
    ) -> Result<(), MapMemoryError> {
        self.flush_tlb();
        self.clear_exclusive();
        if !destination.is_multiple_of(PAGE_SIZE) || !source.is_multiple_of(PAGE_SIZE) {
            return Err(MapMemoryError::InvalidAddress);
        }
        if size == 0 || !size.is_multiple_of(PAGE_SIZE) {
            return Err(MapMemoryError::InvalidSize);
        }
        if self.stack_aliases.get(&destination) != Some(&StackAlias { source, size }) {
            return Err(MapMemoryError::InvalidCurrentMemory);
        }
        let mut mappings = self.mappings.clone();
        mappings.remove(&destination);
        let source_end = source + size;
        for (_, mapping) in mappings.range_mut(source..source_end) {
            mapping.permissions = READ | WRITE;
            mapping.attributes = 0;
        }
        Self::merge_mappings(&mut mappings, source, source_end);
        self.mappings = mappings;
        self.stack_aliases.remove(&destination);
        Ok(())
    }

    /// Merge adjacent mappings touching [start, end) whose state, permissions,
    /// attributes and label are identical (undoing a split).
    fn merge_mappings(mappings: &mut BTreeMap<u64, Mapping>, start: u64, end: u64) {
        let first = mappings
            .range(..start)
            .next_back()
            .filter(|(_, mapping)| mapping.end() == start)
            .map_or(start, |(&base, _)| base);
        let keys: Vec<u64> = mappings.range(first..=end).map(|(&base, _)| base).collect();
        let mut current: Option<u64> = None;
        for base in keys {
            if let Some(previous) = current {
                let (left, right) = (&mappings[&previous], &mappings[&base]);
                if left.end() == base
                    && left.state == right.state
                    && left.permissions == right.permissions
                    && left.attributes == right.attributes
                    && left.label == right.label
                {
                    let extra = right.size;
                    mappings.remove(&base);
                    mappings
                        .get_mut(&previous)
                        .expect("previous mapping was found above")
                        .size += extra;
                    continue;
                }
            }
            current = Some(base);
        }
    }

    /// Track one page-aligned range of the shared file by file offset.
    /// A different watch, releasing any covered pages or dropping the
    /// memory invalidates the old token. Check strong_count without
    /// upgrading the weak reference. Only the backing store may own it.
    /// This tracks page identity, not guest mappings or byte contents.
    #[cfg(target_os = "linux")]
    pub fn watch_shared_pages(&self, offset: u64, size: u64) -> Option<std::sync::Weak<()>> {
        self.pages
            .host
            .watch_pages(offset, offset.checked_add(size)?)
    }

    /// The file backing guest range `[address, address + length)` and the
    /// range's offset in it, when every page of it is mapped and their
    /// backing pages are contiguous: a device can then share the range
    /// in place (on Linux, through a udmabuf of the file). None otherwise,
    /// or on hosts without such a file.
    pub fn shared_span(&self, address: u64, length: u64) -> Option<(i32, u64)> {
        let file = self.pages.host.shared_file()?;
        let start = address & !(PAGE_SIZE - 1);
        let end = address
            .checked_add(length.max(1))?
            .checked_next_multiple_of(PAGE_SIZE)?;
        let mut first = None;
        let mut page = start;
        while page < end {
            let mapping = self.mapping_at(page)?;
            let mapping_end = mapping.end() & !(PAGE_SIZE - 1);
            if mapping.state == STATE_FREE || mapping_end <= page {
                return None;
            }
            // Within a run of mapped pages and between alias boundaries,
            // guest and backing addresses advance together.
            let (backing, span_end) = self.backing_span(page, end.min(mapping_end));
            let initial = *first.get_or_insert(backing);
            if backing != initial + (page - start) {
                return None;
            }
            page = span_end;
        }
        Some((file, first? + (address - start)))
    }

    /// Backing address and the end of a span before the next alias boundary.
    fn backing_span(&self, address: u64, end: u64) -> (u64, u64) {
        match self.stack_aliases.range(..=address).next_back() {
            Some((&start, alias)) if address < start + alias.size => (
                alias.source + (address - start),
                end.min(start + alias.size),
            ),
            _ => {
                let next = self.stack_aliases.range(address..end).next();
                (address, next.map_or(end, |(&start, _)| start))
            }
        }
    }

    fn backing_page(&self, page: u64) -> u64 {
        if let Some((&destination, alias)) = self.stack_aliases.range(..=page).next_back()
            && page < destination + alias.size
        {
            return alias.source + (page - destination);
        }
        page
    }

    fn reject_active_alias_mutation(
        &self,
        address: u64,
        end: u64,
        operation: &str,
    ) -> Result<(), Trap> {
        if self.stack_aliases.iter().any(|(&destination, alias)| {
            (address < destination + alias.size && destination < end)
                || (address < alias.source + alias.size && alias.source < end)
        }) {
            return Err(Trap::InvalidState {
                message: format!(
                    "{operation} overlaps an active MapMemory source or destination; alias teardown is unsupported"
                ),
            });
        }
        Ok(())
    }

    fn protect_translated_code_unsynced(&mut self, base: u64, size: u64) -> Result<(), Trap> {
        self.flush_tlb();
        // Layout changes conservatively end any reservation (spurious STXR
        // failure is permitted), even if the request is later rejected.
        self.clear_exclusive();
        let end = self.range_end(base, size, "protect translated code")?;
        self.translated_ranges.push((base, end));
        Ok(())
    }

    pub fn query(&self, address: u64) -> Mapping {
        if address >= self.address_space_end {
            return Mapping {
                base: self.address_space_end,
                size: 0u64.wrapping_sub(self.address_space_end),
                state: STATE_INACCESSIBLE,
                permissions: 0,
                attributes: 0,
                label: "outside address space".into(),
            };
        }
        if let Some((_, mapping)) = self.mappings.range(..=address).next_back()
            && address < mapping.end()
        {
            return mapping.clone();
        }
        let start = self
            .mappings
            .range(..=address)
            .next_back()
            .map_or(0, |(_, m)| m.end());
        let end = self
            .mappings
            .range(address..)
            .next()
            .map_or(self.address_space_end, |(base, _)| *base);
        Mapping {
            base: start,
            size: end - start,
            state: STATE_FREE,
            permissions: 0,
            attributes: 0,
            label: "unmapped".into(),
        }
    }

    fn validate_access(&self, address: u64, size: usize, mask: u8) -> Result<(), Trap> {
        let access = match mask {
            WRITE => "write",
            EXECUTE => "execute",
            _ => "read",
        };
        let end = self.range_end(address, size as u64, access)?;
        let mut cursor = address;
        while cursor < end {
            let Some(mapping) = self.mapping_at(cursor).filter(|mapping| {
                mapping.state != STATE_FREE && mapping.permissions & mask == mask
            }) else {
                return Err(Trap::MemoryFault {
                    address: cursor,
                    access: access.into(),
                });
            };
            cursor = mapping.end().min(end);
        }
        if mask == WRITE
            && self
                .translated_ranges
                .iter()
                .any(|(start, stop)| address < *stop && *start < end)
        {
            return Err(Trap::InvalidState {
                message: format!("self-modifying translated code at {address:#x} is unsupported"),
            });
        }
        if mask == WRITE {
            // Virtual permissions belong to the address used by the guest,
            // but translated-code protection also follows physical backing.
            for (&destination, alias) in self.stack_aliases.range(..end) {
                let overlap_start = address.max(destination);
                let overlap_end = end.min(destination + alias.size);
                if overlap_start < overlap_end {
                    let backing_start = alias.source + (overlap_start - destination);
                    let backing_end = alias.source + (overlap_end - destination);
                    if self
                        .translated_ranges
                        .iter()
                        .any(|(start, stop)| backing_start < *stop && *start < backing_end)
                    {
                        return Err(Trap::InvalidState {
                            message: format!(
                                "self-modifying translated code through alias at {address:#x} is unsupported"
                            ),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// The TLB hit is inlined into callers; everything else is out of line.
    #[inline(always)]
    pub fn read(&self, address: u64, out: &mut [u8]) -> Result<(), Trap> {
        if let Some((slot, offset)) = self.fast_page(address, out.len(), READ) {
            out.copy_from_slice(&self.tlb_page(slot)[offset..offset + out.len()]);
            return Ok(());
        }
        self.read_slow(address, out)
    }

    /// Whether the readable bytes at `address` equal `expected`, compared
    /// in place (host-side change checks of large guest buffers).
    pub fn equals(&self, address: u64, mut expected: &[u8]) -> Result<bool, Trap> {
        self.validate_access(address, expected.len(), READ)?;
        for bytes in self.readable_spans(address, expected.len()) {
            let (prefix, rest) = expected.split_at(bytes.len());
            if bytes != prefix {
                return Ok(false);
            }
            expected = rest;
        }
        Ok(true)
    }

    #[cold]
    #[inline(never)]
    fn read_slow(&self, address: u64, mut out: &mut [u8]) -> Result<(), Trap> {
        self.validate_access(address, out.len(), READ)?;
        for bytes in self.readable_spans(address, out.len()) {
            let (prefix, rest) = out.split_at_mut(bytes.len());
            prefix.copy_from_slice(bytes);
            out = rest;
        }
        Ok(())
    }

    /// Visit a validated range in contiguous physical spans. Backing
    /// changes at alias boundaries and may be split by the host mapping.
    fn readable_spans(&self, mut address: u64, length: usize) -> impl Iterator<Item = &[u8]> {
        let end = address + length as u64;
        std::iter::from_fn(move || {
            if address == end {
                return None;
            }
            let (backing, stop) = self.backing_span(address, end);
            let bytes = self
                .pages
                .host
                .physical_read_span(backing, (stop - address) as usize);
            address += bytes.len() as u64;
            Some(bytes)
        })
    }

    #[inline]
    pub fn check_execute(&self, address: u64, size: usize) -> Result<(), Trap> {
        if self.fast_page(address, size, EXECUTE).is_some() {
            return Ok(());
        }
        self.validate_access(address, size, EXECUTE)
    }

    /// Check read permission without sampling the bytes. A caller that then
    /// performs an atomic guest access must keep mappings stable until it
    /// finishes. Another core may be changing the word during the check.
    pub fn check_read(&self, address: u64, size: usize) -> Result<(), Trap> {
        if size <= PAGE_SIZE as usize && self.fast_page(address, size, READ).is_some() {
            return Ok(());
        }
        self.validate_access(address, size, READ)
    }

    /// Atomic kernel writes use the canonical physical mapping. The
    /// worker view hides write-only memory and write-protects whole
    /// pages that contain even a few bytes of translated code.
    #[allow(unsafe_code)]
    fn writable_atomic_word(
        &mut self,
        address: u64,
    ) -> Result<&std::sync::atomic::AtomicU32, Trap> {
        if !address.is_multiple_of(4) {
            return Err(Trap::MemoryFault {
                address,
                access: "unaligned atomic word".into(),
            });
        }
        self.check_write(address, 4)?;
        let offset = address % PAGE_SIZE;
        let page = address - offset;
        let backing = self.backing_page(page);
        self.clear_reservation_for_write(backing + offset, 4);
        if self.pages.resident.insert(backing) {
            self.tlb[(page / PAGE_SIZE) as usize % TLB_ENTRIES].set(EMPTY_TLB_ENTRY);
        }
        #[cfg(windows)]
        self.pages.host.prepare_physical_page(backing);
        let ptr = (self.pages.host.page_address(backing) + offset as usize) as *mut u32;
        // SAFETY: an aligned word cannot cross its validated page. The
        // writable physical mapping is live for this borrow of Memory.
        // Workers access the same synchronization word atomically.
        Ok(unsafe { std::sync::atomic::AtomicU32::from_ptr(ptr) })
    }

    /// Publish a mutex handoff without requiring read permission.
    pub fn store_atomic_u32(&mut self, address: u64, value: u32) -> Result<(), Trap> {
        self.writable_atomic_word(address)?
            .store(value.to_le(), std::sync::atomic::Ordering::SeqCst);
        Ok(())
    }

    /// Replace a synchronization word if it still holds the expected
    /// value. Return the word observed, including on contention.
    pub fn compare_exchange_atomic_u32(
        &mut self,
        address: u64,
        expected: u32,
        desired: u32,
    ) -> Result<u32, Trap> {
        use std::sync::atomic::Ordering::SeqCst;
        self.check_read(address, 4)?;
        let observed = self.writable_atomic_word(address)?.compare_exchange(
            expected.to_le(),
            desired.to_le(),
            SeqCst,
            SeqCst,
        );
        Ok(u32::from_le(match observed {
            Ok(old) | Err(old) => old,
        }))
    }

    /// Preflight a bounded write before a non-memory service state change. The
    /// caller must keep the single-thread mapping state unchanged until write.
    pub fn check_write(&self, address: u64, size: usize) -> Result<(), Trap> {
        self.validate_access(address, size, WRITE)
    }

    #[inline(always)]
    pub fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), Trap> {
        if let Some((slot, offset)) = self.fast_store(address, bytes.len()) {
            self.note_fast_store(address, bytes.len());
            self.tlb_page_mut(slot)[offset..offset + bytes.len()].copy_from_slice(bytes);
            return Ok(());
        }
        self.write_slow(address, bytes)
    }

    #[cold]
    #[inline(never)]
    fn write_slow(&mut self, address: u64, bytes: &[u8]) -> Result<(), Trap> {
        // Validate the entire write first, so a fault cannot leave a partial store.
        self.validate_access(address, bytes.len(), WRITE)?;
        self.write_pages(address, bytes);
        Ok(())
    }

    /// One LSE CAS step in the prototype's single-guest-thread memory model.
    ///
    /// Arm DDI0557A.b B1.1 requires natural alignment and both read and write
    /// permission checks even when the comparison fails. Validate everything
    /// before exposing an observed value or changing memory. Failed comparisons
    /// leave memory alone, one of the architecturally permitted behaviors.
    ///
    /// Exclusive `&mut Memory` access and the absence of a guest scheduler make
    /// this indivisible to the sole guest thread. The fences conservatively
    /// honor encoded acquire/release bits, including stronger ordering for zero
    /// register forms; they do not make this a concurrent guest-memory engine.
    pub fn compare_exchange_single_thread(
        &mut self,
        address: u64,
        bytes: u8,
        expected: u64,
        desired: u64,
        acquire: bool,
        release: bool,
    ) -> Result<u64, Trap> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return Err(Trap::InvalidState {
                message: format!("unsupported CAS element size {bytes}"),
            });
        }
        if !address.is_multiple_of(u64::from(bytes)) {
            return Err(Trap::MemoryFault {
                address,
                access: format!("unaligned {bytes}-byte atomic compare-and-swap"),
            });
        }
        let len = usize::from(bytes);
        let mask = u64::MAX >> (64 - bytes * 8);
        if let Some((slot, offset)) = self.fast_rmw(address, len) {
            let mut encoded = [0; 8];
            encoded[..len].copy_from_slice(&self.tlb_page(slot)[offset..offset + len]);
            let observed = u64::from_le_bytes(encoded);
            if observed == expected & mask {
                if release {
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                }
                self.note_fast_store(address, len);
                self.tlb_page_mut(slot)[offset..offset + len]
                    .copy_from_slice(&desired.to_le_bytes()[..len]);
            }
            if acquire {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            }
            return Ok(observed);
        }
        self.validate_access(address, len, READ)?;
        // Check WRITE separately so translated-code protection also applies.
        self.validate_access(address, len, WRITE)?;
        let mut encoded = [0; 8];
        self.read(address, &mut encoded[..len])?;
        let observed = u64::from_le_bytes(encoded);
        if observed == expected & mask {
            if release {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            }
            // All fallible checks are complete before committing this store.
            self.write_pages(address, &desired.to_le_bytes()[..len]);
        }
        if acquire {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        }
        Ok(observed)
    }

    /// One LSE LDADD step, returning the old value after an unconditional store.
    ///
    /// Arm DDI0557A.b B1.1 and B11.1.5-.7 require natural alignment and both
    /// READ and WRITE permissions, including zero addends and STADD aliases.
    /// Check the entire span and translated-code protection before observing
    /// data or committing a store. Integers use the prototype's little-endian
    /// memory model; arithmetic wraps at the selected element width.
    /// <https://documentation-service.arm.com/static/5fb7d32fd77dd807b9a80c61>
    ///
    /// The emitter supplies effective acquire (encoded A && Rt != 31) and
    /// encoded release R. Exclusive &mut Memory access with one guest thread
    /// makes this indivisible to that thread. The fences do not implement a
    /// concurrent guest-memory model, scheduler, or exclusive monitor.
    pub fn fetch_add_single_thread(
        &mut self,
        address: u64,
        bytes: u8,
        addend: u64,
        acquire: bool,
        release: bool,
    ) -> Result<u64, Trap> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return Err(Trap::InvalidState {
                message: format!("unsupported LDADD element size {bytes}"),
            });
        }
        if !address.is_multiple_of(u64::from(bytes)) {
            return Err(Trap::MemoryFault {
                address,
                access: format!("unaligned {bytes}-byte atomic fetch-add"),
            });
        }
        let len = usize::from(bytes);
        let mask = u64::MAX >> (64 - bytes * 8);
        if let Some((slot, offset)) = self.fast_rmw(address, len) {
            let mut encoded = [0; 8];
            encoded[..len].copy_from_slice(&self.tlb_page(slot)[offset..offset + len]);
            let observed = u64::from_le_bytes(encoded);
            let updated = observed.wrapping_add(addend) & mask;
            if release {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            }
            self.note_fast_store(address, len);
            self.tlb_page_mut(slot)[offset..offset + len]
                .copy_from_slice(&updated.to_le_bytes()[..len]);
            if acquire {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
            }
            return Ok(observed);
        }
        self.validate_access(address, len, READ)?;
        // WRITE must be checked separately so translated-code protection applies.
        self.validate_access(address, len, WRITE)?;
        let mut encoded = [0; 8];
        self.read(address, &mut encoded[..len])?;
        let observed = u64::from_le_bytes(encoded);
        let updated = observed.wrapping_add(addend) & mask;
        if release {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        // Even add-zero is an RMW. All fallible checks precede its store.
        self.write_pages(address, &updated.to_le_bytes()[..len]);
        if acquire {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        }
        Ok(observed)
    }

    /// LSE LD<op>/SWP read-modify-write on a single PE. Returns the old value.
    pub fn atomic_rmw_single_thread(
        &mut self,
        address: u64,
        bytes: u8,
        op: AtomicOp,
        operand: u64,
        acquire: bool,
        release: bool,
    ) -> Result<u64, Trap> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return Err(Trap::InvalidState {
                message: format!("unsupported atomic element size {bytes}"),
            });
        }
        if !address.is_multiple_of(u64::from(bytes)) {
            return Err(Trap::MemoryFault {
                address,
                access: format!("unaligned {bytes}-byte atomic {op:?}"),
            });
        }
        let len = usize::from(bytes);
        let fast = self.fast_rmw(address, len);
        if fast.is_none() {
            self.validate_access(address, len, READ)?;
            self.validate_access(address, len, WRITE)?;
        }
        let mut encoded = [0; 8];
        match fast {
            Some((slot, offset)) => {
                encoded[..len].copy_from_slice(&self.tlb_page(slot)[offset..offset + len])
            }
            None => self.read(address, &mut encoded[..len])?,
        }
        let observed = u64::from_le_bytes(encoded);
        let bits = u32::from(bytes) * 8;
        let mask = u64::MAX >> (64 - bits);
        let operand = operand & mask;
        let signed = |value: u64| crate::cpu::sign_extend(value, bytes * 8) as i64;
        let updated = match op {
            AtomicOp::Clear => observed & !operand,
            AtomicOp::ExclusiveOr => observed ^ operand,
            AtomicOp::Set => observed | operand,
            AtomicOp::SignedMax => {
                if signed(observed) >= signed(operand) {
                    observed
                } else {
                    operand
                }
            }
            AtomicOp::SignedMin => {
                if signed(observed) <= signed(operand) {
                    observed
                } else {
                    operand
                }
            }
            AtomicOp::UnsignedMax => observed.max(operand),
            AtomicOp::UnsignedMin => observed.min(operand),
            AtomicOp::Swap => operand,
        } & mask;
        if release {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        match fast {
            Some((slot, offset)) => {
                self.note_fast_store(address, len);
                self.tlb_page_mut(slot)[offset..offset + len]
                    .copy_from_slice(&updated.to_le_bytes()[..len]);
            }
            None => self.write_pages(address, &updated.to_le_bytes()[..len]),
        }
        if acquire {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        }
        Ok(observed)
    }

    /// LDAPR/B/H is an ordered read, not a read-modify-write operation.
    ///
    /// This prototype uses baseline natural alignment for ordered accesses;
    /// FEAT_LSE2/nAA alignment relaxation is not modeled. READ permission is
    /// sufficient. The acquire fence is conservatively stronger than RCpc in
    /// this one-guest-thread engine, including when the result is discarded.
    pub fn load_acquire_rcpc_single_thread(&self, address: u64, bytes: u8) -> Result<u64, Trap> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return Err(Trap::InvalidState {
                message: format!("unsupported LDAPR element size {bytes}"),
            });
        }
        if !address.is_multiple_of(u64::from(bytes)) {
            return Err(Trap::MemoryFault {
                address,
                access: format!("unaligned {bytes}-byte LDAPR without LSE2 alignment relaxation"),
            });
        }
        let mut encoded = [0; 8];
        self.read(address, &mut encoded[..usize::from(bytes)])?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        Ok(u64::from_le_bytes(encoded))
    }

    /// LDAR/B/H is an RCsc acquire read, distinct from LDAPR's RCpc acquire.
    ///
    /// Both currently perform a successful read followed by a conservative
    /// host acquire fence in this single-guest-thread engine. Keeping separate
    /// helpers preserves the architectural distinction; these fences alone
    /// are not a concurrent guest RCsc memory model. The fence is conservative
    /// for Rt == 31, whose discarded read need not carry acquire ordering.
    /// Baseline natural alignment
    /// is enforced, without FEAT_LSE2/nAA relaxation. Only READ permission is
    /// required, and even a discarded result must perform and validate the read.
    pub fn load_acquire_rcsc_single_thread(&self, address: u64, bytes: u8) -> Result<u64, Trap> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return Err(Trap::InvalidState {
                message: format!("unsupported LDAR element size {bytes}"),
            });
        }
        if !address.is_multiple_of(u64::from(bytes)) {
            return Err(Trap::MemoryFault {
                address,
                access: format!("unaligned {bytes}-byte LDAR without LSE2 alignment relaxation"),
            });
        }
        let mut encoded = [0; 8];
        self.read(address, &mut encoded[..usize::from(bytes)])?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        Ok(u64::from_le_bytes(encoded))
    }

    /// STLR/B/H is a WRITE-only ordered store in the single-guest-thread model.
    /// As with LDAPR, baseline natural alignment is enforced; FEAT_LSE2/nAA
    /// alignment relaxation is not modeled. All span/permission/code-protection
    /// checks precede the release fence and the store, so faults change nothing.
    pub fn store_release_single_thread(
        &mut self,
        address: u64,
        bytes: u8,
        value: u64,
    ) -> Result<(), Trap> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return Err(Trap::InvalidState {
                message: format!("unsupported STLR element size {bytes}"),
            });
        }
        if !address.is_multiple_of(u64::from(bytes)) {
            return Err(Trap::MemoryFault {
                address,
                access: format!("unaligned {bytes}-byte STLR without LSE2 alignment relaxation"),
            });
        }
        let len = usize::from(bytes);
        self.validate_access(address, len, WRITE)?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        self.write_pages(address, &value.to_le_bytes()[..len]);
        Ok(())
    }

    /// LDXR/LDAXR B/H/W/X: a read that marks the local exclusive monitor.
    ///
    /// Arm ARM DDI0487 C6.2 (LDXR/LDAXR) and B2.9: exclusive accesses require
    /// natural alignment even with FEAT_LSE2, and need only READ permission.
    /// A faulting access leaves the previous monitor state unchanged. The
    /// acquire fence is conservative in this single-guest-thread engine.
    pub fn load_exclusive_single_thread(
        &mut self,
        address: u64,
        bytes: u8,
        acquire: bool,
    ) -> Result<u64, Trap> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return Err(Trap::InvalidState {
                message: format!("unsupported exclusive load element size {bytes}"),
            });
        }
        if !address.is_multiple_of(u64::from(bytes)) {
            return Err(Trap::MemoryFault {
                address,
                access: format!("unaligned {bytes}-byte load-exclusive"),
            });
        }
        let mut encoded = [0; 8];
        self.read(address, &mut encoded[..usize::from(bytes)])?;
        let page = address & !(PAGE_SIZE - 1);
        self.exclusive = Some(ExclusiveReservation {
            address,
            backing: self.backing_page(page) + (address - page),
            bytes,
        });
        if acquire {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        }
        Ok(u64::from_le_bytes(encoded))
    }

    /// STXR/STLXR B/H/W/X. Returns `Ok(true)` when the store was performed
    /// (status 0) and `Ok(false)` when it was not (status 1).
    ///
    /// Follows AArch64.ExclusiveMonitorsPass in DDI0487: alignment is checked
    /// first and faults regardless of monitor state; a store whose address and
    /// size do not match the reservation fails without a permission check
    /// (mismatched sizes are CONSTRAINED UNPREDICTABLE, and failing is one
    /// permitted outcome); a matching store checks WRITE permission and
    /// translated-code protection before committing. A fault leaves memory and
    /// the monitor untouched. Every completed STXR leaves the monitor open.
    pub fn store_exclusive_single_thread(
        &mut self,
        address: u64,
        bytes: u8,
        value: u64,
        release: bool,
    ) -> Result<bool, Trap> {
        if !matches!(bytes, 1 | 2 | 4 | 8) {
            return Err(Trap::InvalidState {
                message: format!("unsupported exclusive store element size {bytes}"),
            });
        }
        if !address.is_multiple_of(u64::from(bytes)) {
            return Err(Trap::MemoryFault {
                address,
                access: format!("unaligned {bytes}-byte store-exclusive"),
            });
        }
        let passes = matches!(
            self.exclusive,
            Some(r) if r.address == address && r.bytes == bytes
        );
        if !passes {
            self.exclusive = None;
            return Ok(false);
        }
        let len = usize::from(bytes);
        if let Some((slot, offset)) = self.fast_store(address, len) {
            self.exclusive = None;
            if release {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            }
            self.tlb_page_mut(slot)[offset..offset + len]
                .copy_from_slice(&value.to_le_bytes()[..len]);
            return Ok(true);
        }
        self.validate_access(address, len, WRITE)?;
        self.exclusive = None;
        if release {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }
        self.write_pages(address, &value.to_le_bytes()[..len]);
        Ok(true)
    }

    /// Loader-only initialization; it still requires every byte to be mapped.
    pub fn initialize(&mut self, address: u64, bytes: &[u8]) -> Result<(), Trap> {
        let end = self.range_end(address, bytes.len() as u64, "initialize")?;
        let mut cursor = address;
        while cursor < end {
            let mapping = self.query(cursor);
            if mapping.state == STATE_FREE {
                return Err(Trap::MemoryFault {
                    address: cursor,
                    access: "initialize unmapped region".into(),
                });
            }
            cursor = mapping.end().min(end);
        }
        self.write_pages(address, bytes);
        Ok(())
    }

    fn write_pages(&mut self, mut address: u64, mut bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let offset = address % PAGE_SIZE;
        if bytes.len() as u64 <= PAGE_SIZE - offset {
            let page = address - offset;
            let backing = self.backing_page(page);
            self.clear_reservation_for_write(backing + offset, bytes.len());
            if self.pages.resident.insert(backing) {
                self.tlb[(page / PAGE_SIZE) as usize % TLB_ENTRIES].set(EMPTY_TLB_ENTRY);
            }
            let target = self.pages.host.page_mut(backing);
            target[offset as usize..offset as usize + bytes.len()].copy_from_slice(bytes);
            return;
        }
        let end = address + bytes.len() as u64;
        while !bytes.is_empty() {
            let (backing, span_end) = self.backing_span(address, end);
            let (span, remaining) = bytes.split_at((span_end - address) as usize);
            self.write_backing_span(address, backing, span);
            address = span_end;
            bytes = remaining;
        }
    }

    /// Writes through an alias invalidate the same reservation.
    fn clear_reservation_for_write(&mut self, backing: u64, length: usize) {
        if let Some(reservation) = self.exclusive
            && backing < reservation.backing + u64::from(reservation.bytes)
            && reservation.backing < backing + length as u64
        {
            self.exclusive = None;
        }
    }

    /// Record newly written pages and copy one uninterrupted backing range.
    fn write_backing_span(&mut self, address: u64, backing: u64, bytes: &[u8]) {
        self.clear_reservation_for_write(backing, bytes.len());
        let start = address & !(PAGE_SIZE - 1);
        let backing_start = backing & !(PAGE_SIZE - 1);
        let end = address + bytes.len() as u64;
        let pages = (end - start).div_ceil(PAGE_SIZE);
        let first = backing_start / PAGE_SIZE;
        let end_page = first + pages;
        for word in first / 64..=(end_page - 1) / 64 {
            let mask = ResidentPages::mask(word, first, end_page);
            let added = self.pages.resident.mark(word, mask);
            // These guest pages may be cached read-only until first written.
            for page in ResidentPages::pages(word, added) {
                let guest = start / PAGE_SIZE + (page - first);
                self.tlb[guest as usize % TLB_ENTRIES].set(EMPTY_TLB_ENTRY);
            }
        }
        self.pages.host.write_physical(backing, bytes);
    }

    fn unmap_exact_unsynced(&mut self, base: u64, size: u64) -> Result<(), Trap> {
        self.flush_tlb();
        // Layout changes conservatively end any reservation (spurious STXR
        // failure is permitted), even if the request is later rejected.
        self.clear_exclusive();
        let mapping = self.mappings.get(&base).ok_or_else(|| Trap::InvalidState {
            message: "unmap requires an existing exact mapping".into(),
        })?;
        if mapping.size != size {
            return Err(Trap::InvalidState {
                message: "unmap size does not match the existing mapping".into(),
            });
        }
        self.reject_active_alias_mutation(base, mapping.end(), "unmap")?;
        self.mappings.remove(&base);
        Ok(())
    }

    fn resize_heap_unsynced(
        &mut self,
        base: u64,
        old_size: u64,
        new_size: u64,
    ) -> Result<(), Trap> {
        self.flush_tlb();
        // Layout changes conservatively end any reservation (spurious STXR
        // failure is permitted), even if the request is later rejected.
        self.clear_exclusive();
        let old_end = self.range_end(base, old_size, "resize heap")?;
        let new_end = self.range_end(base, new_size, "resize heap")?;
        if !base.is_multiple_of(PAGE_SIZE)
            || !old_size.is_multiple_of(PAGE_SIZE)
            || !new_size.is_multiple_of(PAGE_SIZE)
        {
            return Err(Trap::InvalidState {
                message: "heap must be page aligned".into(),
            });
        }
        let mut cursor = base;
        while cursor < old_end {
            let mapping = self.query(cursor);
            if mapping.state != STATE_NORMAL || mapping.base < base || mapping.end() > old_end {
                return Err(Trap::InvalidState {
                    message: "heap range contains an unexpected mapping".into(),
                });
            }
            cursor = mapping.end();
        }
        if new_size > old_size {
            self.map_unsynced(
                old_end,
                new_size - old_size,
                READ | WRITE,
                STATE_NORMAL,
                "heap",
            )?;
        } else if new_size < old_size {
            // Growth and an unchanged/retained prefix do not discard backing.
            // Keep the existing non-alias permission policy; reject only the
            // removed tail if it intersects either side of a live alias.
            self.reject_active_alias_mutation(new_end, old_end, "shrink heap")?;
            self.split_at(new_end);
            self.split_at(old_end);
            self.mappings
                .retain(|start, _| *start < new_end || *start >= old_end);
            self.pages.host.release(new_end, old_end);
            self.pages.forget(new_end, old_end);
        }
        Ok(())
    }

    /// Lock a range for a kernel object (transfer memory, code memory):
    /// every page must be in one of `states`, have exactly `required`
    /// permissions and no attributes. On success the owner's permissions
    /// become `permissions` and `attribute` is set. Returns false, changing
    /// nothing, when the range does not meet the requirements.
    fn lock_range_unsynced(
        &mut self,
        address: u64,
        size: u64,
        states: &[u32],
        required: u8,
        permissions: u8,
        attribute: u32,
    ) -> Result<bool, Trap> {
        self.flush_tlb();
        self.clear_exclusive();
        if !address.is_multiple_of(PAGE_SIZE) || size == 0 || !size.is_multiple_of(PAGE_SIZE) {
            return Ok(false);
        }
        let Ok(end) = self.range_end(address, size, "lock") else {
            return Ok(false);
        };
        let mut cursor = address;
        while cursor < end {
            let mapping = self.query(cursor);
            if !states.contains(&mapping.state)
                || mapping.permissions != required
                || mapping.attributes != 0
            {
                return Ok(false);
            }
            cursor = mapping.end().min(end);
        }
        self.reject_active_alias_mutation(address, end, "lock")?;
        self.split_at(address);
        self.split_at(end);
        for (_, mapping) in self.mappings.range_mut(address..end) {
            mapping.permissions = permissions;
            mapping.attributes |= attribute;
        }
        Ok(true)
    }

    /// Reverse [`Memory::lock_range`]: every page must carry `attribute`;
    /// it is cleared and the owner's permissions become `permissions`.
    fn unlock_range_unsynced(
        &mut self,
        address: u64,
        size: u64,
        attribute: u32,
        permissions: u8,
    ) -> Result<(), Trap> {
        self.flush_tlb();
        self.clear_exclusive();
        let end = self.range_end(address, size, "unlock")?;
        let mut cursor = address;
        while cursor < end {
            let mapping = self.query(cursor);
            if mapping.attributes & attribute != attribute {
                return Err(Trap::InvalidState {
                    message: format!("unlock of {address:#x}+{size:#x} found an unlocked page"),
                });
            }
            cursor = mapping.end().min(end);
        }
        self.split_at(address);
        self.split_at(end);
        for (_, mapping) in self.mappings.range_mut(address..end) {
            mapping.permissions = permissions;
            mapping.attributes &= !attribute;
        }
        Ok(())
    }

    fn split_at(&mut self, point: u64) {
        Self::split_mapping_at(&mut self.mappings, point);
    }

    fn split_mapping_at(mappings: &mut BTreeMap<u64, Mapping>, point: u64) {
        let containing = mappings.range(..point).next_back().map(|(_, m)| m.clone());
        if let Some(mut left) = containing
            && point < left.end()
        {
            let mut right = left.clone();
            right.base = point;
            right.size = left.end() - point;
            left.size = point - left.base;
            mappings.insert(left.base, left);
            mappings.insert(right.base, right);
        }
    }

    fn set_permissions_unsynced(
        &mut self,
        address: u64,
        size: u64,
        permissions: u8,
    ) -> Result<(), Trap> {
        self.flush_tlb();
        // Layout changes conservatively end any reservation (spurious STXR
        // failure is permitted), even if the request is later rejected.
        self.clear_exclusive();
        if !address.is_multiple_of(PAGE_SIZE)
            || size == 0
            || !size.is_multiple_of(PAGE_SIZE)
            || permissions & !7 != 0
        {
            return Err(Trap::InvalidState {
                message: "invalid permission range".into(),
            });
        }
        let end = self.range_end(address, size, "permissions")?;
        self.reject_active_alias_mutation(address, end, "change permissions")?;
        let mut cursor = address;
        let mut unchanged = true;
        while cursor < end {
            let mapping = self.query(cursor);
            if mapping.state == STATE_FREE {
                return Err(Trap::MemoryFault {
                    address: cursor,
                    access: "permissions".into(),
                });
            }
            unchanged &= mapping.permissions == permissions;
            cursor = mapping.end().min(end);
        }
        if unchanged {
            return Ok(());
        }
        self.split_at(address);
        self.split_at(end);
        for (_, mapping) in self.mappings.range_mut(address..end) {
            mapping.permissions = permissions;
        }
        Ok(())
    }

    fn set_attributes_unsynced(
        &mut self,
        address: u64,
        size: u64,
        mask: u32,
        value: u32,
    ) -> Result<(), Trap> {
        self.flush_tlb();
        // Layout changes conservatively end any reservation (spurious STXR
        // failure is permitted), even if the request is later rejected.
        self.clear_exclusive();
        // Uncached (8) toggles; PermissionLocked (0x10) may only be set. A
        // locked range is then refused by SetMemoryPermission, which accepts
        // only unattributed mappings. Unlocking is never permitted.
        if mask & !(8 | ATTRIBUTE_PERMISSION_LOCKED) != 0
            || value & !mask != 0
            || (mask & ATTRIBUTE_PERMISSION_LOCKED != 0 && value & ATTRIBUTE_PERMISSION_LOCKED == 0)
        {
            return Err(Trap::InvalidState {
                message: "unsupported memory attribute mask".into(),
            });
        }
        if !address.is_multiple_of(PAGE_SIZE) || size == 0 || !size.is_multiple_of(PAGE_SIZE) {
            return Err(Trap::InvalidState {
                message: "invalid attribute range".into(),
            });
        }
        let end = self.range_end(address, size, "attributes")?;
        self.reject_active_alias_mutation(address, end, "change attributes")?;
        let mut cursor = address;
        let mut unchanged = true;
        while cursor < end {
            let mapping = self.query(cursor);
            if mapping.state == STATE_FREE {
                return Err(Trap::MemoryFault {
                    address: cursor,
                    access: "attributes".into(),
                });
            }
            unchanged &= mapping.attributes & mask == value;
            cursor = mapping.end().min(end);
        }
        if unchanged {
            return Ok(());
        }
        self.split_at(address);
        self.split_at(end);
        for (_, mapping) in self.mappings.range_mut(address..end) {
            mapping.attributes = (mapping.attributes & !mask) | value;
        }
        Ok(())
    }

    #[inline(always)]
    pub fn read_u8(&self, address: u64) -> Result<u8, Trap> {
        let mut b = [0; 1];
        self.read(address, &mut b)?;
        Ok(b[0])
    }
    #[inline(always)]
    pub fn read_u16(&self, address: u64) -> Result<u16, Trap> {
        let mut b = [0; 2];
        self.read(address, &mut b)?;
        Ok(u16::from_le_bytes(b))
    }
    #[inline(always)]
    pub fn read_u32(&self, address: u64) -> Result<u32, Trap> {
        let mut b = [0; 4];
        self.read(address, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    #[inline(always)]
    pub fn read_u64(&self, address: u64) -> Result<u64, Trap> {
        let mut b = [0; 8];
        self.read(address, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    /// Generated code's loads and stores: straight through the guest view,
    /// where the guest's permissions are host page protections (a
    /// forbidden access faults in the host; see `host_memory`). A store may
    /// leave an exclusive reservation in place, which the architecture
    /// permits for the same PE's own stores.
    #[inline(always)]
    pub fn load_u8(&self, address: u64) -> u8 {
        self.pages.host.load(address)
    }
    #[inline(always)]
    pub fn load_u16(&self, address: u64) -> u16 {
        u16::from_le(self.pages.host.load(address))
    }
    #[inline(always)]
    pub fn load_u32(&self, address: u64) -> u32 {
        u32::from_le(self.pages.host.load(address))
    }
    #[inline(always)]
    pub fn load_u64(&self, address: u64) -> u64 {
        u64::from_le(self.pages.host.load(address))
    }
    #[inline(always)]
    pub fn store_u8(&mut self, address: u64, value: u8) {
        self.pages.host.store(address, value)
    }
    #[inline(always)]
    pub fn store_u16(&mut self, address: u64, value: u16) {
        self.pages.host.store(address, value.to_le())
    }
    #[inline(always)]
    pub fn store_u32(&mut self, address: u64, value: u32) {
        self.pages.host.store(address, value.to_le())
    }
    #[inline(always)]
    pub fn store_u64(&mut self, address: u64, value: u64) {
        self.pages.host.store(address, value.to_le())
    }

    #[inline(always)]
    pub fn write_u8(&mut self, address: u64, value: u8) -> Result<(), Trap> {
        self.write(address, &[value])
    }
    #[inline(always)]
    pub fn write_u16(&mut self, address: u64, value: u16) -> Result<(), Trap> {
        self.write(address, &value.to_le_bytes())
    }
    #[inline(always)]
    pub fn write_u32(&mut self, address: u64, value: u32) -> Result<(), Trap> {
        self.write(address, &value.to_le_bytes())
    }
    #[inline(always)]
    pub fn write_u64(&mut self, address: u64, value: u64) -> Result<(), Trap> {
        self.write(address, &value.to_le_bytes())
    }
}

#[cfg(all(test, any(target_os = "linux", windows)))]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn resident_words_match_individual_pages() {
        let mut pages = ResidentPages::default();
        let mut expected = std::collections::BTreeSet::new();
        for page in [0, 63, 64, 65, 127, 129, 256, 1 << 23] {
            let addr = page * PAGE_SIZE;
            assert_eq!(pages.insert(addr), expected.insert(addr));
            assert!(!pages.insert(addr));
        }
        for (first, end) in [(63, 129), (64, 128), (0, 64), (127, 257), (5, 6)] {
            for word in first / 64..=(end - 1) / 64 {
                let added = pages.mark(word, ResidentPages::mask(word, first, end));
                let new = (first.max(word * 64)..end.min(word * 64 + 64))
                    .filter(|p| expected.insert(p * PAGE_SIZE));
                assert!(ResidentPages::pages(word, added).eq(new));
            }
            assert!(pages.iter().eq(expected.iter().copied()));
            assert_eq!(pages.count, expected.len());
        }
        for (start, end) in [
            (1, 1),
            (63, 65),
            (60, 190),
            (0, 64),
            (192, 256),
            (0, 1 << 24),
        ] {
            let before = expected.len();
            expected.retain(|addr| !(start * PAGE_SIZE..end * PAGE_SIZE).contains(addr));
            assert_eq!(
                pages.forget(start * PAGE_SIZE, end * PAGE_SIZE),
                before - expected.len()
            );
            assert!(pages.iter().eq(expected.iter().copied()));
            assert_eq!(pages.count, expected.len());
            assert!(pages.words.values().all(|bits| *bits != 0));
            for addr in (0..260).map(|p| p * PAGE_SIZE) {
                assert_eq!(pages.contains(addr), expected.contains(&addr));
            }
        }
    }

    #[test]
    #[ignore = "timing repeated scratch allocations"]
    #[cfg(target_os = "linux")]
    fn dense_scratch_cost() {
        let mut memory = Memory::new(1 << 34);
        let base = 0x13_7000u64;
        let length = 11_616_256;
        let data = vec![0x55u8; 11_339_576];
        let mut timings = [Vec::new(), Vec::new(), Vec::new()];
        // Keep unrelated pages outside the scratch mapping.
        for n in [0, 1u64 << 32] {
            let start = base + (32 << 20) + n;
            memory
                .map(start, 64 << 20, READ | WRITE, STATE_NORMAL, "other")
                .unwrap();
            for i in 0..16384 {
                memory.write_u8(start + i * PAGE_SIZE, 0xaa).unwrap();
            }
        }
        for i in 0..60 {
            let began = std::time::Instant::now();
            memory
                .map(base, length, READ | WRITE, STATE_NORMAL, "scratch")
                .unwrap();
            assert_eq!(memory.load_u32(base), 0);
            for (part, bytes) in data.chunks(1 << 20).enumerate() {
                memory.write(base + (part << 20) as u64, bytes).unwrap();
            }
            let wrote = std::time::Instant::now();
            memory.unmap_exact(base, length).unwrap();
            let finished = std::time::Instant::now();
            if i >= 10 {
                timings[0].push((wrote - began).as_nanos());
                timings[1].push((finished - wrote).as_nanos());
                timings[2].push((finished - began).as_nanos());
            }
            assert_eq!(memory.resident_bytes(), 128 << 20);
        }
        for (label, mut values) in ["write", "unmap", "total"].into_iter().zip(timings) {
            values.sort_unstable();
            println!("scratch {label} ns {}", values[values.len() / 2]);
        }
    }

    /// Include guest page faults after the host copy. A checked host
    /// read uses the physical view and would miss this part of the cost.
    #[test]
    #[ignore = "timing guest reads after a split scratch unmap"]
    #[cfg(target_os = "linux")]
    fn split_scratch_view_cost() {
        let mut memory = Memory::new(1 << 34);
        let view = memory.view();
        let base = 0x13_7000;
        let length = 11_620_352;
        let tail = base + length - PAGE_SIZE;
        let data = vec![0x55; 11_339_576];
        for stride in [0, 64, 16, 1] {
            let mut times = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for i in 0..80 {
                let start = std::time::Instant::now();
                memory
                    .map(base, length, READ | WRITE, STATE_NORMAL, "scratch")
                    .unwrap();
                assert_eq!(view.load_u32(base), 0);
                for (part, bytes) in data.chunks(1 << 20).enumerate() {
                    memory.write(base + (part << 20) as u64, bytes).unwrap();
                }
                let written = std::time::Instant::now();
                if stride != 0 {
                    for offset in (0..data.len()).step_by(stride * PAGE_SIZE as usize) {
                        assert_eq!(view.load_u8(base + offset as u64), 0x55);
                    }
                }
                let read = std::time::Instant::now();
                memory.set_permissions(tail, PAGE_SIZE, READ).unwrap();
                memory.unmap_exact(tail, PAGE_SIZE).unwrap();
                memory.unmap_exact(base, length - PAGE_SIZE).unwrap();
                let end = std::time::Instant::now();
                if i >= 20 {
                    for (row, time) in times.iter_mut().zip([
                        written - start,
                        read - written,
                        end - read,
                        end - start,
                    ]) {
                        row.push(time.as_nanos());
                    }
                }
            }
            let [write, read, unmap, total] = times.map(|mut row| {
                row.sort_unstable();
                row[row.len() / 2]
            });
            println!(
                "stride {stride} pages, ns write {write} read {read} unmap {unmap} total {total}"
            );
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn split_scratch_unmap_preserves_live_pages_and_clears_both_parts() {
        let mut memory = Memory::new(1 << 25);
        let mut view = memory.view();
        let base = PAGE_SIZE;
        let length = 8 << 20;
        let tail = base + length - PAGE_SIZE;
        let data = vec![0x55; (tail - base) as usize];
        for _ in 0..4 {
            memory
                .map(base, length, READ | WRITE, STATE_NORMAL, "scratch")
                .unwrap();
            for page in (base..base + length).step_by(PAGE_SIZE as usize) {
                assert_eq!(view.load_u32(page), 0);
            }
            assert_eq!(view.load_u32(tail - 4), 0);
            memory.write(base, &data).unwrap();
            view.store_u32(tail, 0x12345678);
            memory.set_permissions(tail, PAGE_SIZE, READ).unwrap();
            assert_eq!(view.load_u32(tail), 0x12345678);
            assert!(memory.write_u32(tail, 0).is_err());
            memory.unmap_exact(tail, PAGE_SIZE).unwrap();
            assert!(memory.read_u32(tail).is_err());
            assert_eq!(view.load_u32(tail - 4), 0x55555555);
            view.store_u32(tail - 4, 0x12345678);
            assert_eq!(memory.read_u32(tail - 4).unwrap(), 0x12345678);
            memory.unmap_exact(base, tail - base).unwrap();
            assert_eq!(memory.resident_bytes(), 0);
            assert!(memory.read_u32(base).is_err());
        }
        assert_eq!(memory.reuse.retained, Some((base, tail)));
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn repeated_dense_unmap_clears_both_views_and_forgets_residency() {
        let mut memory = Memory::new(1 << 25);
        let base = 0x10000;
        let length = 256 << 10;
        let zero = vec![0; length as usize];
        for iteration in 0..4 {
            memory
                .map(base, length, READ | WRITE, STATE_NORMAL, "scratch")
                .unwrap();
            assert_eq!(memory.resident_bytes(), 0);
            assert!(memory.equals(base, &zero).unwrap());
            assert_eq!(memory.load_u32(base + length - 4), 0);
            // The last page is written only through the guest mapping.
            memory
                .write(base, &vec![0x61; (length - PAGE_SIZE) as usize])
                .unwrap();
            memory.store_u32(base + length - 4, 0xabcdef12);
            assert_eq!(memory.resident_bytes(), length - PAGE_SIZE);
            assert_eq!(memory.read_u32(base).unwrap(), 0x61616161);
            assert!(memory.unmap_exact(base, length - PAGE_SIZE).is_err());
            assert_eq!(memory.read_u32(base + length - 4).unwrap(), 0xabcdef12);
            let pages = memory.watch_shared_pages(base, length).unwrap();
            memory.unmap_exact(base, length).unwrap();
            assert_eq!(pages.strong_count() != 0, iteration != 0);
            assert_eq!(memory.resident_bytes(), 0);
            assert!(memory.read_u32(base).is_err());
            assert_eq!(memory.query(base).state, STATE_FREE);
            assert_eq!(memory.reuse.retained.is_some(), iteration != 0);
        }
        memory
            .map(base, length, READ, STATE_NORMAL, "fresh")
            .unwrap();
        assert!(memory.equals(base, &zero).unwrap());
        assert!(memory.write_u32(base, 7).is_err());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn scratch_reuse_counts_host_writes_but_clears_guest_writes_too() {
        // 68 pages cross a bitmap boundary and put the cutoff at 51.
        let length = 68 * PAGE_SIZE;
        let base = 63 * PAGE_SIZE;
        let zero = vec![0; length as usize];
        for written in [50, 51] {
            let mut memory = Memory::new(1 << 24);
            for cycle in 0..3 {
                memory
                    .map(base, length, READ | WRITE, STATE_NORMAL, "scratch")
                    .unwrap();
                assert!(memory.equals(base, &zero).unwrap());
                // Interleave host and guest-only pages across the range.
                // Multiplication by 3 permutes the 68 page indices.
                for i in 0..68 {
                    let address = base + (3 * i % 68) * PAGE_SIZE;
                    if i < written {
                        memory.write_u8(address, 0x55).unwrap();
                    } else {
                        memory.store_u32(address + PAGE_SIZE - 4, 0x12345678);
                    }
                }
                assert_eq!(memory.resident_bytes(), written * PAGE_SIZE);
                memory.unmap_exact(base, length).unwrap();
                assert_eq!(memory.reuse.retained.is_some(), written == 51 && cycle > 0);
                assert_eq!(memory.resident_bytes(), 0);
            }
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn retained_scratch_clears_every_page_between_live_neighbors() {
        let mut memory = Memory::new(1 << 26);
        let base = PAGE_SIZE;
        for length in [256 << 10, (256 << 10) + PAGE_SIZE, 16 << 20] {
            let after = base + length;
            for guard in [0, after] {
                memory
                    .map(guard, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "guard")
                    .unwrap();
                memory.write_u8(guard, 0x81).unwrap();
            }
            let data = vec![0x55; length as usize];
            let zero = vec![0; length as usize];
            for _ in 0..3 {
                memory
                    .map(base, length, READ | WRITE, STATE_NORMAL, "scratch")
                    .unwrap();
                assert!(memory.equals(base, &zero).unwrap());
                memory.write(base, &data).unwrap();
                memory.unmap_exact(base, length).unwrap();
                assert_eq!(memory.read_u8(0).unwrap(), 0x81);
                assert_eq!(memory.read_u8(after).unwrap(), 0x81);
            }
            assert_eq!(memory.reuse.retained, Some((base, after)));
            memory.unmap_exact(0, PAGE_SIZE).unwrap();
            memory.unmap_exact(after, PAGE_SIZE).unwrap();
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn shared_pages_expire_on_overlap_replacement_and_drop() {
        let mut memory = Memory::new(1 << 24);
        let p = PAGE_SIZE;
        assert!(memory.watch_shared_pages(0, 0).is_none());
        assert!(memory.watch_shared_pages(1, p).is_none());
        assert!(memory.watch_shared_pages(p, p - 1).is_none());
        assert!(memory.watch_shared_pages(p, u64::MAX).is_none());
        assert!(memory.watch_shared_pages(1 << 24, p).is_none());
        let first = memory.watch_shared_pages(p, 2 * p).unwrap();
        let same = memory.watch_shared_pages(p, 2 * p).unwrap();
        assert!(same.ptr_eq(&first));
        memory.pages.host.release(0, p);
        memory.pages.host.release(3 * p, 4 * p);
        assert_eq!(first.strong_count(), 1);
        memory.pages.host.release(2 * p, 3 * p);
        assert_eq!(first.strong_count(), 0);
        let fresh = memory.watch_shared_pages(p, 2 * p).unwrap();
        let other = memory.watch_shared_pages(p, p).unwrap();
        assert_eq!(fresh.strong_count(), 0);
        drop(memory);
        assert_eq!(other.strong_count(), 0);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn replacing_retained_pages_leaves_live_mappings_and_aliases_intact() {
        let mut memory = Memory::new(1 << 27);
        let length = 256 << 10;
        let a = 0x10000;
        let b = 0x100000;
        let bytes = vec![0x36; length as usize];
        let cycle = |memory: &mut Memory, address| {
            memory
                .map(address, length, READ | WRITE, STATE_NORMAL, "scratch")
                .unwrap();
            memory.write(address, &bytes).unwrap();
            memory.unmap_exact(address, length).unwrap();
        };
        for _ in 0..2 {
            cycle(&mut memory, a);
        }
        assert_eq!(memory.reuse.retained, Some((a, a + length)));
        let middle = a + length / 2;
        memory
            .map(middle, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "live")
            .unwrap();
        memory.write_u32(middle, 1049).unwrap();
        let alias = 0x200000;
        memory.map_stack_alias(alias, middle, PAGE_SIZE).unwrap();
        for _ in 0..3 {
            cycle(&mut memory, b);
        }
        assert_eq!(memory.reuse.retained, Some((b, b + length)));
        assert_eq!(memory.read_u32(alias).unwrap(), 1049);
        memory.unmap_stack_alias(alias, middle, PAGE_SIZE).unwrap();
        assert_eq!(memory.read_u32(middle).unwrap(), 1049);
        memory.unmap_exact(middle, PAGE_SIZE).unwrap();
        cycle(&mut memory, b);
        assert_eq!(memory.reuse.retained, Some((b, b + length)));
        for _ in 0..3 {
            memory
                .map(a, length, READ | WRITE, STATE_NORMAL, "sparse")
                .unwrap();
            memory.write_u32(a, 23).unwrap();
            memory.unmap_exact(a, length).unwrap();
        }
        assert_eq!(memory.reuse.retained, Some((b, b + length)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn retained_backing_only_releases_gaps_between_mappings() {
        // Exhaust the placements of mapped pages, including mappings
        // crossing either end and gaps smaller than a mapped run.
        for mask in 0u32..256 {
            let mut mappings = BTreeMap::new();
            let mut page = 0;
            while page < 8 {
                if mask & (1 << page) == 0 {
                    page += 1;
                    continue;
                }
                let first = page;
                while page < 8 && mask & (1 << page) != 0 {
                    page += 1;
                }
                let base = first * PAGE_SIZE;
                mappings.insert(
                    base,
                    Mapping {
                        base,
                        size: (page - first) * PAGE_SIZE,
                        state: STATE_NORMAL,
                        permissions: 0,
                        attributes: ATTRIBUTE_LOCKED,
                        label: "protected".into(),
                    },
                );
            }
            for start in 0..=8 {
                for end in start..=8 {
                    let mut released = Vec::new();
                    BackingReuse::gaps(&mappings, start * PAGE_SIZE, end * PAGE_SIZE, |lo, hi| {
                        assert!(lo < hi);
                        released.extend(lo / PAGE_SIZE..hi / PAGE_SIZE);
                    });
                    let expected: Vec<_> = (start..end).filter(|i| mask & (1 << i) == 0).collect();
                    assert_eq!(released, expected);
                }
            }
        }
    }

    #[test]
    fn mapping_overlap_respects_holes_endpoints_and_protected_pages() {
        let mut memory = Memory::new(1 << 24);
        for (base, size) in [(2, 1), (5, 3), (9, 4), (13, 1), (19, 5)] {
            memory
                .map(
                    base * PAGE_SIZE,
                    size * PAGE_SIZE,
                    0,
                    STATE_NORMAL,
                    "inaccessible",
                )
                .unwrap();
        }
        for first in 0..26 {
            for after in first + 1..27 {
                let (start, end) = (first * PAGE_SIZE, after * PAGE_SIZE);
                let expected = memory.mappings().any(|m| start < m.end() && m.base < end);
                assert_eq!(overlaps_mapping(&memory.mappings, start, end), expected);
            }
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn backing_reuse_excludes_large_and_small_ranges() {
        let mut reuse = BackingReuse::default();
        let mut pages = Pages::new(1 << 26);
        for size in [(256 << 10) - PAGE_SIZE, (16 << 20) + PAGE_SIZE] {
            for _ in 0..3 {
                assert!(!reuse.clear_if_repeated(
                    &mut pages.host,
                    &BTreeMap::new(),
                    0,
                    size,
                    (size / PAGE_SIZE) as usize
                ));
            }
        }
        assert!(reuse.retained.is_none());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn shared_spans_follow_contiguous_backing() {
        let mut memory = Memory::new(0x80_0000_0000);
        memory
            .map(0x10000, 0x4000, READ | WRITE, STATE_NORMAL, "heap")
            .unwrap();
        // A plain mapping is backed at its own address.
        let (file, offset) = memory.shared_span(0x10010, 0x3000).unwrap();
        assert!(file >= 0);
        assert_eq!(offset, 0x10010);
        memory.set_permissions(0x12000, 0x1000, READ).unwrap();
        assert_eq!(memory.shared_span(0x10010, 0x3000), Some((file, offset)));
        // Past the mapping, or unmapped: not shareable.
        assert!(memory.shared_span(0x13000, 0x2000).is_none());
        assert!(memory.shared_span(0x20000, 0x10).is_none());
        assert!(memory.shared_span(u64::MAX - 1, 1).is_none());
        // An alias is backed by its source pages.
        memory.map_stack_alias(0x40000, 0x11000, 0x1000).unwrap();
        assert_eq!(memory.shared_span(0x40008, 8).unwrap().1, 0x11008);
        memory
            .map(0x41000, 0x1000, READ, STATE_NORMAL, "neighbor")
            .unwrap();
        assert!(memory.shared_span(0x40fff, 2).is_none());
    }

    #[test]
    fn guest_view_follows_host_writes_aliases_and_unmaps() {
        let mut memory = Memory::new(0x80_0000_0000);
        memory
            .map(0x10000, 0x4000, READ | WRITE, STATE_NORMAL, "heap")
            .unwrap();
        memory.write_u64(0x10008, 0x1122_3344_5566_7788).unwrap();
        assert_eq!(memory.load_u64(0x10008), 0x1122_3344_5566_7788);
        memory.store_u32(0x10ffe, 0xaabb_ccdd); // across a page boundary
        assert_eq!(memory.read_u32(0x10ffe).unwrap(), 0xaabb_ccdd);
        memory.map_stack_alias(0x40000, 0x11000, 0x1000).unwrap();
        // The alias shows the source page's bytes, both ways.
        assert_eq!(memory.load_u16(0x40000) as u32, 0xaabb);
        memory.store_u8(0x40010, 0x5a);
        // The source is locked while aliased; afterwards it holds the store.
        assert!(memory.read_u8(0x11010).is_err());
        memory.unmap_stack_alias(0x40000, 0x11000, 0x1000).unwrap();
        assert_eq!(memory.read_u8(0x11010).unwrap(), 0x5a);
        assert_eq!(memory.load_u8(0x11010), 0x5a);
        // Unmapped then remapped storage reads as zero again.
        memory.unmap_exact(0x10000, 0x4000).unwrap();
        memory
            .map(0x10000, 0x4000, READ | WRITE, STATE_NORMAL, "heap")
            .unwrap();
        assert_eq!(memory.load_u64(0x10008), 0);
    }

    #[test]
    fn bulk_reads_and_comparisons_follow_backing_across_aliases() {
        let mut memory = Memory::new(1 << 39);
        let source = 0x20_0000 - PAGE_SIZE;
        let alias = 0x50_0000;
        let tail = alias + 2 * PAGE_SIZE;
        for (base, size) in [
            (source, 2 * PAGE_SIZE),
            (alias - PAGE_SIZE, PAGE_SIZE),
            (tail, PAGE_SIZE),
        ] {
            memory
                .map(base, size, READ | WRITE, STATE_NORMAL, "data")
                .unwrap();
        }
        memory.store_u32(source + PAGE_SIZE - 2, 0x4433_2211);
        memory.store_u8(alias - 1, 0xff);
        memory.store_u8(tail, 0x55);
        memory
            .map_stack_alias(alias, source, 2 * PAGE_SIZE)
            .unwrap();

        let start = alias - 2;
        let mut expected = vec![0; 4 + 2 * PAGE_SIZE as usize];
        expected[1] = 0xff;
        expected[PAGE_SIZE as usize..PAGE_SIZE as usize + 4]
            .copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        expected[2 + 2 * PAGE_SIZE as usize] = 0x55;
        let mut bytes = vec![0x77; expected.len()];
        memory.read(start, &mut bytes).unwrap();
        assert_eq!(bytes, expected);
        assert!(memory.equals(start, &expected).unwrap());
        expected[PAGE_SIZE as usize] = 0;
        assert!(!memory.equals(start, &expected).unwrap());

        memory.set_permissions(tail, PAGE_SIZE, 0).unwrap();
        assert!(memory.read(start, &mut bytes).is_err());
        assert!(memory.equals(start, &expected).is_err());
        assert_eq!(bytes[PAGE_SIZE as usize], 0x11);
    }

    #[test]
    fn rewriting_resident_backing_through_an_alias_clears_the_reservation() {
        let mut memory = Memory::new(1 << 39);
        let (source, alias, size) = (0x10_0000, 0x20_0000, 32 * PAGE_SIZE);
        memory
            .map(source, size, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        memory.write(source, &vec![0x11; size as usize]).unwrap();
        memory.map_stack_alias(alias, source, size).unwrap();
        memory
            .load_exclusive_single_thread(alias + PAGE_SIZE, 4, false)
            .unwrap();
        let data = vec![0x22; size as usize];
        memory.write(alias, &data).unwrap();
        assert_eq!(memory.exclusive_reservation(), None);
        assert!(memory.equals(alias, &data).unwrap());
        assert_eq!(memory.pages.len(), 32);
        memory.unmap_stack_alias(alias, source, size).unwrap();
        assert!(memory.equals(source, &data).unwrap());
    }

    #[test]
    fn guest_view_runs_match_page_mappings_and_access() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x4000, 0x5000, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        memory.map_stack_alias(0x10000, 0x5000, 0x2000).unwrap();
        memory.set_permissions(0x8000, 0x1000, READ).unwrap();
        memory.protect_translated_code(0x610c, 0x24).unwrap();
        memory
            .map(0xc000, 0x3000, READ, STATE_NORMAL, "split")
            .unwrap();
        // The gap ends inside a page, so the next full page is still mapped.
        memory.split_at(0xc080);
        memory.mappings.remove(&0xc000);

        let end = 0x14000;
        let mut page = 0;
        while page < end {
            let (backing, access, next) = memory.guest_view_run(page, end);
            assert!(next > page && next <= end && next.is_multiple_of(PAGE_SIZE));
            for address in (page..next).step_by(PAGE_SIZE as usize) {
                assert_eq!(
                    memory.guest_view_page(address),
                    backing.map(|backing| (backing + address - page, access)),
                    "guest page {address:#x}"
                );
            }
            page = next;
        }
    }

    #[test]
    fn unmap_memory_restores_the_source_exactly() {
        let mut memory = Memory::new(0x80_0000_0000);
        memory
            .map(0x10000, 0x4000, READ | WRITE, STATE_NORMAL, "heap")
            .unwrap();
        memory
            .map(0x40000, 0x2000, READ | WRITE, STATE_STACK, "stack region")
            .unwrap();
        memory.unmap_exact(0x40000, 0x2000).unwrap();
        memory.write_u64(0x11000, 42).unwrap();
        memory.map_stack_alias(0x40000, 0x11000, 0x2000).unwrap();
        assert_eq!(memory.read_u64(0x40000).unwrap(), 42);
        assert_eq!(
            memory.unmap_stack_alias(0x40000, 0x12000, 0x2000),
            Err(MapMemoryError::InvalidCurrentMemory)
        );
        memory.unmap_stack_alias(0x40000, 0x11000, 0x2000).unwrap();
        assert!(memory.read_u64(0x40000).is_err());
        assert_eq!(memory.read_u64(0x11000).unwrap(), 42);
        let source = memory.query(0x11000);
        assert_eq!(
            (
                source.base,
                source.size,
                source.permissions,
                source.attributes
            ),
            (0x10000, 0x4000, READ | WRITE, 0)
        );
        assert_eq!(memory.stack_aliases().count(), 0);
    }

    #[derive(Debug, PartialEq, Eq)]
    struct MemorySnapshot {
        mappings: BTreeMap<u64, Mapping>,
        pages: Pages,
        aliases: BTreeMap<u64, StackAlias>,
        translated_ranges: Vec<(u64, u64)>,
    }

    fn snapshot(memory: &Memory) -> MemorySnapshot {
        MemorySnapshot {
            mappings: memory.mappings.clone(),
            pages: memory.pages.clone(),
            aliases: memory.stack_aliases.clone(),
            translated_ranges: memory.translated_ranges.clone(),
        }
    }

    #[test]
    fn stack_alias_metadata_and_sparse_backing_are_shared_for_each_data_state() {
        for state in [STATE_CODE_DATA, STATE_NORMAL, STATE_ALIAS_CODE_DATA] {
            let mut m = Memory::new(0x20000);
            m.map(0x1000, 0x4000, READ | WRITE, state, "data with BSS")
                .unwrap();
            m.write_u64(0x2ff8, 0x8877_6655_4433_2211).unwrap();
            assert_eq!(m.read_u64(0x3000).unwrap(), 0);
            let pages = m.pages.clone();
            m.map_stack_alias(0x8000, 0x2000, 0x2000).unwrap();
            assert_eq!(m.pages, pages); // No data allocation or byte copy.
            assert_eq!(m.resident_bytes(), PAGE_SIZE);
            assert_eq!(
                m.stack_aliases().collect::<Vec<_>>(),
                [(0x8000, 0x2000, 0x2000)]
            );
            assert_eq!(
                m.query(0x2100),
                Mapping {
                    base: 0x2000,
                    size: 0x2000,
                    state,
                    permissions: 0,
                    attributes: 1,
                    label: "data with BSS".into(),
                }
            );
            assert_eq!(
                m.query(0x8123),
                Mapping {
                    base: 0x8000,
                    size: 0x2000,
                    state: 0x0b,
                    permissions: 3,
                    attributes: 0,
                    label: "stack alias".into(),
                }
            );
            for base in [0x1000, 0x4000] {
                assert_eq!(
                    m.query(base),
                    Mapping {
                        base,
                        size: 0x1000,
                        state,
                        permissions: 3,
                        attributes: 0,
                        label: "data with BSS".into(),
                    }
                );
            }
            assert_eq!(m.read_u64(0x8ff8).unwrap(), 0x8877_6655_4433_2211);
            assert_eq!(m.read_u64(0x9000).unwrap(), 0);
            assert_eq!(m.resident_bytes(), PAGE_SIZE);
            assert!(matches!(m.read_u8(0x2000), Err(Trap::MemoryFault { .. })));
            assert!(matches!(
                m.write_u8(0x3000, 1),
                Err(Trap::MemoryFault { .. })
            ));
            assert!(matches!(
                m.check_execute(0x8000, 4),
                Err(Trap::MemoryFault { .. })
            ));
            // Loader-privileged source initialization bypasses user permissions.
            // Its immediate visibility through the alias proves this is shared
            // backing rather than a snapshot copied during MapMemory.
            m.initialize(0x2010, &[0x91, 0x82, 0x73, 0x64]).unwrap();
            assert_eq!(m.read_u32(0x8010).unwrap(), 0x6473_8291);
            // Loader initialization through the destination resolves the same
            // canonical source page, including its first materialization.
            m.initialize(0x9010, &[0x55, 0xaa]).unwrap();
            assert_eq!(&m.pages[&0x3000][0x10..0x12], &[0x55, 0xaa]);
            m.write_u64(0x8ffc, 0x1234_5678_9abc_def0).unwrap();
            assert_eq!(m.read_u64(0x8ffc).unwrap(), 0x1234_5678_9abc_def0);
            assert_eq!(&m.pages[&0x2000][0xffc..], &[0xf0, 0xde, 0xbc, 0x9a]);
            assert_eq!(&m.pages[&0x3000][..4], &[0x78, 0x56, 0x34, 0x12]);
            assert_eq!(m.pages.keys().collect::<Vec<_>>(), [0x2000, 0x3000]);
            assert_eq!(m.resident_bytes(), 2 * PAGE_SIZE);
        }
    }

    #[test]
    fn stack_alias_atomics_use_virtual_permissions_and_canonical_storage() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_CODE_DATA, "data")
            .unwrap();
        m.write_u64(0x1000, u64::MAX).unwrap();
        m.map_stack_alias(0x8000, 0x1000, PAGE_SIZE).unwrap();
        assert_eq!(
            m.fetch_add_single_thread(0x8000, 8, 1, true, true).unwrap(),
            u64::MAX
        );
        assert_eq!(
            m.compare_exchange_single_thread(0x8000, 8, 0, 7, true, true)
                .unwrap(),
            0
        );
        assert_eq!(
            m.compare_exchange_single_thread(0x8000, 8, 0, 9, false, false)
                .unwrap(),
            7
        );
        assert_eq!(m.load_acquire_rcpc_single_thread(0x8000, 8).unwrap(), 7);
        assert_eq!(m.load_acquire_rcsc_single_thread(0x8000, 8).unwrap(), 7);
        m.store_release_single_thread(0x8008, 4, 0xfeed_beef)
            .unwrap();
        assert_eq!(
            &m.pages[&0x1000][..12],
            &[7, 0, 0, 0, 0, 0, 0, 0, 0xef, 0xbe, 0xed, 0xfe]
        );
        m.initialize(0x1020, &[5]).unwrap();
        assert_eq!(
            m.fetch_add_single_thread(0x8020, 1, 257, false, false)
                .unwrap(),
            5
        );
        assert_eq!(m.pages[&0x1000][0x20], 6);
        let before = snapshot(&m);
        assert!(matches!(
            m.fetch_add_single_thread(0x1000, 8, 1, false, false),
            Err(Trap::MemoryFault { .. })
        ));
        assert!(matches!(
            m.store_release_single_thread(0x1008, 4, 0),
            Err(Trap::MemoryFault { .. })
        ));
        assert_eq!(snapshot(&m), before);
        assert_eq!(m.resident_bytes(), PAGE_SIZE);
    }

    #[test]
    fn stack_alias_access_faults_and_translated_backing_protection_are_atomic() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, 0x2000, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        m.write_u64(0x2040, 9).unwrap();
        m.map_stack_alias(0x8000, 0x1000, 0x2000).unwrap();
        let before = snapshot(&m);
        let mut out = [0xa5; 8];
        assert!(matches!(
            m.read(0x9ffc, &mut out),
            Err(Trap::MemoryFault { .. })
        ));
        assert_eq!(out, [0xa5; 8]);
        assert!(matches!(
            m.write_u64(0x9ffc, u64::MAX),
            Err(Trap::MemoryFault { .. })
        ));
        assert!(matches!(
            m.initialize(0x9ffc, &[0xff; 8]),
            Err(Trap::MemoryFault { .. })
        ));
        assert_eq!(snapshot(&m), before);
        m.protect_translated_code(0x2040, 8).unwrap();
        m.protect_translated_code(0x8010, 8).unwrap();
        let before = snapshot(&m);
        assert_eq!(m.read_u64(0x9040).unwrap(), 9);
        assert!(matches!(
            m.check_write(0x9040, 8),
            Err(Trap::InvalidState { .. })
        ));
        assert!(matches!(
            m.write_u64(0x9040, 0),
            Err(Trap::InvalidState { .. })
        ));
        assert!(matches!(
            m.write(0x903f, &[0xff; 10]),
            Err(Trap::InvalidState { .. })
        ));
        assert!(matches!(
            m.compare_exchange_single_thread(0x9040, 8, 0, 1, false, false),
            Err(Trap::InvalidState { .. })
        ));
        assert!(matches!(
            m.fetch_add_single_thread(0x9040, 8, 0, false, false),
            Err(Trap::InvalidState { .. })
        ));
        assert!(matches!(
            m.store_release_single_thread(0x9040, 8, 1),
            Err(Trap::InvalidState { .. })
        ));
        assert!(matches!(
            m.write_u64(0x8010, 0),
            Err(Trap::InvalidState { .. })
        ));
        assert_eq!(snapshot(&m), before);
        // Half-open bounds permit writes immediately before protected backing.
        m.write_u64(0x9038, 0x1234).unwrap();
        assert_eq!(m.read_u64(0x9038).unwrap(), 0x1234);
        assert_eq!(m.read_u64(0x9040).unwrap(), 9);
    }

    #[test]
    fn stack_alias_geometry_and_destination_failures_leave_all_state_unchanged() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, 0x3000, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        m.initialize(0x1000, &[1, 2, 3, 4]).unwrap();
        m.map(0x9000, PAGE_SIZE, READ, STATE_CODE, "occupied")
            .unwrap();
        let before = snapshot(&m);
        let last_page = !(PAGE_SIZE - 1);
        for (destination, source, size, expected) in [
            (0x8001, 0x1000, PAGE_SIZE, MapMemoryError::InvalidAddress),
            (0x8000, 0x1001, PAGE_SIZE, MapMemoryError::InvalidAddress),
            (0x8000, 0x1000, 0, MapMemoryError::InvalidSize),
            (0x8000, 0x1000, PAGE_SIZE + 1, MapMemoryError::InvalidSize),
            (0xf000, 0x1000, 0x2000, MapMemoryError::InvalidCurrentMemory),
            (0x8000, 0xf000, 0x2000, MapMemoryError::InvalidCurrentMemory),
            (
                last_page,
                0x1000,
                PAGE_SIZE,
                MapMemoryError::InvalidCurrentMemory,
            ),
            (
                0x8000,
                last_page,
                PAGE_SIZE,
                MapMemoryError::InvalidCurrentMemory,
            ),
            (
                0x8000,
                0x4000,
                PAGE_SIZE,
                MapMemoryError::InvalidCurrentMemory,
            ),
            (0x8000, 0x3000, 0x2000, MapMemoryError::InvalidCurrentMemory),
            (0x8000, 0x1000, 0x2000, MapMemoryError::InvalidCurrentMemory),
            (
                0x1000,
                0x1000,
                PAGE_SIZE,
                MapMemoryError::InvalidCurrentMemory,
            ),
            (0x2000, 0x1000, 0x2000, MapMemoryError::InvalidCurrentMemory),
        ] {
            assert_eq!(m.map_stack_alias(destination, source, size), Err(expected));
            assert_eq!(snapshot(&m), before);
        }
        // A late destination failure must not have locked the source or left
        // an alias record behind; the valid retry still maps its original bytes.
        m.map_stack_alias(0x8000, 0x1000, PAGE_SIZE).unwrap();
        assert_eq!(m.read_u32(0x8000).unwrap(), 0x0403_0201);
    }

    #[test]
    fn stack_alias_source_requires_uniform_supported_rw_unattributed_memory() {
        for state in [STATE_CODE, STATE_STACK, STATE_TLS] {
            let mut m = Memory::new(0x10000);
            m.map(0x1000, 0x2000, READ | WRITE, state, "unsupported source")
                .unwrap();
            let before = snapshot(&m);
            assert_eq!(
                m.map_stack_alias(0x8000, 0x1000, 0x2000),
                Err(MapMemoryError::InvalidCurrentMemory)
            );
            assert_eq!(snapshot(&m), before);
        }
        for scenario in 0..5 {
            let mut m = Memory::new(0x10000);
            m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_CODE_DATA, "data")
                .unwrap();
            m.map(0x2000, PAGE_SIZE, READ | WRITE, STATE_CODE_DATA, "BSS")
                .unwrap();
            match scenario {
                0 => m.mappings.get_mut(&0x2000).unwrap().state = STATE_NORMAL,
                1 => m.set_permissions(0x2000, PAGE_SIZE, READ).unwrap(),
                2 => m
                    .set_permissions(0x2000, PAGE_SIZE, READ | WRITE | EXECUTE)
                    .unwrap(),
                3 => m.set_attributes(0x2000, PAGE_SIZE, 8, 8).unwrap(),
                4 => m.unmap_exact(0x2000, PAGE_SIZE).unwrap(),
                _ => unreachable!(),
            }
            let before = snapshot(&m);
            assert_eq!(
                m.map_stack_alias(0x8000, 0x1000, 0x2000),
                Err(MapMemoryError::InvalidCurrentMemory)
            );
            assert_eq!(snapshot(&m), before);
        }
        let mut m = Memory::new(0x10000);
        for (base, label) in [(0x1000, "data"), (0x2000, "BSS")] {
            m.map(base, PAGE_SIZE, READ | WRITE, STATE_CODE_DATA, label)
                .unwrap();
        }
        // Equal metadata across distinct backing ranges is accepted; labels
        // are diagnostic strings, not part of the kernel's state comparison.
        m.map_stack_alias(0x8000, 0x1000, 0x2000).unwrap();
        assert_eq!(m.resident_bytes(), 0);
        assert_eq!(m.read_u64(0x8ffc).unwrap(), 0);
    }

    #[test]
    fn stack_alias_chains_and_collisions_are_rejected_but_adjacent_aliases_resolve_independently() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, 0x3000, READ | WRITE, STATE_CODE_DATA, "data")
            .unwrap();
        m.initialize(0x1ffc, &[1, 2, 3, 4]).unwrap();
        m.initialize(0x3000, &[5, 6, 7, 8]).unwrap();
        m.map_stack_alias(0x8000, 0x1000, PAGE_SIZE).unwrap();
        let before = snapshot(&m);
        for (destination, source, size) in [
            (0x9000, 0x1000, PAGE_SIZE), // Already locked source.
            (0x9000, 0x8000, PAGE_SIZE), // Stack cannot be an alias source.
            (0x8000, 0x2000, PAGE_SIZE), // Occupied destination/collision.
            (0x7000, 0x2000, 0x2000),    // Partly overlaps existing destination.
        ] {
            assert_eq!(
                m.map_stack_alias(destination, source, size),
                Err(MapMemoryError::InvalidCurrentMemory)
            );
            assert_eq!(snapshot(&m), before);
        }
        m.map_stack_alias(0x9000, 0x3000, PAGE_SIZE).unwrap();
        assert_eq!(m.read_u64(0x8ffc).unwrap(), 0x0807_0605_0403_0201);
        m.write_u64(0x8ffc, 0x1234_5678_9abc_def0).unwrap();
        assert_eq!(&m.pages[&0x1000][0xffc..], &[0xf0, 0xde, 0xbc, 0x9a]);
        assert_eq!(&m.pages[&0x3000][..4], &[0x78, 0x56, 0x34, 0x12]);
        assert!(!m.pages.contains_key(&0x2000));
        m.map(
            0x7000,
            PAGE_SIZE,
            READ | WRITE,
            STATE_NORMAL,
            "before alias",
        )
        .unwrap();
        let bytes: Vec<_> = (0..2 * PAGE_SIZE + 8)
            .map(|index| (index * 13 + (index >> 6) + 1) as u8)
            .collect();
        m.load_exclusive_single_thread(0x9000, 4, false).unwrap();
        m.write(0x7ff8, &bytes).unwrap();
        assert_eq!(m.exclusive_reservation(), None);
        assert_eq!(&m.pages[&0x7000][0xff8..], &bytes[..8]);
        let (first, second) = bytes[8..].split_at(PAGE_SIZE as usize);
        assert_eq!(&m.pages[&0x1000], first);
        assert_eq!(&m.pages[&0x3000], second);
        assert!(!m.pages.contains_key(&0x2000));
        assert_eq!(
            m.stack_aliases().collect::<Vec<_>>(),
            [(0x8000, 0x1000, PAGE_SIZE), (0x9000, 0x3000, PAGE_SIZE)]
        );
    }

    #[test]
    fn stack_alias_mutation_and_heap_shrink_guards_preserve_live_backing() {
        let mut m = Memory::new(0x20000);
        m.map(0x1000, 0x3000, READ | WRITE, STATE_NORMAL, "heap")
            .unwrap();
        m.map_stack_alias(0x8000, 0x2000, PAGE_SIZE).unwrap();
        m.write_u64(0x8000, 42).unwrap();
        let before = snapshot(&m);
        for address in [0x2000, 0x8000] {
            for permission in [0, READ, READ | WRITE] {
                assert!(matches!(
                    m.set_permissions(address, PAGE_SIZE, permission),
                    Err(Trap::InvalidState { .. })
                ));
                assert_eq!(snapshot(&m), before);
            }
            for (mask, value) in [(0, 0), (8, 8)] {
                assert!(matches!(
                    m.set_attributes(address, PAGE_SIZE, mask, value),
                    Err(Trap::InvalidState { .. })
                ));
                assert_eq!(snapshot(&m), before);
            }
            assert!(matches!(
                m.unmap_exact(address, PAGE_SIZE),
                Err(Trap::InvalidState { .. })
            ));
            assert_eq!(snapshot(&m), before);
        }
        // Ranges partially touching a live side must not mutate earlier pages.
        assert!(m.set_permissions(0x1000, 0x2000, READ).is_err());
        assert!(m.set_attributes(0x1000, 0x2000, 8, 8).is_err());
        assert!(m.set_attributes(0x1000, PAGE_SIZE, 0x10, 0).is_err());
        assert_eq!(snapshot(&m), before);
        m.resize_heap(0x1000, 0x3000, 0x5000).unwrap();
        assert_eq!(m.read_u64(0x8000).unwrap(), 42);
        assert_eq!(m.query(0x2000).attributes, ATTRIBUTE_LOCKED);
        let mut view = m.view();
        assert_eq!(view.load_u64(0x4000), 0);
        view.store_u64(0x5000, 99);
        assert_eq!(m.read_u64(0x5000).unwrap(), 99);
        m.resize_heap(0x1000, 0x5000, 0x3000).unwrap();
        assert_eq!(m.query(0x4000).state, STATE_FREE);
        assert!(!m.pages.contains_key(&0x5000));
        m.resize_heap(0x1000, 0x3000, 0x2000).unwrap();
        let retained = snapshot(&m);
        for size in [0x1000, 0] {
            assert!(matches!(
                m.resize_heap(0x1000, 0x2000, size),
                Err(Trap::InvalidState { .. })
            ));
            assert_eq!(snapshot(&m), retained);
        }
        assert_eq!(m.read_u64(0x8000).unwrap(), 42);
        m.resize_heap(0x1000, 0x2000, 0x3000).unwrap();
        // Independent non-alias metadata remains mutable under the existing API.
        m.set_permissions(0x1000, PAGE_SIZE, READ).unwrap();
        m.set_attributes(0x1000, PAGE_SIZE, 8, 8).unwrap();
        m.map(0xa000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "unrelated")
            .unwrap();
        m.write_u64(0xa000, 123).unwrap();
        m.unmap_exact(0xa000, PAGE_SIZE).unwrap();
        assert_eq!(m.read_u64(0x8000).unwrap(), 42);
        assert_eq!(
            m.stack_aliases().collect::<Vec<_>>(),
            [(0x8000, 0x2000, PAGE_SIZE)]
        );
    }

    #[test]
    fn stlr_needs_only_write_permission_and_preserves_neighbor_bytes() {
        for bytes in [1, 2, 4, 8] {
            let mut m = Memory::new(0x10000);
            m.map(0x1000, PAGE_SIZE, WRITE, STATE_NORMAL, "write-only")
                .unwrap();
            let initial = 0x1122_3344_5566_7788u64;
            let value = 0xfedc_ba98_7654_3210;
            let mask = u64::MAX >> (64 - bytes * 8);
            m.initialize(0x1000, &initial.to_le_bytes()).unwrap();
            m.store_release_single_thread(0x1000, bytes, value).unwrap();
            m.set_permissions(0x1000, PAGE_SIZE, READ).unwrap();
            assert_eq!(
                m.read_u64(0x1000).unwrap(),
                (initial & !mask) | (value & mask)
            );
        }
    }

    #[test]
    fn stlr_faults_before_writing_on_bad_alignment_permissions_bounds_or_code_protection() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        m.map(0x2000, PAGE_SIZE, READ, STATE_NORMAL, "read-only")
            .unwrap();
        m.initialize(0x1000, &u64::MAX.to_le_bytes()).unwrap();
        m.initialize(0x2000, &u64::MAX.to_le_bytes()).unwrap();
        for bytes in [2, 4, 8] {
            assert!(matches!(
                m.store_release_single_thread(0x1001, bytes, 0),
                Err(Trap::MemoryFault {
                    address: 0x1001,
                    ..
                })
            ));
        }
        for address in [0x2000, 0x3000, 0x10000] {
            assert!(matches!(
                m.store_release_single_thread(address, 8, 0),
                Err(Trap::MemoryFault { .. })
            ));
        }
        assert!(matches!(
            m.store_release_single_thread(0x1000, 3, 0),
            Err(Trap::InvalidState { .. })
        ));
        m.protect_translated_code(0x1000, PAGE_SIZE).unwrap();
        assert!(matches!(
            m.store_release_single_thread(0x1000, 8, 0),
            Err(Trap::InvalidState { .. })
        ));
        assert_eq!(m.read_u64(0x1000).unwrap(), u64::MAX);
        assert_eq!(m.read_u64(0x2000).unwrap(), u64::MAX);
        assert_eq!(m.resident_bytes(), 2 * PAGE_SIZE);
    }

    #[test]
    fn ldapr_is_read_only_and_zero_extends_each_element_width() {
        let mut m = Memory::new(0x10000);
        m.map(
            0x1000,
            PAGE_SIZE,
            READ,
            STATE_NORMAL,
            "read-only atomic data",
        )
        .unwrap();
        let initial = 0xfedc_ba98_7654_3210u64;
        m.initialize(0x1000, &initial.to_le_bytes()).unwrap();
        for bytes in [1, 2, 4, 8] {
            let mask = u64::MAX >> (64 - bytes * 8);
            assert_eq!(
                m.load_acquire_rcpc_single_thread(0x1000, bytes).unwrap(),
                initial & mask
            );
            assert_eq!(m.read_u64(0x1000).unwrap(), initial);
        }
        // An acquire byte read has no wider-element alignment requirement.
        assert_eq!(m.load_acquire_rcpc_single_thread(0x1001, 1).unwrap(), 0x32);
    }

    #[test]
    fn ldapr_checks_baseline_alignment_read_permission_and_bounds() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, PAGE_SIZE, READ, STATE_NORMAL, "read-only")
            .unwrap();
        m.map(0x2000, PAGE_SIZE, WRITE, STATE_NORMAL, "write-only")
            .unwrap();
        for bytes in [2, 4, 8] {
            assert!(matches!(
                m.load_acquire_rcpc_single_thread(0x1001, bytes),
                Err(Trap::MemoryFault {
                    address: 0x1001,
                    ..
                })
            ));
        }
        for address in [0x2000, 0x3000, 0x10000] {
            assert!(matches!(
                m.load_acquire_rcpc_single_thread(address, 8),
                Err(Trap::MemoryFault { .. })
            ));
        }
        assert!(matches!(
            m.load_acquire_rcpc_single_thread(0x1000, 3),
            Err(Trap::InvalidState { .. })
        ));
        assert_eq!(m.resident_bytes(), 0);
    }

    #[test]
    fn ldar_reads_all_widths_unsigned_with_read_permission_only() {
        let mut m = Memory::new(0x10000);
        m.map(
            0x1000,
            PAGE_SIZE,
            READ,
            STATE_NORMAL,
            "read-only ordered data",
        )
        .unwrap();
        let initial = 0xf0e1_d2c3_b4a5_9687u64;
        m.initialize(0x1000, &initial.to_le_bytes()).unwrap();
        for bytes in [1, 2, 4, 8] {
            let mask = u64::MAX >> (64 - bytes * 8);
            assert_eq!(
                m.load_acquire_rcsc_single_thread(0x1000, bytes).unwrap(),
                initial & mask
            );
        }
        assert_eq!(m.load_acquire_rcsc_single_thread(0x1001, 1).unwrap(), 0x96);
        assert_eq!(m.read_u64(0x1000).unwrap(), initial);
        assert_eq!(m.resident_bytes(), PAGE_SIZE);
    }

    #[test]
    fn ldar_faults_on_bad_alignment_nonreadable_or_unmapped_memory_without_mutation() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, PAGE_SIZE, READ, STATE_NORMAL, "read-only")
            .unwrap();
        m.map(0x2000, PAGE_SIZE, WRITE, STATE_NORMAL, "write-only")
            .unwrap();
        for bytes in [2, 4, 8] {
            assert!(matches!(
                m.load_acquire_rcsc_single_thread(0x1001, bytes),
                Err(Trap::MemoryFault {
                    address: 0x1001,
                    ..
                })
            ));
        }
        for address in [0x2000, 0x3000, 0x10000] {
            assert!(matches!(
                m.load_acquire_rcsc_single_thread(address, 8),
                Err(Trap::MemoryFault { .. })
            ));
        }
        for bytes in [0, 3, 16] {
            assert!(matches!(
                m.load_acquire_rcsc_single_thread(0x1000, bytes),
                Err(Trap::InvalidState { .. })
            ));
        }
        assert_eq!(m.resident_bytes(), 0);
        assert_eq!(m.read_u64(0x1000).unwrap(), 0);
    }

    #[test]
    fn ldadd_returns_old_wraps_all_widths_and_preserves_neighbor_bytes_for_each_ordering() {
        for bytes in [1, 2, 4, 8] {
            for acquire in [false, true] {
                for release in [false, true] {
                    let mut m = Memory::new(0x10000);
                    m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "atomic data")
                        .unwrap();
                    let mask = u64::MAX >> (64 - bytes * 8);
                    let initial = (0x1122_3344_5566_7788 & !mask) | mask;
                    let addend = (0xfedc_ba98_7654_3200 & !mask) | 1;
                    m.write_u64(0x1000, initial).unwrap();
                    assert_eq!(
                        m.fetch_add_single_thread(0x1000, bytes, addend, acquire, release)
                            .unwrap(),
                        mask
                    );
                    assert_eq!(m.read_u64(0x1000).unwrap(), initial & !mask);
                    assert_eq!(
                        m.fetch_add_single_thread(0x1000, bytes, 0, acquire, release)
                            .unwrap(),
                        0
                    );
                    assert_eq!(m.read_u64(0x1000).unwrap(), initial & !mask);
                }
            }
        }
    }

    #[test]
    fn ldadd_requires_read_and_write_even_for_zero_addends() {
        for permissions in [READ, WRITE, 0] {
            let mut m = Memory::new(0x10000);
            m.map(0x1000, PAGE_SIZE, permissions, STATE_NORMAL, "restricted")
                .unwrap();
            m.initialize(0x1000, &7u64.to_le_bytes()).unwrap();
            for addend in [0, 1] {
                let expected_access = if permissions & READ == 0 {
                    "read"
                } else {
                    "write"
                };
                assert!(matches!(
                    m.fetch_add_single_thread(0x1000, 8, addend, true, true),
                    Err(Trap::MemoryFault { address: 0x1000, access }) if access == expected_access
                ));
            }
            m.set_permissions(0x1000, PAGE_SIZE, READ).unwrap();
            assert_eq!(m.read_u64(0x1000).unwrap(), 7);
        }
    }

    #[test]
    fn ldadd_alignment_bounds_invalid_width_and_code_protection_fault_without_writing() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "atomic data")
            .unwrap();
        m.write_u64(0x1000, u64::MAX).unwrap();
        for bytes in [2, 4, 8] {
            assert!(matches!(
                m.fetch_add_single_thread(0x1001, bytes, 1, true, true),
                Err(Trap::MemoryFault {
                    address: 0x1001,
                    ..
                })
            ));
        }
        for address in [0x2000, 0x10000] {
            assert!(matches!(
                m.fetch_add_single_thread(address, 8, 1, false, false),
                Err(Trap::MemoryFault { .. })
            ));
        }
        for bytes in [0, 3, 16] {
            assert!(matches!(
                m.fetch_add_single_thread(0x1000, bytes, 1, false, false),
                Err(Trap::InvalidState { .. })
            ));
        }
        m.protect_translated_code(0x1000, PAGE_SIZE).unwrap();
        for addend in [0, 1] {
            assert!(matches!(
                m.fetch_add_single_thread(0x1000, 8, addend, false, false),
                Err(Trap::InvalidState { .. })
            ));
        }
        assert_eq!(m.read_u64(0x1000).unwrap(), u64::MAX);
        assert_eq!(m.resident_bytes(), PAGE_SIZE);
    }

    #[test]
    fn cas_masks_inputs_returns_observed_value_and_preserves_neighbor_bytes() {
        for bytes in [1, 2, 4, 8] {
            let mut m = Memory::new(0x10000);
            m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "atomic data")
                .unwrap();
            let initial = 0xfedc_ba98_7654_3210;
            let desired = 0x1234_5678_9abc_def0;
            let mask = u64::MAX >> (64 - bytes * 8);
            m.write_u64(0x1000, initial).unwrap();
            // High input bits outside the memory element must be ignored.
            let expected = (initial & mask) | (0xffff_aaaa_5555_0000 & !mask);
            assert_eq!(
                m.compare_exchange_single_thread(0x1000, bytes, expected, desired, true, true)
                    .unwrap(),
                initial & mask
            );
            assert_eq!(
                m.read_u64(0x1000).unwrap(),
                (initial & !mask) | (desired & mask)
            );
            let before = m.read_u64(0x1000).unwrap();
            assert_eq!(
                m.compare_exchange_single_thread(0x1000, bytes, desired ^ 1, 0, true, true)
                    .unwrap(),
                desired & mask
            );
            assert_eq!(m.read_u64(0x1000).unwrap(), before);
        }
    }

    #[test]
    fn cas_requires_read_and_write_permissions_even_when_comparison_would_fail() {
        for permissions in [READ, WRITE, 0] {
            let mut m = Memory::new(0x10000);
            m.map(0x1000, PAGE_SIZE, permissions, STATE_NORMAL, "restricted")
                .unwrap();
            m.initialize(0x1000, &7u64.to_le_bytes()).unwrap();
            for expected in [7, 8] {
                assert!(matches!(
                    m.compare_exchange_single_thread(0x1000, 8, expected, 9, true, true),
                    Err(Trap::MemoryFault {
                        address: 0x1000,
                        ..
                    })
                ));
            }
            m.set_permissions(0x1000, PAGE_SIZE, READ).unwrap();
            assert_eq!(m.read_u64(0x1000).unwrap(), 7);
        }
    }

    #[test]
    fn cas_alignment_unmapped_and_translated_code_faults_do_not_write() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "atomic data")
            .unwrap();
        m.write_u64(0x1000, u64::MAX).unwrap();
        for bytes in [2, 4, 8] {
            assert!(matches!(
                m.compare_exchange_single_thread(0x1001, bytes, u64::MAX, 0, false, false),
                Err(Trap::MemoryFault {
                    address: 0x1001,
                    ..
                })
            ));
            assert_eq!(m.read_u64(0x1000).unwrap(), u64::MAX);
        }
        assert!(matches!(
            m.compare_exchange_single_thread(0x2000, 8, 0, 1, false, false),
            Err(Trap::MemoryFault {
                address: 0x2000,
                ..
            })
        ));
        assert!(matches!(
            m.compare_exchange_single_thread(0x10000, 8, 0, 1, false, false),
            Err(Trap::MemoryFault { .. })
        ));
        assert!(matches!(
            m.compare_exchange_single_thread(0x1000, 3, 0, 1, false, false),
            Err(Trap::InvalidState { .. })
        ));
        m.protect_translated_code(0x1000, PAGE_SIZE).unwrap();
        for expected in [u64::MAX, 0] {
            assert!(matches!(
                m.compare_exchange_single_thread(0x1000, 8, expected, 1, false, false),
                Err(Trap::InvalidState { .. })
            ));
        }
        assert_eq!(m.read_u64(0x1000).unwrap(), u64::MAX);
    }

    #[test]
    fn exclusive_pair_succeeds_once_zero_extends_and_preserves_neighbors() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        for bytes in [1u8, 2, 4, 8] {
            for ordered in [false, true] {
                m.write_u64(0x1000, 0x8877_6655_4433_2211).unwrap();
                m.write_u64(0x1008, u64::MAX).unwrap();
                let mask = u64::MAX >> (64 - u32::from(bytes) * 8);
                let loaded =
                    m.load_exclusive_single_thread(0x1008 - u64::from(bytes), bytes, ordered);
                let shift = 64 - u32::from(bytes) * 8;
                assert_eq!(loaded.unwrap(), (0x8877_6655_4433_2211 >> shift) & mask);
                assert_eq!(
                    m.exclusive_reservation(),
                    Some((0x1008 - u64::from(bytes), bytes))
                );
                let stored = m
                    .store_exclusive_single_thread(
                        0x1008 - u64::from(bytes),
                        bytes,
                        0x0123_4567_89ab_cdef,
                        ordered,
                    )
                    .unwrap();
                assert!(stored);
                assert_eq!(m.exclusive_reservation(), None);
                assert_eq!(m.read_u64(0x1008).unwrap(), u64::MAX);
                let expected = if bytes == 8 {
                    0x0123_4567_89ab_cdef
                } else {
                    (0x8877_6655_4433_2211 & (u64::MAX >> (u32::from(bytes) * 8)))
                        | ((0x0123_4567_89ab_cdef & mask) << shift)
                };
                assert_eq!(m.read_u64(0x1000).unwrap(), expected);
                // The monitor is open again: a repeated store must fail.
                assert!(
                    !m.store_exclusive_single_thread(0x1008 - u64::from(bytes), bytes, 0, ordered)
                        .unwrap()
                );
                assert_eq!(m.read_u64(0x1000).unwrap(), expected);
            }
        }
    }

    #[test]
    fn exclusive_store_fails_without_matching_reservation_and_always_opens_monitor() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        m.write_u64(0x1000, 7).unwrap();
        assert!(
            !m.store_exclusive_single_thread(0x1000, 8, 9, false)
                .unwrap()
        );
        for (address, bytes) in [(0x1008, 8), (0x1000, 4), (0x1004, 4)] {
            m.load_exclusive_single_thread(0x1000, 8, false).unwrap();
            assert!(
                !m.store_exclusive_single_thread(address, bytes, 9, true)
                    .unwrap()
            );
            assert_eq!(m.exclusive_reservation(), None);
        }
        // A newer LDXR replaces the older reservation.
        m.load_exclusive_single_thread(0x1000, 8, false).unwrap();
        m.load_exclusive_single_thread(0x1010, 4, false).unwrap();
        assert!(
            !m.store_exclusive_single_thread(0x1000, 8, 9, false)
                .unwrap()
        );
        m.load_exclusive_single_thread(0x1000, 8, false).unwrap();
        m.clear_exclusive();
        assert!(
            !m.store_exclusive_single_thread(0x1000, 8, 9, false)
                .unwrap()
        );
        assert_eq!(m.read_u64(0x1000).unwrap(), 7);
        assert_eq!(m.read_u64(0x1008).unwrap(), 0);
    }

    #[test]
    fn overlapping_stores_and_layout_changes_clear_the_reservation_but_disjoint_stores_do_not() {
        let mut m = Memory::new(0x20000);
        m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_CODE_DATA, "data")
            .unwrap();
        m.map(0x3000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "other")
            .unwrap();
        m.load_exclusive_single_thread(0x1010, 8, false).unwrap();
        m.write_u64(0x1008, 1).unwrap();
        m.write_u64(0x1018, 1).unwrap();
        m.write_u32(0x3010, 1).unwrap();
        assert!(
            m.store_exclusive_single_thread(0x1010, 8, 5, false)
                .unwrap()
        );
        // Overlap at the last byte, the whole span, and straddling the start.
        for (overlap, len) in [(0x1017u64, 1usize), (0x1010, 8), (0x100e, 4)] {
            m.load_exclusive_single_thread(0x1010, 8, false).unwrap();
            m.write(overlap, &vec![2; len]).unwrap();
            assert_eq!(m.exclusive_reservation(), None, "{overlap:#x}");
        }
        // Adjacent stores that end at or begin after the marked bytes do not.
        m.load_exclusive_single_thread(0x1010, 8, false).unwrap();
        m.write(0x100c, &[3; 4]).unwrap();
        m.write(0x1018, &[3; 4]).unwrap();
        assert_eq!(m.exclusive_reservation(), Some((0x1010, 8)));
        m.clear_exclusive();
        m.load_exclusive_single_thread(0x1010, 8, false).unwrap();
        m.compare_exchange_single_thread(0x1010, 8, 0, 0, false, false)
            .unwrap();
        // A failed CAS performs no store, so the reservation survives it.
        assert!(m.exclusive_reservation().is_some());
        m.fetch_add_single_thread(0x1014, 4, 0, false, false)
            .unwrap();
        assert_eq!(m.exclusive_reservation(), None);
        // A store through a stack alias of the same backing clears it.
        m.map_stack_alias(0x8000, 0x1000, PAGE_SIZE).unwrap();
        m.load_exclusive_single_thread(0x8020, 4, false).unwrap();
        m.write_u64(0x8028, 3).unwrap();
        assert!(m.exclusive_reservation().is_some());
        m.write_u8(0x8023, 3).unwrap();
        assert_eq!(m.exclusive_reservation(), None);
        m.load_exclusive_single_thread(0x3000, 8, false).unwrap();
        m.set_permissions(0x3000, PAGE_SIZE, READ).unwrap();
        assert_eq!(m.exclusive_reservation(), None);
        m.load_exclusive_single_thread(0x3000, 8, false).unwrap();
        m.map(0x5000, PAGE_SIZE, READ, STATE_NORMAL, "new").unwrap();
        assert_eq!(m.exclusive_reservation(), None);
    }

    #[test]
    fn exclusive_alignment_permission_and_code_protection_faults_change_nothing() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, PAGE_SIZE, READ | WRITE, STATE_NORMAL, "data")
            .unwrap();
        m.map(0x2000, PAGE_SIZE, WRITE, STATE_NORMAL, "write-only")
            .unwrap();
        m.map(0x3000, PAGE_SIZE, READ | WRITE, STATE_CODE_DATA, "code")
            .unwrap();
        m.protect_translated_code(0x3000, PAGE_SIZE).unwrap();
        m.write_u64(0x1000, 0x55).unwrap();
        for bytes in [2u8, 4, 8] {
            assert!(matches!(
                m.load_exclusive_single_thread(0x1001, bytes, false),
                Err(Trap::MemoryFault {
                    address: 0x1001,
                    ..
                })
            ));
        }
        // LDXR needs READ; an unmapped or write-only address faults and keeps
        // whatever reservation already existed.
        m.load_exclusive_single_thread(0x1000, 8, false).unwrap();
        for address in [0x2000, 0x5000, 0x10000] {
            assert!(matches!(
                m.load_exclusive_single_thread(address, 8, true),
                Err(Trap::MemoryFault { .. })
            ));
            assert_eq!(m.exclusive_reservation(), Some((0x1000, 8)));
        }
        // Unaligned STXR faults even when the monitor would fail.
        assert!(matches!(
            m.store_exclusive_single_thread(0x1004, 8, 1, false),
            Err(Trap::MemoryFault {
                address: 0x1004,
                ..
            })
        ));
        assert_eq!(m.exclusive_reservation(), Some((0x1000, 8)));
        for bytes in [0u8, 3, 16] {
            assert!(matches!(
                m.load_exclusive_single_thread(0x1000, bytes, false),
                Err(Trap::InvalidState { .. })
            ));
            assert!(matches!(
                m.store_exclusive_single_thread(0x1000, bytes, 0, false),
                Err(Trap::InvalidState { .. })
            ));
        }
        // A matching STXR checks WRITE before committing; the fault leaves
        // memory and the reservation intact so nothing is half-done.
        let mut read_only = Memory::new(0x10000);
        read_only
            .map(0x1000, PAGE_SIZE, READ, STATE_NORMAL, "ro")
            .unwrap();
        read_only
            .load_exclusive_single_thread(0x1000, 4, false)
            .unwrap();
        assert!(matches!(
            read_only.store_exclusive_single_thread(0x1000, 4, 9, false),
            Err(Trap::MemoryFault {
                address: 0x1000,
                ..
            })
        ));
        assert_eq!(read_only.exclusive_reservation(), Some((0x1000, 4)));
        assert_eq!(read_only.read_u32(0x1000).unwrap(), 0);
        // A mismatched STXR to read-only memory fails cleanly without faulting.
        read_only.clear_exclusive();
        assert!(
            !read_only
                .store_exclusive_single_thread(0x1000, 4, 9, false)
                .unwrap()
        );
        m.load_exclusive_single_thread(0x3000, 8, false).unwrap();
        assert!(matches!(
            m.store_exclusive_single_thread(0x3000, 8, 1, false),
            Err(Trap::InvalidState { .. })
        ));
        assert_eq!(m.read_u64(0x3000).unwrap(), 0);
        assert_eq!(m.read_u64(0x1000).unwrap(), 0x55);
    }

    #[test]
    fn sparse_memory_zeroes_and_crosses_pages() {
        let mut m = Memory::new(1 << 39);
        m.map(0x1000, 0x10000000, READ | WRITE, STATE_NORMAL, "heap")
            .unwrap();
        assert_eq!(m.resident_bytes(), 0);
        assert_eq!(m.read_u64(0x1fff).unwrap(), 0);
        m.write_u64(0x1fff, 0x123456789abcdef0).unwrap();
        assert_eq!(m.read_u64(0x1fff).unwrap(), 0x123456789abcdef0);
        assert_eq!(m.resident_bytes(), 2 * PAGE_SIZE);
    }

    #[test]
    fn faulting_cross_region_write_is_atomic() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "rw")
            .unwrap();
        m.map(0x2000, 0x1000, READ, STATE_CODE, "r").unwrap();
        assert!(m.write_u32(0x1ffe, 0xffffffff).is_err());
        assert_eq!(m.read_u16(0x1ffe).unwrap(), 0);
        assert!(m.map(0x1000, 0x2000, READ, STATE_CODE, "overlap").is_err());
    }

    #[test]
    fn query_reports_whole_gaps_and_wrapping_end() {
        let mut m = Memory::new(0x10000);
        m.map(0x2000, 0x2000, READ, STATE_CODE, "code").unwrap();
        let gap = m.query(0x1000);
        assert_eq!((gap.base, gap.size, gap.state), (0, 0x2000, STATE_FREE));
        let code = m.query(0x2345);
        assert_eq!((code.base, code.size), (0x2000, 0x2000));
        let end = m.query(0x10000);
        assert_eq!(end.base.wrapping_add(end.size), 0);
        assert_eq!(end.state, STATE_INACCESSIBLE);
    }

    #[test]
    fn permission_changes_split_without_losing_pages() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, 0x3000, READ | WRITE, STATE_CODE_DATA, "data")
            .unwrap();
        m.write_u32(0x2000, 42).unwrap();
        m.set_permissions(0x2000, 0x1000, READ).unwrap();
        assert_eq!(m.read_u32(0x2000).unwrap(), 42);
        assert!(m.write_u32(0x2000, 43).is_err());
        m.write_u32(0x1000, 7).unwrap();
        assert_eq!(m.mappings().count(), 3);
    }

    #[test]
    fn translated_text_cannot_be_modified_after_permission_change() {
        let mut m = Memory::new(0x10000);
        m.map(0x1000, 0x1000, READ | EXECUTE, STATE_CODE, "text")
            .unwrap();
        m.initialize(0x1000, &[1, 2, 3, 4]).unwrap();
        m.protect_translated_code(0x1000, 0x1000).unwrap();
        m.set_permissions(0x1000, 0x1000, READ | WRITE).unwrap();
        assert!(m.write_u32(0x1000, 0).is_err());
    }
}
