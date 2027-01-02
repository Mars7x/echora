use std::ops::Range;

/// A Vulkan device address interval backed by a continuous range in a
/// guest memory file. Different Vulkan imports may name the same bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedSpan {
    pub device: Range<u64>,
    pub file: i32,
    pub offset: u64,
}

/// One continuous stretch of GPU virtual address space backed by a
/// continuous range in a guest memory file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedPages {
    gpu: Range<u64>,
    max_gpu_end: u64,
    pub file: i32,
    pub offset: u64,
}

/// The file bytes a GPU write may touch through the current page table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileRange {
    pub file: i32,
    pub bytes: Range<u64>,
}

/// A page table snapshot indexed by backing file offsets. A file range can
/// map to several virtual addresses, including aliases from other pools.
pub(super) struct FilePageIndex {
    spans: Vec<FilePageSpan>,
    // Nearby uniform reads often start in the same span. A collision
    // costs a search, never a cached answer about pending writes.
    hints: [std::sync::atomic::AtomicUsize; 128],
}

struct FilePageSpan {
    file: i32,
    bytes: Range<u64>,
    max_end: u64,
    gpu_start: u64,
}

impl FilePageIndex {
    /// Broad writes are expensive to expand and sort into file ranges.
    /// Keep the forward projection for smaller writes and multi-range plans.
    pub(super) fn benefits_from_lookup(mapping: &[SharedPages], writes: &[Range<u64>]) -> bool {
        let [write] = writes else {
            return false;
        };
        let first = mapping.partition_point(|span| span.max_gpu_end <= write.start);
        let last = mapping.partition_point(|span| span.gpu.start < write.end);
        last.saturating_sub(first) >= 512
    }

    pub(super) fn new(mapping: &[SharedPages]) -> Option<Self> {
        let mut spans = Vec::with_capacity(mapping.len());
        for span in mapping {
            let end = span.offset.checked_add(span.gpu.end - span.gpu.start)?;
            spans.push(FilePageSpan {
                file: span.file,
                bytes: span.offset..end,
                max_end: 0,
                gpu_start: span.gpu.start,
            });
        }
        spans.sort_unstable_by_key(|span| (span.file, span.bytes.start));
        let mut previous = None;
        let mut max_end = 0;
        for span in &mut spans {
            if previous != Some(span.file) {
                max_end = 0;
                previous = Some(span.file);
            }
            max_end = max_end.max(span.bytes.end);
            span.max_end = max_end;
        }
        Some(Self {
            spans,
            hints: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0)),
        })
    }

    /// Check whether any mapping of these file bytes overlaps the sorted,
    /// disjoint virtual ranges the submission can write.
    pub(super) fn intersects(&self, file: i32, bytes: Range<u64>, writes: &[Range<u64>]) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        // The spans are immutable and only valid partition positions
        // are stored. Recheck both sides of the boundary against the
        // current file and offset, including after a concurrent lookup.
        // The prefix maximum keeps earlier, longer aliases in the scan.
        let hint = &self.hints[(bytes.start >> 16) as usize % self.hints.len()];
        let guess = hint.load(Relaxed);
        let earlier = |span: &FilePageSpan| (span.file, span.max_end) <= (file, bytes.start);
        let first = if (guess == 0 || earlier(&self.spans[guess - 1]))
            && !self.spans.get(guess).is_some_and(earlier)
        {
            guess
        } else {
            let first = self.spans.partition_point(earlier);
            hint.store(first, Relaxed);
            first
        };
        self.spans[first..]
            .iter()
            .take_while(|span| span.file == file && span.bytes.start < bytes.end)
            .any(|span| {
                let lo = bytes.start.max(span.bytes.start);
                let hi = bytes.end.min(span.bytes.end);
                if lo >= hi {
                    return false;
                }
                let start = span.gpu_start + (lo - span.bytes.start);
                let end = span.gpu_start + (hi - span.bytes.start);
                let first = writes.partition_point(|write| write.end <= start);
                writes.get(first).is_some_and(|write| write.start < end)
            })
    }
}

/// Starts of runs of unmapped or consecutive device pages. Each bit
/// describes one page. A second bitmap lets projection skip 4,096 pages
/// at a time without reading the page table in long runs or empty holes.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct PageRunHints {
    starts: Vec<u64>,
    nonempty: Vec<u64>,
}

impl PageRunHints {
    const BLOCK: usize = u64::BITS as usize;

    pub(super) fn new(entries: &[u64], page_size: u64) -> Self {
        let blocks = entries.len().div_ceil(Self::BLOCK);
        let mut hints = Self {
            starts: vec![0; blocks],
            nonempty: vec![0; blocks.div_ceil(Self::BLOCK)],
        };
        for block in 0..blocks {
            hints.refresh(entries, page_size, block);
        }
        hints
    }

    fn refresh(&mut self, entries: &[u64], page_size: u64, block: usize) {
        let first = block * Self::BLOCK;
        let chunk = &entries[first..(first + Self::BLOCK).min(entries.len())];
        let mut previous = if first == 0 { 0 } else { entries[first - 1] };
        let mut bits = 0;
        if previous != 0 || chunk != [0; Self::BLOCK] {
            for (index, &address) in chunk.iter().enumerate() {
                let expected = if previous == 0 {
                    Some(0)
                } else {
                    previous.checked_add(page_size)
                };
                if expected != Some(address) {
                    bits |= 1 << index;
                }
                previous = address;
            }
        }
        // The first page always begins a run, even when it is unmapped.
        self.starts[block] = bits | u64::from(first == 0);
        let occupied = &mut self.nonempty[block / Self::BLOCK];
        let mask = 1 << (block % Self::BLOCK);
        if self.starts[block] == 0 {
            *occupied &= !mask;
        } else {
            *occupied |= mask;
        }
    }

    /// Growth appends zeros. Only the first appended page can start a new
    /// run. On shrink, discard bits past the end, including in partial words.
    pub(super) fn resize(&mut self, previous: usize, entries: &[u64], page_size: u64) {
        if previous == entries.len() {
            return;
        }
        let blocks = entries.len().div_ceil(Self::BLOCK);
        self.starts.resize(blocks, 0);
        self.nonempty.resize(blocks.div_ceil(Self::BLOCK), 0);
        if previous < entries.len() {
            self.refresh(entries, page_size, previous / Self::BLOCK);
        } else if blocks != 0 {
            let last = (blocks - 1) / Self::BLOCK;
            self.nonempty[last] &= u64::MAX >> ((Self::BLOCK - blocks % Self::BLOCK) % Self::BLOCK);
            self.refresh(entries, page_size, blocks - 1);
        }
    }

    pub(super) fn update(&mut self, entries: &[u64], page_size: u64, patches: &[Range<u64>]) {
        let mut next = 0;
        for patch in patches.iter().filter(|p| !p.is_empty()) {
            let start = (patch.start as usize / Self::BLOCK).max(next);
            // The page immediately after a patch also looks at its predecessor.
            let end = (patch.end as usize / Self::BLOCK + 1).min(self.starts.len());
            for block in start..end {
                self.refresh(entries, page_size, block);
            }
            next = end;
        }
    }

    fn set_bits(mut mask: u64, base: usize) -> impl Iterator<Item = usize> {
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            Some(base + bit)
        })
    }

    fn runs(&self, length: usize) -> impl Iterator<Item = Range<usize>> {
        let mut starts = self
            .nonempty
            .iter()
            .enumerate()
            .flat_map(|(index, &mask)| Self::set_bits(mask, index * Self::BLOCK))
            .flat_map(|index| Self::set_bits(self.starts[index], index * Self::BLOCK));
        let mut first = starts.next();
        std::iter::from_fn(move || {
            let start = first?;
            first = starts.next();
            Some(start..first.unwrap_or(length))
        })
    }
}

#[cfg(test)]
pub(super) fn project_table(
    first_gpu: u64,
    page_size: u64,
    entries: &[u64],
    imported: Vec<ImportedSpan>,
) -> Option<Vec<SharedPages>> {
    project_table_with_hints(
        first_gpu,
        page_size,
        entries,
        &PageRunHints::new(entries, page_size),
        imported,
    )
}

pub(super) fn project_table_with_hints(
    first_gpu: u64,
    page_size: u64,
    entries: &[u64],
    hints: &PageRunHints,
    imported: Vec<ImportedSpan>,
) -> Option<Vec<SharedPages>> {
    project_runs(
        first_gpu,
        page_size,
        entries,
        hints.runs(entries.len()),
        imported,
    )
}

fn project_runs(
    first_gpu: u64,
    page_size: u64,
    entries: &[u64],
    runs: impl Iterator<Item = Range<usize>>,
    mut imported: Vec<ImportedSpan>,
) -> Option<Vec<SharedPages>> {
    imported.sort_unstable_by_key(|span| span.device.start);
    let mut furthest = 0;
    let maximum_ends: Vec<_> = imported
        .iter()
        .map(|span| {
            furthest = furthest.max(span.device.end);
            furthest
        })
        .collect();
    let mut mapped: Vec<SharedPages> = Vec::new();
    let mut max_gpu_end = 0;
    for run in runs {
        let first = run.start;
        let address = entries[first];
        if address == 0 {
            continue;
        }
        let end = address.checked_add((run.len() as u64).checked_mul(page_size)?)?;
        let gpu = first_gpu.checked_add((first as u64).checked_mul(page_size)?)?;
        let since = maximum_ends.partition_point(|&end| end <= address);
        // Imports are ordered by start. Stop at the first later import
        // instead of searching for the upper bound before the same walk.
        for span in &imported[since..] {
            if span.device.start >= end {
                break;
            }
            let start = span.device.start.max(address);
            let stop = span.device.end.min(end);
            if start < stop {
                let gpu = gpu.checked_add(start - address)?..gpu.checked_add(stop - address)?;
                let offset = span.offset.checked_add(start - span.device.start)?;
                max_gpu_end = max_gpu_end.max(gpu.end);
                // Adjacent GPU pages can have distinct Vulkan imports but
                // still map the same contiguous guest-file bytes. Merge
                // their equivalent mappings once, rather than walking
                // both imports for every subsequent write projection.
                if let Some(last) = mapped.last_mut()
                    && last.file == span.file
                    && gpu.start <= last.gpu.end
                    && last.offset.checked_add(gpu.start - last.gpu.start) == Some(offset)
                {
                    last.gpu.end = last.gpu.end.max(gpu.end);
                    last.max_gpu_end = max_gpu_end;
                    continue;
                }
                mapped.push(SharedPages {
                    gpu,
                    max_gpu_end,
                    file: span.file,
                    offset,
                });
            }
        }
    }
    Some(mapped)
}

/// Count the calls, input writes, file ranges before merging and mapping
/// spans walked for this backend's current profiling interval.
pub(super) fn project_writes(
    mapping: &[SharedPages],
    writes: &[Range<u64>],
    counters: &std::cell::Cell<[u64; 4]>,
) -> Option<Vec<FileRange>> {
    let mut physical: Vec<FileRange> = Vec::new();
    let mut walked = 0u64;
    for write in writes {
        // Page-table runs and the imports within each run both start in
        // ascending order. The prefix maximum also accounts for nested
        // imports whose end precedes an earlier import's end.
        let first = mapping.partition_point(|span| span.max_gpu_end <= write.start);
        for span in mapping[first..]
            .iter()
            .take_while(|span| span.gpu.start < write.end)
        {
            walked += 1;
            let lo = span.gpu.start.max(write.start);
            let hi = span.gpu.end.min(write.end);
            if lo < hi {
                let start = span.offset.checked_add(lo - span.gpu.start)?;
                let end = span.offset.checked_add(hi - span.gpu.start)?;
                // Contiguous imports often project adjacent bytes of the
                // same file even when their Vulkan address ranges differ.
                if let Some(last) = physical.last_mut()
                    && last.file == span.file
                    && start <= last.bytes.end
                    && end >= last.bytes.start
                {
                    last.bytes.start = last.bytes.start.min(start);
                    last.bytes.end = last.bytes.end.max(end);
                } else {
                    physical.push(FileRange {
                        file: span.file,
                        bytes: start..end,
                    });
                }
            }
        }
    }
    let [calls, inputs, outputs, spans] = counters.get();
    counters.set([
        calls + 1,
        inputs + writes.len() as u64,
        outputs + physical.len() as u64,
        spans + walked,
    ]);
    physical.sort_unstable_by_key(|range| (range.file, range.bytes.start));
    physical.dedup_by(|next, previous| {
        if previous.file == next.file && next.bytes.start <= previous.bytes.end {
            previous.bytes.end = previous.bytes.end.max(next.bytes.end);
            true
        } else {
            false
        }
    });
    Some(physical)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_runs(entries: &[u64], page_size: u64) -> impl Iterator<Item = Range<usize>> {
        let mut page = 0;
        std::iter::from_fn(move || {
            let first = page;
            let &address = entries.get(first)?;
            let step = if address == 0 { 0 } else { page_size };
            page += 1;
            while page < entries.len() && entries[page - 1].checked_add(step) == Some(entries[page])
            {
                page += 1;
            }
            Some(first..page)
        })
    }

    #[test]
    fn run_bits_track_patches_across_summary_words_and_following_pages() {
        let mut entries = vec![0; 4096 * 3 + 5];
        let mut hints = PageRunHints::new(&entries, 4096);
        let check = |entries: &[u64], hints: &PageRunHints| {
            assert!(hints.runs(entries.len()).eq(scalar_runs(entries, 4096)));
            assert_eq!(hints, &PageRunHints::new(entries, 4096));
        };
        for index in [63, 64, 4095, 4096, 8191, 8192, 63, 4096, 12292] {
            entries[index] ^= ((index + 1) as u64) * 4096;
            hints.update(
                &entries,
                4096,
                std::slice::from_ref(&(index as u64..(index + 1) as u64)),
            );
            check(&entries, &hints);
        }
        for size in [8192, 8191, 8193, 4097, 4096, 4095, 4353, 1, 0, 4097, 131072] {
            let previous = entries.len();
            entries.resize(size, 0);
            hints.resize(previous, &entries, 4096);
            check(&entries, &hints);
        }
    }

    #[test]
    fn resized_page_runs_match_a_full_scan_across_partial_blocks() {
        let page = 4096;
        let mut entries = Vec::new();
        let mut hints = PageRunHints::new(&entries, page);
        for size in [257, 258, 300, 900, 511, 256, 255, 256, 1024, 1, 0, 517] {
            let previous = entries.len();
            entries.resize(size, 0);
            hints.resize(previous, &entries, page);
            assert_eq!(hints, PageRunHints::new(&entries, page));
            // Alternate holes and consecutive device pages before the next resize.
            for (i, value) in entries.iter_mut().enumerate() {
                *value = if (i / PageRunHints::BLOCK + size).is_multiple_of(3) {
                    0
                } else {
                    (1 + i as u64) * page
                };
            }
            hints.update(&entries, page, std::slice::from_ref(&(0..size as u64)));
        }
    }

    #[test]
    fn page_run_hints_follow_holes_remaps_and_short_final_blocks() {
        let page = 16;
        let mut entries: Vec<_> = (0..803).map(|index| 0x2000 + index * page).collect();
        let mut hints = PageRunHints::new(&entries, page);
        let imports = vec![
            ImportedSpan {
                device: 0x2000..0x8000,
                file: 1,
                offset: 12,
            },
            ImportedSpan {
                device: 0x2ff0..0x3800,
                file: 2,
                offset: 0,
            },
        ];
        let check = |entries: &[u64], hints: &PageRunHints| {
            assert_eq!(
                project_table_with_hints(0x1500, page, entries, hints, imports.clone()),
                project_runs(
                    0x1500,
                    page,
                    entries,
                    scalar_runs(entries, page),
                    imports.clone()
                ),
            );
        };
        check(&entries, &hints);
        for (start, end, base) in [
            (16, 255, 0),
            (255, 513, 0),
            (400, 770, 0x3000),
            (766, 803, 0),
            (0, 256, 0),
            (0, 17, 0x4000),
        ] {
            for (i, entry) in entries[start..end].iter_mut().enumerate() {
                *entry = if base == 0 {
                    0
                } else {
                    base + (i as u64) * page
                };
            }
            // Separate modified intervals can fall into the same hint block.
            let mid = (start + end) / 2;
            hints.update(
                &entries,
                page,
                &[start as u64..mid as u64, mid as u64..end as u64],
            );
            assert_eq!(hints, PageRunHints::new(&entries, page));
            check(&entries, &hints);
        }
        entries[800] = u64::MAX;
        hints.update(&entries, page, &[800..801]);
        assert!(project_table_with_hints(0, page, &entries, &hints, imports).is_none());
    }

    #[test]
    fn projects_aliases_holes_and_noncontiguous_pages() {
        let imports = [
            ImportedSpan {
                device: 400..500,
                file: 1,
                offset: 1000,
            },
            ImportedSpan {
                device: 800..920,
                file: 1,
                offset: 1000,
            },
            ImportedSpan {
                device: 920..1000,
                file: 1,
                offset: 5000,
            },
        ];
        let map = project_table(
            100,
            20,
            &[800, 820, 0, 400, 420, 0, 500, 900, 920],
            imports.to_vec(),
        )
        .unwrap();
        let bounds = [105..111, 170..194, 220..270, 700..10000];
        let writes = project_writes(&map, &bounds, &Default::default()).unwrap();
        assert_eq!(
            writes,
            [
                FileRange {
                    file: 1,
                    bytes: 1005..1034
                },
                FileRange {
                    file: 1,
                    bytes: 1100..1120
                },
                FileRange {
                    file: 1,
                    bytes: 5000..5010
                },
            ]
        );
        assert_eq!(
            project_writes(&map, &[140..159], &Default::default()).unwrap(),
            []
        );
        // A different Vulkan buffer and GPU virtual address can write
        // the same guest file bytes.
        let aliased = project_writes(&map, &[165..175], &Default::default()).unwrap();
        assert_eq!(
            aliased,
            [FileRange {
                file: 1,
                bytes: 1005..1015
            }]
        );
    }

    #[test]
    fn projects_writes_past_the_end_of_a_nested_import() {
        let mapping = project_table(
            100,
            20,
            &[800, 820, 840, 860],
            vec![
                ImportedSpan {
                    device: 800..880,
                    file: 2,
                    offset: 1000,
                },
                ImportedSpan {
                    device: 820..840,
                    file: 1,
                    offset: 2000,
                },
            ],
        )
        .unwrap();
        let writes = project_writes(&mapping, &[150..170, 110..160], &Default::default()).unwrap();
        assert_eq!(
            writes,
            [
                FileRange {
                    file: 1,
                    bytes: 2000..2020,
                },
                FileRange {
                    file: 2,
                    bytes: 1010..1070,
                },
            ]
        );
    }

    #[test]
    fn file_page_lookup_preserves_gaps_overlaps_and_aliases() {
        let imports = vec![
            ImportedSpan {
                device: 400..480,
                file: 1,
                offset: 1000,
            },
            ImportedSpan {
                device: 420..440,
                file: 1,
                offset: 1005,
            },
            ImportedSpan {
                device: 800..860,
                file: 1,
                offset: 1010,
            },
            ImportedSpan {
                device: 800..860,
                file: 2,
                offset: 1000,
            },
        ];
        let mapping =
            project_table(100, 20, &[400, 420, 440, 460, 0, 800, 820, 840], imports).unwrap();
        let writes = [115..122, 141..145, 190..220, 230..247];
        let expected = project_writes(&mapping, &writes, &Default::default()).unwrap();
        let index = FilePageIndex::new(&mapping).unwrap();
        for file in 0..=3 {
            for start in 990..1090 {
                for size in [1, 2, 8, 64] {
                    let bytes = start..start + size;
                    assert_eq!(
                        index.intersects(file, bytes.clone(), &writes),
                        expected.iter().any(|range| {
                            range.file == file
                                && range.bytes.start < bytes.end
                                && bytes.start < range.bytes.end
                        }),
                        "file {file} range {bytes:?}",
                    );
                }
            }
        }
    }

    #[test]
    fn lookup_hints_survive_collisions_aliases_and_changing_writes() {
        // Repeatedly use one hint slot with different files, offsets,
        // aliases, gaps, and queries beyond the very last span.
        let stride = 128 << 16;
        let mapping = vec![
            SharedPages {
                gpu: 100..180,
                max_gpu_end: 180,
                file: 1,
                offset: 0,
            },
            SharedPages {
                gpu: 200..208,
                max_gpu_end: 208,
                file: 1,
                offset: 16,
            },
            SharedPages {
                gpu: 300..330,
                max_gpu_end: 330,
                file: 1,
                offset: stride,
            },
            SharedPages {
                gpu: 400..480,
                max_gpu_end: 480,
                file: 2,
                offset: 0,
            },
        ];
        let index = FilePageIndex::new(&mapping).unwrap();
        for start in [0, stride, 16, 24, 18, 80, 2 * stride, stride - 1, 79, 0] {
            for file in [1, 2, 3, 0, 1] {
                for writes in [vec![], vec![116..119, 302..318], vec![200..208, 400..480]] {
                    let projected = project_writes(&mapping, &writes, &Default::default()).unwrap();
                    let bytes = start..start + 8;
                    let expected = projected.iter().any(|range| {
                        range.file == file
                            && range.bytes.start < bytes.end
                            && bytes.start < range.bytes.end
                    });
                    assert_eq!(index.intersects(file, bytes, &writes), expected);
                }
            }
        }
    }

    #[test]
    fn coalesces_adjacent_equivalent_imports_but_preserves_aliases() {
        let mapping = project_table(
            1000,
            16,
            &[0x1000, 0x2000, 0x2010, 0x3000, 0x4000, 0, 0x5000],
            vec![
                ImportedSpan {
                    device: 0x1000..0x1010,
                    file: 1,
                    offset: 100,
                },
                ImportedSpan {
                    device: 0x2000..0x2020,
                    file: 1,
                    offset: 116,
                },
                ImportedSpan {
                    device: 0x2008..0x2018,
                    file: 1,
                    offset: 124,
                },
                ImportedSpan {
                    device: 0x3000..0x3010,
                    file: 1,
                    offset: 100,
                },
                ImportedSpan {
                    device: 0x4000..0x4010,
                    file: 2,
                    offset: 116,
                },
                ImportedSpan {
                    device: 0x5000..0x5010,
                    file: 2,
                    offset: 132,
                },
            ],
        )
        .unwrap();
        assert_eq!(mapping.len(), 4);
        assert_eq!(mapping[0].gpu, 1000..1048);
        assert_eq!(mapping[0].max_gpu_end, 1048);
        assert_eq!(
            project_writes(
                &mapping,
                &[1012..1020, 1044..1072, 1096..1100],
                &Default::default()
            )
            .unwrap(),
            [
                FileRange {
                    file: 1,
                    bytes: 100..120
                },
                FileRange {
                    file: 1,
                    bytes: 144..148
                },
                FileRange {
                    file: 2,
                    bytes: 116..124
                },
                FileRange {
                    file: 2,
                    bytes: 132..136
                },
            ]
        );
    }

    #[test]
    fn projected_writes_match_a_bytewise_reference() {
        use std::collections::BTreeSet;
        let imports = vec![
            ImportedSpan {
                device: 256..320,
                file: 1,
                offset: 1000,
            },
            ImportedSpan {
                device: 512..576,
                file: 1,
                offset: 1016,
            },
            ImportedSpan {
                device: 768..784,
                file: 1,
                offset: 3000,
            },
            ImportedSpan {
                device: 784..832,
                file: 1,
                offset: 6000,
            },
        ];
        let mut state = 1u32;
        let mut next = |limit| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 11) as u64 % limit
        };
        let page = 16;
        let first = 1024;
        for _ in 0..80 {
            let entries: Vec<_> = (0..29)
                .map(|_| {
                    let base = [0, 256, 512, 768, 1024][next(5) as usize];
                    if base == 0 { 0 } else { base + next(4) * page }
                })
                .collect();
            let writes: Vec<_> = (0..12)
                .map(|_| {
                    let start = 1000 + next(551);
                    start..start + next(95)
                })
                .collect();
            let mapping = project_table(first, page, &entries, imports.clone()).unwrap();
            let actual: BTreeSet<_> = project_writes(&mapping, &writes, &Default::default())
                .unwrap()
                .into_iter()
                .flat_map(|range| range.bytes.map(move |offset| (range.file, offset)))
                .collect();
            let mut expected = BTreeSet::new();
            for va in writes.into_iter().flatten() {
                let Some(relative) = va.checked_sub(first) else {
                    continue;
                };
                let Some(&bda) = entries.get((relative / page) as usize) else {
                    continue;
                };
                if bda != 0 {
                    let byte = bda + relative % page;
                    for span in imports.iter().filter(|span| span.device.contains(&byte)) {
                        expected.insert((span.file, span.offset + byte - span.device.start));
                    }
                }
            }
            assert_eq!(actual, expected);
        }
    }
}
