//! GPU time per submission (ECHORA_GPU_TIME=1): a timestamp at the start
//! and end of each batch, and every few seconds a line on stderr with the
//! elapsed time covered by submissions, against wall time and CPU waits.
//! ECHORA_GPU_TIME=items adds a ranking of draw and dispatch intervals,
//! which may overlap and include time waiting for earlier commands.
//! It also attributes to each item the time from the previous item's end
//! to its own end, which does not overlap and sums to the batch time.
//! `ECHORA_GPU_TIME_REPORT=file` writes every key's totals there, by
//! draw shaders and targets or dispatch program, since the last restart
//! (ECHORA_PROFILE_FROM).

use ash::vk;
use std::collections::BTreeMap;

/// How often a summary line is written.
const REPORT_EVERY: std::time::Duration = std::time::Duration::from_secs(5);

/// Items timed per submission slot (more are not timed).
const ITEMS: u32 = 1024;

/// Per-item timing (ECHORA_GPU_TIME=items).
#[derive(Default)]
struct ItemTimes {
    pool: vk::QueryPool,
    /// Each slot's items in recording order: slot `i` owns queries from
    /// `i * 2 * ITEMS`, two per item.
    labels: [Vec<(String, String)>; crate::renderer::SLOTS],
    /// First item recorded after the last profile restart in each slot.
    /// MAX excludes batches already in flight, including their tails.
    report_from: [usize; crate::renderer::SLOTS],
    /// Draw preparation can submit the previous command buffer, taking
    /// the debug labels with it. Keep the upcoming item across that flush.
    pending: Option<(u64, String, String)>,
    /// Whether an item is open (started, not ended) in each slot.
    open: [bool; crate::renderer::SLOTS],
    /// Items started inside the open one in each slot: timed as part of it.
    nested: [u32; crate::renderer::SLOTS],
    totals: std::collections::HashMap<String, (f64, u64)>,
    /// By key since the last restart: overlapping and non-overlapping
    /// nanoseconds, and items.
    report: std::collections::HashMap<String, [f64; 3]>,
    /// The first and last present numbers in the report's item labels.
    presents: Option<(u64, u64)>,
    report_path: Option<std::path::PathBuf>,
}

impl ItemTimes {
    fn restart(&mut self) {
        self.report.clear();
        self.presents = None;
        self.report_from.fill(usize::MAX);
    }

    fn begin(&mut self, slot: usize) {
        self.labels[slot].clear();
        self.report_from[slot] = 0;
        self.open[slot] = false;
        self.nested[slot] = 0;
    }

    fn query(&mut self, slot: usize, span: Option<&str>, start: bool) -> Option<u32> {
        let index = self.labels[slot].len();
        if start {
            if self.open[slot] {
                self.nested[slot] += 1;
                return None;
            }
            if index >= ITEMS as usize {
                return None;
            }
            let label = if let Some(span) = span {
                (span.to_owned(), span.to_owned())
            } else if let Some((present, name, key)) = self.pending.take() {
                self.presents = Some(self.presents.map_or((present, present), |(first, last)| {
                    (first.min(present), last.max(present))
                }));
                (name, key)
            } else {
                ("unlabeled".into(), "unlabeled".into())
            };
            self.report_from[slot] = self.report_from[slot].min(index);
            self.labels[slot].push(label);
            self.open[slot] = true;
            Some(index as u32 * 2)
        } else if !self.open[slot] {
            None
        } else if self.nested[slot] > 0 {
            self.nested[slot] -= 1;
            None
        } else {
            self.open[slot] = false;
            Some(index as u32 * 2 - 1)
        }
    }

    fn record(
        &mut self,
        slot: usize,
        ticks: &[u64],
        batch: Option<[u64; 2]>,
        mask: u64,
        period: f64,
    ) {
        let first = self.report_from[slot];
        let mut previous = batch.map(|batch| batch[0]);
        for (index, ((name, key), pair)) in self.labels[slot]
            .drain(..)
            .zip(ticks.chunks_exact(2))
            .enumerate()
        {
            let duration = (pair[1].wrapping_sub(pair[0]) & mask) as f64 * period;
            let total = self.totals.entry(name).or_default();
            total.0 += duration;
            total.1 += 1;
            // Keep the previous end across a restart so the first new item
            // isn't charged for all work since the start of this batch.
            let since = previous.map_or(0, |previous| exclusive_ticks(previous, pair[1], mask));
            if previous.is_none() || since > 0 {
                previous = Some(pair[1]);
            }
            if index >= first {
                let entry = self.report.entry(key).or_default();
                entry[0] += duration;
                entry[1] += since as f64 * period;
                entry[2] += 1.0;
            }
        }
        if first < ticks.len() / 2
            && let (Some(batch), Some(previous)) = (batch, previous)
        {
            let entry = self.report.entry("after items".into()).or_default();
            entry[1] += exclusive_ticks(previous, batch[1], mask) as f64 * period;
            entry[2] += 1.0;
        }
    }

    /// Write the report's totals (ECHORA_GPU_TIME_REPORT).
    fn write_report(&self) {
        if let Some(path) = &self.report_path {
            let mut ranked: Vec<_> = self.report.iter().collect();
            ranked.sort_by(|a, b| b.1[1].total_cmp(&a.1[1]));
            let mut text = format!(
                "# presents {:?}\nexclusive_ms\toverlapping_ms\titems\tkey\n",
                self.presents
            );
            for (key, [overlapping, exclusive, count]) in ranked {
                text += &format!(
                    "{:.3}\t{:.3}\t{count}\t{key}\n",
                    exclusive / 1e6,
                    overlapping / 1e6
                );
            }
            let _ = std::fs::write(path, text);
        }
    }
}

struct BatchTimes {
    mask: u64,
    last_end: Option<u64>,
    next_serial: u64,
    /// A fence can be collected out of submission order. Account for a
    /// batch once the previous batches have been collected.
    pending: BTreeMap<u64, Option<[u64; 2]>>,
    ticks: u64,
    submits: u64,
}

impl BatchTimes {
    fn new(valid_bits: u32) -> Self {
        Self {
            mask: u64::MAX >> (64 - valid_bits),
            last_end: None,
            next_serial: 1,
            pending: BTreeMap::new(),
            ticks: 0,
            submits: 0,
        }
    }

    fn record(&mut self, serial: u64, interval: Option<[u64; 2]>) {
        if serial != self.next_serial {
            self.pending.insert(serial, interval);
            return;
        }
        self.count(interval);
        while let Some(interval) = self.pending.remove(&self.next_serial) {
            self.count(interval);
        }
    }

    fn count(&mut self, interval: Option<[u64; 2]>) {
        self.next_serial += 1;
        let Some([start, end]) = interval else {
            return;
        };
        let duration = end.wrapping_sub(start) & self.mask;
        // Count only the part beyond the previous end if batches overlap.
        // The elapsed time between compared samples must fit the counter.
        let advance = self
            .last_end
            .map_or(duration, |last| end.wrapping_sub(last) & self.mask);
        self.ticks += duration.min(advance);
        self.last_end = Some(end);
        self.submits += 1;
    }
}

pub(crate) struct GpuTimer {
    pool: vk::QueryPool,
    /// Nanoseconds per timestamp tick.
    period: f64,
    /// The fence of each submission slot: slot `i` owns queries 2i, 2i+1.
    fences: [vk::Fence; crate::renderer::SLOTS],
    batches: BatchTimes,
    since: std::time::Instant,
    waited_at_start: u64,
    items: Option<ItemTimes>,
}

impl GpuTimer {
    /// A timer when ECHORA_GPU_TIME is set and the queue has timestamps.
    pub(crate) fn from_env(
        device: &ash::Device,
        period: f32,
        valid_bits: u32,
        fences: [vk::Fence; crate::renderer::SLOTS],
    ) -> Option<Self> {
        if std::env::var_os("ECHORA_GPU_TIME").is_none_or(|value| value == "0") || valid_bits == 0 {
            return None;
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2 * crate::renderer::SLOTS as u32);
        // SAFETY: a valid create info on a live device; destroyed in Drop.
        let pool = unsafe { device.create_query_pool(&info, None) }.ok()?;
        let items = (std::env::var_os("ECHORA_GPU_TIME").is_some_and(|value| value == "items"))
            .then(|| {
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2 * crate::renderer::SLOTS as u32 * ITEMS);
                // SAFETY: as above.
                unsafe { device.create_query_pool(&info, None) }.ok()
            })
            .flatten()
            .map(|pool| ItemTimes {
                pool,
                report_path: std::env::var_os("ECHORA_GPU_TIME_REPORT").map(Into::into),
                ..Default::default()
            });
        Some(Self {
            pool,
            period: f64::from(period),
            fences,
            batches: BatchTimes::new(valid_bits),
            since: std::time::Instant::now(),
            waited_at_start: 0,
            items,
        })
    }

    pub(crate) fn next_draw(
        &mut self,
        present: u64,
        shaders: (u64, u64),
        colors: &[u64],
        depth: Option<u64>,
    ) {
        if let Some(items) = &mut self.items {
            let name = format!("draw {:016x}/{:016x}", shaders.0, shaders.1);
            let key = format!("{name} colors {colors:x?} depth {depth:x?}");
            items.pending = Some((present, name, key));
        }
    }

    pub(crate) fn next_dispatch(&mut self, present: u64, shader: u64) {
        if let Some(items) = &mut self.items {
            let name = format!("dispatch {shader:016x}");
            items.pending = Some((present, name.clone(), name));
        }
    }

    /// A named span or, for None, the next draw or dispatch.
    pub(crate) fn item(
        &mut self,
        device: &ash::Device,
        commands: vk::CommandBuffer,
        fence: vk::Fence,
        span: Option<&str>,
        start: bool,
    ) {
        if self.items.is_none() {
            return;
        }
        let Some(first) = self.first_query(fence) else {
            return;
        };
        let slot = (first / 2) as usize;
        let Some(items) = self.items.as_mut() else {
            return;
        };
        let Some(index) = items.query(slot, span, start) else {
            return;
        };
        let query = slot as u32 * 2 * ITEMS + index;
        // SAFETY: recording; the query was reset when the slot began.
        unsafe {
            device.cmd_write_timestamp(
                commands,
                if start {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                } else {
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE
                },
                items.pool,
                query,
            );
        }
    }

    fn first_query(&self, fence: vk::Fence) -> Option<u32> {
        self.fences
            .iter()
            .position(|known| *known == fence)
            .map(|slot| slot as u32 * 2)
    }

    /// At the start of the slot's recording.
    pub(crate) fn begin(
        &mut self,
        device: &ash::Device,
        commands: vk::CommandBuffer,
        fence: vk::Fence,
    ) {
        let Some(first) = self.first_query(fence) else {
            return;
        };
        if let Some(items) = self.items.as_mut() {
            let slot = (first / 2) as usize;
            items.begin(slot);
            // SAFETY: recording, outside any rendering pass.
            unsafe {
                device.cmd_reset_query_pool(
                    commands,
                    items.pool,
                    slot as u32 * 2 * ITEMS,
                    2 * ITEMS,
                );
            }
        }
        // SAFETY: recording, outside any rendering pass.
        unsafe {
            device.cmd_reset_query_pool(commands, self.pool, first, 2);
            device.cmd_write_timestamp(
                commands,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.pool,
                first,
            );
        }
    }

    /// Just before the slot's command buffer ends.
    pub(crate) fn end(&self, device: &ash::Device, commands: vk::CommandBuffer, fence: vk::Fence) {
        let Some(first) = self.first_query(fence) else {
            return;
        };
        // SAFETY: recording, outside any rendering pass.
        unsafe {
            device.cmd_write_timestamp(
                commands,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                first + 1,
            );
        }
    }

    /// After the slot's fence signaled: count its batch, and report when
    /// due. `waited_us` is the renderer's running total of fence waits.
    pub(crate) fn finished(
        &mut self,
        device: &ash::Device,
        fence: vk::Fence,
        serial: u64,
        waited_us: u64,
    ) {
        let Some(first) = self.first_query(fence) else {
            return;
        };
        let mut ticks = [0u64; 2];
        // SAFETY: both queries were written by the batch the fence covers.
        let read = unsafe {
            device.get_query_pool_results(
                self.pool,
                first,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        self.batches.record(serial, read.ok().map(|()| ticks));
        if let Some(items) = self.items.as_mut() {
            let slot = (first / 2) as usize;
            let complete = items.labels[slot].len() - usize::from(items.open[slot]);
            let batch = read.ok().map(|()| ticks);
            if complete > 0 {
                let mut ticks = vec![0u64; complete * 2];
                // SAFETY: the batch the fence covers wrote these queries.
                let read = unsafe {
                    device.get_query_pool_results(
                        items.pool,
                        slot as u32 * 2 * ITEMS,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64,
                    )
                };
                if read.is_ok() {
                    items.record(slot, &ticks, batch, self.batches.mask, self.period);
                }
            } else if items.report_from[slot] == 0
                && let Some(batch) = batch
            {
                let entry = items
                    .report
                    .entry("batch without items".into())
                    .or_default();
                entry[1] +=
                    (batch[1].wrapping_sub(batch[0]) & self.batches.mask) as f64 * self.period;
                entry[2] += 1.0;
            }
        }
        let elapsed = self.since.elapsed();
        if elapsed >= REPORT_EVERY {
            if let Some(items) = self.items.as_mut() {
                items.write_report();
                let mut ranked: Vec<_> = items.totals.drain().collect();
                ranked.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
                let top: Vec<String> = ranked
                    .iter()
                    .take(10)
                    .map(|(name, (ns, count))| format!("{name} {:.1} ms/{count}", ns / 1e6))
                    .collect();
                eprintln!("gpu items: overlapping intervals: {}", top.join(", "));
            }
            let wall_ms = elapsed.as_secs_f64() * 1e3;
            let busy_ms = std::mem::take(&mut self.batches.ticks) as f64 * self.period / 1e6;
            let submits = std::mem::take(&mut self.batches.submits);
            let waited_ms = waited_us.saturating_sub(self.waited_at_start) as f64 / 1e3;
            eprintln!(
                "gpu time: busy {busy_ms:.0} ms of {wall_ms:.0} ms ({:.0}%), {submits} submits, CPU waited {waited_ms:.0} ms",
                busy_ms * 100.0 / wall_ms
            );
            self.since = std::time::Instant::now();
            self.waited_at_start = waited_us;
        }
    }

    /// Restart the report's totals (ECHORA_PROFILE_FROM).
    pub(crate) fn restart(&mut self) {
        if let Some(items) = self.items.as_mut() {
            items.restart();
        }
    }

    pub(crate) fn destroy(&self, device: &ash::Device) {
        // SAFETY: no submission using the pool is pending (Drop flushed).
        if let Some(items) = &self.items {
            items.write_report();
        }
        unsafe {
            device.destroy_query_pool(self.pool, None);
            if let Some(items) = &self.items {
                device.destroy_query_pool(items.pool, None);
            }
        }
    }
}

/// Ticks from `previous` to `end` when `end` is later, else 0 (an item can
/// finish before the previous one on a counter that may wrap).
fn exclusive_ticks(previous: u64, end: u64, mask: u64) -> u64 {
    let advance = end.wrapping_sub(previous) & mask;
    if advance > mask / 2 { 0 } else { advance }
}

#[cfg(test)]
mod tests {
    use super::{BatchTimes, GpuTimer, ItemTimes, exclusive_ticks};

    #[test]
    fn upcoming_shader_survives_submission_and_nested_spans() {
        let mut timer = GpuTimer {
            pool: Default::default(),
            period: 1.0,
            fences: Default::default(),
            batches: BatchTimes::new(64),
            since: std::time::Instant::now(),
            waited_at_start: 0,
            items: Some(ItemTimes::default()),
        };
        timer.next_draw(7, (0xaa, 0xbb), &[31], Some(2));
        let items = timer.items.as_mut().unwrap();
        assert_eq!(items.query(0, Some("submit: end pass"), true), Some(0));
        assert_eq!(items.query(0, Some("submit: end pass"), false), Some(1));
        items.begin(1);
        assert_eq!(items.query(1, None, true), Some(0));
        assert_eq!(items.query(1, Some("memory_barrier"), true), None);
        assert_eq!(items.query(1, Some("memory_barrier"), false), None);
        assert_eq!(items.query(1, None, false), Some(1));
        assert_eq!(
            items.labels[1][0].0,
            "draw 00000000000000aa/00000000000000bb"
        );
        assert_eq!(
            items.labels[1][0].1,
            "draw 00000000000000aa/00000000000000bb colors [1f] depth Some(2)"
        );
        timer.next_dispatch(8, 0xcc);
        let items = timer.items.as_mut().unwrap();
        assert_eq!(items.query(1, None, true), Some(2));
        assert_eq!(items.query(1, None, false), Some(3));
        assert_eq!(items.labels[1][1].1, "dispatch 00000000000000cc");
        assert_eq!(items.presents, Some((7, 8)));
    }

    #[test]
    fn restart_excludes_pending_batches_and_the_old_part_of_an_open_slot() {
        let mut items = ItemTimes::default();
        for slot in 0..2 {
            items.begin(slot);
            assert_eq!(items.query(slot, Some("old"), true), Some(0));
            assert_eq!(items.query(slot, Some("old"), false), Some(1));
        }
        items.restart();
        assert_eq!(items.query(1, Some("new"), true), Some(2));
        assert_eq!(items.query(1, Some("new"), false), Some(3));
        items.record(1, &[2, 10, 11, 14], Some([1, 16]), 255, 1.0);
        items.record(0, &[1, 8], Some([0, 9]), 255, 1.0);
        assert!(!items.report.contains_key("old"));
        assert_eq!(items.report["new"], [3.0, 4.0, 1.0]);
        assert_eq!(items.report["after items"], [0.0, 2.0, 1.0]);
        items.begin(0);
        assert_eq!(items.query(0, Some("next"), true), Some(0));
        assert_eq!(items.query(0, Some("next"), false), Some(1));
        items.record(0, &[20, 23], Some([18, 24]), 255, 1.0);
        assert_eq!(items.report["next"], [3.0, 5.0, 1.0]);
    }

    #[test]
    fn exclusive_ticks_ignore_items_ending_earlier() {
        assert_eq!(exclusive_ticks(10, 15, 255), 5);
        assert_eq!(exclusive_ticks(250, 4, 255), 10);
        assert_eq!(exclusive_ticks(15, 10, 255), 0);
    }

    #[test]
    fn batch_time_follows_queue_order_across_a_timestamp_wrap() {
        let mut times = BatchTimes::new(8);
        times.record(2, Some([252, 6]));
        assert_eq!(times.ticks, 0);
        times.record(1, Some([240, 254]));
        assert_eq!(times.ticks, 22);
        assert_eq!(times.submits, 2);

        // A report can start while the following submission overlaps it.
        times.ticks = 0;
        times.record(3, Some([4, 12]));
        times.record(5, Some([20, 25]));
        // Advance past a submission whose query results were unavailable.
        times.record(4, None);
        assert_eq!(times.ticks, 11);
        assert_eq!(times.submits, 4);
    }
}
