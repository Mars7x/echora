//! The guest's SAMPLES_PASSED counter, measured with occlusion queries,
//! and the conditions its reports gate rendering with.
//!
//! NVN counts samples that pass the depth and stencil tests from
//! ResetCounter(SAMPLES_PASSED) on, and ReportCounter(SAMPLES_PASSED,
//! address) writes the count so far (NVNcounterData: the counter, then a
//! timestamp). Counting stays enabled after the first reset. A Vulkan
//! occlusion query begins at the first draw of a segment. It ends at a
//! report, reset, internal raster clear or the end of that rendering pass.
//! There is no query between passes or between consecutive reports with
//! no draw. An empty segment adds zero samples, and each report still has
//! its own destination, timestamp and place in the accumulation plan.
//!
//! Pending reports resolve together before a condition needs their
//! results or the batch is submitted. One GPU dispatch adds up the
//! segments and carries the running total across batches. It can write
//! disjoint reports directly. Other destinations receive ordered copies.
//! Conditional rendering can use these reports on the device. A guest CPU
//! read still waits for the relevant submission to finish.

use ash::vk;
use echora_shader::spirv::{self, Function, Module, Type};

use crate::renderer::{HostBuffer, Renderer, vk_error};

/// The historical count produced by one samples-passed report. The
/// caller must still establish that the destination has not been changed.
/// An ID belongs only to the renderer that issued it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampleReport(u64);

/// Copy out completed counts when a submission retires.
/// Late lookups must miss rather than see a newer report in the ring.
struct SampleHistory {
    last: u64,
    counts: Box<[(u64, u64)]>,
    pending: [Vec<(SampleReport, usize)>; crate::renderer::SLOTS],
}

impl SampleHistory {
    const SIZE: usize = 65536;

    fn new() -> Self {
        Self {
            last: 0,
            counts: vec![(0, 0); Self::SIZE].into_boxed_slice(),
            pending: Default::default(),
        }
    }

    fn issue(&mut self) -> Option<SampleReport> {
        self.last = self.last.checked_add(1)?;
        Some(SampleReport(self.last))
    }

    fn complete(&mut self, slot: usize, mut read: impl FnMut(usize) -> u64) {
        for (id, offset) in self.pending[slot].drain(..) {
            let entry = &mut self.counts[id.0 as usize % Self::SIZE];
            // Slots can retire in a different order from submission.
            if entry.0 < id.0 {
                *entry = (id.0, read(offset));
            }
        }
    }

    #[inline]
    fn get(&self, id: SampleReport) -> Option<u64> {
        let (stored, count) = self.counts[id.0 as usize % Self::SIZE];
        (stored == id.0).then_some(count)
    }
}

/// Queries each submission slot may use (a slot resolves its batch and
/// starts its queries over when it runs out).
const QUERIES: u32 = 4096;

/// A report waiting to be resolved: its segments (queries `from..to` of
/// the slot), whether the count before the batch carries into it (no reset
/// since), and where it goes.
struct Pending {
    id: Option<SampleReport>,
    from: u32,
    to: u32,
    carry: bool,
    buffer: vk::Buffer,
    offset: u64,
    /// Written beside the count when the batch resolves.
    timestamp: u64,
    /// Direct output is optional. Transfers also handle arbitrary
    /// destinations, including unaligned and overlapping reports.
    destination: Option<std::num::NonZeroU64>,
}

pub(crate) struct Occlusion {
    history: SampleHistory,
    pool: vk::QueryPool,
    /// The fence of each submission slot: slot `i` owns queries from
    /// `i * QUERIES`; the next free one of each.
    fences: [vk::Fence; crate::renderer::SLOTS],
    next: [u32; crate::renderer::SLOTS],
    /// Query begun at a draw inside the current rendering pass.
    active: Option<u32>,
    /// Each slot's queries below this are reset (and those from `next`
    /// on unused), so one can begin inside a rendering pass.
    reset_upto: [u32; crate::renderer::SLOTS],
    /// The guest counter stays enabled across passes and submissions.
    counting: bool,
    /// The batch: its first query, the first query since a reset in it (if
    /// one was), its reports, and the end of its ended segments.
    batch_from: u32,
    reset_from: Option<u32>,
    pending: Vec<Pending>,
    /// When a batch targets just one buffer, unrelated bindings can
    /// skip the scan of individual 16-byte reports.
    single_destination: Option<vk::Buffer>,
    /// One buffer with increasing, disjoint count/timestamp pairs.
    ordered: bool,
    destinations: crate::fast_map::FastSet<u64>,
    ended: u32,
    /// Each slot's plan entries and sums used so far (both reset with the
    /// slot's queries): a resolve's plan and sums are written past them.
    plan_next: [u32; crate::renderer::SLOTS],
    /// The count since the last reset as of the last resolve (u64); each
    /// query's result as copied out (u64 each, by query index); the
    /// resolve plans (range, carry, destination, timestamp); and
    /// the sums (u64 each, by plan entry).
    accumulator: HostBuffer,
    results: HostBuffer,
    plans: HostBuffer,
    sums: HostBuffer,
    accumulator_address: u64,
    results_address: u64,
    plans_address: u64,
    sums_address: u64,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    /// PRECISE where the device enables occlusionQueryPrecise (counts, as
    /// SAMPLES_PASSED reports them); else none.
    control: vk::QueryControlFlags,
}

/// Plan entries each slot may use: every report and one accumulator entry
/// per resolve.
const PLANS: u32 = 2 * QUERIES;
const PLAN_BYTES: usize = 32;
/// Submission slots (each owns QUERIES queries and PLANS plan entries).
const SLOTS: u32 = crate::renderer::SLOTS as u32;

impl Occlusion {
    pub(crate) fn new(
        renderer: &Renderer,
        fences: [vk::Fence; crate::renderer::SLOTS],
    ) -> Result<Self, String> {
        let mut counts = Self {
            history: SampleHistory::new(),
            pool: vk::QueryPool::null(),
            fences,
            next: [0; crate::renderer::SLOTS],
            active: None,
            reset_upto: [0; crate::renderer::SLOTS],
            counting: false,
            batch_from: 0,
            reset_from: None,
            pending: Vec::new(),
            single_destination: None,
            ordered: false,
            destinations: Default::default(),
            ended: 0,
            plan_next: [0; crate::renderer::SLOTS],
            accumulator: HostBuffer::empty(),
            results: HostBuffer::empty(),
            plans: HostBuffer::empty(),
            sums: HostBuffer::empty(),
            accumulator_address: 0,
            results_address: 0,
            plans_address: 0,
            sums_address: 0,
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            control: if renderer.gpu.occlusion_query_precise {
                vk::QueryControlFlags::PRECISE
            } else {
                vk::QueryControlFlags::empty()
            },
        };
        if let Err(error) = counts.initialize(renderer) {
            counts.destroy(renderer.device());
            return Err(error);
        }
        Ok(counts)
    }

    fn initialize(&mut self, renderer: &Renderer) -> Result<(), String> {
        let device = renderer.device();
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::OCCLUSION)
            .query_count(SLOTS * QUERIES);
        // SAFETY: a valid create info on a live device; cleaned up by destroy.
        self.pool = unsafe { device.create_query_pool(&info, None) }
            .map_err(vk_error("vkCreateQueryPool"))?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        (self.accumulator, self.accumulator_address) =
            renderer.addressable_host_buffer(16, usage)?;
        self.accumulator.write(0, &[0; 16]);
        (self.results, self.results_address) =
            renderer.addressable_host_buffer(u64::from(SLOTS * QUERIES) * 8, usage)?;
        (self.plans, self.plans_address) = renderer
            .addressable_host_buffer(u64::from(SLOTS * PLANS) * PLAN_BYTES as u64, usage)?;
        (self.sums, self.sums_address) =
            renderer.addressable_host_buffer(u64::from(SLOTS * PLANS) * 8, usage)?;
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(40);
        let ranges = [range];
        let layout_info = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        // SAFETY: a valid device and create info; cleaned up by destroy.
        self.layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
            .map_err(vk_error("vkCreatePipelineLayout"))?;
        self.pipeline = crate::compute::internal_pipeline(device, self.layout, &sum_program())?;
        Ok(())
    }

    /// The slot of the command buffer recorded under `fence`.
    fn slot(&self, fence: vk::Fence) -> usize {
        self.fences
            .iter()
            .position(|known| *known == fence)
            .unwrap_or(0)
    }

    /// The renderer has waited for this submission. Publish its results
    /// now, even if recording will not reuse this slot for some time.
    pub(crate) fn slot_finished(&mut self, fence: vk::Fence) {
        let slot = self.slot(fence);
        // The submission signalled this slot's fence. Its resolve
        // dispatches also made the sums visible to host reads.
        self.history.complete(slot, |at| {
            u64::from_le_bytes(self.sums.slice_mut(at, 8).try_into().unwrap())
        });
    }

    /// A slot's queries are free again once its fence has signalled
    /// (before it records anew; the last batch was resolved before its
    /// submission).
    pub(crate) fn slot_reused(&mut self, fence: vk::Fence) {
        let slot = self.slot(fence);
        debug_assert!(self.history.pending[slot].is_empty());
        // ECHORA_OCCLUSION_LOG (debugging): the slot's finished work, its
        // segments' sample counts and its reports' sums (zero and not).
        if std::env::var_os("ECHORA_OCCLUSION_LOG").is_some() && self.next[slot] > 0 {
            let words = |buffer: &mut HostBuffer, maximum: u32, count: u32| {
                buffer
                    .slice_mut(slot * maximum as usize * 8, count as usize * 8)
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|row| u64::from_le_bytes(*row))
                    .collect::<Vec<_>>()
            };
            let segments = words(&mut self.results, QUERIES, self.next[slot]);
            let sums = words(&mut self.sums, PLANS, self.plan_next[slot]);
            let zero = |values: &[u64]| values.iter().filter(|value| **value == 0).count();
            eprintln!(
                "occlusion slot {slot}: {} segments ({} zero) {:?} {} sums ({} zero) {:?}",
                segments.len(),
                zero(&segments),
                &segments[..segments.len().min(12)],
                sums.len(),
                zero(&sums),
                &sums[..sums.len().min(12)]
            );
        }
        self.next[slot] = 0;
        self.reset_upto[slot] = 0;
        self.plan_next[slot] = 0;
        self.batch_from = slot as u32 * QUERIES;
        self.ended = self.batch_from;
        self.reset_from = self.reset_from.map(|_| self.batch_from);
    }

    /// Whether a segment can begin without resolving first (the slot has
    /// a query left, and plan entries for the batch).
    fn has_room(&self, fence: vk::Fence) -> bool {
        let slot = self.slot(fence);
        self.next[slot] < QUERIES && self.plan_next[slot] + self.pending.len() as u32 + 2 < PLANS
    }

    /// Start a segment with the next query reserved before rendering.
    fn begin(&mut self, device: &ash::Device, commands: vk::CommandBuffer, fence: vk::Fence) {
        let slot = self.slot(fence);
        let query = slot as u32 * QUERIES + self.next[slot];
        self.next[slot] += 1;
        // SAFETY: recording inside a rendering pass. reset_ahead reset
        // this query before the pass and can_begin_inside checked it.
        unsafe { device.cmd_begin_query(commands, self.pool, query, self.control) };
        self.active = Some(query);
    }

    /// Whether a report waiting to be written (`resolve`) goes to the
    /// word at `offset` in `buffer`.
    pub(crate) fn pending_at(&self, buffer: vk::Buffer, offset: u64) -> bool {
        self.pending_overlaps(buffer, offset, 4)
    }

    /// A partial transfer can overwrite either the count or timestamp.
    pub(crate) fn pending_overlaps(&self, buffer: vk::Buffer, offset: u64, length: u64) -> bool {
        if length == 0 {
            return false;
        }
        let end = offset.saturating_add(length);
        let overlaps =
            |report: &Pending| report.offset < end && offset < report.offset.saturating_add(16);
        if let Some(only) = self.single_destination {
            if only != buffer {
                return false;
            }
            if self.ordered && self.pending.len() >= 16 {
                // If the last report starting before end misses,
                // all earlier reports end too soon as well.
                let count = self.pending.partition_point(|r| r.offset < end);
                return count != 0 && overlaps(&self.pending[count - 1]);
            }
            return self.pending.iter().any(overlaps);
        }
        self.pending
            .iter()
            .any(|r| r.buffer == buffer && overlaps(r))
    }

    /// Whether a segment can begin inside a rendering pass: the slot has
    /// room and its next query was reset ahead.
    fn can_begin_inside(&self, fence: vk::Fence) -> bool {
        let slot = self.slot(fence);
        self.has_room(fence) && self.next[slot] < self.reset_upto[slot]
    }

    /// Outside a rendering pass: reset the slot's next unused queries in
    /// one command when few reset ones are left, for segments begun inside
    /// passes.
    fn reset_ahead(&mut self, device: &ash::Device, commands: vk::CommandBuffer, fence: vk::Fence) {
        let slot = self.slot(fence);
        let from = self.next[slot].max(self.reset_upto[slot]);
        if from >= self.next[slot] + 256 || from >= QUERIES {
            return;
        }
        let to = (self.next[slot] + 1024).min(QUERIES);
        // SAFETY: recording, outside rendering; the queries are this
        // slot's and unused since its queries were last freed.
        unsafe {
            device.cmd_reset_query_pool(
                commands,
                self.pool,
                slot as u32 * QUERIES + from,
                to - from,
            )
        };
        self.reset_upto[slot] = to;
    }

    /// End an active segment in the pass where it began and add it
    /// to the batch.
    fn end(&mut self, device: &ash::Device, commands: vk::CommandBuffer) {
        if let Some(query) = self.active.take() {
            // SAFETY: recording where the query began; it is active.
            unsafe { device.cmd_end_query(commands, self.pool, query) };
            self.ended = query + 1;
        }
    }

    /// Resolve the batch (outside a rendering pass and any condition; no
    /// segment active): copy its query results, sum each report's
    /// segments and the count so far, and write the reports' counts.
    fn resolve(
        &mut self,
        device: &ash::Device,
        commands: vk::CommandBuffer,
        fence: vk::Fence,
    ) -> usize {
        if self.pending.is_empty() && self.reset_from.is_none() && self.ended == self.batch_from {
            return 0;
        }
        let slot = self.slot(fence);
        // Aligned pairs can only overlap by matching exactly. A partial
        // overlap requires ordered transfers for the entire batch.
        let direct = !self.pending.is_empty()
            && self
                .pending
                .iter()
                .all(|report| report.destination.is_some());
        if direct && !self.ordered {
            // Keep only the last store per address. Every plan still
            // computes its own history sum in the original slot.
            self.destinations.clear();
            for report in self.pending.iter_mut().rev() {
                if !self.destinations.insert(report.destination.unwrap().get()) {
                    report.destination = None;
                }
            }
        }
        let count = self.pending.len() as u32 + 1;
        let first = slot as u32 * PLANS + self.plan_next[slot];
        self.plan_next[slot] += count;
        let entries = self
            .plans
            .slice_mut(first as usize * PLAN_BYTES, count as usize * PLAN_BYTES)
            .as_chunks_mut::<PLAN_BYTES>()
            .0;
        let (last, reports) = entries.split_last_mut().unwrap();
        for (entry, report) in reports.iter_mut().zip(&self.pending) {
            let destination = if direct {
                report.destination.map_or(0, std::num::NonZeroU64::get)
            } else {
                0
            };
            write_plan(
                entry,
                report.from,
                report.to,
                report.carry,
                destination,
                report.timestamp,
            );
        }
        // Only the last invocation produces the next accumulator.
        // It must not overwrite the value the other invocations read.
        write_plan(
            last,
            self.reset_from.unwrap_or(self.batch_from),
            self.ended,
            self.reset_from.is_none(),
            0,
            0,
        );
        let queries = self.ended - self.batch_from;
        let push = [
            self.plans_address + u64::from(first) * PLAN_BYTES as u64,
            self.results_address,
            self.sums_address + u64::from(first) * 8,
            self.accumulator_address,
            u64::from(count), // u32 count followed by four padding bytes
        ]
        .map(u64::to_le_bytes);
        // A direct store must also follow prior readers and writers of
        // the destination, including a conditional render in this batch.
        let (before, to_compute, after, write_access) = if direct {
            (
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::HOST_READ,
                    ),
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
            )
        } else {
            (
                vk::PipelineStageFlags::TRANSFER,
                vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ),
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            )
        };
        let to_copy = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::HOST_READ);
        let written = vk::MemoryBarrier::default()
            .src_access_mask(write_access)
            .dst_access_mask(
                vk::AccessFlags::MEMORY_READ
                    | vk::AccessFlags::MEMORY_WRITE
                    | vk::AccessFlags::SHADER_READ,
            );
        let sum_at = |index: u32| u64::from(first + index) * 8;
        // SAFETY: recording, outside rendering and conditions; the batch's
        // queries have ended, and the copy waits for their results.
        unsafe {
            if queries > 0 {
                device.cmd_copy_query_pool_results(
                    commands,
                    self.pool,
                    self.batch_from,
                    queries,
                    self.results.buffer,
                    u64::from(self.batch_from) * 8,
                    8,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                );
            }
            device.cmd_pipeline_barrier(
                commands,
                before,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[to_compute],
                &[],
                &[],
            );
            device.cmd_bind_pipeline(commands, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_push_constants(
                commands,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push.as_flattened(),
            );
            device.cmd_dispatch(commands, count.div_ceil(64), 1, 1);
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[to_copy],
                &[],
                &[],
            );
            // Completed sums are identical on both paths.
            for (index, report) in self.pending.iter().enumerate() {
                if let Some(id) = report.id {
                    self.history.pending[slot].push((id, sum_at(index as u32) as usize));
                }
            }
            if !direct {
                // Keep each count and timestamp together when later reports
                // overwrite part or all of the same destination.
                let mut written_words = std::collections::HashSet::new();
                for (index, report) in self.pending.iter().enumerate() {
                    let words = || {
                        (0..16)
                            .step_by(4)
                            .map(|word| (report.buffer, report.offset + word))
                    };
                    if words().any(|word| written_words.contains(&word)) {
                        let overlap = vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .buffer(report.buffer)
                            .offset(report.offset)
                            .size(16);
                        device.cmd_pipeline_barrier(
                            commands,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::DependencyFlags::empty(),
                            &[],
                            &[overlap],
                            &[],
                        );
                    }
                    written_words.extend(words());
                    let copy = vk::BufferCopy {
                        src_offset: sum_at(index as u32),
                        dst_offset: report.offset,
                        size: 8,
                    };
                    device.cmd_copy_buffer(commands, self.sums.buffer, report.buffer, &[copy]);
                    device.cmd_update_buffer(
                        commands,
                        report.buffer,
                        report.offset + 8,
                        &report.timestamp.to_le_bytes(),
                    );
                }
            }
            let total = vk::BufferCopy {
                src_offset: sum_at(count - 1),
                dst_offset: 0,
                size: 8,
            };
            device.cmd_copy_buffer(
                commands,
                self.sums.buffer,
                self.accumulator.buffer,
                &[total],
            );
            device.cmd_pipeline_barrier(
                commands,
                after,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[written],
                &[],
                &[],
            );
        }
        let direct_reports = if !direct {
            0
        } else if self.ordered {
            self.pending.len()
        } else {
            self.destinations.len()
        };
        self.pending.clear();
        self.single_destination = None;
        self.ordered = false;
        self.reset_from = None;
        self.batch_from = self.ended;
        direct_reports
    }

    pub(crate) fn destroy(self, device: &ash::Device) {
        // SAFETY: the renderer is idle when it is destroyed.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_query_pool(self.pool, None);
        }
        self.accumulator.destroy(device);
        self.results.destroy(device);
        self.plans.destroy(device);
        self.sums.destroy(device);
    }
}

impl Renderer {
    /// Rotate submissions before an operation that can open or close passes
    /// or add a report. Resolved plans stay mapped until their fence signals.
    pub(crate) fn reserve_occlusion_space(&mut self) -> Result<(), String> {
        // Leave room for the next draw's query, a report, a condition
        // resolving pending reports, and the total at submission.
        const HEADROOM: usize = 8;
        if let Some(occlusion) = &self.occlusion {
            let slot = occlusion.slot(self.current_fence());
            if occlusion.next[slot] as usize + HEADROOM >= QUERIES as usize
                || occlusion.plan_next[slot] as usize + occlusion.pending.len() + HEADROOM
                    >= PLANS as usize
            {
                self.flush_async()?;
            }
        }
        Ok(())
    }

    fn occlusion(&mut self) -> Result<&mut Occlusion, String> {
        if self.occlusion.is_none() {
            let fences = self.slot_fences();
            let mut occlusion = Occlusion::new(self, fences)?;
            // Its batch starts in the current slot.
            occlusion.slot_reused(self.current_fence());
            self.occlusion = Some(occlusion);
        }
        Ok(self.occlusion.as_mut().expect("made above"))
    }

    /// A report or reset needs a place in submission order even if there
    /// have been no draws. End only the segment that has actually started.
    fn finish_sample_segment(&mut self) -> Result<(), String> {
        let commands = self.recording_commands()?;
        self.occlusion()?;
        self.end_sample_segment(commands);
        Ok(())
    }

    pub(crate) fn end_sample_segment(&mut self, commands: vk::CommandBuffer) {
        // SAFETY: self.gpu stays in place for this call.
        let gpu = unsafe { self.detached_gpu() };
        if let Some(queries) = self.occlusion.as_mut() {
            queries.end(&gpu.device, commands);
        }
    }

    /// A counter can be enabled partway through a pass, and an unusually
    /// long pass can use up its pre-reset queries. Close the pass in either
    /// case so that we can reset more before the next draw.
    pub(crate) fn prepare_sample_draw(&mut self) {
        if self.pass_open()
            && self.occlusion.as_ref().is_some_and(|queries| {
                queries.counting
                    && queries.active.is_none()
                    && !queries.can_begin_inside(self.current_fence())
            })
        {
            self.end_pass();
        }
    }

    /// Queries must be reset outside rendering, before a draw starts one.
    pub(crate) fn prepare_sample_queries(&mut self, commands: vk::CommandBuffer) {
        let fence = self.current_fence();
        // SAFETY: self.gpu stays in place for this call.
        let gpu = unsafe { self.detached_gpu() };
        if let Some(queries) = self.occlusion.as_mut()
            && queries.counting
        {
            queries.reset_ahead(&gpu.device, commands, fence);
        }
    }

    /// Only a guest draw can add passing samples. Keep counting enabled
    /// over empty intervals without issuing a query for any of them.
    pub(crate) fn begin_sample_draw(&mut self, commands: vk::CommandBuffer) -> Result<(), String> {
        let fence = self.current_fence();
        // SAFETY: self.gpu stays in place for this call.
        let gpu = unsafe { self.detached_gpu() };
        if let Some(queries) = self.occlusion.as_mut()
            && queries.counting
            && queries.active.is_none()
        {
            if !queries.can_begin_inside(fence) {
                return Err("occlusion query was not reserved before rendering".into());
            }
            queries.begin(&gpu.device, commands, fence);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn sample_queries_used(&self) -> u32 {
        self.occlusion.as_ref().map_or(0, |queries| {
            queries.next[queries.slot(self.current_fence())]
        })
    }

    /// Internal raster operations implementing attachment clears are
    /// excluded from the guest's samples-passed count.
    pub(crate) fn without_occlusion_count(
        &mut self,
        record: impl FnOnce(&mut Self) -> Result<(), String>,
    ) -> Result<(), String> {
        if !self
            .occlusion
            .as_ref()
            .is_some_and(|queries| queries.counting)
        {
            return record(self);
        }
        self.finish_sample_segment()?;
        self.occlusion.as_mut().expect("counting").counting = false;
        let result = record(self);
        self.occlusion.as_mut().expect("counting").counting = true;
        result
    }

    /// ResetCounter(SAMPLES_PASSED): the count restarts from 0 here.
    pub fn samples_reset(&mut self) -> Result<(), String> {
        self.reserve_occlusion_space()?;
        self.finish_sample_segment()?;
        let queries = self.occlusion.as_mut().expect("counter initialized");
        queries.reset_from = Some(queries.ended);
        queries.counting = true;
        Ok(())
    }

    /// ReportCounter(SAMPLES_PASSED, address): the count so far and
    /// `timestamp`, as NVNcounterData, into `buffer` at `offset` (the
    /// live resident mirror of guest memory; the count once the batch resolves).
    /// Counting continues.
    pub fn samples_report(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        timestamp: u64,
    ) -> Result<(), String> {
        self.record_sample_report(buffer, offset, timestamp, false)
            .map(drop)
    }

    /// As for [Self::samples_report], with a handle for a later
    /// nonblocking lookup. Execution and report writes are unchanged.
    pub fn tracked_sample_report(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        timestamp: u64,
    ) -> Result<Option<SampleReport>, String> {
        self.record_sample_report(buffer, offset, timestamp, true)
    }

    /// Read only a finished count. The report may have expired. This
    /// does not wait or say whether its destination still holds that value.
    #[inline]
    pub fn completed_sample_count(&self, id: SampleReport) -> Option<u64> {
        self.occlusion.as_ref()?.history.get(id)
    }

    fn record_sample_report(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        timestamp: u64,
        track: bool,
    ) -> Result<Option<SampleReport>, String> {
        if !offset.is_multiple_of(4) {
            return Err("a samples-passed report must be four-byte aligned".into());
        }
        let destination = self.report_destination(buffer, offset)?;
        self.reserve_occlusion_space()?;
        self.finish_sample_segment()?;
        let occlusion = self.occlusion.as_mut().expect("counter initialized");
        let id = if track {
            occlusion.history.issue()
        } else {
            None
        };
        if let Some(last) = occlusion.pending.last() {
            if occlusion.single_destination != Some(buffer) {
                occlusion.single_destination = None;
                occlusion.ordered = false;
            } else if offset < last.offset.saturating_add(16) {
                occlusion.ordered = false;
            }
        } else {
            occlusion.single_destination = Some(buffer);
            occlusion.ordered = true;
        }
        occlusion.pending.push(Pending {
            destination,
            id,
            from: occlusion.reset_from.unwrap_or(occlusion.batch_from),
            to: occlusion.ended,
            carry: occlusion.reset_from.is_none(),
            buffer,
            offset,
            timestamp,
        });
        Ok(id)
    }

    /// Resolve before the first overlapping shader binding or indirect
    /// count read. A dispatch barrier alone cannot publish queued reports.
    pub(crate) fn prepare_report_inputs(
        &mut self,
        mut ranges: impl Iterator<Item = (vk::Buffer, u64, u64)>,
    ) -> Result<(), String> {
        if let Some(queries) = &self.occlusion
            && !queries.pending.is_empty()
            && ranges.any(|(buffer, at, len)| queries.pending_overlaps(buffer, at, len))
        {
            let commands = self.commands()?;
            self.end_condition();
            self.occlusion_resolve(commands);
        }
        Ok(())
    }

    /// Write pending reports outside rendering before a condition begins.
    pub(crate) fn occlusion_resolve(&mut self, commands: vk::CommandBuffer) {
        let fence = self.current_fence();
        // SAFETY: `self.gpu` stays in place for this call.
        let gpu = unsafe { self.detached_gpu() };
        let device = &gpu.device;
        if let Some(occlusion) = self.occlusion.as_mut()
            && !occlusion.pending.is_empty()
        {
            debug_assert!(occlusion.active.is_none());
            let direct = occlusion.resolve(&device, commands, fence);
            self.stat("stat: reports stored by resolve shader", direct as u64);
        }
    }

    /// Resolve the batch after the last pass and any condition have
    /// ended. Counting resumes at the next guest draw.
    pub(crate) fn occlusion_before_submit(&mut self, commands: vk::CommandBuffer) {
        let fence = self.current_fence();
        // SAFETY: `self.gpu` stays in place for this call.
        let gpu = unsafe { self.detached_gpu() };
        let device = &gpu.device;
        if let Some(occlusion) = self.occlusion.as_mut() {
            debug_assert!(occlusion.active.is_none());
            let direct = occlusion.resolve(&device, commands, fence);
            self.stat("stat: reports stored by resolve shader", direct as u64);
        }
    }

    /// The fence signalled before we began recording this slot again.
    pub(crate) fn occlusion_after_begin(&mut self) {
        let fence = self.current_fence();
        if let Some(occlusion) = self.occlusion.as_mut() {
            occlusion.slot_reused(fence);
        }
    }
}

fn write_plan(
    entry: &mut [u8; PLAN_BYTES],
    from: u32,
    to: u32,
    carry: bool,
    destination: u64,
    timestamp: u64,
) {
    entry[0..4].copy_from_slice(&from.to_le_bytes());
    entry[4..8].copy_from_slice(&to.to_le_bytes());
    entry[8..12].copy_from_slice(&u32::from(carry).to_le_bytes());
    entry[12..16].fill(0);
    entry[16..24].copy_from_slice(&destination.to_le_bytes());
    entry[24..32].copy_from_slice(&timestamp.to_le_bytes());
}

/// For each plan entry (from, to, carry, padding, destination, timestamp),
/// one invocation each: `sums[i] = (carry ? accumulator : 0) +
/// results[from] + ... + results[to - 1]` (u64). The push constants hold
/// the plan, results, sums and accumulator addresses (u64), then count.
fn sum_program() -> Vec<u32> {
    use spirv::{capability, decoration, execution, op, storage};
    let mut module = Module::new();
    module.capability(capability::SHADER);
    module.capability(capability::INT64);
    module.capability(capability::PHYSICAL_STORAGE_BUFFER_ADDRESSES);
    module.memory_model(capability::ADDRESSING_PHYSICAL_STORAGE_BUFFER64, 1);
    let void = module.void();
    let bool_type = module.bool();
    let u32_type = module.u32();
    let u64_type = module.u64();
    let block = module.ty(Type::Struct {
        members: vec![u64_type, u64_type, u64_type, u64_type, u32_type],
    });
    module.decorate(block, decoration::BLOCK, &[]);
    for member in 0..5 {
        module.member_decorate(block, member, decoration::OFFSET, &[member * 8]);
    }
    let push_pointer = module.pointer(storage::PUSH_CONSTANT, block);
    let push = module.global_variable(push_pointer, storage::PUSH_CONSTANT);
    let push_u64 = module.pointer(storage::PUSH_CONSTANT, u64_type);
    let push_u32 = module.pointer(storage::PUSH_CONSTANT, u32_type);
    let global_u64 = module.pointer(storage::PHYSICAL_STORAGE_BUFFER, u64_type);
    let global_u32 = module.pointer(storage::PHYSICAL_STORAGE_BUFFER, u32_type);
    let pair = module.ty(Type::Vector {
        component: u64_type,
        count: 2,
    });
    let pair_pointer = module.pointer(storage::PHYSICAL_STORAGE_BUFFER, pair);
    let vector = module.ty(Type::Vector {
        component: u32_type,
        count: 3,
    });
    let input_vector = module.pointer(storage::INPUT, vector);
    let invocation = module.global_variable(input_vector, storage::INPUT);
    // BuiltIn GlobalInvocationId (28).
    module.decorate(invocation, decoration::BUILT_IN, &[28]);
    let function_type = module.ty(Type::Function {
        result: void,
        parameters: Vec::new(),
    });
    let constants: Vec<u32> = (0..5)
        .map(|value| module.constant(u32_type, value))
        .collect();
    let zero64 = module.constant64(u64_type, 0);
    let (four64, eight64, sixteen64) = (
        module.constant64(u64_type, 4),
        module.constant64(u64_type, 8),
        module.constant64(u64_type, 16),
    );
    let stamp_offset = module.constant64(u64_type, 24);
    let stride = module.constant64(u64_type, PLAN_BYTES as u64);
    let function_u32 = module.pointer(storage::FUNCTION, u32_type);
    let function_u64 = module.pointer(storage::FUNCTION, u64_type);
    let mut main = Function::new(&mut module, void, function_type);
    let query = main.variable(&mut module, function_u32, None);
    let sum = main.variable(&mut module, function_u64, None);
    let field = |main: &mut Function, module: &mut Module, member: usize, pointer, ty| {
        let at = main.value(
            module,
            op::ACCESS_CHAIN,
            pointer,
            &[push, constants[member]],
        );
        main.value(module, op::LOAD, ty, &[at])
    };
    let plans = field(&mut main, &mut module, 0, push_u64, u64_type);
    let results = field(&mut main, &mut module, 1, push_u64, u64_type);
    let sums = field(&mut main, &mut module, 2, push_u64, u64_type);
    let accumulator = field(&mut main, &mut module, 3, push_u64, u64_type);
    let count = field(&mut main, &mut module, 4, push_u32, u32_type);
    let ids = main.value(&mut module, op::LOAD, vector, &[invocation]);
    let index = main.value(&mut module, op::COMPOSITE_EXTRACT, u32_type, &[ids, 0]);
    let inside = main.value(&mut module, op::U_LESS_THAN, bool_type, &[index, count]);
    let (body, end) = (module.id(), module.id());
    main.emit(op::SELECTION_MERGE, &[end, 0]);
    main.emit(op::BRANCH_CONDITIONAL, &[inside, body, end]);
    main.label(body);
    // Memory operand Aligned (2) with the alignment.
    let load = |main: &mut Function, module: &mut Module, address, pointer, ty, alignment| {
        let pointer = main.value(module, op::CONVERT_U_TO_PTR, pointer, &[address]);
        main.value(module, op::LOAD, ty, &[pointer, 2, alignment])
    };
    let index64 = main.value(&mut module, op::U_CONVERT, u64_type, &[index]);
    let entry_offset = main.value(&mut module, op::I_MUL, u64_type, &[index64, stride]);
    let entry = main.value(&mut module, op::I_ADD, u64_type, &[plans, entry_offset]);
    let from = load(&mut main, &mut module, entry, global_u32, u32_type, 4);
    let to_at = main.value(&mut module, op::I_ADD, u64_type, &[entry, four64]);
    let to = load(&mut main, &mut module, to_at, global_u32, u32_type, 4);
    let carry_at = main.value(&mut module, op::I_ADD, u64_type, &[entry, eight64]);
    let carry = load(&mut main, &mut module, carry_at, global_u32, u32_type, 4);
    let before = load(&mut main, &mut module, accumulator, global_u64, u64_type, 8);
    let carried = main.value(
        &mut module,
        op::I_NOT_EQUAL,
        bool_type,
        &[carry, constants[0]],
    );
    let initial = main.value(
        &mut module,
        op::SELECT,
        u64_type,
        &[carried, before, zero64],
    );
    main.emit(op::STORE, &[query, from]);
    main.emit(op::STORE, &[sum, initial]);
    let (header, step, next, merge) = (module.id(), module.id(), module.id(), module.id());
    main.emit(op::BRANCH, &[header]);
    main.label(header);
    let current = main.value(&mut module, op::LOAD, u32_type, &[query]);
    let more = main.value(&mut module, op::U_LESS_THAN, bool_type, &[current, to]);
    main.emit(op::LOOP_MERGE, &[merge, next, 0]);
    main.emit(op::BRANCH_CONDITIONAL, &[more, step, merge]);
    main.label(step);
    let current64 = main.value(&mut module, op::U_CONVERT, u64_type, &[current]);
    let result_offset = main.value(&mut module, op::I_MUL, u64_type, &[current64, eight64]);
    let result_at = main.value(&mut module, op::I_ADD, u64_type, &[results, result_offset]);
    let result = load(&mut main, &mut module, result_at, global_u64, u64_type, 8);
    let total = main.value(&mut module, op::LOAD, u64_type, &[sum]);
    let total = main.value(&mut module, op::I_ADD, u64_type, &[total, result]);
    main.emit(op::STORE, &[sum, total]);
    let following = main.value(&mut module, op::I_ADD, u32_type, &[current, constants[1]]);
    main.emit(op::STORE, &[query, following]);
    main.emit(op::BRANCH, &[next]);
    main.label(next);
    main.emit(op::BRANCH, &[header]);
    main.label(merge);
    let out_offset = main.value(&mut module, op::I_MUL, u64_type, &[index64, eight64]);
    let out_at = main.value(&mut module, op::I_ADD, u64_type, &[sums, out_offset]);
    let out = main.value(&mut module, op::CONVERT_U_TO_PTR, global_u64, &[out_at]);
    let total = main.value(&mut module, op::LOAD, u64_type, &[sum]);
    main.emit(op::STORE, &[out, total, 2, 8]);
    // Null skips the guest store for transfers, superseded writes and the accumulator.
    let target_at = main.value(&mut module, op::I_ADD, u64_type, &[entry, sixteen64]);
    let target = load(&mut main, &mut module, target_at, global_u64, u64_type, 8);
    let direct = main.value(&mut module, op::I_NOT_EQUAL, bool_type, &[target, zero64]);
    let (save, done) = (module.id(), module.id());
    main.emit(op::SELECTION_MERGE, &[done, 0]);
    main.emit(op::BRANCH_CONDITIONAL, &[direct, save, done]);
    main.label(save);
    let stamp_at = main.value(&mut module, op::I_ADD, u64_type, &[entry, stamp_offset]);
    let stamp = load(&mut main, &mut module, stamp_at, global_u64, u64_type, 8);
    let dest = main.value(&mut module, op::CONVERT_U_TO_PTR, pair_pointer, &[target]);
    let data = main.value(&mut module, op::COMPOSITE_CONSTRUCT, pair, &[total, stamp]);
    main.emit(op::STORE, &[dest, data, 2, 16]);
    main.emit(op::BRANCH, &[done]);
    main.label(done);
    main.emit(op::BRANCH, &[end]);
    main.label(end);
    main.emit(op::RETURN, &[]);
    let entry_point = main.id;
    main.finish(&mut module);
    module.entry_point(
        execution::GL_COMPUTE,
        entry_point,
        "main",
        &[push, invocation],
    );
    module.execution_mode(entry_point, execution::LOCAL_SIZE, &[64, 1, 1]);
    module.finish()
}

#[cfg(test)]
mod tests {
    #[test]
    #[ignore = "manual Vulkan visibility report resolve benchmark"]
    fn report_resolve_cost() {
        let gpu = crate::vulkan::Gpu::new().unwrap();
        assert!(gpu.buffer_device_address);
        let mut renderer = crate::renderer::Renderer::new(gpu).unwrap();
        let (buffer, _) = renderer.resident_buffer(1, 8192).unwrap();
        for slots in [512, 511, 128] {
            let mut times = [0; 31];
            for time in &mut times {
                let start = std::time::Instant::now();
                for i in 0..512 {
                    renderer.samples_reset().unwrap();
                    renderer.samples_report(buffer, i % slots * 16, i).unwrap();
                }
                let commands = renderer.commands().unwrap();
                renderer.occlusion_resolve(commands);
                *time = start.elapsed().as_nanos();
                let token = renderer.read_resident(1, 0, slots * 16).unwrap();
                renderer.flush().unwrap();
                let data = renderer.take_reads(&[token]);
                for (i, pair) in data[&token].chunks_exact(16).enumerate() {
                    let last = 511 - (511 - i as u64) % slots;
                    assert_eq!(pair[..8], [0; 8]);
                    assert_eq!(pair[8..], last.to_le_bytes());
                }
            }
            times.sort_unstable();
            eprintln!("resolve-cost {slots} {}", times[15]);
        }
    }

    #[test]
    fn pending_lookup_matches_byte_ranges_across_batch_changes() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if !gpu.buffer_device_address {
            return;
        }
        let mut renderer = crate::renderer::Renderer::new(gpu).unwrap();
        let (one, _) = renderer.resident_buffer(1, 1024).unwrap();
        let (two, _) = renderer.resident_buffer(2, 1024).unwrap();
        renderer.samples_reset().unwrap();
        let mut reports = Vec::new();
        for (buffer, offset) in
            (1..=30)
                .map(|i| (one, i * 32))
                .chain([(one, 20), (one, 64), (two, 0)])
        {
            renderer.samples_report(buffer, offset, offset).unwrap();
            reports.push((buffer, offset));
            let queries = renderer.occlusion.as_ref().unwrap();
            for target in [one, two] {
                for at in 0_u64..1024 {
                    for len in [0, 1, 4, 8, 16, 33, 1024, u64::MAX] {
                        let expected = reports.iter().any(|&(b, start)| {
                            b == target && at.max(start) < at.saturating_add(len).min(start + 16)
                        });
                        assert_eq!(queries.pending_overlaps(target, at, len), expected);
                    }
                }
            }
        }
        renderer.flush().unwrap();
        assert!(!renderer.occlusion.as_ref().unwrap().pending_at(one, 64));
        renderer.samples_report(two, 32, 42).unwrap();
        assert!(renderer.occlusion.as_ref().unwrap().ordered);
        renderer.flush().unwrap();
    }

    #[test]
    #[ignore = "manual Vulkan report lookup benchmark"]
    fn pending_lookup_cost() {
        use std::hint::black_box;
        let gpu = crate::vulkan::Gpu::new().unwrap();
        assert!(gpu.buffer_device_address);
        let mut renderer = crate::renderer::Renderer::new(gpu).unwrap();
        let (buffer, _) = renderer.resident_buffer(1, 512 * 32).unwrap();
        for n in [8, 128, 512] {
            for stride in [1, 47] {
                renderer.samples_reset().unwrap();
                for i in 0..n {
                    renderer
                        .samples_report(buffer, (i * stride % n) * 32, i)
                        .unwrap();
                }
                let queries = renderer.occlusion.as_ref().unwrap();
                assert_eq!(queries.pending.len() as u64, n);
                let offsets: Vec<_> = (0..8192)
                    .map(|i| (i * 53 % n) * 32 + 8 + (i / n % 2) * 8)
                    .collect();
                let mut times = [0; 11];
                for time in &mut times {
                    let start = std::time::Instant::now();
                    let hits = offsets
                        .iter()
                        .filter(|&&at| black_box(queries).pending_overlaps(buffer, at, 8))
                        .count();
                    *time = start.elapsed().as_nanos();
                    assert_eq!(hits, offsets.len() / 2);
                }
                times.sort_unstable();
                eprintln!(
                    "lookup {n} {stride} {:.3}",
                    times[5] as f64 / offsets.len() as f64
                );
                renderer.flush().unwrap();
            }
        }
    }

    #[test]
    fn pending_reports_precede_overlapping_fills_and_uploads() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if !gpu.buffer_device_address {
            return;
        }
        let mut renderer = crate::renderer::Renderer::new(gpu).unwrap();
        let (buffer, _) = renderer.resident_buffer(1, 96).unwrap();
        let stamp = 0x1122_3344_5566_7788_u64;
        renderer.samples_reset().unwrap();
        renderer.samples_report(buffer, 16, stamp).unwrap();
        // Adjacent transfers must leave the batch open.
        renderer.fill_resident(1, 0, 16, 0).unwrap();
        renderer.upload_resident(1, 32, &[1; 16]).unwrap();
        assert!(renderer.occlusion.as_ref().unwrap().pending_at(buffer, 16));
        // Start outside the report and overwrite its first word only.
        renderer.fill_resident(1, 12, 8, 0xaabb_ccdd).unwrap();
        let a = renderer.read_resident(1, 16, 16).unwrap();
        // A four-byte-aligned report takes the transfer fallback.
        renderer.samples_report(buffer, 52, stamp).unwrap();
        renderer.upload_resident(1, 64, &[0xaa; 8]).unwrap();
        let b = renderer.read_resident(1, 52, 20).unwrap();
        renderer.flush().unwrap();
        let results = renderer.take_reads(&[a, b]);
        let mut pair = [0_u64.to_le_bytes(), stamp.to_le_bytes()].concat();
        let mut second = pair[..12].to_vec();
        second.extend([0xaa; 8]);
        pair[..4].copy_from_slice(&0xaabb_ccdd_u32.to_le_bytes());
        assert_eq!(results[&a], pair);
        assert_eq!(results[&b], second);
    }

    #[test]
    fn resident_reports_store_aligned_pairs_and_order_overlaps() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if !gpu.buffer_device_address {
            return;
        }
        let mut renderer = crate::renderer::Renderer::new(gpu).unwrap();
        let (one, _) = renderer.resident_buffer(1, 96).unwrap();
        let (two, _) = renderer.resident_buffer(2, 96).unwrap();
        assert!(renderer.report_destination(one, 80).unwrap().is_some());
        assert!(renderer.samples_report(one, 84, 0).is_err());
        assert!(
            renderer
                .tracked_sample_report(one, u64::MAX - 3, 0)
                .is_err()
        );
        assert!(renderer.occlusion.is_none());
        assert!(renderer.report_destination(one, 4).unwrap().is_none());
        let count =
            |r: &crate::renderer::Renderer| r.counted("stat: reports stored by resolve shader");
        let stamp = |i: u64| 0x8bac_0020_8000_0abc_u64 + i;
        renderer.samples_reset().unwrap();
        for i in 0..6 {
            renderer.samples_report(one, i * 16, stamp(i)).unwrap();
            renderer
                .samples_report(two, (5 - i) * 16, stamp(6 + i))
                .unwrap();
        }
        let queries = renderer.occlusion.as_ref().unwrap();
        assert!(queries.pending_at(one, 0));
        assert!(queries.pending_at(two, 0));
        let a = renderer.read_resident(1, 0, 96).unwrap();
        let b = renderer.read_resident(2, 0, 96).unwrap();
        assert_eq!(count(&renderer), 12);
        // Reusing a destination within one batch must preserve queue order.
        renderer.samples_report(one, 16, stamp(13)).unwrap();
        renderer.samples_report(one, 16, stamp(14)).unwrap();
        let c = renderer.read_resident(1, 0, 96).unwrap();
        assert_eq!(count(&renderer), 13);
        // A partial overwrite still takes the transfer path.
        renderer.samples_report(one, 32, stamp(15)).unwrap();
        renderer.samples_report(one, 36, stamp(16)).unwrap();
        let e = renderer.read_resident(1, 0, 96).unwrap();
        assert_eq!(count(&renderer), 13);
        // Retired addresses are unavailable for new reports. The pending
        // write retains its allocation even when the same key is rebound.
        renderer.samples_report(one, 64, stamp(17)).unwrap();
        renderer.retire_resident_buffer(1);
        assert!(renderer.samples_report(one, 64, 0).is_err());
        let (other, _) = renderer.resident_buffer(1, 96).unwrap();
        assert_ne!(one, other);
        renderer.samples_report(other, 64, stamp(18)).unwrap();
        let f = renderer.read_resident(1, 64, 16).unwrap();
        assert_eq!(count(&renderer), 15);
        renderer.flush().unwrap();
        let results = renderer.take_reads(&[a, b, c, e, f]);
        let pair = |i| [0_u64.to_le_bytes(), stamp(i).to_le_bytes()].concat();
        let mut expect = (0..6).flat_map(pair).collect::<Vec<_>>();
        assert_eq!(results[&a], expect);
        assert_eq!(
            results[&b],
            (6..12).rev().flat_map(pair).collect::<Vec<_>>()
        );
        expect[16..32].copy_from_slice(&pair(14));
        assert_eq!(results[&c], expect);
        expect[32..48].copy_from_slice(&pair(15));
        expect[36..52].copy_from_slice(&pair(16));
        assert_eq!(results[&e], expect);
        assert_eq!(results[&f], pair(18));
    }

    #[test]
    fn samples_expire_across_wrap_and_late_retirement() {
        let mut history = super::SampleHistory::new();
        let old = history.issue().unwrap();
        history.pending[0].push((old, 4));
        assert_eq!(history.get(old), None);
        let mut new = old;
        for _ in 0..super::SampleHistory::SIZE {
            new = history.issue().unwrap();
        }
        history.pending[1].push((new, 8));
        history.complete(1, |x| {
            assert_eq!(x, 8);
            0xa123_8765_4455_3210
        });
        history.complete(0, |_| panic!("expired report reread"));
        assert_eq!(history.get(old), None);
        assert_eq!(history.get(new), Some(0xa123_8765_4455_3210));
        history.last = u64::MAX;
        assert_eq!(history.issue(), None);
    }

    #[test]
    fn query_rollover_keeps_recorded_resolve_plans() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if !gpu.buffer_device_address {
            return;
        }
        let mut renderer = crate::renderer::Renderer::new(gpu).unwrap();
        let (buffer, _) = renderer.resident_buffer(1, 32).unwrap();
        renderer.samples_reset().unwrap();
        renderer.samples_report(buffer, 0, 0x62).unwrap();
        renderer.mark().unwrap();
        let first = renderer.occlusion.as_ref().unwrap().plans.read_bytes(16);

        for _ in 0..super::QUERIES + 5 {
            renderer.samples_reset().unwrap();
        }
        renderer.samples_report(buffer, 16, 0x97).unwrap();
        renderer.mark().unwrap();

        let occlusion = renderer.occlusion.as_ref().unwrap();
        assert_eq!(occlusion.plans.read_bytes(16), first);
        let token = renderer.read_resident(1, 0, 32).unwrap();
        renderer.flush().unwrap();
        assert_eq!(
            renderer.take_reads(&[token])[&token],
            [0_u64, 0x62, 0, 0x97].map(u64::to_le_bytes).concat()
        );
    }

    #[test]
    fn reports_without_a_reset_can_span_multiple_plan_buffers() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if !gpu.buffer_device_address {
            return;
        }
        let mut renderer = crate::renderer::Renderer::new(gpu).unwrap();
        let reports = u64::from(super::PLANS) + 2;
        let (buffer, _) = renderer.resident_buffer(1, reports * 16).unwrap();
        let timestamp = |index| 0x1122_3344_5600_0000_u64 + index;
        for index in 0..reports {
            renderer
                .samples_report(buffer, index * 16, timestamp(index))
                .unwrap();
            if index == reports / 2 {
                renderer.mark().unwrap();
            }
        }
        let occlusion = renderer.occlusion.as_ref().unwrap();
        let slot = occlusion.slot(renderer.current_fence());
        assert!(
            occlusion.plan_next[slot] as usize + occlusion.pending.len() < super::PLANS as usize
        );
        renderer.mark().unwrap();
        let token = renderer.read_resident(1, 0, reports * 16).unwrap();
        renderer.flush().unwrap();
        let reads = renderer.take_reads(&[token]);
        assert_eq!(reads[&token].len() as u64, reports * 16);
        for (index, bytes) in reads[&token].chunks_exact(16).enumerate() {
            assert_eq!(bytes[..8], [0; 8]);
            assert_eq!(bytes[8..], timestamp(index as u64).to_le_bytes());
        }
    }

    #[test]
    fn occlusion_setup_can_fail_before_creating_pipelines() {
        let Ok(mut gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if !gpu.buffer_device_address {
            return;
        }
        gpu.buffer_device_address = false;
        let renderer = crate::renderer::Renderer::new(gpu).unwrap();
        assert!(super::Occlusion::new(&renderer, renderer.slot_fences()).is_err());
    }

    #[test]
    fn the_sum_program_is_valid_spirv() {
        let words = super::sum_program();
        let path =
            std::env::temp_dir().join(format!("echora-occlusion-{}.spv", std::process::id()));
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();
        let output = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output();
        let _ = std::fs::remove_file(&path);
        if let Ok(output) = output {
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}
