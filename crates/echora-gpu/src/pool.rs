//! The texture pool (`echora_shader_abi::TEXTURE_POOL_SET`): descriptor
//! arrays holding the guest texture and sampler entries that bindless
//! handles name. Each draw or dispatch binds the current version.
//!
//! Entries are written as draws and dispatches name them (`PoolEntry`),
//! not all at once: a guest pool holds every texture the game registered,
//! most never sampled through a computed handle. Every entry starts as a
//! null descriptor (samplers as a default sampler), which a shader reading
//! an entry nothing wrote gets.

use ash::vk;
use ash::vk::Handle;
use echora_shader_abi::texture_pool as binding;

use crate::draw::{ImageShape, Sampler, TextureRevision, TextureSource};
use crate::fast_map::{FastMap, FastSet};
use crate::renderer::{HostBuffer, Renderer, sampled_texture_type};
use crate::shader::SampleType;
use crate::vulkan::{SAMPLER_POOL_CAPACITY, TEXTURE_POOL_CAPACITY};

/// One texture pool entry a draw or dispatch may read: the texture at
/// `texture` (handle bits 0..20) and the sampler at `sampler` (bits
/// 20..32), as the handle that names both resolves.
#[derive(Clone, Debug)]
pub struct PoolEntry {
    pub texture: u32,
    pub sampler: u32,
    pub source: TextureSource,
    pub sampler_state: Sampler,
}

impl PoolEntry {
    /// Whether the handle still names this texture revision and sampler.
    pub fn matches_binding(&self, source: &TextureSource, sampler: &Sampler) -> bool {
        self.sampler_state == *sampler && self.source.same_as(source)
    }
}

/// The last whole list, identified by allocation or by the values its
/// descriptors depend on. A weak reference keeps its address unique after
/// the caller drops its entries and their host texture bytes.
pub(crate) struct BoundPool {
    list: std::sync::Weak<[PoolEntry]>,
    entries: Vec<(u32, u32, TextureRevision, Sampler)>,
    changes: u64,
    texture_epoch: u64,
    targets: Vec<vk::Image>,
}

fn binding_identity(entry: &PoolEntry) -> (u32, u32, TextureRevision, Sampler) {
    (
        entry.texture,
        entry.sampler,
        entry.source.revision().retained(),
        entry.sampler_state,
    )
}

/// A pool entry of an upload as `bind_pool` resolved it: the entry, its
/// (binding, index, sampler or view) descriptors and its numeric flags.
/// Valid while no view it names is destroyed (`forget_pool_views`).
pub(crate) struct ResolvedEntry {
    upload: TextureRevision,
    texture_epoch: u64,
    sampler_state: Sampler,
    wanted: Vec<(u32, u32, u64)>,
    numeric: u32,
    view_mask: u32,
}

pub(crate) struct TexturePool {
    descriptor_pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    /// `texture_pool::FLAGS`: one numeric class word per texture index.
    flags: HostBuffer,
    numeric: FastMap<u32, u32>,
    default_samplers: [vk::Sampler; 2],
    /// Only deviations from the initial null views and default samplers.
    written: FastMap<(u32, u32), u64>,
    /// Slots that may differ from the active set. Store keys only, so a
    /// spare never replays a retired view. FLAGS refers to numeric words.
    dirty: FastSet<(u32, u32)>,
    /// Sampled-image bindings currently populated at each texture index.
    view_masks: FastMap<u32, u32>,
    /// The slots containing each image view, for retirement by handle.
    view_slots: FastMap<u64, Vec<(u32, u32)>>,
    /// Last batch that bound this set. Its draws may access any descriptor
    /// in the pool, so replacing a descriptor here requires completion.
    last_use: u64,
}

impl TexturePool {
    fn write_numeric(&mut self, index: u32, numeric: u32) {
        self.flags.write(index as usize * 4, &numeric.to_le_bytes());
        if numeric != 0 {
            self.numeric.insert(index, numeric);
        } else {
            self.numeric.remove(&index);
        }
    }

    /// Write the changed sampled views or samplers. A zero view clears
    /// a descriptor whose image was discarded.
    fn write_entries(&mut self, device: &ash::Device, changes: &[(u32, u32, u64)]) {
        if changes.is_empty() {
            return;
        }
        let infos: Vec<[vk::DescriptorImageInfo; 1]> = changes
            .iter()
            .map(|&(array, index, handle)| {
                [if array == binding::SAMPLERS {
                    let sampler = if handle == 0 {
                        self.default_samplers[usize::from(index >= SAMPLER_POOL_CAPACITY)]
                    } else {
                        vk::Sampler::from_raw(handle)
                    };
                    vk::DescriptorImageInfo::default().sampler(sampler)
                } else if handle != 0 {
                    vk::DescriptorImageInfo::default()
                        .image_view(vk::ImageView::from_raw(handle))
                        .image_layout(vk::ImageLayout::GENERAL)
                } else {
                    vk::DescriptorImageInfo::default()
                }]
            })
            .collect();
        let writes: Vec<_> = changes
            .iter()
            .zip(&infos)
            .map(|(&(array, index, _), info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(array)
                    .dst_array_element(index)
                    .descriptor_type(if array == binding::SAMPLERS {
                        vk::DescriptorType::SAMPLER
                    } else {
                        vk::DescriptorType::SAMPLED_IMAGE
                    })
                    .image_info(info)
            })
            .collect();
        // SAFETY: the set and its new descriptors are live. Replaced
        // entries can only have been used by work that completed.
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        for &(array, index, handle) in changes {
            let slot = (array, index);
            let previous = if handle == 0 {
                self.written.remove(&slot)
            } else {
                self.written.insert(slot, handle)
            };
            if array == binding::SAMPLERS || previous == Some(handle) {
                continue;
            }
            if let Some(previous) = previous
                && let std::collections::hash_map::Entry::Occupied(mut entry) =
                    self.view_slots.entry(previous)
            {
                let slots = entry.get_mut();
                slots.retain(|&held| held != slot);
                if slots.is_empty() {
                    entry.remove();
                }
            }
            if handle != 0 {
                self.view_slots.entry(handle).or_default().push(slot);
                *self.view_masks.entry(index).or_default() |= 1 << array;
            } else if let Some(mask) = self.view_masks.get_mut(&index) {
                *mask &= !(1 << array);
                if *mask == 0 {
                    self.view_masks.remove(&index);
                }
            }
        }
    }
}

/// The pool arrays a texture of `shape` is read through (the recompiler's
/// texture types: 0 1D, 1 1D array, 2 2D, 3 2D array, 4 3D, 5 cube, 6 cube
/// array), with the binding of each; integer textures through the integer
/// arrays only (sampling them as float is undefined).
fn arrays(shape: ImageShape, integer: bool) -> impl Iterator<Item = (u32, u32)> {
    let types: &[u32] = match shape {
        ImageShape::D1 { .. } => &[0, 1],
        ImageShape::D2 { layers } if layers > 1 => &[3, 2],
        ImageShape::D2 { .. } => &[2, 3],
        ImageShape::D3 { .. } => &[4],
        ImageShape::Cube { .. } => &[5, 6, 3],
    };
    types.iter().filter_map(move |&kind| {
        let array = if integer {
            match kind {
                2 => binding::UINT_2D,
                3 => binding::UINT_2D_ARRAY,
                4 => binding::UINT_3D,
                _ => return None,
            }
        } else {
            binding::SAMPLED_1D + kind
        };
        Some((kind, array))
    })
}

/// Scratch for multi-entry binds. Texture and sampler indices have separate
/// namespaces, including distinct integer and float sampler slots.
#[derive(Default)]
pub(crate) struct PoolSlots {
    marks: Vec<u8>,
    generation: u8,
}

impl PoolSlots {
    fn keep_final(
        &mut self,
        kinds: &mut Vec<(u32, u32, u32, usize)>,
        wanted: &mut Vec<(u32, u32, u64)>,
    ) {
        if kinds.len() < 2 {
            return;
        }
        if self.marks.is_empty() {
            self.marks.resize(
                (TEXTURE_POOL_CAPACITY + 2 * SAMPLER_POOL_CAPACITY) as usize,
                0,
            );
        }
        if self.generation == u8::MAX {
            self.marks.fill(0);
            self.generation = 0;
        }
        self.generation += 1;
        let mut seen = |slot: u32| {
            std::mem::replace(&mut self.marks[slot as usize], self.generation) == self.generation
        };
        // Each kind owns the descriptors starting at its original offset.
        // Walking backwards means swap_remove moves only processed entries.
        let mut end = wanted.len();
        for i in (0..kinds.len()).rev() {
            let (texture, _, _, start) = kinds[i];
            let replaced = seen(texture);
            if replaced {
                kinds.swap_remove(i);
            }
            for j in (start..end).rev() {
                let (array, index, _) = wanted[j];
                let discard = if array == binding::SAMPLERS {
                    seen(TEXTURE_POOL_CAPACITY + index)
                } else {
                    replaced
                };
                if discard {
                    wanted.swap_remove(j);
                }
            }
            end = start;
        }
    }
}

impl Renderer {
    /// A new pool set, with every entry null or the default sampler.
    fn create_texture_pool(&mut self) -> Result<TexturePool, String> {
        let layout = self
            .gpu
            .texture_pool_layout
            .ok_or("the device cannot hold the texture pool")?;
        let default_samplers = [
            self.sampler(&Sampler::default(), false)?,
            self.sampler(&Sampler::default(), true)?,
        ];
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: binding::SAMPLER_DESCRIPTORS,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: TEXTURE_POOL_CAPACITY * 10,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: TEXTURE_POOL_CAPACITY * 2,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                descriptor_count: TEXTURE_POOL_CAPACITY,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
            },
        ];
        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&sizes);
        let device = &self.gpu.device;
        // SAFETY: valid create info; destroyed with the renderer.
        let descriptor_pool = unsafe { device.create_descriptor_pool(&info, None) }
            .map_err(|error| format!("vkCreateDescriptorPool (texture pool): {error}"))?;
        let layouts = [layout];
        let allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts);
        // SAFETY: the pool and layout are live.
        let set = match unsafe { device.allocate_descriptor_sets(&allocate) } {
            Ok(sets) => sets[0],
            Err(error) => {
                // SAFETY: nothing was allocated from it.
                unsafe { device.destroy_descriptor_pool(descriptor_pool, None) };
                return Err(format!("vkAllocateDescriptorSets (texture pool): {error}"));
            }
        };
        let flags_size = u64::from(TEXTURE_POOL_CAPACITY) * 4;
        let flags = match self.host_buffer(flags_size, vk::BufferUsageFlags::STORAGE_BUFFER) {
            Ok(flags) => flags,
            Err(error) => {
                // SAFETY: the pool's set has never been used.
                unsafe {
                    self.gpu
                        .device
                        .destroy_descriptor_pool(descriptor_pool, None)
                };
                return Err(error);
            }
        };
        flags.write(0, &vec![0; flags_size as usize]);
        let flags_info = [vk::DescriptorBufferInfo {
            buffer: flags.buffer,
            offset: 0,
            range: flags_size,
        }];
        let samplers: Vec<_> = default_samplers
            .iter()
            .flat_map(|&sampler| {
                std::iter::repeat_n(
                    vk::DescriptorImageInfo::default().sampler(sampler),
                    SAMPLER_POOL_CAPACITY as usize,
                )
            })
            .collect();
        let images = vec![vk::DescriptorImageInfo::default(); TEXTURE_POOL_CAPACITY as usize];
        let buffers = vec![vk::BufferView::null(); TEXTURE_POOL_CAPACITY as usize];
        let writes: Vec<_> = (0..binding::COUNT)
            .map(|array| {
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(array);
                match array {
                    binding::SAMPLERS => write
                        .descriptor_type(vk::DescriptorType::SAMPLER)
                        .image_info(&samplers),
                    binding::SAMPLED_BUFFER => write
                        .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                        .texel_buffer_view(&buffers),
                    binding::STORAGE_2D | binding::STORAGE_3D => write
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&images),
                    binding::FLAGS => write
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&flags_info),
                    _ => write
                        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                        .image_info(&images),
                }
            })
            .collect();
        // SAFETY: the set is live and unused; null descriptors are
        // enabled with the layout (`Gpu::new`).
        unsafe { self.gpu.device.update_descriptor_sets(&writes, &[]) };
        Ok(TexturePool {
            descriptor_pool,
            set,
            flags,
            numeric: FastMap::default(),
            default_samplers,
            written: FastMap::default(),
            dirty: FastSet::default(),
            view_masks: FastMap::default(),
            view_slots: FastMap::default(),
            last_use: 0,
        })
    }

    /// Copy current bindings into an idle spare and use it for the next
    /// draw, so current work keeps the descriptors it already bound.
    fn rotate_texture_pool(&mut self) -> bool {
        // Prefer the most recent idle copy to minimize synchronization.
        // Allocate lazily only when every existing version is busy.
        let idle = self
            .spare_texture_pools
            .iter_mut()
            .filter(|pool| pool.last_use <= self.completed_serial)
            .max_by_key(|pool| pool.last_use);
        let spare = if let Some(pool) = idle {
            pool
        } else {
            if self.spare_texture_pools.len() >= self.texture_pool_spare_limit {
                return false;
            }
            let Ok(mut pool) = self.create_texture_pool() else {
                self.texture_pool_spare_limit = self.spare_texture_pools.len();
                return false;
            };
            // New sets contain defaults. Existing spares have tracked all
            // changes since they last matched the active set.
            let active = self.texture_pool.as_ref().unwrap();
            pool.dirty.extend(active.written.keys().copied());
            pool.dirty
                .extend(active.numeric.keys().map(|&index| (binding::FLAGS, index)));
            self.spare_texture_pools.push(pool);
            self.stat("stat: texture pool spares allocated", 1);
            self.spare_texture_pools.last_mut().unwrap()
        };
        let active = self.texture_pool.as_mut().unwrap();
        let mut changes = Vec::new();
        let mut dirty = std::mem::take(&mut spare.dirty);
        for (array, index) in dirty.drain() {
            if array == binding::FLAGS {
                let numeric = active.numeric.get(&index).copied().unwrap_or_default();
                if spare.numeric.get(&index).copied().unwrap_or_default() != numeric {
                    spare.write_numeric(index, numeric);
                }
            } else {
                let handle = active.written.get(&(array, index));
                if handle != spare.written.get(&(array, index)) {
                    changes.push((array, index, handle.copied().unwrap_or_default()));
                }
            }
        }
        // Draining a sparse hash set still scans its capacity. Release
        // oversized storage after a large initial copy or a long idle gap.
        if dirty.capacity() <= 512 {
            spare.dirty = dirty;
        }
        spare.write_entries(&self.gpu.device, &changes);
        // Both sets now match. The old active set will start tracking
        // subsequent changes when it becomes a spare.
        std::mem::swap(active, spare);
        self.stat("stat: texture pool rotations", 1);
        self.stat(
            "stat: texture pool descriptors synchronized",
            changes.len() as u64,
        );
        true
    }

    /// Write `entries` and return the texture pool's current set. Keep
    /// old descriptor contents live for work that already bound them.
    pub(crate) fn bind_pool(
        &mut self,
        entries: &std::sync::Arc<[PoolEntry]>,
    ) -> Result<vk::DescriptorSet, String> {
        if self.texture_pool.is_none() {
            self.texture_pool = Some(self.create_texture_pool()?);
        }
        self.finish_pool_retirements()?;
        // The same entries as the last call, with no target made again
        // since (a view of one would change): the set already holds them.
        if let Some(last) = &self.pool_cache
            && last.changes == self.target_changes
            && last.texture_epoch == self.texture_epoch
            && (std::ptr::eq(last.list.as_ptr(), std::sync::Arc::as_ptr(entries))
                || (last.entries.len() == entries.len()
                    && last.entries.iter().zip(entries.iter()).all(
                        |((texture, sampler, revision, state), entry)| {
                            *texture == entry.texture
                                && *sampler == entry.sampler
                                && *state == entry.sampler_state
                                && revision.matches(entry.source.revision())
                        },
                    )))
        {
            let pending = self.rendering_pending(last.targets.iter().copied());
            self.stat("stat: texture pool sets unchanged", 1);
            if pending {
                self.memory_barrier()?;
            }
            return Ok(self.texture_pool.as_ref().unwrap().set);
        }
        // (binding, index, view or sampler) for every entry, resolved
        // before the set is touched (views can upload).
        let mut wanted: Vec<(u32, u32, u64)> = Vec::with_capacity(3 * entries.len());
        let mut kinds = Vec::with_capacity(entries.len());
        let mut targets = Vec::new();
        let mut complete = true;
        for entry in entries.iter() {
            if entry.texture >= TEXTURE_POOL_CAPACITY || entry.sampler >= SAMPLER_POOL_CAPACITY {
                self.stat("stat: texture pool entries past capacity", 1);
                continue;
            }
            let first = wanted.len();
            if matches!(entry.source, TextureSource::Null) {
                // Clear every old view when a new pool restores its null slot.
                kinds.push((entry.texture, 0, 0, first));
                continue;
            }
            // An upload resolved before with the same source and sampler
            // names the same sampler and views (render targets resolve
            // every time: sampling them transitions and refreshes copies).
            let identity = entry.source.upload_revision();
            if let Some(upload) = identity
                && let Some(memo) = self.pool_entry_memo.get(&(entry.texture, entry.sampler))
                && memo.sampler_state == entry.sampler_state
                && memo.texture_epoch == self.texture_epoch
                && memo.upload.matches(upload)
            {
                wanted.extend_from_slice(&memo.wanted);
                kinds.push((entry.texture, memo.numeric, memo.view_mask, first));
                self.stat("stat: texture pool entries reused", 1);
                continue;
            }
            let sampler = self.sampler(&entry.sampler_state, false)?;
            wanted.push((binding::SAMPLERS, entry.sampler, sampler.as_raw()));
            let (shape, format) = self.source_shape(&entry.source)?;
            let numeric = match sampled_texture_type(format) {
                SampleType::Float => 0,
                SampleType::Unsigned => binding::FLAG_INTEGER,
                SampleType::Signed => binding::FLAG_INTEGER | binding::FLAG_SIGNED,
            };
            let integer = numeric != 0;
            if integer {
                let sampler = self.sampler(&entry.sampler_state, true)?;
                wanted.push((
                    binding::SAMPLERS,
                    entry.sampler + SAMPLER_POOL_CAPACITY,
                    sampler.as_raw(),
                ));
                self.stat("stat: texture pool integer entries", 1);
            }
            let mut resolved_all = true;
            let mut view_mask = 0;
            for (kind, array) in arrays(shape, integer) {
                // Leave an unavailable view null for this bind. A later
                // bind can provide missing texels with the same revision,
                // so neither cache may retain a partial result.
                let Ok(view) =
                    self.texture_view_swizzled(&entry.source, kind, &entry.sampler_state)
                else {
                    self.stat("stat: texture pool views unavailable", 1);
                    resolved_all = false;
                    complete = false;
                    continue;
                };
                self.check_sampler_view(&entry.sampler_state, view)?;
                wanted.push((array, entry.texture, view.as_raw()));
                view_mask |= 1 << array;
            }
            kinds.push((entry.texture, numeric, view_mask, first));
            if resolved_all && let Some(upload) = identity {
                let resolved = ResolvedEntry {
                    upload: upload.retained(),
                    texture_epoch: self.texture_epoch,
                    sampler_state: entry.sampler_state,
                    wanted: wanted[first..].to_vec(),
                    numeric,
                    view_mask,
                };
                self.pool_entry_memo
                    .insert((entry.texture, entry.sampler), resolved);
            }
            if let TextureSource::Target(key) | TextureSource::TargetView { key, .. } = entry.source
                && let Some(target) = self.existing_target(key)
            {
                targets.push(target.image);
            }
        }
        let pool = self.texture_pool.as_ref().unwrap();
        // Resolve in command order, then compare only final requests with
        // the live set. A later request can restore the current descriptor.
        self.pool_slots.keep_final(&mut kinds, &mut wanted);
        // An indirect lookup may read the reserved zero slot even when it
        // was absent from the handles inferred from the shader's inputs.
        if pool.view_masks.get(&0).is_some_and(|&mask| mask != 0)
            && !kinds.iter().any(|&(index, ..)| index == 0)
        {
            kinds.push((0, 0, 0, wanted.len()));
        }
        // A guest descriptor replaces the entire texture, including views of
        // the previous shape or numeric class that the new image cannot supply.
        for &(index, _, view_mask, _) in &kinds {
            let mut removed = pool.view_masks.get(&index).copied().unwrap_or(0) & !view_mask;
            while removed != 0 {
                wanted.push((removed.trailing_zeros(), index, 0));
                removed &= removed - 1;
            }
        }
        let changed: Vec<(u32, u32, u64)> = wanted
            .into_iter()
            // Zero restores a slot's initial descriptor. Merely naming
            // an existing default sampler must not rotate the entire set.
            .filter_map(|(array, index, handle)| {
                let handle = if array == binding::SAMPLERS
                    && handle
                        == pool.default_samplers[usize::from(index >= SAMPLER_POOL_CAPACITY)]
                            .as_raw()
                {
                    0
                } else {
                    handle
                };
                (pool
                    .written
                    .get(&(array, index))
                    .copied()
                    .unwrap_or_default()
                    != handle)
                    .then_some((array, index, handle))
            })
            .collect();
        let flips: Vec<(u32, u32)> = kinds
            .into_iter()
            .map(|(index, numeric, ..)| (index, numeric))
            .filter(|(index, numeric)| {
                pool.numeric.get(index).copied().unwrap_or_default() != *numeric
            })
            .collect();
        // A computed handle can select a null image or default sampler
        // that the earlier bind never explicitly named. Even a first
        // write must preserve the set seen by recorded and submitted work.
        let last_use = pool.last_use;
        if (!flips.is_empty() || !changed.is_empty()) && last_use > self.completed_serial {
            // ECHORA_POOL_REWRITE_LOG (debugging): the first rewrites of
            // entries work in flight may read, with what each entry asks.
            if std::env::var_os("ECHORA_POOL_REWRITE_LOG").is_some()
                && self
                    .stats
                    .get("stat: texture pool flushes for rewritten entries")
                    .copied()
                    .unwrap_or(0)
                    + self
                        .stats
                        .get("stat: texture pool rotations")
                        .copied()
                        .unwrap_or(0)
                    < 300
            {
                for (array, index, handle) in &changed {
                    if let Some(old) = pool.written.get(&(*array, *index)) {
                        let asked: Vec<String> = entries
                            .iter()
                            .filter(|entry| {
                                if *array == binding::SAMPLERS {
                                    entry.sampler == *index
                                } else {
                                    entry.texture == *index
                                }
                            })
                            .map(|entry| {
                                let source = match &entry.source {
                                    TextureSource::Null => "null".to_string(),
                                    TextureSource::Upload {
                                        key,
                                        generation,
                                        width,
                                        height,
                                        shape,
                                        format,
                                        ..
                                    } => format!(
                                        "upload {key:x} gen {generation} {width}x{height} {shape:?} {format:?}"
                                    ),
                                    other => format!("{other:?}"),
                                };
                                format!(
                                    "texture {} sampler {} {source} components {:?} format {:?}",
                                    entry.texture,
                                    entry.sampler,
                                    entry.sampler_state.components,
                                    entry.sampler_state.format
                                )
                            })
                            .collect();
                        eprintln!(
                            "pool rewrite array {array} index {index}: {old:#x} -> {handle:#x} for {asked:?}"
                        );
                    }
                }
                for (index, numeric) in &flips {
                    eprintln!("pool rewrite flag index {index}: numeric -> {numeric}");
                }
            }
            if !self.rotate_texture_pool() {
                // A busy spare may belong to an older submission. Waiting
                // for that fence leaves newer work running, even when the
                // active set is in the command buffer still being recorded.
                let older = self
                    .spare_texture_pools
                    .iter()
                    .map(|spare| spare.last_use)
                    .min()
                    .filter(|&serial| serial < last_use);
                let waiting = std::time::Instant::now();
                self.wait_for(older.unwrap_or(last_use))?;
                self.stat(
                    "stat: texture pool rewrite wait ns",
                    waiting.elapsed().as_nanos() as u64,
                );
                if older.is_some() {
                    // Synchronize from the active set after the wait, since
                    // fence completion can also retire old image views.
                    if !self.rotate_texture_pool() {
                        return Err("texture pool spare still busy after its fence".into());
                    }
                    self.stat("stat: texture pool waits for older spare", 1);
                } else {
                    self.stat("stat: texture pool flushes for rewritten entries", 1);
                }
            }
        }
        // Targets read through the pool were maybe rendered just before.
        self.order_after_rendering(&targets)?;
        if !changed.is_empty() || !flips.is_empty() {
            for spare in &mut self.spare_texture_pools {
                spare
                    .dirty
                    .extend(changed.iter().map(|&(array, index, _)| (array, index)));
                spare
                    .dirty
                    .extend(flips.iter().map(|&(index, _)| (binding::FLAGS, index)));
            }
        }
        let pool = self.texture_pool.as_mut().unwrap();
        let set = pool.set;
        for (index, numeric) in flips {
            pool.write_numeric(index, numeric);
        }
        pool.write_entries(&self.gpu.device, &changed);
        if !complete {
            self.pool_cache = None;
            return Ok(set);
        }
        let mut identities = self
            .pool_cache
            .take()
            .map_or_else(Vec::new, |last| last.entries);
        identities.clear();
        identities.extend(entries.iter().map(binding_identity));
        self.pool_cache = Some(BoundPool {
            list: std::sync::Arc::downgrade(entries),
            entries: identities,
            changes: self.target_changes,
            texture_epoch: self.texture_epoch,
            targets,
        });
        Ok(set)
    }

    /// Called when recording a draw or dispatch that binds the pool.
    pub(crate) fn record_texture_pool_use(&mut self) {
        let serial = self.recorded_serial();
        self.texture_pool.as_mut().unwrap().last_use = serial;
    }

    /// A later bind can access an earlier descriptor even if it only
    /// supplied other entries. Check every copy, including rotated sets.
    pub(crate) fn pending_view_use(
        &self,
        views: impl Iterator<Item = vk::ImageView> + Clone,
    ) -> Option<u64> {
        self.texture_pool
            .iter()
            .chain(&self.spare_texture_pools)
            .filter(|pool| pool.last_use > self.completed_serial)
            .filter(|pool| {
                views
                    .clone()
                    .any(|view| pool.view_slots.contains_key(&view.as_raw()))
            })
            .map(|pool| pool.last_use)
            .max()
    }

    /// Entries holding any of `views` (an image about to be destroyed,
    /// after its work completed) become null again.
    pub(crate) fn forget_pool_views(&mut self, views: &[vk::ImageView]) {
        self.pool_cache = None;
        self.pool_entry_memo.clear();
        // Apply the same removal to every set. Equal slots stay equal,
        // and differing slots are already marked dirty.
        for pool in self
            .texture_pool
            .iter_mut()
            .chain(self.spare_texture_pools.iter_mut())
        {
            let mut stale: Vec<_> = views
                .iter()
                .filter_map(|view| pool.view_slots.get(&view.as_raw()))
                .flatten()
                .map(|&(array, index)| (array, index, 0))
                .collect();
            stale.sort_unstable();
            stale.dedup();
            pool.write_entries(&self.gpu.device, &stale);
        }
    }

    /// A source's shape and format.
    fn source_shape(&self, source: &TextureSource) -> Result<(ImageShape, vk::Format), String> {
        match source {
            TextureSource::Null => Err("null texture has no shape".into()),
            TextureSource::Upload { shape, format, .. } => Ok((*shape, *format)),
            TextureSource::Target(key) | TextureSource::TargetView { key, .. } => self
                .existing_target(*key)
                .map(|target| (target.shape, target.format))
                .ok_or_else(|| format!("no render target {key:x}")),
        }
    }

    /// Count `amount` under `name` (`take_stats`).
    pub(crate) fn stat(&mut self, name: &'static str, amount: u64) {
        *self.counts.entry(StatName(name)).or_default() += amount;
    }

    /// What has been counted under `name` since the last `take_stats`
    /// (the same name may be held at several addresses).
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn counted(&self, name: &str) -> u64 {
        let reused = match name {
            "stat: uniform upload bytes reused" => self.reused_uniform_bytes,
            _ => 0,
        };
        reused
            + self.stats.get(name).copied().unwrap_or(0)
            + self
                .counts
                .iter()
                .filter(|(key, _)| key.0 == name)
                .map(|(_, amount)| amount)
                .sum::<u64>()
    }

    /// The counts noted since the last call.
    pub fn take_stats(&mut self) -> crate::fast_map::FastMap<&'static str, u64> {
        // Named once per source line, so each name is kept for the run.
        static NAMES: std::sync::Mutex<
            Vec<(&'static std::panic::Location<'static>, &'static str)>,
        > = std::sync::Mutex::new(Vec::new());
        let mut names = NAMES.lock().unwrap();
        for (location, amount) in std::mem::take(&mut self.pass_ends) {
            let name = match names.iter().find(|(known, _)| *known == location) {
                Some((_, name)) => name,
                None => {
                    let file = location.file().rsplit('/').next().unwrap_or("");
                    let name: &'static str = Box::leak(
                        format!("stat: rendering passes ended at {file}:{}", location.line())
                            .into_boxed_str(),
                    );
                    names.push((location, name));
                    name
                }
            };
            *self.stats.entry(name).or_default() += amount;
        }
        if self.reused_uniform_bytes != 0 {
            self.stats.insert(
                "stat: uniform upload bytes reused",
                std::mem::take(&mut self.reused_uniform_bytes),
            );
        }
        if self.staged_uploads != 0 {
            self.stats.insert(
                "stat: ring uploads",
                std::mem::take(&mut self.staged_uploads),
            );
            self.stats.insert(
                "stat: ring upload bytes",
                std::mem::take(&mut self.staged_upload_bytes),
            );
        }
        for (name, amount) in self.counts.drain() {
            *self.stats.entry(name.0).or_default() += amount;
        }
        std::mem::take(&mut self.stats)
    }

    pub(crate) fn destroy_texture_pool(&mut self) {
        for pool in self
            .texture_pool
            .take()
            .into_iter()
            .chain(self.spare_texture_pools.drain(..))
        {
            pool.flags.destroy(&self.gpu.device);
            // SAFETY: all work has completed.
            unsafe {
                self.gpu
                    .device
                    .destroy_descriptor_pool(pool.descriptor_pool, None)
            };
        }
    }
}

/// A statistic's static name, hashed and compared by its address and
/// length (a name written at two places may be two keys: `take_stats`
/// adds them up by name).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StatName(pub(crate) &'static str);

impl PartialEq for StatName {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for StatName {}

impl std::hash::Hash for StatName {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.0.as_ptr() as usize ^ self.0.len() << 48);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bindless_integer_and_float_views_can_share_a_guest_sampler() {
        use crate::compute::{Dispatch, StorageImage};
        use crate::shader::{self, DescriptorKind, Parameters};
        use crate::vulkan::Gpu;
        use std::sync::Arc;

        let Ok(gpu) = Gpu::new() else {
            return;
        };
        if gpu.texture_pool_layout.is_none() {
            return;
        }
        let mut renderer = Renderer::new(gpu).unwrap();
        if !renderer.supports_storage(vk::Format::R32_UINT) {
            return;
        }
        let word =
            |fields: &[(u32, u128)]| fields.iter().fold(7 << 12, |w, &(at, val)| w | val << at);
        let mov = |register, value| word(&[(0, 0x802), (16, register), (32, value), (72, 15)]);
        let sampler_idx = 1u32;
        let tex_idx = 6u32;
        let handle = u128::from(sampler_idx << 20 | tex_idx);
        let parameters = Parameters {
            workgroup_size: [3, 1, 1],
            ..Default::default()
        };
        let sampler = Sampler {
            min_filter: vk::Filter::LINEAR,
            mag_filter: vk::Filter::LINEAR,
            base_level_only: true,
            address: [vk::SamplerAddressMode::CLAMP_TO_BORDER; 3],
            border: [1.0f32.to_bits(); 4],
            ..Default::default()
        };
        let inputs = [10u64, 11, 12];
        for (key, format, value) in [
            (
                inputs[0],
                vk::Format::R16G16_UINT,
                vk::ClearColorValue {
                    uint32: [24, 0, 0, 0],
                },
            ),
            (
                inputs[1],
                vk::Format::R16G16_SINT,
                vk::ClearColorValue {
                    int32: [-11, 0, 0, 0],
                },
            ),
            (
                inputs[2],
                vk::Format::R16G16_UNORM,
                vk::ClearColorValue { float32: [0.0; 4] },
            ),
        ] {
            renderer.target(key, 1, 1, format).unwrap();
            renderer.clear_color(key, None, value).unwrap();
        }
        for (name, position, expected) in [
            ("interior", 0.5f32, [24u32, (-11i32) as u32, 0]),
            (
                "interpolated border",
                0.25f32,
                [24, (-11i32) as u32, 0.25f32.to_bits()],
            ),
            ("border", 1.75f32, [1, 1, 1.0f32.to_bits()]),
        ] {
            let sample: Vec<u8> = [
                mov(0, u128::from(position.to_bits())),
                mov(1, u128::from(0.5f32.to_bits())),
                word(&[(0, 0x919), (16, 4), (72, 0x21)]),
                mov(5, 0),
                mov(6, handle),
                mov(7, 0),
                word(&[
                    (0, 0x210),
                    (16, 6),
                    (24, 6),
                    (32, 4),
                    (64, 255),
                    (81, 7),
                    (84, 7),
                ]),
                word(&[
                    (0, 0x361),
                    (16, 10),
                    (32, 6),
                    (59, 1),
                    (61, 1),
                    (64, 255),
                    (72, 1),
                    (81, 7),
                    (87, 3),
                ]),
                word(&[(0, 0xb9b), (24, 4), (32, 10), (40, 0x12), (61, 3), (72, 1)]),
                word(&[(0, 0x94d), (87, 7)]),
            ]
            .into_iter()
            .flat_map(u128::to_le_bytes)
            .collect();
            let discovery = shader::translate_rust(&sample, &parameters).unwrap();
            let desc = discovery
                .descriptors
                .iter()
                .find(|d| d.kind() == DescriptorKind::Image)
                .unwrap();
            let storage = shader::BoundStorageImage {
                bank: desc.cbuf_index,
                offset: desc.cbuf_offset,
                view: desc.texture_type,
                sample_type: shader::SampleType::Unsigned,
            };
            let stage = shader::translate_rust_with_bound_images(
                &sample,
                &parameters,
                None,
                &[],
                &[storage],
            )
            .unwrap();
            let image = stage
                .descriptors
                .iter()
                .find(|d| d.kind() == DescriptorKind::Image)
                .unwrap()
                .binding;
            let program = renderer.create_program(vec![Arc::new(stage)]).unwrap();
            let originals = [0usize, 1, 2];
            let swapped = [2usize, 0, 1];
            let output = [20u64, 21];
            for (out, order) in output.into_iter().zip([originals, swapped]) {
                renderer.target(out, 3, 1, vk::Format::R32_UINT).unwrap();
                renderer
                    .clear_color(out, None, vk::ClearColorValue { uint32: [0; 4] })
                    .unwrap();
                let pool = order
                    .into_iter()
                    .enumerate()
                    .map(|(i, ix)| PoolEntry {
                        texture: tex_idx + i as u32,
                        sampler: sampler_idx,
                        source: TextureSource::Target(inputs[ix]),
                        sampler_state: sampler,
                    })
                    .collect::<Vec<_>>()
                    .into();
                let dispatch = Dispatch {
                    program: &program,
                    groups: [1; 3],
                    uniforms: Default::default(),
                    storage: Default::default(),
                    storage_in_place: Default::default(),
                    textures: Default::default(),
                    images: crate::FastMap::from_iter([(
                        image,
                        StorageImage {
                            target: out,
                            ..Default::default()
                        },
                    )]),
                    image_formats: Default::default(),
                    indirect: None,
                    page_table: Default::default(),
                    pool,
                };
                renderer.dispatch_deferred(&dispatch).unwrap();
            }
            let mut pixels = Vec::new();
            for (out, order) in output.into_iter().zip([originals, swapped]) {
                let data = renderer.read_target_bytes(out, 4).unwrap();
                let actual: Vec<_> = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| u32::from_le_bytes(*bytes))
                    .collect();
                let expected = order.map(|at| expected[at]);
                pixels.push((actual, expected));
            }
            renderer.destroy_program(program).unwrap();
            for (actual, expected) in pixels {
                assert_eq!(actual, expected, "{name}");
            }
        }
    }

    #[test]
    fn resolved_pool_entry_reuses_descriptors_without_retaining_host_texels() {
        use crate::draw::UploadRegion;
        use std::sync::Arc;

        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if gpu.texture_pool_layout.is_none() {
            return;
        }
        let mut renderer = Renderer::new(gpu).unwrap();
        let texels = Arc::new(vec![11; 4]);
        let released = Arc::downgrade(&texels);
        let entry = |texels| PoolEntry {
            texture: 1,
            sampler: 1,
            sampler_state: Sampler::default(),
            source: TextureSource::Upload {
                key: 21,
                generation: 1,
                width: 1,
                height: 1,
                shape: ImageShape::D2 { layers: 1 },
                format: vk::Format::R8G8B8A8_UNORM,
                texels,
                levels: vec![UploadRegion {
                    level: 0,
                    layer: 0,
                    width: 1,
                    height: 1,
                    depth: 1,
                    offset: 0,
                }]
                .into(),
            },
        };
        // A reference without its original texels cannot build a view
        // on a cold renderer. The same revision can arrive with data later.
        renderer
            .bind_pool(&vec![entry(Arc::default())].into())
            .unwrap();
        assert!(
            !renderer
                .texture_pool
                .as_ref()
                .unwrap()
                .written
                .contains_key(&(binding::SAMPLED_2D, 1))
        );
        assert_eq!(renderer.counted("stat: texture pool views unavailable"), 2);
        renderer.bind_pool(&vec![entry(texels)].into()).unwrap();
        assert!(
            renderer
                .texture_pool
                .as_ref()
                .unwrap()
                .written
                .contains_key(&(binding::SAMPLED_2D, 1))
        );
        assert!(
            released.upgrade().is_none(),
            "an old pool entry retained texels after upload"
        );
        // A fresh allocation containing the same effective bindings still takes
        // the equal-list fast path after its original allocation expired.
        renderer
            .bind_pool(&vec![entry(Arc::default())].into())
            .unwrap();
        assert_eq!(renderer.counted("stat: texture pool sets unchanged"), 1);
        renderer.bind_pool(&Arc::from([])).unwrap();
        let reused = renderer.counted("stat: texture pool entries reused");
        renderer
            .bind_pool(&vec![entry(Arc::default())].into())
            .unwrap();
        assert_eq!(
            renderer.counted("stat: texture pool entries reused"),
            reused + 1
        );

        // A direct binding may overwrite the same Vulkan image while the
        // pool list and its descriptor handles stay identical.
        let retained: Arc<[PoolEntry]> = vec![entry(Arc::new(vec![11; 4]))].into();
        renderer.bind_pool(&retained).unwrap();
        let mut other = entry(Arc::new(vec![29; 4]));
        let TextureSource::Upload { generation, .. } = &mut other.source else {
            unreachable!()
        };
        *generation = 2;
        renderer.texture_view(&other.source, 2).unwrap();
        renderer.bind_pool(&retained).unwrap();
        let pixel = renderer.read_upload_level(21, 0).unwrap()[0];
        assert_eq!((pixel[0] * 255.0).round() as u8, 11);
    }

    #[test]
    fn rebinding_a_texture_slot_clears_views_of_its_previous_type() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if gpu.texture_pool_layout.is_none() {
            return;
        }
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer
            .target(7, 4, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        renderer.target(8, 4, 4, vk::Format::R32_UINT).unwrap();
        let entry = |texture, key| PoolEntry {
            texture,
            sampler: 1,
            source: TextureSource::Target(key),
            sampler_state: Sampler::default(),
        };
        renderer
            .bind_pool(&vec![entry(1, 7), entry(2, 7)].into())
            .unwrap();
        renderer.bind_pool(&vec![entry(1, 8)].into()).unwrap();
        let pool = renderer.texture_pool.as_ref().unwrap();
        assert!(pool.written.contains_key(&(binding::UINT_2D, 1)));
        assert!(!pool.written.contains_key(&(binding::SAMPLED_2D, 1)));
        assert!(!pool.written.contains_key(&(binding::SAMPLED_2D_ARRAY, 1)));
        assert!(pool.written.contains_key(&(binding::SAMPLED_2D, 2)));
        renderer.bind_pool(&vec![entry(1, 7)].into()).unwrap();
        let pool = renderer.texture_pool.as_ref().unwrap();
        assert!(!pool.written.contains_key(&(binding::UINT_2D, 1)));
        assert!(pool.written.contains_key(&(binding::SAMPLED_2D, 1)));
    }

    #[test]
    fn new_pool_null_slot_clears_previous_views_of_slot_zero() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if gpu.texture_pool_layout.is_none() {
            return;
        }
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer
            .target(7, 4, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        let entry = |texture, source| PoolEntry {
            texture,
            sampler: 0,
            source,
            sampler_state: Sampler::default(),
        };
        renderer
            .bind_pool(
                &vec![
                    entry(0, TextureSource::Target(7)),
                    entry(1, TextureSource::Target(7)),
                ]
                .into(),
            )
            .unwrap();
        assert!(
            renderer
                .texture_pool
                .as_ref()
                .unwrap()
                .written
                .contains_key(&(binding::SAMPLED_2D, 0))
        );
        renderer
            .bind_pool(&vec![entry(0, TextureSource::Null)].into())
            .unwrap();
        let written = &renderer.texture_pool.as_ref().unwrap().written;
        assert!(!written.contains_key(&(binding::SAMPLED_2D, 0)));
        assert!(!written.contains_key(&(binding::SAMPLED_2D_ARRAY, 0)));
        assert!(written.contains_key(&(binding::SAMPLED_2D, 1)));
    }

    #[test]
    fn a_later_pool_user_keeps_retired_views_until_its_own_fence() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if gpu.texture_pool_layout.is_none() {
            return;
        }
        eprintln!("checking pool lifetime");
        let mut renderer = Renderer::new(gpu).unwrap();
        for submitted in [false, true] {
            check_later_pool_user(&mut renderer, submitted);
        }
    }

    fn check_later_pool_user(renderer: &mut Renderer, submitted: bool) {
        for key in [7, 8] {
            renderer
                .target(key, 4, 4, vk::Format::R8G8B8A8_UNORM)
                .unwrap();
        }
        let entry = |texture, key| PoolEntry {
            texture,
            sampler: 1,
            source: TextureSource::Target(key),
            sampler_state: Sampler::default(),
        };
        renderer
            .bind_pool(&vec![entry(1, 7), entry(2, 8)].into())
            .unwrap();
        let view = renderer.existing_target(7).unwrap().sampled_view.as_raw();
        let slot = (binding::SAMPLED_2D, 1);
        renderer.commands().unwrap();
        renderer.record_texture_pool_use();
        renderer.discard_target(7);
        let first = renderer.recorded_serial();
        renderer.submit_frame().unwrap();
        // Selecting a subset leaves the other descriptors accessible.
        // Mark use without issuing a shader access to a retired image.
        renderer.bind_pool(&vec![entry(2, 8)].into()).unwrap();
        renderer.commands().unwrap();
        renderer.record_texture_pool_use();
        let second = renderer.recorded_serial();
        assert!(second > first);
        if submitted {
            renderer.submit_frame().unwrap();
            if renderer.completed_serial() >= second {
                return;
            }
        }
        renderer.wait_for(first).unwrap();
        assert_eq!(
            renderer.texture_pool.as_ref().unwrap().written.get(&slot),
            Some(&view)
        );
        if submitted {
            renderer.wait_for(second).unwrap();
        } else {
            renderer.bind_pool(&vec![entry(2, 8)].into()).unwrap();
        }
        assert!(renderer.completed_serial() >= second);
        assert_eq!(
            renderer.take_stats()["stat: images retained by later texture pool users"],
            1
        );
        assert!(
            !renderer
                .texture_pool
                .as_ref()
                .unwrap()
                .written
                .contains_key(&slot)
        );
    }

    #[test]
    fn rotating_spares_match_current_views_samplers_and_numeric_flags() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if gpu.texture_pool_layout.is_none() || gpu.texture_pool_spares == 0 {
            return;
        }
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer
            .target(7, 4, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        renderer.target(8, 4, 4, vk::Format::R32_UINT).unwrap();
        let bind = |renderer: &mut Renderer, texture, source, min_filter| {
            renderer
                .bind_pool(
                    &vec![PoolEntry {
                        texture,
                        sampler: texture,
                        source,
                        sampler_state: Sampler {
                            min_filter,
                            ..Default::default()
                        },
                    }]
                    .into(),
                )
                .unwrap();
        };
        let rotate = |renderer: &mut Renderer| {
            let pool = renderer.texture_pool.as_ref().unwrap();
            let expected = pool.written.clone();
            let numeric = pool.numeric.clone();
            let flags = pool.flags.read_bytes(16);
            let masks = pool.view_masks.clone();
            assert!(renderer.rotate_texture_pool());
            let current = renderer.texture_pool.as_ref().unwrap();
            assert_eq!(current.written, expected);
            assert_eq!(current.numeric, numeric);
            assert_eq!(current.flags.read_bytes(16), flags);
            assert_eq!(current.view_masks, masks);
            assert!(current.dirty.is_empty());
        };
        let (linear, nearest) = (vk::Filter::LINEAR, vk::Filter::NEAREST);
        bind(&mut renderer, 1, TextureSource::Target(8), nearest);
        bind(&mut renderer, 2, TextureSource::Target(7), linear);
        renderer.flush().unwrap();
        rotate(&mut renderer);
        // Keep earlier versions busy to exercise every available spare.
        if renderer.texture_pool_spare_limit >= 2 {
            renderer.commands().unwrap();
            for _ in 1..renderer.texture_pool_spare_limit {
                renderer.record_texture_pool_use();
                rotate(&mut renderer);
            }
            renderer.record_texture_pool_use();
        }
        bind(&mut renderer, 1, TextureSource::Target(7), linear);
        bind(&mut renderer, 2, TextureSource::Null, linear);
        bind(&mut renderer, 3, TextureSource::Target(8), linear);
        renderer.flush().unwrap();
        rotate(&mut renderer);
        bind(&mut renderer, 3, TextureSource::Target(7), nearest);
        bind(&mut renderer, 3, TextureSource::Null, linear);
        renderer.flush().unwrap();
        let view = renderer.existing_target(7).unwrap().sampled_view;
        renderer.forget_pool_views(&[view]);
        // Force each idle spare to be chosen once.
        for i in 0..renderer.spare_texture_pools.len() {
            for pool in &mut renderer.spare_texture_pools {
                pool.last_use = 0;
            }
            renderer.spare_texture_pools[i].last_use = renderer.completed_serial();
            rotate(&mut renderer);
        }
    }

    #[test]
    #[ignore = "manual multi-entry texture pool benchmark"]
    fn texture_pool_list_cost() {
        let gpu = crate::vulkan::Gpu::new().unwrap();
        assert!(gpu.texture_pool_layout.is_some());
        let mut renderer = Renderer::new(gpu).unwrap();
        for key in [7, 8] {
            renderer
                .target(key, 4, 4, vk::Format::R8G8B8A8_UNORM)
                .unwrap();
        }
        // Alternate the first target to miss the whole-list cache. The
        // second half optionally repeats slots as another stage might.
        for count in [2, 8, 32, 128] {
            for unique in [count, count / 2] {
                let lists = [7, 8].map(|key| {
                    (0..count)
                        .map(|i| PoolEntry {
                            texture: 1 + i % unique,
                            sampler: 1 + i % 2,
                            source: TextureSource::Target(if i % unique == 0 { key } else { 7 }),
                            sampler_state: Sampler::default(),
                        })
                        .collect::<Vec<_>>()
                        .into()
                });
                renderer.bind_pool(&lists[1]).unwrap();
                renderer.flush().unwrap();
                let iterations = 32768 / count;
                for _ in 0..5 {
                    let start = std::time::Instant::now();
                    for i in 0..iterations {
                        renderer.bind_pool(&lists[i as usize % 2]).unwrap();
                    }
                    eprintln!(
                        "list {count} {unique} {}",
                        start.elapsed().as_nanos() / u128::from(iterations)
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "manual texture pool rotation benchmark"]
    fn texture_pool_rotation_cost() {
        let gpu = crate::vulkan::Gpu::new().unwrap();
        assert!(gpu.texture_pool_layout.is_some() && gpu.texture_pool_spares > 0);
        let mut renderer = Renderer::new(gpu).unwrap();
        for key in [7, 8] {
            renderer
                .target(key, 4, 4, vk::Format::R8G8B8A8_UNORM)
                .unwrap();
        }
        let entry = |texture, key| PoolEntry {
            texture,
            sampler: 1,
            source: TextureSource::Target(key),
            sampler_state: Sampler::default(),
        };
        for slots in [32, 256, 1024] {
            let entries = (1..=slots).map(|index| entry(index, 7)).collect::<Vec<_>>();
            renderer.bind_pool(&entries.into()).unwrap();
            renderer.flush().unwrap();
            assert!(renderer.rotate_texture_pool());
            let lists = [vec![entry(1, 8)].into(), vec![entry(1, 7)].into()];
            for _ in 0..5 {
                let start = std::time::Instant::now();
                for i in 0..4096 {
                    renderer.bind_pool(&lists[i % 2]).unwrap();
                    assert!(renderer.rotate_texture_pool());
                }
                eprintln!(
                    "{slots} slots: {} ns/bind and rotation",
                    start.elapsed().as_nanos() / 4096
                );
            }
        }
    }

    #[test]
    fn final_slots_survive_generation_wrap_and_independent_sampler_updates() {
        let mut slots = PoolSlots::default();
        let array = binding::SAMPLED_1D;
        let sampler = binding::SAMPLERS;
        let float = SAMPLER_POOL_CAPACITY - 1;
        let integer = float + SAMPLER_POOL_CAPACITY;
        let last = TEXTURE_POOL_CAPACITY - 1;
        // Touch the boundary slots in generation one, then leave them
        // untouched until generation one is reused.
        for round in 0..=255 {
            if round != 0 && round != 255 {
                slots.keep_final(&mut vec![(1, 0, 0, 0), (2, 0, 0, 0)], &mut Vec::new());
                continue;
            }
            let mut kinds = vec![
                (last, binding::FLAG_INTEGER, 1 << binding::UINT_2D, 0),
                (0, 0, 1 << array, 3),
                (last, 0, 0, 5),
            ];
            let mut wanted = vec![
                (sampler, float, 1),
                (sampler, integer, 2),
                (binding::UINT_2D, last, 3),
                (sampler, float, 4),
                (array, 0, 5),
            ];
            slots.keep_final(&mut kinds, &mut wanted);
            kinds.sort_unstable();
            assert_eq!(kinds, [(0, 0, 1 << array, 3), (last, 0, 0, 5)]);
            wanted.sort_unstable_by_key(|d| d.2);
            assert_eq!(
                wanted,
                [(sampler, integer, 2), (sampler, float, 4), (array, 0, 5)]
            );
        }
    }

    #[test]
    fn repeated_pool_slots_compare_only_the_final_request() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if gpu.texture_pool_layout.is_none() {
            return;
        }
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer
            .target(7, 4, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        renderer.target(8, 4, 4, vk::Format::R8G8B8A8_UINT).unwrap();
        let entry = |texture, sampler, source, min_filter| PoolEntry {
            texture,
            sampler,
            source,
            sampler_state: Sampler {
                min_filter,
                ..Default::default()
            },
        };
        let original = || entry(1, 1, TextureSource::Target(7), vk::Filter::LINEAR);
        let set = renderer.bind_pool(&vec![original()].into()).unwrap();
        let written = renderer.texture_pool.as_ref().unwrap().written.clone();
        renderer.commands().unwrap();
        renderer.record_texture_pool_use();
        let serial = renderer.recorded_serial();
        let same = renderer
            .bind_pool(
                &vec![
                    entry(1, 1, TextureSource::Target(8), vk::Filter::NEAREST),
                    original(),
                ]
                .into(),
            )
            .unwrap();
        let pool = renderer.texture_pool.as_ref().unwrap();
        assert_eq!(pool.written, written);
        assert_eq!(pool.numeric.get(&1).copied().unwrap_or_default(), 0);
        assert_eq!(same, set);
        assert_eq!(renderer.recorded_serial(), serial);

        // A null texture supersedes its views but leaves a separately named sampler.
        renderer
            .bind_pool(
                &vec![
                    entry(2, 2, TextureSource::Target(7), vk::Filter::NEAREST),
                    entry(2, 1, TextureSource::Null, vk::Filter::LINEAR),
                ]
                .into(),
            )
            .unwrap();
        let pool = renderer.texture_pool.as_ref().unwrap();
        assert_eq!(pool.view_masks.get(&2).copied().unwrap_or_default(), 0);
        assert!(pool.written.contains_key(&(binding::SAMPLERS, 2)));
    }

    #[test]
    fn naming_an_existing_default_sampler_keeps_the_busy_set() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if gpu.texture_pool_layout.is_none() {
            return;
        }
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer
            .target(7, 4, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        let entries = |sampler, min_filter| {
            vec![PoolEntry {
                texture: 1,
                sampler,
                source: TextureSource::Target(7),
                sampler_state: Sampler {
                    min_filter,
                    ..Default::default()
                },
            }]
            .into()
        };
        let original = renderer.bind_pool(&entries(1, vk::Filter::LINEAR)).unwrap();
        renderer.commands().unwrap();
        renderer.record_texture_pool_use();
        let serial = renderer.recorded_serial();
        let same = renderer.bind_pool(&entries(2, vk::Filter::LINEAR)).unwrap();
        assert_eq!(original, same);
        assert_eq!(renderer.recorded_serial(), serial);
        let changed = renderer
            .bind_pool(&entries(2, vk::Filter::NEAREST))
            .unwrap();
        assert!(changed != original || renderer.completed_serial() >= serial);
        let slot = (binding::SAMPLERS, 2);
        assert!(
            renderer
                .texture_pool
                .as_ref()
                .unwrap()
                .written
                .contains_key(&slot)
        );
        renderer.bind_pool(&entries(2, vk::Filter::LINEAR)).unwrap();
        assert!(
            !renderer
                .texture_pool
                .as_ref()
                .unwrap()
                .written
                .contains_key(&slot)
        );
    }

    #[test]
    fn retiring_a_view_clears_its_aliases_after_descriptor_rewrites() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        if gpu.texture_pool_layout.is_none() {
            return;
        }
        let mut renderer = Renderer::new(gpu).unwrap();
        for key in [7, 8] {
            renderer
                .target(key, 4, 4, vk::Format::R8G8B8A8_UNORM)
                .unwrap();
        }
        let entry = |texture, key| PoolEntry {
            texture,
            sampler: 1,
            source: TextureSource::Target(key),
            sampler_state: Sampler {
                min_filter: vk::Filter::NEAREST,
                ..Default::default()
            },
        };
        renderer
            .bind_pool(&vec![entry(1, 7), entry(2, 7), entry(3, 7)].into())
            .unwrap();
        renderer.bind_pool(&vec![entry(1, 8)].into()).unwrap();
        let view = renderer.existing_target(7).unwrap().sampled_view;
        let new = renderer.existing_target(8).unwrap().sampled_view;
        renderer.flush().unwrap();
        renderer.forget_pool_views(&[view, view]);

        let written = &renderer.texture_pool.as_ref().unwrap().written;
        assert_eq!(written[&(binding::SAMPLED_2D, 1)], new.as_raw());
        assert!(!written.contains_key(&(binding::SAMPLED_2D, 2)));
        assert!(!written.contains_key(&(binding::SAMPLED_2D, 3)));
        assert!(written.contains_key(&(binding::SAMPLERS, 1)));
    }
}
