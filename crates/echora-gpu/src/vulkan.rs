//! Vulkan device for executing translated NVN work.
//!
//! The device enables the features the recompiler's SPIR-V relies on when the
//! driver offers them, and VK_EXT_shader_object so a single translated stage
//! can be compiled without a full pipeline.

use ash::vk;
use std::ffi::CStr;

use crate::shader::{Descriptor, DescriptorKind, Stage, Translated};

/// A single observation of a Vulkan memory heap, in bytes. The budget and
/// process usage are driver estimates. They can change independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapBudget {
    pub device_local: bool,
    pub size: u64,
    pub budget: u64,
    pub usage: u64,
}

fn heap_budgets(
    properties: &vk::PhysicalDeviceMemoryProperties,
    estimates: &vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>,
) -> Vec<HeapBudget> {
    properties.memory_heaps[..properties.memory_heap_count as usize]
        .iter()
        .enumerate()
        .map(|(index, heap)| HeapBudget {
            device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
            size: heap.size,
            budget: estimates.heap_budget[index],
            usage: estimates.heap_usage[index],
        })
        .collect()
}

#[derive(Clone, Copy)]
pub(crate) struct GroupLimits {
    axes: [u32; 3],
    total: Option<u32>,
}

impl GroupLimits {
    pub fn check(self, groups: [u32; 3]) -> Result<(), String> {
        let within_axes = groups.into_iter().zip(self.axes).all(|(n, max)| n <= max);
        let within_total = self.total.is_none_or(|max| {
            groups.contains(&0)
                || groups
                    .into_iter()
                    .try_fold(1u32, u32::checked_mul)
                    .is_some_and(|n| n <= max)
        });
        if within_axes && within_total {
            Ok(())
        } else {
            Err(format!(
                "workgroup counts {groups:?} exceed device limits {:?} (total {:?})",
                self.axes, self.total
            ))
        }
    }
}

pub struct Gpu {
    pub(crate) compute_groups: GroupLimits,
    pub(crate) task_groups: GroupLimits,
    pub(crate) mesh_groups: GroupLimits,
    pub(crate) entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    memory_budget: bool,
    pub(crate) timeline_semaphore: bool,
    shader_object: Option<ash::ext::shader_object::Device>,
    /// VK_KHR_swapchain is enabled (windowed presentation is possible).
    pub swapchain: bool,
    /// Presentation fences can retire swapchains and their semaphores.
    pub(crate) swapchain_maintenance: bool,
    /// VK_EXT_depth_clip_control is enabled: draws can take clip-space Z
    /// in [-1, 1] (OpenGL style) instead of [0, 1].
    pub depth_clip_control: bool,
    /// occlusionQueryPrecise is enabled: occlusion queries count samples
    /// (QUERY_CONTROL_PRECISE) rather than only whether any passed.
    pub occlusion_query_precise: bool,
    /// fillModeNonSolid is enabled: line and point polygon modes are valid
    /// (without it every draw fills).
    pub fill_mode_non_solid: bool,
    /// The depthBiasClamp feature is enabled (otherwise a polygon offset's
    /// clamp must be 0).
    pub depth_bias_clamp: bool,
    pub(crate) logic_op: bool,
    /// Enabled sampler anisotropy limit, or 1 when unsupported.
    pub max_sampler_anisotropy: f32,
    /// Maximum absolute sampler LOD bias supported by the device.
    pub max_sampler_lod_bias: f32,
    /// The device enables the Vulkan mirror clamp-to-edge address mode.
    pub(crate) sampler_mirror_clamp_to_edge: bool,
    pub(crate) sampler_filter_minmax: bool,
    pub(crate) null_descriptor: bool,
    pub(crate) filter_minmax_image_component_mapping: bool,
    pub(crate) texture_compression_astc_ldr: bool,
    /// Compute shaders can require 32-lane subgroups (the guest's warp
    /// width; VK_EXT_subgroup_size_control, core in 1.3).
    pub compute_subgroup_32: bool,
    subgroup_32_stages: vk::ShaderStageFlags,
    /// Compute shader objects can request fully active subgroups.
    pub compute_full_subgroups: bool,
    /// This device can enforce reconvergence of individual subgroups.
    pub subgroup_uniform_control_flow: bool,
    /// Buffers can be given device addresses (bufferDeviceAddress, core in
    /// 1.2): the GPU page table points into them.
    pub buffer_device_address: bool,
    /// VK_EXT_external_memory_host: guest memory can be imported as device
    /// memory, so buffers in it are shared with the GPU without copies.
    pub host_import: Option<ash::ext::external_memory_host::Device>,
    pub(crate) host_import_alignment: u64,
    /// VK_KHR_external_memory_fd with VK_EXT_external_memory_dma_buf (Linux):
    /// a dma-buf over guest memory's file (a udmabuf) can be imported as
    /// device memory, so guest buffers are shared with the GPU in place.
    pub dma_buf_import: Option<ash::khr::external_memory_fd::Device>,
    /// VK_AMD_buffer_marker, only under ECHORA_HANG_MARKERS (debugging).
    pub buffer_marker: Option<ash::amd::buffer_marker::Device>,
    /// ECHORA_DEPTH_COMPRESSION=0 (debugging) with
    /// VK_EXT_image_compression_control: depth targets are made without the
    /// driver's compression (on AMD its hierarchical depth and stencil).
    pub uncompressed_depth: bool,
    /// VK_EXT_mesh_shader with task and mesh stages: the guest's task and
    /// mesh pipelines can draw.
    pub mesh_shader: Option<ash::ext::mesh_shader::Device>,
    /// VK_EXT_conditional_rendering: draws and dispatches gated on a word
    /// the GPU wrote (the guest's occlusion-conditioned rendering).
    pub conditional_rendering: Option<ash::ext::conditional_rendering::Device>,
    /// VK_KHR_index_type_uint8 (or the EXT): draws bind 8-bit index
    /// buffers as they are.
    pub index_type_uint8: bool,
    /// Largest regular vertex index accepted by indexed draws (restart values are exempt).
    pub max_index_value: u32,
    /// VK_EXT_depth_bias_control with the forced UNORM representation: a
    /// D24 depth target held as D32F takes polygon offset units in D24
    /// steps (2^-24), as the console's D24 does, not in the float format's
    /// exponent-dependent steps.
    pub depth_bias_control: Option<ash::ext::depth_bias_control::Device>,
    /// VK_KHR_cooperative_matrix is enabled: the shapes and types the
    /// device multiplies (M, N, K, A, B, C, result, saturating, scope).
    pub cooperative_matrix: Vec<CooperativeMatrixShape>,
    /// The texture pool's descriptor set layout (`echora_shader_abi`
    /// `TEXTURE_POOL_SET`), when the device has the descriptor indexing it
    /// needs (with null descriptors, which entries start as): set 1 of
    /// every program that reads the pool.
    pub texture_pool_layout: Option<vk::DescriptorSetLayout>,
    /// Number of additional texture pool sets within the descriptor budget.
    pub(crate) texture_pool_spares: usize,
    pub(crate) dynamic_uniform_limit: u32,
    /// minUniformBufferOffsetAlignment: a uniform buffer bound in place
    /// starts at a multiple of it.
    pub uniform_offset_alignment: u64,
    pub(crate) storage_offset_alignment: u64,
    pub(crate) max_storage_range: u64,

    /// The driver's shaderBinaryUUID and shaderBinaryVersion: shader object
    /// binaries it wrote load again only while both are unchanged.
    pub shader_binary_version: ([u8; 16], u32),
    pub name: String,
}

/// How `Gpu::new`'s error begins when the device's driver is one Echora
/// refuses: the run stops on it instead of going on without a GPU.
pub const UNSUPPORTED_DRIVER: &str = "unsupported driver: ";

fn vk_error(context: &str) -> impl Fn(vk::Result) -> String + '_ {
    move |error| format!("{context}: {error}")
}

impl Gpu {
    pub fn new() -> Result<Self, String> {
        // SAFETY: loads the system Vulkan loader.
        let entry =
            unsafe { ash::Entry::load() }.map_err(|error| format!("Vulkan loader: {error}"))?;
        let application = vk::ApplicationInfo::default()
            .application_name(c"echora")
            .api_version(vk::API_VERSION_1_3);
        // Window-system surfaces, when the loader offers them, so frames can
        // be presented to a window.
        // SAFETY: the entry is loaded.
        let available = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(vk_error("vkEnumerateInstanceExtensionProperties"))?;
        let has = |name| {
            available
                .iter()
                .any(|extension| extension.extension_name_as_c_str() == Ok(name))
        };
        let surface_maintenance = has(ash::khr::surface::NAME)
            && has(ash::khr::get_surface_capabilities2::NAME)
            && has(ash::ext::surface_maintenance1::NAME);
        let mut surface_extensions: Vec<*const std::ffi::c_char> = [
            ash::khr::surface::NAME,
            ash::khr::wayland_surface::NAME,
            ash::khr::xlib_surface::NAME,
            ash::khr::win32_surface::NAME,
        ]
        .into_iter()
        .filter(|&wanted| has(wanted))
        .map(|name| name.as_ptr())
        .collect();
        if surface_maintenance {
            surface_extensions.extend([
                ash::khr::get_surface_capabilities2::NAME.as_ptr(),
                ash::ext::surface_maintenance1::NAME.as_ptr(),
            ]);
        }
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&application)
            .enabled_extension_names(&surface_extensions);
        // SAFETY: valid create info; the instance is destroyed in Drop.
        let instance = unsafe { entry.create_instance(&instance_info, None) }
            .map_err(vk_error("vkCreateInstance"))?;
        Self::with_instance(entry, instance, surface_maintenance)
    }

    fn with_instance(
        entry: ash::Entry,
        instance: ash::Instance,
        surface_maintenance: bool,
    ) -> Result<Self, String> {
        // SAFETY: the instance is live for these queries.
        let physicals = unsafe { instance.enumerate_physical_devices() }
            .map_err(vk_error("vkEnumeratePhysicalDevices"))?;
        let rank = |physical: &vk::PhysicalDevice| {
            // SAFETY: as above.
            match unsafe { instance.get_physical_device_properties(*physical) }.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                _ => 3, // CPU implementations (lavapipe) last.
            }
        };
        let physical = *physicals
            .iter()
            .min_by_key(|physical| rank(physical))
            .ok_or("no Vulkan device")?;
        // SAFETY: as above.
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let name = properties
            .device_name_as_c_str()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        // SAFETY: as above.
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let queue_family = families
            .iter()
            .position(|family| {
                family
                    .queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .ok_or("no graphics+compute queue")? as u32;

        // Enable what the driver supports of the features the SPIR-V may use.
        let mut supported11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut supported12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut supported13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut supported_objects = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
        let mut supported_clip = vk::PhysicalDeviceDepthClipControlFeaturesEXT::default();
        let mut supported_robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut supported_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut supported_subgroup_flow =
            vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
        let mut supported_clock = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
        let mut supported_atomic_float = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        let mut supported_cooperative = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut supported_conditional =
            vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        let mut supported_bias = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default();
        let mut supported_uint8 = vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default();
        let mut supported_compression =
            vk::PhysicalDeviceImageCompressionControlFeaturesEXT::default();
        let mut supported_maintenance =
            vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
        let mut supported = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut supported_compression)
            .push_next(&mut supported_maintenance)
            .push_next(&mut supported11)
            .push_next(&mut supported12)
            .push_next(&mut supported13)
            .push_next(&mut supported_objects)
            .push_next(&mut supported_clip)
            .push_next(&mut supported_robust)
            .push_next(&mut supported_mesh)
            .push_next(&mut supported_subgroup_flow)
            .push_next(&mut supported_clock)
            .push_next(&mut supported_atomic_float)
            .push_next(&mut supported_cooperative)
            .push_next(&mut supported_conditional)
            .push_next(&mut supported_bias)
            .push_next(&mut supported_uint8);
        // SAFETY: the chain is well formed and outlives the call.
        unsafe { instance.get_physical_device_features2(physical, &mut supported) };
        let core = supported.features;
        // Guest programs assume 32-lane warps: compute shaders require that
        // width where the driver allows it (RADV runs 64 by default).
        let mut subgroup_properties = vk::PhysicalDeviceSubgroupProperties::default();
        let mut size_control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut matrix_properties = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
        let mut object_properties = vk::PhysicalDeviceShaderObjectPropertiesEXT::default();
        let mut properties12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut properties2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup_properties)
            .push_next(&mut size_control)
            .push_next(&mut matrix_properties)
            .push_next(&mut object_properties)
            .push_next(&mut properties12);
        // SAFETY: the chain is well formed and outlives the call.
        unsafe { instance.get_physical_device_properties2(physical, &mut properties2) };
        // Modules may ask for 32-bit denormals flushed when the device does
        // that for 32 bits independently of the other widths.
        crate::shader::set_denorm_flush_32(
            properties12.shader_denorm_flush_to_zero_float32 != 0
                && matches!(
                    properties12.denorm_behavior_independence,
                    vk::ShaderFloatControlsIndependence::TYPE_32_ONLY
                        | vk::ShaderFloatControlsIndependence::ALL
                ),
        );
        // RADV before Mesa 26.1.4 releases a draw's task shaders before the
        // cache flushes pending ahead of them ("radv: fix a synchronization
        // issue with taskmesh and pending cache flushes"): the game's first
        // 3D frames stall the GPU's compute ring until the kernel resets
        // the GPU, and after a reset every later run stalls until a
        // reboot. Nothing an application records avoids it, so such a
        // driver is refused (ECHORA_ALLOW_OLD_RADV=1 runs on it anyway).
        if properties12.driver_id == vk::DriverId::MESA_RADV
            && std::env::var_os("ECHORA_ALLOW_OLD_RADV").is_none_or(|value| value != "1")
        {
            let info = properties12
                .driver_info_as_c_str()
                .ok()
                .and_then(|info| info.to_str().ok())
                .unwrap_or_default();
            if radv_too_old(info) {
                return Err(format!(
                    "{UNSUPPORTED_DRIVER}the AMD Vulkan driver here is {info:?}; Echora needs RADV from \
                     Mesa 26.1.4 or newer (older versions hang the GPU on the game's task shader draws). \
                     Update Mesa, or point VK_DRIVER_FILES at a newer RADV's ICD file"
                ));
            }
        }
        let shader_binary_version = (
            object_properties.shader_binary_uuid,
            object_properties.shader_binary_version,
        );
        let buffer_device_address = supported12.buffer_device_address != 0;
        let subgroup_32_stages = if supported13.subgroup_size_control != 0
            && (size_control.min_subgroup_size..=size_control.max_subgroup_size).contains(&32)
        {
            size_control.required_subgroup_size_stages & subgroup_properties.supported_stages
        } else {
            vk::ShaderStageFlags::empty()
        };
        let compute_subgroup_32 = subgroup_32_stages.contains(vk::ShaderStageFlags::COMPUTE);
        let (s11, s12, s13, objects) = (
            supported11,
            supported12,
            supported13,
            supported_objects.shader_object,
        );

        // SAFETY: as above.
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map_err(vk_error("vkEnumerateDeviceExtensionProperties"))?;
        let has = |wanted: &CStr| {
            extensions
                .iter()
                .any(|extension| extension.extension_name_as_c_str() == Ok(wanted))
        };
        let use_objects = objects != 0 && has(ash::ext::shader_object::NAME);
        let mut enabled_extensions = Vec::new();
        let memory_budget = has(ash::ext::memory_budget::NAME);
        if memory_budget {
            enabled_extensions.push(ash::ext::memory_budget::NAME.as_ptr());
        }
        if use_objects {
            enabled_extensions.push(ash::ext::shader_object::NAME.as_ptr());
        }
        let swapchain = has(ash::khr::swapchain::NAME);
        if swapchain {
            enabled_extensions.push(ash::khr::swapchain::NAME.as_ptr());
        }
        let swapchain_maintenance = swapchain
            && surface_maintenance
            && supported_maintenance.swapchain_maintenance1 != 0
            && has(ash::ext::swapchain_maintenance1::NAME);
        if swapchain_maintenance {
            enabled_extensions.push(ash::ext::swapchain_maintenance1::NAME.as_ptr());
        }
        let depth_clip_control = use_objects
            && supported_clip.depth_clip_control != 0
            && has(ash::ext::depth_clip_control::NAME);
        if depth_clip_control {
            enabled_extensions.push(ash::ext::depth_clip_control::NAME.as_ptr());
        }
        // Guest shaders index buffers the way the console allows; reads out
        // of bounds must return zeros, not fault the GPU (a fault hangs the
        // ring and loses the device).
        let robustness2 = has(ash::ext::robustness2::NAME)
            && (supported_robust.robust_buffer_access2 != 0
                || supported_robust.null_descriptor != 0);
        if robustness2 {
            enabled_extensions.push(ash::ext::robustness2::NAME.as_ptr());
        }
        let host_import = has(ash::ext::external_memory_host::NAME)
            && std::env::var_os("ECHORA_NO_HOST_IMPORT").is_none();
        let mut host_properties = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        if host_import {
            enabled_extensions.push(ash::ext::external_memory_host::NAME.as_ptr());
            let mut properties =
                vk::PhysicalDeviceProperties2::default().push_next(&mut host_properties);
            // SAFETY: the physical device supports external host memory.
            unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
        }
        // ECHORA_NO_DMA_BUF (diagnostic): guest buffers are copied instead.
        let dma_buf_import = cfg!(target_os = "linux")
            && has(ash::khr::external_memory_fd::NAME)
            && has(ash::ext::external_memory_dma_buf::NAME)
            && std::env::var_os("ECHORA_NO_DMA_BUF").is_none();
        if dma_buf_import {
            enabled_extensions.push(ash::khr::external_memory_fd::NAME.as_ptr());
            enabled_extensions.push(ash::ext::external_memory_dma_buf::NAME.as_ptr());
        }
        // Task and mesh pipelines draw through shader objects of those stages.
        let mesh_shader = use_objects
            && supported_mesh.task_shader != 0
            && supported_mesh.mesh_shader != 0
            && has(ash::ext::mesh_shader::NAME);
        let mut mesh_limits = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        if mesh_shader {
            enabled_extensions.push(ash::ext::mesh_shader::NAME.as_ptr());
            let mut query = vk::PhysicalDeviceProperties2::default().push_next(&mut mesh_limits);
            // SAFETY: this physical device supports EXT_mesh_shader.
            unsafe { instance.get_physical_device_properties2(physical, &mut query) };
        }
        // ECHORA_HANG_MARKERS=<file> (debugging): a marker after each
        // labelled piece of work names the one a GPU stall stopped in.
        let buffer_marker =
            std::env::var_os("ECHORA_HANG_MARKERS").is_some() && has(ash::amd::buffer_marker::NAME);
        if buffer_marker {
            enabled_extensions.push(ash::amd::buffer_marker::NAME.as_ptr());
        }
        // ECHORA_DEPTH_COMPRESSION=0 (debugging): depth targets without the
        // driver's compression, to tell a stall in it from one in the work.
        let uncompressed_depth = std::env::var_os("ECHORA_DEPTH_COMPRESSION")
            .is_some_and(|value| value == "0")
            && supported_compression.image_compression_control != 0
            && has(ash::ext::image_compression_control::NAME);
        if uncompressed_depth {
            enabled_extensions.push(ash::ext::image_compression_control::NAME.as_ptr());
        }
        // Said either way when asked for: off silently without the extension.
        if std::env::var_os("ECHORA_DEPTH_COMPRESSION").is_some() {
            eprintln!("gpu: depth targets uncompressed: {uncompressed_depth}");
        }
        let conditional_rendering = supported_conditional.conditional_rendering != 0
            && has(ash::ext::conditional_rendering::NAME);
        if conditional_rendering {
            enabled_extensions.push(ash::ext::conditional_rendering::NAME.as_ptr());
        }
        // 8-bit index buffers bound as they are (GPU-written ones read in
        // place, without waiting to widen them on the CPU).
        let uint8_extension = [
            ash::khr::index_type_uint8::NAME,
            ash::ext::index_type_uint8::NAME,
        ]
        .into_iter()
        .find(|name| has(name))
        .filter(|_| supported_uint8.index_type_uint8 != 0);
        let index_type_uint8 = uint8_extension.is_some();
        if let Some(name) = uint8_extension {
            enabled_extensions.push(name.as_ptr());
        }
        let depth_bias_control = supported_bias.depth_bias_control != 0
            && supported_bias.least_representable_value_force_unorm_representation != 0
            && supported_bias.depth_bias_exact != 0
            && has(ash::ext::depth_bias_control::NAME);
        if depth_bias_control {
            enabled_extensions.push(ash::ext::depth_bias_control::NAME.as_ptr());
        }
        // The guest's clock special registers (SPV_KHR_shader_clock) and
        // float atomic adds on storage (SPV_EXT_shader_atomic_float_add).
        let subgroup_uniform_control_flow =
            supported_subgroup_flow.shader_subgroup_uniform_control_flow != 0
                && subgroup_properties
                    .supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && has(ash::khr::shader_subgroup_uniform_control_flow::NAME);
        if subgroup_uniform_control_flow {
            enabled_extensions.push(ash::khr::shader_subgroup_uniform_control_flow::NAME.as_ptr());
        }
        let subgroup_clock =
            supported_clock.shader_subgroup_clock != 0 && has(ash::khr::shader_clock::NAME);
        if subgroup_clock {
            enabled_extensions.push(ash::khr::shader_clock::NAME.as_ptr());
        }
        let float_atomic_add = supported_atomic_float.shader_buffer_float32_atomic_add != 0
            && has(ash::ext::shader_atomic_float::NAME);
        if float_atomic_add {
            enabled_extensions.push(ash::ext::shader_atomic_float::NAME.as_ptr());
        }
        // Guest HMMA uses the Vulkan memory model. Atomics or barriers
        // in the same module can require Device scope.
        let vulkan_device_scope =
            s12.vulkan_memory_model != 0 && s12.vulkan_memory_model_device_scope != 0;
        let cooperative_matrix = vulkan_device_scope
            && s12.shader_float16 != 0
            && matrix_properties
                .cooperative_matrix_supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            && supported_cooperative.cooperative_matrix != 0
            && has(ash::khr::cooperative_matrix::NAME);
        if cooperative_matrix {
            enabled_extensions.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        }

        let features = vk::PhysicalDeviceFeatures::default()
            .sampler_anisotropy(core.sampler_anisotropy != 0)
            .texture_compression_astc_ldr(core.texture_compression_astc_ldr != 0)
            .robust_buffer_access(core.robust_buffer_access != 0)
            .full_draw_index_uint32(core.full_draw_index_uint32 != 0)
            .occlusion_query_precise(core.occlusion_query_precise != 0)
            .fill_mode_non_solid(core.fill_mode_non_solid != 0)
            .shader_int64(core.shader_int64 != 0)
            .shader_int16(core.shader_int16 != 0)
            .shader_float64(core.shader_float64 != 0)
            .fragment_stores_and_atomics(core.fragment_stores_and_atomics != 0)
            .vertex_pipeline_stores_and_atomics(core.vertex_pipeline_stores_and_atomics != 0)
            .shader_storage_image_read_without_format(
                core.shader_storage_image_read_without_format != 0,
            )
            .shader_storage_image_write_without_format(
                core.shader_storage_image_write_without_format != 0,
            )
            .image_cube_array(core.image_cube_array != 0)
            .depth_bias_clamp(core.depth_bias_clamp != 0)
            .independent_blend(core.independent_blend != 0)
            .logic_op(core.logic_op != 0)
            .geometry_shader(core.geometry_shader != 0)
            .tessellation_shader(core.tessellation_shader != 0)
            .sample_rate_shading(core.sample_rate_shading != 0)
            .shader_clip_distance(core.shader_clip_distance != 0)
            .multi_viewport(core.multi_viewport != 0)
            .depth_clamp(core.depth_clamp != 0)
            .shader_resource_min_lod(core.shader_resource_min_lod != 0)
            .shader_image_gather_extended(core.shader_image_gather_extended != 0);
        let mut enable11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(s11.storage_buffer16_bit_access != 0)
            .uniform_and_storage_buffer16_bit_access(
                s11.uniform_and_storage_buffer16_bit_access != 0,
            )
            .shader_draw_parameters(s11.shader_draw_parameters != 0);
        let sampler_mirror_clamp_to_edge = s12.sampler_mirror_clamp_to_edge != 0;
        let mut enable12 = vk::PhysicalDeviceVulkan12Features::default()
            .sampler_mirror_clamp_to_edge(sampler_mirror_clamp_to_edge)
            .sampler_filter_minmax(s12.sampler_filter_minmax != 0)
            .storage_buffer8_bit_access(s12.storage_buffer8_bit_access != 0)
            .uniform_and_storage_buffer8_bit_access(s12.uniform_and_storage_buffer8_bit_access != 0)
            .shader_float16(s12.shader_float16 != 0)
            .shader_int8(s12.shader_int8 != 0)
            .descriptor_indexing(s12.descriptor_indexing != 0)
            .shader_sampled_image_array_non_uniform_indexing(
                s12.shader_sampled_image_array_non_uniform_indexing != 0,
            )
            .runtime_descriptor_array(s12.runtime_descriptor_array != 0)
            // The texture pool (descriptor set 1): arrays written as
            // textures are registered, partly, while work using them runs.
            .descriptor_binding_partially_bound(s12.descriptor_binding_partially_bound != 0)
            .descriptor_binding_update_unused_while_pending(
                s12.descriptor_binding_update_unused_while_pending != 0,
            )
            .descriptor_binding_sampled_image_update_after_bind(
                s12.descriptor_binding_sampled_image_update_after_bind != 0,
            )
            .descriptor_binding_storage_image_update_after_bind(
                s12.descriptor_binding_storage_image_update_after_bind != 0,
            )
            .descriptor_binding_uniform_texel_buffer_update_after_bind(
                s12.descriptor_binding_uniform_texel_buffer_update_after_bind != 0,
            )
            .scalar_block_layout(s12.scalar_block_layout != 0)
            .shader_output_viewport_index(s12.shader_output_viewport_index != 0)
            .shader_output_layer(s12.shader_output_layer != 0)
            .vulkan_memory_model(vulkan_device_scope)
            .vulkan_memory_model_device_scope(vulkan_device_scope)
            .timeline_semaphore(s12.timeline_semaphore != 0)
            .buffer_device_address(s12.buffer_device_address != 0);
        let compute_full_subgroups = s13.compute_full_subgroups != 0;
        let mut enable13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(s13.dynamic_rendering != 0)
            .synchronization2(s13.synchronization2 != 0)
            .shader_demote_to_helper_invocation(s13.shader_demote_to_helper_invocation != 0)
            .maintenance4(s13.maintenance4 != 0)
            .subgroup_size_control(s13.subgroup_size_control != 0)
            .compute_full_subgroups(compute_full_subgroups);
        let mut enable_objects =
            vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(use_objects);
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let mut device_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&enabled_extensions)
            .enabled_features(&features)
            .push_next(&mut enable11)
            .push_next(&mut enable12)
            .push_next(&mut enable13);
        let mut enable_clip =
            vk::PhysicalDeviceDepthClipControlFeaturesEXT::default().depth_clip_control(true);
        let mut enable_maintenance = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default()
            .swapchain_maintenance1(true);
        if swapchain_maintenance {
            device_info = device_info.push_next(&mut enable_maintenance);
        }
        if use_objects {
            device_info = device_info.push_next(&mut enable_objects);
        }
        if depth_clip_control {
            device_info = device_info.push_next(&mut enable_clip);
        }
        let mut enable_robust = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(supported_robust.robust_buffer_access2 != 0)
            .robust_image_access2(supported_robust.robust_image_access2 != 0)
            .null_descriptor(supported_robust.null_descriptor != 0);
        if robustness2 {
            device_info = device_info.push_next(&mut enable_robust);
        }
        let mut enable_mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .task_shader(true)
            .mesh_shader(true);
        if mesh_shader {
            device_info = device_info.push_next(&mut enable_mesh);
        }
        let mut enable_conditional = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default()
            .conditional_rendering(true);
        if conditional_rendering {
            device_info = device_info.push_next(&mut enable_conditional);
        }
        let mut enable_uint8 =
            vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default().index_type_uint8(true);
        if index_type_uint8 {
            device_info = device_info.push_next(&mut enable_uint8);
        }
        let mut enable_bias = vk::PhysicalDeviceDepthBiasControlFeaturesEXT::default()
            .depth_bias_control(true)
            .least_representable_value_force_unorm_representation(true)
            .depth_bias_exact(true);
        if depth_bias_control {
            device_info = device_info.push_next(&mut enable_bias);
        }
        let mut enable_compression =
            vk::PhysicalDeviceImageCompressionControlFeaturesEXT::default()
                .image_compression_control(true);
        if uncompressed_depth {
            device_info = device_info.push_next(&mut enable_compression);
        }
        let mut enable_subgroup_flow =
            vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default()
                .shader_subgroup_uniform_control_flow(true);
        if subgroup_uniform_control_flow {
            device_info = device_info.push_next(&mut enable_subgroup_flow);
        }
        let mut enable_clock =
            vk::PhysicalDeviceShaderClockFeaturesKHR::default().shader_subgroup_clock(true);
        if subgroup_clock {
            device_info = device_info.push_next(&mut enable_clock);
        }
        let mut enable_atomic_float = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
            .shader_buffer_float32_atomic_add(true);
        if float_atomic_add {
            device_info = device_info.push_next(&mut enable_atomic_float);
        }
        let mut enable_cooperative =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        if cooperative_matrix {
            device_info = device_info.push_next(&mut enable_cooperative);
        }
        // SAFETY: every enabled feature was reported as supported.
        let device = unsafe { instance.create_device(physical, &device_info, None) }
            .map_err(vk_error("vkCreateDevice"))?;
        // SAFETY: the family and index exist on this device.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let shader_object =
            use_objects.then(|| ash::ext::shader_object::Device::new(&instance, &device));
        let host_import =
            host_import.then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
        let dma_buf_import =
            dma_buf_import.then(|| ash::khr::external_memory_fd::Device::new(&instance, &device));
        let buffer_marker =
            buffer_marker.then(|| ash::amd::buffer_marker::Device::new(&instance, &device));
        let mesh_shader =
            mesh_shader.then(|| ash::ext::mesh_shader::Device::new(&instance, &device));
        let conditional_rendering = conditional_rendering
            .then(|| ash::ext::conditional_rendering::Device::new(&instance, &device));
        let depth_bias_control = depth_bias_control
            .then(|| ash::ext::depth_bias_control::Device::new(&instance, &device));
        let texture_pool_layout = (s12.runtime_descriptor_array != 0
            && s12.descriptor_binding_partially_bound != 0
            && s12.descriptor_binding_sampled_image_update_after_bind != 0
            && s12.descriptor_binding_storage_image_update_after_bind != 0
            && s12.descriptor_binding_uniform_texel_buffer_update_after_bind != 0
            && s12.shader_sampled_image_array_non_uniform_indexing != 0
            && robustness2
            && supported_robust.robust_buffer_access2 != 0
            && supported_robust.null_descriptor != 0)
            .then(|| texture_pool_layout(&device))
            .transpose()?;
        let cooperative_matrix = if cooperative_matrix {
            let functions = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
            // SAFETY: a live physical device with the extension.
            unsafe { functions.get_physical_device_cooperative_matrix_properties(physical) }
                .unwrap_or_default()
                .iter()
                .map(|shape| CooperativeMatrixShape {
                    m: shape.m_size,
                    n: shape.n_size,
                    k: shape.k_size,
                    a: shape.a_type,
                    b: shape.b_type,
                    c: shape.c_type,
                    result: shape.result_type,
                    saturating: shape.saturating_accumulation != 0,
                    scope: shape.scope,
                })
                .collect()
        } else {
            Vec::new()
        };
        // The per-warp scratch layout assumes exactly 32 lanes.
        let shapes = if compute_subgroup_32 || subgroup_properties.subgroup_size == 32 {
            &cooperative_matrix[..]
        } else {
            &[]
        };
        crate::shader::set_cooperative_matrix(shapes);
        Ok(Self {
            entry,
            instance,
            physical,
            device,
            queue,
            queue_family,
            memory_budget,
            timeline_semaphore: s12.timeline_semaphore != 0,
            shader_object,
            swapchain,
            swapchain_maintenance,
            depth_clip_control,
            occlusion_query_precise: core.occlusion_query_precise != 0,
            fill_mode_non_solid: core.fill_mode_non_solid != 0,
            depth_bias_clamp: core.depth_bias_clamp != 0,
            logic_op: core.logic_op != 0,
            max_sampler_anisotropy: if core.sampler_anisotropy != 0 {
                properties.limits.max_sampler_anisotropy
            } else {
                1.0
            },
            max_sampler_lod_bias: properties.limits.max_sampler_lod_bias,
            sampler_mirror_clamp_to_edge,
            sampler_filter_minmax: s12.sampler_filter_minmax != 0,
            null_descriptor: robustness2 && supported_robust.null_descriptor != 0,
            filter_minmax_image_component_mapping: properties12
                .filter_minmax_image_component_mapping
                != 0,
            texture_compression_astc_ldr: core.texture_compression_astc_ldr != 0,
            compute_subgroup_32,
            subgroup_32_stages,
            compute_full_subgroups,
            subgroup_uniform_control_flow,
            buffer_device_address,
            texture_pool_layout,
            dynamic_uniform_limit: properties.limits.max_descriptor_set_uniform_buffers_dynamic,
            uniform_offset_alignment: properties.limits.min_uniform_buffer_offset_alignment.max(1),
            storage_offset_alignment: properties.limits.min_storage_buffer_offset_alignment.max(1),
            max_storage_range: u64::from(properties.limits.max_storage_buffer_range),
            texture_pool_spares: {
                const PER_SET: u32 = TEXTURE_POOL_CAPACITY
                    * (echora_shader_abi::texture_pool::COUNT - 2)
                    + echora_shader_abi::texture_pool::SAMPLER_DESCRIPTORS
                    + 1;
                let sets = properties12.max_update_after_bind_descriptors_in_all_pools / PER_SET;
                // A fourth version lets a third rewrite in one batch proceed
                // without flushing. Rotation allocates it only under pressure.
                sets.saturating_sub(1).min(3) as usize
            },
            cooperative_matrix,
            host_import,
            host_import_alignment: host_properties.min_imported_host_pointer_alignment,
            dma_buf_import,
            buffer_marker,
            uncompressed_depth,
            mesh_shader,
            conditional_rendering,
            index_type_uint8,
            compute_groups: GroupLimits {
                axes: properties.limits.max_compute_work_group_count,
                total: None,
            },
            task_groups: GroupLimits {
                axes: mesh_limits.max_task_work_group_count,
                total: Some(mesh_limits.max_task_work_group_total_count),
            },
            mesh_groups: GroupLimits {
                axes: mesh_limits.max_mesh_work_group_count,
                total: Some(mesh_limits.max_mesh_work_group_total_count),
            },
            max_index_value: properties.limits.max_draw_indexed_index_value,
            depth_bias_control,
            shader_binary_version,
            name,
        })
    }

    /// Query the process budget and usage for each heap in Vulkan heap
    /// index order. A driver without VK_EXT_memory_budget returns None.
    /// This is a snapshot for diagnostics, so only query it on demand.
    pub fn memory_budget(&self) -> Option<Vec<HeapBudget>> {
        if !self.memory_budget {
            return None;
        }
        let mut estimates = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let properties = {
            let mut out = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut estimates);
            // SAFETY: live physical device and a writable output chain for
            // an extension advertised by the device.
            unsafe {
                self.instance
                    .get_physical_device_memory_properties2(self.physical, &mut out)
            };
            out.memory_properties
        };
        Some(heap_budgets(&properties, &estimates))
    }

    pub fn memory_properties(&self) -> vk::PhysicalDeviceMemoryProperties {
        // SAFETY: the instance and physical device are live.
        unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical)
        }
    }

    pub fn shader_objects(&self) -> Result<&ash::ext::shader_object::Device, String> {
        self.shader_object
            .as_ref()
            .ok_or_else(|| "driver lacks VK_EXT_shader_object".into())
    }

    /// Descriptor set 0 for one translated stage.
    pub fn descriptor_set_layout(
        &self,
        descriptors: &[Descriptor],
        stages: vk::ShaderStageFlags,
    ) -> Result<vk::DescriptorSetLayout, String> {
        let pairs: Vec<_> = descriptors
            .iter()
            .map(|descriptor| (*descriptor, stages))
            .collect();
        self.descriptor_set_layout_for(&pairs)
    }

    /// Descriptor set 0 for the bindings of several stages, each visible to
    /// its own stage.
    pub fn descriptor_set_layout_for(
        &self,
        descriptors: &[(Descriptor, vk::ShaderStageFlags)],
    ) -> Result<vk::DescriptorSetLayout, String> {
        self.descriptor_layout(descriptors, false)
    }

    pub(crate) fn descriptor_layout(
        &self,
        descriptors: &[(Descriptor, vk::ShaderStageFlags)],
        dynamic_uniforms: bool,
    ) -> Result<vk::DescriptorSetLayout, String> {
        let bindings: Vec<_> = descriptors
            .iter()
            .map(|(descriptor, stages)| {
                let kind = match descriptor.kind() {
                    DescriptorKind::UniformBuffer if dynamic_uniforms => {
                        vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                    }
                    DescriptorKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
                    DescriptorKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
                    DescriptorKind::TextureBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
                    DescriptorKind::ImageBuffer => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
                    DescriptorKind::Texture => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    DescriptorKind::Image => vk::DescriptorType::STORAGE_IMAGE,
                };
                // Buffers occupy one binding per element; the others are
                // arrays at a single binding.
                let count = match descriptor.kind() {
                    DescriptorKind::UniformBuffer | DescriptorKind::StorageBuffer => 1,
                    _ => descriptor.count,
                };
                vk::DescriptorSetLayoutBinding::default()
                    .binding(descriptor.binding)
                    .descriptor_type(kind)
                    .descriptor_count(count)
                    .stage_flags(*stages)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: valid create info on a live device.
        unsafe { self.device.create_descriptor_set_layout(&info, None) }
            .map_err(vk_error("vkCreateDescriptorSetLayout"))
    }

    /// Whether this translated stage should request the guest's warp width.
    pub(crate) fn require_subgroup_32(&self, translated: &Translated) -> bool {
        require_subgroup_32(self.subgroup_32_stages, translated.stage, &translated.spirv)
    }

    /// Compile one translated stage on the driver (VK_EXT_shader_object) and
    /// discard it: a check that the SPIR-V is accepted.
    pub fn check_stage(&self, translated: &Translated) -> Result<(), String> {
        let objects = self
            .shader_object
            .as_ref()
            .ok_or("driver lacks VK_EXT_shader_object")?;
        let stage = stage_flags(translated.stage);
        let layout = self.descriptor_set_layout(&translated.descriptors, stage)?;
        let mut layouts = vec![layout];
        if translated.texture_pool_bindings != 0 {
            match self.texture_pool_layout {
                Some(pool) => layouts.push(pool),
                None => {
                    // SAFETY: the layout is not used.
                    unsafe { self.device.destroy_descriptor_set_layout(layout, None) };
                    return Err("the device cannot hold the texture pool".into());
                }
            }
        }
        let next = if translated.stage == Stage::Vertex {
            vk::ShaderStageFlags::FRAGMENT
        } else {
            vk::ShaderStageFlags::empty()
        };
        let code: &[u8] = bytemuck_words(&translated.spirv);
        // Use the same subgroup width as the renderer.
        let mut subgroup_32 =
            vk::ShaderRequiredSubgroupSizeCreateInfoEXT::default().required_subgroup_size(32);
        let mut info = vk::ShaderCreateInfoEXT::default()
            .stage(stage)
            .next_stage(next)
            .code_type(vk::ShaderCodeTypeEXT::SPIRV)
            .code(code)
            .name(c"main")
            .set_layouts(&layouts);
        if translated.stage == Stage::Mesh {
            info = info.flags(vk::ShaderCreateFlagsEXT::NO_TASK_SHADER);
        }
        if self.require_subgroup_32(translated) {
            info = info.push_next(&mut subgroup_32);
            if translated.stage == Stage::Compute
                && self.compute_full_subgroups
                && whole_subgroups(&translated.spirv)
            {
                info = info.flags(vk::ShaderCreateFlagsEXT::REQUIRE_FULL_SUBGROUPS);
            }
        }
        // SAFETY: the code and layout outlive the call.
        let result = unsafe { objects.create_shaders(&[info], None) };
        // SAFETY: the layout is no longer used.
        unsafe { self.device.destroy_descriptor_set_layout(layout, None) };
        match result {
            Ok(shaders) => {
                for shader in shaders {
                    // SAFETY: created above and unused.
                    unsafe { objects.destroy_shader(shader, None) };
                }
                Ok(())
            }
            Err((shaders, error)) => {
                for shader in shaders
                    .into_iter()
                    .filter(|shader| *shader != vk::ShaderEXT::null())
                {
                    // SAFETY: as above.
                    unsafe { objects.destroy_shader(shader, None) };
                }
                Err(format!("vkCreateShadersEXT: {error}"))
            }
        }
    }
}

fn require_subgroup_32(stages: vk::ShaderStageFlags, stage: Stage, spirv: &[u32]) -> bool {
    use echora_shader::spirv::{capability, op};

    if !stages.contains(stage_flags(stage)) {
        return false;
    }
    if stage == Stage::Compute {
        return true;
    }
    // Capabilities precede the shader body. Graphics without subgroup
    // operations can use whichever width the driver would normally choose.
    const GROUP_NON_UNIFORM_QUAD: u32 = 68;
    let mut at = 5;
    while let Some(&head) = spirv.get(at) {
        if head as u16 != op::CAPABILITY || head >> 16 != 2 {
            break;
        }
        if spirv.get(at + 1).is_some_and(|cap| {
            (capability::GROUP_NON_UNIFORM..=GROUP_NON_UNIFORM_QUAD).contains(cap)
        }) {
            return true;
        }
        at += 2;
    }
    false
}

/// Whether a compute program's workgroups split into whole 32-lane
/// subgroups (its LocalSize x is a multiple of 32), so it may be created
/// with REQUIRE_FULL_SUBGROUPS: every lane of a guest warp is then active,
/// as warp-wide operations (subgroup shuffles, cooperative matrices)
/// assume.
pub(crate) fn whole_subgroups(spirv: &[u32]) -> bool {
    const OP_EXECUTION_MODE: u32 = 16;
    const LOCAL_SIZE: u32 = 17;
    let mut at = 5;
    while let Some(&first) = spirv.get(at) {
        let (count, opcode) = ((first >> 16) as usize, first & 0xffff);
        if count == 0 {
            return false;
        }
        if opcode == OP_EXECUTION_MODE && spirv.get(at + 2) == Some(&LOCAL_SIZE) {
            return spirv.get(at + 3).is_some_and(|x| *x != 0 && x % 32 == 0);
        }
        at += count;
    }
    false
}

/// One shape the device's cooperative matrices multiply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CooperativeMatrixShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: vk::ComponentTypeKHR,
    pub b: vk::ComponentTypeKHR,
    pub c: vk::ComponentTypeKHR,
    pub result: vk::ComponentTypeKHR,
    pub saturating: bool,
    pub scope: vk::ScopeKHR,
}

impl CooperativeMatrixShape {
    /// One non-saturating guest matrix multiply, padded to 16 columns.
    pub fn supports_hmma(&self, accumulator: vk::ComponentTypeKHR) -> bool {
        use vk::ComponentTypeKHR as T;
        (self.m, self.n, self.k) == (16, 16, 16)
            && (self.a, self.b) == (T::FLOAT16, T::FLOAT16)
            && (self.c, self.result) == (accumulator, accumulator)
            && self.scope == vk::ScopeKHR::SUBGROUP
            && !self.saturating
    }
}

pub use echora_shader_abi::{SAMPLER_POOL_CAPACITY, TEXTURE_POOL_CAPACITY};

/// The set layout of `echora_shader_abi::texture_pool`: arrays updated
/// after bind and partially bound, for every stage.
fn texture_pool_layout(device: &ash::Device) -> Result<vk::DescriptorSetLayout, String> {
    use echora_shader_abi::texture_pool as pool;
    let kind = |binding| match binding {
        pool::SAMPLERS => vk::DescriptorType::SAMPLER,
        pool::SAMPLED_BUFFER => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        pool::STORAGE_2D | pool::STORAGE_3D => vk::DescriptorType::STORAGE_IMAGE,
        pool::FLAGS => vk::DescriptorType::STORAGE_BUFFER,
        _ => vk::DescriptorType::SAMPLED_IMAGE,
    };
    let bindings: Vec<_> = (0..pool::COUNT)
        .map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(kind(binding))
                .descriptor_count(match binding {
                    pool::SAMPLERS => pool::SAMPLER_DESCRIPTORS,
                    pool::FLAGS => 1,
                    _ => TEXTURE_POOL_CAPACITY,
                })
                .stage_flags(vk::ShaderStageFlags::ALL)
        })
        .collect();
    // The flags buffer is written once, when the set is made.
    let flags: Vec<_> = (0..pool::COUNT)
        .map(|binding| {
            if binding == pool::FLAGS {
                vk::DescriptorBindingFlags::empty()
            } else {
                vk::DescriptorBindingFlags::PARTIALLY_BOUND
                    | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
                    | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING
            }
        })
        .collect();
    let mut binding_flags =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
    let info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
        .bindings(&bindings)
        .push_next(&mut binding_flags);
    // SAFETY: valid create info on a live device; destroyed with the Gpu.
    unsafe { device.create_descriptor_set_layout(&info, None) }
        .map_err(vk_error("vkCreateDescriptorSetLayout (texture pool)"))
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: nothing created from the device outlives it.
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Some(layout) = self.texture_pool_layout {
                self.device.destroy_descriptor_set_layout(layout, None);
            }
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

pub fn stage_flags(stage: Stage) -> vk::ShaderStageFlags {
    match stage {
        Stage::Vertex => vk::ShaderStageFlags::VERTEX,
        Stage::TessControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        Stage::TessEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        Stage::Geometry => vk::ShaderStageFlags::GEOMETRY,
        Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        Stage::Compute => vk::ShaderStageFlags::COMPUTE,
        Stage::Task => vk::ShaderStageFlags::TASK_EXT,
        Stage::Mesh => vk::ShaderStageFlags::MESH_EXT,
    }
}

fn bytemuck_words(words: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and u8 has alignment 1.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) }
}

/// Whether a Mesa driver of this `driver_info` ("Mesa 25.2.8-1ubuntu1",
/// "Mesa 26.3.0-devel (git-...)") is older than 26.1.4, the first RADV
/// that orders task shaders after pending cache flushes. A version that
/// cannot be read is not refused.
fn radv_too_old(driver_info: &str) -> bool {
    let version: Vec<u32> = driver_info
        .trim_start_matches("Mesa ")
        .split(|character: char| !character.is_ascii_digit())
        .take(3)
        .map_while(|part| part.parse().ok())
        .collect();
    match version[..] {
        [major, minor, patch] => (major, minor, patch) < (26, 1, 4),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workgroup_limits_check_each_axis_and_the_mesh_product() {
        let limits = GroupLimits {
            axes: [u32::MAX, 32, 4],
            total: Some(512),
        };
        assert!(limits.check([4, 32, 4]).is_ok());
        assert!(limits.check([5, 32, 4]).is_err());
        assert!(limits.check([1, 33, 1]).is_err());
        assert!(limits.check([1, 1, 5]).is_err());
        assert!(limits.check([1 << 31, 2, 1]).is_err());
        assert!(limits.check([1 << 31, 2, 0]).is_ok());
        let compute = GroupLimits {
            total: None,
            ..limits
        };
        assert!(compute.check([1 << 31, 2, 1]).is_ok());
    }

    #[test]
    fn budget_entries_preserve_heap_order_and_overcommit() {
        let mut properties = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: 2,
            ..Default::default()
        };
        properties.memory_heaps[0].size = 4096;
        properties.memory_heaps[1].size = 8192;
        properties.memory_heaps[1].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        let mut estimates = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        estimates.heap_budget[..2].copy_from_slice(&[2048, 6000]);
        estimates.heap_usage[..2].copy_from_slice(&[512, 7000]);
        assert_eq!(
            heap_budgets(&properties, &estimates),
            [
                HeapBudget {
                    device_local: false,
                    size: 4096,
                    budget: 2048,
                    usage: 512
                },
                HeapBudget {
                    device_local: true,
                    size: 8192,
                    budget: 6000,
                    usage: 7000
                },
            ]
        );
    }

    #[test]
    fn memory_budget_covers_the_physical_device_heaps() {
        if std::env::var_os("ECHORA_GPU").is_none() {
            return;
        }
        let gpu = Gpu::new().unwrap();
        let Some(heaps) = gpu.memory_budget() else {
            return;
        };
        let properties = gpu.memory_properties();
        assert_eq!(heaps.len(), properties.memory_heap_count as usize);
        for (heap, mem) in heaps.iter().zip(&properties.memory_heaps) {
            assert_eq!(heap.size, mem.size);
            assert!(heap.budget > 0 && heap.budget <= heap.size);
            assert_eq!(
                heap.device_local,
                mem.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
            );
        }
    }

    #[test]
    fn hmma_needs_the_requested_accumulator_without_saturation() {
        use vk::ComponentTypeKHR as T;
        let shape = CooperativeMatrixShape {
            m: 16,
            n: 16,
            k: 16,
            a: T::FLOAT16,
            b: T::FLOAT16,
            c: T::FLOAT32,
            result: T::FLOAT32,
            saturating: false,
            scope: vk::ScopeKHR::SUBGROUP,
        };
        assert!(shape.supports_hmma(T::FLOAT32));
        assert!(!shape.supports_hmma(T::FLOAT16));
        for unsupported in [
            CooperativeMatrixShape {
                saturating: true,
                ..shape
            },
            CooperativeMatrixShape { k: 8, ..shape },
            CooperativeMatrixShape {
                c: T::FLOAT16,
                ..shape
            },
            CooperativeMatrixShape {
                scope: vk::ScopeKHR::WORKGROUP,
                ..shape
            },
        ] {
            assert!(!unsupported.supports_hmma(T::FLOAT32));
        }
    }

    #[test]
    fn graphics_request_32_lanes_only_for_supported_subgroup_stages() {
        use echora_shader::spirv::{capability, op};

        let mut words = vec![0; 5];
        let declare = (2 << 16) | u32::from(op::CAPABILITY);
        words.extend([declare, capability::SHADER]);
        let stages = vk::ShaderStageFlags::COMPUTE
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::MESH_EXT;
        assert!(!require_subgroup_32(stages, Stage::Fragment, &words));
        assert!(!require_subgroup_32(stages, Stage::Mesh, &words));
        assert!(require_subgroup_32(stages, Stage::Compute, &words));

        words.extend([declare, capability::GROUP_NON_UNIFORM_BALLOT]);
        assert!(require_subgroup_32(stages, Stage::Fragment, &words));
        assert!(require_subgroup_32(stages, Stage::Mesh, &words));
        assert!(!require_subgroup_32(stages, Stage::Vertex, &words));
        assert!(!require_subgroup_32(
            vk::ShaderStageFlags::empty(),
            Stage::Fragment,
            &words
        ));
    }

    #[test]
    fn radv_before_the_taskmesh_flush_fix_is_too_old() {
        assert!(radv_too_old("Mesa 25.2.8-1ubuntu1~24.04.1"));
        assert!(radv_too_old("Mesa 25.2.8"));
        assert!(radv_too_old("Mesa 26.0.5"));
        assert!(radv_too_old("Mesa 26.1.3"));
        assert!(!radv_too_old("Mesa 26.1.4"));
        assert!(!radv_too_old("Mesa 26.2.7"));
        assert!(!radv_too_old("Mesa 26.3.0-devel (git-0123abc)"));
        assert!(!radv_too_old("Mesa 27.0.0"));
        // Unreadable: not refused.
        assert!(!radv_too_old(""));
        assert!(!radv_too_old("Mesa main"));
    }
}
