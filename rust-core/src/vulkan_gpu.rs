use ash::{vk, Entry};
use crate::quant::WeightMatrix;
use std::collections::HashMap;

include!(concat!(env!("OUT_DIR"), "/oryon_matvec_spv.rs"));

pub const DEFAULT_MAX_VRAM_BYTES: usize = 3usize.saturating_mul(1024 * 1024 * 1024);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightCacheKey {
    pub ptr_addr: usize,
    pub byte_len: usize,
    pub quant_tag: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchRoute {
    GpuF32,
    GpuQ8_0,
    GpuQ4_0,
    CpuNeonParallel,
}

impl DispatchRoute {
    pub fn push_format_code(self) -> Option<u32> {
        match self {
            Self::GpuF32 => Some(0),
            Self::GpuQ8_0 => Some(1),
            Self::GpuQ4_0 => Some(2),
            Self::CpuNeonParallel => None,
        }
    }
}

pub struct GpuDispatchPolicy;

impl GpuDispatchPolicy {
    /// Routes F32, packed Q8_0, and packed Q4_0 directly to persistent GPU storage buffers,
    /// while sending K-quants (Q4_K / Q6_K and mmap variants) straight to ARM64 NEON CPU
    /// to avoid 7x F32 dequantization heap blowups.
    pub fn route(matrix: &WeightMatrix) -> DispatchRoute {
        match matrix {
            WeightMatrix::F32 { .. } | WeightMatrix::F32Mmap { .. } => DispatchRoute::GpuF32,
            WeightMatrix::Q8_0 { cols, .. } if *cols > 0 && *cols % 32 == 0 => DispatchRoute::GpuQ8_0,
            WeightMatrix::Q4_0 { cols, .. } if *cols > 0 && *cols % 32 == 0 => DispatchRoute::GpuQ4_0,
            _ => DispatchRoute::CpuNeonParallel,
        }
    }

    pub fn weight_cache_key(matrix: &WeightMatrix) -> Option<WeightCacheKey> {
        let rows = matrix.rows();
        let cols = matrix.cols();
        if rows == 0 || cols == 0 {
            return None;
        }
        match matrix {
            WeightMatrix::F32 { data, .. } => {
                let elems = rows.checked_mul(cols)?;
                let byte_len = elems.checked_mul(4)?;
                if data.len() < elems {
                    return None;
                }
                Some(WeightCacheKey {
                    ptr_addr: data.as_ptr() as usize,
                    byte_len,
                    quant_tag: 0,
                })
            }
            WeightMatrix::F32Mmap { mmap, offset, .. } => {
                let elems = rows.checked_mul(cols)?;
                let byte_len = elems.checked_mul(4)?;
                let end = offset.checked_add(byte_len)?;
                mmap.get(*offset..end)?;
                Some(WeightCacheKey {
                    ptr_addr: (mmap.as_ptr() as usize).wrapping_add(*offset),
                    byte_len,
                    quant_tag: 0,
                })
            }
            WeightMatrix::Q8_0 { scales, quants, .. } => {
                let blocks_per_row = cols / 32;
                let req_quants = rows.checked_mul(cols)?;
                let req_scales = rows.checked_mul(blocks_per_row)?;
                if quants.len() < req_quants || scales.len() < req_scales {
                    return None;
                }
                let byte_len = req_quants.checked_add(req_scales.checked_mul(4)?)?;
                Some(WeightCacheKey {
                    ptr_addr: quants.as_ptr() as usize,
                    byte_len,
                    quant_tag: 1,
                })
            }
            WeightMatrix::Q4_0 { scales, packed, .. } => {
                let blocks_per_row = cols / 32;
                let packed_per_row = cols / 2;
                let req_packed = rows.checked_mul(packed_per_row)?;
                let req_scales = rows.checked_mul(blocks_per_row)?;
                if packed.len() < req_packed || scales.len() < req_scales {
                    return None;
                }
                let byte_len = req_packed.checked_add(req_scales.checked_mul(4)?)?;
                Some(WeightCacheKey {
                    ptr_addr: packed.as_ptr() as usize,
                    byte_len,
                    quant_tag: 2,
                })
            }
            _ => None,
        }
    }
}

struct ResidentEntry<H> {
    handle: H,
    vram_bytes: usize,
    last_used: u64,
}

/// Deterministic LRU registry tracking device-local resident weight buffers up to `max_vram_bytes`.
pub struct PersistentBufferRegistry<H> {
    max_vram_bytes: usize,
    used_vram_bytes: usize,
    access_seq: u64,
    entries: HashMap<WeightCacheKey, ResidentEntry<H>>,
    pub upload_count: u64,
    pub hit_count: u64,
    pub eviction_count: u64,
}

impl<H> PersistentBufferRegistry<H> {
    pub fn new(max_vram_bytes: usize) -> Self {
        Self {
            max_vram_bytes,
            used_vram_bytes: 0,
            access_seq: 0,
            entries: HashMap::new(),
            upload_count: 0,
            hit_count: 0,
            eviction_count: 0,
        }
    }

    pub fn used_vram_bytes(&self) -> usize {
        self.used_vram_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get_or_upload_with<F, D, E>(
        &mut self,
        key: WeightCacheKey,
        vram_bytes: usize,
        upload: F,
        mut destroy: D,
    ) -> Result<&H, E>
    where
        F: FnOnce() -> Result<H, E>,
        D: FnMut(H),
    {
        if self.entries.contains_key(&key) {
            self.access_seq = self.access_seq.saturating_add(1);
            self.hit_count = self.hit_count.saturating_add(1);
            let entry = self.entries.get_mut(&key).unwrap();
            entry.last_used = self.access_seq;
            return Ok(&self.entries.get(&key).unwrap().handle);
        }

        while !self.entries.is_empty()
            && self.used_vram_bytes.saturating_add(vram_bytes) > self.max_vram_bytes
        {
            let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&lru_key) {
                self.used_vram_bytes = self.used_vram_bytes.saturating_sub(evicted.vram_bytes);
                self.eviction_count = self.eviction_count.saturating_add(1);
                destroy(evicted.handle);
            }
        }

        let handle = upload()?;
        self.access_seq = self.access_seq.saturating_add(1);
        self.upload_count = self.upload_count.saturating_add(1);
        self.used_vram_bytes = self.used_vram_bytes.saturating_add(vram_bytes);
        self.entries.insert(
            key,
            ResidentEntry {
                handle,
                vram_bytes,
                last_used: self.access_seq,
            },
        );
        Ok(&self.entries.get(&key).unwrap().handle)
    }

    pub fn drain_with<D>(&mut self, mut destroy: D)
    where
        D: FnMut(H),
    {
        for (_, entry) in self.entries.drain() {
            destroy(entry.handle);
        }
        self.used_vram_bytes = 0;
    }
}

pub struct ResidentGpuWeight {
    w_buf: vk::Buffer,
    w_mem: vk::DeviceMemory,
    w_bytes: usize,
    s_buf: Option<vk::Buffer>,
    s_mem: Option<vk::DeviceMemory>,
    s_bytes: usize,
}

struct ScratchIoBuffers {
    x_buf: vk::Buffer,
    x_mem: vk::DeviceMemory,
    cap_x: usize,
    y_buf: vk::Buffer,
    y_mem: vk::DeviceMemory,
    cap_y: usize,
    dummy_s_buf: vk::Buffer,
    dummy_s_mem: vk::DeviceMemory,
}

pub struct VulkanGpu {
    pub available: bool,
    pub name: String,
    initialized: bool,
    pipeline_ready: bool,
    poisoned: bool,
    max_storage_buffer_range: u64,
    max_memory_allocation_size: u64,
    max_workgroup_count_x: u32,
    instance: Option<ash::Instance>,
    device: Option<ash::Device>,
    physical: Option<vk::PhysicalDevice>,
    queue: Option<vk::Queue>,
    queue_family: Option<u32>,
    command_pool: Option<vk::CommandPool>,
    reusable_cmd: Option<vk::CommandBuffer>,
    fence: Option<vk::Fence>,
    pipeline: Option<vk::Pipeline>,
    pipeline_layout: Option<vk::PipelineLayout>,
    descriptor_set_layout: Option<vk::DescriptorSetLayout>,
    descriptor_pool: Option<vk::DescriptorPool>,
    descriptor_set: Option<vk::DescriptorSet>,
    scratch_io: Option<ScratchIoBuffers>,
    weight_registry: PersistentBufferRegistry<ResidentGpuWeight>,
    // MUST remain the final field so Drop destroys device & instance BEFORE libvulkan.so unloads.
    _entry: Option<Entry>,
}

impl Drop for VulkanGpu {
    fn drop(&mut self) {
        if let Some(device) = self.device.as_ref() {
            unsafe {
                if !self.poisoned {
                    let _ = device.device_wait_idle();
                }
                self.weight_registry
                    .drain_with(|weight| destroy_resident_weight(device, weight));
                if let Some(io) = self.scratch_io.take() {
                    destroy_scratch_io(device, io);
                }
                if let Some(fence) = self.fence.take() {
                    device.destroy_fence(fence, None);
                }
                self.reusable_cmd = None;
                if let Some(pool) = self.command_pool.take() {
                    device.destroy_command_pool(pool, None);
                }
                if let Some(pool) = self.descriptor_pool.take() {
                    device.destroy_descriptor_pool(pool, None);
                }
                if let Some(p) = self.pipeline.take() {
                    device.destroy_pipeline(p, None);
                }
                if let Some(l) = self.pipeline_layout.take() {
                    device.destroy_pipeline_layout(l, None);
                }
                if let Some(l) = self.descriptor_set_layout.take() {
                    device.destroy_descriptor_set_layout(l, None);
                }
                device.destroy_device(None);
            }
        }
        if let Some(instance) = self.instance.take() {
            unsafe {
                instance.destroy_instance(None);
            }
        }
        // Explicitly keep `_entry` alive until after device and instance are destroyed.
        let _ = self._entry.take();
    }
}

unsafe fn destroy_resident_weight(device: &ash::Device, weight: ResidentGpuWeight) {
    device.destroy_buffer(weight.w_buf, None);
    device.free_memory(weight.w_mem, None);
    if let Some(sb) = weight.s_buf {
        device.destroy_buffer(sb, None);
    }
    if let Some(sm) = weight.s_mem {
        device.free_memory(sm, None);
    }
}

unsafe fn destroy_scratch_io(device: &ash::Device, io: ScratchIoBuffers) {
    device.destroy_buffer(io.x_buf, None);
    device.free_memory(io.x_mem, None);
    device.destroy_buffer(io.y_buf, None);
    device.free_memory(io.y_mem, None);
    device.destroy_buffer(io.dummy_s_buf, None);
    device.free_memory(io.dummy_s_mem, None);
}

impl VulkanGpu {
    pub fn probe() -> Self {
        let entry = match unsafe { Entry::load() } {
            Ok(entry) => entry,
            Err(_) => return unavailable("Vulkan unavailable"),
        };
        let app_info = vk::ApplicationInfo::default()
            .application_name(c"oryon-lm")
            .api_version(vk::API_VERSION_1_1);
        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = match unsafe { entry.create_instance(&create_info, None) } {
            Ok(instance) => instance,
            Err(_) => return unavailable("Vulkan instance unavailable"),
        };
        let devices = match unsafe { instance.enumerate_physical_devices() } {
            Ok(devices) => devices,
            Err(_) => {
                unsafe { instance.destroy_instance(None) };
                return unavailable("No Vulkan physical device");
            }
        };

        let mut best: Option<(usize, vk::PhysicalDeviceProperties)> = None;
        for (index, device) in devices.iter().enumerate() {
            let props = unsafe { instance.get_physical_device_properties(*device) };
            if props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
                || props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU
            {
                if best.is_none() || index < best.as_ref().unwrap().0 {
                    best = Some((index, props));
                }
            }
        }
        match best {
            Some((device_index, props)) => {
                let name = String::from_utf8_lossy(
                    &props
                        .device_name
                        .iter()
                        .map(|&b| b as u8)
                        .take_while(|&b| b != 0)
                        .collect::<Vec<_>>(),
                )
                .trim()
                .to_string();
                if name.is_empty() {
                    unsafe { instance.destroy_instance(None) };
                    unavailable("Vulkan GPU")
                } else {
                    init_compute(entry, instance, devices[device_index], &props, name)
                }
            }
            None => {
                unsafe { instance.destroy_instance(None) };
                unavailable("No Vulkan GPU")
            }
        }
    }

    pub fn has_vulkan_gpu(&self) -> bool {
        self.available
    }

    pub fn gpu_name(&self) -> &str {
        &self.name
    }

    pub fn cache_stats(&self) -> (u64, u64, u64, usize) {
        (
            self.weight_registry.upload_count,
            self.weight_registry.hit_count,
            self.weight_registry.eviction_count,
            self.weight_registry.used_vram_bytes(),
        )
    }

    pub fn dispatch_matvec(
        &mut self,
        matrix: &WeightMatrix,
        input: &[f32],
        output: &mut [f32],
    ) -> bool {
        if !self.available
            || !self.initialized
            || !self.pipeline_ready
            || self.poisoned
            || matrix.rows() < 256
            || matrix.cols() == 0
            || input.len() != matrix.cols()
            || output.len() != matrix.rows()
        {
            return false;
        }
        let route = GpuDispatchPolicy::route(matrix);
        let Some(format_code) = route.push_format_code() else {
            return false;
        };
        let Some(key) = GpuDispatchPolicy::weight_cache_key(matrix) else {
            return false;
        };

        let rows = matrix.rows();
        let cols = matrix.cols();
        let Some(x_bytes) = input.len().checked_mul(4) else {
            return false;
        };
        let Some(y_bytes) = output.len().checked_mul(4) else {
            return false;
        };
        let max_buf_range = self.max_storage_buffer_range.min(self.max_memory_allocation_size);
        let dispatch_groups_x = ((rows as u32).saturating_add(63)) / 64;
        if (x_bytes.max(y_bytes).max(64).next_multiple_of(64) as u64) > max_buf_range
            || dispatch_groups_x > self.max_workgroup_count_x
        {
            return false;
        }

        let (
            Some(instance),
            Some(device),
            Some(physical),
            Some(queue),
            Some(cmd),
            Some(fence),
            Some(set),
            Some(pipeline),
            Some(layout),
        ) = (
            self.instance.as_ref(),
            self.device.as_ref(),
            self.physical,
            self.queue,
            self.reusable_cmd,
            self.fence,
            self.descriptor_set,
            self.pipeline,
            self.pipeline_layout,
        ) else {
            return false;
        };

        // Ensure scratch I/O buffers (`x_buf`, `y_buf`, `dummy_s_buf`) fit current vectors.
        let need_io_alloc = match self.scratch_io.as_ref() {
            None => true,
            Some(io) => io.cap_x < x_bytes || io.cap_y < y_bytes,
        };
        if need_io_alloc {
            let new_x = self
                .scratch_io
                .as_ref()
                .map(|io| io.cap_x.max(x_bytes))
                .unwrap_or(x_bytes);
            let new_y = self
                .scratch_io
                .as_ref()
                .map(|io| io.cap_y.max(y_bytes))
                .unwrap_or(y_bytes);
            if let Some(old_io) = self.scratch_io.take() {
                unsafe {
                    let _ = device.device_wait_idle();
                    destroy_scratch_io(device, old_io);
                }
            }
            match allocate_scratch_io(instance, device, physical, new_x, new_y, self.max_memory_allocation_size) {
                Ok(io) => self.scratch_io = Some(io),
                Err(_) => return false,
            }
        }
        let Some(io) = self.scratch_io.as_ref() else {
            return false;
        };

        // Resolve or upload weight buffers ONCE into persistent GPU storage memory.
        let max_alloc_sz = self.max_memory_allocation_size;
        let resident_res = self.weight_registry.get_or_upload_with(
            key,
            key.byte_len,
            || {
                upload_weight_to_gpu(
                    instance,
                    device,
                    physical,
                    queue,
                    cmd,
                    fence,
                    matrix,
                    max_buf_range,
                    max_alloc_sz,
                )
            },
            |evicted| unsafe {
                let _ = device.device_wait_idle();
                destroy_resident_weight(device, evicted);
            },
        );
        let Ok(weight) = resident_res else {
            return false;
        };

        unsafe {
            let Ok(x_ptr) = device.map_memory(
                io.x_mem,
                0,
                x_bytes as u64,
                vk::MemoryMapFlags::empty(),
            ) else {
                return false;
            };
            // SAFETY: `x_mem` was allocated for at least `x_bytes` (`input.len() * 4`) bytes of f32.
            std::ptr::copy_nonoverlapping(input.as_ptr(), x_ptr.cast(), input.len());
            device.unmap_memory(io.x_mem);

            let (s_buf_handle, s_range) = match weight.s_buf {
                Some(sb) if weight.s_bytes > 0 => (sb, weight.s_bytes.max(64).next_multiple_of(64) as u64),
                _ => (io.dummy_s_buf, 64u64),
            };
            let w_range = weight.w_bytes.max(64).next_multiple_of(64) as u64;

            let x_info = vk::DescriptorBufferInfo::default()
                .buffer(io.x_buf)
                .offset(0)
                .range(x_bytes.max(64).next_multiple_of(64) as u64);
            let w_info = vk::DescriptorBufferInfo::default()
                .buffer(weight.w_buf)
                .offset(0)
                .range(w_range);
            let s_info = vk::DescriptorBufferInfo::default()
                .buffer(s_buf_handle)
                .offset(0)
                .range(s_range);
            let y_info = vk::DescriptorBufferInfo::default()
                .buffer(io.y_buf)
                .offset(0)
                .range(y_bytes.max(64).next_multiple_of(64) as u64);
            let desc_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&x_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&w_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&s_info)),
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&y_info)),
            ];
            device.update_descriptor_sets(&desc_writes, &[]);

            if device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .is_err()
            {
                return false;
            }
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            if device.begin_command_buffer(cmd, &begin).is_err() {
                return false;
            }
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                std::slice::from_ref(&set),
                &[],
            );
            let push = [rows as u32, cols as u32, format_code];
            // SAFETY: `[u32; 3]` is tightly packed 12 bytes matching PushConstantRange size 12.
            let push_bytes = std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), push.len() * 4);
            device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, push_bytes);
            device.cmd_dispatch(cmd, dispatch_groups_x, 1, 1);
            if device.end_command_buffer(cmd).is_err() {
                return false;
            }

            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            if device
                .queue_submit(queue, std::slice::from_ref(&submit), fence)
                .is_err()
            {
                return false;
            }
            if device
                .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)
                .is_err()
            {
                self.poisoned = true;
                self.available = false;
                self.pipeline_ready = false;
                return false;
            }
            if device.reset_fences(std::slice::from_ref(&fence)).is_err() {
                self.poisoned = true;
                self.available = false;
                self.pipeline_ready = false;
                return false;
            }

            let Ok(y_ptr) = device.map_memory(
                io.y_mem,
                0,
                y_bytes as u64,
                vk::MemoryMapFlags::empty(),
            ) else {
                return false;
            };
            // SAFETY: `y_mem` holds `output.len()` f32 results written by the completed compute shader.
            std::ptr::copy_nonoverlapping(y_ptr.cast::<f32>(), output.as_mut_ptr(), output.len());
            device.unmap_memory(io.y_mem);
        }
        true
    }
}

fn unavailable(reason: &str) -> VulkanGpu {
    VulkanGpu {
        available: false,
        name: reason.to_string(),
        initialized: false,
        pipeline_ready: false,
        poisoned: false,
        max_storage_buffer_range: 0,
        max_memory_allocation_size: 0,
        max_workgroup_count_x: 0,
        instance: None,
        device: None,
        physical: None,
        queue: None,
        queue_family: None,
        command_pool: None,
        reusable_cmd: None,
        fence: None,
        pipeline: None,
        pipeline_layout: None,
        descriptor_set_layout: None,
        descriptor_pool: None,
        descriptor_set: None,
        scratch_io: None,
        weight_registry: PersistentBufferRegistry::new(DEFAULT_MAX_VRAM_BYTES),
        _entry: None,
    }
}

fn init_compute(
    entry: Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    props: &vk::PhysicalDeviceProperties,
    name: String,
) -> VulkanGpu {
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let queue_family = match families
        .iter()
        .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
    {
        Some(index) => index as u32,
        None => {
            unsafe { instance.destroy_instance(None) };
            drop(entry);
            return unavailable("No Vulkan compute queue");
        }
    };
    let priorities = [1.0f32];
    let queue_info = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(&priorities);
    let device_info =
        vk::DeviceCreateInfo::default().queue_create_infos(std::slice::from_ref(&queue_info));
    let device = match unsafe { instance.create_device(physical, &device_info, None) } {
        Ok(device) => device,
        Err(_) => {
            unsafe { instance.destroy_instance(None) };
            drop(entry);
            return unavailable("Vulkan compute device unavailable");
        }
    };
    let queue = unsafe { device.get_device_queue(queue_family, 0) };

    let max_storage_buffer_range = (props.limits.max_storage_buffer_range as u64).max(64);
    let max_workgroup_count_x = props.limits.max_compute_work_group_count[0];
    let max_memory_allocation_size = (DEFAULT_MAX_VRAM_BYTES as u64).min(max_storage_buffer_range);

    let mut gpu = VulkanGpu {
        available: false,
        name,
        initialized: false,
        pipeline_ready: false,
        poisoned: false,
        max_storage_buffer_range,
        max_memory_allocation_size,
        max_workgroup_count_x,
        instance: Some(instance),
        device: Some(device),
        physical: Some(physical),
        queue: Some(queue),
        queue_family: Some(queue_family),
        command_pool: None,
        reusable_cmd: None,
        fence: None,
        pipeline: None,
        pipeline_layout: None,
        descriptor_set_layout: None,
        descriptor_pool: None,
        descriptor_set: None,
        scratch_io: None,
        weight_registry: PersistentBufferRegistry::new(DEFAULT_MAX_VRAM_BYTES),
        _entry: Some(entry),
    };
    if init_pipeline(&mut gpu).is_ok() {
        gpu.pipeline_ready = true;
        gpu.initialized = true;
        gpu.available = true;
        gpu
    } else {
        drop(gpu);
        unavailable("Vulkan compute pipeline unavailable")
    }
}

fn init_pipeline(gpu: &mut VulkanGpu) -> Result<(), vk::Result> {
    let device = gpu
        .device
        .as_ref()
        .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;
    let module_info = vk::ShaderModuleCreateInfo::default().code(MATVEC_SPIRV);
    let module = unsafe { device.create_shader_module(&module_info, None)? };

    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];
    let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    let set_layout = match unsafe { device.create_descriptor_set_layout(&set_info, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe { device.destroy_shader_module(module, None) };
            return Err(e);
        }
    };

    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(12);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&set_layout))
        .push_constant_ranges(std::slice::from_ref(&push_range));
    let pipeline_layout = match unsafe { device.create_pipeline_layout(&layout_info, None) } {
        Ok(l) => l,
        Err(e) => {
            unsafe {
                device.destroy_descriptor_set_layout(set_layout, None);
                device.destroy_shader_module(module, None);
            }
            return Err(e);
        }
    };

    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let compute = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline_layout);
    let pipeline = match unsafe {
        device.create_compute_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&compute),
            None,
        )
    } {
        Ok(pipes) => {
            unsafe { device.destroy_shader_module(module, None) };
            pipes[0]
        }
        Err((_, e)) => {
            unsafe {
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(set_layout, None);
                device.destroy_shader_module(module, None);
            }
            return Err(e);
        }
    };

    let pool_sizes = [vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(4)];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .pool_sizes(&pool_sizes)
        .max_sets(1);
    let descriptor_pool = match unsafe { device.create_descriptor_pool(&pool_info, None) } {
        Ok(p) => p,
        Err(e) => {
            unsafe {
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(set_layout, None);
            }
            return Err(e);
        }
    };

    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(std::slice::from_ref(&set_layout));
    let descriptor_set = match unsafe { device.allocate_descriptor_sets(&alloc_info) } {
        Ok(sets) => sets[0],
        Err(e) => {
            unsafe {
                device.destroy_descriptor_pool(descriptor_pool, None);
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(set_layout, None);
            }
            return Err(e);
        }
    };

    let queue_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(gpu.queue_family.unwrap_or(0))
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    let command_pool = match unsafe { device.create_command_pool(&queue_info, None) } {
        Ok(cp) => cp,
        Err(e) => {
            unsafe {
                device.destroy_descriptor_pool(descriptor_pool, None);
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(set_layout, None);
            }
            return Err(e);
        }
    };

    let cmd_alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let reusable_cmd = match unsafe { device.allocate_command_buffers(&cmd_alloc) } {
        Ok(cmds) => cmds[0],
        Err(e) => {
            unsafe {
                device.destroy_command_pool(command_pool, None);
                device.destroy_descriptor_pool(descriptor_pool, None);
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(set_layout, None);
            }
            return Err(e);
        }
    };

    let fence_info = vk::FenceCreateInfo::default();
    let fence = match unsafe { device.create_fence(&fence_info, None) } {
        Ok(f) => f,
        Err(e) => {
            unsafe {
                device.destroy_command_pool(command_pool, None);
                device.destroy_descriptor_pool(descriptor_pool, None);
                device.destroy_pipeline(pipeline, None);
                device.destroy_pipeline_layout(pipeline_layout, None);
                device.destroy_descriptor_set_layout(set_layout, None);
            }
            return Err(e);
        }
    };

    gpu.pipeline = Some(pipeline);
    gpu.pipeline_layout = Some(pipeline_layout);
    gpu.descriptor_set_layout = Some(set_layout);
    gpu.descriptor_pool = Some(descriptor_pool);
    gpu.descriptor_set = Some(descriptor_set);
    gpu.command_pool = Some(command_pool);
    gpu.reusable_cmd = Some(reusable_cmd);
    gpu.fence = Some(fence);
    Ok(())
}

fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    type_bits: u32,
    required_flags: vk::MemoryPropertyFlags,
) -> Option<u32> {
    let type_count = (props.memory_type_count as usize)
        .min(props.memory_types.len())
        .min(32);
    props.memory_types[..type_count]
        .iter()
        .enumerate()
        .find(|(index, t)| {
            (type_bits & (1u32 << *index)) != 0 && t.property_flags.contains(required_flags)
        })
        .map(|(index, _)| index as u32)
}

fn allocate_bound_buffer_with_flags(
    device: &ash::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    size_bytes: usize,
    usage: vk::BufferUsageFlags,
    preferred_flags: vk::MemoryPropertyFlags,
    max_memory_allocation_size: u64,
) -> Result<(vk::Buffer, vk::DeviceMemory), vk::Result> {
    let aligned_size = size_bytes.max(64).next_multiple_of(64) as u64;
    if aligned_size > max_memory_allocation_size {
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    let create = vk::BufferCreateInfo::default()
        .size(aligned_size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buf = unsafe { device.create_buffer(&create, None)? };
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    if req.size > max_memory_allocation_size {
        unsafe { device.destroy_buffer(buf, None) };
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    let Some(memory_type) = find_memory_type(props, req.memory_type_bits, preferred_flags) else {
        unsafe { device.destroy_buffer(buf, None) };
        return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
    };
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(memory_type);
    let mem = match unsafe { device.allocate_memory(&alloc, None) } {
        Ok(m) => m,
        Err(e) => {
            unsafe { device.destroy_buffer(buf, None) };
            return Err(e);
        }
    };
    if let Err(e) = unsafe { device.bind_buffer_memory(buf, mem, 0) } {
        unsafe {
            device.free_memory(mem, None);
            device.destroy_buffer(buf, None);
        }
        return Err(e);
    }
    Ok((buf, mem))
}

fn allocate_scratch_io(
    instance: &ash::Instance,
    device: &ash::Device,
    physical: vk::PhysicalDevice,
    cap_x: usize,
    cap_y: usize,
    max_memory_allocation_size: u64,
) -> Result<ScratchIoBuffers, vk::Result> {
    let props = unsafe { instance.get_physical_device_memory_properties(physical) };
    let cap_x = cap_x.max(64).next_multiple_of(64);
    let cap_y = cap_y.max(64).next_multiple_of(64);
    let host_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;

    let (x_buf, x_mem) = allocate_bound_buffer_with_flags(
        device,
        &props,
        cap_x,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        host_flags,
        max_memory_allocation_size,
    )?;
    let (y_buf, y_mem) = match allocate_bound_buffer_with_flags(
        device,
        &props,
        cap_y,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        host_flags,
        max_memory_allocation_size,
    ) {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                device.destroy_buffer(x_buf, None);
                device.free_memory(x_mem, None);
            }
            return Err(e);
        }
    };
    let (dummy_s_buf, dummy_s_mem) = match allocate_bound_buffer_with_flags(
        device,
        &props,
        64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        host_flags,
        max_memory_allocation_size,
    ) {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                device.destroy_buffer(x_buf, None);
                device.free_memory(x_mem, None);
                device.destroy_buffer(y_buf, None);
                device.free_memory(y_mem, None);
            }
            return Err(e);
        }
    };
    unsafe {
        if let Ok(ptr) = device.map_memory(dummy_s_mem, 0, 64, vk::MemoryMapFlags::empty()) {
            std::ptr::write_bytes(ptr.cast::<u8>(), 0, 64);
            device.unmap_memory(dummy_s_mem);
        }
    }
    Ok(ScratchIoBuffers {
        x_buf,
        x_mem,
        cap_x,
        y_buf,
        y_mem,
        cap_y,
        dummy_s_buf,
        dummy_s_mem,
    })
}

#[allow(clippy::too_many_arguments)]
fn upload_resident_slice(
    instance: &ash::Instance,
    device: &ash::Device,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    payload: &[u8],
    max_memory_allocation_size: u64,
) -> Result<(vk::Buffer, vk::DeviceMemory), vk::Result> {
    let props = unsafe { instance.get_physical_device_memory_properties(physical) };
    let aligned_size = payload.len().max(64).next_multiple_of(64);
    let uma_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL
        | vk::MemoryPropertyFlags::HOST_VISIBLE
        | vk::MemoryPropertyFlags::HOST_COHERENT;

    // Fast path for Adreno 830 UMA: directly write into DEVICE_LOCAL | HOST_VISIBLE memory once.
    if let Ok((buf, mem)) = allocate_bound_buffer_with_flags(
        device,
        &props,
        aligned_size,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        uma_flags,
        max_memory_allocation_size,
    ) {
        unsafe {
            match device.map_memory(mem, 0, aligned_size as u64, vk::MemoryMapFlags::empty()) {
                Ok(ptr) => {
                    if aligned_size > payload.len() {
                        std::ptr::write_bytes(ptr.cast::<u8>(), 0, aligned_size);
                    }
                    std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr.cast::<u8>(), payload.len());
                    device.unmap_memory(mem);
                    return Ok((buf, mem));
                }
                Err(e) => {
                    device.destroy_buffer(buf, None);
                    device.free_memory(mem, None);
                    return Err(e);
                }
            }
        }
    }

    // Staging fallback for discrete GPUs with non-host-visible DEVICE_LOCAL VRAM.
    let host_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let staging = allocate_bound_buffer_with_flags(
        device,
        &props,
        aligned_size,
        vk::BufferUsageFlags::TRANSFER_SRC,
        host_flags,
        max_memory_allocation_size,
    );
    let dst = allocate_bound_buffer_with_flags(
        device,
        &props,
        aligned_size,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        max_memory_allocation_size,
    );
    if let (Ok((stg_buf, stg_mem)), Ok((dst_buf, dst_mem))) = (staging, dst) {
        let copy_ok = unsafe {
            let map_res = device.map_memory(stg_mem, 0, aligned_size as u64, vk::MemoryMapFlags::empty());
            if let Ok(ptr) = map_res {
                if aligned_size > payload.len() {
                    std::ptr::write_bytes(ptr.cast::<u8>(), 0, aligned_size);
                }
                std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr.cast::<u8>(), payload.len());
                device.unmap_memory(stg_mem);

                let region = vk::BufferCopy::default().size(aligned_size as u64);
                let _ = device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty());
                let begin = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                let ok = device.begin_command_buffer(cmd, &begin).is_ok() && {
                    device.cmd_copy_buffer(cmd, stg_buf, dst_buf, std::slice::from_ref(&region));
                    device.end_command_buffer(cmd).is_ok()
                        && device
                            .queue_submit(
                                queue,
                                std::slice::from_ref(
                                    &vk::SubmitInfo::default()
                                        .command_buffers(std::slice::from_ref(&cmd)),
                                ),
                                fence,
                            )
                            .is_ok()
                        && device
                            .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)
                            .is_ok()
                        && device.reset_fences(std::slice::from_ref(&fence)).is_ok()
                };
                ok
            } else {
                false
            }
        };
        unsafe {
            device.destroy_buffer(stg_buf, None);
            device.free_memory(stg_mem, None);
        }
        if copy_ok {
            return Ok((dst_buf, dst_mem));
        }
        unsafe {
            device.destroy_buffer(dst_buf, None);
            device.free_memory(dst_mem, None);
        }
    } else {
        if let Ok((b, m)) = staging {
            unsafe {
                device.destroy_buffer(b, None);
                device.free_memory(m, None);
            }
        }
        if let Ok((b, m)) = dst {
            unsafe {
                device.destroy_buffer(b, None);
                device.free_memory(m, None);
            }
        }
    }

    // Final generic HOST_VISIBLE fallback.
    let (buf, mem) = allocate_bound_buffer_with_flags(
        device,
        &props,
        aligned_size,
        vk::BufferUsageFlags::STORAGE_BUFFER,
        host_flags,
        max_memory_allocation_size,
    )?;
    unsafe {
        match device.map_memory(mem, 0, aligned_size as u64, vk::MemoryMapFlags::empty()) {
            Ok(ptr) => {
                if aligned_size > payload.len() {
                    std::ptr::write_bytes(ptr.cast::<u8>(), 0, aligned_size);
                }
                std::ptr::copy_nonoverlapping(payload.as_ptr(), ptr.cast::<u8>(), payload.len());
                device.unmap_memory(mem);
                Ok((buf, mem))
            }
            Err(e) => {
                device.destroy_buffer(buf, None);
                device.free_memory(mem, None);
                Err(e)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_weight_to_gpu(
    instance: &ash::Instance,
    device: &ash::Device,
    physical: vk::PhysicalDevice,
    queue: vk::Queue,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    matrix: &WeightMatrix,
    max_buf_range: u64,
    max_memory_allocation_size: u64,
) -> Result<ResidentGpuWeight, vk::Result> {
    let rows = matrix.rows();
    let cols = matrix.cols();
    let limit = max_buf_range.min(max_memory_allocation_size);

    match matrix {
        WeightMatrix::F32 { data, .. } => {
            let elems = rows.checked_mul(cols).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let w_bytes = elems.checked_mul(4).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            if data.len() < elems || (w_bytes as u64) > limit {
                return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
            }
            // SAFETY: `data[..elems]` is a contiguous slice of `elems` initialized `f32` values (`elems * 4` bytes).
            let raw = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), w_bytes) };
            let (w_buf, w_mem) = upload_resident_slice(
                instance, device, physical, queue, cmd, fence, raw, max_memory_allocation_size,
            )?;
            Ok(ResidentGpuWeight {
                w_buf,
                w_mem,
                w_bytes,
                s_buf: None,
                s_mem: None,
                s_bytes: 0,
            })
        }
        WeightMatrix::F32Mmap { mmap, offset, .. } => {
            let elems = rows.checked_mul(cols).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let w_bytes = elems.checked_mul(4).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let end = offset.checked_add(w_bytes).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let slice = mmap.get(*offset..end).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            if (w_bytes as u64) > limit {
                return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
            }
            let (w_buf, w_mem) = upload_resident_slice(
                instance, device, physical, queue, cmd, fence, slice, max_memory_allocation_size,
            )?;
            Ok(ResidentGpuWeight {
                w_buf,
                w_mem,
                w_bytes,
                s_buf: None,
                s_mem: None,
                s_bytes: 0,
            })
        }
        WeightMatrix::Q8_0 { scales, quants, .. } => {
            let blocks_per_row = cols / 32;
            let w_bytes = rows.checked_mul(cols).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let s_elems = rows
                .checked_mul(blocks_per_row)
                .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let s_bytes = s_elems.checked_mul(4).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            if quants.len() < w_bytes || scales.len() < s_elems || (w_bytes.max(s_bytes) as u64) > limit {
                return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
            }
            // SAFETY: `quants` and `scales` contain at least `w_bytes` and `s_elems * 4` valid bytes.
            let w_raw = unsafe { std::slice::from_raw_parts(quants.as_ptr().cast::<u8>(), w_bytes) };
            let s_raw = unsafe { std::slice::from_raw_parts(scales.as_ptr().cast::<u8>(), s_bytes) };
            let (w_buf, w_mem) = upload_resident_slice(
                instance, device, physical, queue, cmd, fence, w_raw, max_memory_allocation_size,
            )?;
            let (s_buf, s_mem) = match upload_resident_slice(
                instance, device, physical, queue, cmd, fence, s_raw, max_memory_allocation_size,
            ) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        device.destroy_buffer(w_buf, None);
                        device.free_memory(w_mem, None);
                    }
                    return Err(e);
                }
            };
            Ok(ResidentGpuWeight {
                w_buf,
                w_mem,
                w_bytes,
                s_buf: Some(s_buf),
                s_mem: Some(s_mem),
                s_bytes,
            })
        }
        WeightMatrix::Q4_0 { scales, packed, .. } => {
            let blocks_per_row = cols / 32;
            let packed_per_row = cols / 2;
            let w_bytes = rows
                .checked_mul(packed_per_row)
                .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let s_elems = rows
                .checked_mul(blocks_per_row)
                .ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            let s_bytes = s_elems.checked_mul(4).ok_or(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)?;
            if packed.len() < w_bytes || scales.len() < s_elems || (w_bytes.max(s_bytes) as u64) > limit {
                return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
            }
            // SAFETY: `packed` has `w_bytes` initialized `u8`s and `scales` has `s_elems` initialized `f32`s.
            let w_raw = &packed[..w_bytes];
            let s_raw = unsafe { std::slice::from_raw_parts(scales.as_ptr().cast::<u8>(), s_bytes) };
            let (w_buf, w_mem) = upload_resident_slice(
                instance, device, physical, queue, cmd, fence, w_raw, max_memory_allocation_size,
            )?;
            let (s_buf, s_mem) = match upload_resident_slice(
                instance, device, physical, queue, cmd, fence, s_raw, max_memory_allocation_size,
            ) {
                Ok(v) => v,
                Err(e) => {
                    unsafe {
                        device.destroy_buffer(w_buf, None);
                        device.free_memory(w_mem, None);
                    }
                    return Err(e);
                }
            };
            Ok(ResidentGpuWeight {
                w_buf,
                w_mem,
                w_bytes,
                s_buf: Some(s_buf),
                s_mem: Some(s_mem),
                s_bytes,
            })
        }
        _ => Err(vk::Result::ERROR_FEATURE_NOT_PRESENT),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_buffer_registry_reuses_and_evicts_lru() {
        let mut reg: PersistentBufferRegistry<u32> = PersistentBufferRegistry::new(100);
        let mut destroyed = Vec::new();
        let k1 = WeightCacheKey {
            ptr_addr: 0x1000,
            byte_len: 60,
            quant_tag: 1,
        };
        let k2 = WeightCacheKey {
            ptr_addr: 0x2000,
            byte_len: 60,
            quant_tag: 2,
        };

        // 100 consecutive lookups of k1 => 1 upload + 99 cache hits
        for _ in 0..100 {
            let h = reg
                .get_or_upload_with::<_, _, ()>(k1, 60, || Ok(1), |id| destroyed.push(id))
                .unwrap();
            assert_eq!(*h, 1);
        }
        assert_eq!(reg.upload_count, 1);
        assert_eq!(reg.hit_count, 99);
        assert_eq!(reg.used_vram_bytes(), 60);
        assert!(destroyed.is_empty());

        // Inserting k2 (60 B) exceeds 100 B ceiling -> evicts k1 cleanly
        let h2 = reg
            .get_or_upload_with::<_, _, ()>(k2, 60, || Ok(2), |id| destroyed.push(id))
            .unwrap();
        assert_eq!(*h2, 2);
        assert_eq!(reg.eviction_count, 1);
        assert_eq!(destroyed, vec![1]);
        assert_eq!(reg.used_vram_bytes(), 60);
    }

    #[test]
    fn gpu_dispatch_policy_routes_q8_q4_f32_and_defers_k_quants_to_cpu_neon() {
        let f32_mat = WeightMatrix::F32 {
            rows: 256,
            cols: 64,
            data: vec![0.0; 256 * 64],
        };
        let q8_mat = WeightMatrix::Q8_0 {
            rows: 256,
            cols: 64,
            scales: vec![1.0; 256 * 2],
            quants: vec![0i8; 256 * 64],
        };
        let q4_mat = WeightMatrix::Q4_0 {
            rows: 256,
            cols: 64,
            scales: vec![1.0; 256 * 2],
            packed: vec![0u8; 256 * 32],
        };
        let q4k_mat = WeightMatrix::Q4_K {
            rows: 256,
            cols: 256,
            blocks: vec![0u8; 256 * 144],
        };
        let q6k_mat = WeightMatrix::Q6_K {
            rows: 256,
            cols: 256,
            blocks: vec![0u8; 256 * 210],
        };

        assert_eq!(GpuDispatchPolicy::route(&f32_mat), DispatchRoute::GpuF32);
        assert_eq!(GpuDispatchPolicy::route(&q8_mat), DispatchRoute::GpuQ8_0);
        assert_eq!(GpuDispatchPolicy::route(&q4_mat), DispatchRoute::GpuQ4_0);
        assert_eq!(GpuDispatchPolicy::route(&q4k_mat), DispatchRoute::CpuNeonParallel);
        assert_eq!(GpuDispatchPolicy::route(&q6k_mat), DispatchRoute::CpuNeonParallel);
        assert!(GpuDispatchPolicy::weight_cache_key(&q8_mat).is_some());
        assert!(GpuDispatchPolicy::weight_cache_key(&q4_mat).is_some());
    }
}
