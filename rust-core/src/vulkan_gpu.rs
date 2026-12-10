use ash::{vk, Entry};
use crate::quant::WeightMatrix;

include!(concat!(env!("OUT_DIR"), "/oryon_matvec_spv.rs"));

const MAX_GPU_WEIGHT_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;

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
    pipeline: Option<vk::Pipeline>,
    pipeline_layout: Option<vk::PipelineLayout>,
    descriptor_set_layout: Option<vk::DescriptorSetLayout>,
    descriptor_pool: Option<vk::DescriptorPool>,
    descriptor_set: Option<vk::DescriptorSet>,
    buffers: Option<PersistentBuffers>,
    weight_cache: std::collections::HashMap<usize, Vec<f32>>,
    weight_cache_bytes: usize,
    // MUST remain the final field so Drop destroys device & instance BEFORE libvulkan.so unloads.
    _entry: Option<Entry>,
}

struct PersistentBuffers {
    x: vk::Buffer,
    w: vk::Buffer,
    s: vk::Buffer,
    y: vk::Buffer,
    memory_x: vk::DeviceMemory,
    memory_w: vk::DeviceMemory,
    memory_s: vk::DeviceMemory,
    memory_y: vk::DeviceMemory,
    cap_x: usize,
    cap_w: usize,
    cap_s: usize,
    cap_y: usize,
}

impl Drop for VulkanGpu {
    fn drop(&mut self) {
        if let Some(device) = self.device.as_ref() {
            unsafe {
                if !self.poisoned {
                    let _ = device.device_wait_idle();
                }
                if let Some(b) = self.buffers.take() {
                    destroy_persistent_buffers(device, b);
                }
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

unsafe fn destroy_persistent_buffers(device: &ash::Device, b: PersistentBuffers) {
    device.destroy_buffer(b.x, None);
    device.free_memory(b.memory_x, None);
    device.destroy_buffer(b.w, None);
    device.free_memory(b.memory_w, None);
    device.destroy_buffer(b.s, None);
    device.free_memory(b.memory_s, None);
    device.destroy_buffer(b.y, None);
    device.free_memory(b.memory_y, None);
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
                    &props.device_name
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

    pub fn dispatch_matvec(
        &mut self,
        matrix: &crate::quant::WeightMatrix,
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
        if !matches!(
            matrix,
            crate::quant::WeightMatrix::F32 { .. }
                | crate::quant::WeightMatrix::F32Mmap { .. }
                | crate::quant::WeightMatrix::Q4_K { .. }
                | crate::quant::WeightMatrix::Q6_K { .. }
                | crate::quant::WeightMatrix::Q4KMmap { .. }
                | crate::quant::WeightMatrix::Q6KMmap { .. }
        ) {
            return false;
        }
        self.dispatch_f32(matrix, input, output)
    }

    fn dispatch_f32(
        &mut self,
        matrix: &crate::quant::WeightMatrix,
        input: &[f32],
        output: &mut [f32],
    ) -> bool {
        let rows = matrix.rows();
        let cols = matrix.cols();
        if rows == 0 || cols == 0 || input.len() != cols || output.len() != rows {
            return false;
        }
        let payload_key = matrix as *const WeightMatrix as usize;
        if !self.weight_cache.contains_key(&payload_key) {
            let Some(elems) = rows.checked_mul(cols) else { return false; };
            let Some(payload_bytes) = elems.checked_mul(4) else { return false; };
            if self.weight_cache_bytes.saturating_add(payload_bytes) > MAX_GPU_WEIGHT_CACHE_BYTES {
                return false;
            }
            let payload = match matrix {
                WeightMatrix::F32 { data, .. } => {
                    if data.len() < elems {
                        return false;
                    }
                    data[..elems].to_vec()
                }
                WeightMatrix::F32Mmap {
                    mmap,
                    offset,
                    cols: mmap_cols,
                    ..
                } => {
                    let mmap_cols = *mmap_cols;
                    let Some(row_bytes) = mmap_cols.checked_mul(4) else { return false; };
                    let Some(end) = rows
                        .checked_mul(row_bytes)
                        .and_then(|b| offset.checked_add(b))
                    else {
                        return false;
                    };
                    if mmap.get(*offset..end).is_none() {
                        return false;
                    }
                    let mut data = vec![0.0f32; elems];
                    for r in 0..rows {
                        let start = *offset + r * row_bytes;
                        let slice = &mmap[start..start + row_bytes];
                        for i in 0..mmap_cols {
                            data[r * mmap_cols + i] =
                                f32::from_le_bytes(slice[i * 4..i * 4 + 4].try_into().unwrap());
                        }
                    }
                    data
                }
                WeightMatrix::Q4KMmap { .. }
                | WeightMatrix::Q6KMmap { .. }
                | WeightMatrix::Q4_K { .. }
                | WeightMatrix::Q6_K { .. } => {
                    let mut row = vec![0.0f32; cols];
                    let mut data = vec![0.0f32; elems];
                    for r in 0..rows {
                        matrix.dequantize_row(r, &mut row);
                        data[r * cols..(r + 1) * cols].copy_from_slice(&row);
                    }
                    data
                }
                _ => return false,
            };
            self.weight_cache_bytes = self.weight_cache_bytes.saturating_add(payload_bytes);
            self.weight_cache.insert(payload_key, payload);
        }

        let Some(data) = self.weight_cache.get(&payload_key) else {
            return false;
        };
        let Some(x_bytes) = input.len().checked_mul(4) else { return false; };
        let Some(w_bytes) = data.len().checked_mul(4) else { return false; };
        let Some(y_bytes) = output.len().checked_mul(4) else { return false; };
        let s_bytes = 64usize;

        let max_buf_range = self.max_storage_buffer_range.min(self.max_memory_allocation_size);
        let max_req = x_bytes.max(w_bytes).max(y_bytes).max(s_bytes).max(64).next_multiple_of(64) as u64;
        let dispatch_groups_x = ((rows as u32).saturating_add(63)) / 64;
        if max_req > max_buf_range || dispatch_groups_x > self.max_workgroup_count_x {
            return false;
        }

        let device = match self.device.as_ref() {
            Some(d) => d,
            None => return false,
        };
        let physical = match self.physical {
            Some(p) => p,
            None => return false,
        };
        let pool = match self.command_pool {
            Some(p) => p,
            None => return false,
        };
        let set = match self.descriptor_set {
            Some(s) => s,
            None => return false,
        };
        let pipeline = match self.pipeline {
            Some(p) => p,
            None => return false,
        };
        let layout = match self.pipeline_layout {
            Some(l) => l,
            None => return false,
        };

        let needs_alloc = match self.buffers.as_ref() {
            None => true,
            Some(b) => {
                b.cap_x < x_bytes || b.cap_w < w_bytes || b.cap_s < s_bytes || b.cap_y < y_bytes
            }
        };
        if needs_alloc {
            let instance = match self.instance.as_ref() {
                Some(i) => i,
                None => return false,
            };
            let new_x = self
                .buffers
                .as_ref()
                .map(|b| b.cap_x.max(x_bytes))
                .unwrap_or(x_bytes);
            let new_w = self
                .buffers
                .as_ref()
                .map(|b| b.cap_w.max(w_bytes))
                .unwrap_or(w_bytes);
            let new_y = self
                .buffers
                .as_ref()
                .map(|b| b.cap_y.max(y_bytes))
                .unwrap_or(y_bytes);
            if let Some(old) = self.buffers.take() {
                unsafe {
                    let _ = device.device_wait_idle();
                    destroy_persistent_buffers(device, old);
                }
            }
            if let Ok(b) = allocate_persistent(
                instance,
                device,
                physical,
                new_x,
                new_w,
                s_bytes,
                new_y,
                self.max_memory_allocation_size,
            ) {
                self.buffers = Some(b);
            } else {
                return false;
            }
        }
        let buffers = match self.buffers.as_ref() {
            Some(b) => b,
            None => return false,
        };

        unsafe {
            let Ok(x_ptr) = device.map_memory(
                buffers.memory_x,
                0,
                x_bytes as u64,
                vk::MemoryMapFlags::empty(),
            ) else {
                return false;
            };
            std::ptr::copy_nonoverlapping(input.as_ptr(), x_ptr.cast(), input.len());
            device.unmap_memory(buffers.memory_x);

            let Ok(w_ptr) = device.map_memory(
                buffers.memory_w,
                0,
                w_bytes as u64,
                vk::MemoryMapFlags::empty(),
            ) else {
                return false;
            };
            std::ptr::copy_nonoverlapping(data.as_ptr(), w_ptr.cast(), data.len());
            device.unmap_memory(buffers.memory_w);

            let x_info = vk::DescriptorBufferInfo::default()
                .buffer(buffers.x)
                .offset(0)
                .range(x_bytes as u64);
            let w_info = vk::DescriptorBufferInfo::default()
                .buffer(buffers.w)
                .offset(0)
                .range(w_bytes as u64);
            let s_info = vk::DescriptorBufferInfo::default()
                .buffer(buffers.s)
                .offset(0)
                .range(4);
            let y_info = vk::DescriptorBufferInfo::default()
                .buffer(buffers.y)
                .offset(0)
                .range(y_bytes as u64);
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

            let command_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command = match device.allocate_command_buffers(&command_info) {
                Ok(c) => c[0],
                Err(_) => return false,
            };
            let cleanup_cmd = |dev: &ash::Device, cmd: vk::CommandBuffer| {
                let _ = dev.free_command_buffers(pool, std::slice::from_ref(&cmd));
            };

            let begin = vk::CommandBufferBeginInfo::default();
            if device.begin_command_buffer(command, &begin).is_err() {
                cleanup_cmd(device, command);
                return false;
            }
            device.cmd_bind_pipeline(command, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(
                command,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                std::slice::from_ref(&set),
                &[],
            );
            let push = [rows as u32, cols as u32, 0u32];
            let push_bytes = std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), push.len() * 4);
            device.cmd_push_constants(
                command,
                layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            device.cmd_dispatch(command, ((rows as u32) + 63) / 64, 1, 1);
            if device.end_command_buffer(command).is_err() {
                cleanup_cmd(device, command);
                return false;
            }
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command));
            let Some(queue) = self.queue else {
                cleanup_cmd(device, command);
                return false;
            };
            if device
                .queue_submit(queue, std::slice::from_ref(&submit), vk::Fence::null())
                .is_err()
            {
                cleanup_cmd(device, command);
                return false;
            }
            if device.queue_wait_idle(queue).is_err() {
                // Command buffer may still be in-flight on the GPU; do NOT free it here.
                // Poison the Vulkan backend so all subsequent operations fall back cleanly to CPU.
                self.poisoned = true;
                self.available = false;
                self.pipeline_ready = false;
                return false;
            }
            cleanup_cmd(device, command);

            let Ok(y_ptr) = device.map_memory(
                buffers.memory_y,
                0,
                y_bytes as u64,
                vk::MemoryMapFlags::empty(),
            ) else {
                return false;
            };
            std::ptr::copy_nonoverlapping(y_ptr.cast::<f32>(), output.as_mut_ptr(), output.len());
            device.unmap_memory(buffers.memory_y);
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
        pipeline: None,
        pipeline_layout: None,
        descriptor_set_layout: None,
        descriptor_pool: None,
        descriptor_set: None,
        buffers: None,
        weight_cache: std::collections::HashMap::new(),
        weight_cache_bytes: 0,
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
    let device_info = vk::DeviceCreateInfo::default().queue_create_infos(std::slice::from_ref(&queue_info));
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
    let max_memory_allocation_size = (MAX_GPU_WEIGHT_CACHE_BYTES as u64).min(max_storage_buffer_range);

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
        pipeline: None,
        pipeline_layout: None,
        descriptor_set_layout: None,
        descriptor_pool: None,
        descriptor_set: None,
        buffers: None,
        weight_cache: std::collections::HashMap::new(),
        weight_cache_bytes: 0,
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
        device.create_compute_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&compute), None)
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

    gpu.pipeline = Some(pipeline);
    gpu.pipeline_layout = Some(pipeline_layout);
    gpu.descriptor_set_layout = Some(set_layout);
    gpu.descriptor_pool = Some(descriptor_pool);
    gpu.descriptor_set = Some(descriptor_set);
    gpu.command_pool = Some(command_pool);
    Ok(())
}

fn allocate_bound_buffer(
    device: &ash::Device,
    props: &vk::PhysicalDeviceMemoryProperties,
    size_bytes: usize,
    max_memory_allocation_size: u64,
) -> Result<(vk::Buffer, vk::DeviceMemory), vk::Result> {
    let aligned_size = size_bytes.max(64).next_multiple_of(64) as u64;
    if aligned_size > max_memory_allocation_size {
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    let create = vk::BufferCreateInfo::default()
        .size(aligned_size)
        .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buf = unsafe { device.create_buffer(&create, None)? };
    let req = unsafe { device.get_buffer_memory_requirements(buf) };
    if req.size > max_memory_allocation_size {
        unsafe { device.destroy_buffer(buf, None) };
        return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
    }
    let type_count = (props.memory_type_count as usize)
        .min(props.memory_types.len())
        .min(32);
    let Some(memory_type) = props.memory_types[..type_count]
        .iter()
        .enumerate()
        .find(|(index, t)| {
            (req.memory_type_bits & (1u32 << *index)) != 0
                && t.property_flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
                && t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
        })
        .map(|(index, _)| index as u32)
    else {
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

fn allocate_persistent(
    instance: &ash::Instance,
    device: &ash::Device,
    physical: vk::PhysicalDevice,
    cap_x: usize,
    cap_w: usize,
    cap_s: usize,
    cap_y: usize,
    max_memory_allocation_size: u64,
) -> Result<PersistentBuffers, vk::Result> {
    let props = unsafe { instance.get_physical_device_memory_properties(physical) };
    let cap_x = cap_x.max(64).next_multiple_of(64);
    let cap_w = cap_w.max(64).next_multiple_of(64);
    let cap_s = cap_s.max(64).next_multiple_of(64);
    let cap_y = cap_y.max(64).next_multiple_of(64);

    let (x, memory_x) = allocate_bound_buffer(device, &props, cap_x, max_memory_allocation_size)?;
    let (w, memory_w) = match allocate_bound_buffer(device, &props, cap_w, max_memory_allocation_size) {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                device.destroy_buffer(x, None);
                device.free_memory(memory_x, None);
            }
            return Err(e);
        }
    };
    let (s, memory_s) = match allocate_bound_buffer(device, &props, cap_s, max_memory_allocation_size) {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                device.destroy_buffer(x, None);
                device.free_memory(memory_x, None);
                device.destroy_buffer(w, None);
                device.free_memory(memory_w, None);
            }
            return Err(e);
        }
    };
    let (y, memory_y) = match allocate_bound_buffer(device, &props, cap_y, max_memory_allocation_size) {
        Ok(v) => v,
        Err(e) => {
            unsafe {
                device.destroy_buffer(x, None);
                device.free_memory(memory_x, None);
                device.destroy_buffer(w, None);
                device.free_memory(memory_w, None);
                device.destroy_buffer(s, None);
                device.free_memory(memory_s, None);
            }
            return Err(e);
        }
    };
    // Zero-initialize backing memory for s (binding 2) so no stale device memory is read.
    unsafe {
        if let Ok(s_ptr) = device.map_memory(memory_s, 0, cap_s as u64, vk::MemoryMapFlags::empty()) {
            std::ptr::write_bytes(s_ptr.cast::<u8>(), 0, cap_s);
            device.unmap_memory(memory_s);
        }
    }
    Ok(PersistentBuffers {
        x,
        w,
        s,
        y,
        memory_x,
        memory_w,
        memory_s,
        memory_y,
        cap_x,
        cap_w,
        cap_s,
        cap_y,
    })
}
