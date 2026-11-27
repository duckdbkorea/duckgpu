#include "vulkan_context.hpp"

#include <sys/stat.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace duckgpu {

namespace {

inline void VkCheck(VkResult res, const char *ctx_msg) {
    if (res != VK_SUCCESS) {
        throw std::runtime_error(std::string("DuckGPU Vulkan error (") +
                                 std::to_string(static_cast<int>(res)) + ") at " + ctx_msg);
    }
}

bool FileExists(const std::string &path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0;
}

uint32_t NextPow2(uint32_t v) {
    uint32_t p = 1u;
    while (p < v) {
        p <<= 1u;
    }
    return p;
}

} // namespace

// =========================================================================
// GpuBuffer RAII 구현
// =========================================================================
GpuBuffer::GpuBuffer(VkDevice device, VkBuffer buf, VkDeviceMemory mem, void *mapped,
                     VkDeviceSize size, VkMemoryPropertyFlags flags)
    : device_(device), buf_(buf), mem_(mem), mapped_(mapped), size_(size), flags_(flags) {}

GpuBuffer::~GpuBuffer() {
    Reset();
}

GpuBuffer::GpuBuffer(GpuBuffer &&other) noexcept
    : device_(other.device_), buf_(other.buf_), mem_(other.mem_),
      mapped_(other.mapped_), size_(other.size_), flags_(other.flags_) {
    other.device_ = VK_NULL_HANDLE;
    other.buf_ = VK_NULL_HANDLE;
    other.mem_ = VK_NULL_HANDLE;
    other.mapped_ = nullptr;
    other.size_ = 0;
    other.flags_ = 0;
}

GpuBuffer &GpuBuffer::operator=(GpuBuffer &&other) noexcept {
    if (this != &other) {
        Reset();
        device_ = other.device_;
        buf_ = other.buf_;
        mem_ = other.mem_;
        mapped_ = other.mapped_;
        size_ = other.size_;
        flags_ = other.flags_;
        other.device_ = VK_NULL_HANDLE;
        other.buf_ = VK_NULL_HANDLE;
        other.mem_ = VK_NULL_HANDLE;
        other.mapped_ = nullptr;
        other.size_ = 0;
        other.flags_ = 0;
    }
    return *this;
}

void GpuBuffer::Reset() {
    if (device_ != VK_NULL_HANDLE) {
        if (mapped_ != nullptr && mem_ != VK_NULL_HANDLE) {
            vkUnmapMemory(device_, mem_);
        }
        if (buf_ != VK_NULL_HANDLE) {
            vkDestroyBuffer(device_, buf_, nullptr);
        }
        if (mem_ != VK_NULL_HANDLE) {
            vkFreeMemory(device_, mem_, nullptr);
        }
    }
    device_ = VK_NULL_HANDLE;
    buf_ = VK_NULL_HANDLE;
    mem_ = VK_NULL_HANDLE;
    mapped_ = nullptr;
    size_ = 0;
    flags_ = 0;
}

void GpuBuffer::FlushIfNeeded() const {
    if (!IsCoherent() && device_ != VK_NULL_HANDLE && mem_ != VK_NULL_HANDLE) {
        VkMappedMemoryRange mr{};
        mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        mr.memory = mem_;
        mr.offset = 0;
        mr.size = VK_WHOLE_SIZE;
        VkCheck(vkFlushMappedMemoryRanges(device_, 1, &mr), "vkFlushMappedMemoryRanges");
    }
}

// =========================================================================
// VulkanContext 구현
// =========================================================================
VulkanContext &VulkanContext::Get() {
    static VulkanContext instance;
    return instance;
}

VulkanContext::VulkanContext() {
    try {
        InitTurnipIcdIfUnset();
        InitDevice();
        InitPipelines();
    } catch (...) {
        Cleanup();
        throw;
    }
}

VulkanContext::~VulkanContext() {
    Cleanup();
}

void VulkanContext::InitTurnipIcdIfUnset() {
    const char *cur_icd = std::getenv("VK_ICD_FILENAMES");
    if (cur_icd && cur_icd[0] != '\0') {
        info_.icd_path = cur_icd;
        return;
    }
    // Native Termux 환경에서 Turnip freedreno ICD 자동 등록
    const char *prefix = std::getenv("PREFIX");
    if (prefix && prefix[0] != '\0') {
        std::string turnip_icd = std::string(prefix) + "/share/vulkan/icd.d/freedreno_icd.aarch64.json";
        if (FileExists(turnip_icd)) {
            setenv("VK_ICD_FILENAMES", turnip_icd.c_str(), 0);
            info_.icd_path = turnip_icd;
        }
    }
}

void VulkanContext::InitDevice() {
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "DuckGPU-Extension";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo inst_info{};
    inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_info.pApplicationInfo = &app_info;
    VkCheck(vkCreateInstance(&inst_info, nullptr, &instance_), "vkCreateInstance");

    uint32_t dev_count = 0;
    VkCheck(vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr), "vkEnumeratePhysicalDevices(count)");
    if (dev_count == 0) {
        throw std::runtime_error("DuckGPU: No Vulkan physical device found (check VK_ICD_FILENAMES)");
    }

    std::vector<VkPhysicalDevice> devices(dev_count);
    VkCheck(vkEnumeratePhysicalDevices(instance_, &dev_count, devices.data()), "vkEnumeratePhysicalDevices");

    phys_dev_ = devices[0];
    int best_score = -1;
    for (auto d : devices) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        int score = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)     ? 3
                  : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU)   ? 2
                  : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)      ? 1 : 0;
        if (score > best_score) {
            best_score = score;
            phys_dev_ = d;
        }
    }

    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(phys_dev_, &props2);

    VkPhysicalDeviceFeatures avail_feats{};
    vkGetPhysicalDeviceFeatures(phys_dev_, &avail_feats);
    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props_);

    info_.device_name = props2.properties.deviceName;
    info_.vendor_id = props2.properties.vendorID;
    info_.api_version = props2.properties.apiVersion;
    info_.subgroup_size = sg_props.subgroupSize;
    info_.shared_mem_kb = props2.properties.limits.maxComputeSharedMemorySize / 1024u;
    info_.has_shader_int64 = (avail_feats.shaderInt64 == VK_TRUE);

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qf_props(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_count, qf_props.data());

    bool found_qf = false;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qf_props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute_qf_ = i;
            info_.has_timestamps = (qf_props[i].timestampValidBits > 0 &&
                                    props2.properties.limits.timestampPeriod > 0.0f);
            found_qf = true;
            break;
        }
    }
    if (!found_qf) {
        throw std::runtime_error("DuckGPU: No Vulkan compute queue family available");
    }

    VkPhysicalDeviceFeatures enabled_feats{};
    if (info_.has_shader_int64) {
        enabled_feats.shaderInt64 = VK_TRUE;
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo q_info{};
    q_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q_info.queueFamilyIndex = compute_qf_;
    q_info.queueCount = 1;
    q_info.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.queueCreateInfoCount = 1;
    dev_info.pQueueCreateInfos = &q_info;
    dev_info.pEnabledFeatures = &enabled_feats;
    VkCheck(vkCreateDevice(phys_dev_, &dev_info, nullptr, &device_), "vkCreateDevice");

    vkGetDeviceQueue(device_, compute_qf_, 0, &queue_);

    // 메모리 역할별 실제 선택 플래그 기록
    int io_idx = FindMemoryType(0xFFFFFFFFu, BufferRole::HostIO);
    int wc_idx = FindMemoryType(0xFFFFFFFFu, BufferRole::ScratchWC);
    if (io_idx >= 0) info_.host_io_flags = mem_props_.memoryTypes[io_idx].propertyFlags;
    if (wc_idx >= 0) info_.scratch_wc_flags = mem_props_.memoryTypes[wc_idx].propertyFlags;

    // 커맨드 풀, 재사용 커맨드 버퍼, 펜스, 트랜지언트 디스크립터 풀 생성
    VkCommandPoolCreateInfo cp_info{};
    cp_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_info.queueFamilyIndex = compute_qf_;
    VkCheck(vkCreateCommandPool(device_, &cp_info, nullptr, &cmd_pool_), "vkCreateCommandPool");

    VkCommandBufferAllocateInfo cb_alloc{};
    cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_alloc.commandPool = cmd_pool_;
    cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_alloc.commandBufferCount = 1;
    VkCheck(vkAllocateCommandBuffers(device_, &cb_alloc, &cmd_buf_), "vkAllocateCommandBuffers");

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkCheck(vkCreateFence(device_, &fence_info, nullptr, &fence_), "vkCreateFence");

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = 128;

    VkDescriptorPoolCreateInfo dp_info{};
    dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_info.maxSets = 32;
    dp_info.poolSizeCount = 1;
    dp_info.pPoolSizes = &pool_size;
    VkCheck(vkCreateDescriptorPool(device_, &dp_info, nullptr, &scratch_desc_pool_), "vkCreateDescriptorPool");
}

void VulkanContext::InitPipelines() {
    for (size_t i = 0; i < shaders::kKernelCount; ++i) {
        const auto &spec = shaders::kKernelSpecs[i];
        auto &dst = pipelines_[i];
        dst.num_bindings = spec.num_bindings;
        dst.push_constant_size = spec.push_constant_size;

        VkShaderModuleCreateInfo sm_info{};
        sm_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_info.codeSize = spec.word_count * sizeof(uint32_t);
        sm_info.pCode = spec.words;
        VkShaderModule mod = VK_NULL_HANDLE;
        VkCheck(vkCreateShaderModule(device_, &sm_info, nullptr, &mod), spec.name);

        std::vector<VkDescriptorSetLayoutBinding> bindings(spec.num_bindings);
        for (uint32_t b = 0; b < spec.num_bindings; ++b) {
            bindings[b].binding = b;
            bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[b].descriptorCount = 1;
            bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsl_info{};
        dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_info.bindingCount = spec.num_bindings;
        dsl_info.pBindings = bindings.data();
        VkCheck(vkCreateDescriptorSetLayout(device_, &dsl_info, nullptr, &dst.dsl), "vkCreateDescriptorSetLayout");

        VkPushConstantRange pc_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, spec.push_constant_size};
        VkPipelineLayoutCreateInfo pl_info{};
        pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_info.setLayoutCount = 1;
        pl_info.pSetLayouts = &dst.dsl;
        if (spec.push_constant_size > 0) {
            pl_info.pushConstantRangeCount = 1;
            pl_info.pPushConstantRanges = &pc_range;
        }
        VkCheck(vkCreatePipelineLayout(device_, &pl_info, nullptr, &dst.layout), "vkCreatePipelineLayout");

        VkComputePipelineCreateInfo cp_info{};
        cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_info.stage.module = mod;
        cp_info.stage.pName = "main";
        cp_info.layout = dst.layout;

        VkResult pipe_res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cp_info, nullptr, &dst.pipeline);
        vkDestroyShaderModule(device_, mod, nullptr);
        VkCheck(pipe_res, spec.name);
    }
}

void VulkanContext::EnsureSlotSync(uint32_t slot) {
    SlotSync &ss = slot_sync_[slot & 1u];
    if (ss.fence == VK_NULL_HANDLE) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkCheck(vkCreateFence(device_, &fci, nullptr, &ss.fence), "vkCreateFence(slot)");
    }
    if (ss.cmd == VK_NULL_HANDLE) {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = cmd_pool_;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCheck(vkAllocateCommandBuffers(device_, &ai, &ss.cmd), "vkAllocateCommandBuffers(slot)");
    }
}

void VulkanContext::DestroySlotSync() {
    if (device_ == VK_NULL_HANDLE) return;
    for (uint32_t s = 0; s < 2u; ++s) {
        SlotSync &ss = slot_sync_[s];
        if (ss.fence != VK_NULL_HANDLE) {
            if (ss.inflight) {
                vkWaitForFences(device_, 1, &ss.fence, VK_TRUE, UINT64_MAX);
                ss.inflight = false;
            }
            vkDestroyFence(device_, ss.fence, nullptr);
            ss.fence = VK_NULL_HANDLE;
        }
        if (ss.cmd != VK_NULL_HANDLE) {
            if (cmd_pool_ != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(device_, cmd_pool_, 1, &ss.cmd);
            }
            ss.cmd = VK_NULL_HANDLE;
        }
    }
}

void VulkanContext::ExecutionScope::SubmitSlotAsync(
    uint32_t slot, const std::function<void(VkCommandBuffer)> &record_fn) {
    const uint32_t idx = slot & 1u;
    WaitSlot(idx);
    ctx_.EnsureSlotSync(idx);
    SlotSync &ss = ctx_.slot_sync_[idx];

    VkCheck(vkResetFences(ctx_.device_, 1, &ss.fence), "vkResetFences(slot)");
    VkCheck(vkResetCommandBuffer(ss.cmd, 0), "vkResetCommandBuffer(slot)");

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkCheck(vkBeginCommandBuffer(ss.cmd, &bi), "vkBeginCommandBuffer(slot)");
    record_fn(ss.cmd);
    VkCheck(vkEndCommandBuffer(ss.cmd), "vkEndCommandBuffer(slot)");

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &ss.cmd;
    VkCheck(vkQueueSubmit(ctx_.queue_, 1, &si, ss.fence), "vkQueueSubmit(slot)");
    ss.inflight = true;
}

void VulkanContext::ExecutionScope::WaitSlot(uint32_t slot) {
    SlotSync &ss = ctx_.slot_sync_[slot & 1u];
    if (ss.inflight && ss.fence != VK_NULL_HANDLE) {
        VkCheck(vkWaitForFences(ctx_.device_, 1, &ss.fence, VK_TRUE, UINT64_MAX),
                "vkWaitForFences(slot)");
        ss.inflight = false;
    }
}

void VulkanContext::Cleanup() {
    DestroySlotSync();
    // 반드시 vkDestroyDevice 호출 전에 핀닝·스크래치 버퍼를 먼저 해제
    ClearPinnedTables();
    scratch_pool_.clear();

    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        for (auto &p : pipelines_) {
            if (p.pipeline) vkDestroyPipeline(device_, p.pipeline, nullptr);
            if (p.layout)   vkDestroyPipelineLayout(device_, p.layout, nullptr);
            if (p.dsl)      vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr);
            p = {};
        }
        if (scratch_desc_pool_) { vkDestroyDescriptorPool(device_, scratch_desc_pool_, nullptr); scratch_desc_pool_ = VK_NULL_HANDLE; }
        if (fence_)             { vkDestroyFence(device_, fence_, nullptr); fence_ = VK_NULL_HANDLE; }
        if (cmd_pool_)          { vkDestroyCommandPool(device_, cmd_pool_, nullptr); cmd_pool_ = VK_NULL_HANDLE; }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

int VulkanContext::FindMemoryType(uint32_t type_filter, BufferRole role) const {
    constexpr VkMemoryPropertyFlags FLAGS_000F =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    constexpr VkMemoryPropertyFlags FLAGS_0007 =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkMemoryPropertyFlags FLAGS_HOST =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VkMemoryPropertyFlags preferred = (role == BufferRole::ScratchWC) ? FLAGS_0007 : FLAGS_000F;
    VkMemoryPropertyFlags fallback  = (role == BufferRole::ScratchWC) ? FLAGS_000F : FLAGS_0007;

    // 1순위: 정확히 일치하는 타입 (Adreno 840: HostIO=0x000f, ScratchWC=0x0007)
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) && mem_props_.memoryTypes[i].propertyFlags == preferred) {
            return static_cast<int>(i);
        }
    }
    // 2순위: 반대쪽 통합 메모리 타입
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) && (mem_props_.memoryTypes[i].propertyFlags & fallback) == fallback) {
            return static_cast<int>(i);
        }
    }
    // 3순위: 일반 호스트 가시 메모리 (외장 GPU 폴백)
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) && (mem_props_.memoryTypes[i].propertyFlags & FLAGS_HOST) == FLAGS_HOST) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

GpuBuffer VulkanContext::CreateBuffer(VkDeviceSize size, BufferRole role) const {
    VkDeviceSize alloc_size = std::max<VkDeviceSize>(16u, size);

    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = alloc_size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    VkCheck(vkCreateBuffer(device_, &bi, nullptr, &buf), "vkCreateBuffer");

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, buf, &req);

    int idx = FindMemoryType(req.memoryTypeBits, role);
    if (idx < 0) {
        vkDestroyBuffer(device_, buf, nullptr);
        throw std::runtime_error("DuckGPU: Failed to find suitable Vulkan memory type");
    }

    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = static_cast<uint32_t>(idx);

    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkResult alloc_res = vkAllocateMemory(device_, &ai, nullptr, &mem);
    if (alloc_res != VK_SUCCESS) {
        vkDestroyBuffer(device_, buf, nullptr);
        VkCheck(alloc_res, "vkAllocateMemory");
    }

    VkCheck(vkBindBufferMemory(device_, buf, mem, 0), "vkBindBufferMemory");

    void *mapped = nullptr;
    VkCheck(vkMapMemory(device_, mem, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");

    return GpuBuffer(device_, buf, mem, mapped, alloc_size, mem_props_.memoryTypes[idx].propertyFlags);
}

GpuBuffer VulkanContext::UploadColumnPadded(const void *src, uint32_t num_elements,
                                            size_t elem_bytes, BufferRole role) const {
    VkDeviceSize raw_bytes = static_cast<VkDeviceSize>(num_elements) * elem_bytes;
    VkDeviceSize padded_bytes = ((raw_bytes + 15u) & ~VkDeviceSize(15u));
    GpuBuffer buf = CreateBuffer(padded_bytes, role);
    if (raw_bytes > 0 && src != nullptr) {
        std::memcpy(buf.Mapped(), src, static_cast<size_t>(raw_bytes));
        if (padded_bytes > raw_bytes) {
            std::memset(static_cast<uint8_t *>(buf.Mapped()) + raw_bytes, 0,
                        static_cast<size_t>(padded_bytes - raw_bytes));
        }
        buf.FlushIfNeeded();
    }
    return buf;
}

void VulkanContext::RecordAndSubmitLocked(const std::function<void(VkCommandBuffer)> &record_fn,
                                          const char *stage_tag) {
    VkCheck(vkResetCommandBuffer(cmd_buf_, 0), "vkResetCommandBuffer");

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkCheck(vkBeginCommandBuffer(cmd_buf_, &cbi), "vkBeginCommandBuffer");

    record_fn(cmd_buf_);

    VkCheck(vkEndCommandBuffer(cmd_buf_), "vkEndCommandBuffer");

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_buf_;

    VkCheck(vkResetFences(device_, 1, &fence_), "vkResetFences");
    VkCheck(vkQueueSubmit(queue_, 1, &si, fence_), stage_tag);

    VkResult wait_res = vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
    if (wait_res == VK_ERROR_DEVICE_LOST) {
        throw std::runtime_error(std::string("DuckGPU: VK_ERROR_DEVICE_LOST during ") + stage_tag +
                                 " (KGSL timeout or fault — reduce batch size or fallback to CPU)");
    }
    VkCheck(wait_res, stage_tag);
}

// =========================================================================
// ExecutionScope 구현
// =========================================================================
VulkanContext::ExecutionScope::ExecutionScope(VulkanContext &ctx)
    : ctx_(ctx), lock_(ctx.exec_mutex_) {
    VkCheck(vkResetDescriptorPool(ctx_.device_, ctx_.scratch_desc_pool_, 0), "vkResetDescriptorPool");
}

GpuBuffer &VulkanContext::ExecutionScope::AcquireScratch(const std::string &slot_key,
                                                         VkDeviceSize min_size,
                                                         BufferRole role) {
    const VkDeviceSize req_size = std::max<VkDeviceSize>(16u, min_size);
    auto &entry = ctx_.scratch_pool_[slot_key];
    if (!entry.buffer.Valid() || entry.role != role || entry.buffer.Size() < req_size) {
        entry.buffer.Reset();
        entry.role = role;
        entry.buffer = ctx_.CreateBuffer(req_size, role);
    }
    return entry.buffer;
}

VkDescriptorSet VulkanContext::ExecutionScope::BindBuffers(
    shaders::KernelId id, const std::vector<const GpuBuffer *> &buffers) {
    const auto &pipe = ctx_.Pipeline(id);
    if (buffers.size() != pipe.num_bindings) {
        throw std::runtime_error("DuckGPU: Descriptor binding count mismatch");
    }

    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = ctx_.scratch_desc_pool_;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &pipe.dsl;

    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkCheck(vkAllocateDescriptorSets(ctx_.device_, &ai, &ds), "vkAllocateDescriptorSets");

    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        infos[i] = buffers[i]->DescriptorInfo();
        writes[i] = {};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(ctx_.device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    return ds;
}

void VulkanContext::ExecutionScope::SubmitAndWait(
    const std::function<void(VkCommandBuffer)> &record_fn, const char *stage_tag) {
    ctx_.RecordAndSubmitLocked(record_fn, stage_tag);
}

void VulkanContext::ExecutionScope::SubmitSplitBatches(
    uint32_t total_batches,
    const std::function<void(VkCommandBuffer, uint32_t, uint32_t)> &record_batch_fn,
    uint32_t max_batches_per_submit) {
    uint32_t step = std::max(1u, max_batches_per_submit);
    for (uint32_t begin = 0; begin < total_batches; begin += step) {
        uint32_t end = std::min(total_batches, begin + step);
        ctx_.RecordAndSubmitLocked(
            [&](VkCommandBuffer cmd) { record_batch_fn(cmd, begin, end); },
            "SplitBatchCompute");
    }
}

void VulkanContext::ExecutionScope::CmdComputeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VulkanContext::ExecutionScope::CmdTransferToComputeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

// =========================================================================
// PinnedTableRegistry & 라우팅 유틸리티
// =========================================================================
void VulkanContext::PinTable(PinnedTable table) {
    std::lock_guard<std::mutex> g(pin_mutex_);
    std::string key = table.name;
    pinned_tables_[std::move(key)] = std::move(table);
}

bool VulkanContext::UnpinTable(const std::string &table_name) {
    std::lock_guard<std::mutex> g(pin_mutex_);
    return pinned_tables_.erase(table_name) > 0;
}

const PinnedTable *VulkanContext::FindPinnedTable(const std::string &table_name) const {
    std::lock_guard<std::mutex> g(pin_mutex_);
    auto it = pinned_tables_.find(table_name);
    return (it == pinned_tables_.end()) ? nullptr : &it->second;
}

std::vector<std::pair<std::string, uint32_t>> VulkanContext::ListPinnedTables() const {
    std::lock_guard<std::mutex> g(pin_mutex_);
    std::vector<std::pair<std::string, uint32_t>> out;
    out.reserve(pinned_tables_.size());
    for (const auto &kv : pinned_tables_) {
        out.emplace_back(kv.first, kv.second.row_count);
    }
    return out;
}

void VulkanContext::ClearPinnedTables() {
    std::lock_guard<std::mutex> g(pin_mutex_);
    pinned_tables_.clear();
}

ScratchPoolStats VulkanContext::GetScratchPoolStats() const {
    std::lock_guard<std::mutex> lock(exec_mutex_);
    ScratchPoolStats stats{};
    VkDeviceSize total_bytes = 0;
    for (const auto &kv : scratch_pool_) {
        if (kv.second.buffer.Valid()) {
            stats.buffer_count++;
            total_bytes += kv.second.buffer.Size();
        }
    }
    stats.total_mb = static_cast<double>(total_bytes) / (1024.0 * 1024.0);
    return stats;
}

ScratchPoolStats VulkanContext::ClearScratchPool() {
    std::lock_guard<std::mutex> lock(exec_mutex_);
    ScratchPoolStats stats{};
    VkDeviceSize total_bytes = 0;
    for (const auto &kv : scratch_pool_) {
        if (kv.second.buffer.Valid()) {
            stats.buffer_count++;
            total_bytes += kv.second.buffer.Size();
        }
    }
    stats.total_mb = static_cast<double>(total_bytes) / (1024.0 * 1024.0);
    if (device_ != VK_NULL_HANDLE && !scratch_pool_.empty()) {
        vkDeviceWaitIdle(device_);
    }
    scratch_pool_.clear();
    return stats;
}

uint32_t VulkanContext::ComputeGroupByNumSubs(uint32_t estimated_groups) {
    uint32_t capacity_per_pass = RoutingConfig::kRadixBins * RoutingConfig::kGroupByMaxGroupsPerWg;
    uint32_t needed = (estimated_groups + capacity_per_pass - 1u) / capacity_per_pass;
    return NextPow2(std::max(1u, needed));
}

} // namespace duckgpu

