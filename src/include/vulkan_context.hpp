#pragma once

#include "duckgpu_shaders.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckgpu {

// Adreno 840 실측 검증 완료 라우팅 및 하드웨어 상수
struct RoutingConfig {
    static constexpr uint64_t kMinRowsForGpu           = 500000ULL;
    static constexpr uint32_t kFilterOptimalWg         = 128u;
    static constexpr uint32_t kPingPongChunkElems      = 1048576u; // 4 MB x 2 in 18 MB SLC
    static constexpr uint32_t kRadixBins               = 64u;
    static constexpr uint32_t kRadixPartWg             = 64u;
    static constexpr uint32_t kGroupByRadixThreshold   = 10000u;
    static constexpr uint32_t kGroupByMaxGroupsPerWg   = 1200u;    // alpha <= 58% on 2048-slot Shared HT
    static constexpr uint64_t kJoinDirectMaxHtBytes    = 32ULL * 1024 * 1024;
    static constexpr uint64_t kJoinSlcTileBytes        = 8ULL * 1024 * 1024;
    static constexpr uint32_t kKgslMaxBatchesPerSubmit = 8u;       // Android KGSL hangcheck 안전 한도
};

enum class BufferRole : uint8_t {
    HostIO,    // 0x000f 우선: 핀닝 테이블, 입력/출력, 해시 테이블 (43.8 GB/s + Zero-Flush)
    ScratchWC  // 0x0007 우선: 64-Bin Scatter 중간 버퍼 (pairs_buf 등 쓰기 대역폭 우선)
};

struct ScratchPoolStats {
    uint32_t buffer_count = 0;
    double total_mb = 0.0;
};

struct DeviceSummary {
    std::string device_name;
    uint32_t vendor_id = 0;
    uint32_t api_version = 0;
    uint32_t subgroup_size = 0;
    uint32_t shared_mem_kb = 0;
    uint32_t host_io_flags = 0;
    uint32_t scratch_wc_flags = 0;
    bool has_shader_int64 = false;
    bool has_timestamps = false;
    std::string icd_path;
};

// Move-only RAII Vulkan 버퍼 (항상 Host-Mapped 통합 메모리)
class GpuBuffer {
public:
    GpuBuffer() = default;
    GpuBuffer(VkDevice device, VkBuffer buf, VkDeviceMemory mem, void *mapped,
              VkDeviceSize size, VkMemoryPropertyFlags flags);
    ~GpuBuffer();

    GpuBuffer(const GpuBuffer &) = delete;
    GpuBuffer &operator=(const GpuBuffer &) = delete;
    GpuBuffer(GpuBuffer &&other) noexcept;
    GpuBuffer &operator=(GpuBuffer &&other) noexcept;

    void Reset();
    void FlushIfNeeded() const;

    bool Valid() const { return buf_ != VK_NULL_HANDLE; }
    VkBuffer Handle() const { return buf_; }
    void *Mapped() const { return mapped_; }
    VkDeviceSize Size() const { return size_; }
    VkMemoryPropertyFlags Flags() const { return flags_; }
    bool IsCoherent() const { return (flags_ & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0; }

    VkDescriptorBufferInfo DescriptorInfo() const {
        return VkDescriptorBufferInfo{buf_, 0, size_};
    }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkBuffer buf_ = VK_NULL_HANDLE;
    VkDeviceMemory mem_ = VK_NULL_HANDLE;
    void *mapped_ = nullptr;
    VkDeviceSize size_ = 0;
    VkMemoryPropertyFlags flags_ = 0;
};

struct ComputePipeline {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint32_t num_bindings = 0;
    uint32_t push_constant_size = 0;
};

enum class ColumnDType : uint8_t {
    UINT32,
    INT32,
    INT64,
    FLOAT32,
    FLOAT64
};

inline size_t ColumnElemBytes(ColumnDType dt) {
    return (dt == ColumnDType::INT64 || dt == ColumnDType::FLOAT64) ? 8u : 4u;
}

inline const char *ColumnDTypeName(ColumnDType dt) {
    switch (dt) {
        case ColumnDType::UINT32:  return "U32";
        case ColumnDType::INT32:   return "I32";
        case ColumnDType::INT64:   return "I64";
        case ColumnDType::FLOAT32: return "F32";
        case ColumnDType::FLOAT64: return "F64";
    }
    return "?";
}

struct PinnedColumn {
    std::string name;
    ColumnDType dtype = ColumnDType::FLOAT32;
    uint32_t num_elements = 0;
    GpuBuffer buffer; // 16바이트(vec4) 패딩 정렬, 0x000f 상주
};

struct PinnedTable {
    std::string name;
    uint32_t row_count = 0;
    std::unordered_map<std::string, PinnedColumn> columns;
};

class VulkanContext {
public:
    static VulkanContext &Get();

    VulkanContext(const VulkanContext &) = delete;
    VulkanContext &operator=(const VulkanContext &) = delete;

    const DeviceSummary &Info() const { return info_; }
    VkDevice Device() const { return device_; }
    const ComputePipeline &Pipeline(shaders::KernelId id) const {
        return pipelines_[static_cast<size_t>(id)];
    }

    // 0x000f / 0x0007 하이브리드 버퍼 할당
    GpuBuffer CreateBuffer(VkDeviceSize size, BufferRole role) const;

    // 16바이트(vec4) 패딩된 컬럼 버퍼 할당 및 복사
    GpuBuffer UploadColumnPadded(const void *src, uint32_t num_elements, size_t elem_bytes,
                                 BufferRole role = BufferRole::HostIO) const;

    // 실행 컨텍스트(외부 큐 동기화 + 트랜지언트 디스크립터 풀 자동 리셋)
    class ExecutionScope {
    public:
        // exec_mutex_ 보유 상태에서 슬롯별 고수위선 스크래치 버퍼 재사용 (할당 0회)
        GpuBuffer &AcquireScratch(const std::string &slot_key,
                                  VkDeviceSize min_size, BufferRole role);

        VkDescriptorSet BindBuffers(shaders::KernelId id,
                                    const std::vector<const GpuBuffer *> &buffers);

        void SubmitAndWait(const std::function<void(VkCommandBuffer)> &record_fn,
                           const char *stage_tag = "Compute");

        // 슬롯(0/1)별 전용 VkFence/CommandBuffer 비동기 제출 및 완료 회수 (핑퐁 파이프라인 오버랩)
        void SubmitSlotAsync(uint32_t slot,
                             const std::function<void(VkCommandBuffer)> &record_fn);
        void WaitSlot(uint32_t slot);

        // Android KGSL 행 체크 방지용 분할 배치 제출 (기본 최대 8배치/제출)
        void SubmitSplitBatches(
            uint32_t total_batches,
            const std::function<void(VkCommandBuffer, uint32_t batch_begin, uint32_t batch_end)> &record_batch_fn,
            uint32_t max_batches_per_submit = RoutingConfig::kKgslMaxBatchesPerSubmit);

        static void CmdComputeBarrier(VkCommandBuffer cmd);
        static void CmdTransferToComputeBarrier(VkCommandBuffer cmd);

    private:
        friend class VulkanContext;
        explicit ExecutionScope(VulkanContext &ctx);
        VulkanContext &ctx_;
        std::unique_lock<std::mutex> lock_;
    };

    ExecutionScope BeginExecution() { return ExecutionScope(*this); }

    // GPU Pinning 테이블 레지스트리 (CALL duckgpu_pin / unpin 연동)
    void PinTable(PinnedTable table);
    bool UnpinTable(const std::string &table_name);
    const PinnedTable *FindPinnedTable(const std::string &table_name) const;
    std::vector<std::pair<std::string, uint32_t>> ListPinnedTables() const;
    void ClearPinnedTables();

    // 스크래치 버퍼 풀 상태 조회 및 명시적 해제 (CALL duckgpu_clear_scratch() 연동)
    ScratchPoolStats GetScratchPoolStats() const;
    ScratchPoolStats ClearScratchPool();

    // 동적 GROUP BY 서브-필터 횟수 산정 (alpha <= 58% 보장)
    static uint32_t ComputeGroupByNumSubs(uint32_t estimated_groups);

private:
    VulkanContext();
    ~VulkanContext();

    void InitTurnipIcdIfUnset();
    void InitDevice();
    void InitPipelines();
    void Cleanup();

    int FindMemoryType(uint32_t type_filter, BufferRole role) const;
    void RecordAndSubmitLocked(const std::function<void(VkCommandBuffer)> &record_fn,
                               const char *stage_tag);

    DeviceSummary info_{};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    uint32_t compute_qf_ = 0;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;

    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_buf_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkDescriptorPool scratch_desc_pool_ = VK_NULL_HANDLE;

    std::array<ComputePipeline, shaders::kKernelCount> pipelines_{};

    struct ScratchEntry {
        BufferRole role = BufferRole::HostIO;
        GpuBuffer buffer;
    };

    mutable std::mutex exec_mutex_;
    std::unordered_map<std::string, ScratchEntry> scratch_pool_;
    struct SlotSync {
        VkFence fence = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        bool inflight = false;
    };
    void EnsureSlotSync(uint32_t slot);
    void DestroySlotSync();
    SlotSync slot_sync_[2]{};
    mutable std::mutex pin_mutex_;
    std::unordered_map<std::string, PinnedTable> pinned_tables_;
};

} // namespace duckgpu

