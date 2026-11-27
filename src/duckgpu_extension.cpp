#define DUCKDB_EXTENSION_MAIN

#include "duckgpu_extension.hpp"
#include "vulkan_context.hpp"
#include "duckgpu_operators.hpp"
#include "duckgpu_optimizer.hpp"

#include "duckdb/function/table_function.hpp"
#include "duckdb/main/extension/extension_loader.hpp"

#include <cstdio>

namespace duckdb {

struct DuckGpuInfoState : public GlobalTableFunctionState {
    bool emitted = false;
};

static unique_ptr<FunctionData> DuckGpuInfoBind(ClientContext &, TableFunctionBindInput &,
                                                vector<LogicalType> &return_types,
                                                vector<Identifier> &names) {
    names = {"device_name", "subgroup_size", "shared_mem_kb", "host_io_flags",
             "scratch_wc_flags", "embedded_kernels", "shader_int64", "icd_path"};
    return_types = {LogicalType::VARCHAR, LogicalType::UINTEGER, LogicalType::UINTEGER,
                    LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::UINTEGER,
                    LogicalType::BOOLEAN, LogicalType::VARCHAR};
    return nullptr;
}

static unique_ptr<GlobalTableFunctionState> DuckGpuInfoInit(ClientContext &, TableFunctionInitInput &) {
    return make_uniq<DuckGpuInfoState>();
}

static void DuckGpuInfoFunc(ClientContext &, TableFunctionInput &data, DataChunk &output) {
    auto &state = data.global_state->Cast<DuckGpuInfoState>();
    if (state.emitted) {
        output.SetChildCardinality(0);
        return;
    }
    state.emitted = true;

    const auto &info = duckgpu::VulkanContext::Get().Info();
    char io_hex[16], wc_hex[16];
    std::snprintf(io_hex, sizeof(io_hex), "0x%04x", info.host_io_flags);
    std::snprintf(wc_hex, sizeof(wc_hex), "0x%04x", info.scratch_wc_flags);

    output.data[0].SetValue(0, Value(info.device_name));
    output.data[1].SetValue(0, Value::UINTEGER(info.subgroup_size));
    output.data[2].SetValue(0, Value::UINTEGER(info.shared_mem_kb));
    output.data[3].SetValue(0, Value(io_hex));
    output.data[4].SetValue(0, Value(wc_hex));
    output.data[5].SetValue(0, Value::UINTEGER(static_cast<uint32_t>(duckgpu::shaders::kKernelCount)));
    output.data[6].SetValue(0, Value::BOOLEAN(info.has_shader_int64));
    output.data[7].SetValue(0, Value(info.icd_path));
    output.SetChildCardinality(1);
}

static void LoadInternal(ExtensionLoader &loader) {
    loader.SetDescription("Vulkan Compute GPU Acceleration Extension for DuckDB (Adreno/Unified Memory)");
    TableFunction info_fn("duckgpu_info", {}, DuckGpuInfoFunc, DuckGpuInfoBind, DuckGpuInfoInit);
    loader.RegisterFunction(info_fn);
    RegisterDuckGpuOperators(loader);
    duckgpu::RegisterDuckGpuOptimizerAndOptions(loader);
}

void DuckgpuExtension::Load(ExtensionLoader &loader) {
    LoadInternal(loader);
}

std::string DuckgpuExtension::Name() {
    return "duckgpu";
}

std::string DuckgpuExtension::Version() const {
#ifdef EXT_VERSION_DUCKGPU
    return EXT_VERSION_DUCKGPU;
#else
    return "0.1.0-dev";
#endif
}

} // namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(duckgpu, loader) {
    duckdb::LoadInternal(loader);
}

}
