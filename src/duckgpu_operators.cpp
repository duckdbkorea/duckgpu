#include "duckgpu_operators.hpp"
#include "vulkan_context.hpp"

#include "duckdb/common/exception.hpp"
#include "duckdb/common/types/hugeint.hpp"
#include "duckdb/common/types/vector.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/database.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace duckdb {

namespace {

using duckgpu::BufferRole;
using duckgpu::ColumnDType;
using duckgpu::GpuBuffer;
using duckgpu::PinnedColumn;
using duckgpu::PinnedTable;
using duckgpu::RoutingConfig;
using duckgpu::VulkanContext;
using duckgpu::shaders::KernelId;

struct LastExecStats {
    std::string op = "none";
    std::string strategy = "none";
    uint64_t input_rows = 0;
    uint64_t output_rows = 0;
    double gpu_ms = 0.0;
    double total_ms = 0.0;
};

std::mutex g_stats_mutex;
LastExecStats g_last_stats;

void RecordStats(std::string op, std::string strategy,
                 uint64_t in_rows, uint64_t out_rows,
                 double gpu_ms, double total_ms) {
    std::lock_guard<std::mutex> g(g_stats_mutex);
    g_last_stats = {std::move(op), std::move(strategy), in_rows, out_rows, gpu_ms, total_ms};
}

std::string ToLowerAscii(const std::string &s) {
    std::string out = s;
    for (char &c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

std::string QuoteIdent(const std::string &id) {
    std::string out = "\"";
    for (char c : id) {
        if (c == '"') {
            out += "\"\"";
        } else {
            out += c;
        }
    }
    out += '"';
    return out;
}

uint32_t NextPow2(uint32_t v) {
    uint32_t p = 1u;
    while (p < v) {
        p <<= 1u;
    }
    return p;
}

const PinnedTable &RequirePinnedTable(const VulkanContext &ctx, const std::string &name) {
    const PinnedTable *tbl = ctx.FindPinnedTable(ToLowerAscii(name));
    if (!tbl) {
        throw InvalidInputException("DuckGPU: Table '%s' is not pinned. Run CALL duckgpu_pin('%s'); first.",
                                    name, name);
    }
    return *tbl;
}

const PinnedColumn &RequirePinnedColumn(const PinnedTable &tbl, const std::string &col_name) {
    auto it = tbl.columns.find(ToLowerAscii(col_name));
    if (it == tbl.columns.end()) {
        throw InvalidInputException("DuckGPU: Column '%s' not found in pinned table '%s'.",
                                    col_name, tbl.name);
    }
    return it->second;
}

// Shader Push Constant & Output Structs (verified ABI)
struct FilterSumF32PC { uint32_t num_elements; float threshold; uint32_t op_code; };
struct FilterSumI32PC { uint32_t num_elements; int32_t threshold; uint32_t op_code; uint32_t is_unsigned; };
struct FilterSum64PC  { uint32_t num_elements; uint32_t op_code; uint32_t thresh_lo; uint32_t thresh_hi; };
struct Int128Partial  { int64_t hi; uint64_t lo; };
struct HistScatterPC { uint32_t num_elements; uint32_t elems_per_wg; };
struct ScanPC        { uint32_t num_wgs; };
struct RadixAggPC    { uint32_t num_subs; uint32_t sub_mask; };
struct ClearPC       { uint32_t num_uvec4; };
struct DirectBuildPC { uint32_t num_dim; uint32_t ht_mask; };
struct DirectProbePC { uint32_t num_fact; uint32_t ht_mask; };
struct BatchJoinPC   { uint32_t bin_start; uint32_t bin_ht_cap; uint32_t wgs_per_bin; };

struct HistW64PC        { uint32_t num_elements; uint32_t elems_per_wg; uint32_t key_mode; };
struct ScatterW64PC     { uint32_t num_elements; uint32_t elems_per_wg; uint32_t key_mode; uint32_t val_mode; };
struct RadixAggW64PC    { uint32_t num_subs; uint32_t sub_mask; uint32_t val_mode; };
struct DirectBuildW64PC { uint32_t num_dim; uint32_t ht_mask; uint32_t key_mode; uint32_t val_mode; };
struct DirectProbeW64PC { uint32_t num_fact; uint32_t ht_mask; uint32_t key_mode; uint32_t fval_mode; uint32_t dval_mode; };
struct BatchProbeW64PC  { uint32_t bin_start; uint32_t bin_ht_cap; uint32_t wgs_per_bin; uint32_t fval_mode; uint32_t dval_mode; };

struct GroupByOutW {
    uint32_t key_lo;
    uint32_t key_hi;
    uint32_t cnt;
    uint32_t _pad0;
    float sum_hi;
    float sum_mid;
    float sum_lo;
    float _pad1;
};

struct JoinHTEntryW {
    uint32_t state;
    uint32_t _pad0;
    uint32_t key_lo;
    uint32_t key_hi;
    uint32_t val_lo;
    uint32_t val_hi;
    uint32_t _pad1;
    uint32_t _pad2;
};

static uint32_t KeyModeFromDType(ColumnDType dt, const std::string &col_name) {
    if (dt == ColumnDType::UINT32) return 0u;
    if (dt == ColumnDType::INT32)  return 1u;
    if (dt == ColumnDType::INT64)  return 2u;
    throw InvalidInputException("DuckGPU: Key column '%s' must be integer (UINTEGER/INTEGER/BIGINT).", col_name);
}

static uint32_t FloatValModeFromDType(ColumnDType dt, const std::string &col_name) {
    if (dt == ColumnDType::FLOAT32) return 0u;
    if (dt == ColumnDType::FLOAT64) return 1u;
    throw InvalidInputException("DuckGPU: Value column '%s' must be FLOAT or DOUBLE.", col_name);
}

struct GroupByOutSlot {
    uint32_t key;
    uint32_t cnt;
    uint32_t sum_lo;
    uint32_t sum_hi;
};

struct JoinHTEntry {
    uint32_t key;
    uint32_t val_bits;
};

struct FilterPartialSum {
    float sum_hi;
    float sum_mid;
    float sum_lo;
    float _pad;
};

struct JoinPartialOut {
    float sum_hi;
    float sum_mid;
    float sum_lo;
    uint32_t cnt;
};

struct NeumaierDouble {
    double sum = 0.0;
    double comp = 0.0;

    inline void Add(double x) {
        double t = sum + x;
        if (std::fabs(sum) >= std::fabs(x)) {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }

    inline double Result() const {
        return sum + comp;
    }
};

// =========================================================================
// 1. CALL duckgpu_pin('table_name')
// =========================================================================
struct PinBindData : public TableFunctionData {
    std::string table_name;
    unique_ptr<FunctionData> Copy() const override {
        auto r = make_uniq<PinBindData>();
        r->table_name = table_name;
        return r;
    }
    bool Equals(const FunctionData &other) const override {
        return table_name == other.Cast<PinBindData>().table_name;
    }
};

struct OneShotState : public GlobalTableFunctionState {
    bool done = false;
};

static unique_ptr<FunctionData> PinBind(ClientContext &, TableFunctionBindInput &input,
                                        vector<LogicalType> &return_types,
                                        vector<Identifier> &names) {
    auto bd = make_uniq<PinBindData>();
    bd->table_name = input.inputs[0].GetValue<string>();
    names = {"table_name", "row_count", "pinned_columns", "total_mb", "pin_ms"};
    return_types = {LogicalType::VARCHAR, LogicalType::UBIGINT, LogicalType::UINTEGER,
                    LogicalType::DOUBLE, LogicalType::DOUBLE};
    return bd;
}

static unique_ptr<GlobalTableFunctionState> OneShotInit(ClientContext &, TableFunctionInitInput &) {
    return make_uniq<OneShotState>();
}

template <typename T>
static void CopyColumnChunk(const UnifiedVectorFormat &vd, idx_t cnt, T *dst, T null_val) {
    const auto *s = UnifiedVectorFormat::GetData<T>(vd);
    if (vd.validity.CannotHaveNull()) {
        for (idx_t r = 0; r < cnt; ++r) dst[r] = s[vd.sel->get_index(r)];
    } else {
        for (idx_t r = 0; r < cnt; ++r) {
            auto idx = vd.sel->get_index(r);
            dst[r] = vd.validity.RowIsValid(idx) ? s[idx] : null_val;
        }
    }
}

static void PinFunc(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
    auto &state = data.global_state->Cast<OneShotState>();
    if (state.done) {
        output.SetChildCardinality(0);
        return;
    }
    state.done = true;

    const auto &bd = data.bind_data->Cast<PinBindData>();
    const auto t0 = std::chrono::high_resolution_clock::now();

    Connection con(*context.db);
    const std::string q_tbl = QuoteIdent(bd.table_name);

    // 1. 행 수 조회 (DuckDB 2.0 QueryResult::Fetch 사용)
    auto cnt_res = con.Query("SELECT CAST(COUNT(*) AS UBIGINT) FROM " + q_tbl);
    if (cnt_res->HasError()) {
        throw InvalidInputException("DuckGPU pin failed: %s", cnt_res->GetError());
    }
    auto cnt_chunk = cnt_res->Fetch();
    if (!cnt_chunk || cnt_chunk->size() == 0) {
        throw InvalidInputException("DuckGPU pin failed: empty COUNT(*) result.");
    }
    UnifiedVectorFormat cnt_vd;
    cnt_chunk->data[0].ToUnifiedFormat(cnt_vd);
    uint64_t row_count_64 = UnifiedVectorFormat::GetData<uint64_t>(cnt_vd)[cnt_vd.sel->get_index(0)];
    if (row_count_64 == 0 || row_count_64 > UINT32_MAX) {
        throw InvalidInputException("DuckGPU pin supports 1 .. 4B rows (got %llu).",
                                    static_cast<unsigned long long>(row_count_64));
    }
    const uint32_t row_count = static_cast<uint32_t>(row_count_64);

    // 2. 스키마 조회 (DESCRIBE 결과를 Fetch로 읽어 수치형 컬럼 분류)
    auto desc_res = con.Query("DESCRIBE " + q_tbl);
    if (desc_res->HasError()) {
        throw InvalidInputException("DuckGPU pin schema query failed: %s", desc_res->GetError());
    }

    struct ColPlan {
        std::string key_name;
        ColumnDType dtype;
        std::string cast_expr;
    };
    std::vector<ColPlan> plans;
    while (true) {
        auto dchunk = desc_res->Fetch();
        if (!dchunk || dchunk->size() == 0) {
            break;
        }
        UnifiedVectorFormat name_vd, type_vd;
        dchunk->data[0].ToUnifiedFormat(name_vd);
        dchunk->data[1].ToUnifiedFormat(type_vd);
        const auto *name_arr = UnifiedVectorFormat::GetData<string_t>(name_vd);
        const auto *type_arr = UnifiedVectorFormat::GetData<string_t>(type_vd);
        for (idx_t r = 0; r < dchunk->size(); ++r) {
            const std::string raw_name = name_arr[name_vd.sel->get_index(r)].GetString();
            const std::string t = ToLowerAscii(type_arr[type_vd.sel->get_index(r)].GetString());
            const std::string q_col = QuoteIdent(raw_name);
            if (t == "float") {
                plans.push_back({ToLowerAscii(raw_name), ColumnDType::FLOAT32,
                                 "CAST(" + q_col + " AS FLOAT)"});
            } else if (t == "double" || t.rfind("decimal", 0) == 0) {
                plans.push_back({ToLowerAscii(raw_name), ColumnDType::FLOAT64,
                                 "CAST(" + q_col + " AS DOUBLE)"});
            } else if (t == "uinteger" || t == "usmallint" || t == "utinyint") {
                plans.push_back({ToLowerAscii(raw_name), ColumnDType::UINT32,
                                 "CAST(" + q_col + " AS UINTEGER)"});
            } else if (t == "integer" || t == "smallint" || t == "tinyint") {
                plans.push_back({ToLowerAscii(raw_name), ColumnDType::INT32,
                                 "CAST(" + q_col + " AS INTEGER)"});
            } else if (t == "bigint" || t == "ubigint") {
                plans.push_back({ToLowerAscii(raw_name), ColumnDType::INT64,
                                 "CAST(" + q_col + " AS BIGINT)"});
            }
        }
    }
    if (plans.empty()) {
        throw InvalidInputException("DuckGPU: Table '%s' has no numeric columns to pin.", bd.table_name);
    }

    // 3. 컬럼별 원소 크기(4B/8B)에 맞춰 0x000f Vulkan 버퍼 사전 할당 (16B 패딩)
    auto &vk = VulkanContext::Get();
    std::vector<GpuBuffer> bufs;
    bufs.reserve(plans.size());
    VkDeviceSize total_padded_bytes = 0;
    std::string select_sql = "SELECT ";
    for (size_t c = 0; c < plans.size(); ++c) {
        if (c > 0) select_sql += ", ";
        select_sql += plans[c].cast_expr;
        const VkDeviceSize elem_bytes   = duckgpu::ColumnElemBytes(plans[c].dtype);
        const VkDeviceSize raw_bytes    = static_cast<VkDeviceSize>(row_count) * elem_bytes;
        const VkDeviceSize padded_bytes = ((raw_bytes + 15u) & ~VkDeviceSize(15u));
        total_padded_bytes += padded_bytes;
        GpuBuffer buf = vk.CreateBuffer(padded_bytes, BufferRole::HostIO);
        if (padded_bytes > raw_bytes) {
            std::memset(static_cast<uint8_t *>(buf.Mapped()) + raw_bytes, 0,
                        static_cast<size_t>(padded_bytes - raw_bytes));
        }
        bufs.push_back(std::move(buf));
    }
    select_sql += " FROM " + q_tbl;

    // 4. QueryResult::Fetch() 청크 단위로 0x000f 버퍼에 적재
    auto stream = con.Query(select_sql);
    if (stream->HasError()) {
        throw InvalidInputException("DuckGPU pin stream failed: %s", stream->GetError());
    }

    uint32_t row_offset = 0;
    while (true) {
        auto chunk = stream->Fetch();
        if (!chunk || chunk->size() == 0) {
            break;
        }
        const idx_t cnt = chunk->size();
        for (size_t c = 0; c < plans.size(); ++c) {
            UnifiedVectorFormat vdata;
            chunk->data[c].ToUnifiedFormat(vdata);
            switch (plans[c].dtype) {
                case ColumnDType::FLOAT32:
                    CopyColumnChunk(vdata, cnt, static_cast<float *>(bufs[c].Mapped()) + row_offset, 0.0f);
                    break;
                case ColumnDType::FLOAT64:
                    CopyColumnChunk(vdata, cnt, static_cast<double *>(bufs[c].Mapped()) + row_offset, 0.0);
                    break;
                case ColumnDType::UINT32:
                    CopyColumnChunk(vdata, cnt, static_cast<uint32_t *>(bufs[c].Mapped()) + row_offset, 0u);
                    break;
                case ColumnDType::INT32:
                    CopyColumnChunk(vdata, cnt, static_cast<int32_t *>(bufs[c].Mapped()) + row_offset, int32_t(0));
                    break;
                case ColumnDType::INT64:
                    CopyColumnChunk(vdata, cnt, static_cast<int64_t *>(bufs[c].Mapped()) + row_offset, int64_t(0));
                    break;
            }
        }
        row_offset += static_cast<uint32_t>(cnt);
    }

    PinnedTable pinned;
    pinned.name = ToLowerAscii(bd.table_name);
    pinned.row_count = row_offset;
    for (size_t c = 0; c < plans.size(); ++c) {
        bufs[c].FlushIfNeeded();
        PinnedColumn pc;
        pc.name = plans[c].key_name;
        pc.dtype = plans[c].dtype;
        pc.num_elements = row_offset;
        pc.buffer = std::move(bufs[c]);
        pinned.columns[pc.name] = std::move(pc);
    }
    vk.PinTable(std::move(pinned));

    const auto t1 = std::chrono::high_resolution_clock::now();
    const double pin_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double total_mb = static_cast<double>(total_padded_bytes) / (1024.0 * 1024.0);

    RecordStats("pin", "HostIO(0x000f)", row_offset, plans.size(), 0.0, pin_ms);

    output.data[0].SetValue(0, Value(bd.table_name));
    output.data[1].SetValue(0, Value::UBIGINT(row_offset));
    output.data[2].SetValue(0, Value::UINTEGER(static_cast<uint32_t>(plans.size())));
    output.data[3].SetValue(0, Value::DOUBLE(total_mb));
    output.data[4].SetValue(0, Value::DOUBLE(pin_ms));
    output.SetChildCardinality(1);
}

// =========================================================================
// 2. CALL duckgpu_unpin('table'), duckgpu_pinned_tables(), duckgpu_clear_scratch()
// =========================================================================
static unique_ptr<FunctionData> UnpinBind(ClientContext &, TableFunctionBindInput &input,
                                          vector<LogicalType> &return_types,
                                          vector<Identifier> &names) {
    auto bd = make_uniq<PinBindData>();
    bd->table_name = input.inputs[0].GetValue<string>();
    names = {"table_name", "unpinned"};
    return_types = {LogicalType::VARCHAR, LogicalType::BOOLEAN};
    return bd;
}

static void UnpinFunc(ClientContext &, TableFunctionInput &data, DataChunk &output) {
    auto &state = data.global_state->Cast<OneShotState>();
    if (state.done) {
        output.SetChildCardinality(0);
        return;
    }
    state.done = true;
    const auto &bd = data.bind_data->Cast<PinBindData>();
    bool removed = VulkanContext::Get().UnpinTable(ToLowerAscii(bd.table_name));
    output.data[0].SetValue(0, Value(bd.table_name));
    output.data[1].SetValue(0, Value::BOOLEAN(removed));
    output.SetChildCardinality(1);
}

static unique_ptr<FunctionData> ClearScratchBind(ClientContext &, TableFunctionBindInput &,
                                                 vector<LogicalType> &return_types,
                                                 vector<Identifier> &names) {
    names = {"freed_buffers", "freed_mb", "clear_ms"};
    return_types = {LogicalType::UINTEGER, LogicalType::DOUBLE, LogicalType::DOUBLE};
    return nullptr;
}

static void ClearScratchFunc(ClientContext &, TableFunctionInput &data, DataChunk &output) {
    auto &state = data.global_state->Cast<OneShotState>();
    if (state.done) {
        output.SetChildCardinality(0);
        return;
    }
    state.done = true;

    const auto t0 = std::chrono::high_resolution_clock::now();
    const auto stats = VulkanContext::Get().ClearScratchPool();
    const auto t1 = std::chrono::high_resolution_clock::now();
    const double clear_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    output.data[0].SetValue(0, Value::UINTEGER(stats.buffer_count));
    output.data[1].SetValue(0, Value::DOUBLE(stats.total_mb));
    output.data[2].SetValue(0, Value::DOUBLE(clear_ms));
    output.SetChildCardinality(1);
}

struct PinnedListState : public GlobalTableFunctionState {
    struct Row {
        std::string name;
        uint64_t rows;
        std::string cols;
        double mb;
    };
    std::vector<Row> rows;
    size_t cursor = 0;
};

static unique_ptr<FunctionData> PinnedListBind(ClientContext &, TableFunctionBindInput &,
                                               vector<LogicalType> &return_types,
                                               vector<Identifier> &names) {
    names = {"table_name", "row_count", "columns", "total_mb"};
    return_types = {LogicalType::VARCHAR, LogicalType::UBIGINT,
                    LogicalType::VARCHAR, LogicalType::DOUBLE};
    return nullptr;
}

static unique_ptr<GlobalTableFunctionState> PinnedListInit(ClientContext &, TableFunctionInitInput &) {
    auto st = make_uniq<PinnedListState>();
    auto &vk = VulkanContext::Get();
    for (const auto &entry : vk.ListPinnedTables()) {
        const PinnedTable *tbl = vk.FindPinnedTable(entry.first);
        if (!tbl) continue;
        std::string col_list;
        VkDeviceSize total_bytes = 0;
        for (const auto &kv : tbl->columns) {
            if (!col_list.empty()) col_list += ", ";
            col_list += kv.first + "(" + duckgpu::ColumnDTypeName(kv.second.dtype) + ")";
            total_bytes += kv.second.buffer.Size();
        }
        st->rows.push_back({tbl->name, tbl->row_count, col_list,
                            static_cast<double>(total_bytes) / (1024.0 * 1024.0)});
    }
    return st;
}

static void PinnedListFunc(ClientContext &, TableFunctionInput &data, DataChunk &output) {
    auto &st = data.global_state->Cast<PinnedListState>();
    idx_t count = 0;
    while (st.cursor < st.rows.size() && count < STANDARD_VECTOR_SIZE) {
        const auto &r = st.rows[st.cursor++];
        output.data[0].SetValue(count, Value(r.name));
        output.data[1].SetValue(count, Value::UBIGINT(r.rows));
        output.data[2].SetValue(count, Value(r.cols));
        output.data[3].SetValue(count, Value::DOUBLE(r.mb));
        count++;
    }
    output.SetChildCardinality(count);
}

// =========================================================================
// 3. SELECT * FROM duckgpu_filter_sum('table', 'col' [, 'gt|ge|lt|le|eq'], threshold)
// =========================================================================
static uint32_t ParseCompareOp(const std::string &raw, std::string &canonical_out) {
    const std::string op = ToLowerAscii(raw);
    if (op == "gt" || op == ">")             { canonical_out = "gt"; return 0u; }
    if (op == "ge" || op == ">=")            { canonical_out = "ge"; return 1u; }
    if (op == "lt" || op == "<")             { canonical_out = "lt"; return 2u; }
    if (op == "le" || op == "<=")            { canonical_out = "le"; return 3u; }
    if (op == "eq" || op == "=" || op == "=="){ canonical_out = "eq"; return 4u; }
    throw InvalidInputException("DuckGPU filter_sum: unsupported op '%s' (use gt, ge, lt, le, eq).", raw);
}

struct FilterSumBindData : public TableFunctionData {
    std::string table_name;
    std::string col_name;
    std::string op_name = "gt";
    uint32_t    op_code = 0u;
    ColumnDType col_dtype = ColumnDType::FLOAT32;
    bool        thresh_is_int = false;
    int64_t     thresh_i64 = 0;
    double      thresh_f64 = 0.0;

    unique_ptr<FunctionData> Copy() const override {
        auto r = make_uniq<FilterSumBindData>();
        *r = *this;
        return r;
    }
    bool Equals(const FunctionData &other) const override {
        const auto &o = other.Cast<FilterSumBindData>();
        return table_name == o.table_name && col_name == o.col_name &&
               op_code == o.op_code && col_dtype == o.col_dtype &&
               thresh_is_int == o.thresh_is_int &&
               thresh_i64 == o.thresh_i64 && thresh_f64 == o.thresh_f64;
    }
};

static unique_ptr<FunctionData> FilterSumBind(ClientContext &, TableFunctionBindInput &input,
                                              vector<LogicalType> &return_types,
                                              vector<Identifier> &names) {
    auto bd = make_uniq<FilterSumBindData>();
    bd->table_name = input.inputs[0].GetValue<string>();
    bd->col_name   = input.inputs[1].GetValue<string>();

    size_t thresh_idx = 2;
    if (input.inputs.size() == 4) {
        bd->op_code = ParseCompareOp(input.inputs[2].GetValue<string>(), bd->op_name);
        thresh_idx  = 3;
    } else {
        bd->op_code = 0u;
        bd->op_name = "gt";
    }

    const Value &tv = input.inputs[thresh_idx];
    if (tv.IsNull()) {
        throw InvalidInputException("DuckGPU filter_sum: threshold cannot be NULL.");
    }
    const auto tid = tv.type().id();
    if (tid == LogicalTypeId::TINYINT || tid == LogicalTypeId::SMALLINT ||
        tid == LogicalTypeId::INTEGER || tid == LogicalTypeId::BIGINT ||
        tid == LogicalTypeId::UTINYINT || tid == LogicalTypeId::USMALLINT ||
        tid == LogicalTypeId::UINTEGER) {
        bd->thresh_is_int = true;
        bd->thresh_i64    = tv.GetValue<int64_t>();
        bd->thresh_f64    = static_cast<double>(bd->thresh_i64);
    } else {
        bd->thresh_is_int = false;
        bd->thresh_f64    = tv.GetValue<double>();
        bd->thresh_i64    = static_cast<int64_t>(bd->thresh_f64);
    }

    // 바인드 시점에 핀닝 컬럼 타입을 조회해 정확한 반환 타입(HUGEINT vs DOUBLE) 결정
    auto &vk = VulkanContext::Get();
    const auto &tbl = RequirePinnedTable(vk, bd->table_name);
    const auto &col = RequirePinnedColumn(tbl, bd->col_name);
    bd->col_dtype = col.dtype;

    const bool is_int_col = (col.dtype == ColumnDType::INT32 ||
                             col.dtype == ColumnDType::UINT32 ||
                             col.dtype == ColumnDType::INT64);
    names = {"total_sum", "match_count", "gpu_ms"};
    return_types = {is_int_col ? LogicalType::HUGEINT : LogicalType::DOUBLE,
                    LogicalType::UBIGINT, LogicalType::DOUBLE};
    return bd;
}

// 소수점 임계값을 정수 컬럼 비교에 맞게 수학적으로 정규화 (false 반환 시 0건 확정)
static bool NormalizeIntThreshold(const FilterSumBindData &bd, int64_t &out_thresh, uint32_t &out_op) {
    out_op = bd.op_code;
    if (bd.thresh_is_int) {
        out_thresh = bd.thresh_i64;
        return true;
    }
    if (std::isnan(bd.thresh_f64)) {
        return false;
    }
    double fl = std::floor(bd.thresh_f64);
    double cl = std::ceil(bd.thresh_f64);
    if (fl == cl) {
        out_thresh = static_cast<int64_t>(fl);
        return true;
    }
    // 비정수 임계값 (예: 50.5)
    switch (bd.op_code) {
        case 0u: out_thresh = static_cast<int64_t>(fl); out_op = 0u; return true; // x > 50.5  <=> x > 50
        case 1u: out_thresh = static_cast<int64_t>(cl); out_op = 1u; return true; // x >= 50.5 <=> x >= 51
        case 2u: out_thresh = static_cast<int64_t>(cl); out_op = 2u; return true; // x < 50.5  <=> x < 51
        case 3u: out_thresh = static_cast<int64_t>(fl); out_op = 3u; return true; // x <= 50.5 <=> x <= 50
        default: return false;                                                    // x == 50.5 <=> never
    }
}

static void FilterSumFunc(ClientContext &, TableFunctionInput &data, DataChunk &output) {
    auto &state = data.global_state->Cast<OneShotState>();
    if (state.done) {
        output.SetChildCardinality(0);
        return;
    }
    state.done = true;

    const auto &bd = data.bind_data->Cast<FilterSumBindData>();
    const auto t_total0 = std::chrono::high_resolution_clock::now();

    auto &vk = VulkanContext::Get();
    const auto &tbl = RequirePinnedTable(vk, bd.table_name);
    const auto &col = RequirePinnedColumn(tbl, bd.col_name);

    const uint32_t wg = RoutingConfig::kFilterOptimalWg;
    double gpu_ms = 0.0;
    uint64_t total_cnt = 0;
    double total_sum_f64 = 0.0;
    __int128 total_sum_i128 = 0;
    std::string strategy;

    if (col.dtype == ColumnDType::FLOAT32) {
        strategy = "FilterSumF32(" + bd.op_name + ",WG=128,TF72)";
        auto scope = vk.BeginExecution();
        GpuBuffer &out_sums   = scope.AcquireScratch("filter_out_sums", wg * sizeof(FilterPartialSum), BufferRole::HostIO);
        GpuBuffer &out_counts = scope.AcquireScratch("filter_out_cnts", wg * sizeof(uint32_t), BufferRole::HostIO);

        const auto &pipe = vk.Pipeline(KernelId::FilterSumV3);
        VkDescriptorSet ds = scope.BindBuffers(KernelId::FilterSumV3, {&col.buffer, &out_sums, &out_counts});
        FilterSumF32PC pc{col.num_elements, static_cast<float>(bd.thresh_f64), bd.op_code};

        const auto tg0 = std::chrono::high_resolution_clock::now();
        scope.SubmitAndWait([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, wg, 1, 1);
        }, "FilterSumF32");
        const auto tg1 = std::chrono::high_resolution_clock::now();
        gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

        const auto *sums = static_cast<const FilterPartialSum *>(out_sums.Mapped());
        const auto *cnts = static_cast<const uint32_t *>(out_counts.Mapped());
        NeumaierDouble sum_acc;
        for (uint32_t i = 0; i < wg; ++i) {
            sum_acc.Add(static_cast<double>(sums[i].sum_hi));
            sum_acc.Add(static_cast<double>(sums[i].sum_mid));
            sum_acc.Add(static_cast<double>(sums[i].sum_lo));
            total_cnt += static_cast<uint64_t>(cnts[i]);
        }
        total_sum_f64 = sum_acc.Result();
    } else if (col.dtype == ColumnDType::FLOAT64) {
        strategy = "FilterSumF64(" + bd.op_name + ",WG=128,TF72)";
        auto scope = vk.BeginExecution();
        GpuBuffer &out_sums   = scope.AcquireScratch("filter_out_sums", wg * sizeof(FilterPartialSum), BufferRole::HostIO);
        GpuBuffer &out_counts = scope.AcquireScratch("filter_out_cnts", wg * sizeof(uint32_t), BufferRole::HostIO);

        const auto &pipe = vk.Pipeline(KernelId::FilterSumF64);
        VkDescriptorSet ds = scope.BindBuffers(KernelId::FilterSumF64, {&col.buffer, &out_sums, &out_counts});
        uint64_t t_bits = 0;
        std::memcpy(&t_bits, &bd.thresh_f64, sizeof(t_bits));
        FilterSum64PC pc{col.num_elements, bd.op_code,
                         static_cast<uint32_t>(t_bits & 0xFFFFFFFFULL),
                         static_cast<uint32_t>(t_bits >> 32)};

        const auto tg0 = std::chrono::high_resolution_clock::now();
        scope.SubmitAndWait([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, wg, 1, 1);
        }, "FilterSumF64");
        const auto tg1 = std::chrono::high_resolution_clock::now();
        gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

        const auto *sums = static_cast<const FilterPartialSum *>(out_sums.Mapped());
        const auto *cnts = static_cast<const uint32_t *>(out_counts.Mapped());
        NeumaierDouble sum_acc;
        for (uint32_t i = 0; i < wg; ++i) {
            sum_acc.Add(static_cast<double>(sums[i].sum_hi));
            sum_acc.Add(static_cast<double>(sums[i].sum_mid));
            sum_acc.Add(static_cast<double>(sums[i].sum_lo));
            total_cnt += static_cast<uint64_t>(cnts[i]);
        }
        total_sum_f64 = sum_acc.Result();
    } else if (col.dtype == ColumnDType::INT32 || col.dtype == ColumnDType::UINT32) {
        const bool is_u32 = (col.dtype == ColumnDType::UINT32);
        strategy = std::string(is_u32 ? "FilterSumU32(" : "FilterSumI32(") + bd.op_name + ",WG=128)";
        int64_t norm_t = 0;
        uint32_t norm_op = bd.op_code;
        if (NormalizeIntThreshold(bd, norm_t, norm_op)) {
            const int64_t lo_lim = is_u32 ? 0LL : static_cast<int64_t>(INT32_MIN);
            const int64_t hi_lim = is_u32 ? static_cast<int64_t>(UINT32_MAX) : static_cast<int64_t>(INT32_MAX);
            // 32-bit 범위 밖 임계값은 클램핑·단축 처리
            bool run_gpu = true;
            if (norm_t < lo_lim) {
                if (norm_op == 0u || norm_op == 1u) { norm_t = lo_lim; norm_op = 1u; } // 전체 매칭
                else { run_gpu = false; }
            } else if (norm_t > hi_lim) {
                if (norm_op == 2u || norm_op == 3u) { norm_t = hi_lim; norm_op = 3u; } // 전체 매칭
                else { run_gpu = false; }
            }
            if (run_gpu) {
                auto scope = vk.BeginExecution();
                GpuBuffer &out_sums   = scope.AcquireScratch("filter_out_sums", wg * sizeof(int64_t), BufferRole::HostIO);
                GpuBuffer &out_counts = scope.AcquireScratch("filter_out_cnts", wg * sizeof(uint32_t), BufferRole::HostIO);

                const auto &pipe = vk.Pipeline(KernelId::FilterSumI32);
                VkDescriptorSet ds = scope.BindBuffers(KernelId::FilterSumI32, {&col.buffer, &out_sums, &out_counts});
                int32_t t32 = is_u32 ? static_cast<int32_t>(static_cast<uint32_t>(norm_t))
                                     : static_cast<int32_t>(norm_t);
                FilterSumI32PC pc{col.num_elements, t32, norm_op, is_u32 ? 1u : 0u};

                const auto tg0 = std::chrono::high_resolution_clock::now();
                scope.SubmitAndWait([&](VkCommandBuffer cmd) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
                    vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(cmd, wg, 1, 1);
                }, "FilterSumI32");
                const auto tg1 = std::chrono::high_resolution_clock::now();
                gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

                const auto *sums = static_cast<const int64_t *>(out_sums.Mapped());
                const auto *cnts = static_cast<const uint32_t *>(out_counts.Mapped());
                for (uint32_t i = 0; i < wg; ++i) {
                    total_sum_i128 += static_cast<__int128>(sums[i]);
                    total_cnt += static_cast<uint64_t>(cnts[i]);
                }
            }
        }
    } else { // ColumnDType::INT64
        strategy = "FilterSumI64(" + bd.op_name + ",WG=128,I128)";
        int64_t norm_t = 0;
        uint32_t norm_op = bd.op_code;
        if (NormalizeIntThreshold(bd, norm_t, norm_op)) {
            auto scope = vk.BeginExecution();
            GpuBuffer &out_sums   = scope.AcquireScratch("filter_out_sums", wg * sizeof(Int128Partial), BufferRole::HostIO);
            GpuBuffer &out_counts = scope.AcquireScratch("filter_out_cnts", wg * sizeof(uint32_t), BufferRole::HostIO);

            const auto &pipe = vk.Pipeline(KernelId::FilterSumI64);
            VkDescriptorSet ds = scope.BindBuffers(KernelId::FilterSumI64, {&col.buffer, &out_sums, &out_counts});
            const uint64_t t_bits = static_cast<uint64_t>(norm_t);
            FilterSum64PC pc{col.num_elements, norm_op,
                             static_cast<uint32_t>(t_bits & 0xFFFFFFFFULL),
                             static_cast<uint32_t>(t_bits >> 32)};

            const auto tg0 = std::chrono::high_resolution_clock::now();
            scope.SubmitAndWait([&](VkCommandBuffer cmd) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout, 0, 1, &ds, 0, nullptr);
                vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, wg, 1, 1);
            }, "FilterSumI64");
            const auto tg1 = std::chrono::high_resolution_clock::now();
            gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

            const auto *sums = static_cast<const Int128Partial *>(out_sums.Mapped());
            const auto *cnts = static_cast<const uint32_t *>(out_counts.Mapped());
            for (uint32_t i = 0; i < wg; ++i) {
                __int128 part = (static_cast<__int128>(sums[i].hi) << 64) |
                                 static_cast<__int128>(static_cast<unsigned __int128>(sums[i].lo));
                total_sum_i128 += part;
                total_cnt += static_cast<uint64_t>(cnts[i]);
            }
        }
    }

    const auto t_total1 = std::chrono::high_resolution_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
    RecordStats("filter_sum", strategy, col.num_elements, total_cnt, gpu_ms, total_ms);

    const bool is_int_col = (col.dtype == ColumnDType::INT32 ||
                             col.dtype == ColumnDType::UINT32 ||
                             col.dtype == ColumnDType::INT64);
    if (is_int_col) {
        hugeint_t h;
        h.lower = static_cast<uint64_t>(total_sum_i128);
        h.upper = static_cast<int64_t>(total_sum_i128 >> 64);
        output.data[0].SetValue(0, Value::HUGEINT(h));
    } else {
        output.data[0].SetValue(0, Value::DOUBLE(total_sum_f64));
    }
    output.data[1].SetValue(0, Value::UBIGINT(total_cnt));
    output.data[2].SetValue(0, Value::DOUBLE(gpu_ms));
    output.SetChildCardinality(1);
}

// =========================================================================
// 4. SELECT * FROM duckgpu_groupby('table', 'key_col', 'val_col' [, est_groups])
// =========================================================================
struct GroupByBindData : public TableFunctionData {
    std::string table_name;
    std::string key_col;
    std::string val_col;
    uint32_t est_groups = 100000u;
    ColumnDType key_dtype = ColumnDType::UINT32;
    ColumnDType val_dtype = ColumnDType::FLOAT32;
    bool with_minmax = false;

    unique_ptr<FunctionData> Copy() const override {
        auto r = make_uniq<GroupByBindData>();
        *r = *this;
        return r;
    }
    bool Equals(const FunctionData &other) const override {
        const auto &o = other.Cast<GroupByBindData>();
        return table_name == o.table_name && key_col == o.key_col &&
               val_col == o.val_col && est_groups == o.est_groups &&
               key_dtype == o.key_dtype && val_dtype == o.val_dtype && with_minmax == o.with_minmax;
    }
};

struct GroupByOutSlotExt {
    uint32_t key;
    uint32_t cnt;
    uint32_t sum_lo;
    uint32_t sum_hi;
    float    min_val;
    float    max_val;
};

struct GroupByOutWExt {
    uint32_t key_lo;
    uint32_t key_hi;
    uint32_t cnt;
    uint32_t _pad0;
    float    sum_hi;
    float    sum_mid;
    float    sum_lo;
    uint32_t _pad1;
    uint32_t min_lo;
    uint32_t min_hi;
    uint32_t max_lo;
    uint32_t max_hi;
};

struct GroupByState : public GlobalTableFunctionState {
    bool is_wide = false;
    ColumnDType key_dtype = ColumnDType::UINT32;
    std::vector<GroupByOutSlot> groups_narrow;
    std::vector<GroupByOutSlotExt> groups_ext;
    bool with_minmax = false;
    std::vector<GroupByOutW>    groups_wide;
    std::vector<GroupByOutWExt> groups_wide_ext;
    ColumnDType val_dtype = ColumnDType::FLOAT32;
    size_t cursor = 0;
};

static unique_ptr<FunctionData> GroupByBind(ClientContext &, TableFunctionBindInput &input,
                                            vector<LogicalType> &return_types,
                                            vector<Identifier> &names) {
    auto bd = make_uniq<GroupByBindData>();
    bd->table_name = input.inputs[0].GetValue<string>();
    bd->key_col    = input.inputs[1].GetValue<string>();
    bd->val_col    = input.inputs[2].GetValue<string>();
    if (input.inputs.size() >= 4) {
        int64_t hint = input.inputs[3].GetValue<int64_t>();
        bd->est_groups = static_cast<uint32_t>(std::max<int64_t>(1, hint));
    }

    auto &vk = VulkanContext::Get();
    const auto &tbl  = RequirePinnedTable(vk, bd->table_name);
    const auto &kcol = RequirePinnedColumn(tbl, bd->key_col);
    const auto &vcol = RequirePinnedColumn(tbl, bd->val_col);
    (void)KeyModeFromDType(kcol.dtype, bd->key_col);
    (void)FloatValModeFromDType(vcol.dtype, bd->val_col);

    bd->key_dtype = kcol.dtype;
    bd->val_dtype = vcol.dtype;

    LogicalType key_sql_type = (kcol.dtype == ColumnDType::INT64) ? LogicalType::BIGINT
                             : (kcol.dtype == ColumnDType::INT32) ? LogicalType::INTEGER
                                                                  : LogicalType::UINTEGER;
    names = {"key", "total_sum", "row_cnt", "avg_val"};
    return_types = {key_sql_type, LogicalType::DOUBLE, LogicalType::UBIGINT, LogicalType::DOUBLE};
    return bd;
}

static unique_ptr<FunctionData> GroupByMultiBind(ClientContext &context, TableFunctionBindInput &input,
                                                 vector<LogicalType> &return_types,
                                                 vector<Identifier> &names) {
    auto bd_base = GroupByBind(context, input, return_types, names);
    auto &bd = bd_base->Cast<GroupByBindData>();
    bd.with_minmax = true;
    LogicalType key_sql_type = (bd.key_dtype == ColumnDType::INT64) ? LogicalType::BIGINT
                             : (bd.key_dtype == ColumnDType::INT32) ? LogicalType::INTEGER
                                                                    : LogicalType::UINTEGER;
    LogicalType val_sql_type = (bd.val_dtype == ColumnDType::FLOAT64) ? LogicalType::DOUBLE
                                                                      : LogicalType::FLOAT;
    names = {"key", "total_sum", "row_cnt", "min_val", "max_val", "avg_val"};
    return_types = {key_sql_type, LogicalType::DOUBLE, LogicalType::UBIGINT,
                    val_sql_type, val_sql_type, LogicalType::DOUBLE};
    return bd_base;
}

static unique_ptr<GlobalTableFunctionState> GroupByInit(ClientContext &, TableFunctionInitInput &input) {
    const auto &bd = input.bind_data->Cast<GroupByBindData>();
    const auto t_total0 = std::chrono::high_resolution_clock::now();

    auto &vk = VulkanContext::Get();
    const auto &tbl  = RequirePinnedTable(vk, bd.table_name);
    const auto &kcol = RequirePinnedColumn(tbl, bd.key_col);
    const auto &vcol = RequirePinnedColumn(tbl, bd.val_col);

    const uint32_t key_mode = KeyModeFromDType(kcol.dtype, bd.key_col);
    const uint32_t val_mode = FloatValModeFromDType(vcol.dtype, bd.val_col);
    const bool use_wide = (kcol.dtype != ColumnDType::UINT32 || vcol.dtype != ColumnDType::FLOAT32);

    const uint32_t n = tbl.row_count;
    const uint32_t bins = RoutingConfig::kRadixBins;
    const uint32_t wg_part = RoutingConfig::kRadixPartWg;
    const uint32_t elems_per_wg = (((n + wg_part - 1u) / wg_part) + 3u) & ~3u;

    auto st = make_uniq<GroupByState>();
    st->is_wide   = use_wide;
    st->with_minmax = bd.with_minmax;
    st->key_dtype = kcol.dtype;
    st->val_dtype = vcol.dtype;

    double gpu_ms = 0.0;
    uint32_t num_subs = 1u;

    if (!use_wide) {
        // 기존 32-bit 고속 경로 (UINT32 키 + FLOAT32 값)
        num_subs = VulkanContext::ComputeGroupByNumSubs(std::min(n, bd.est_groups));
        if (bd.with_minmax) {
            num_subs = (bd.est_groups == 100000u)
                           ? 2u
                           : std::min<uint32_t>(8u, num_subs * 2u);
        }

        auto scope = vk.BeginExecution();
        GpuBuffer &wg_hist = scope.AcquireScratch("part_hist_0", wg_part * bins * sizeof(uint32_t), BufferRole::HostIO);
        GpuBuffer &wg_off  = scope.AcquireScratch("part_off_0",  wg_part * bins * sizeof(uint32_t), BufferRole::HostIO);
        GpuBuffer &bin_off = scope.AcquireScratch("part_bin_0",  (bins + 1u) * sizeof(uint32_t),    BufferRole::HostIO);
        GpuBuffer &pairs   = scope.AcquireScratch("pairs_main",  static_cast<VkDeviceSize>(n) * 8u, BufferRole::ScratchWC);
        GpuBuffer &out_cnt = scope.AcquireScratch("gb_out_cnt",  2u * sizeof(uint32_t),             BufferRole::HostIO);

        const auto &p_hist    = vk.Pipeline(KernelId::RadixHistV2);
        const auto &p_scan    = vk.Pipeline(KernelId::RadixScanV2);
        const auto &p_scatter = vk.Pipeline(KernelId::RadixScatterV2);
        const KernelId agg_kid = bd.with_minmax ? KernelId::RadixAggV4Ext : KernelId::RadixAggV4;
        const auto &p_agg     = vk.Pipeline(agg_kid);

        VkDescriptorSet ds_hist = scope.BindBuffers(KernelId::RadixHistV2, {&kcol.buffer, &wg_hist});
        VkDescriptorSet ds_scan = scope.BindBuffers(KernelId::RadixScanV2, {&wg_hist, &wg_off, &bin_off});
        VkDescriptorSet ds_scat = scope.BindBuffers(KernelId::RadixScatterV2,
                                                    {&kcol.buffer, &vcol.buffer, &wg_off, &pairs});

        HistScatterPC hs_pc{n, elems_per_wg};
        ScanPC sc_pc{wg_part};

        const auto tg0 = std::chrono::high_resolution_clock::now();
        scope.SubmitAndWait([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_hist.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_hist.layout, 0, 1, &ds_hist, 0, nullptr);
            vkCmdPushConstants(cmd, p_hist.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hs_pc), &hs_pc);
            vkCmdDispatch(cmd, wg_part, 1, 1);
            VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan.layout, 0, 1, &ds_scan, 0, nullptr);
            vkCmdPushConstants(cmd, p_scan.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sc_pc), &sc_pc);
            vkCmdDispatch(cmd, 1, 1, 1);
            VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scatter.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scatter.layout, 0, 1, &ds_scat, 0, nullptr);
            vkCmdPushConstants(cmd, p_scatter.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hs_pc), &hs_pc);
            vkCmdDispatch(cmd, wg_part, 1, 1);
        }, "GroupBy-RadixPartition");
        const auto tg1 = std::chrono::high_resolution_clock::now();
        gpu_ms += std::chrono::duration<double, std::milli>(tg1 - tg0).count();

        for (int attempt = 0; attempt < 4; ++attempt) {
            const uint32_t max_out = bins * num_subs * 2048u;
            GpuBuffer &out_groups = scope.AcquireScratch(
                "gb_out_groups", static_cast<VkDeviceSize>(max_out) * (bd.with_minmax ? sizeof(GroupByOutSlotExt) : sizeof(GroupByOutSlot)), BufferRole::HostIO);

            VkDescriptorSet ds_agg = scope.BindBuffers(agg_kid,
                                                       {&pairs, &bin_off, &out_groups, &out_cnt});
            RadixAggPC agg_pc{num_subs, num_subs - 1u};

            const auto ta0 = std::chrono::high_resolution_clock::now();
            scope.SubmitAndWait([&](VkCommandBuffer cmd) {
                vkCmdFillBuffer(cmd, out_cnt.Handle(), 0, 2u * sizeof(uint32_t), 0u);
                VulkanContext::ExecutionScope::CmdTransferToComputeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_agg.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_agg.layout, 0, 1, &ds_agg, 0, nullptr);
                vkCmdPushConstants(cmd, p_agg.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(agg_pc), &agg_pc);
                vkCmdDispatch(cmd, bins * num_subs, 1, 1);
            }, "GroupBy-RadixAggV4");
            const auto ta1 = std::chrono::high_resolution_clock::now();
            gpu_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

            const auto *cnts = static_cast<const uint32_t *>(out_cnt.Mapped());
            const uint32_t num_groups = cnts[0];
            const uint32_t overflows  = cnts[1];

            if (overflows == 0u) {
                if (bd.with_minmax) {
                    st->groups_ext.resize(num_groups);
                    if (num_groups > 0) {
                        std::memcpy(st->groups_ext.data(), out_groups.Mapped(),
                                    static_cast<size_t>(num_groups) * sizeof(GroupByOutSlotExt));
                    }
                } else {
                    st->groups_narrow.resize(num_groups);
                    if (num_groups > 0) {
                        std::memcpy(st->groups_narrow.data(), out_groups.Mapped(),
                                    static_cast<size_t>(num_groups) * sizeof(GroupByOutSlot));
                    }
                }
                break;
            }
            num_subs *= 2u;
            if (attempt == 3) {
                throw InvalidInputException("DuckGPU groupby: shared HT overflow even at num_subs=%u.", num_subs);
            }
        }
    } else {
        // 64-bit Wide 경로 (INT64/INT32 키 또는 DOUBLE 값 -> 1024-slot 28KB Shared HT + TF72)
        const uint32_t kWideMaxGroupsPerWg = bd.with_minmax ? 320u : 640u;
        if (bd.est_groups == 100000u) {
            // 기본 힌트일 때는 2xSub(MinMax) / 1xSub(일반)로 시작해 오버플로 시에만 자동 2배 확장
            num_subs = bd.with_minmax ? 2u : 1u;
        } else {
            uint32_t est = std::min(n, bd.est_groups);
            uint32_t cap_per_pass = bins * kWideMaxGroupsPerWg;
            num_subs = NextPow2(std::max(1u, (est + cap_per_pass - 1u) / cap_per_pass));
        }

        auto scope = vk.BeginExecution();
        GpuBuffer &wg_hist = scope.AcquireScratch("part_hist_0", wg_part * bins * sizeof(uint32_t),  BufferRole::HostIO);
        GpuBuffer &wg_off  = scope.AcquireScratch("part_off_0",  wg_part * bins * sizeof(uint32_t),  BufferRole::HostIO);
        GpuBuffer &bin_off = scope.AcquireScratch("part_bin_0",  (bins + 1u) * sizeof(uint32_t),     BufferRole::HostIO);
        GpuBuffer &pairs   = scope.AcquireScratch("pairs_main",  static_cast<VkDeviceSize>(n) * 16u, BufferRole::ScratchWC);
        GpuBuffer &out_cnt = scope.AcquireScratch("gb_out_cnt",  2u * sizeof(uint32_t),              BufferRole::HostIO);

        const auto &p_hist    = vk.Pipeline(KernelId::RadixHistW64);
        const auto &p_scan    = vk.Pipeline(KernelId::RadixScanW64);
        const auto &p_scatter = vk.Pipeline(KernelId::RadixScatterW64);
        const KernelId w_agg_kid = bd.with_minmax ? KernelId::RadixAggW64Ext : KernelId::RadixAggW64;
        const auto &p_agg     = vk.Pipeline(w_agg_kid);

        VkDescriptorSet ds_hist = scope.BindBuffers(KernelId::RadixHistW64, {&kcol.buffer, &wg_hist});
        VkDescriptorSet ds_scan = scope.BindBuffers(KernelId::RadixScanW64, {&wg_hist, &wg_off, &bin_off});
        VkDescriptorSet ds_scat = scope.BindBuffers(KernelId::RadixScatterW64,
                                                    {&kcol.buffer, &vcol.buffer, &wg_off, &pairs});

        HistW64PC    h_pc{n, elems_per_wg, key_mode};
        ScanPC       sc_pc{wg_part};
        ScatterW64PC s_pc{n, elems_per_wg, key_mode, val_mode};

        const auto tg0 = std::chrono::high_resolution_clock::now();
        scope.SubmitAndWait([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_hist.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_hist.layout, 0, 1, &ds_hist, 0, nullptr);
            vkCmdPushConstants(cmd, p_hist.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(h_pc), &h_pc);
            vkCmdDispatch(cmd, wg_part, 1, 1);
            VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan.layout, 0, 1, &ds_scan, 0, nullptr);
            vkCmdPushConstants(cmd, p_scan.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sc_pc), &sc_pc);
            vkCmdDispatch(cmd, 1, 1, 1);
            VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scatter.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scatter.layout, 0, 1, &ds_scat, 0, nullptr);
            vkCmdPushConstants(cmd, p_scatter.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(s_pc), &s_pc);
            vkCmdDispatch(cmd, wg_part, 1, 1);
        }, "GroupBy-RadixPartitionW64");
        const auto tg1 = std::chrono::high_resolution_clock::now();
        gpu_ms += std::chrono::duration<double, std::milli>(tg1 - tg0).count();

        for (int attempt = 0; attempt < 5; ++attempt) {
            const uint32_t max_out = bins * num_subs * (bd.with_minmax ? 512u : 1024u);
            const size_t slot_sz = bd.with_minmax ? sizeof(GroupByOutWExt) : sizeof(GroupByOutW);
            GpuBuffer &out_groups = scope.AcquireScratch(
                "gb_out_groups", static_cast<VkDeviceSize>(max_out) * slot_sz, BufferRole::HostIO);

            VkDescriptorSet ds_agg = scope.BindBuffers(w_agg_kid,
                                                       {&pairs, &bin_off, &out_groups, &out_cnt});
            RadixAggW64PC agg_pc{num_subs, num_subs - 1u, val_mode};

            const auto ta0 = std::chrono::high_resolution_clock::now();
            scope.SubmitAndWait([&](VkCommandBuffer cmd) {
                vkCmdFillBuffer(cmd, out_cnt.Handle(), 0, 2u * sizeof(uint32_t), 0u);
                VulkanContext::ExecutionScope::CmdTransferToComputeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_agg.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_agg.layout, 0, 1, &ds_agg, 0, nullptr);
                vkCmdPushConstants(cmd, p_agg.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(agg_pc), &agg_pc);
                vkCmdDispatch(cmd, bins * num_subs, 1, 1);
            }, "GroupBy-RadixAggW64");
            const auto ta1 = std::chrono::high_resolution_clock::now();
            gpu_ms += std::chrono::duration<double, std::milli>(ta1 - ta0).count();

            const auto *cnts = static_cast<const uint32_t *>(out_cnt.Mapped());
            const uint32_t num_groups = cnts[0];
            const uint32_t overflows  = cnts[1];

            if (overflows == 0u) {
                if (bd.with_minmax) {
                    st->groups_wide_ext.resize(num_groups);
                    if (num_groups > 0) {
                        std::memcpy(st->groups_wide_ext.data(), out_groups.Mapped(),
                                    static_cast<size_t>(num_groups) * sizeof(GroupByOutWExt));
                    }
                } else {
                    st->groups_wide.resize(num_groups);
                    if (num_groups > 0) {
                        std::memcpy(st->groups_wide.data(), out_groups.Mapped(),
                                    static_cast<size_t>(num_groups) * sizeof(GroupByOutW));
                    }
                }
                break;
            }
            num_subs *= 2u;
            if (attempt == 4) {
                throw InvalidInputException("DuckGPU groupby(W64): shared HT overflow even at num_subs=%u.", num_subs);
            }
        }
    }

    const auto t_total1 = std::chrono::high_resolution_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
    const size_t out_n = use_wide
        ? (bd.with_minmax ? st->groups_wide_ext.size() : st->groups_wide.size())
        : (bd.with_minmax ? st->groups_ext.size() : st->groups_narrow.size());
    std::string strat = use_wide
        ? (std::string("Radix64W(") + duckgpu::ColumnDTypeName(kcol.dtype) + "," +
           duckgpu::ColumnDTypeName(vcol.dtype) + "," + std::to_string(num_subs) + "xSub,TF72" +
           (bd.with_minmax ? ",MinMax)" : ")"))
        : (bd.with_minmax
               ? ("Radix64+Shared24KExt(" + std::to_string(num_subs) + "xSub,MinMax)")
               : ("Radix64+Shared32K(" + std::to_string(num_subs) + "xSub)"));
    RecordStats("groupby", std::move(strat), n, out_n, gpu_ms, total_ms);
    return st;
}

static void GroupByFunc(ClientContext &, TableFunctionInput &data, DataChunk &output) {
    auto &st = data.global_state->Cast<GroupByState>();
    const size_t total = st.is_wide ? (st.with_minmax ? st.groups_wide_ext.size() : st.groups_wide.size()) : (st.with_minmax ? st.groups_ext.size() : st.groups_narrow.size());
    const size_t remaining = total - st.cursor;
    const idx_t count = static_cast<idx_t>(std::min<size_t>(remaining, STANDARD_VECTOR_SIZE));
    if (count == 0) {
        output.SetChildCardinality(0);
        return;
    }

    auto *out_sums = FlatVector::GetDataMutable<double>(output.data[1]);
    auto *out_cnts = FlatVector::GetDataMutable<uint64_t>(output.data[2]);

    if (!st.is_wide && st.with_minmax) {
        constexpr double kFixedScale = 4096.0;
        auto *out_keys = FlatVector::GetDataMutable<uint32_t>(output.data[0]);
        auto *out_mins = FlatVector::GetDataMutable<float>(output.data[3]);
        auto *out_maxs = FlatVector::GetDataMutable<float>(output.data[4]);
        auto *out_avgs = FlatVector::GetDataMutable<double>(output.data[5]);
        const GroupByOutSlotExt *src = st.groups_ext.data() + st.cursor;
        for (idx_t i = 0; i < count; ++i) {
            const auto &g = src[i];
            const uint64_t bits = (static_cast<uint64_t>(g.sum_hi) << 32) |
                                   static_cast<uint64_t>(g.sum_lo);
            out_keys[i] = g.key;
            out_sums[i] = static_cast<double>(static_cast<int64_t>(bits)) / kFixedScale;
            out_cnts[i] = static_cast<uint64_t>(g.cnt);
            out_mins[i] = g.min_val;
            out_maxs[i] = g.max_val;
            out_avgs[i] = (g.cnt > 0u) ? (out_sums[i] / static_cast<double>(g.cnt)) : 0.0;
        }
        st.cursor += static_cast<size_t>(count);
        output.SetChildCardinality(count);
        return;
    }

    if (!st.is_wide) {
        constexpr double kFixedScale = 4096.0;
        auto *out_keys = FlatVector::GetDataMutable<uint32_t>(output.data[0]);
        const GroupByOutSlot *src = st.groups_narrow.data() + st.cursor;
        for (idx_t i = 0; i < count; ++i) {
            const auto &g = src[i];
            const uint64_t bits = (static_cast<uint64_t>(g.sum_hi) << 32) |
                                   static_cast<uint64_t>(g.sum_lo);
            out_keys[i] = g.key;
            out_sums[i] = static_cast<double>(static_cast<int64_t>(bits)) / kFixedScale;
            out_cnts[i] = static_cast<uint64_t>(g.cnt);
        }
    } else if (st.with_minmax) {
        const GroupByOutWExt *src = st.groups_wide_ext.data() + st.cursor;
        auto *out_avgs = FlatVector::GetDataMutable<double>(output.data[5]);
        const bool is_f64 = (st.val_dtype == ColumnDType::FLOAT64);
        double *out_mins_d = is_f64 ? FlatVector::GetDataMutable<double>(output.data[3]) : nullptr;
        double *out_maxs_d = is_f64 ? FlatVector::GetDataMutable<double>(output.data[4]) : nullptr;
        float  *out_mins_f = !is_f64 ? FlatVector::GetDataMutable<float>(output.data[3]) : nullptr;
        float  *out_maxs_f = !is_f64 ? FlatVector::GetDataMutable<float>(output.data[4]) : nullptr;

        auto *k64 = (st.key_dtype == ColumnDType::INT64) ? FlatVector::GetDataMutable<int64_t>(output.data[0]) : nullptr;
        auto *k32 = (st.key_dtype == ColumnDType::INT32) ? FlatVector::GetDataMutable<int32_t>(output.data[0]) : nullptr;
        auto *ku32 = (st.key_dtype == ColumnDType::UINT32) ? FlatVector::GetDataMutable<uint32_t>(output.data[0]) : nullptr;

        for (idx_t i = 0; i < count; ++i) {
            const auto &g = src[i];
            if (k64) {
                uint64_t kb = (static_cast<uint64_t>(g.key_hi) << 32) | static_cast<uint64_t>(g.key_lo);
                k64[i] = static_cast<int64_t>(kb);
            } else if (k32) {
                k32[i] = static_cast<int32_t>(g.key_lo);
            } else {
                ku32[i] = g.key_lo;
            }
            out_sums[i] = static_cast<double>(g.sum_hi) +
                          (static_cast<double>(g.sum_mid) + static_cast<double>(g.sum_lo));
            out_cnts[i] = static_cast<uint64_t>(g.cnt);
            if (is_f64) {
                uint64_t mnb = (static_cast<uint64_t>(g.min_hi) << 32) | static_cast<uint64_t>(g.min_lo);
                uint64_t mxb = (static_cast<uint64_t>(g.max_hi) << 32) | static_cast<uint64_t>(g.max_lo);
                std::memcpy(&out_mins_d[i], &mnb, sizeof(double));
                std::memcpy(&out_maxs_d[i], &mxb, sizeof(double));
            } else {
                std::memcpy(&out_mins_f[i], &g.min_lo, sizeof(float));
                std::memcpy(&out_maxs_f[i], &g.max_lo, sizeof(float));
            }
            out_avgs[i] = (g.cnt > 0u) ? (out_sums[i] / static_cast<double>(g.cnt)) : 0.0;
        }
        st.cursor += static_cast<size_t>(count);
        output.SetChildCardinality(count);
        return;
    } else {
        const GroupByOutW *src = st.groups_wide.data() + st.cursor;
        if (st.key_dtype == ColumnDType::INT64) {
            auto *out_keys = FlatVector::GetDataMutable<int64_t>(output.data[0]);
            for (idx_t i = 0; i < count; ++i) {
                const auto &g = src[i];
                uint64_t kbits = (static_cast<uint64_t>(g.key_hi) << 32) | static_cast<uint64_t>(g.key_lo);
                out_keys[i] = static_cast<int64_t>(kbits);
                out_sums[i] = static_cast<double>(g.sum_hi) +
                              (static_cast<double>(g.sum_mid) + static_cast<double>(g.sum_lo));
                out_cnts[i] = static_cast<uint64_t>(g.cnt);
            }
        } else if (st.key_dtype == ColumnDType::INT32) {
            auto *out_keys = FlatVector::GetDataMutable<int32_t>(output.data[0]);
            for (idx_t i = 0; i < count; ++i) {
                const auto &g = src[i];
                out_keys[i] = static_cast<int32_t>(g.key_lo);
                out_sums[i] = static_cast<double>(g.sum_hi) +
                              (static_cast<double>(g.sum_mid) + static_cast<double>(g.sum_lo));
                out_cnts[i] = static_cast<uint64_t>(g.cnt);
            }
        } else {
            auto *out_keys = FlatVector::GetDataMutable<uint32_t>(output.data[0]);
            for (idx_t i = 0; i < count; ++i) {
                const auto &g = src[i];
                out_keys[i] = g.key_lo;
                out_sums[i] = static_cast<double>(g.sum_hi) +
                              (static_cast<double>(g.sum_mid) + static_cast<double>(g.sum_lo));
                out_cnts[i] = static_cast<uint64_t>(g.cnt);
            }
        }
    }
    auto *out_avgs = FlatVector::GetDataMutable<double>(output.data[3]);
    for (idx_t i = 0; i < count; ++i) {
        out_avgs[i] = (out_cnts[i] > 0u)
                          ? (out_sums[i] / static_cast<double>(out_cnts[i]))
                          : 0.0;
    }
    st.cursor += static_cast<size_t>(count);
    output.SetChildCardinality(count);
}

// =========================================================================
// 5. SELECT * FROM duckgpu_hash_join(fact, dim, fk, fv [, dk, dv])
// =========================================================================
struct HashJoinBindData : public TableFunctionData {
    std::string fact_tbl, dim_tbl;
    std::string fk_col, fv_col, dk_col, dv_col;

    unique_ptr<FunctionData> Copy() const override {
        auto r = make_uniq<HashJoinBindData>();
        *r = *this;
        return r;
    }
    bool Equals(const FunctionData &other) const override {
        const auto &o = other.Cast<HashJoinBindData>();
        return fact_tbl == o.fact_tbl && dim_tbl == o.dim_tbl &&
               fk_col == o.fk_col && fv_col == o.fv_col &&
               dk_col == o.dk_col && dv_col == o.dv_col;
    }
};

static unique_ptr<FunctionData> HashJoinBind(ClientContext &, TableFunctionBindInput &input,
                                             vector<LogicalType> &return_types,
                                             vector<Identifier> &names) {
    auto bd = make_uniq<HashJoinBindData>();
    bd->fact_tbl = input.inputs[0].GetValue<string>();
    bd->dim_tbl  = input.inputs[1].GetValue<string>();
    bd->fk_col   = input.inputs[2].GetValue<string>();
    bd->fv_col   = input.inputs[3].GetValue<string>();
    if (input.inputs.size() >= 6) {
        bd->dk_col = input.inputs[4].GetValue<string>();
        bd->dv_col = input.inputs[5].GetValue<string>();
    } else {
        bd->dk_col = bd->fk_col;
        bd->dv_col = bd->fv_col;
    }
    names = {"total_sum", "match_count", "strategy", "gpu_ms"};
    return_types = {LogicalType::DOUBLE, LogicalType::UBIGINT,
                    LogicalType::VARCHAR, LogicalType::DOUBLE};
    return bd;
}

static void HashJoinFunc(ClientContext &, TableFunctionInput &data, DataChunk &output) {
    auto &state = data.global_state->Cast<OneShotState>();
    if (state.done) {
        output.SetChildCardinality(0);
        return;
    }
    state.done = true;

    const auto &bd = data.bind_data->Cast<HashJoinBindData>();
    const auto t_total0 = std::chrono::high_resolution_clock::now();

    auto &vk = VulkanContext::Get();
    const auto &ftbl = RequirePinnedTable(vk, bd.fact_tbl);
    const auto &dtbl = RequirePinnedTable(vk, bd.dim_tbl);
    const auto &fk   = RequirePinnedColumn(ftbl, bd.fk_col);
    const auto &fv   = RequirePinnedColumn(ftbl, bd.fv_col);
    const auto &dk   = RequirePinnedColumn(dtbl, bd.dk_col);
    const auto &dv   = RequirePinnedColumn(dtbl, bd.dv_col);

    const uint32_t f_kmode = KeyModeFromDType(fk.dtype, bd.fk_col);
    const uint32_t d_kmode = KeyModeFromDType(dk.dtype, bd.dk_col);
    const uint32_t f_vmode = FloatValModeFromDType(fv.dtype, bd.fv_col);
    const uint32_t d_vmode = FloatValModeFromDType(dv.dtype, bd.dv_col);

    const bool use_wide = (fk.dtype != ColumnDType::UINT32 || dk.dtype != ColumnDType::UINT32 ||
                           fv.dtype != ColumnDType::FLOAT32 || dv.dtype != ColumnDType::FLOAT32);

    const uint32_t num_fact = ftbl.row_count;
    const uint32_t num_dim  = dtbl.row_count;
    const uint32_t global_ht_cap = NextPow2(std::max(16u, num_dim * 2u));

    double total_sum = 0.0;
    uint64_t total_cnt = 0;
    double gpu_ms = 0.0;
    std::string strategy;

    if (!use_wide) {
        const VkDeviceSize direct_ht_bytes = static_cast<VkDeviceSize>(global_ht_cap) * sizeof(JoinHTEntry);
        if (direct_ht_bytes <= RoutingConfig::kJoinDirectMaxHtBytes) {
            strategy = "Direct(HT=" + std::to_string(direct_ht_bytes / (1024 * 1024)) + "MB)";
            constexpr uint32_t kProbeWg = 256u;

            auto scope = vk.BeginExecution();
            GpuBuffer &ht_buf      = scope.AcquireScratch("join_ht", direct_ht_bytes, BufferRole::HostIO);
            GpuBuffer &partial_buf = scope.AcquireScratch("join_partials", kProbeWg * sizeof(JoinPartialOut), BufferRole::HostIO);

            const auto &p_clr = vk.Pipeline(KernelId::JoinHtClear);
            const auto &p_bld = vk.Pipeline(KernelId::JoinDirectBuild);
            const auto &p_prb = vk.Pipeline(KernelId::JoinDirectProbe);

            VkDescriptorSet ds_clr = scope.BindBuffers(KernelId::JoinHtClear, {&ht_buf});
            VkDescriptorSet ds_bld = scope.BindBuffers(KernelId::JoinDirectBuild, {&dk.buffer, &dv.buffer, &ht_buf});
            VkDescriptorSet ds_prb = scope.BindBuffers(KernelId::JoinDirectProbe,
                                                       {&fk.buffer, &fv.buffer, &ht_buf, &partial_buf});

            ClearPC clr_pc{global_ht_cap / 2u};
            DirectBuildPC bld_pc{num_dim, global_ht_cap - 1u};
            DirectProbePC prb_pc{num_fact, global_ht_cap - 1u};

            const auto tg0 = std::chrono::high_resolution_clock::now();
            scope.SubmitAndWait([&](VkCommandBuffer cmd) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_clr.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_clr.layout, 0, 1, &ds_clr, 0, nullptr);
                vkCmdPushConstants(cmd, p_clr.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clr_pc), &clr_pc);
                vkCmdDispatch(cmd, 128u, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bld.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bld.layout, 0, 1, &ds_bld, 0, nullptr);
                vkCmdPushConstants(cmd, p_bld.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bld_pc), &bld_pc);
                vkCmdDispatch(cmd, 64u, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_prb.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_prb.layout, 0, 1, &ds_prb, 0, nullptr);
                vkCmdPushConstants(cmd, p_prb.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prb_pc), &prb_pc);
                vkCmdDispatch(cmd, kProbeWg, 1, 1);
            }, "Join-Direct");
            const auto tg1 = std::chrono::high_resolution_clock::now();
            gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

            const auto *parts = static_cast<const JoinPartialOut *>(partial_buf.Mapped());
            NeumaierDouble sum_acc;
            for (uint32_t i = 0; i < kProbeWg; ++i) {
                sum_acc.Add(static_cast<double>(parts[i].sum_hi));
                sum_acc.Add(static_cast<double>(parts[i].sum_mid));
                sum_acc.Add(static_cast<double>(parts[i].sum_lo));
                total_cnt += static_cast<uint64_t>(parts[i].cnt);
            }
            total_sum = sum_acc.Result();
        } else {
            const uint32_t bins = RoutingConfig::kRadixBins;
            const uint32_t wg_part = RoutingConfig::kRadixPartWg;
            const uint32_t dim_epw  = (((num_dim + wg_part - 1u) / wg_part) + 3u) & ~3u;
            const uint32_t fact_epw = (((num_fact + wg_part - 1u) / wg_part) + 3u) & ~3u;

            const uint32_t bin_ht_cap = std::max(256u, NextPow2(((num_dim + bins - 1u) / bins) * 2u));
            const VkDeviceSize one_bin_bytes = static_cast<VkDeviceSize>(bin_ht_cap) * sizeof(JoinHTEntry);

            uint32_t batch_bins = 16u;
            while (batch_bins > 1u &&
                   static_cast<VkDeviceSize>(batch_bins) * one_bin_bytes > RoutingConfig::kJoinSlcTileBytes) {
                batch_bins >>= 1u;
            }
            const uint32_t num_batches       = bins / batch_bins;
            const uint32_t build_wgs_per_bin = std::max(1u, 32u / batch_bins);
            const uint32_t probe_wgs_per_bin = std::max(2u, 64u / batch_bins);
            const uint32_t batch_entries     = batch_bins * bin_ht_cap;
            const VkDeviceSize batch_bytes   = static_cast<VkDeviceSize>(batch_entries) * sizeof(JoinHTEntry);
            const uint32_t total_partials    = bins * probe_wgs_per_bin;

            strategy = "RadixV2(8MB-SLC," + std::to_string(batch_bins) + "bx" + std::to_string(num_batches) + ")";

            auto scope = vk.BeginExecution();
            GpuBuffer &fact_hist  = scope.AcquireScratch("part_hist_0", wg_part * bins * sizeof(uint32_t), BufferRole::HostIO);
            GpuBuffer &fact_off   = scope.AcquireScratch("part_off_0",  wg_part * bins * sizeof(uint32_t), BufferRole::HostIO);
            GpuBuffer &fact_bin   = scope.AcquireScratch("part_bin_0",  (bins + 1u) * sizeof(uint32_t),    BufferRole::HostIO);
            GpuBuffer &fact_pairs = scope.AcquireScratch("pairs_main",  static_cast<VkDeviceSize>(num_fact) * 8u, BufferRole::ScratchWC);

            GpuBuffer &dim_hist   = scope.AcquireScratch("part_hist_1", wg_part * bins * sizeof(uint32_t), BufferRole::HostIO);
            GpuBuffer &dim_off    = scope.AcquireScratch("part_off_1",  wg_part * bins * sizeof(uint32_t), BufferRole::HostIO);
            GpuBuffer &dim_bin    = scope.AcquireScratch("part_bin_1",  (bins + 1u) * sizeof(uint32_t),    BufferRole::HostIO);
            GpuBuffer &dim_pairs  = scope.AcquireScratch("pairs_aux",   static_cast<VkDeviceSize>(num_dim) * 8u, BufferRole::ScratchWC);

            GpuBuffer &batch_ht    = scope.AcquireScratch("join_ht", batch_bytes, BufferRole::HostIO);
            GpuBuffer &partial_buf = scope.AcquireScratch("join_partials", total_partials * sizeof(JoinPartialOut), BufferRole::HostIO);

            const auto &p_hist    = vk.Pipeline(KernelId::RadixHistV2);
            const auto &p_scan    = vk.Pipeline(KernelId::RadixScanV2);
            const auto &p_scatter = vk.Pipeline(KernelId::RadixScatterV2);
            const auto &p_clr     = vk.Pipeline(KernelId::JoinHtClear);
            const auto &p_bld     = vk.Pipeline(KernelId::JoinRadixBuildV2);
            const auto &p_prb     = vk.Pipeline(KernelId::JoinRadixProbeV2);

            VkDescriptorSet ds_d_hist = scope.BindBuffers(KernelId::RadixHistV2, {&dk.buffer, &dim_hist});
            VkDescriptorSet ds_d_scan = scope.BindBuffers(KernelId::RadixScanV2, {&dim_hist, &dim_off, &dim_bin});
            VkDescriptorSet ds_d_scat = scope.BindBuffers(KernelId::RadixScatterV2,
                                                          {&dk.buffer, &dv.buffer, &dim_off, &dim_pairs});

            VkDescriptorSet ds_f_hist = scope.BindBuffers(KernelId::RadixHistV2, {&fk.buffer, &fact_hist});
            VkDescriptorSet ds_f_scan = scope.BindBuffers(KernelId::RadixScanV2, {&fact_hist, &fact_off, &fact_bin});
            VkDescriptorSet ds_f_scat = scope.BindBuffers(KernelId::RadixScatterV2,
                                                          {&fk.buffer, &fv.buffer, &fact_off, &fact_pairs});

            VkDescriptorSet ds_clr = scope.BindBuffers(KernelId::JoinHtClear, {&batch_ht});
            VkDescriptorSet ds_bld = scope.BindBuffers(KernelId::JoinRadixBuildV2, {&dim_pairs, &dim_bin, &batch_ht});
            VkDescriptorSet ds_prb = scope.BindBuffers(KernelId::JoinRadixProbeV2,
                                                       {&fact_pairs, &fact_bin, &batch_ht, &partial_buf});

            auto record_part = [&](VkCommandBuffer cmd, VkDescriptorSet h_ds, VkDescriptorSet s_ds,
                                   VkDescriptorSet sc_ds, HistScatterPC pc) {
                ScanPC scan_pc{wg_part};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_hist.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_hist.layout, 0, 1, &h_ds, 0, nullptr);
                vkCmdPushConstants(cmd, p_hist.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, wg_part, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan.layout, 0, 1, &s_ds, 0, nullptr);
                vkCmdPushConstants(cmd, p_scan.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scan_pc), &scan_pc);
                vkCmdDispatch(cmd, 1, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scatter.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scatter.layout, 0, 1, &sc_ds, 0, nullptr);
                vkCmdPushConstants(cmd, p_scatter.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cmd, wg_part, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);
            };

            const auto tg0 = std::chrono::high_resolution_clock::now();
            scope.SubmitAndWait([&](VkCommandBuffer cmd) {
                record_part(cmd, ds_d_hist, ds_d_scan, ds_d_scat, HistScatterPC{num_dim, dim_epw});
                record_part(cmd, ds_f_hist, ds_f_scan, ds_f_scat, HistScatterPC{num_fact, fact_epw});
            }, "Join-RadixPartition");

            ClearPC clr_pc{batch_entries / 2u};
            scope.SubmitSplitBatches(num_batches, [&](VkCommandBuffer cmd, uint32_t b_begin, uint32_t b_end) {
                for (uint32_t bi = b_begin; bi < b_end; ++bi) {
                    uint32_t bin_start = bi * batch_bins;

                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_clr.pipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_clr.layout, 0, 1, &ds_clr, 0, nullptr);
                    vkCmdPushConstants(cmd, p_clr.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clr_pc), &clr_pc);
                    vkCmdDispatch(cmd, 128u, 1, 1);
                    VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                    BatchJoinPC b_pc{bin_start, bin_ht_cap, build_wgs_per_bin};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bld.pipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bld.layout, 0, 1, &ds_bld, 0, nullptr);
                    vkCmdPushConstants(cmd, p_bld.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(b_pc), &b_pc);
                    vkCmdDispatch(cmd, batch_bins * build_wgs_per_bin, 1, 1);
                    VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                    BatchJoinPC p_pc{bin_start, bin_ht_cap, probe_wgs_per_bin};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_prb.pipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_prb.layout, 0, 1, &ds_prb, 0, nullptr);
                    vkCmdPushConstants(cmd, p_prb.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p_pc), &p_pc);
                    vkCmdDispatch(cmd, batch_bins * probe_wgs_per_bin, 1, 1);
                    VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);
                }
            });
            const auto tg1 = std::chrono::high_resolution_clock::now();
            gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

            const auto *parts = static_cast<const JoinPartialOut *>(partial_buf.Mapped());
            NeumaierDouble sum_acc;
            for (uint32_t i = 0; i < total_partials; ++i) {
                sum_acc.Add(static_cast<double>(parts[i].sum_hi));
                sum_acc.Add(static_cast<double>(parts[i].sum_mid));
                sum_acc.Add(static_cast<double>(parts[i].sum_lo));
                total_cnt += static_cast<uint64_t>(parts[i].cnt);
            }
            total_sum = sum_acc.Result();
        }
    } else {
        // 64-bit Wide Hash Join 경로 (INT64/INT32 키 또는 DOUBLE 값, 32B HTEntryW)
        const VkDeviceSize direct_ht_bytes = static_cast<VkDeviceSize>(global_ht_cap) * sizeof(JoinHTEntryW);
        const std::string type_tag = std::string(duckgpu::ColumnDTypeName(fk.dtype)) + "," +
                                     duckgpu::ColumnDTypeName(fv.dtype) + "x" +
                                     duckgpu::ColumnDTypeName(dv.dtype);

        if (direct_ht_bytes <= RoutingConfig::kJoinDirectMaxHtBytes) {
            strategy = "DirectW64(" + type_tag + ",HT=" +
                       std::to_string(std::max<VkDeviceSize>(1, direct_ht_bytes / (1024 * 1024))) + "MB)";
            constexpr uint32_t kProbeWg = 256u;

            auto scope = vk.BeginExecution();
            GpuBuffer &ht_buf      = scope.AcquireScratch("join_ht", direct_ht_bytes, BufferRole::HostIO);
            GpuBuffer &partial_buf = scope.AcquireScratch("join_partials", kProbeWg * sizeof(JoinPartialOut), BufferRole::HostIO);

            const auto &p_clr = vk.Pipeline(KernelId::JoinHtClear);
            const auto &p_bld = vk.Pipeline(KernelId::JoinDirectBuildW64);
            const auto &p_prb = vk.Pipeline(KernelId::JoinDirectProbeW64);

            VkDescriptorSet ds_clr = scope.BindBuffers(KernelId::JoinHtClear, {&ht_buf});
            VkDescriptorSet ds_bld = scope.BindBuffers(KernelId::JoinDirectBuildW64, {&dk.buffer, &dv.buffer, &ht_buf});
            VkDescriptorSet ds_prb = scope.BindBuffers(KernelId::JoinDirectProbeW64,
                                                       {&fk.buffer, &fv.buffer, &ht_buf, &partial_buf});

            ClearPC clr_pc{global_ht_cap * 2u}; // 32B entry = 2 uvec4
            DirectBuildW64PC bld_pc{num_dim, global_ht_cap - 1u, d_kmode, d_vmode};
            DirectProbeW64PC prb_pc{num_fact, global_ht_cap - 1u, f_kmode, f_vmode, d_vmode};

            const auto tg0 = std::chrono::high_resolution_clock::now();
            scope.SubmitAndWait([&](VkCommandBuffer cmd) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_clr.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_clr.layout, 0, 1, &ds_clr, 0, nullptr);
                vkCmdPushConstants(cmd, p_clr.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clr_pc), &clr_pc);
                vkCmdDispatch(cmd, 128u, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bld.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bld.layout, 0, 1, &ds_bld, 0, nullptr);
                vkCmdPushConstants(cmd, p_bld.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bld_pc), &bld_pc);
                vkCmdDispatch(cmd, 64u, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_prb.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_prb.layout, 0, 1, &ds_prb, 0, nullptr);
                vkCmdPushConstants(cmd, p_prb.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prb_pc), &prb_pc);
                vkCmdDispatch(cmd, kProbeWg, 1, 1);
            }, "Join-DirectW64");
            const auto tg1 = std::chrono::high_resolution_clock::now();
            gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

            const auto *parts = static_cast<const JoinPartialOut *>(partial_buf.Mapped());
            NeumaierDouble sum_acc;
            for (uint32_t i = 0; i < kProbeWg; ++i) {
                sum_acc.Add(static_cast<double>(parts[i].sum_hi));
                sum_acc.Add(static_cast<double>(parts[i].sum_mid));
                sum_acc.Add(static_cast<double>(parts[i].sum_lo));
                total_cnt += static_cast<uint64_t>(parts[i].cnt);
            }
            total_sum = sum_acc.Result();
        } else {
            // 8MB SLC 타일드 64-Bin RadixW64 + Android KGSL 8배치 분할 제출
            const uint32_t bins = RoutingConfig::kRadixBins;
            const uint32_t wg_part = RoutingConfig::kRadixPartWg;
            const uint32_t dim_epw  = (((num_dim + wg_part - 1u) / wg_part) + 3u) & ~3u;
            const uint32_t fact_epw = (((num_fact + wg_part - 1u) / wg_part) + 3u) & ~3u;

            const uint32_t bin_ht_cap = std::max(256u, NextPow2(((num_dim + bins - 1u) / bins) * 2u));
            const VkDeviceSize one_bin_bytes = static_cast<VkDeviceSize>(bin_ht_cap) * sizeof(JoinHTEntryW);

            uint32_t batch_bins = 16u;
            while (batch_bins > 1u &&
                   static_cast<VkDeviceSize>(batch_bins) * one_bin_bytes > RoutingConfig::kJoinSlcTileBytes) {
                batch_bins >>= 1u;
            }
            const uint32_t num_batches       = bins / batch_bins;
            const uint32_t build_wgs_per_bin = std::max(1u, 32u / batch_bins);
            const uint32_t probe_wgs_per_bin = std::max(2u, 64u / batch_bins);
            const uint32_t batch_entries     = batch_bins * bin_ht_cap;
            const VkDeviceSize batch_bytes   = static_cast<VkDeviceSize>(batch_entries) * sizeof(JoinHTEntryW);
            const uint32_t total_partials    = bins * probe_wgs_per_bin;

            strategy = "RadixW64(" + type_tag + "," + std::to_string(batch_bins) + "bx" + std::to_string(num_batches) + ")";

            auto scope = vk.BeginExecution();
            GpuBuffer &fact_hist  = scope.AcquireScratch("part_hist_0", wg_part * bins * sizeof(uint32_t),  BufferRole::HostIO);
            GpuBuffer &fact_off   = scope.AcquireScratch("part_off_0",  wg_part * bins * sizeof(uint32_t),  BufferRole::HostIO);
            GpuBuffer &fact_bin   = scope.AcquireScratch("part_bin_0",  (bins + 1u) * sizeof(uint32_t),     BufferRole::HostIO);
            GpuBuffer &fact_pairs = scope.AcquireScratch("pairs_main",  static_cast<VkDeviceSize>(num_fact) * 16u, BufferRole::ScratchWC);

            GpuBuffer &dim_hist   = scope.AcquireScratch("part_hist_1", wg_part * bins * sizeof(uint32_t),  BufferRole::HostIO);
            GpuBuffer &dim_off    = scope.AcquireScratch("part_off_1",  wg_part * bins * sizeof(uint32_t),  BufferRole::HostIO);
            GpuBuffer &dim_bin    = scope.AcquireScratch("part_bin_1",  (bins + 1u) * sizeof(uint32_t),     BufferRole::HostIO);
            GpuBuffer &dim_pairs  = scope.AcquireScratch("pairs_aux",   static_cast<VkDeviceSize>(num_dim) * 16u, BufferRole::ScratchWC);

            GpuBuffer &batch_ht    = scope.AcquireScratch("join_ht", batch_bytes, BufferRole::HostIO);
            GpuBuffer &partial_buf = scope.AcquireScratch("join_partials", total_partials * sizeof(JoinPartialOut), BufferRole::HostIO);

            const auto &p_hist    = vk.Pipeline(KernelId::RadixHistW64);
            const auto &p_scan    = vk.Pipeline(KernelId::RadixScanW64);
            const auto &p_scatter = vk.Pipeline(KernelId::RadixScatterW64);
            const auto &p_clr     = vk.Pipeline(KernelId::JoinHtClear);
            const auto &p_bld     = vk.Pipeline(KernelId::JoinRadixBuildW64);
            const auto &p_prb     = vk.Pipeline(KernelId::JoinRadixProbeW64);

            VkDescriptorSet ds_d_hist = scope.BindBuffers(KernelId::RadixHistW64, {&dk.buffer, &dim_hist});
            VkDescriptorSet ds_d_scan = scope.BindBuffers(KernelId::RadixScanW64, {&dim_hist, &dim_off, &dim_bin});
            VkDescriptorSet ds_d_scat = scope.BindBuffers(KernelId::RadixScatterW64,
                                                          {&dk.buffer, &dv.buffer, &dim_off, &dim_pairs});

            VkDescriptorSet ds_f_hist = scope.BindBuffers(KernelId::RadixHistW64, {&fk.buffer, &fact_hist});
            VkDescriptorSet ds_f_scan = scope.BindBuffers(KernelId::RadixScanW64, {&fact_hist, &fact_off, &fact_bin});
            VkDescriptorSet ds_f_scat = scope.BindBuffers(KernelId::RadixScatterW64,
                                                          {&fk.buffer, &fv.buffer, &fact_off, &fact_pairs});

            VkDescriptorSet ds_clr = scope.BindBuffers(KernelId::JoinHtClear, {&batch_ht});
            VkDescriptorSet ds_bld = scope.BindBuffers(KernelId::JoinRadixBuildW64, {&dim_pairs, &dim_bin, &batch_ht});
            VkDescriptorSet ds_prb = scope.BindBuffers(KernelId::JoinRadixProbeW64,
                                                       {&fact_pairs, &fact_bin, &batch_ht, &partial_buf});

            auto record_part_w = [&](VkCommandBuffer cmd, VkDescriptorSet h_ds, VkDescriptorSet s_ds,
                                     VkDescriptorSet sc_ds, HistW64PC h_pc, ScatterW64PC s_pc) {
                ScanPC scan_pc{wg_part};
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_hist.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_hist.layout, 0, 1, &h_ds, 0, nullptr);
                vkCmdPushConstants(cmd, p_hist.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(h_pc), &h_pc);
                vkCmdDispatch(cmd, wg_part, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scan.layout, 0, 1, &s_ds, 0, nullptr);
                vkCmdPushConstants(cmd, p_scan.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(scan_pc), &scan_pc);
                vkCmdDispatch(cmd, 1, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scatter.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_scatter.layout, 0, 1, &sc_ds, 0, nullptr);
                vkCmdPushConstants(cmd, p_scatter.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(s_pc), &s_pc);
                vkCmdDispatch(cmd, wg_part, 1, 1);
                VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);
            };

            const auto tg0 = std::chrono::high_resolution_clock::now();
            scope.SubmitAndWait([&](VkCommandBuffer cmd) {
                record_part_w(cmd, ds_d_hist, ds_d_scan, ds_d_scat,
                              HistW64PC{num_dim, dim_epw, d_kmode},
                              ScatterW64PC{num_dim, dim_epw, d_kmode, d_vmode});
                record_part_w(cmd, ds_f_hist, ds_f_scan, ds_f_scat,
                              HistW64PC{num_fact, fact_epw, f_kmode},
                              ScatterW64PC{num_fact, fact_epw, f_kmode, f_vmode});
            }, "Join-RadixPartitionW64");

            ClearPC clr_pc{batch_entries * 2u}; // 32B entry = 2 uvec4
            scope.SubmitSplitBatches(num_batches, [&](VkCommandBuffer cmd, uint32_t b_begin, uint32_t b_end) {
                for (uint32_t bi = b_begin; bi < b_end; ++bi) {
                    uint32_t bin_start = bi * batch_bins;

                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_clr.pipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_clr.layout, 0, 1, &ds_clr, 0, nullptr);
                    vkCmdPushConstants(cmd, p_clr.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(clr_pc), &clr_pc);
                    vkCmdDispatch(cmd, 128u, 1, 1);
                    VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                    BatchJoinPC b_pc{bin_start, bin_ht_cap, build_wgs_per_bin};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bld.pipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_bld.layout, 0, 1, &ds_bld, 0, nullptr);
                    vkCmdPushConstants(cmd, p_bld.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(b_pc), &b_pc);
                    vkCmdDispatch(cmd, batch_bins * build_wgs_per_bin, 1, 1);
                    VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);

                    BatchProbeW64PC p_pc{bin_start, bin_ht_cap, probe_wgs_per_bin, f_vmode, d_vmode};
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_prb.pipeline);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_prb.layout, 0, 1, &ds_prb, 0, nullptr);
                    vkCmdPushConstants(cmd, p_prb.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p_pc), &p_pc);
                    vkCmdDispatch(cmd, batch_bins * probe_wgs_per_bin, 1, 1);
                    VulkanContext::ExecutionScope::CmdComputeBarrier(cmd);
                }
            });
            const auto tg1 = std::chrono::high_resolution_clock::now();
            gpu_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();

            const auto *parts = static_cast<const JoinPartialOut *>(partial_buf.Mapped());
            NeumaierDouble sum_acc;
            for (uint32_t i = 0; i < total_partials; ++i) {
                sum_acc.Add(static_cast<double>(parts[i].sum_hi));
                sum_acc.Add(static_cast<double>(parts[i].sum_mid));
                sum_acc.Add(static_cast<double>(parts[i].sum_lo));
                total_cnt += static_cast<uint64_t>(parts[i].cnt);
            }
            total_sum = sum_acc.Result();
        }
    }

    const auto t_total1 = std::chrono::high_resolution_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
    RecordStats("hash_join", strategy, num_fact, total_cnt, gpu_ms, total_ms);

    output.data[0].SetValue(0, Value::DOUBLE(total_sum));
    output.data[1].SetValue(0, Value::UBIGINT(total_cnt));
    output.data[2].SetValue(0, Value(strategy));
    output.data[3].SetValue(0, Value::DOUBLE(gpu_ms));
    output.SetChildCardinality(1);
}

// =========================================================================
// 5b. SELECT * FROM duckgpu_stream_filter_sum(source_sql_or_table, col_or_expr [, op], threshold)
//     4MB x 2 핑퐁 더블 버퍼링으로 비핀닝 테이블/Parquet 스트리밍 GPU 집계
// =========================================================================
static std::string BuildStreamSelectSql(const std::string &source_arg, const std::string &expr_arg,
                                        bool &out_is_f64) {
    std::string trimmed = source_arg;
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) {
        trimmed.erase(trimmed.begin());
    }
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) {
        trimmed.pop_back();
    }
    if (trimmed.empty()) {
        throw InvalidInputException("DuckGPU stream_filter_sum: source cannot be empty.");
    }

    std::string from_clause;
    const std::string upper_head = ToLowerAscii(trimmed.substr(0, std::min<size_t>(trimmed.size(), 7)));
    if (upper_head == "select " || upper_head == "from ") {
        if (upper_head == "from ") {
            from_clause = trimmed;
        } else {
            from_clause = "FROM (" + trimmed + ") AS _dg_src";
        }
    } else if (trimmed.find(' ') != std::string::npos || trimmed.find('\n') != std::string::npos) {
        from_clause = "FROM (" + trimmed + ") AS _dg_src";
    } else {
        // 단일 테이블명 또는 'data.parquet' 경로
        if (!trimmed.empty() && trimmed.front() == '\'' && trimmed.back() == '\'' && trimmed.size() >= 2) {
            from_clause = "FROM read_parquet(" + trimmed + ")";
        } else {
            from_clause = "FROM " + QuoteIdent(trimmed);
        }
    }

    // 표현식 타입 판별 (정수/부동소수점 구분을 위해 LIMIT 0 스키마 조회)
    out_is_f64 = true;
    return "SELECT CAST((" + expr_arg + ") AS DOUBLE) AS _dg_val " + from_clause;
}

struct StreamFilterBindData : public TableFunctionData {
    std::string source_arg;
    std::string expr_arg;
    std::string op_name = "gt";
    uint32_t    op_code = 0u;
    double      threshold = 0.0;

    unique_ptr<FunctionData> Copy() const override {
        auto r = make_uniq<StreamFilterBindData>();
        *r = *this;
        return r;
    }
    bool Equals(const FunctionData &other) const override {
        const auto &o = other.Cast<StreamFilterBindData>();
        return source_arg == o.source_arg && expr_arg == o.expr_arg &&
               op_code == o.op_code && threshold == o.threshold;
    }
};

static unique_ptr<FunctionData> StreamFilterBind(ClientContext &, TableFunctionBindInput &input,
                                                vector<LogicalType> &return_types,
                                                vector<Identifier> &names) {
    auto bd = make_uniq<StreamFilterBindData>();
    bd->source_arg = input.inputs[0].GetValue<string>();
    bd->expr_arg   = input.inputs[1].GetValue<string>();

    size_t thresh_idx = 2;
    if (input.inputs.size() >= 4) {
        bd->op_code = ParseCompareOp(input.inputs[2].GetValue<string>(), bd->op_name);
        thresh_idx  = 3;
    }
    bd->threshold = input.inputs[thresh_idx].GetValue<double>();

    names = {"total_sum", "match_count", "tiles_flushed", "gpu_ms"};
    return_types = {LogicalType::DOUBLE, LogicalType::UBIGINT,
                    LogicalType::UBIGINT, LogicalType::DOUBLE};
    return bd;
}

static void StreamFilterFunc(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
    auto &state = data.global_state->Cast<OneShotState>();
    if (state.done) {
        output.SetChildCardinality(0);
        return;
    }
    state.done = true;

    const auto &bd = data.bind_data->Cast<StreamFilterBindData>();
    const auto t_total0 = std::chrono::high_resolution_clock::now();

    constexpr VkDeviceSize kPingSlotBytes = 4u * 1024u * 1024u; // 4 MB per ping-pong buffer
    constexpr uint32_t kF64PerSlot = static_cast<uint32_t>(kPingSlotBytes / sizeof(double)); // 524,288
    const uint32_t wg = RoutingConfig::kFilterOptimalWg;

    bool dummy_f64 = true;
    const std::string stream_sql = BuildStreamSelectSql(bd.source_arg, bd.expr_arg, dummy_f64);

    Connection con(*context.db);
    auto stream = con.Query(stream_sql);
    if (stream->HasError()) {
        throw InvalidInputException("DuckGPU stream_filter_sum query failed: %s", stream->GetError());
    }

    uint64_t t_bits = 0;
    std::memcpy(&t_bits, &bd.threshold, sizeof(t_bits));
    const uint32_t t_lo = static_cast<uint32_t>(t_bits & 0xFFFFFFFFULL);
    const uint32_t t_hi = static_cast<uint32_t>(t_bits >> 32);

    auto &vk = VulkanContext::Get();
    const auto &pipe = vk.Pipeline(KernelId::FilterSumF64);

    NeumaierDouble sum_acc;
    uint64_t total_cnt = 0;
    uint64_t total_rows = 0;
    uint64_t tiles_flushed = 0;
    double gpu_ms = 0.0;

    auto scope = vk.BeginExecution();
    GpuBuffer &ping0 = scope.AcquireScratch("stream_ping_0", kPingSlotBytes, BufferRole::HostIO);
    GpuBuffer &ping1 = scope.AcquireScratch("stream_ping_1", kPingSlotBytes, BufferRole::HostIO);
    GpuBuffer &cnt0  = scope.AcquireScratch("stream_cnt_0",  wg * sizeof(uint32_t), BufferRole::HostIO);
    GpuBuffer &cnt1  = scope.AcquireScratch("stream_cnt_1",  wg * sizeof(uint32_t), BufferRole::HostIO);
    GpuBuffer &sums0 = scope.AcquireScratch("stream_sums_0", wg * sizeof(FilterPartialSum), BufferRole::HostIO);
    GpuBuffer &sums1 = scope.AcquireScratch("stream_sums_1", wg * sizeof(FilterPartialSum), BufferRole::HostIO);

    GpuBuffer *ping_bufs[2] = {&ping0, &ping1};
    GpuBuffer *sum_bufs[2]  = {&sums0, &sums1};
    GpuBuffer *cnt_bufs[2]  = {&cnt0, &cnt1};
    VkDescriptorSet ds_slot[2] = {
        scope.BindBuffers(KernelId::FilterSumF64, {&ping0, &sums0, &cnt0}),
        scope.BindBuffers(KernelId::FilterSumF64, {&ping1, &sums1, &cnt1}),
    };

    uint32_t cur_slot = 0u;
    uint32_t slot_used = 0u;

    auto flush_slot = [&](uint32_t s_idx, uint32_t n_elems) {
        if (n_elems == 0u) return;
        ping_bufs[s_idx]->FlushIfNeeded();
        FilterSum64PC pc{n_elems, bd.op_code, t_lo, t_hi};

        const auto tg0 = std::chrono::high_resolution_clock::now();
        scope.SubmitAndWait([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.layout,
                                    0, 1, &ds_slot[s_idx], 0, nullptr);
            vkCmdPushConstants(cmd, pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, wg, 1, 1);
        }, "StreamFilterSumF64");
        const auto tg1 = std::chrono::high_resolution_clock::now();
        gpu_ms += std::chrono::duration<double, std::milli>(tg1 - tg0).count();

        const auto *p_sums = static_cast<const FilterPartialSum *>(sum_bufs[s_idx]->Mapped());
        const auto *p_cnts = static_cast<const uint32_t *>(cnt_bufs[s_idx]->Mapped());
        for (uint32_t i = 0; i < wg; ++i) {
            sum_acc.Add(static_cast<double>(p_sums[i].sum_hi));
            sum_acc.Add(static_cast<double>(p_sums[i].sum_mid));
            sum_acc.Add(static_cast<double>(p_sums[i].sum_lo));
            total_cnt += static_cast<uint64_t>(p_cnts[i]);
        }
        tiles_flushed += 1u;
    };

    while (true) {
        auto chunk = stream->Fetch();
        if (!chunk || chunk->size() == 0) {
            break;
        }
        const idx_t c_rows = chunk->size();
        total_rows += static_cast<uint64_t>(c_rows);

        UnifiedVectorFormat vd;
        chunk->data[0].ToUnifiedFormat(vd);
        const auto *src_vals = UnifiedVectorFormat::GetData<double>(vd);
        const bool all_valid = vd.validity.CannotHaveNull();

        idx_t pos = 0;
        while (pos < c_rows) {
            const uint32_t space = kF64PerSlot - slot_used;
            const uint32_t take  = std::min<uint32_t>(space, static_cast<uint32_t>(c_rows - pos));
            auto *dst = static_cast<double *>(ping_bufs[cur_slot]->Mapped()) + slot_used;

            if (all_valid) {
                for (uint32_t k = 0; k < take; ++k) {
                    dst[k] = src_vals[vd.sel->get_index(pos + k)];
                }
            } else {
                for (uint32_t k = 0; k < take; ++k) {
                    auto idx = vd.sel->get_index(pos + k);
                    dst[k] = vd.validity.RowIsValid(idx) ? src_vals[idx] : 0.0;
                }
            }

            slot_used += take;
            pos += take;

            if (slot_used == kF64PerSlot) {
                flush_slot(cur_slot, slot_used);
                slot_used = 0u;
                cur_slot ^= 1u; // 4MB x 2 핑퐁 토글
            }
        }
    }

    if (slot_used > 0u) {
        flush_slot(cur_slot, slot_used);
    }

    const auto t_total1 = std::chrono::high_resolution_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
    RecordStats("stream_filter_sum", "PingPong4MBx2(F64," + bd.op_name + ",TF72)",
                total_rows, total_cnt, gpu_ms, total_ms);

    output.data[0].SetValue(0, Value::DOUBLE(sum_acc.Result()));
    output.data[1].SetValue(0, Value::UBIGINT(total_cnt));
    output.data[2].SetValue(0, Value::UBIGINT(tiles_flushed));
    output.data[3].SetValue(0, Value::DOUBLE(gpu_ms));
    output.SetChildCardinality(1);
}

// =========================================================================
// 6. SELECT * FROM duckgpu_last_stats()
// =========================================================================
static unique_ptr<FunctionData> LastStatsBind(ClientContext &, TableFunctionBindInput &,
                                              vector<LogicalType> &return_types,
                                              vector<Identifier> &names) {
    names = {"operator", "strategy", "input_rows", "output_rows",
             "gpu_ms", "total_ms", "scratch_pool_mb", "host_io_flags", "scratch_wc_flags"};
    return_types = {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::UBIGINT,
                    LogicalType::UBIGINT, LogicalType::DOUBLE, LogicalType::DOUBLE,
                    LogicalType::DOUBLE, LogicalType::VARCHAR, LogicalType::VARCHAR};
    return nullptr;
}

static void LastStatsFunc(ClientContext &, TableFunctionInput &data, DataChunk &output) {
    auto &state = data.global_state->Cast<OneShotState>();
    if (state.done) {
        output.SetChildCardinality(0);
        return;
    }
    state.done = true;

    LastExecStats st;
    {
        std::lock_guard<std::mutex> g(g_stats_mutex);
        st = g_last_stats;
    }
    const auto &vk = VulkanContext::Get();
    const auto &info = vk.Info();
    const auto pool = vk.GetScratchPoolStats();

    char io_hex[16], wc_hex[16];
    std::snprintf(io_hex, sizeof(io_hex), "0x%04x", info.host_io_flags);
    std::snprintf(wc_hex, sizeof(wc_hex), "0x%04x", info.scratch_wc_flags);

    output.data[0].SetValue(0, Value(st.op));
    output.data[1].SetValue(0, Value(st.strategy));
    output.data[2].SetValue(0, Value::UBIGINT(st.input_rows));
    output.data[3].SetValue(0, Value::UBIGINT(st.output_rows));
    output.data[4].SetValue(0, Value::DOUBLE(st.gpu_ms));
    output.data[5].SetValue(0, Value::DOUBLE(st.total_ms));
    output.data[6].SetValue(0, Value::DOUBLE(pool.total_mb));
    output.data[7].SetValue(0, Value(io_hex));
    output.data[8].SetValue(0, Value(wc_hex));
    output.SetChildCardinality(1);
}

} // namespace

void RegisterDuckGpuOperators(ExtensionLoader &loader) {
    loader.RegisterFunction(TableFunction("duckgpu_pin", {LogicalType::VARCHAR},
                                          PinFunc, PinBind, OneShotInit));
    loader.RegisterFunction(TableFunction("duckgpu_unpin", {LogicalType::VARCHAR},
                                          UnpinFunc, UnpinBind, OneShotInit));
    loader.RegisterFunction(TableFunction("duckgpu_clear_scratch", {},
                                          ClearScratchFunc, ClearScratchBind, OneShotInit));
    loader.RegisterFunction(TableFunction("duckgpu_pinned_tables", {},
                                          PinnedListFunc, PinnedListBind, PinnedListInit));
    TableFunctionSet fsum_set("duckgpu_filter_sum");
    fsum_set.AddFunction(TableFunction("duckgpu_filter_sum",
                                       {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::ANY},
                                       FilterSumFunc, FilterSumBind, OneShotInit));
    fsum_set.AddFunction(TableFunction("duckgpu_filter_sum",
                                       {LogicalType::VARCHAR, LogicalType::VARCHAR,
                                        LogicalType::VARCHAR, LogicalType::ANY},
                                       FilterSumFunc, FilterSumBind, OneShotInit));
    loader.RegisterFunction(fsum_set);

    TableFunctionSet stream_fsum_set("duckgpu_stream_filter_sum");
    stream_fsum_set.AddFunction(TableFunction("duckgpu_stream_filter_sum",
                                              {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::DOUBLE},
                                              StreamFilterFunc, StreamFilterBind, OneShotInit));
    stream_fsum_set.AddFunction(TableFunction("duckgpu_stream_filter_sum",
                                              {LogicalType::VARCHAR, LogicalType::VARCHAR,
                                               LogicalType::VARCHAR, LogicalType::DOUBLE},
                                              StreamFilterFunc, StreamFilterBind, OneShotInit));
    loader.RegisterFunction(stream_fsum_set);

    TableFunctionSet gb_set("duckgpu_groupby");
    gb_set.AddFunction(TableFunction("duckgpu_groupby",
                                     {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
                                     GroupByFunc, GroupByBind, GroupByInit));
    gb_set.AddFunction(TableFunction("duckgpu_groupby",
                                     {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BIGINT},
                                     GroupByFunc, GroupByBind, GroupByInit));
    loader.RegisterFunction(gb_set);

    TableFunctionSet gb_multi_set("duckgpu_groupby_multi");
    gb_multi_set.AddFunction(TableFunction("duckgpu_groupby_multi",
                                           {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR},
                                           GroupByFunc, GroupByMultiBind, GroupByInit));
    gb_multi_set.AddFunction(TableFunction("duckgpu_groupby_multi",
                                           {LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::VARCHAR, LogicalType::BIGINT},
                                           GroupByFunc, GroupByMultiBind, GroupByInit));
    loader.RegisterFunction(gb_multi_set);

    TableFunctionSet join_set("duckgpu_hash_join");
    join_set.AddFunction(TableFunction("duckgpu_hash_join",
                                       {LogicalType::VARCHAR, LogicalType::VARCHAR,
                                        LogicalType::VARCHAR, LogicalType::VARCHAR},
                                       HashJoinFunc, HashJoinBind, OneShotInit));
    join_set.AddFunction(TableFunction("duckgpu_hash_join",
                                       {LogicalType::VARCHAR, LogicalType::VARCHAR,
                                        LogicalType::VARCHAR, LogicalType::VARCHAR,
                                        LogicalType::VARCHAR, LogicalType::VARCHAR},
                                       HashJoinFunc, HashJoinBind, OneShotInit));
    loader.RegisterFunction(join_set);

    loader.RegisterFunction(TableFunction("duckgpu_last_stats", {},
                                          LastStatsFunc, LastStatsBind, OneShotInit));
}

} // namespace duckdb
