# DuckGPU — Native Vulkan Compute Extension for DuckDB

`duckgpu` is a native C++ extension for DuckDB 2.0.1 that transparently offloads large-scale filtering, multi-aggregate `GROUP BY` (`SUM`, `COUNT(*)`, `AVG`, `MIN`, `MAX`), and `INNER HASH JOIN` operators to the GPU using embedded SPIR-V Vulkan 1.2 compute shaders.

It ships as a single `.duckdb_extension` binary with zero external shader-file dependencies at runtime and runs on standard Vulkan 1.2 GPUs, including mobile hardware on Android Termux (Qualcomm Adreno 840 + Mesa Turnip).

---

## 1. Core Architecture

* **Embedded SPIR-V Pipeline (`scripts/spv_embed.py` → `src/include/duckgpu_shaders.hpp`)**
  * All GLSL compute shaders (`.comp`) are compiled to SPIR-V 1.2 via `glslangValidator` and embedded directly as C++17 `constexpr` arrays.
  * Compute pipelines are initialized in-memory inside `VulkanContext` without runtime file I/O.
* **Dual-Role Memory Pool (`BufferRole::HostIO` / `BufferRole::ScratchWC`)**
  * **`duckgpu_pin(table)`**: Pins table columns into host-GPU shared memory to eliminate per-query transfer overhead on repeated workloads.
  * **Scratch Buffer Reuse**: Intermediate partitioning and output buffers are pooled by name and can be released on demand via `CALL duckgpu_clear_scratch();`.
* **Transparent Query Rewriting (`OptimizerExtension`)**
  * `duckgpu_optimizer.cpp` inspects DuckDB's logical plan and automatically rewrites eligible operators into GPU table functions without modifying standard SQL.
  * Falls back cleanly to DuckDB's CPU execution engine when thresholds are not met or when `SET duckgpu_enabled = false;` is active.

---

## 2. OptimizerExtension Auto-Offloading Rules

| Operator | Target SQL Pattern | Minimum Rows / Conditions | Target Table Function |
|---|---|---|---|
| **Filter + SUM** (Pinned) | `SELECT SUM(v), COUNT(*) FROM t WHERE v <op> C` | `row_count >= 100,000` (Pinned) | `duckgpu_filter_sum` |
| **Filter + SUM** (Unpinned Stream) | `SELECT SUM(v), COUNT(*) FROM t WHERE v <op> C` | `duckgpu_auto_stream = true`, `DOUBLE` column, `rows >= duckgpu_stream_min_rows` (default `1,000,000`) | `duckgpu_stream_filter_sum` |
| **GROUP BY (32-bit)** | `SELECT k, SUM/AVG/COUNT/MIN/MAX(v) FROM t GROUP BY k` | `UINTEGER` key + `FLOAT` value, `row_count >= 500,000` (Pinned) | `duckgpu_groupby` / `duckgpu_groupby_multi` |
| **GROUP BY (64-bit)** | `SELECT k, SUM/AVG/COUNT/MIN/MAX(v) FROM t GROUP BY k` | `BIGINT`/`INTEGER` key or `DOUBLE` value, `row_count >= 2,000,000` (Pinned) | `duckgpu_groupby` / `duckgpu_groupby_multi` |
| **INNER HASH JOIN** | `SELECT SUM(f.v * d.w), COUNT(*) FROM f JOIN d ON f.k = d.k` | Fact `row_count >= 100,000` (Both pinned; larger table auto-selected as probe) | `duckgpu_hash_join` |

* **Arbitrary Aggregate Order & Combinations**: `GROUP BY` supports any combination and ordering of up to 5 aggregates (`SUM`, `AVG`, `COUNT(*)`, `MIN`, `MAX`). Queries including `MIN` or `MAX` route to `duckgpu_groupby_multi`; others route to `duckgpu_groupby`.

---

## 3. SPIR-V Compute Shaders

| Kernel (`KernelId`) | Shader Source | Shared Memory / Design Highlights |
|---|---|---|
| `FilterSumV3` / `I32` / `I64` / `F64` | `filter_sum_*.comp` | Type-specialized parallel filtering and partial-sum reduction |
| `RadixHistV2` / `ScanV2` / `ScatterV2` | `radix_*_v2.comp` | 32-bit 64-bin radix partitioning |
| `RadixAggV4` | `radix_agg_v4.comp` | 2,048-slot (32 KB shared), 64-bit fixed-point (`×4096`) `SUM` + `COUNT` |
| `RadixAggV4Ext` | `radix_agg_v4_ext.comp` | 1,024-slot (24 KB shared), lock-free **FloatFlip `atomicMin`/`atomicMax`** 5-aggregate kernel |
| `RadixHistW64` / `ScanW64` / `ScatterW64` | `radix_*_w64.comp` | 64-bit key/value 64-bin radix partitioning |
| `RadixAggW64` | `radix_agg_w64.comp` | 1,024-slot (28 KB shared), **TF72 (3-limb 72-bit)** software FP64 accumulation + `s_owner` lock-free serialization |
| `RadixAggW64Ext` | `radix_agg_w64_ext.comp` | 512-slot (22 KB shared), **TF72 + 64-bit FloatFlip comparison** for `BIGINT`/`DOUBLE` 5-aggregate queries |
| `JoinDirect*` / `JoinRadix*` (`W64`) | `join_*.comp` | 32-bit and 64-bit direct and radix-partitioned hash joins |

> **Automatic Overflow Recovery**: If a shared hash table overflows during `GROUP BY`, `num_subs` automatically doubles and retries. Under the default hint (`est_groups == 100,000`), both 32-bit Ext and W64 MinMax paths start at `2xSub` (and `1xSub` for standard W64) to minimize redundant multi-pass scans.

---

## 4. Benchmarks (5-Aggregate `GROUP BY`)

* **Environment**: Android Termux (ARM64) · Qualcomm Adreno 840 (Mesa Turnip Vulkan 1.2) · DuckDB 2.0.1
* **Query**: `SELECT k, MIN(v), MAX(v), AVG(v), SUM(v), COUNT(*) FROM t_bench GROUP BY k` (`20,000` groups)
* **Methodology**: `test/bench_groupby_multi.py` (1 warmup + median of 3 runs, pinned table)

| Type | Rows | CPU (ms) | GPU Wall (ms) | GPU Kernel (ms) | Speedup | Strategy |
|---|---:|---:|---:|---:|---:|---|
| **32-bit (`U32+F32`)** | 1,000,000 | 39.00 | **5.00** | 3.48 | **7.80x** | `Radix64+Shared24KExt(2xSub,MinMax)` |
| **32-bit (`U32+F32`)** | 5,000,000 | 35.00 | **16.00** | 14.86 | **2.19x** | `Radix64+Shared24KExt(2xSub,MinMax)` |
| **32-bit (`U32+F32`)** | 10,000,000 | 46.00 | **26.00** | 20.93 | **1.77x** | `Radix64+Shared24KExt(2xSub,MinMax)` |
| **64-bit (`I64+F64`)** | 2,000,000 | 24.00 | **22.00** | 19.30 | **1.09x** | `Radix64W(I64,F64,2xSub,TF72,MinMax)` |
| **64-bit (`I64+F64`)** | 5,000,000 | 31.00 | **37.00** | 27.60 | **0.84x** | `Radix64W(I64,F64,2xSub,TF72,MinMax)` |
| **64-bit (`I64+F64`)** | 10,000,000 | 45.00 | **47.00** | 41.21 | **0.96x** | `Radix64W(I64,F64,2xSub,TF72,MinMax)` |

---

## 5. Build & Install

```bash
# 1. Compile shaders and regenerate embedded C++ header (when modifying .comp files)
cd ~/duckgpu-ext
python3 scripts/spv_embed.py --shaders-dir shaders --output src/include/duckgpu_shaders.hpp --compile

# 2. Build and install the loadable DuckDB extension
cd ~/duckdb
ninja -C build/release duckgpu_loadable_extension
build/duckdb -unsigned -c "FORCE INSTALL 'build/release/extension/duckgpu/duckgpu.duckdb_extension';"

MIT License. See LICENSE for details.
