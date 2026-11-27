# DuckGPU — Native Vulkan Compute Extension for DuckDB

`duckgpu`는 DuckDB 2.0.1용 네이티브 C++ 확장으로, 임베디드 SPIR-V Vulkan Compute 셰이더를 통해 대용량 필터링, `GROUP BY` 다중 집계(`SUM`, `COUNT(*)`, `AVG`, `MIN`, `MAX`), `INNER HASH JOIN` 연산을 GPU로 자동 오프로딩합니다.

Android Termux 환경(Qualcomm Adreno 840 + Mesa Turnip Vulkan 1.2)을 포함해 표준 Vulkan 1.2 지원 GPU에서 외부 런타임 의존성 없이 단일 `.duckdb_extension` 바이너리로 동작합니다.

---

## 1. 핵심 아키텍처

* **임베디드 SPIR-V 파이프라인 (`scripts/spv_embed.py` → `src/include/duckgpu_shaders.hpp`)**
  * 모든 GLSL 컴퓨트 셰이더(`.comp`)를 `glslangValidator`로 SPIR-V 1.2로 컴파일한 뒤 C++17 헤더에 상수 배열로 내장합니다.
  * 런타임 파일 I/O 없이 `VulkanContext` 초기화 시 파이프라인을 즉시 생성합니다.
* **이원화 메모리 풀 (`BufferRole::HostIO` / `BufferRole::ScratchWC`)**
  * **`duckgpu_pin(table)`**: 테이블 컬럼을 호스트-GPU 공유 메모리에 핀닝(Pinning)해 반복 쿼리 시 전송 오버헤드를 제거합니다.
  * **스크래치 버퍼 재사용**: 파티셔닝·출력용 임시 버퍼를 이름 기반으로 풀링하며 `CALL duckgpu_clear_scratch();`로 즉시 회수할 수 있습니다.
* **투명한 쿼리 치환 (`OptimizerExtension`)**
  * 표준 SQL을 수정하지 않아도 `duckgpu_optimizer.cpp`가 논리 실행 계획(Logical Plan)을 분석해 조건을 만족하는 연산자를 GPU 테이블 함수로 자동 치환합니다.
  * 조건 미충족 시 또는 `SET duckgpu_enabled = false;` 설정 시 안전하게 DuckDB CPU 실행기로 폴백합니다.

---

## 2. OptimizerExtension 자동 오프로딩 규칙

| 연산자 | 대상 SQL 패턴 | 최소 행 수 / 조건 | 치환 대상 함수 |
|---|---|---|---|
| **Filter + SUM** (Pinned) | `SELECT SUM(v), COUNT(*) FROM t WHERE v <op> C` | `row_count >= 100,000` (Pinned) | `duckgpu_filter_sum` |
| **Filter + SUM** (Unpinned Stream) | `SELECT SUM(v), COUNT(*) FROM t WHERE v <op> C` | `duckgpu_auto_stream = true`, `DOUBLE` 컬럼, `rows >= duckgpu_stream_min_rows` (기본 `1,000,000`) | `duckgpu_stream_filter_sum` |
| **GROUP BY (32-bit)** | `SELECT k, SUM/AVG/COUNT/MIN/MAX(v) FROM t GROUP BY k` | `UINTEGER` 키 + `FLOAT` 값, `row_count >= 500,000` (Pinned) | `duckgpu_groupby` / `duckgpu_groupby_multi` |
| **GROUP BY (64-bit)** | `SELECT k, SUM/AVG/COUNT/MIN/MAX(v) FROM t GROUP BY k` | `BIGINT`/`INTEGER` 키 또는 `DOUBLE` 값, `row_count >= 2,000,000` (Pinned) | `duckgpu_groupby` / `duckgpu_groupby_multi` |
| **INNER HASH JOIN** | `SELECT SUM(f.v * d.w), COUNT(*) FROM f JOIN d ON f.k = d.k` | Fact `row_count >= 100,000` (양쪽 Pinned, 큰 테이블 자동 Probe 선정) | `duckgpu_hash_join` |

* **집계 조합 및 순서 자유도**: `GROUP BY`는 `SUM`, `AVG`, `COUNT(*)`, `MIN`, `MAX` 중 최대 5개 집계의 임의 조합과 순서를 지원합니다. `MIN`/`MAX`가 포함되면 `duckgpu_groupby_multi`, 그 외에는 `duckgpu_groupby`로 자동 라우팅됩니다.

---

## 3. 주요 SPIR-V 셰이더 구성

| 커널 (`KernelId`) | 셰이더 파일 | Shared Memory / 설계 특징 |
|---|---|---|
| `FilterSumV3` / `I32` / `I64` / `F64` | `filter_sum_*.comp` | 타입별 병렬 필터링 및 부분합 리덕션 |
| `RadixHistV2` / `ScanV2` / `ScatterV2` | `radix_*_v2.comp` | 32-bit 64-bin 기수(Radix) 파티셔닝 |
| `RadixAggV4` | `radix_agg_v4.comp` | 2,048슬롯 (32 KB Shared), 64-bit 고정소수점(`×4096`) `SUM` + `COUNT` |
| `RadixAggV4Ext` | `radix_agg_v4_ext.comp` | 1,024슬롯 (24 KB Shared), 무락(Lock-free) **FloatFlip `atomicMin`/`atomicMax`** 기반 5중 집계 |
| `RadixHistW64` / `ScanW64` / `ScatterW64` | `radix_*_w64.comp` | 64-bit 키/값 64-bin 기수 파티셔닝 |
| `RadixAggW64` | `radix_agg_w64.comp` | 1,024슬롯 (28 KB Shared), **TF72(3-limb 72-bit)** 소프트웨어 FP64 누적 + `s_owner` 비스핀락 직렬화 |
| `RadixAggW64Ext` | `radix_agg_w64_ext.comp` | 512슬롯 (22 KB Shared), **TF72 + 64-bit FloatFlip 비교** 기반 `BIGINT`/`DOUBLE` 5중 집계 |
| `JoinDirect*` / `JoinRadix*` (`W64`) | `join_*.comp` | 32-bit 및 64-bit Direct / Radix 파티션 해시 조인 |

> **오버플로 자동 복구**: `GROUP BY` 실행 시 Shared HT 오버플로가 감지되면 `num_subs`를 2배씩 자동 확장해 재실행합니다. 기본 힌트(`est_groups == 100,000`)에서는 32-bit Ext 및 W64 MinMax 경로 모두 `2xSub`(일반 W64는 `1xSub`)로 시작해 불필요한 멀티패스 스캔을 방지합니다.

---

## 4. 실측 벤치마크 (5중 집계 `GROUP BY`)

* **환경**: Android Termux (ARM64) · Qualcomm Adreno 840 (Mesa Turnip Vulkan 1.2) · DuckDB 2.0.1
* **쿼리**: `SELECT k, MIN(v), MAX(v), AVG(v), SUM(v), COUNT(*) FROM t_bench GROUP BY k` (`20,000` 그룹)
* **측정 방식**: `bench_groupby_multi.py` (워밍업 1회 + 3회 반복 중앙값, Pinned 상태)

| Type | Rows | CPU (ms) | GPU Wall (ms) | GPU Kernel (ms) | Speedup | Strategy |
|---|---:|---:|---:|---:|---:|---|
| **32-bit (`U32+F32`)** | 1,000,000 | 39.00 | **5.00** | 3.48 | **7.80x** | `Radix64+Shared24KExt(2xSub,MinMax)` |
| **32-bit (`U32+F32`)** | 5,000,000 | 35.00 | **16.00** | 14.86 | **2.19x** | `Radix64+Shared24KExt(2xSub,MinMax)` |
| **32-bit (`U32+F32`)** | 10,000,000 | 46.00 | **26.00** | 20.93 | **1.77x** | `Radix64+Shared24KExt(2xSub,MinMax)` |
| **64-bit (`I64+F64`)** | 2,000,000 | 24.00 | **22.00** | 19.30 | **1.09x** | `Radix64W(I64,F64,2xSub,TF72,MinMax)` |
| **64-bit (`I64+F64`)** | 5,000,000 | 31.00 | **37.00** | 27.60 | **0.84x** | `Radix64W(I64,F64,2xSub,TF72,MinMax)` |
| **64-bit (`I64+F64`)** | 10,000,000 | 45.00 | **47.00** | 41.21 | **0.96x** | `Radix64W(I64,F64,2xSub,TF72,MinMax)` |

---

## 5. 빌드 및 설치

```bash
# 1. 셰이더 컴파일 및 C++ 헤더 임베딩 (셰이더 수정 시)
cd ~/duckgpu-ext
python3 scripts/spv_embed.py --shaders-dir shaders --output src/include/duckgpu_shaders.hpp --compile

# 2. DuckDB 로드 가능 확장 빌드 및 설치
cd ~/duckdb
ninja -C build/release duckgpu_loadable_extension
build/duckdb -unsigned -c "FORCE INSTALL 'build/release/extension/duckgpu/duckgpu.duckdb_extension';"

