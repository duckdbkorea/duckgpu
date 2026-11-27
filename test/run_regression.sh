#!/usr/bin/env bash
set -euo pipefail

DUCKDB_BIN="${1:-$HOME/duckdb/build/duckdb}"

"$DUCKDB_BIN" -unsigned -c "
LOAD duckgpu;

CREATE TEMP TABLE reg_results (
    test_name VARCHAR,
    status    VARCHAR,
    detail    VARCHAR
);

-- =========================================================================
-- 공통 테스트 테이블 (1~3번)
-- =========================================================================
CREATE TABLE reg_fact AS
SELECT
    (i % 20000)::UINTEGER AS k32,
    (((i % 4096) - 2048) * 0.25)::FLOAT AS v32,
    (i % 20000)::BIGINT AS k64,
    (((i % 10000) - 5000) * 0.25)::DOUBLE AS v64
FROM range(1000000) t(i);

CREATE TABLE reg_dim AS
SELECT
    i::UINTEGER AS k32,
    ((i % 100) * 0.5)::FLOAT AS w32
FROM range(20000) t(i);

CALL duckgpu_pin('reg_fact');
CALL duckgpu_pin('reg_dim');

-- 1. Pinned Filter+SUM Auto
CREATE TEMP TABLE t1_gpu AS SELECT SUM(v64) AS s, COUNT(*) AS c FROM reg_fact WHERE v64 > 100.0;
CREATE TEMP TABLE t1_st  AS SELECT operator FROM duckgpu_last_stats();
SET duckgpu_enabled = false;
CREATE TEMP TABLE t1_cpu AS SELECT SUM(v64) AS s, COUNT(*) AS c FROM reg_fact WHERE v64 > 100.0;
SET duckgpu_enabled = true;
INSERT INTO reg_results
SELECT
    '1. Pinned Filter+SUM Auto',
    CASE WHEN s.operator = 'filter_sum' AND ABS(g.s - c.s) < 1e-6 AND g.c = c.c THEN 'PASS' ELSE 'FAIL' END,
    'op=' || s.operator || ', diff=' || CAST(ROUND(ABS(g.s - c.s), 6) AS VARCHAR)
FROM t1_gpu g, t1_cpu c, t1_st s;

-- 2. Pinned GROUP BY Auto
CREATE TEMP TABLE t2_gpu AS SELECT k32, SUM(v32) AS s, COUNT(*) AS c FROM reg_fact GROUP BY k32;
CREATE TEMP TABLE t2_st  AS SELECT operator, output_rows FROM duckgpu_last_stats();
SET duckgpu_enabled = false;
CREATE TEMP TABLE t2_cpu AS SELECT k32, SUM(v32) AS s, COUNT(*) AS c FROM reg_fact GROUP BY k32;
SET duckgpu_enabled = true;
INSERT INTO reg_results
SELECT
    '2. Pinned GROUP BY Auto',
    CASE WHEN s.operator = 'groupby' AND COUNT(*) = 20000 AND MAX(ABS(g.s - c.s)) < 1e-6 AND SUM(CASE WHEN g.c != c.c THEN 1 ELSE 0 END) = 0
         THEN 'PASS' ELSE 'FAIL' END,
    'op=' || s.operator || ', groups=' || CAST(s.output_rows AS VARCHAR)
FROM t2_gpu g JOIN t2_cpu c ON g.k32 = c.k32, t2_st s
GROUP BY s.operator, s.output_rows;

-- 3. Pinned INNER JOIN Auto
CREATE TEMP TABLE t3_gpu AS SELECT SUM(f.v32 * d.w32) AS s, COUNT(*) AS c FROM reg_fact f JOIN reg_dim d ON f.k32 = d.k32;
CREATE TEMP TABLE t3_st  AS SELECT operator, input_rows FROM duckgpu_last_stats();
SET duckgpu_enabled = false;
CREATE TEMP TABLE t3_cpu AS SELECT SUM(f.v32 * d.w32) AS s, COUNT(*) AS c FROM reg_fact f JOIN reg_dim d ON f.k32 = d.k32;
SET duckgpu_enabled = true;
INSERT INTO reg_results
SELECT
    '3. Pinned INNER JOIN Auto',
    CASE WHEN s.operator = 'hash_join' AND ABS(g.s - c.s) < 1e-3 AND g.c = c.c THEN 'PASS' ELSE 'FAIL' END,
    'op=' || s.operator || ', rows=' || CAST(g.c AS VARCHAR)
FROM t3_gpu g, t3_cpu c, t3_st s;

-- 6. 32-bit GROUP BY 5중 집계 (MIN/MAX/AVG/SUM/COUNT)
CREATE TEMP TABLE t6_gpu AS
SELECT k32, MIN(v32) AS mn, MAX(v32) AS mx, AVG(v32) AS av, SUM(v32) AS sm, COUNT(*) AS ct
FROM reg_fact GROUP BY k32;
CREATE TEMP TABLE t6_st AS SELECT operator, strategy, output_rows FROM duckgpu_last_stats();
SET duckgpu_enabled = false;
CREATE TEMP TABLE t6_cpu AS
SELECT k32, MIN(v32) AS mn, MAX(v32) AS mx, AVG(v32) AS av, SUM(v32) AS sm, COUNT(*) AS ct
FROM reg_fact GROUP BY k32;
SET duckgpu_enabled = true;
INSERT INTO reg_results
SELECT
    '6. 32-bit GROUP BY 5-Agg',
    CASE WHEN s.operator = 'groupby' AND s.strategy LIKE '%MinMax%' AND COUNT(*) = 20000
              AND MAX(ABS(g.mn - c.mn)) = 0.0 AND MAX(ABS(g.mx - c.mx)) = 0.0
              AND MAX(ABS(g.av - c.av)) < 1e-9 AND MAX(ABS(g.sm - c.sm)) < 1e-9
              AND SUM(CASE WHEN g.ct != c.ct THEN 1 ELSE 0 END) = 0
         THEN 'PASS' ELSE 'FAIL' END,
    'strat=' || s.strategy || ', groups=' || CAST(s.output_rows AS VARCHAR)
FROM t6_gpu g JOIN t6_cpu c ON g.k32 = c.k32, t6_st s
GROUP BY s.operator, s.strategy, s.output_rows;

CALL duckgpu_unpin('reg_fact');
CALL duckgpu_unpin('reg_dim');
CALL duckgpu_clear_scratch();

-- 4. Unpinned Auto Stream (1M rows)
SET duckgpu_auto_stream = true;
SET duckgpu_stream_min_rows = 1000000;
CREATE TEMP TABLE t4_gpu AS SELECT SUM(v64) AS s, COUNT(*) AS c FROM reg_fact WHERE v64 > 100.0;
CREATE TEMP TABLE t4_st  AS SELECT operator, scratch_pool_mb FROM duckgpu_last_stats();
SET duckgpu_enabled = false;
CREATE TEMP TABLE t4_cpu AS SELECT SUM(v64) AS s, COUNT(*) AS c FROM reg_fact WHERE v64 > 100.0;
SET duckgpu_enabled = true;
INSERT INTO reg_results
SELECT
    '4. Unpinned Auto Stream',
    CASE WHEN s.operator = 'stream_filter_sum' AND ABS(g.s - c.s) < 1e-6 AND g.c = c.c THEN 'PASS' ELSE 'FAIL' END,
    'op=' || s.operator || ', pool_mb=' || CAST(ROUND(s.scratch_pool_mb, 3) AS VARCHAR)
FROM t4_gpu g, t4_cpu c, t4_st s;

-- 5. NULL + SelVec Stream
CREATE TABLE reg_null AS
SELECT CASE WHEN i % 7 = 0 THEN NULL ELSE (((i % 10000) - 5000) * 0.25)::DOUBLE END AS x
FROM range(1000000) t(i);
CREATE TEMP TABLE t5_gpu AS SELECT SUM(x) AS s, COUNT(*) AS c FROM reg_null WHERE x > 200.0;
SET duckgpu_enabled = false;
CREATE TEMP TABLE t5_cpu AS SELECT SUM(x) AS s, COUNT(*) AS c FROM reg_null WHERE x > 200.0;
SET duckgpu_enabled = true;
INSERT INTO reg_results
SELECT
    '5. NULL + SelVec Stream',
    CASE WHEN ABS(g.s - c.s) < 1e-6 AND g.c = c.c THEN 'PASS' ELSE 'FAIL' END,
    'diff=' || CAST(ROUND(ABS(g.s - c.s), 6) AS VARCHAR) || ', cnt=' || CAST(g.c AS VARCHAR)
FROM t5_gpu g, t5_cpu c;
DROP TABLE reg_null;

-- 7. 64-bit GROUP BY 5중 집계 (BIGINT + DOUBLE, 2M rows)
CREATE TABLE reg_m64 AS
SELECT
    ((i % 20000) - 10000)::BIGINT AS k64,
    (((i % 8192) - 4096) * 0.125 + 0.0001)::DOUBLE AS v64
FROM range(2000000) t(i);
CALL duckgpu_pin('reg_m64');
CREATE TEMP TABLE t7_gpu AS
SELECT k64, MIN(v64) AS mn, MAX(v64) AS mx, AVG(v64) AS av, SUM(v64) AS sm, COUNT(*) AS ct
FROM reg_m64 GROUP BY k64;
CREATE TEMP TABLE t7_st AS SELECT operator, strategy, output_rows FROM duckgpu_last_stats();
SET duckgpu_enabled = false;
CREATE TEMP TABLE t7_cpu AS
SELECT k64, MIN(v64) AS mn, MAX(v64) AS mx, AVG(v64) AS av, SUM(v64) AS sm, COUNT(*) AS ct
FROM reg_m64 GROUP BY k64;
SET duckgpu_enabled = true;
INSERT INTO reg_results
SELECT
    '7. 64-bit GROUP BY 5-Agg',
    CASE WHEN s.operator = 'groupby' AND s.strategy LIKE '%Radix64W%MinMax%' AND COUNT(*) = 20000
              AND MAX(ABS(g.mn - c.mn)) = 0.0 AND MAX(ABS(g.mx - c.mx)) = 0.0
              AND MAX(ABS(g.av - c.av)) < 1e-11 AND MAX(ABS(g.sm - c.sm)) < 1e-9
              AND SUM(CASE WHEN g.ct != c.ct THEN 1 ELSE 0 END) = 0
         THEN 'PASS' ELSE 'FAIL' END,
    'strat=' || s.strategy || ', groups=' || CAST(s.output_rows AS VARCHAR)
FROM t7_gpu g JOIN t7_cpu c ON g.k64 = c.k64, t7_st s
GROUP BY s.operator, s.strategy, s.output_rows;
CALL duckgpu_unpin('reg_m64');
DROP TABLE reg_m64;

-- 8. duckgpu_stream_min_rows 임계값 전환 (500k rows)
CREATE TABLE reg_thresh AS
SELECT (((i % 10000) - 5000) * 0.25)::DOUBLE AS x
FROM range(500000) t(i);
SET duckgpu_auto_stream = true;

-- 8a) 기본값(1,000,000) -> CPU 폴백 (scratch_pool_mb = 0 유지)
CALL duckgpu_clear_scratch();
SET duckgpu_stream_min_rows = 1000000;
CREATE TEMP TABLE t8_a AS SELECT SUM(x) AS s, COUNT(*) AS c FROM reg_thresh WHERE x > 100.0;
CREATE TEMP TABLE t8_st_a AS SELECT operator, scratch_pool_mb FROM duckgpu_last_stats();

-- 8b) 임계값 하향(100,000) -> stream_filter_sum 자동 발동
SET duckgpu_stream_min_rows = 100000;
CREATE TEMP TABLE t8_b AS SELECT SUM(x) AS s, COUNT(*) AS c FROM reg_thresh WHERE x > 100.0;
CREATE TEMP TABLE t8_st_b AS SELECT operator, input_rows, output_rows FROM duckgpu_last_stats();

-- 8c) 임계값 상향(600,000) -> 다시 CPU 폴백 (clear 후 scratch_pool_mb = 0 유지)
CALL duckgpu_clear_scratch();
SET duckgpu_stream_min_rows = 600000;
CREATE TEMP TABLE t8_c AS SELECT SUM(x) AS s, COUNT(*) AS c FROM reg_thresh WHERE x > 100.0;
CREATE TEMP TABLE t8_st_c AS SELECT scratch_pool_mb FROM duckgpu_last_stats();

INSERT INTO reg_results
SELECT
    '8. stream_min_rows Switch',
    CASE WHEN sa.operator != 'stream_filter_sum' AND sa.scratch_pool_mb = 0.0
              AND sb.operator = 'stream_filter_sum' AND sb.input_rows = 500000 AND sb.output_rows = 229950
              AND sc.scratch_pool_mb = 0.0
              AND ABS(a.s - b.s) < 1e-6 AND ABS(b.s - c.s) < 1e-6 AND a.c = b.c AND b.c = c.c
         THEN 'PASS' ELSE 'FAIL' END,
    '1M=CPU, 100K=' || sb.operator || '(' || CAST(sb.output_rows AS VARCHAR) || '), 600K=CPU'
FROM t8_a a, t8_b b, t8_c c, t8_st_a sa, t8_st_b sb, t8_st_c sc;

DROP TABLE reg_thresh;
DROP TABLE reg_fact;
DROP TABLE reg_dim;

SELECT * FROM reg_results ORDER BY test_name;
CALL duckgpu_clear_scratch();
"
