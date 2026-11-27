#!/usr/bin/env python3
"""Benchmark 32-bit & 64-bit 5-aggregate GROUP BY (GPU vs CPU) using build/duckdb."""

import csv
import re
import statistics
import subprocess
import sys
from pathlib import Path

DUCKDB_BIN = sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "duckdb/build/duckdb")
REPEATS = 3

SCENARIOS = [
    # (label, mode, rows, groups)
    ("32-bit (U32+F32)", "32", 1_000_000, 20_000),
    ("32-bit (U32+F32)", "32", 5_000_000, 20_000),
    ("32-bit (U32+F32)", "32", 10_000_000, 20_000),
    ("64-bit (I64+F64)", "64", 2_000_000, 20_000),
    ("64-bit (I64+F64)", "64", 5_000_000, 20_000),
    ("64-bit (I64+F64)", "64", 10_000_000, 20_000),
]


def build_sql(mode: str, rows: int, groups: int) -> str:
    if mode == "32":
        create = (
            f"CREATE TABLE t_bench AS "
            f"SELECT (i % {groups})::UINTEGER AS k, "
            f"(((i % 4096) - 2048) * 0.25)::FLOAT AS v "
            f"FROM range({rows}) t(i);"
        )
    else:
        create = (
            f"CREATE TABLE t_bench AS "
            f"SELECT ((i % {groups}) - {groups // 2})::BIGINT AS k, "
            f"(((i % 8192) - 4096) * 0.125 + 0.0001)::DOUBLE AS v "
            f"FROM range({rows}) t(i);"
        )

    query = (
        "SELECT SUM(mn + mx + av + sm + ct) AS chk FROM ("
        "SELECT k, MIN(v) AS mn, MAX(v) AS mx, AVG(v) AS av, SUM(v) AS sm, COUNT(*) AS ct "
        "FROM t_bench GROUP BY k"
        ");"
    )

    lines = [
        "LOAD duckgpu;",
        create,
        "CALL duckgpu_pin('t_bench');",
        ".mode csv",
        ".headers off",
        # GPU 워밍업 1회
        "SET duckgpu_enabled = true;",
        query,
        ".timer on",
    ]
    # GPU 본 측정
    for _ in range(REPEATS):
        lines.append(query)
    lines.append(".timer off")
    lines.append("SELECT 'STATS', strategy, gpu_ms, total_ms FROM duckgpu_last_stats();")

    # CPU 워밍업 1회
    lines.append("SET duckgpu_enabled = false;")
    lines.append(query)
    lines.append(".timer on")
    # CPU 본 측정
    for _ in range(REPEATS):
        lines.append(query)
    lines.append(".timer off")

    lines.extend([
        "CALL duckgpu_clear_scratch();",
        "CALL duckgpu_unpin('t_bench');",
    ])
    return "\n".join(lines) + "\n"


def run_case(label: str, mode: str, rows: int, groups: int):
    sql = build_sql(mode, rows, groups)
    proc = subprocess.run(
        [DUCKDB_BIN, "-unsigned"],
        input=sql,
        text=True,
        capture_output=True,
        check=True,
    )
    out = proc.stdout + "\n" + proc.stderr
    times_ms = [float(m) * 1000.0 for m in re.findall(r"Run Time \(s\): real ([0-9.]+)", out)]
    if len(times_ms) < REPEATS * 2:
        raise RuntimeError(f"Unexpected timer count ({len(times_ms)}):\n{out}")

    gpu_wall_ms = statistics.median(times_ms[:REPEATS])
    cpu_wall_ms = statistics.median(times_ms[REPEATS : REPEATS * 2])

    strat = "N/A"
    gpu_kernel_ms = 0.0
    for line in out.splitlines():
        if line.startswith("STATS,"):
            row = next(csv.reader([line]))
            if len(row) >= 4:
                strat = row[1]
                gpu_kernel_ms = float(row[2])
            break

    return {
        "label": label,
        "rows": rows,
        "strat": strat,
        "cpu_ms": cpu_wall_ms,
        "gpu_wall_ms": gpu_wall_ms,
        "gpu_kernel_ms": gpu_kernel_ms,
        "speedup": cpu_wall_ms / gpu_wall_ms if gpu_wall_ms > 0 else 0.0,
    }


def main():
    print(f"Binary : {DUCKDB_BIN}")
    print(f"Repeats: {REPEATS} (median after 1 warmup)\n")
    header = (
        f"| {'Type':<16} | {'Rows':>10} | {'CPU (ms)':>9} | {'GPU Wall (ms)':>13} | "
        f"{'GPU Kernel (ms)':>15} | {'Speedup':>8} | {'Strategy':<36} |"
    )
    sep = (
        f"|{'-'*18}|{'-'*12}|{'-'*11}|{'-'*15}|"
        f"{'-'*17}|{'-'*10}|{'-'*38}|"
    )
    print(header)
    print(sep)

    for label, mode, rows, groups in SCENARIOS:
        r = run_case(label, mode, rows, groups)
        print(
            f"| {r['label']:<16} | {r['rows']:>10,} | {r['cpu_ms']:>9.2f} | "
            f"{r['gpu_wall_ms']:>13.2f} | {r['gpu_kernel_ms']:>15.2f} | "
            f"{r['speedup']:>7.2f}x | {r['strat']:<36} |"
        )


if __name__ == "__main__":
    main()
