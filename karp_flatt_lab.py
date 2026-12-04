#!/usr/bin/env python3
"""Combined Karp-Flatt Lab Suite: Tasks 1-4 and Verification Runner.

Usage:
    python3 karp_flatt_lab.py task1 [--smoke-test] [--n-override N]
    python3 karp_flatt_lab.py task2 [--smoke-test] [--rows R] [--cols C] [--steps S]
    python3 karp_flatt_lab.py task3 [--smoke-test] [--rows R] [--cols C] [--steps S]
    python3 karp_flatt_lab.py task4 [--smoke-test] [--m-rows M] [--width W] [--max-iter I]
    python3 karp_flatt_lab.py verify [--min-runtime-s 7000]
    python3 karp_flatt_lab.py all [--smoke-test]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any


# =============================================================================
# Shared Utilities & Telemetry Helpers
# =============================================================================

def get_host_seed() -> int:
    try:
        user = os.getlogin()
    except OSError:
        user = os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())
    nodename = os.uname().nodename
    digest = hashlib.sha256(f"{nodename}:{user}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def karp_flatt_metrics(t1: float, tp: float, p: int) -> tuple[float, float, float]:
    speedup = t1 / tp if tp > 0 else 0.0
    efficiency = speedup / p if p > 0 else 0.0
    if p <= 1 or t1 <= 0 or speedup == 0.0:
        e_p = 0.0 if p == 1 else 1.0
    else:
        e_p = ((1.0 / speedup) - (1.0 / p)) / (1.0 - (1.0 / p))
    return speedup, efficiency, e_p


def capture_telemetry(
    *,
    task: str,
    mode: str,
    p: int,
    trial: int,
    t1: float,
    tp: float,
    wall_start_ns: int,
    wall_end_ns: int,
    proc_start_ns: int,
    proc_end_ns: int,
    rusage_before: resource.struct_rusage,
    rusage_after: resource.struct_rusage,
    worker_pids: set[int],
    output_hash: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    speedup, efficiency, e_p = karp_flatt_metrics(t1, tp, p)
    record: dict[str, Any] = {
        "task": task,
        "mode": mode,
        "p": p,
        "trial": trial,
        "pid": os.getpid(),
        "worker_pids": sorted(worker_pids),
        "wall_start_ns": wall_start_ns,
        "wall_end_ns": wall_end_ns,
        "elapsed_s": tp,
        "t1_s": t1,
        "tp_s": tp,
        "speedup": speedup,
        "efficiency": efficiency,
        "karp_flatt_e": e_p,
        "proc_time_ns": proc_end_ns - proc_start_ns,
        "voluntary_ctx_switches": rusage_after.ru_nvcsw - rusage_before.ru_nvcsw,
        "involuntary_ctx_switches": rusage_after.ru_nivcsw - rusage_before.ru_nivcsw,
        "output_sha256": output_hash,
    }
    if extra:
        record.update(extra)
    return record


def append_jsonl(log_path: Path, record: dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


# =============================================================================
# Task 1: Calibration & GIL vs. Process Isolation
# =============================================================================

def _pow_work_item(args: tuple[int, int, int, int]) -> int:
    """Pure-Python CPU-bound modular exponentiation & prime-gap sieving item."""
    seed, idx, base_exp, sieve_limit = args
    acc = 0
    mod = (1 << 61) - 1
    base = ((seed ^ (idx * 0x9E3779B97F4A7C15)) % (mod - 3)) + 3
    exp = base_exp + (idx % 97)
    val = pow(base, exp, mod)

    limit = max(32, sieve_limit)
    is_prime = bytearray([1]) * (limit + 1)
    is_prime[0:2] = bytearray([0, 0])
    i = 2
    while i * i <= limit:
        if is_prime[i]:
            step = i
            start = i * i
            is_prime[start : limit + 1 : step] = bytearray(
                (limit - start) // step + 1
            )
        i += 1

    prev_p = 2
    max_gap = 0
    for n in range(3, limit + 1, 2):
        if is_prime[n]:
            gap = n - prev_p
            if gap > max_gap:
                max_gap = gap
            prev_p = n

    acc ^= (val ^ (max_gap * 1000003 + idx)) & ((1 << 64) - 1)
    return acc


def _task1_proc_wrapper(it: tuple[int, int, int, int]) -> tuple[int, int]:
    return os.getpid(), _pow_work_item(it)


def run_task1_batch(
    seed: int,
    start_idx: int,
    count: int,
    base_exp: int,
    sieve_limit: int,
    executor_kind: str,
    workers: int,
    worker_pids_out: set[int],
) -> str:
    items = [(seed, start_idx + k, base_exp, sieve_limit) for k in range(count)]

    if executor_kind == "serial" or workers <= 1:
        worker_pids_out.add(os.getpid())
        results = [_pow_work_item(it) for it in items]
    elif executor_kind == "thread":
        def _thread_wrapper(it: tuple[int, int, int, int]) -> int:
            worker_pids_out.add(os.getpid())
            return _pow_work_item(it)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(_thread_wrapper, items, chunksize=max(1, count // (workers * 4)))
            )
    elif executor_kind == "process":
        with ProcessPoolExecutor(max_workers=workers) as pool:
            raw = list(
                pool.map(_task1_proc_wrapper, items, chunksize=max(1, count // (workers * 4)))
            )
        results = []
        for pid, val in raw:
            worker_pids_out.add(pid)
            results.append(val)
    else:
        raise ValueError(f"Unsupported executor_kind: {executor_kind}")

    hasher = hashlib.sha256()
    for r in results:
        hasher.update(r.to_bytes(8, "little", signed=False))
    return hasher.hexdigest()


def calibrate_task1_n(
    seed: int,
    base_exp: int,
    sieve_limit: int,
    target_min_s: float = 720.0,
    target_max_s: float = 900.0,
    log_path: Path | None = None,
) -> tuple[int, float, str]:
    target_mid = 0.5 * (target_min_s + target_max_s)
    n_value = 64

    while True:
        pids: set[int] = set()
        ru_before = resource.getrusage(resource.RUSAGE_SELF)
        proc_before = time.process_time_ns()
        w_before = time.perf_counter_ns()
        digest = run_task1_batch(
            seed, 0, n_value, base_exp, sieve_limit, "serial", 1, pids
        )
        w_after = time.perf_counter_ns()
        proc_after = time.process_time_ns()
        ru_after = resource.getrusage(resource.RUSAGE_SELF)
        elapsed = (w_after - w_before) / 1e9

        print(
            f"[task1 calibrate] N={n_value} -> {elapsed:.2f}s "
            f"(target [{target_min_s:.0f}s, {target_max_s:.0f}s])"
        )

        if log_path is not None:
            rec = capture_telemetry(
                task="task1_gil",
                mode="calibration",
                p=1,
                trial=0,
                t1=elapsed,
                tp=elapsed,
                wall_start_ns=w_before,
                wall_end_ns=w_after,
                proc_start_ns=proc_before,
                proc_end_ns=proc_after,
                rusage_before=ru_before,
                rusage_after=ru_after,
                worker_pids=pids,
                output_hash=digest,
                extra={
                    "calibrated_n": n_value,
                    "in_target_window": target_min_s <= elapsed <= target_max_s,
                },
            )
            append_jsonl(log_path, rec)

        if target_min_s <= elapsed <= target_max_s:
            return n_value, elapsed, digest

        if elapsed <= 0.01:
            scale = 8.0
        else:
            scale = max(1.25, min(6.0, target_mid / elapsed))
        n_value = max(n_value + 1, int(round(n_value * scale)))


def run_task1(
    smoke_test: bool = False,
    n_override: int = 0,
    base_exp: int = 65537,
    sieve_limit: int = 25000,
    log_file: Path = Path("logs/task1.jsonl"),
) -> None:
    seed = get_host_seed()
    phys_cores = os.cpu_count() or 1
    use_sub_workload = phys_cores < 8 and not smoke_test

    if smoke_test:
        n_full = 16
        sieve_limit = 2000
        trials = 1
        pids: set[int] = set()
        ru_b = resource.getrusage(resource.RUSAGE_SELF)
        p_b = time.process_time_ns()
        w_b = time.perf_counter_ns()
        base_hash = run_task1_batch(seed, 0, n_full, base_exp, sieve_limit, "serial", 1, pids)
        w_a = time.perf_counter_ns()
        p_a = time.process_time_ns()
        ru_a = resource.getrusage(resource.RUSAGE_SELF)
        t1_full = (w_a - w_b) / 1e9
        append_jsonl(
            log_file,
            capture_telemetry(
                task="task1_gil",
                mode="baseline_p1",
                p=1,
                trial=1,
                t1=t1_full,
                tp=t1_full,
                wall_start_ns=w_b,
                wall_end_ns=w_a,
                proc_start_ns=p_b,
                proc_end_ns=p_a,
                rusage_before=ru_b,
                rusage_after=ru_a,
                worker_pids=pids,
                output_hash=base_hash,
                extra={"workload_n": n_full, "sub_workload": False},
            ),
        )
    elif n_override > 0:
        n_full = n_override
        pids = set()
        ru_b = resource.getrusage(resource.RUSAGE_SELF)
        p_b = time.process_time_ns()
        w_b = time.perf_counter_ns()
        base_hash = run_task1_batch(seed, 0, n_full, base_exp, sieve_limit, "serial", 1, pids)
        w_a = time.perf_counter_ns()
        p_a = time.process_time_ns()
        ru_a = resource.getrusage(resource.RUSAGE_SELF)
        t1_full = (w_a - w_b) / 1e9
        append_jsonl(
            log_file,
            capture_telemetry(
                task="task1_gil",
                mode="baseline_p1",
                p=1,
                trial=1,
                t1=t1_full,
                tp=t1_full,
                wall_start_ns=w_b,
                wall_end_ns=w_a,
                proc_start_ns=p_b,
                proc_end_ns=p_a,
                rusage_before=ru_b,
                rusage_after=ru_a,
                worker_pids=pids,
                output_hash=base_hash,
                extra={"workload_n": n_full, "sub_workload": False},
            ),
        )
        trials = 3
    else:
        n_full, t1_full, base_hash = calibrate_task1_n(
            seed=seed,
            base_exp=base_exp,
            sieve_limit=sieve_limit,
            target_min_s=720.0,
            target_max_s=900.0,
            log_path=log_file,
        )
        trials = 3

    if use_sub_workload:
        bench_n = max(8, n_full // 4)
        pids_sub: set[int] = set()
        ru_b = resource.getrusage(resource.RUSAGE_SELF)
        p_b = time.process_time_ns()
        w_b = time.perf_counter_ns()
        bench_hash = run_task1_batch(
            seed, 0, bench_n, base_exp, sieve_limit, "serial", 1, pids_sub
        )
        w_a = time.perf_counter_ns()
        p_a = time.process_time_ns()
        ru_a = resource.getrusage(resource.RUSAGE_SELF)
        t1_bench = (w_a - w_b) / 1e9
        append_jsonl(
            log_file,
            capture_telemetry(
                task="task1_gil",
                mode="baseline_p1_sub",
                p=1,
                trial=1,
                t1=t1_bench,
                tp=t1_bench,
                wall_start_ns=w_b,
                wall_end_ns=w_a,
                proc_start_ns=p_b,
                proc_end_ns=p_a,
                rusage_before=ru_b,
                rusage_after=ru_a,
                worker_pids=pids_sub,
                output_hash=bench_hash,
                extra={"workload_n": bench_n, "full_n": n_full, "sub_workload": True},
            ),
        )
    else:
        bench_n = n_full
        t1_bench = t1_full
        bench_hash = base_hash

    for mode in ("thread", "process"):
        for p in (2, 4, 8):
            for trial in range(1, trials + 1):
                pids = set()
                ru_before = resource.getrusage(resource.RUSAGE_SELF)
                proc_before = time.process_time_ns()
                w_before = time.perf_counter_ns()
                out_hash = run_task1_batch(
                    seed, 0, bench_n, base_exp, sieve_limit, mode, p, pids
                )
                w_after = time.perf_counter_ns()
                proc_after = time.process_time_ns()
                ru_after = resource.getrusage(resource.RUSAGE_SELF)
                tp = (w_after - w_before) / 1e9

                rec = capture_telemetry(
                    task="task1_gil",
                    mode=mode,
                    p=p,
                    trial=trial,
                    t1=t1_bench,
                    tp=tp,
                    wall_start_ns=w_before,
                    wall_end_ns=w_after,
                    proc_start_ns=proc_before,
                    proc_end_ns=proc_after,
                    rusage_before=ru_before,
                    rusage_after=ru_after,
                    worker_pids=pids,
                    output_hash=out_hash,
                    extra={
                        "matches_p1_hash": out_hash == bench_hash,
                        "workload_n": bench_n,
                        "sub_workload": use_sub_workload,
                    },
                )
                append_jsonl(log_file, rec)

                print(
                    f"[task1] mode={mode:<7} p={p} trial={trial} "
                    f"Tp={tp:.3f}s S(p)={rec['speedup']:.3f} "
                    f"E(p)={rec['efficiency']:.3f} e(p)={rec['karp_flatt_e']:.4f} "
                    f"sha256={out_hash[:12]}"
                )


# =============================================================================
# Task 2: 2D Stencil Simulation with IPC Serialization Overhead
# =============================================================================

def hash_grid(grid: bytearray) -> str:
    return hashlib.sha256(grid).hexdigest()


def init_grid(rows: int, cols: int, seed: int) -> bytearray:
    grid = bytearray(rows * cols)
    state = seed & 0xFFFFFFFFFFFFFFFF
    for r in range(rows):
        row_off = r * cols
        is_border_r = r == 0 or r == rows - 1
        for c in range(cols):
            state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            if is_border_r or c == 0 or c == cols - 1:
                grid[row_off + c] = (state >> 56) & 0xFF
            else:
                grid[row_off + c] = (state >> 48) & 0xFF
    return grid


def _stencil_slice_worker(
    payload: tuple[bytes, int, int, int, int, int, int]
) -> tuple[int, int, bytes, bytes, bytes]:
    slab, cols, padded_rows, top_fixed, bot_fixed, substeps, worker_id = payload
    pid = os.getpid()
    cur = bytearray(slab)
    nxt = bytearray(slab)

    for _ in range(substeps):
        for pr in range(1, padded_rows - 1):
            if top_fixed and pr == 1:
                nxt[pr * cols : (pr + 1) * cols] = cur[pr * cols : (pr + 1) * cols]
                continue
            if bot_fixed and pr == padded_rows - 2:
                nxt[pr * cols : (pr + 1) * cols] = cur[pr * cols : (pr + 1) * cols]
                continue

            row_off = pr * cols
            up_off = (pr - 1) * cols
            dn_off = (pr + 1) * cols
            nxt[row_off] = cur[row_off]
            for c in range(1, cols - 1):
                s = (
                    cur[up_off + c]
                    + cur[dn_off + c]
                    + cur[row_off + c - 1]
                    + cur[row_off + c + 1]
                )
                nxt[row_off + c] = s >> 2
            nxt[row_off + cols - 1] = cur[row_off + cols - 1]
        cur, nxt = nxt, cur

    interior = bytes(cur[cols : (padded_rows - 1) * cols])
    top_ghost = bytes(cur[cols : 2 * cols])
    bot_ghost = bytes(cur[(padded_rows - 2) * cols : (padded_rows - 1) * cols])
    return pid, worker_id, interior, top_ghost, bot_ghost


def simulate_stencil_ipc(
    grid: bytearray,
    rows: int,
    cols: int,
    steps: int,
    workers: int,
    worker_pids_out: set[int],
    substeps_per_exchange: int = 1,
) -> bytearray:
    current = bytearray(grid)
    if workers <= 1:
        worker_pids_out.add(os.getpid())
        nxt = bytearray(current)
        for _ in range(steps):
            for r in range(1, rows - 1):
                row_off = r * cols
                up_off = (r - 1) * cols
                dn_off = (r + 1) * cols
                nxt[row_off] = current[row_off]
                for c in range(1, cols - 1):
                    s = (
                        current[up_off + c]
                        + current[dn_off + c]
                        + current[row_off + c - 1]
                        + current[row_off + c + 1]
                    )
                    nxt[row_off + c] = s >> 2
                nxt[row_off + cols - 1] = current[row_off + cols - 1]
            current, nxt = nxt, current
        return current

    bounds: list[tuple[int, int]] = []
    base_h = rows // workers
    rem = rows % workers
    cursor = 0
    for w in range(workers):
        h = base_h + (1 if w < rem else 0)
        bounds.append((cursor, cursor + h))
        cursor += h

    exchanges = max(1, steps // substeps_per_exchange)
    remainder_steps = steps % substeps_per_exchange

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for ex in range(exchanges):
            step_count = substeps_per_exchange + (remainder_steps if ex == exchanges - 1 else 0)
            tasks: list[tuple[bytes, int, int, int, int, int, int]] = []
            for w, (r0, r1) in enumerate(bounds):
                pad_top = 1 if r0 > 0 else 0
                pad_bot = 1 if r1 < rows else 0
                s_r0 = r0 - pad_top
                s_r1 = r1 + pad_bot
                slab = bytes(current[s_r0 * cols : s_r1 * cols])
                padded_rows = s_r1 - s_r0
                tasks.append(
                    (
                        slab,
                        cols,
                        padded_rows,
                        1 if r0 == 0 else 0,
                        1 if r1 == rows else 0,
                        step_count,
                        w,
                    )
                )

            outputs = list(pool.map(_stencil_slice_worker, tasks))
            for pid, w, interior, _, _ in outputs:
                worker_pids_out.add(pid)
                r0, r1 = bounds[w]
                current[r0 * cols : r1 * cols] = interior

    return current


def calibrate_task2_rows(
    seed: int,
    cols: int,
    steps: int,
    target_s: float = 300.0,
    log_path: Path | None = None,
) -> tuple[int, float, str]:
    rows = 128
    while True:
        grid = init_grid(rows, cols, seed)
        pids: set[int] = set()
        ru_b = resource.getrusage(resource.RUSAGE_SELF)
        p_b = time.process_time_ns()
        w_b = time.perf_counter_ns()
        out = simulate_stencil_ipc(grid, rows, cols, steps, 1, pids)
        w_a = time.perf_counter_ns()
        p_a = time.process_time_ns()
        ru_a = resource.getrusage(resource.RUSAGE_SELF)
        elapsed = (w_a - w_b) / 1e9
        digest = hash_grid(out)

        print(
            f"[task2 calibrate] rows={rows}, cols={cols}, steps={steps} "
            f"-> {elapsed:.2f}s (target ~{target_s:.0f}s)"
        )
        if log_path is not None:
            rec = capture_telemetry(
                task="task2_ipc",
                mode="calibration",
                p=1,
                trial=0,
                t1=elapsed,
                tp=elapsed,
                wall_start_ns=w_b,
                wall_end_ns=w_a,
                proc_start_ns=p_b,
                proc_end_ns=p_a,
                rusage_before=ru_b,
                rusage_after=ru_a,
                worker_pids=pids,
                output_hash=digest,
                extra={"rows": rows, "cols": cols, "steps": steps},
            )
            append_jsonl(log_path, rec)

        if 0.85 * target_s <= elapsed <= 1.15 * target_s:
            return rows, elapsed, digest

        ratio = max(1.2, min(4.0, target_s / max(elapsed, 0.005)))
        rows = max(rows + 16, int(round(rows * ratio)))


def run_task2(
    smoke_test: bool = False,
    rows: int = 0,
    cols: int = 256,
    steps: int = 500,
    log_file: Path = Path("logs/task2.jsonl"),
) -> tuple[int, int, int, str]:
    seed = get_host_seed()

    if smoke_test:
        rows, cols, steps, trials = 64, 64, 20, 1
        t1 = 1.0
        base_hash = ""
    else:
        trials = 3
        if rows > 0:
            t1 = 1.0
            base_hash = ""
        else:
            rows, t1, base_hash = calibrate_task2_rows(seed, cols, steps, 300.0, log_file)

    for p in (1, 2, 4, 8):
        for trial in range(1, trials + 1):
            grid = init_grid(rows, cols, seed)
            pids: set[int] = set()
            ru_b = resource.getrusage(resource.RUSAGE_SELF)
            p_b = time.process_time_ns()
            w_b = time.perf_counter_ns()
            out = simulate_stencil_ipc(grid, rows, cols, steps, p, pids)
            w_a = time.perf_counter_ns()
            p_a = time.process_time_ns()
            ru_a = resource.getrusage(resource.RUSAGE_SELF)
            tp = (w_a - w_b) / 1e9
            digest = hash_grid(out)

            if p == 1 and trial == 1:
                t1 = tp
                base_hash = digest

            rec = capture_telemetry(
                task="task2_ipc",
                mode="ipc_pool_map",
                p=p,
                trial=trial,
                t1=t1,
                tp=tp,
                wall_start_ns=w_b,
                wall_end_ns=w_a,
                proc_start_ns=p_b,
                proc_end_ns=p_a,
                rusage_before=ru_b,
                rusage_after=ru_a,
                worker_pids=pids,
                output_hash=digest,
                extra={
                    "matches_p1_hash": digest == base_hash,
                    "rows": rows,
                    "cols": cols,
                    "steps": steps,
                },
            )
            append_jsonl(log_file, rec)

            print(
                f"[task2] p={p} trial={trial} Tp={tp:.3f}s "
                f"S(p)={rec['speedup']:.3f} E(p)={rec['efficiency']:.3f} "
                f"e(p)={rec['karp_flatt_e']:.4f} match={digest == base_hash} sha256={digest[:12]}"
            )

    return rows, cols, steps, base_hash


# =============================================================================
# Task 3: Zero-Copy SharedMemory & Barrier 2D Stencil Simulation
# =============================================================================

def _shm_worker_entry(
    worker_idx: int,
    shm_a_name: str,
    shm_b_name: str,
    rows: int,
    cols: int,
    steps: int,
    workers: int,
    barrier: Any,
    pid_queue: Any,
) -> None:
    shm_a = shared_memory.SharedMemory(name=shm_a_name, create=False)
    shm_b = shared_memory.SharedMemory(name=shm_b_name, create=False)
    pid_queue.put(os.getpid())

    buf_a = shm_a.buf
    buf_b = shm_b.buf
    assert buf_a is not None and buf_b is not None

    base_h = rows // workers
    rem = rows % workers
    r_start = worker_idx * base_h + min(worker_idx, rem)
    r_end = r_start + base_h + (1 if worker_idx < rem else 0)

    try:
        for step in range(steps):
            if step % 2 == 0:
                src, dst = buf_a, buf_b
            else:
                src, dst = buf_b, buf_a

            for r in range(r_start, r_end):
                row_off = r * cols
                if r == 0 or r == rows - 1:
                    for c in range(cols):
                        dst[row_off + c] = src[row_off + c]
                    continue

                up_off = (r - 1) * cols
                dn_off = (r + 1) * cols
                dst[row_off] = src[row_off]
                for c in range(1, cols - 1):
                    s = (
                        src[up_off + c]
                        + src[dn_off + c]
                        + src[row_off + c - 1]
                        + src[row_off + c + 1]
                    )
                    dst[row_off + c] = s >> 2
                dst[row_off + cols - 1] = src[row_off + cols - 1]

            barrier.wait()
    finally:
        buf_a.release()
        buf_b.release()
        shm_a.close()
        shm_b.close()


def simulate_stencil_shm(
    grid: bytearray,
    rows: int,
    cols: int,
    steps: int,
    workers: int,
    worker_pids_out: set[int],
) -> bytearray:
    if workers <= 1:
        worker_pids_out.add(os.getpid())
        cur = bytearray(grid)
        nxt = bytearray(grid)
        for _ in range(steps):
            for r in range(1, rows - 1):
                row_off = r * cols
                up_off = (r - 1) * cols
                dn_off = (r + 1) * cols
                nxt[row_off] = cur[row_off]
                for c in range(1, cols - 1):
                    s = (
                        cur[up_off + c]
                        + cur[dn_off + c]
                        + cur[row_off + c - 1]
                        + cur[row_off + c + 1]
                    )
                    nxt[row_off + c] = s >> 2
                nxt[row_off + cols - 1] = cur[row_off + cols - 1]
            cur, nxt = nxt, cur
        return cur

    nbytes = len(grid)
    ctx = mp.get_context("spawn")
    shm_a = shared_memory.SharedMemory(create=True, size=nbytes)
    shm_b = shared_memory.SharedMemory(create=True, size=nbytes)
    barrier = ctx.Barrier(workers)
    pid_queue = ctx.Queue()

    try:
        assert shm_a.buf is not None and shm_b.buf is not None
        shm_a.buf[:nbytes] = grid
        shm_b.buf[:nbytes] = grid

        procs = [
            ctx.Process(
                target=_shm_worker_entry,
                args=(w, shm_a.name, shm_b.name, rows, cols, steps, workers, barrier, pid_queue),
            )
            for w in range(workers)
        ]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join()
            if proc.exitcode != 0:
                raise RuntimeError(f"Worker exited with status {proc.exitcode}")

        while not pid_queue.empty():
            worker_pids_out.add(pid_queue.get_nowait())

        final_buf = shm_b.buf if (steps % 2 == 1) else shm_a.buf
        assert final_buf is not None
        return bytearray(final_buf[:nbytes])
    finally:
        if shm_a.buf is not None:
            shm_a.buf.release()
        if shm_b.buf is not None:
            shm_b.buf.release()
        shm_a.close()
        shm_b.close()
        try:
            shm_a.unlink()
        except FileNotFoundError:
            pass
        try:
            shm_b.unlink()
        except FileNotFoundError:
            pass


def load_task2_hashes(task2_log: Path) -> dict[tuple[int, int, int], str]:
    hashes: dict[tuple[int, int, int], str] = {}
    if not task2_log.exists():
        return hashes
    with task2_log.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("p") == 1 and "rows" in row and "cols" in row and "steps" in row:
                key = (int(row["rows"]), int(row["cols"]), int(row["steps"]))
                hashes[key] = str(row["output_sha256"])
    return hashes


def run_task3(
    smoke_test: bool = False,
    rows: int = 0,
    cols: int = 256,
    steps: int = 500,
    log_file: Path = Path("logs/task3.jsonl"),
    task2_log: Path = Path("logs/task2.jsonl"),
) -> None:
    seed = get_host_seed()
    t2_hashes = load_task2_hashes(task2_log)

    if smoke_test:
        rows, cols, steps, trials = 64, 64, 20, 1
    else:
        trials = 3
        if rows <= 0:
            if t2_hashes:
                rows, cols, steps = next(reversed(t2_hashes.keys()))
            else:
                rows = 256

    expected_t2_hash = t2_hashes.get((rows, cols, steps))
    t1 = 1.0
    base_hash = ""

    for p in (1, 2, 4, 8):
        for trial in range(1, trials + 1):
            grid = init_grid(rows, cols, seed)
            pids: set[int] = set()
            ru_b = resource.getrusage(resource.RUSAGE_SELF)
            p_b = time.process_time_ns()
            w_b = time.perf_counter_ns()
            out = simulate_stencil_shm(grid, rows, cols, steps, p, pids)
            w_a = time.perf_counter_ns()
            p_a = time.process_time_ns()
            ru_a = resource.getrusage(resource.RUSAGE_SELF)
            tp = (w_a - w_b) / 1e9
            digest = hash_grid(out)

            if p == 1 and trial == 1:
                t1 = tp
                base_hash = digest

            parity_with_t2 = (digest == expected_t2_hash) if expected_t2_hash else None
            rec = capture_telemetry(
                task="task3_shm",
                mode="shm_double_buffer_barrier",
                p=p,
                trial=trial,
                t1=t1,
                tp=tp,
                wall_start_ns=w_b,
                wall_end_ns=w_a,
                proc_start_ns=p_b,
                proc_end_ns=p_a,
                rusage_before=ru_b,
                rusage_after=ru_a,
                worker_pids=pids,
                output_hash=digest,
                extra={
                    "matches_p1_hash": digest == base_hash,
                    "matches_task2_hash": parity_with_t2,
                    "rows": rows,
                    "cols": cols,
                    "steps": steps,
                },
            )
            append_jsonl(log_file, rec)

            print(
                f"[task3] p={p} trial={trial} Tp={tp:.3f}s "
                f"S(p)={rec['speedup']:.3f} E(p)={rec['efficiency']:.3f} "
                f"e(p)={rec['karp_flatt_e']:.4f} t2_parity={parity_with_t2} sha256={digest[:12]}"
            )


# =============================================================================
# Task 4: Skewed Mandelbrot Workload & Chunk Granularity Sweep
# =============================================================================

def _mandelbrot_row_item(
    args: tuple[int, int, int, float, float, float, float, int]
) -> tuple[int, int, bytes]:
    _, row_idx, width, x_min, x_max, y_min, y_max, max_iter = args
    dy = (y_max - y_min) / max(1, width - 1)
    dx = (x_max - x_min) / max(1, width - 1)
    cy = y_min + row_idx * dy
    row_bytes = bytearray(width * 2)

    for col in range(width):
        cx = x_min + col * dx
        zx = 0.0
        zy = 0.0
        zx2 = 0.0
        zy2 = 0.0
        it = 0
        while it < max_iter and (zx2 + zy2) <= 4.0:
            zy = 2.0 * zx * zy + cy
            zx = zx2 - zy2 + cx
            zx2 = zx * zx
            zy2 = zy * zy
            it += 1
        row_bytes[2 * col : 2 * col + 2] = it.to_bytes(2, "little")

    return os.getpid(), row_idx, bytes(row_bytes)


def build_mandelbrot_tasks(
    m_rows: int,
    width: int,
    max_iter: int,
    seed: int,
) -> list[tuple[int, int, int, float, float, float, float, int]]:
    jitter = ((seed % 1000) - 500) * 1e-6
    x_min = -0.78 + jitter
    x_max = -0.71 + jitter
    y_min = 0.08 + jitter
    y_max = 0.15 + jitter
    return [
        (0, r, width, x_min, x_max, y_min, y_max, max_iter)
        for r in range(m_rows)
    ]


def run_mandelbrot(
    tasks: list[tuple[int, int, int, float, float, float, float, int]],
    workers: int,
    chunksize: int,
    worker_pids_out: set[int],
) -> str:
    if workers <= 1:
        worker_pids_out.add(os.getpid())
        ordered = sorted((_mandelbrot_row_item(t)[1], _mandelbrot_row_item(t)[2]) for t in tasks)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            raw = list(pool.map(_mandelbrot_row_item, tasks, chunksize=max(1, chunksize)))
        ordered = []
        for pid, r_idx, b in raw:
            worker_pids_out.add(pid)
            ordered.append((r_idx, b))
        ordered.sort(key=lambda item: item[0])

    hasher = hashlib.sha256()
    for _, row_b in ordered:
        hasher.update(row_b)
    return hasher.hexdigest()


def calibrate_task4_m_rows(
    seed: int,
    width: int,
    max_iter: int,
    target_s: float = 240.0,
    log_path: Path | None = None,
) -> tuple[int, float, str]:
    m_rows = 128
    while True:
        tasks = build_mandelbrot_tasks(m_rows, width, max_iter, seed)
        pids: set[int] = set()
        ru_b = resource.getrusage(resource.RUSAGE_SELF)
        p_b = time.process_time_ns()
        w_b = time.perf_counter_ns()
        digest = run_mandelbrot(tasks, 1, 1, pids)
        w_a = time.perf_counter_ns()
        p_a = time.process_time_ns()
        ru_a = resource.getrusage(resource.RUSAGE_SELF)
        elapsed = (w_a - w_b) / 1e9

        print(
            f"[task4 calibrate] M={m_rows}, max_iter={max_iter} "
            f"-> {elapsed:.2f}s (target ~{target_s:.0f}s)"
        )
        if log_path is not None:
            rec = capture_telemetry(
                task="task4_granularity",
                mode="calibration",
                p=1,
                trial=0,
                t1=elapsed,
                tp=elapsed,
                wall_start_ns=w_b,
                wall_end_ns=w_a,
                proc_start_ns=p_b,
                proc_end_ns=p_a,
                rusage_before=ru_b,
                rusage_after=ru_a,
                worker_pids=pids,
                output_hash=digest,
                extra={"chunksize": 1, "m_tasks": m_rows, "max_iter": max_iter},
            )
            append_jsonl(log_path, rec)

        if 0.85 * target_s <= elapsed <= 1.15 * target_s:
            return m_rows, elapsed, digest

        ratio = max(1.2, min(4.0, target_s / max(elapsed, 0.005)))
        m_rows = max(m_rows + 16, int(round(m_rows * ratio)))


def run_task4(
    smoke_test: bool = False,
    m_rows: int = 0,
    width: int = 512,
    max_iter: int = 4000,
    log_file: Path = Path("logs/task4.jsonl"),
) -> None:
    seed = get_host_seed()

    if smoke_test:
        m_rows, width, max_iter, trials = 32, 96, 400, 1
        tasks = build_mandelbrot_tasks(m_rows, width, max_iter, seed)
        pids: set[int] = set()
        ru_b = resource.getrusage(resource.RUSAGE_SELF)
        p_b = time.process_time_ns()
        w_b = time.perf_counter_ns()
        base_hash = run_mandelbrot(tasks, 1, 1, pids)
        w_a = time.perf_counter_ns()
        p_a = time.process_time_ns()
        ru_a = resource.getrusage(resource.RUSAGE_SELF)
        t1 = (w_a - w_b) / 1e9
        append_jsonl(
            log_file,
            capture_telemetry(
                task="task4_granularity",
                mode="baseline_p1",
                p=1,
                trial=1,
                t1=t1,
                tp=t1,
                wall_start_ns=w_b,
                wall_end_ns=w_a,
                proc_start_ns=p_b,
                proc_end_ns=p_a,
                rusage_before=ru_b,
                rusage_after=ru_a,
                worker_pids=pids,
                output_hash=base_hash,
                extra={
                    "chunksize": 1,
                    "matches_p1_hash": True,
                    "m_tasks": m_rows,
                    "max_iter": max_iter,
                },
            ),
        )
    else:
        trials = 2
        if m_rows > 0:
            tasks = build_mandelbrot_tasks(m_rows, width, max_iter, seed)
            pids = set()
            ru_b = resource.getrusage(resource.RUSAGE_SELF)
            p_b = time.process_time_ns()
            w_b = time.perf_counter_ns()
            base_hash = run_mandelbrot(tasks, 1, 1, pids)
            w_a = time.perf_counter_ns()
            p_a = time.process_time_ns()
            ru_a = resource.getrusage(resource.RUSAGE_SELF)
            t1 = (w_a - w_b) / 1e9
            append_jsonl(
                log_file,
                capture_telemetry(
                    task="task4_granularity",
                    mode="baseline_p1",
                    p=1,
                    trial=1,
                    t1=t1,
                    tp=t1,
                    wall_start_ns=w_b,
                    wall_end_ns=w_a,
                    proc_start_ns=p_b,
                    proc_end_ns=p_a,
                    rusage_before=ru_b,
                    rusage_after=ru_a,
                    worker_pids=pids,
                    output_hash=base_hash,
                    extra={
                        "chunksize": 1,
                        "matches_p1_hash": True,
                        "m_tasks": m_rows,
                        "max_iter": max_iter,
                    },
                ),
            )
        else:
            m_rows, t1, base_hash = calibrate_task4_m_rows(
                seed, width, max_iter, 240.0, log_file
            )
            tasks = build_mandelbrot_tasks(m_rows, width, max_iter, seed)

    for p in (4, 8):
        regimes = [
            ("static_coarse", max(1, m_rows // p)),
            ("medium_chunks", max(1, m_rows // (8 * p))),
            ("dynamic_fine", 1),
        ]
        for regime_name, chunksize in regimes:
            for trial in range(1, trials + 1):
                pids = set()
                ru_b = resource.getrusage(resource.RUSAGE_SELF)
                p_b = time.process_time_ns()
                w_b = time.perf_counter_ns()
                digest = run_mandelbrot(tasks, p, chunksize, pids)
                w_a = time.perf_counter_ns()
                p_a = time.process_time_ns()
                ru_a = resource.getrusage(resource.RUSAGE_SELF)
                tp = (w_a - w_b) / 1e9

                rec = capture_telemetry(
                    task="task4_granularity",
                    mode=regime_name,
                    p=p,
                    trial=trial,
                    t1=t1,
                    tp=tp,
                    wall_start_ns=w_b,
                    wall_end_ns=w_a,
                    proc_start_ns=p_b,
                    proc_end_ns=p_a,
                    rusage_before=ru_b,
                    rusage_after=ru_a,
                    worker_pids=pids,
                    output_hash=digest,
                    extra={
                        "chunksize": chunksize,
                        "matches_p1_hash": digest == base_hash,
                        "m_tasks": m_rows,
                        "max_iter": max_iter,
                    },
                )
                append_jsonl(log_file, rec)

                print(
                    f"[task4] p={p} regime={regime_name:<13} chunk={chunksize:<4} "
                    f"trial={trial} Tp={tp:.3f}s S(p)={rec['speedup']:.3f} "
                    f"E(p)={rec['efficiency']:.3f} e(p)={rec['karp_flatt_e']:.4f} "
                    f"match={digest == base_hash}"
                )


# =============================================================================
# Verification & ASCII Summary Table Generator
# =============================================================================

def load_records(log_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for name in ("task1.jsonl", "task2.jsonl", "task3.jsonl", "task4.jsonl"):
        path = log_dir / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{lineno}: {exc}") from exc
                row["_source_file"] = name
                records.append(row)
    return records


def verify_lab(log_dir: Path = Path("logs"), min_runtime_s: float = 7000.0) -> None:
    records = load_records(log_dir)
    if not records:
        print("ERROR: No telemetry records found in logs/.")
        raise SystemExit(1)

    total_wall_s = 0.0
    hash_mismatches: list[str] = []

    for r in records:
        if "wall_start_ns" in r and "wall_end_ns" in r:
            dt = max(0.0, (int(r["wall_end_ns"]) - int(r["wall_start_ns"])) / 1e9)
        else:
            dt = max(0.0, float(r.get("elapsed_s", r.get("tp_s", 0.0))))
        total_wall_s += dt

        task = str(r.get("task", "unknown"))
        p = int(r.get("p", 1))
        if r.get("matches_p1_hash") is False:
            hash_mismatches.append(f"{r['_source_file']} task={task} p={p} trial={r.get('trial')}")
        if r.get("matches_task2_hash") is False:
            hash_mismatches.append(
                f"{r['_source_file']} (Task2 parity) task={task} p={p} trial={r.get('trial')}"
            )

    print("=" * 96)
    print("KARP-FLATT EMPIRICAL SCALABILITY SUMMARY")
    print("=" * 96)
    header = (
        f"{'Task':<18} {'Mode':<24} {'p':>2} {'Trial':>5} "
        f"{'T1(s)':>9} {'Tp(s)':>9} {'S(p)':>7} {'E(p)':>7} {'e(p)':>8} {'HashOK':>6}"
    )
    print(header)
    print("-" * 96)

    for r in records:
        task = str(r.get("task", ""))
        mode = str(r.get("mode", ""))
        p = int(r.get("p", 1))
        trial = int(r.get("trial", 0))
        t1 = float(r.get("t1_s", 0.0))
        tp = float(r.get("tp_s", r.get("elapsed_s", 0.0)))
        sp = float(r.get("speedup", 0.0))
        ep = float(r.get("efficiency", 0.0))
        kfe = float(r.get("karp_flatt_e", 0.0))
        ok = not (r.get("matches_p1_hash") is False or r.get("matches_task2_hash") is False)

        print(
            f"{task:<18} {mode:<24} {p:>2} {trial:>5} "
            f"{t1:>9.3f} {tp:>9.3f} {sp:>7.3f} {ep:>7.3f} {kfe:>8.4f} {str(ok):>6}"
        )

    print("-" * 96)
    print(f"Total recorded wall-clock time : {total_wall_s:.2f}s ({total_wall_s / 60.0:.2f} min)")
    print(f"Required minimum wall-clock    : {min_runtime_s:.2f}s ({min_runtime_s / 60.0:.2f} min)")
    print(f"Hash mismatches detected       : {len(hash_mismatches)}")
    for m in hash_mismatches:
        print(f"  - MISMATCH: {m}")

    runtime_ok = total_wall_s >= min_runtime_s
    hashes_ok = len(hash_mismatches) == 0
    print(f"Runtime audit status           : {'PASS' if runtime_ok else 'FAIL (below threshold)'}")
    print(f"Output hash audit status       : {'PASS' if hashes_ok else 'FAIL'}")
    print("=" * 96)


# =============================================================================
# CLI Entry Point
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Karp-Flatt Lab Benchmark Suite")
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("task1", help="Run Task 1 (Calibration + GIL vs Process)")
    p1.add_argument("--smoke-test", action="store_true")
    p1.add_argument("--n-override", type=int, default=0)
    p1.add_argument("--base-exp", type=int, default=65537)
    p1.add_argument("--sieve-limit", type=int, default=25000)
    p1.add_argument("--log-file", type=Path, default=Path("logs/task1.jsonl"))

    p2 = sub.add_parser("task2", help="Run Task 2 (2D Stencil IPC)")
    p2.add_argument("--smoke-test", action="store_true")
    p2.add_argument("--rows", type=int, default=0)
    p2.add_argument("--cols", type=int, default=256)
    p2.add_argument("--steps", type=int, default=500)
    p2.add_argument("--log-file", type=Path, default=Path("logs/task2.jsonl"))

    p3 = sub.add_parser("task3", help="Run Task 3 (Zero-Copy SharedMemory Stencil)")
    p3.add_argument("--smoke-test", action="store_true")
    p3.add_argument("--rows", type=int, default=0)
    p3.add_argument("--cols", type=int, default=256)
    p3.add_argument("--steps", type=int, default=500)
    p3.add_argument("--log-file", type=Path, default=Path("logs/task3.jsonl"))
    p3.add_argument("--task2-log", type=Path, default=Path("logs/task2.jsonl"))

    p4 = sub.add_parser("task4", help="Run Task 4 (Skewed Mandelbrot Granularity)")
    p4.add_argument("--smoke-test", action="store_true")
    p4.add_argument("--m-rows", type=int, default=0)
    p4.add_argument("--width", type=int, default=512)
    p4.add_argument("--max-iter", type=int, default=4000)
    p4.add_argument("--log-file", type=Path, default=Path("logs/task4.jsonl"))

    pv = sub.add_parser("verify", help="Verify JSONL logs and print ASCII summary table")
    pv.add_argument("--log-dir", type=Path, default=Path("logs"))
    pv.add_argument("--min-runtime-s", type=float, default=7000.0)

    pa = sub.add_parser("all", help="Run Tasks 1-4 sequentially and verify")
    pa.add_argument("--smoke-test", action="store_true")

    args = parser.parse_args()

    if args.command == "task1":
        run_task1(
            smoke_test=args.smoke_test,
            n_override=args.n_override,
            base_exp=args.base_exp,
            sieve_limit=args.sieve_limit,
            log_file=args.log_file,
        )
    elif args.command == "task2":
        run_task2(
            smoke_test=args.smoke_test,
            rows=args.rows,
            cols=args.cols,
            steps=args.steps,
            log_file=args.log_file,
        )
    elif args.command == "task3":
        run_task3(
            smoke_test=args.smoke_test,
            rows=args.rows,
            cols=args.cols,
            steps=args.steps,
            log_file=args.log_file,
            task2_log=args.task2_log,
        )
    elif args.command == "task4":
        run_task4(
            smoke_test=args.smoke_test,
            m_rows=args.m_rows,
            width=args.width,
            max_iter=args.max_iter,
            log_file=args.log_file,
        )
    elif args.command == "verify":
        verify_lab(log_dir=args.log_dir, min_runtime_s=args.min_runtime_s)
    elif args.command == "all":
        run_task1(smoke_test=args.smoke_test)
        rows, cols, steps, _ = run_task2(smoke_test=args.smoke_test)
        run_task3(smoke_test=args.smoke_test, rows=rows, cols=cols, steps=steps)
        run_task4(smoke_test=args.smoke_test)
        verify_lab(min_runtime_s=0.0 if args.smoke_test else 7000.0)


if __name__ == "__main__":
    main()
