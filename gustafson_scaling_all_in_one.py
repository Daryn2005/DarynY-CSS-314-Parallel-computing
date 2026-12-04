#!/usr/bin/env python3
"""
Gustafson Scaling Lab — single-file runner.

This file combines the supplied common_bench.py, task1_mc.py,
task2_membw.py, task3_serial_dom.py, task4_nbody_weak.py, and
verify_gustafson.py into one executable script.

Run:
    python gustafson_scaling_all_in_one.py

It creates/updates the logs/ directory beside this script and runs all
four benchmarks before performing the same verification checks.

NOTE: The original workloads are intentionally long (the verifier requires
at least 5,700 seconds of recorded trial runtime). Keep the computer plugged
in and allow the script to finish. Native Windows is supported with reduced
resource-usage telemetry; Linux/WSL provides fuller telemetry.
"""
import json
from pathlib import Path

import hashlib
import json
import os
try:
    import resource
except ImportError:  # Windows: resource is unavailable
    resource = None
import time
from pathlib import Path

LOG_DIR = Path("logs")


def now_ns() -> int:
    return time.perf_counter_ns()


def ns_to_sec(dt_ns: int) -> float:
    return dt_ns / 1_000_000_000.0


def get_rusage_snapshot() -> dict:
    if resource is None:
        return {
            "self_utime": 0.0, "self_stime": 0.0, "self_maxrss": 0,
            "self_nvcsw": 0, "self_nivcsw": 0,
            "child_utime": 0.0, "child_stime": 0.0, "child_maxrss": 0,
            "child_nvcsw": 0, "child_nivcsw": 0,
        }
    ru = resource.getrusage(resource.RUSAGE_SELF)
    ch = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "self_utime": ru.ru_utime,
        "self_stime": ru.ru_stime,
        "self_maxrss": ru.ru_maxrss,
        "self_nvcsw": ru.ru_nvcsw,
        "self_nivcsw": ru.ru_nivcsw,
        "child_utime": ch.ru_utime,
        "child_stime": ch.ru_stime,
        "child_maxrss": ch.ru_maxrss,
        "child_nvcsw": ch.ru_nvcsw,
        "child_nivcsw": ch.ru_nivcsw,
    }


def sha256_obj(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def gustafson_metrics(t1_sec: float, tp_sec: float, t_serial_sec: float, p: int) -> dict:
    alpha_p = t_serial_sec / tp_sec if tp_sec > 0 else 0.0
    e_weak = t1_sec / tp_sec if tp_sec > 0 else 0.0
    s_scaled = p - alpha_p * (p - 1)
    return {
        "alpha_p": alpha_p,
        "e_weak": e_weak,
        "s_scaled": s_scaled,
    }


def append_jsonl(filename: str, record: dict) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = LOG_DIR / filename
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


# ===================== task1_mc.py =====================

import hashlib
import math
import os
import getpass
import socket
import random
import time
from concurrent.futures import ProcessPoolExecutor


WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 3
TARGET_MIN_SEC = 180.0
TARGET_MAX_SEC = 210.0


def worker_seed(worker_id: int, trial: int) -> int:
    ident = f"{socket.gethostname()}:{getpass.getuser()}:{worker_id}:{trial}"
    digest = hashlib.sha256(ident.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def mc_chunk(args: tuple[int, int, int]) -> tuple[int, float, float, int]:
    samples, worker_id, trial = args
    pid = os.getpid()
    rng = random.Random(worker_seed(worker_id, trial))
    acc = 0.0
    for _ in range(samples):
        u = rng.random()
        v = rng.random()
        # Smooth path-like integrand over [0, 1]^2
        val = math.sin(math.pi * u) * math.cos(0.5 * math.pi * v) + 0.25 * (u * u + v * v)
        acc += val * val
    return pid, acc, acc * 0.5, samples


def run_parallel_mc(total_samples: int, p: int, trial: int):
    t_setup_start = now_ns()
    base_chunk = total_samples // p
    rem = total_samples % p
    chunks = [
        (base_chunk + (1 if wid < rem else 0), wid, trial)
        for wid in range(p)
    ]
    t_setup_end = now_ns()

    t_par_start = now_ns()
    worker_pids = []
    partial_sums = []
    partial_sq = []
    with ProcessPoolExecutor(max_workers=p) as pool:
        for pid, s1, s2, _ in pool.map(mc_chunk, chunks, chunksize=1):
            worker_pids.append(pid)
            partial_sums.append(s1)
            partial_sq.append(s2)
    t_par_end = now_ns()

    t_red_start = now_ns()
    mean_est = sum(partial_sums) / total_samples
    var_est = max(0.0, (sum(partial_sq) / total_samples) - 0.25 * (mean_est ** 2))
    state_digest = sha256_obj({
        "p": p,
        "trial": trial,
        "total_samples": total_samples,
        "mean_est": round(mean_est, 12),
        "var_est": round(var_est, 12),
    })
    t_red_end = now_ns()

    return {
        "worker_pids": worker_pids,
        "t_setup_sec": ns_to_sec(t_setup_end - t_setup_start),
        "t_parallel_sec": ns_to_sec(t_par_end - t_par_start),
        "t_reduce_sec": ns_to_sec(t_red_end - t_red_start),
        "state_hash": state_digest,
        "estimate": mean_est,
    }


def calibrate_mc_n1() -> int:
    # Start with a short probe and extrapolate to ~195s on p=1
    probe_n = 2_000_000
    while True:
        t0 = now_ns()
        run_parallel_mc(probe_n, p=1, trial=-1)
        elapsed = ns_to_sec(now_ns() - t0)
        if elapsed >= 2.0:
            est_n1 = int((195.0 / elapsed) * probe_n)
            break
        probe_n *= 4

    # Refine until within [180s, 210s]
    n1 = max(100_000, est_n1)
    for _ in range(4):
        t0 = now_ns()
        run_parallel_mc(n1, p=1, trial=-2)
        elapsed = ns_to_sec(now_ns() - t0)
        if TARGET_MIN_SEC <= elapsed <= TARGET_MAX_SEC:
            return n1
        ratio = 195.0 / max(elapsed, 1e-6)
        n1 = max(100_000, int(n1 * ratio))
    return n1


def task1_main() -> None:
    parent_pid = os.getpid()
    n1 = calibrate_mc_n1()
    t1_baseline = None

    for p in WORKERS_LIST:
        wp = p * n1
        for trial in range(TRIALS_PER_P):
            ru_before = get_rusage_snapshot()
            t_wall_start = now_ns()
            out = run_parallel_mc(wp, p=p, trial=trial)
            t_wall_end = now_ns()
            ru_after = get_rusage_snapshot()

            t_p = ns_to_sec(t_wall_end - t_wall_start)
            if t1_baseline is None and p == 1:
                t1_baseline = t_p
            base_t1 = t1_baseline if t1_baseline is not None else t_p

            t_serial = out["t_setup_sec"] + out["t_reduce_sec"]
            g_metrics = gustafson_metrics(base_t1, t_p, t_serial, p)

            record = {
                "task": "task1_mc",
                "parent_pid": parent_pid,
                "worker_pids": out["worker_pids"],
                "p": p,
                "trial": trial,
                "n1": n1,
                "work_w": wp,
                "work_ratio": p,
                "t_setup_sec": out["t_setup_sec"],
                "t_parallel_sec": out["t_parallel_sec"],
                "t_reduce_sec": out["t_reduce_sec"],
                "t_p_sec": t_p,
                "t1_ref_sec": base_t1,
                **g_metrics,
                "state_hash": out["state_hash"],
                "rusage_before": ru_before,
                "rusage_after": ru_after,
                "timestamp_ns": t_wall_end,
            }
            append_jsonl("task1.jsonl", record)




# ===================== task2_membw.py =====================

import array
import multiprocessing as mp
import os
import random


WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 2
SWEEPS = 40
TARGET_T1_SEC = 150.0


def sweep_worker(m_elems: int, sweeps: int, seed: int, out_q) -> None:
    pid = os.getpid()
    buf = array.array("Q", ((i * 2654435761 + seed) & 0xFFFFFFFFFFFFFFFF for i in range(m_elems)))
    rng = random.Random(seed)
    mask = m_elems - 1 if (m_elems & (m_elems - 1)) == 0 else 0
    stride = 1315423911

    for s in range(sweeps):
        idx = rng.randrange(m_elems)
        step = (rng.randrange(m_elems) | 1)
        for _ in range(m_elems):
            if mask:
                idx = (idx + step) & mask
            else:
                idx = (idx + step) % m_elems
            val = buf[idx]
            val = ((val ^ (val >> 30)) * 0xBF58476D1CE4E5B9 + s + stride) & 0xFFFFFFFFFFFFFFFF
            buf[idx] = val

    digest = hashlib_buf(buf)
    out_q.put((pid, digest))


def hashlib_buf(buf: array.array) -> str:
    n = len(buf)
    sample = [buf[0], buf[n // 4], buf[n // 2], buf[(3 * n) // 4], buf[-1], n]
    return sha256_obj(sample)


def run_mem_trial(m_elems: int, p: int, trial: int):
    t_setup_start = now_ns()
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=sweep_worker, args=(m_elems, SWEEPS, 1000 * p + trial * 31 + wid, out_q))
        for wid in range(p)
    ]
    t_setup_end = now_ns()

    t_par_start = now_ns()
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()
    t_par_end = now_ns()

    t_red_start = now_ns()
    results = [out_q.get() for _ in range(p)]
    pids = [r[0] for r in results]
    state_hash = sha256_obj([r[1] for r in results])
    t_red_end = now_ns()

    return {
        "worker_pids": pids,
        "t_setup_sec": ns_to_sec(t_setup_end - t_setup_start),
        "t_parallel_sec": ns_to_sec(t_par_end - t_par_start),
        "t_reduce_sec": ns_to_sec(t_red_end - t_red_start),
        "state_hash": state_hash,
    }


def calibrate_m1() -> int:
    probe_m = 1 << 20  # 1,048,576 uint64s = 8 MiB
    while True:
        t0 = now_ns()
        run_mem_trial(probe_m, p=1, trial=-1)
        dt = ns_to_sec(now_ns() - t0)
        if dt >= 1.5:
            scale = TARGET_T1_SEC / dt
            exp = max(20, min(28, int(round(20 + (scale ** 0.5) * 3))))
            return 1 << exp
        probe_m <<= 1


def task2_main() -> None:
    parent_pid = os.getpid()
    m1 = calibrate_m1()
    t1_ref = None

    for p in WORKERS_LIST:
        for trial in range(TRIALS_PER_P):
            ru_before = get_rusage_snapshot()
            t0 = now_ns()
            out = run_mem_trial(m1, p=p, trial=trial)
            t1 = now_ns()
            ru_after = get_rusage_snapshot()

            t_p = ns_to_sec(t1 - t0)
            if t1_ref is None and p == 1:
                t1_ref = t_p
            base_t1 = t1_ref if t1_ref is not None else t_p

            t_serial = out["t_setup_sec"] + out["t_reduce_sec"]
            g_metrics = gustafson_metrics(base_t1, t_p, t_serial, p)

            append_jsonl("task2.jsonl", {
                "task": "task2_membw",
                "parent_pid": parent_pid,
                "worker_pids": out["worker_pids"],
                "p": p,
                "trial": trial,
                "m1_elements": m1,
                "total_elements": p * m1,
                "total_bytes": p * m1 * 8,
                "work_ratio": p,
                "t_setup_sec": out["t_setup_sec"],
                "t_parallel_sec": out["t_parallel_sec"],
                "t_reduce_sec": out["t_reduce_sec"],
                "t_p_sec": t_p,
                "t1_ref_sec": base_t1,
                **g_metrics,
                "state_hash": out["state_hash"],
                "rusage_before": ru_before,
                "rusage_after": ru_after,
                "timestamp_ns": t1,
            })




# ===================== task3_serial_dom.py =====================

import hashlib
import multiprocessing as mp
import os


WORKERS_LIST = [1, 2, 4, 8]
TRIALS_PER_P = 2
TARGET_T1_SEC = 150.0


def worker_filter(k_items: int, wid: int, trial: int, out_q) -> None:
    pid = os.getpid()
    candidates = []
    base = wid * 10_000_019 + trial * 7919
    for i in range(k_items):
        h = hashlib.blake2b(f"{base}:{i}".encode("ascii"), digest_size=12).digest()
        score = int.from_bytes(h[:4], "big")
        if (score & 0x3F) == 0:  # ~1/64 pass rate
            tag = int.from_bytes(h[4:8], "big")
            bucket = score & 0xFF
            candidates.append((bucket, tag, score, wid, i))
    out_q.put((pid, candidates))


def serial_reduce(all_lists: list[list[tuple]]):
    seen = {}
    for lst in all_lists:
        for item in lst:
            key = (item[0], item[1])
            prev = seen.get(key)
            if prev is None or item[2] > prev[2]:
                seen[key] = item

    deduped = list(seen.values())
    by_bucket: dict[int, list[int]] = {}
    for bucket, tag, score, _, _ in deduped:
        by_bucket.setdefault(bucket, []).append(tag ^ score)

    corr_sum = 0
    for vals in by_bucket.values():
        m = len(vals)
        for i in range(m):
            vi = vals[i]
            limit = min(m, i + 64)
            for j in range(i + 1, limit):
                corr_sum = (corr_sum + ((vi * vals[j]) & 0xFFFFFFFF)) & 0x7FFFFFFFFFFFFFFF

    deduped.sort(key=lambda x: (x[0], x[2], x[1], x[3], x[4]))
    digest = sha256_obj({
        "count": len(deduped),
        "corr_sum": corr_sum,
        "head": deduped[:5],
        "tail": deduped[-5:],
    })
    return digest


def run_serial_dom_trial(k1: int, p: int, trial: int):
    t_setup_start = now_ns()
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    procs = [
        ctx.Process(target=worker_filter, args=(k1, wid, trial, out_q))
        for wid in range(p)
    ]
    t_setup_end = now_ns()

    t_par_start = now_ns()
    for pr in procs:
        pr.start()
    worker_payloads = [out_q.get() for _ in range(p)]
    for pr in procs:
        pr.join()
    t_par_end = now_ns()

    t_red_start = now_ns()
    pids = [item[0] for item in worker_payloads]
    lists = [item[1] for item in worker_payloads]
    state_hash = serial_reduce(lists)
    t_red_end = now_ns()

    return {
        "worker_pids": pids,
        "t_setup_sec": ns_to_sec(t_setup_end - t_setup_start),
        "t_parallel_sec": ns_to_sec(t_par_end - t_par_start),
        "t_reduce_sec": ns_to_sec(t_red_end - t_red_start),
        "state_hash": state_hash,
    }


def calibrate_k1() -> int:
    probe_k = 120_000
    while True:
        t0 = now_ns()
        run_serial_dom_trial(probe_k, p=1, trial=-1)
        dt = ns_to_sec(now_ns() - t0)
        if dt >= 1.5:
            return max(10_000, int((TARGET_T1_SEC / dt) * probe_k))
        probe_k *= 2


def task3_main() -> None:
    parent_pid = os.getpid()
    k1 = calibrate_k1()
    t1_ref = None

    for p in WORKERS_LIST:
        for trial in range(TRIALS_PER_P):
            ru_before = get_rusage_snapshot()
            t0 = now_ns()
            out = run_serial_dom_trial(k1, p=p, trial=trial)
            t1 = now_ns()
            ru_after = get_rusage_snapshot()

            t_p = ns_to_sec(t1 - t0)
            if t1_ref is None and p == 1:
                t1_ref = t_p
            base_t1 = t1_ref if t1_ref is not None else t_p

            t_serial = out["t_setup_sec"] + out["t_reduce_sec"]
            g_metrics = gustafson_metrics(base_t1, t_p, t_serial, p)

            append_jsonl("task3.jsonl", {
                "task": "task3_serial_dom",
                "parent_pid": parent_pid,
                "worker_pids": out["worker_pids"],
                "p": p,
                "trial": trial,
                "k1": k1,
                "total_records": p * k1,
                "work_ratio": p,
                "t_setup_sec": out["t_setup_sec"],
                "t_parallel_sec": out["t_parallel_sec"],
                "t_reduce_sec": out["t_reduce_sec"],
                "t_p_sec": t_p,
                "t1_ref_sec": base_t1,
                **g_metrics,
                "state_hash": out["state_hash"],
                "rusage_before": ru_before,
                "rusage_after": ru_after,
                "timestamp_ns": t1,
            })




# ===================== task4_nbody_weak.py =====================

import array
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os


WORKERS_LIST = [1, 2, 4, 8]
TIMESTEPS = 25
DT = 0.01
SOFTENING2 = 1e-4
TARGET_T1_SEC = 160.0


def init_particles(n: int) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
    xs, ys, zs, vxs, vys = [], [], [], [], []
    for i in range(n):
        angle = 2.399963229728653 * i
        r = 0.1 + math.sqrt((i + 0.5) / max(1, n)) * 10.0
        x = r * math.cos(angle)
        y = r * math.sin(angle)
        z = 0.05 * ((i % 17) - 8)
        xs.append(x)
        ys.append(y)
        zs.append(z)
        vxs.append(-0.1 * y)
        vys.append(0.1 * x)
    return xs, ys, zs, vxs, vys


def compute_accelerations_slice(start: int, end: int, xs, ys, zs):
    n = len(xs)
    ax_s = [0.0] * (end - start)
    ay_s = [0.0] * (end - start)
    az_s = [0.0] * (end - start)
    for idx in range(start, end):
        xi = xs[idx]
        yi = ys[idx]
        zi = zs[idx]
        ax = 0.0
        ay = 0.0
        az = 0.0
        for j in range(n):
            if j == idx:
                continue
            dx = xs[j] - xi
            dy = ys[j] - yi
            dz = zs[j] - zi
            d2 = dx * dx + dy * dy + dz * dz + SOFTENING2
            inv_d3 = 1.0 / (d2 * math.sqrt(d2))
            ax += dx * inv_d3
            ay += dy * inv_d3
            az += dz * inv_d3
        ax_s[idx - start] = ax
        ay_s[idx - start] = ay
        az_s[idx - start] = az
    return ax_s, ay_s, az_s


_IPC_STATE = {}


def _ipc_pool_init(state_tuple):
    _IPC_STATE["xs"], _IPC_STATE["ys"], _IPC_STATE["zs"] = state_tuple


def _ipc_worker(bounds: tuple[int, int]):
    start, end = bounds
    ax_s, ay_s, az_s = compute_accelerations_slice(
        start, end, _IPC_STATE["xs"], _IPC_STATE["ys"], _IPC_STATE["zs"]
    )
    return os.getpid(), start, ax_s, ay_s, az_s


def run_ipc_nbody(n: int, p: int):
    t_setup_start = now_ns()
    xs, ys, zs, vxs, vys = init_particles(n)
    ctx = mp.get_context("spawn")
    bounds = []
    step = n // p
    rem = n % p
    cur = 0
    for wid in range(p):
        nxt = cur + step + (1 if wid < rem else 0)
        bounds.append((cur, nxt))
        cur = nxt
    t_setup_end = now_ns()

    t_par_start = now_ns()
    t_red_acc_ns = 0
    pids_seen = set()

    for _ in range(TIMESTEPS):
        with ctx.Pool(processes=p, initializer=_ipc_pool_init, initargs=((xs, ys, zs),)) as pool:
            parts = pool.map(_ipc_worker, bounds)

        r0 = now_ns()
        for pid, start, ax_s, ay_s, az_s in parts:
            pids_seen.add(pid)
            for k in range(len(ax_s)):
                i = start + k
                vxs[i] += ax_s[k] * DT
                vys[i] += ay_s[k] * DT
                xs[i] += vxs[i] * DT
                ys[i] += vys[i] * DT
                zs[i] += az_s[k] * 0.5 * DT * DT
        t_red_acc_ns += now_ns() - r0

    t_par_end = now_ns()
    h0 = now_ns()
    digest = sha256_obj([round(v, 10) for v in (xs[:16] + ys[:16] + zs[:16] + vxs[:16])])
    t_red_acc_ns += now_ns() - h0

    return {
        "worker_pids": sorted(pids_seen),
        "t_setup_sec": ns_to_sec(t_setup_end - t_setup_start),
        "t_parallel_sec": ns_to_sec(t_par_end - t_par_start - t_red_acc_ns),
        "t_reduce_sec": ns_to_sec(t_red_acc_ns),
        "state_hash": digest,
    }


def _shm_worker(wid: int, p: int, n: int, shm_name: str, barrier, res_q):
    pid = os.getpid()
    shm = shared_memory.SharedMemory(name=shm_name)
    buf = memoryview(shm.buf).cast("d")
    xs = buf[0:n]
    ys = buf[n : 2 * n]
    zs = buf[2 * n : 3 * n]
    vxs = buf[3 * n : 4 * n]
    vys = buf[4 * n : 5 * n]
    ax = buf[5 * n : 6 * n]
    ay = buf[6 * n : 7 * n]
    az = buf[7 * n : 8 * n]

    step = n // p
    rem = n % p
    start = wid * step + min(wid, rem)
    end = start + step + (1 if wid < rem else 0)

    for _ in range(TIMESTEPS):
        barrier.wait()
        for idx in range(start, end):
            xi, yi, zi = xs[idx], ys[idx], zs[idx]
            a_x = 0.0
            a_y = 0.0
            a_z = 0.0
            for j in range(n):
                if j == idx:
                    continue
                dx = xs[j] - xi
                dy = ys[j] - yi
                dz = zs[j] - zi
                d2 = dx * dx + dy * dy + dz * dz + SOFTENING2
                inv_d3 = 1.0 / (d2 * math.sqrt(d2))
                a_x += dx * inv_d3
                a_y += dy * inv_d3
                a_z += dz * inv_d3
            ax[idx] = a_x
            ay[idx] = a_y
            az[idx] = a_z
        barrier.wait()
        for idx in range(start, end):
            vxs[idx] += ax[idx] * DT
            vys[idx] += ay[idx] * DT
            xs[idx] += vxs[idx] * DT
            ys[idx] += vys[idx] * DT
            zs[idx] += az[idx] * 0.5 * DT * DT
        barrier.wait()

    if wid == 0:
        sample = [round(v, 10) for v in (list(xs[:16]) + list(ys[:16]) + list(zs[:16]) + list(vxs[:16]))]
        res_q.put((pid, sha256_obj(sample)))
    else:
        res_q.put((pid, None))

    del xs, ys, zs, vxs, vys, ax, ay, az
    buf.release()
    shm.close()


def run_shm_nbody(n: int, p: int):
    t_setup_start = now_ns()
    xs, ys, zs, vxs, vys = init_particles(n)
    total_doubles = 8 * n
    nbytes = total_doubles * 8
    ctx = mp.get_context("spawn")
    shm = shared_memory.SharedMemory(create=True, size=nbytes)
    try:
        arr = array.array("d", xs + ys + zs + vxs + vys + ([0.0] * (3 * n)))
        shm.buf[:nbytes] = arr.tobytes()
        barrier = ctx.Barrier(p)
        res_q = ctx.Queue()
        procs = [
            ctx.Process(target=_shm_worker, args=(wid, p, n, shm.name, barrier, res_q))
            for wid in range(p)
        ]
        t_setup_end = now_ns()

        t_par_start = now_ns()
        for pr in procs:
            pr.start()
        for pr in procs:
            pr.join()
        t_par_end = now_ns()

        t_red_start = now_ns()
        items = [res_q.get() for _ in range(p)]
        pids = sorted(x[0] for x in items)
        digest = next(x[1] for x in items if x[1] is not None)
        t_red_end = now_ns()
    finally:
        shm.close()
        shm.unlink()

    return {
        "worker_pids": pids,
        "t_setup_sec": ns_to_sec(t_setup_end - t_setup_start),
        "t_parallel_sec": ns_to_sec(t_par_end - t_par_start),
        "t_reduce_sec": ns_to_sec(t_red_end - t_red_start),
        "state_hash": digest,
    }


def calibrate_nbody_n1() -> int:
    probe_n = 220
    while True:
        t0 = now_ns()
        run_shm_nbody(probe_n, p=1)
        dt = ns_to_sec(now_ns() - t0)
        if dt >= 1.5:
            return max(50, int(round(probe_n * math.sqrt(TARGET_T1_SEC / dt))))
        probe_n = int(probe_n * 1.5)


def task4_main() -> None:
    parent_pid = os.getpid()
    n1 = calibrate_nbody_n1()
    t1_ref = {"ipc": None, "shm": None}

    for p in WORKERS_LIST:
        n_p = int(round(math.sqrt(p) * n1))
        for mode_name, runner in [("ipc", run_ipc_nbody), ("shm", run_shm_nbody)]:
            ru_before = get_rusage_snapshot()
            t0 = now_ns()
            out = runner(n_p, p=p)
            t1 = now_ns()
            ru_after = get_rusage_snapshot()

            t_p = ns_to_sec(t1 - t0)
            if t1_ref[mode_name] is None and p == 1:
                t1_ref[mode_name] = t_p
            base_t1 = t1_ref[mode_name] if t1_ref[mode_name] is not None else t_p

            t_serial = out["t_setup_sec"] + out["t_reduce_sec"]
            g_metrics = gustafson_metrics(base_t1, t_p, t_serial, p)

            append_jsonl("task4.jsonl", {
                "task": "task4_nbody_weak",
                "mode": mode_name,
                "parent_pid": parent_pid,
                "worker_pids": out["worker_pids"],
                "p": p,
                "n1": n1,
                "n_particles": n_p,
                "work_ratio": p,
                "t_setup_sec": out["t_setup_sec"],
                "t_parallel_sec": out["t_parallel_sec"],
                "t_reduce_sec": out["t_reduce_sec"],
                "t_p_sec": t_p,
                "t1_ref_sec": base_t1,
                **g_metrics,
                "state_hash": out["state_hash"],
                "rusage_before": ru_before,
                "rusage_after": ru_after,
                "timestamp_ns": t1,
            })



# ===================== Combined verifier =====================

MIN_TOTAL_SECONDS = 5700.0
REQUIRED_FILES = ["task1.jsonl", "task2.jsonl", "task3.jsonl", "task4.jsonl"]

def load_records(name: str) -> list[dict]:
    path = LOG_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required log file: {path}")
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} line {line_no}: {exc}") from exc
            for req_key in ("p", "t_p_sec", "alpha_p", "e_weak", "s_scaled", "state_hash"):
                if req_key not in rec:
                    raise KeyError(f"Missing '{req_key}' in {path} line {line_no}")
            records.append(rec)
    if not records:
        raise ValueError(f"Log file {path} is empty")
    return records

def verify_task4_hashes(task4_recs: list[dict]) -> None:
    by_key = {}
    for rec in task4_recs:
        key = (rec["p"], rec["n_particles"], rec["mode"])
        by_key[key] = rec["state_hash"]
    p_vals = sorted({r["p"] for r in task4_recs})
    for p in p_vals:
        n_vals = {r["n_particles"] for r in task4_recs if r["p"] == p}
        for n_p in n_vals:
            h_ipc = by_key.get((p, n_p, "ipc"))
            h_shm = by_key.get((p, n_p, "shm"))
            if h_ipc is None or h_shm is None:
                raise AssertionError(f"Missing IPC or SHM record for p={p}, N={n_p}")
            if h_ipc != h_shm:
                raise AssertionError(
                    f"Hash mismatch for p={p}, N={n_p}: ipc={h_ipc} vs shm={h_shm}"
                )

def verify_all() -> None:
    all_by_task = {fname: load_records(fname) for fname in REQUIRED_FILES}
    verify_task4_hashes(all_by_task["task4.jsonl"])
    total_sec = sum(rec["t_p_sec"] for recs in all_by_task.values() for rec in recs)
    print(f"Total recorded trial runtime: {total_sec:.2f}s ({total_sec / 60.0:.2f} min)")
    if total_sec < MIN_TOTAL_SECONDS:
        raise AssertionError(
            f"Runtime gate failed: {total_sec:.2f}s < {MIN_TOTAL_SECONDS:.2f}s (95 minutes)"
        )
    print("Runtime gate PASSED (>= 5700.0s) and Task 4 IPC/SHM hash check PASSED.\\n")
    header = (
        f"{'Task':<18} | {'Mode':<4} | {'p':>2} | {'W(p)/W1':>8} | "
        f"{'T_p (s)':>9} | {'alpha_p':>8} | {'E_weak(p)':>9} | {'S_scaled(p)':>11}"
    )
    sep = "-" * len(header)
    print(header); print(sep)
    for fname, recs in all_by_task.items():
        task_label = fname.replace(".jsonl", "")
        for r in recs:
            mode = r.get("mode", "-")
            w_ratio = r.get("work_ratio", r["p"])
            print(
                f"{task_label:<18} | {mode:<4} | {r['p']:>2} | {w_ratio:>8} | "
                f"{r['t_p_sec']:>9.2f} | {r['alpha_p']:>8.4f} | "
                f"{r['e_weak']:>9.4f} | {r['s_scaled']:>11.4f}"
            )
        print(sep)

def main() -> None:
    # Start clean so old partial logs cannot be mistaken for this run.
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for filename in REQUIRED_FILES:
        path = LOG_DIR / filename
        if path.exists():
            path.unlink()

    print("Starting Task 1: Monte Carlo")
    task1_main()
    print("Starting Task 2: Memory bandwidth")
    task2_main()
    print("Starting Task 3: Serial-dominant workload")
    task3_main()
    print("Starting Task 4: N-body weak scaling")
    task4_main()
    print("Running final verification")
    verify_all()

if __name__ == "__main__":
    main()
