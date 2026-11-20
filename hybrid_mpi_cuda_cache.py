import os
import sys
import json
import math
import re
import time
import hashlib
import platform
import subprocess
import numpy as np
from mpi4py import MPI
from numba import cuda, njit, float64, uint64

TILE_DIM = 16
SHARED_DIM = TILE_DIM + 2  # 18x18 shared tile
GLOBAL_NX = 512
GLOBAL_NY = 512
STENCIL_STEPS = 300
SHM_ITERS = 40_000_000
LAMBDA_DAMP = 0.15

NY = GLOBAL_NY // 2
NX = GLOBAL_NX // 2
PAD_Y = NY + 2
PAD_X = NX + 2
HALO_LEN = 2 * NX + 2 * NY
OFF_UP, OFF_DOWN, OFF_LEFT, OFF_RIGHT = 0, NX, 2 * NX, 2 * NX + NY
TAG_DOWN, TAG_UP, TAG_RIGHT, TAG_LEFT = 0, 1, 2, 3


def get_gpu_uuid() -> str:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], encoding="utf-8")
    return out.strip().splitlines()[0].strip()


def detect_cpu_line_size() -> int:
    path = "/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    return 64


# ==============================================================================
# TASK 1: Hybrid MPI Cartesian grid + node-local MPI-3 shared-memory window
# ==============================================================================
def init_hybrid_context(github_user: str) -> dict:
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    if size != 4:
        raise RuntimeError(f"Requires exactly 4 MPI ranks (2x2 grid), got {size}.")

    cuda.select_device(0)
    gpu_uuid = comm.bcast(get_gpu_uuid() if comm.Get_rank() == 0 else None, root=0)
    cpu_sig = f"{platform.machine()}::{os.cpu_count()}"
    line_bytes = detect_cpu_line_size()
    digest = hashlib.sha256(
        f"{github_user.strip()}::{gpu_uuid}::{cpu_sig}::{line_bytes}".encode("utf8")).hexdigest()
    seed = int(digest[:16], 16)

    cart = comm.Create_cart(dims=[2, 2], periods=[False, False], reorder=False)
    row, col = cart.Get_coords(cart.Get_rank())
    up, down = cart.Shift(0, 1)
    left, right = cart.Shift(1, 1)

    node_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    if node_comm.Get_size() != 4:
        raise RuntimeError("All 4 ranks must share one node.")
    # 64 uint64 slots + 64 B slack so the used view can start on a 64-byte boundary
    nbytes = (64 + 8) * 8 if node_comm.Get_rank() == 0 else 0
    win = MPI.Win.Allocate_shared(nbytes, 8, comm=node_comm)
    buf, _ = win.Shared_query(0)
    arr = np.frombuffer(buf, dtype=np.uint64)
    addr = arr.__array_interface__["data"][0]
    off = ((-addr) % 64) // 8
    shm_view = arr[off:off + 64]
    assert (shm_view.__array_interface__["data"][0] % 64) == 0
    node_comm.Barrier()

    return {
        "comm": comm, "cart": cart, "node_comm": node_comm, "win": win,
        "shm_view": shm_view, "shm_base_addr": int(shm_view.__array_interface__["data"][0]),
        "rank": cart.Get_rank(), "size": size, "row": row, "col": col,
        "up": up, "down": down, "left": left, "right": right,
        "gpu_uuid": gpu_uuid, "cpu_sig": cpu_sig, "cpu_line_bytes": line_bytes,
        "seed": seed, "github_user": github_user.strip(),
    }


# ==============================================================================
# TASK 2: Rank-local fields
# ==============================================================================
def initialize_fields(ctx):
    dx = 1.0 / (GLOBAL_NX + 1)
    dy = 1.0 / (GLOBAL_NY + 1)
    gi = ctx["row"] * NY + np.arange(PAD_Y)
    gj = ctx["col"] * NX + np.arange(PAD_X)
    y = (gi * dy)[:, None] * np.ones((1, PAD_X))
    x = np.ones((PAD_Y, 1)) * (gj * dx)[None, :]

    kappa = 0.16 + 0.08 * np.sin(2 * np.pi * x) * np.cos(2 * np.pi * y)

    rng = np.random.default_rng(ctx["seed"])
    n = 3
    cx, cy = rng.uniform(0.2, 0.8, n), rng.uniform(0.2, 0.8, n)
    amp, sig = rng.uniform(0.5, 1.0, n), rng.uniform(0.05, 0.10, n)
    u = np.zeros((PAD_Y, PAD_X))
    for k in range(n):
        u += amp[k] * np.exp(-((x - cx[k]) ** 2 + (y - cy[k]) ** 2) / (2 * sig[k] ** 2))
    S = 1.0e-3 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * 0.03 ** 2))

    if ctx["up"] == MPI.PROC_NULL:
        u[0, :] = 0.0
    if ctx["down"] == MPI.PROC_NULL:
        u[PAD_Y - 1, :] = 0.0
    if ctx["left"] == MPI.PROC_NULL:
        u[:, 0] = 0.0
    if ctx["right"] == MPI.PROC_NULL:
        u[:, PAD_X - 1] = 0.0
    return u, kappa, S, dx, dy


# ==============================================================================
# TASK 2/3: Halo pack/unpack kernels, tiled stencil, dual-stream pipeline
# ==============================================================================
@cuda.jit
def pack_halos_kernel(u, send, ny, nx):
    k = cuda.grid(1)
    if k < nx:
        send[k] = u[1, k + 1]                       # top owned row -> up neighbour
    elif k < 2 * nx:
        send[k] = u[ny, k - nx + 1]                 # bottom owned row -> down neighbour
    elif k < 2 * nx + ny:
        send[k] = u[k - 2 * nx + 1, 1]              # left owned column -> left neighbour
    elif k < 2 * nx + 2 * ny:
        send[k] = u[k - 2 * nx - ny + 1, nx]        # right owned column -> right neighbour


@cuda.jit
def unpack_halos_kernel(u, recv, ny, nx):
    k = cuda.grid(1)
    if k < nx:
        u[0, k + 1] = recv[k]                       # from up neighbour -> ghost row 0
    elif k < 2 * nx:
        u[ny + 1, k - nx + 1] = recv[k]             # from down neighbour -> ghost row ny+1
    elif k < 2 * nx + ny:
        u[k - 2 * nx + 1, 0] = recv[k]              # from left neighbour -> ghost col 0
    elif k < 2 * nx + 2 * ny:
        u[k - 2 * nx - ny + 1, nx + 1] = recv[k]    # from right neighbour -> ghost col nx+1


def exchange_halos_async(ctx, st, d_u, stream_b):
    """Stage A (pack + async D2H) and the posting half of Stage B (Irecv/Isend).
    Returns the list of outstanding requests."""
    blocks = (HALO_LEN + 127) // 128
    pack_halos_kernel[blocks, 128, stream_b](d_u, st["d_send"], NY, NX)
    st["d_send"].copy_to_host(st["h_send"], stream=stream_b)
    stream_b.synchronize()                           # host send buffers now valid

    cart, hs, hr = ctx["cart"], st["h_send"], st["h_recv"]
    reqs = [
        cart.Irecv(hr[OFF_UP:OFF_UP + NX], source=ctx["up"], tag=TAG_DOWN),
        cart.Irecv(hr[OFF_DOWN:OFF_DOWN + NX], source=ctx["down"], tag=TAG_UP),
        cart.Irecv(hr[OFF_LEFT:OFF_LEFT + NY], source=ctx["left"], tag=TAG_RIGHT),
        cart.Irecv(hr[OFF_RIGHT:OFF_RIGHT + NY], source=ctx["right"], tag=TAG_LEFT),
        cart.Isend(hs[OFF_UP:OFF_UP + NX], dest=ctx["up"], tag=TAG_UP),
        cart.Isend(hs[OFF_DOWN:OFF_DOWN + NX], dest=ctx["down"], tag=TAG_DOWN),
        cart.Isend(hs[OFF_LEFT:OFF_LEFT + NY], dest=ctx["left"], tag=TAG_LEFT),
        cart.Isend(hs[OFF_RIGHT:OFF_RIGHT + NY], dest=ctx["right"], tag=TAG_RIGHT),
    ]
    return reqs


def finish_halos(st, d_u, reqs, stream_b):
    """Waitall, async H2D, unpack into ghost cells (all on stream_b)."""
    MPI.Request.Waitall(reqs)
    st["d_recv"].copy_to_device(st["h_recv"], stream=stream_b)
    blocks = (HALO_LEN + 127) // 128
    unpack_halos_kernel[blocks, 128, stream_b](d_u, st["d_recv"], NY, NX)


# ==============================================================================
# TASK 4: 2D shared-memory tiled stencil + dual-stream orchestrator
# ==============================================================================
@cuda.jit
def tiled_stencil_kernel(u, u_new, kappa, src, r_start, r_end, c_start, c_end,
                         dt, idy2, idx2, lam):
    """Updates cells i in [r_start, r_end], j in [c_start, c_end] (inclusive)."""
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    j = c_start + cuda.blockIdx.x * TILE_DIM + tx
    i = r_start + cuda.blockIdx.y * TILE_DIM + ty

    smem = cuda.shared.array((SHARED_DIM, SHARED_DIM), float64)
    active = (i <= r_end) and (j <= c_end)

    if active:
        smem[ty + 1, tx + 1] = u[i, j]                 # centre
        if ty == 0:
            smem[0, tx + 1] = u[i - 1, j]              # top apron
        if ty == TILE_DIM - 1 or i == r_end:
            smem[ty + 2, tx + 1] = u[i + 1, j]         # bottom apron
        if tx == 0:
            smem[ty + 1, 0] = u[i, j - 1]              # left apron
        if tx == TILE_DIM - 1 or j == c_end:
            smem[ty + 1, tx + 2] = u[i, j + 1]         # right apron

    cuda.syncthreads()

    if active:
        c = smem[ty + 1, tx + 1]
        n = smem[ty, tx + 1]
        s = smem[ty + 2, tx + 1]
        w = smem[ty + 1, tx]
        e = smem[ty + 1, tx + 2]
        kc = kappa[i, j]
        k_n = 0.5 * (kappa[i - 1, j] + kc)
        k_s = 0.5 * (kappa[i + 1, j] + kc)
        k_w = 0.5 * (kappa[i, j - 1] + kc)
        k_e = 0.5 * (kappa[i, j + 1] + kc)
        diff = (k_s * (s - c) - k_n * (c - n)) * idy2 + (k_e * (e - c) - k_w * (c - w)) * idx2
        u_new[i, j] = c + dt * (diff - lam * c * c * c + src[i, j])


def launch_stencil(st, d_in, d_out, r0, r1, c0, c1, stream):
    blocks = ((c1 - c0 + TILE_DIM) // TILE_DIM, (r1 - r0 + TILE_DIM) // TILE_DIM)
    tiled_stencil_kernel[blocks, (TILE_DIM, TILE_DIM), stream](
        d_in, d_out, st["d_kappa"], st["d_S"], r0, r1, c0, c1,
        st["dt"], st["idy2"], st["idx2"], LAMBDA_DAMP)


def launch_ring(st, d_in, d_out, stream):
    launch_stencil(st, d_in, d_out, 1, 1, 1, NX, stream)            # row 1
    launch_stencil(st, d_in, d_out, NY, NY, 1, NX, stream)          # row ny
    launch_stencil(st, d_in, d_out, 2, NY - 1, 1, 1, stream)        # column 1
    launch_stencil(st, d_in, d_out, 2, NY - 1, NX, NX, stream)      # column nx


def step_overlapped(ctx, st):
    d_u, d_un = st["d_u"], st["d_un"]
    sb, si = st["stream_boundary"], st["stream_interior"]
    reqs = exchange_halos_async(ctx, st, d_u, sb)                    # Stage A + post MPI
    launch_stencil(st, d_u, d_un, 2, NY - 1, 2, NX - 1, si)          # Stage B: deep interior
    finish_halos(st, d_u, reqs, sb)                                  # Stage C: wait/H2D/unpack
    launch_ring(st, d_u, d_un, sb)                                   # boundary ring
    sb.synchronize()
    si.synchronize()


def step_serialized(ctx, st):
    d_u, d_un = st["d_u"], st["d_un"]
    sb = st["stream_boundary"]
    reqs = exchange_halos_async(ctx, st, d_u, sb)
    finish_halos(st, d_u, reqs, sb)
    sb.synchronize()                                                 # comm fully done first
    launch_stencil(st, d_u, d_un, 2, NY - 1, 2, NX - 1, sb)          # then compute
    launch_ring(st, d_u, d_un, sb)
    sb.synchronize()



# ==============================================================================
# TASK 4: Host cache-line false-sharing sweep (MPI-3 shared-memory window)
# ==============================================================================
@njit(nogil=True)
def host_shm_accumulate(shm_view, idx, n, sink):
    """In-place read-modify-write on shm_view[idx]. The extra store into `sink`
    may alias shm_view, so LLVM cannot keep the counter in a register."""
    for it in range(n):
        v = shm_view[idx] + np.uint64(1)
        shm_view[idx] = v
        sink[it & 7] = v


def benchmark_shm_strides(ctx, iters=SHM_ITERS):
    view, node, rank = ctx["shm_view"], ctx["node_comm"], ctx["node_comm"].Get_rank()
    sink = np.zeros(8, dtype=np.uint64)
    host_shm_accumulate(view, rank, 1000, sink)           # JIT warm-up
    results = {}
    for stride in (1, 8, 16):
        if rank == 0:
            view[:] = 0
        node.Barrier()
        t0 = time.perf_counter()
        host_shm_accumulate(view, rank * stride, iters, sink)
        node.Barrier()
        ms = (time.perf_counter() - t0) * 1e3
        results[stride] = allreduce_scalar(ctx["cart"], ms, MPI.MAX)
        node.Barrier()
    return results


def cpu_line_indices(ctx):
    base = ctx["shm_base_addr"]
    return {str(s): [int((base + 8 * (r * s)) // 64) - int(base // 64) for r in range(4)]
            for s in (1, 8, 16)}


def llvm_audit():
    ir = next(iter(host_shm_accumulate.inspect_llvm().values()))
    counts = {"load_i64": len(re.findall(r"\bload i64\b", ir)),
              "store_i64": len(re.findall(r"\bstore i64\b", ir))}
    return counts, all(v > 0 for v in counts.values())


# ==============================================================================
# TASK 5: Verification, audits, manifest
# ==============================================================================
def allreduce_scalar(cart, value, op):
    out = np.zeros(1, dtype=np.float64)
    cart.Allreduce(np.array([value], dtype=np.float64), out, op=op)
    return float(out[0])


def reset_state(st, u0):
    st["d_u"] = cuda.to_device(u0)
    st["d_un"] = cuda.to_device(u0.copy())


def diagnostics(ctx, step, d_old, d_new, dx, dy):
    new = d_new.copy_to_host()
    old = d_old.copy_to_host() if d_old is not None else new
    e_loc = float(new[1:NY + 1, 1:NX + 1].sum()) * dx * dy
    r_loc = float(((new[1:NY + 1, 1:NX + 1] - old[1:NY + 1, 1:NX + 1]) ** 2).sum()) * dx * dy
    e = allreduce_scalar(ctx["cart"], e_loc, MPI.SUM)
    r = math.sqrt(allreduce_scalar(ctx["cart"], r_loc, MPI.SUM))
    return {"step": step, "energy": e, "l2_residual": r}


def run_steps(ctx, st, mode, nsteps, dx, dy, trace=False):
    step_fn = step_overlapped if mode == "overlapped" else step_serialized
    sb = st["stream_boundary"]
    tr = [diagnostics(ctx, 0, None, st["d_u"], dx, dy)] if trace else []
    ev0, ev1 = cuda.event(timing=True), cuda.event(timing=True)
    ctx["cart"].Barrier()
    t0 = MPI.Wtime()
    ev0.record(sb)
    for s in range(1, nsteps + 1):
        step_fn(ctx, st)
        if trace and s % 100 == 0:
            tr.append(diagnostics(ctx, s, st["d_u"], st["d_un"], dx, dy))
        st["d_u"], st["d_un"] = st["d_un"], st["d_u"]
    ev1.record(sb)
    ev1.synchronize()
    ctx["cart"].Barrier()
    wall = allreduce_scalar(ctx["cart"], (MPI.Wtime() - t0) * 1e3, MPI.MAX)
    gpu = allreduce_scalar(ctx["cart"], cuda.event_elapsed_time(ev0, ev1), MPI.MAX)
    final = st["d_u"].copy_to_host()[1:NY + 1, 1:NX + 1].copy()
    return final, wall, gpu, tr


def ptx_audit():
    ptx = next(iter(tiled_stencil_kernel.inspect_asm().values()))
    counts = {"st_shared_f64": len(re.findall(r"st\.shared\.f64", ptx)),
              "ld_shared_f64": len(re.findall(r"ld\.shared\.f64", ptx)),
              "bar_sync": len(re.findall(r"bar\.sync", ptx))}
    return counts, all(v > 0 for v in counts.values())


def main(github_user: str):
    ctx = init_hybrid_context(github_user)
    cart, rank = ctx["cart"], ctx["rank"]
    u0, kappa, S, dx, dy = initialize_fields(ctx)

    kmax = allreduce_scalar(cart, float(kappa.max()), MPI.MAX)
    kmin = allreduce_scalar(cart, float(kappa.min()), MPI.MIN)
    dt_max = dx * dx / (4.0 * kmax)
    dt = 0.9 * dt_max

    st = {
        "dt": dt, "idx2": 1.0 / (dx * dx), "idy2": 1.0 / (dy * dy),
        "d_kappa": cuda.to_device(kappa), "d_S": cuda.to_device(S),
        "stream_boundary": cuda.stream(), "stream_interior": cuda.stream(),
        "h_send": cuda.pinned_array(HALO_LEN, dtype=np.float64),
        "h_recv": cuda.pinned_array(HALO_LEN, dtype=np.float64),
        "d_send": cuda.device_array(HALO_LEN, dtype=np.float64),
        "d_recv": cuda.device_array(HALO_LEN, dtype=np.float64),
    }
    st["h_send"][:] = 0.0
    st["h_recv"][:] = 0.0

    reset_state(st, u0)
    run_steps(ctx, st, "serialized", 2, dx, dy)
    run_steps(ctx, st, "overlapped", 2, dx, dy)

    reset_state(st, u0)
    fin_s, ser_wall, ser_gpu, _ = run_steps(ctx, st, "serialized", STENCIL_STEPS, dx, dy)
    reset_state(st, u0)
    fin_o, ovl_wall, ovl_gpu, trace = run_steps(ctx, st, "overlapped", STENCIL_STEPS, dx, dy, trace=True)
    parity = allreduce_scalar(cart, float(np.max(np.abs(fin_s - fin_o))), MPI.MAX)
    ptx_counts, ptx_ok = ptx_audit()

    shm_ms = benchmark_shm_strides(ctx)
    llvm_counts, llvm_ok = llvm_audit()
    ratio_1_8 = shm_ms[1] / shm_ms[8]
    energies = [t["energy"] for t in trace]
    monotonic = all(b <= a for a, b in zip(energies, energies[1:]))

    if rank == 0:
        print(f"MPI ranks: {ctx['size']} in 2x2 Cartesian grid, node_comm size {ctx['node_comm'].Get_size()}, github={ctx['github_user']}")
        print(f"GPU UUID: {ctx['gpu_uuid']}  CPU sig: {ctx['cpu_sig']}  cpu_count: {os.cpu_count()}  line: {ctx['cpu_line_bytes']} B")
        print(f"INSTANCE_SEED: {ctx['seed']}")
        print(f"kappa in [{kmin:.6f}, {kmax:.6f}]  dx={dx:.10e}  dt={dt:.6e}  dt_max={dt_max:.6e}")
        for t in trace:
            print(f"step {t['step']:4d}  E = {t['energy']:.12e}  L2_residual = {t['l2_residual']:.6e}")
        print(f"gpu_serialized_ms = {ser_gpu:.3f}  gpu_overlapped_ms = {ovl_gpu:.3f}  (wall {ser_wall:.3f} / {ovl_wall:.3f})")
        print(f"parity_max_diff = {parity:.3e}")
        print(f"PTX counts: {ptx_counts}  audit_passed={ptx_ok}")
        print(f"SHM stride ms: 1 -> {shm_ms[1]:.2f}, 8 -> {shm_ms[8]:.2f}, 16 -> {shm_ms[16]:.2f}  (stride1/stride8 = {ratio_1_8:.2f}x)")
        print(f"LLVM IR counts: {llvm_counts}  audit_passed={llvm_ok}")
        manifest = {
            "github_username": ctx["github_user"], "gpu_uuid": ctx["gpu_uuid"],
            "cpu_signature": ctx["cpu_sig"], "cpu_count": os.cpu_count(),
            "cpu_line_bytes": ctx["cpu_line_bytes"], "instance_seed": ctx["seed"],
            "mpi_ranks": ctx["size"], "cart_dims": [2, 2],
            "global_grid": [GLOBAL_NY, GLOBAL_NX], "local_padded_shape": [PAD_Y, PAD_X],
            "stencil_steps": STENCIL_STEPS, "shm_iters": SHM_ITERS,
            "dx": dx, "dt": dt, "dt_max": dt_max, "kappa_max": kmax, "kappa_min": kmin,
            "gpu_serialized_ms": ser_gpu, "gpu_overlapped_ms": ovl_gpu,
            "wall_serialized_ms": ser_wall, "wall_overlapped_ms": ovl_wall,
            "parity_max_diff": parity, "parity_passed": parity < 1e-12,
            "ptx_counts": ptx_counts, "ptx_audit_passed": ptx_ok,
            "shm_stride_ms": {str(k): v for k, v in shm_ms.items()},
            "false_sharing_ratio_stride1_vs_stride8": ratio_1_8,
            "cpu_line_index_by_stride": cpu_line_indices(ctx),
            "llvm_counts": llvm_counts, "llvm_audit_passed": llvm_ok,
            "energy_trace": trace, "energy_monotonic_nonincreasing": monotonic,
        }
        with open("hybrid_lab_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        print("Wrote hybrid_lab_manifest.json")
    if not (parity < 1e-12 and ptx_ok and llvm_ok):
        raise RuntimeError("Parity, PTX audit or LLVM audit failed")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: hybrid_mpi_cuda_cache.py <github_username>")
    main(sys.argv[1])
