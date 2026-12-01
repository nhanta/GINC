"""P1 prefetch + P0 chunk-parallel workers (one process per GPU).

Jobs are numpy files on disk; the queue only carries paths/indices so
CUDA workers never pickle large haplotype matrices.
"""
from __future__ import annotations

import os
import traceback
from multiprocessing import get_context
from queue import Empty, Queue
from threading import Thread

import numpy as np
import pandas as pd
import torch

from ginc import GINCModel


def _replace_hap_missing_values(df):
    """Treat hap missing marker '?' as missing (NaN)."""
    return df.replace("?", np.nan)


def hap_frame_to_float32(chunk):
    if chunk is None:
        return None
    if isinstance(chunk, pd.DataFrame):
        chunk = _replace_hap_missing_values(chunk)
        return chunk.to_numpy(dtype=np.float32, copy=True)
    return np.asarray(chunk, dtype=np.float32)


def chip_frame_to_numpy(chip_chunk):
    if chip_chunk is None:
        return None
    if isinstance(chip_chunk, pd.DataFrame):
        return chip_chunk.to_numpy()
    return np.asarray(chip_chunk)


def confidence_to_numpy(impute_confidence):
    if impute_confidence is None:
        return None
    if isinstance(impute_confidence, pd.DataFrame):
        return impute_confidence.to_numpy()
    return np.asarray(impute_confidence)


def chunk_buffer_sites_from_positions(positions, buffer_bp, cap=None) -> int:
    """SNP flanks for ``buffer_bp`` using median map spacing (no new constant)."""
    try:
        import numpy as np
    except ImportError:
        return 0
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    try:
        bp = float(buffer_bp or 0)
    except (TypeError, ValueError):
        return 0
    if pos.size < 2 or bp <= 0:
        return 0
    diffs = np.diff(pos)
    diffs = diffs[diffs > 0]
    if int(diffs.size) == 0:
        return 0
    med = float(np.median(diffs))
    if med <= 0:
        return 0
    n = int(np.ceil(bp / med))
    if cap is not None and str(cap).strip() != "":
        try:
            c = int(float(cap))
        except (TypeError, ValueError):
            c = 0
        if c > 0:
            n = min(n, c)
    return max(0, n)


def resolve_chunk_buffer_sites(
    ginc_params=None, positions=None, cap=None
) -> int:
    """IMPUTE5 ``--buffer-region`` analog in SNP counts.

    Explicit ``GINC_CHUNK_BUFFER_SITES`` / ``chunk_buffer_sites`` wins (0 = off).
    Empty: median spacing from ``positions`` × IMPUTE/smoke bp buffer, capped
    at ``cap`` (usually ``chunk_size``) so load windows stay bounded.
    """
    g = ginc_params or {}
    raw = g.get("chunk_buffer_sites")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_CHUNK_BUFFER_SITES", "")
    if raw is not None and str(raw).strip() != "":
        try:
            return max(0, int(float(raw)))
        except (TypeError, ValueError):
            return 0
    buffer_bp = g.get("smoke_bp_buffer")
    if buffer_bp is None or buffer_bp == "":
        buffer_bp = os.environ.get("GINC_SMOKE_BP_BUFFER", "")
    if buffer_bp is None or str(buffer_bp).strip() == "":
        try:
            from suggest_train_pos_window import resolve_smoke_bp_buffer

            buffer_bp = resolve_smoke_bp_buffer()
        except Exception:
            buffer_bp = 0
    return chunk_buffer_sites_from_positions(positions, buffer_bp, cap=cap)


def chunk_load_window(start, end, n_loci, buffer_sites):
    """Expand ``[start, end)`` by ``buffer_sites``; return load + core slices.

    ``(load_lo, load_hi, core_lo, core_hi)`` with core indices relative to the
    loaded window. Traditional IMPUTE5 keeps a flank around ``--r`` so the HMM
    sees chip outside the exported region.
    """
    b = max(0, int(buffer_sites or 0))
    s = int(start)
    e = int(end)
    n = int(n_loci)
    lo = max(0, s - b)
    hi = min(n, e + b)
    core_lo = s - lo
    core_hi = core_lo + (e - s)
    return lo, hi, core_lo, core_hi


def save_block_arrays(temp_dir, block_idx, input_arr, ref_arr, chip_arr, conf_arr,
                      genetic_map, fixed_pos_mask):
    """Write one block's arrays; return a pickleable job dict (no huge tensors)."""
    prefix = os.path.join(temp_dir, f"job_{block_idx}")
    input_path = prefix + "_input.npy"
    ref_path = prefix + "_ref.npy"
    np.save(input_path, input_arr)
    np.save(ref_path, ref_arr)
    chip_path = None
    if chip_arr is not None:
        chip_path = prefix + "_chip.npy"
        np.save(chip_path, chip_arr, allow_pickle=True)
    conf_path = None
    if conf_arr is not None:
        conf_path = prefix + "_conf.npy"
        np.save(conf_path, conf_arr)
    map_path = prefix + "_map.npy"
    np.save(map_path, np.asarray(genetic_map))
    mask_path = None
    if fixed_pos_mask is not None:
        mask_path = prefix + "_fpm.npy"
        np.save(mask_path, np.asarray(fixed_pos_mask))
    return {
        "block_idx": int(block_idx),
        "input_path": input_path,
        "ref_path": ref_path,
        "chip_path": chip_path,
        "conf_path": conf_path,
        "map_path": map_path,
        "mask_path": mask_path,
    }


def _load_writable(path, allow_pickle=False):
    """Load .npy with copy-on-write mmap when possible (Alliance host RAM).

    ``mmap_mode='c'`` shares pages across workers until a write; Ideal 4×GPU
    workers each doing a full ``np.array(..., copy=True)`` of ref/input
    contributed to Slurm oom_kill at --mem=128G with K≈2048 Prefer-DS.
    Pickled object arrays still need a private copy.
    """
    if allow_pickle:
        arr = np.load(path, allow_pickle=True)
        return np.array(arr, copy=True)
    try:
        return np.load(path, mmap_mode="c")
    except (ValueError, OSError, TypeError):
        arr = np.load(path)
        return np.array(arr, copy=True)


def _load_job_arrays(job):
    input_arr = _load_writable(job["input_path"])
    ref_arr = _load_writable(job["ref_path"])
    chip_arr = None
    if job["chip_path"] is not None:
        chip_arr = _load_writable(job["chip_path"], allow_pickle=True)
    conf_arr = None
    if job["conf_path"] is not None:
        conf_arr = _load_writable(job["conf_path"])
    genetic_map = _load_writable(job["map_path"])
    fixed_pos_mask = None
    if job["mask_path"] is not None:
        fixed_pos_mask = _load_writable(job["mask_path"])
    return input_arr, ref_arr, chip_arr, conf_arr, genetic_map, fixed_pos_mask


def run_saved_block(job, device):
    input_arr, ref_arr, chip_arr, conf_arr, genetic_map, fixed_pos_mask = (
        _load_job_arrays(job)
    )
    ginc_params = dict(job["ginc_params"])
    ginc_params["ld_block"] = tuple(job["ld_block"])
    ginc_params["ld_blocks"] = job["ld_blocks"]
    if job.get("core_block") is not None:
        ginc_params["core_block"] = tuple(job["core_block"])
    if job.get("core_slice") is not None:
        ginc_params["core_slice"] = tuple(job["core_slice"])
    ginc_params["fixed_pos_mask"] = (
        None if fixed_pos_mask is None else np.asarray(fixed_pos_mask)
    )
    model = GINCModel(
        np.asarray(input_arr),
        ginc_params,
        job["system_params"],
        np.asarray(genetic_map),
        np.asarray(ref_arr),
        None if chip_arr is None else np.asarray(chip_arr),
        impute_confidence=None if conf_arr is None else np.asarray(conf_arr),
        device=device,
        clusters=job["clusters"],
        mode=job["mode"],
    )
    result = model.impute()
    if isinstance(result, tuple):
        imputed_block, qc_mask_block = result
    else:
        imputed_block = result
        qc_mask_block = np.zeros_like(imputed_block, dtype=np.float32)
    # Drop block payloads before writing (4×GPU workers under Ideal K).
    del model, input_arr, ref_arr, chip_arr, conf_arr, genetic_map, fixed_pos_mask
    core = job.get("core_slice")
    if core is not None:
        lo, hi = int(core[0]), int(core[1])
        imputed_block = np.asarray(imputed_block)[lo:hi]
        qc_mask_block = np.asarray(qc_mask_block)[lo:hi]
    np.save(job["imputed_path"], imputed_block)
    np.save(job["qc_path"], qc_mask_block)
    return job["block_idx"]


def gpu_worker_loop(gpu_id, job_q, done_q, err_q, n_threads):
    """Spawn entry: one visible device via set_device, no DataParallel."""
    if n_threads is not None and n_threads > 0:
        torch.set_num_threads(int(n_threads))
        os.environ["OMP_NUM_THREADS"] = str(int(n_threads))
    if gpu_id is None:
        device = torch.device("cpu")
    else:
        torch.cuda.set_device(int(gpu_id))
        device = torch.device(f"cuda:{int(gpu_id)}")
        print(f"[chunk-worker] gpu={gpu_id} device={device}")
    while True:
        job = job_q.get()
        if job is None:
            break
        try:
            idx = run_saved_block(job, device)
            done_q.put(idx)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            err_q.put((job.get("block_idx", -1), traceback.format_exc()))
            break


def thread_worker_loop(device, job_q, done_q, err_q):
    while True:
        job = job_q.get()
        if job is None:
            break
        try:
            idx = run_saved_block(job, device)
            done_q.put(idx)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            err_q.put((job.get("block_idx", -1), traceback.format_exc()))
            break


def plan_workers(num_gpus, num_cpus, n_blocks, cuda_ok):
    """Return (n_workers, gpu_ids, use_spawn)."""
    if num_cpus > 0 or not cuda_ok:
        return 1, [None], False
    n_visible = int(torch.cuda.device_count()) if cuda_ok else 0
    want = max(int(num_gpus), 0)
    if want <= 0:
        want = 1 if n_visible > 0 else 0
    n_gpu = min(want, n_visible, max(n_blocks, 1))
    if n_gpu <= 1:
        gpu_ids = [0] if n_visible > 0 else [None]
        return 1, gpu_ids, False
    return n_gpu, list(range(n_gpu)), True


def prefetch_depth(n_workers):
    env = os.environ.get("GINC_PREFETCH_DEPTH", "").strip()
    if env:
        return max(1, int(env))
    return max(2, int(n_workers) + 1)


def start_chunk_workers(n_workers, gpu_ids, use_spawn, device, n_threads):
    """Start consumers. Returns (job_q, done_q, err_q, processes, thread)."""
    if use_spawn:
        ctx = get_context("spawn")
        job_q = ctx.Queue(maxsize=prefetch_depth(n_workers))
        done_q = ctx.Queue()
        err_q = ctx.Queue()
        processes = []
        for gpu_id in gpu_ids:
            p = ctx.Process(
                target=gpu_worker_loop,
                args=(gpu_id, job_q, done_q, err_q, n_threads),
            )
            p.start()
            processes.append(p)
        print(
            f"P0 chunk-parallel: {n_workers} GPU workers {gpu_ids}, "
            f"prefetch_depth={prefetch_depth(n_workers)}, "
            f"OMP_NUM_THREADS={n_threads}"
        )
        return job_q, done_q, err_q, processes, None

    job_q = Queue(maxsize=prefetch_depth(1))
    done_q = Queue()
    err_q = Queue()
    thread = Thread(
        target=thread_worker_loop,
        args=(device, job_q, done_q, err_q),
        daemon=False,
    )
    thread.start()
    print(
        f"P1 prefetch trainer on {device}, "
        f"prefetch_depth={prefetch_depth(1)}"
    )
    return job_q, done_q, err_q, [], thread


def finish_chunk_workers(n_workers, job_q, done_q, err_q, processes, thread, n_blocks):
    for _ in range(n_workers):
        job_q.put(None)
    if thread is not None:
        thread.join()
    for p in processes:
        p.join()
    errors = []
    while True:
        try:
            errors.append(err_q.get_nowait())
        except Empty:
            break
    if errors:
        idx, tb = errors[0]
        raise RuntimeError(f"Chunk worker failed on block {idx}:\n{tb}")
    done = []
    while True:
        try:
            done.append(done_q.get_nowait())
        except Empty:
            break
    if len(done) != n_blocks:
        exits = []
        for i, p in enumerate(processes):
            code = p.exitcode
            exits.append(f"worker{i}_exit={code}")
        hint = ""
        if processes and any(
            p.exitcode not in (0, None) for p in processes
        ):
            hint = (
                " (worker exit≠0 often = CUDA OOM / SIGKILL after large-K "
                "PBWT gather; check dmesg / nvidia-smi and "
                "GINC_PBWT_GATHER_BATCH / GINC_LS_FB_BATCH; "
                "host oom_kill → raise #SBATCH --mem / "
                "GINC_PREFETCH_DEPTH=1 / lower GINC_PBWT_LD_MERGE_K_MAX)"
            )
        extra = f" [{', '.join(exits)}]" if exits else ""
        raise RuntimeError(
            f"Chunk workers finished {len(done)}/{n_blocks} blocks"
            f"{extra}{hint}"
        )
    return done


def threads_per_worker(num_cpus, n_workers):
    import psutil
    physical = psutil.cpu_count(logical=False) or 2
    if num_cpus > 1:
        pool = num_cpus
    else:
        pool = physical
    return max(1, int(pool) // max(int(n_workers), 1))
