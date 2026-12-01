# Necessary packages
import gc
import torch
import argparse
import numpy as np
import pandas as pd
import psutil
import os
import tempfile

from utils import save_large_dataset, LDRepresentativeSelector, \
    genetic_interval_rates_cmpmb, interval_blocks_to_snp_blocks, \
    resolve_ld_block_params
from mlm_pretrain import setdefault_mlm_params
from mlm_finetune import (
    clip_ld_blocks_to_window,
    resolve_genetic_ld_subblocks_on,
)
from chunk_parallel import (
    chip_frame_to_numpy,
    chunk_load_window,
    confidence_to_numpy,
    finish_chunk_workers,
    hap_frame_to_float32,
    plan_workers,
    resolve_chunk_buffer_sites,
    save_block_arrays,
    start_chunk_workers,
    threads_per_worker,
)
from impute_confidence import (
    load_confidence_sidecar,
    load_info_r2_values,
    load_vcf_info_r2_vector,
    load_vcf_suspicion_matrix,
    merge_tool_suspicion,
    suspicion_from_info_r2,
)

def _hap_n_loci(path: str) -> int:
    """Count rows in a space-separated .hap (one locus per line)."""
    n = 0
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for _ in fh:
            n += 1
    return n


def _stream_chunk_size(args_chunk_size: int) -> int:
    """Pandas read_csv chunksize: follow -chunk_size (not a hard-coded 5000)."""
    cs = int(args_chunk_size or 0)
    if cs > 0:
        return cs
    return 5000


def _replace_hap_missing_values(df):
    """Treat hap missing marker '?' as missing (NaN)."""
    return df.replace("?", np.nan)

def set_process_name(name):
    try:
        import ctypes
        libc = ctypes.CDLL('libc.so.6')
        # PR_SET_NAME = 15
        libc.prctl(15, name.encode('utf-8'), 0, 0, 0)
    except Exception:
        pass


def main(args):
    set_process_name("GINC 0.1")
    input_file = args.missing_data
    output_file = args.output_data
    ref_panel = args.ref_panel
    genetic_map_file = args.genetic_map
    chip_path = args.chip_path # Replaced chip_data
    clusters = args.clusters
    impute_vcf = getattr(args, "impute_vcf", None)
    impute_confidence_path = getattr(args, "impute_confidence", None)
    impute_info_r2_path = getattr(args, "impute_info_r2", None)
    impute_tool = getattr(args, "impute_tool", "auto")

    # -----------------------
    # Device Selection & Thread Management
    # -----------------------
    max_cpus = psutil.cpu_count(logical=False) or 2
    if args.num_cpus > 0:
        device = torch.device('cpu')
        # If user specifically provided a number > 1, use it. Otherwise use max.
        n_threads = args.num_cpus if args.num_cpus > 1 else max_cpus
        torch.set_num_threads(n_threads)
        print(f"Mode: CPU (Force via num_cpus={args.num_cpus}). Using {n_threads} threads.")
    elif args.num_gpus > 0 and torch.cuda.is_available():
        device = torch.device('cuda:0')
        # Use all available physical cores for data prep/orchestration
        max_cpus = psutil.cpu_count(logical=False) or 2
        torch.set_num_threads(max_cpus)
        print(f"Mode: GPU ({torch.cuda.get_device_name(0)}). CPU threads set to max ({max_cpus}).")
    else:
        # Auto-detection
        if torch.cuda.is_available():
            device = torch.device('cuda:0')
            max_cpus = psutil.cpu_count(logical=False) or 2
            torch.set_num_threads(max_cpus)
            print(f"Mode: Auto (GPU: {torch.cuda.get_device_name(0)} selected). CPU threads set to max ({max_cpus}).")
        else:
            device = torch.device('cpu')
            auto_cpus = psutil.cpu_count(logical=False) or 2
            torch.set_num_threads(auto_cpus)
            print(f"Mode: Auto (No GPU found). Using {auto_cpus} CPU threads.")
    # -----------------------
    # GINC + system params
    # -----------------------
    ginc_params = {
        'batch_size': args.batch_size,
        'hint_rate': args.hint_rate,
        'alpha': args.alpha,
        'beta': args.beta,
        'iterations': args.iterations,
    }
    if getattr(args, 'qc_tool_confidence_only', False):
        ginc_params['hap_qc_tool_confidence_only'] = True
    # Stamp GINC_MLM_* into the job dict so GPU workers do not depend on env inherit.
    setdefault_mlm_params(ginc_params)

    system_params = {
        'num_cpus': args.num_cpus,
        'num_gpus': args.num_gpus
    }

    # -----------------------
    # Memory tracking
    # -----------------------
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss / 1024 ** 2

    temp_dir = tempfile.mkdtemp()
    chunk_files = []

    # ======================================================
    # 1. Load genetic map & compute LD blocks (ONCE)
    # ======================================================
    aligned_gen_map_file = args.aligned_gen_map
    fixed_pos_mask = None
    map_pos = None
    if aligned_gen_map_file:
        print(f"Loading aligned genetic map: {aligned_gen_map_file}")
        gen_map_full = pd.read_csv(aligned_gen_map_file, sep=r"\s+", low_memory=False)
        required = {"pos", "cM", "is_original"}
        missing = required - set(gen_map_full.columns)
        if missing:
            raise RuntimeError(
                f"Aligned genetic map is missing columns {missing}: "
                f"{aligned_gen_map_file}"
            )
        if "cM_per_Mb" in gen_map_full.columns:
            print(
                "Note: legacy cM_per_Mb column ignored; "
                "interval rates are derived from diff(cM)/diff(pos)."
            )
        map_pos = gen_map_full["pos"].to_numpy()
        genetic_map = gen_map_full["cM"].to_numpy()
        fixed_pos_mask = gen_map_full["is_original"].to_numpy().astype(bool)
        n_loci = len(genetic_map)
        recomb = genetic_interval_rates_cmpmb(map_pos, genetic_map)
        n_total = n_loci
        n_match = int(fixed_pos_mask.sum())
        print(
            f"Aligned map: {n_loci} loci, {len(recomb)} intervals, "
            f"{n_match} original ({100 * n_match / max(1, n_total):.2f}%), "
            f"{n_total - n_match} interpolated."
        )
    else:
        print("Loading genetic map (legacy, pre-filled)...")
        gen_map_full = pd.read_csv(
            genetic_map_file,
            header=None,
            sep=r"\s+",
            low_memory=False
        )
        genetic_map = gen_map_full.iloc[:, 3].to_numpy()
        recomb = gen_map_full.iloc[:, 2].to_numpy()

    ld_knobs = resolve_ld_block_params(ginc_params)
    ld_selector = LDRepresentativeSelector(
        K=clusters,
        threshold=ld_knobs["threshold"],
        min_block_size=ld_knobs["min_block_size"],
        max_block_size=ld_knobs["max_block_size"],
        device="cpu",
    )

    num_loci = len(genetic_map)
    if aligned_gen_map_file:
        if len(recomb) > 0:
            interval_blocks = ld_selector._make_ld_blocks(recomb)
            ld_blocks = interval_blocks_to_snp_blocks(interval_blocks, num_loci)
        else:
            ld_blocks = [(0, num_loci)]
    else:
        ld_blocks = ld_selector._make_ld_blocks(recomb)
    lens = [int(e) - int(s) for s, e in ld_blocks]
    print(
        f"Detected {len(ld_blocks)} LD blocks "
        f"(thr={ld_knobs['threshold']} min={ld_knobs['min_block_size']} "
        f"max={ld_knobs['max_block_size']}; "
        f"len[min={min(lens) if lens else 0}, "
        f"max={max(lens) if lens else 0}, "
        f"med={int(np.median(lens)) if lens else 0}])"
    )
    if lens and max(lens) > int(ld_knobs["max_block_size"]) * 2:
        print(
            "WARNING: LD max block >> max_block_size — Prefer-DS merge_ld "
            "may see near-monolithic windows (check GINC_LD_* / map align)",
            flush=True,
        )
    # Keep genetic-map LD intervals for per-chunk PBWT sub-blocks even when
    # streaming uses fixed chunk_size (Ideal Prefer-DS merge_ld path).
    genetic_ld_blocks = list(ld_blocks)

    if args.chunk_size > 0:
        blocks = [
            (i, min(i + args.chunk_size, num_loci))
            for i in range(0, num_loci, args.chunk_size)
        ]
        print(f"Overriding LD blocks with fixed chunk_size={args.chunk_size}. Generated {len(blocks)} chunks.")
    else:
        blocks = ld_blocks

    impute_confidence_full = None
    info_r2_sus_full = None  # 1-R² for max-merge into sample suspicion
    info_r2_raw_full = None  # raw DR2/R² for per-site α gate
    # Prefer cached sample suspicion sidecar when both VCF and sidecar are set
    # (Ideal emit); still pull raw INFO R² from VCF for the DR2 α gate.
    if impute_confidence_path:
        print(f"Loading imputation confidence sidecar: {impute_confidence_path}")
        impute_confidence_full = load_confidence_sidecar(impute_confidence_path)
        if impute_confidence_full.shape[0] != num_loci:
            raise RuntimeError(
                f"Confidence sidecar rows {impute_confidence_full.shape[0]} != "
                f"input loci {num_loci}"
            )
    elif impute_vcf:
        print(f"Loading imputation confidence from VCF: {impute_vcf}")
        impute_confidence_full, vcf_meta = load_vcf_suspicion_matrix(
            impute_vcf,
            impute_tool=impute_tool,
        )
        print(
            f"  VCF confidence (bcftools): profile={vcf_meta.get('profile', '?')}, "
            f"{vcf_meta['n_var']} variants, {vcf_meta['n_hap']} hap columns, "
            f"sources={vcf_meta.get('sources', [])}, INFO R2/DR2 sites={vcf_meta['n_r2']}"
        )
        if impute_confidence_full.shape[0] != num_loci:
            raise RuntimeError(
                f"VCF variant count {impute_confidence_full.shape[0]} != "
                f"input loci {num_loci}"
            )
        raw = vcf_meta.get("info_r2_raw")
        if raw is not None:
            info_r2_raw_full = np.asarray(raw, dtype=np.float32).reshape(-1)

    if impute_info_r2_path:
        print(f"Loading INFO R2 sidecar (raw): {impute_info_r2_path}")
        info_r2_raw_full = load_info_r2_values(impute_info_r2_path)
        if info_r2_raw_full.shape[0] != num_loci:
            raise RuntimeError(
                f"INFO R2 sidecar rows {info_r2_raw_full.shape[0]} != input loci {num_loci}"
            )
    elif info_r2_raw_full is None and impute_vcf:
        print(f"Loading INFO R2/DR2 vector from VCF: {impute_vcf}")
        info_r2_raw_full = load_vcf_info_r2_vector(
            impute_vcf, impute_tool=impute_tool
        )
        if info_r2_raw_full.shape[0] != num_loci:
            raise RuntimeError(
                f"INFO R2 vector length {info_r2_raw_full.shape[0]} != "
                f"input loci {num_loci}"
            )
    elif info_r2_raw_full is None and impute_confidence_path:
        # Sibling tool VCF next to *.suspicion.hap (Ideal emit cache layout).
        for cand in (
            str(impute_confidence_path).replace(".suspicion.hap", ".vcf.gz"),
            str(impute_confidence_path).replace(".suspicion.hap", ".vcf"),
        ):
            if cand != impute_confidence_path and os.path.isfile(cand):
                print(f"Loading INFO R2/DR2 from sibling VCF: {cand}")
                info_r2_raw_full = load_vcf_info_r2_vector(
                    cand, impute_tool=impute_tool
                )
                if info_r2_raw_full.shape[0] != num_loci:
                    raise RuntimeError(
                        f"INFO R2 vector length {info_r2_raw_full.shape[0]} != "
                        f"input loci {num_loci}"
                    )
                break

    if info_r2_raw_full is not None:
        info_r2_sus_full = suspicion_from_info_r2(info_r2_raw_full)
        # IMPUTE has no INFO R²: all-NaN sus must not max-merge into DS
        # (would poison tool_topk → AF0-only Q; breaks historical +0.57).
        if not np.isfinite(info_r2_sus_full).any():
            info_r2_sus_full = None

    # ======================================================
    # 2. Streaming readers (large window)
    # ======================================================
    # Must match -chunk_size (was hard-coded 5000 → buffer [0,5000) while
    # Ideal load windows use GINC_CHUNK_SIZE / impute flank → deadlock).
    stream_chunk = _stream_chunk_size(int(args.chunk_size or 0))
    print(
        f"Streaming hap readers chunksize={stream_chunk} "
        f"(-chunk_size={int(args.chunk_size or 0)})",
        flush=True,
    )
    if chip_path:
        n_chip = _hap_n_loci(chip_path)
        if n_chip != int(num_loci):
            raise RuntimeError(
                f"chip hap loci {n_chip} != input/map loci {num_loci} "
                f"({chip_path}). Site-align chip to the imputed panel "
                f"(same rows as *.hap); a short typed-only chip makes "
                f"zip(input,ref,chip) stop after one stream chunk."
            )

    input_reader = pd.read_csv(
        input_file,
        header=None,
        sep=" ",
        low_memory=False,
        chunksize=stream_chunk,
    )

    ref_reader = pd.read_csv(
        ref_panel,
        header=None,
        sep=" ",
        low_memory=False,
        chunksize=stream_chunk,
    )

    # Chip reader (optional; length checked above when present)
    chip_reader = pd.read_csv(
        chip_path,
        header=None,
        sep=" ",
        low_memory=False,
        chunksize=stream_chunk,
    ) if chip_path else None

    buffer_input = []
    buffer_ref = []
    buffer_chip = []
    buffer_start = 0
    block_idx = 0

    print("Processing data with LD-aware streaming (P1 prefetch"
          f"{', P0 multi-GPU' if args.num_gpus > 1 else ''})...")

    n_workers, gpu_ids, use_spawn = plan_workers(
        args.num_gpus, args.num_cpus, len(blocks), torch.cuda.is_available()
    )
    n_threads_w = threads_per_worker(args.num_cpus, n_workers)
    job_q, done_q, err_q, processes, train_thread = start_chunk_workers(
        n_workers, gpu_ids, use_spawn, device, n_threads_w
    )
    chunk_files = [None] * len(blocks)
    n_enqueued = 0

    # ======================================================
    # 3. Streaming + LD-aware processing
    # ======================================================
    # Dummy generator for chip_chunk when reader is None
    chip_gen = chip_reader if chip_reader else (None for _ in iter(int, 1))

    for input_chunk, ref_chunk, chip_chunk in zip(input_reader, ref_reader, chip_gen):
        buffer_input.append(input_chunk)
        buffer_ref.append(ref_chunk)
        if chip_chunk is not None:
            buffer_chip.append(chip_chunk)

        input_buf = pd.concat(buffer_input, axis=0)
        ref_buf = pd.concat(buffer_ref, axis=0)
        chip_buf = pd.concat(buffer_chip, axis=0) if buffer_chip else None

        buffer_end = buffer_start + input_buf.shape[0]

        chunk_buf = resolve_chunk_buffer_sites(
            ginc_params,
            positions=map_pos,
            cap=args.chunk_size if int(args.chunk_size or 0) > 0 else None,
        )
        while block_idx < len(blocks):
            start, end = blocks[block_idx]
            load_lo, load_hi, core_lo, core_hi = chunk_load_window(
                start, end, num_loci, chunk_buf
            )

            if load_lo >= buffer_start and load_hi <= buffer_end:
                print(
                    f"LD block {block_idx+1}/{len(blocks)} "
                    f"core[{start}, {end}) load[{load_lo}, {load_hi}) "
                    f"buffer_sites={chunk_buf} -> queue"
                )

                input_block = input_buf.iloc[load_lo-buffer_start:load_hi-buffer_start, :]
                ref_block = ref_buf.iloc[load_lo-buffer_start:load_hi-buffer_start, :]
                chip_block = chip_buf.iloc[load_lo-buffer_start:load_hi-buffer_start, :] if chip_buf is not None else None
                n_hap = input_block.shape[1]
                conf_block = None
                if impute_confidence_full is not None:
                    conf_block = impute_confidence_full[load_lo:load_hi, :]
                info_r2_block = (
                    info_r2_sus_full[load_lo:load_hi]
                    if info_r2_sus_full is not None
                    else None
                )
                impute_confidence_block = merge_tool_suspicion(
                    conf_block, info_r2_block, n_hap
                )
                # Raw DR2/R² for Ideal softblend α gate (per load window).
                if info_r2_raw_full is not None:
                    ginc_params["refine_info_r2"] = np.asarray(
                        info_r2_raw_full[load_lo:load_hi], dtype=np.float32
                    ).copy()
                else:
                    ginc_params.pop("refine_info_r2", None)
                gen_map_block = genetic_map[load_lo:load_hi]
                if fixed_pos_mask is not None:
                    fpm_block = fixed_pos_mask[load_lo:load_hi]
                    fixed_pos_mask_block = fpm_block.astype(np.float32)
                else:
                    fixed_pos_mask_block = None

                input_arr = hap_frame_to_float32(input_block)
                ref_arr = hap_frame_to_float32(ref_block)
                chip_arr = chip_frame_to_numpy(chip_block)
                conf_arr = confidence_to_numpy(impute_confidence_block)
                job = save_block_arrays(
                    temp_dir, block_idx, input_arr, ref_arr, chip_arr, conf_arr,
                    gen_map_block, fixed_pos_mask_block,
                )
                imputed_path = os.path.join(temp_dir, f"block_{block_idx}.npy")
                qc_path = os.path.join(temp_dir, f"block_{block_idx}.qc_mask.npy")
                if resolve_genetic_ld_subblocks_on(ginc_params):
                    job_ld_blocks = clip_ld_blocks_to_window(
                        genetic_ld_blocks, load_lo, load_hi
                    )
                else:
                    job_ld_blocks = [(load_lo, load_hi)]
                job.update({
                    "imputed_path": imputed_path,
                    "qc_path": qc_path,
                    "ginc_params": dict(ginc_params),
                    "system_params": dict(system_params),
                    # Load window (absolute) for PBWT local_ld_blocks / data span.
                    "ld_block": (load_lo, load_hi),
                    "ld_blocks": job_ld_blocks,
                    # Core export interval (absolute) — cache/ckpt key must use this.
                    "core_block": (int(start), int(end)),
                    "core_slice": (core_lo, core_hi),
                    "clusters": clusters,
                    "mode": args.mode,
                })
                print(
                    f"  cache_ld_start={int(start)} "
                    f"(core[{start}, {end}); load[{load_lo}, {load_hi}))",
                    flush=True,
                )
                load_len = int(load_hi) - int(load_lo)
                print(
                    f"  PBWT ld_subblocks={len(job_ld_blocks)} "
                    f"in load[{load_lo}, {load_hi}) len={load_len}",
                    flush=True,
                )
                if (
                    len(job_ld_blocks) <= 1
                    and load_len > int(resolve_ld_block_params(ginc_params)["max_block_size"])
                ):
                    print(
                        "  WARNING: monolithic PBWT window "
                        f"(ld_subblocks={len(job_ld_blocks)}, len={load_len}); "
                        "merge_ld cannot help rare/low-LD — check GINC_LD_* / "
                        "GINC_PBWT_GENETIC_LD_SUBBLOCKS",
                        flush=True,
                    )
                chunk_files[block_idx] = (imputed_path, qc_path)
                job_q.put(job)
                n_enqueued += 1
                block_idx += 1
            else:
                print(
                    f"Waiting for more data: "
                    f"LD load [{load_lo},{load_hi}) not in "
                    f"buffer [{buffer_start},{buffer_end})"
                )
                break

        if block_idx < len(blocks):
            next_start, _ = blocks[block_idx]
            trim_to = max(0, int(next_start) - int(chunk_buf))
            if trim_to >= buffer_end:
                buffer_input = []
                buffer_ref = []
                buffer_chip = []
                buffer_start = buffer_end
            elif trim_to > buffer_start:
                drop = int(trim_to - buffer_start)
                input_keep = pd.concat(buffer_input, axis=0).iloc[drop:]
                ref_keep = pd.concat(buffer_ref, axis=0).iloc[drop:]
                buffer_input = [input_keep]
                buffer_ref = [ref_keep]
                if buffer_chip:
                    chip_keep = pd.concat(buffer_chip, axis=0).iloc[drop:]
                    buffer_chip = [chip_keep]
                buffer_start = trim_to

        gc.collect()

    finish_chunk_workers(
        n_workers, job_q, done_q, err_q, processes, train_thread, n_enqueued
    )
    if device.type == 'cuda' and not use_spawn:
        torch.cuda.empty_cache()

    # ======================================================
    # 4. Concatenate LD blocks
    # ======================================================
    print("Concatenating all LD blocks...")
    if n_enqueued == 0:
        raise RuntimeError("No LD blocks were queued for imputation")
    imputed_data_matrix = np.vstack(
        [np.load(f) for f, _ in chunk_files[:n_enqueued]]
    )
    qc_mask_matrix = np.vstack(
        [np.load(f) for _, f in chunk_files[:n_enqueued]]
    )

    final_memory = process.memory_info().rss / 1024 ** 2
    print(f"Memory usage increased by: {final_memory - initial_memory:.2f} MB")

    imputed_export = np.nan_to_num(
        np.asarray(imputed_data_matrix, dtype=np.float64),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    imputed_export = np.clip(np.rint(imputed_export), 0, 1).astype(np.int64)
    if not np.isin(imputed_export, [0, 1]).all():
        bad = int(np.size(imputed_export) - np.isin(imputed_export, [0, 1]).sum())
        raise RuntimeError(
            f"Imputed hap matrix has {bad} alleles outside {{0,1}} after sanitize"
        )
    save_large_dataset(imputed_export.astype(str), output_file)
    dose_path = getattr(args, "dosage_output", None)
    if not dose_path:
        if str(output_file).endswith(".hap"):
            dose_path = str(output_file)[:-4] + ".dose.hap"
        else:
            dose_path = str(output_file) + ".dose.hap"
    dose_export = np.clip(
        np.nan_to_num(
            np.asarray(imputed_data_matrix, dtype=np.float64),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )
    save_large_dataset(dose_export, dose_path)
    print(f"Wrote MMSE dosage hap (FORMAT/DS): {dose_path}")
    if args.qc_mask_output:
        qc_export = np.nan_to_num(
            np.asarray(qc_mask_matrix, dtype=np.float64),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        qc_export = np.clip(np.rint(qc_export), 0, 1).astype(np.int64)
        save_large_dataset(qc_export.astype(str), args.qc_mask_output)

    # Cleanup
    for imputed_f, qc_f in chunk_files:
        if imputed_f and os.path.isfile(imputed_f):
            os.remove(imputed_f)
        if qc_f and os.path.isfile(qc_f):
            os.remove(qc_f)
    if os.path.isdir(temp_dir):
        for name in os.listdir(temp_dir):
            os.remove(os.path.join(temp_dir, name))
        os.rmdir(temp_dir)
    if block_idx < len(blocks):
      print(
          f"WARNING: only processed {block_idx}/{len(blocks)} LD blocks"
      )

    print("Finished LD-aware genotype imputation.")


if __name__ == '__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description="Genotype Imputation Model Parameters")
    parser.add_argument('-missing_data', type=str, required=True)
    parser.add_argument('-output_data', type=str, required=True)
    parser.add_argument(
        '-qc_mask_output',
        type=str,
        default=None,
        help='Optional output path for hap-level qc_mask sidecar (same layout as output .hap).',
    )
    parser.add_argument(
        '-dosage_output',
        type=str,
        default=None,
        help='Optional hap-layout MMSE dosages (default: <output>.dose.hap). '
             'GT hap stays 0/1; this sidecar becomes FORMAT/DS.',
    )
    parser.add_argument('-ref_panel', type=str, default=None)
    parser.add_argument('-chip_path', type=str, default=None, help='Path to the chip data (optional)')
    parser.add_argument(
        '-impute_vcf', type=str, default=None,
        help='Imputed VCF with FORMAT GP and/or DS and optional INFO R2/RSQ/DR2 (parsed via bcftools). '
             'Row order must match -missing_data loci.',
    )
    parser.add_argument(
        '-impute_confidence', type=str, default=None,
        help='Optional sidecar (n_loci x n_hap) suspicion in [0,1], same layout as .hap.',
    )
    parser.add_argument(
        '-impute_info_r2', type=str, default=None,
        help='Optional per-locus INFO R2 or suspicion (n_loci rows), merged with sample confidence.',
    )
    parser.add_argument(
        '-impute_tool', type=str, default='auto', choices=['auto', 'beagle', 'minimac', 'impute'],
        help='Imputation tool profile for -impute_vcf parsing: beagle=GP/AP/DR2, minimac|impute=DS/R2.',
    )
    parser.add_argument(
        '-qc_tool_confidence_only', action='store_true',
        help='Refine QC: mask from VCF tool confidence only (no AF=0 prior, no ref/LD heuristic).',
    )
    parser.add_argument('-genetic_map', type=str, default=None,
                        help='Legacy pre-filled genetic map (4 cols, no header). '
                             'Ignored if -aligned_gen_map is provided.')
    parser.add_argument('-aligned_gen_map', type=str, default=None,
                        help='Aligned genetic map from align_gen_map.py: '
                             'tab-separated header "pos cM is_original" (N loci). '
                             'Interval rates (N-1) are derived from diff(cM)/diff(pos).')

    parser.add_argument('-batch_size', type=int, default=128)
    parser.add_argument('-hint_rate', type=float, default=0.9)
    parser.add_argument('-alpha', type=float, default=100)
    parser.add_argument('-beta', type=float, default=1000)
    parser.add_argument('-iterations', type=int, default=10000)
    parser.add_argument('-clusters', type=int, default=256)

    parser.add_argument('-num_cpus', type=int, default=0)
    parser.add_argument(
        '-num_gpus',
        type=int,
        default=0,
        help='GPU workers: 1 = P1 prefetch on cuda:0; >=2 = P0 one process per GPU. '
             'Override prefetch with env GINC_PREFETCH_DEPTH.',
    )
    parser.add_argument('-mode', type=str, choices=['infer', 'refine'], default='refine', 
                        help='Execution mode: infer (raw missing) or refine (imputed input)')
    parser.add_argument(
        '-chunk_size',
        type=int,
        default=5000,
        help='Processing chunk size (number of SNPs). Default 5000. '
             'Pass 0 to use genetic-map LD blocks instead of fixed windows.',
    )
    args = parser.parse_args()
    main(args)
