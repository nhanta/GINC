"""Retrain Stage A (A1 MLM) on one cell's reference panel, outside the pipeline.

Writes only to --out-dir, never to src/ginc_checkpoints*. MLM settings come
from GINC_MLM_* env vars, as in the pipeline (apply_mlm_env_to_params).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/ginc"))
from mlm_pretrain import run_mlm_pretrain, setdefault_mlm_params  # noqa: E402


def load_hap(path, max_sites=0, max_haps=0):
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if max_sites and i >= max_sites:
                break
            rows.append(np.frombuffer(line.replace(" ", "").strip().encode(), dtype=np.uint8) - 48)
    H = np.vstack(rows).T  # (haps, sites)
    if max_haps:
        H = H[:max_haps]
    if H.max() > 1:
        raise ValueError(f"{path}: non-binary allele codes")
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hap", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--max-sites", type=int, default=0, help="smoke tests only")
    ap.add_argument("--max-haps", type=int, default=0, help="smoke tests only")
    ap.add_argument("--site-lo", type=int, default=0,
                    help="first panel site of the block's load window (multi-block cells)")
    ap.add_argument("--site-hi", type=int, default=0, help="end of the load window; 0 = all sites")
    ap.add_argument("--ld-start", type=int, default=0,
                    help="core block start; names the ckpt mlm_pretrain_block_<ld-start>.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    out = a.out_dir.resolve()
    if "ginc_checkpoints" in str(out) or "results" not in out.parts:
        raise SystemExit(f"refusing to write outside results/: {out}")
    out.mkdir(parents=True, exist_ok=True)

    if a.max_sites and (a.site_lo or a.site_hi):
        raise SystemExit("--max-sites and --site-lo/--site-hi are exclusive")
    t0 = time.time()
    H = load_hap(a.hap, a.max_sites, a.max_haps)
    if a.site_lo or a.site_hi:
        hi = a.site_hi or H.shape[1]
        if not 0 <= a.site_lo < hi <= H.shape[1]:
            raise SystemExit(f"bad site range [{a.site_lo}, {hi}) for {H.shape[1]} sites")
        H = H[:, a.site_lo:hi]
        print(f"site_range=[{a.site_lo}, {hi}) ld_start={a.ld_start}", flush=True)
    dev = torch.device(a.device)
    ref = torch.tensor(H, dtype=torch.float32, device=dev)
    print(f"ref_haps={tuple(ref.shape)} mean_af={float(ref.mean()):.4f} load_s={time.time() - t0:.1f} device={dev}", flush=True)

    params = {}
    setdefault_mlm_params(params)
    params["mlm_phase"] = "pretrain"
    params["mlm_ckpt_dir"] = str(out)
    keys = ("mlm_mask_scheme", "mlm_mask_frac", "mlm_seq_len", "mlm_stride", "mlm_lr",
            "mlm_gap_loss_pow", "mlm_rare_loss_pow", "mlm_pretrain_full_epochs",
            "mlm_pretrain_batch", "mlm_pretrain_patience", "mlm_ref_holdout_frac",
            "mlm_pretrain_eval_windows", "mlm_pretrain_eval_mask_fracs", "mlm_seed",
            "mlm_locus_mode")
    print("params", {k: params.get(k) for k in keys}, flush=True)
    if not int(params.get("mlm_pretrain_full_epochs") or 0):
        raise SystemExit("set GINC_MLM_PRETRAIN_FULL_EPOCHS; the legacy loop is a smoke run")

    t1 = time.time()
    res = run_mlm_pretrain(ref, params, dev, ld_start=a.ld_start)
    print(f"done train_s={time.time() - t1:.0f} ckpt={res['mlm_ckpt']}", flush=True)


if __name__ == "__main__":
    main()
