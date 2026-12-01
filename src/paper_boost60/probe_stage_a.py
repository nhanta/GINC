"""Compare Stage A checkpoints on held-out panel haplotypes of one cell.

Held-out haplotypes follow run_mlm_pretrain's split (seed 0, holdout 10%).
Contexts: chip_context (only typed chip loci visible, as at decode), m2 at
mask 0.9 (Stage A training input), and all_mask. Reports CE against the
constant and per-locus allele-frequency baselines, and mean p by panel AF.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/ginc"))
from mlm_finetune import _encode_chip_context, load_mlm_encoder  # noqa: E402
from mlm_pretrain import apply_mlm_m2_fast, mlm_sliding_windows  # noqa: E402
from retrain_stage_a import load_hap  # noqa: E402

BINS = [(0, .001), (.001, .01), (.01, .05), (.05, .5), (.5, 1.01)]


def chip_mask(masked_vcf):
    first = subprocess.run(["bcftools", "query", "-l", masked_vcf], capture_output=True,
                           text=True, check=True).stdout.split()[0]
    out = subprocess.run(["bcftools", "query", "-s", first, "-f", "%POS\t[%GT]\n", masked_vcf],
                         capture_output=True, text=True, check=True).stdout.split("\n")
    return np.array([not l.split("\t")[1].startswith(".") for l in out if l])


def report(name, P, Y, A, af_const):
    P, Y, A = np.concatenate(P), np.concatenate(Y), np.concatenate(A)
    eps = 1e-6
    p, a = np.clip(P, eps, 1 - eps), np.clip(A, eps, 1 - eps)
    c = min(max(af_const, eps), 1 - eps)
    ce = -(Y * np.log(p) + (1 - Y) * np.log(1 - p)).mean()
    ce_a = -(Y * np.log(a) + (1 - Y) * np.log(1 - a)).mean()
    ce_c = -(Y * np.log(c) + (1 - Y) * np.log(1 - c)).mean()
    by = " ".join(f"[{lo},{hi}):{P[(A >= lo) & (A < hi)].mean():.4f}"
                  for lo, hi in BINS if ((A >= lo) & (A < hi)).any())
    print(f"  {name:13s} n={len(P)} mean_p={P.mean():.4f} mean_y={Y.mean():.4f} CE={ce:.4f} "
          f"CE_const={ce_c:.4f} CE_siteAF={ce_a:.4f} corr={np.corrcoef(P, Y)[0, 1]:.3f}")
    print(f"  {'':13s} mean_p by train AF {by}")
    l_m = -(Y * np.log(p) + (1 - Y) * np.log(1 - p))
    l_a = -(Y * np.log(a) + (1 - Y) * np.log(1 - a))
    cb = " ".join(f"[{lo},{hi}):{l_m[s].mean():.4f}/{l_a[s].mean():.4f}"
                  for lo, hi in BINS for s in [(A >= lo) & (A < hi)] if s.any())
    print(f"  {'':13s} CE model/siteAF by train AF {cb}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--hap", required=True)
    ap.add_argument("--masked", required=True)
    ap.add_argument("--windows", type=int, default=24)
    ap.add_argument("--site-lo", type=int, default=0, help="block load window start")
    ap.add_argument("--site-hi", type=int, default=0, help="block load window end; 0 = all")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)

    H = load_hap(a.hap)
    chip = chip_mask(a.masked)
    if chip.size != H.shape[1]:
        raise ValueError(f"chip mask length {chip.size} != panel sites {H.shape[1]}")
    hi = a.site_hi or H.shape[1]
    if not 0 <= a.site_lo < hi <= H.shape[1]:
        raise ValueError(f"bad site range [{a.site_lo}, {hi})")
    H, chip = H[:, a.site_lo:hi], chip[a.site_lo:hi]
    n_ref, D = H.shape
    perm = np.random.default_rng(0).permutation(n_ref)
    n_hold = int(round(0.10 * n_ref))
    hold, train = perm[:n_hold], perm[n_hold:]
    af = H[train].mean(axis=0)
    wins = mlm_sliding_windows(D, 256, 128)
    wins = [wins[i] for i in np.unique(np.linspace(0, len(wins) - 1, a.windows).round().astype(int))]
    X = torch.tensor(H[hold], dtype=torch.float32, device=dev)
    print(f"site_range=[{a.site_lo}, {hi}) D={D} n_ref={n_ref} holdout={n_hold} chip_sites={int(chip.sum())} windows={len(wins)} "
          f"train_mean_af={af.mean():.4f}")
    rng = np.random.default_rng(7)
    for path in a.ckpt:
        gp = {}
        enc = load_mlm_encoder(gp, path, dev, allow_locus=True)
        enc.eval()
        if getattr(enc, "n_loci", 0) and enc.locus_mode != "off" and enc.n_loci != D:
            raise ValueError(f"{path}: ckpt has {enc.n_loci} loci, panel has {D}")
        tm, tp, L = int(gp["mlm_tok_mask"]), int(gp["mlm_tok_pad"]), int(gp["mlm_seq_len"])
        res = {k: ([], [], []) for k in ("chip_context", "m2_mask0.9", "all_mask")}
        with torch.no_grad():
            for ws, we in wins:
                yb = (X[:, ws:we] >= 0.5).long()
                afw = np.tile(af[ws:we], (yb.shape[0], 1))
                M = torch.zeros_like(X)
                M[:, ws:we] = torch.tensor(chip[ws:we], dtype=torch.float32, device=dev)
                ids, kpm, _ = _encode_chip_context(X, M, tm, ws, we, L, tp)
                p = F.softmax(enc(ids, kpm, locus_start=ws), -1)[..., 1][:, :we - ws].cpu().numpy()
                sel = ~M[:, ws:we].bool().cpu().numpy()
                for r, v in zip(res["chip_context"], (p[sel], yb.cpu().numpy()[sel], afw[sel])):
                    r.append(v)
                ids2, lab = apply_mlm_m2_fast(yb, 0.9, tm, rng)
                p2 = F.softmax(enc(ids2, locus_start=ws), -1)[..., 1].cpu().numpy()
                sel2 = (lab != -100).cpu().numpy()
                for r, v in zip(res["m2_mask0.9"], (p2[sel2], yb.cpu().numpy()[sel2], afw[sel2])):
                    r.append(v)
                p3 = F.softmax(enc(torch.full_like(yb, tm), locus_start=ws), -1)[..., 1].cpu().numpy()
                for r, v in zip(res["all_mask"], (p3.ravel(), yb.cpu().numpy().ravel(), afw.ravel())):
                    r.append(v)
        print(f"== {path}")
        for k, (P, Y, A) in res.items():
            report(k, P, Y, A, float(af.mean()))


if __name__ == "__main__":
    main()
