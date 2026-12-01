"""Does xhat rank carriers above non-carriers within a rare gap site?

Panel frequency is constant within a site, so its within-site AUC is exactly
0.5. AUC above 0.5 therefore means xhat holds signal beyond pi. Diploid scores
are used because haplotype phase differs between WGS and the phased target.
WGS is used for this diagnosis only, never to pick a parameter.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def query(fmt, vcf, *extra):
    cmd = ["bcftools", "query", "-f", fmt, *extra, str(vcf)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    yield from p.stdout
    if p.wait() != 0:
        raise RuntimeError(f"bcftools failed on {vcf}")


def site_table(masked):
    rows = []
    for line in query("%POS\t%REF\t%ALT\t%INFO/AF[\t%GT]\n", masked):
        f = line.rstrip("\n").split("\t", 5)
        rows.append((int(f[0]), f[1], f[2], float(f[3].split(",")[0]), f[4].startswith(".")))
    return pd.DataFrame(rows, columns=["pos", "ref", "alt", "pi", "gap"])


def wgs_dosage(wgs, keep):
    pos, dose = [], []
    for line in query("%POS\t%REF\t%ALT[\t%GT]\n", wgs):
        f = line.rstrip("\n").split("\t")
        key = (int(f[0]), f[1], f[2])
        if key not in keep:
            continue
        gt = np.array([g.count("1") for g in f[3:]], dtype=np.int8)
        pos.append(keep[key])
        dose.append(gt)
    return np.array(pos), np.vstack(dose)


def within_site_stats(score, truth):
    """Per-site AUC and squared correlation. score, truth: (sites, samples)."""
    auc, r2 = [], []
    for s, y in zip(score, truth):
        pos = y > 0
        n1, n0 = int(pos.sum()), int((~pos).sum())
        if n1 == 0 or n0 == 0:
            auc.append(np.nan)
            r2.append(np.nan)
            continue
        ranks = pd.Series(s).rank().to_numpy()
        auc.append((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        r2.append(0.0 if s.std() == 0 else np.corrcoef(s, y)[0, 1] ** 2)
    return np.array(auc), np.array(r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xhat", type=Path)
    ap.add_argument("--masked", required=True)
    ap.add_argument("--wgs", required=True)
    ap.add_argument("--variants", required=True, help="per-variant results of the same cell")
    ap.add_argument("--tool-variants", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--control", choices=["truth", "noise"], help="replace xhat, for validation")
    a = ap.parse_args()

    sites = site_table(a.masked)
    keep = {(r.pos, r.ref, r.alt): i for i, r in enumerate(sites.itertuples())}
    idx, truth = wgs_dosage(a.wgs, keep)
    print(f"D={len(sites)} gap={int(sites.gap.sum())} matched_wgs={len(idx)} samples={truth.shape[1]}")

    if a.control == "truth":
        score = truth.astype(np.float32)
    elif a.control == "noise":
        score = np.random.default_rng(0).random(truth.shape, dtype=np.float32)
    else:
        xhat = torch.load(a.xhat, map_location="cpu")["xhat"].float().numpy()
        if xhat.shape != (2 * truth.shape[1], len(sites)):
            raise ValueError(f"xhat shape {xhat.shape} does not match the VCF")
        score = (xhat[0::2, :] + xhat[1::2, :]).T[idx]

    maf = truth.mean(axis=1) / 2
    maf = np.minimum(maf, 1 - maf)
    auc, r2 = within_site_stats(score, truth)
    t = pd.DataFrame({
        "pos": sites.pos.to_numpy()[idx], "gap": sites.gap.to_numpy()[idx],
        "maf": maf, "pi": sites.pi.to_numpy()[idx], "auc": auc, "r2": r2,
        "mean_score": score.mean(axis=1) / 2, "sd_score": score.std(axis=1) / 2,
    })
    t["key"] = t.pos
    for name, path in (("ginc", a.variants), ("tool", a.tool_variants)):
        v = pd.read_csv(path, sep="\t", usecols=["position", "dosage_r2"])
        v["key"] = pd.to_numeric(v.position.astype(str).str.extract(r"(\d+)$")[0], errors="coerce")
        v = v.dropna(subset=["key"]).astype({"key": "int64"}).drop_duplicates("key")
        t = t.merge(v[["key", "dosage_r2"]].rename(columns={"dosage_r2": f"r2_{name}"}), on="key", how="left")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t.drop(columns="key").to_csv(a.out, sep="\t", index=False)

    gap = t[t.gap & t.auc.notna()]
    bins = [("ultra <=0.001", gap[gap.maf <= 0.001]),
            ("rare <=0.01", gap[gap.maf <= 0.01]),
            ("low 0.01-0.05", gap[(gap.maf > 0.01) & (gap.maf <= 0.05)]),
            ("common >0.05", gap[gap.maf > 0.05])]
    print("bin\tn\tauc\tauc_ci95\tr2_score\tr2_tool\tr2_ginc\tmean_score\tmean_pi\tsd_score")
    for name, g in bins:
        if g.empty:
            continue
        ci = 1.96 * g.auc.std() / np.sqrt(len(g))
        print(f"{name}\t{len(g)}\t{g.auc.mean():.4f}\t{ci:.4f}\t{g.r2.mean():.4f}\t"
              f"{g.r2_tool.mean():.4f}\t{g.r2_ginc.mean():.4f}\t{g.mean_score.mean():.4f}\t"
              f"{g.pi.mean():.4f}\t{g.sd_score.mean():.4f}")


if __name__ == "__main__":
    main()
