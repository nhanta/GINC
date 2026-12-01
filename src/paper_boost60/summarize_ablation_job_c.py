#!/usr/bin/env python3
"""Summarise paper_boost60 offline ablation Job C rare ΔR² into TSV + LaTeX.

Reads results/paper_boost60/ablation/*_job_c/ and matching *.out logs.
Does not touch results/exp_{a,b,c,d}/.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

PASS_RE = re.compile(
    r"JOB_C_(PASS|FAIL)\s+MAF\[([0-9.]+),([0-9.]+)\]:\s+"
    r"ginc=([0-9.eE+-]+)\s+(\w+)=([0-9.eE+-]+)\s+delta=([+-]?[0-9.eE+-]+)"
)
GO_RE = re.compile(r"JOB_C_RARE_GO=(PASS|FAIL)")
ALPHA_RE = re.compile(r"alpha\s+([0-9.]+)->([0-9.]+)")


def _load_af(path: Path) -> list[tuple[float, float, int, float]]:
    rows = []
    with path.open() as fh:
        header = fh.readline()
        if not header:
            return rows
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            lo, hi, n, m = float(parts[0]), float(parts[1]), int(float(parts[2])), float(parts[3])
            rows.append((lo, hi, n, m))
    return rows


def _rare_mean(rows: list[tuple[float, float, int, float]], rare_max: float = 0.01) -> tuple[float, int]:
    num = 0.0
    den = 0
    for lo, hi, n, m in rows:
        if hi > rare_max + 1e-15 or n < 1 or m != m:
            continue
        num += m * n
        den += n
    if den < 1:
        return float("nan"), 0
    return num / den, den


def _find_ginc_af(job_c: Path) -> Path | None:
    for cand in sorted(job_c.glob("*af_site_r2.tsv")):
        if "ginc" in cand.name.lower() or "ideal" in cand.name.lower():
            return cand
    return None


def _find_baseline_af(job_c: Path) -> tuple[str, Path] | None:
    for cand in sorted(job_c.glob("*af_site_r2.tsv")):
        name = cand.name.lower()
        if "ginc" in name or "ideal" in name:
            continue
        if "beagle" in name:
            return "beagle", cand
        if "impute" in name:
            return "impute5", cand
        if "minimac" in name:
            return "minimac", cand
    return None


def _cell_label(tag: str) -> str:
    if tag.startswith("exp_b_"):
        return r"Exp~B Beagle$\times$Beagle"
    if tag.startswith("exp_c_impute_beagle"):
        return r"Exp~C IMPUTE5$\times$Beagle"
    if tag.startswith("exp_c_"):
        return r"Exp~C"
    return tag.replace("_", r"\_")


def summarise_one(tag: str, job_c: Path, log: Path | None) -> dict:
    out: dict = {
        "tag": tag,
        "cell": _cell_label(tag),
        "alpha_src": "",
        "alpha_dst": "",
        "rare_go": "",
        "baseline": "",
        "ginc_rare": float("nan"),
        "base_rare": float("nan"),
        "delta_pp": float("nan"),
        "n_rare": 0,
        "pass_lines": [],
    }
    if log and log.is_file():
        text = log.read_text(errors="replace")
        m = ALPHA_RE.search(text)
        if m:
            out["alpha_src"], out["alpha_dst"] = m.group(1), m.group(2)
        for m in PASS_RE.finditer(text):
            out["pass_lines"].append(m.group(0))
            if not out["baseline"]:
                out["baseline"] = m.group(5)

    g_af = _find_ginc_af(job_c)
    b = _find_baseline_af(job_c)
    if g_af and b:
        lab, b_af = b
        out["baseline"] = out["baseline"] or lab
        g_rows = _load_af(g_af)
        b_rows = _load_af(b_af)
        g_m, g_n = _rare_mean(g_rows)
        b_m, b_n = _rare_mean(b_rows)
        out["ginc_rare"] = g_m
        out["base_rare"] = b_m
        out["n_rare"] = min(g_n, b_n)
        if g_m == g_m and b_m == b_m:
            out["delta_pp"] = 100.0 * (g_m - b_m)
        # Authoritative rare GO from AF bins (ε=1e-4), ignoring stale I8 UNKNOWN_QC logs.
        by_b = {(lo, hi): (n, m) for lo, hi, n, m in b_rows}
        ok = True
        compared = 0
        for lo, hi, n_g, m_g in g_rows:
            if hi > 0.01 + 1e-15 or n_g < 1 or m_g != m_g:
                continue
            n_b, m_b = by_b.get((lo, hi), (0, float("nan")))
            if m_b != m_b or n_b < 1:
                continue
            compared += 1
            if (m_g - m_b) < -1e-4:
                ok = False
        if compared:
            out["rare_go"] = "PASS" if ok else "FAIL"
    if not out["rare_go"] and log and log.is_file():
        goes = GO_RE.findall(log.read_text(errors="replace"))
        if goes:
            out["rare_go"] = goes[-1]
    return out


def _tex_escape(s: str) -> str:
    return s.replace("_", r"\_")


def write_outputs(rows: list[dict], out_tsv: Path, out_tex: Path) -> None:
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w") as fh:
        fh.write(
            "tag\talpha_src\talpha_dst\tbaseline\tginc_rare\tbase_rare\t"
            "delta_pp\tn_rare\trare_go\n"
        )
        for r in rows:
            fh.write(
                f"{r['tag']}\t{r['alpha_src']}\t{r['alpha_dst']}\t{r['baseline']}\t"
                f"{r['ginc_rare']:.6f}\t{r['base_rare']:.6f}\t{r['delta_pp']:.4f}\t"
                f"{r['n_rare']}\t{r['rare_go']}\n"
            )

    lines = [
        r"% Auto-generated by src/paper_boost60/summarize_ablation_job_c.py",
        r"% Offline softblend $\alpha$ ablation (rare-bin site-mean dosage $R^2$).",
        r"\begin{table}[!ht]",
        r"\centering",
        r"\caption{Offline softblend $\alpha$ reblend ablation on the rare bin (WGS MAF~$0$ to~$1\%$). "
        r"Prefer-DS haplotype and dosage files from the original export are reblended; "
        r"Experiment~A to~D baseline tables are unchanged. "
        r"$\Delta R^2$ is GINC minus the classical template in percentage points.}",
        r"\label{tab:boost60-ablation-alpha}",
        r"\begin{tabular}{@{}llrrrr@{}}",
        r"\toprule",
        r"Cell & Export $\alpha{\to}$ reblend $\alpha$ & GINC & Template & "
        r"$\Delta R^2$ (pp) & $n$ \\",
        r"\midrule",
    ]
    for r in rows:
        cell = r.get("cell") or _cell_label(r["tag"])
        a = f"{r['alpha_src']}{{\\to}}{r['alpha_dst']}"
        if r["ginc_rare"] != r["ginc_rare"]:
            g = b = d = n = "---"
        else:
            g = f"{r['ginc_rare']:.4f}"
            b = f"{r['base_rare']:.4f}"
            d = f"{r['delta_pp']:+.2f}"
            n = str(r["n_rare"])
        lines.append(f"{cell} & ${a}$ & {g} & {b} & {d} & {n} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    out_tex.write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ablation-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "paper_boost60" / "ablation",
    )
    ap.add_argument(
        "--log-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "paper_boost60" / "logs",
    )
    ap.add_argument(
        "--out-tsv",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "results"
        / "paper_boost60"
        / "tables"
        / "tab_ablation_alpha.tsv",
    )
    ap.add_argument(
        "--out-tex",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "results"
        / "paper_boost60"
        / "tables"
        / "tab_ablation_alpha.tex",
    )
    args = ap.parse_args()

    job_dirs = sorted(args.ablation_root.glob("*_job_c"))
    if not job_dirs:
        print(f"ERROR: no *_job_c under {args.ablation_root}", flush=True)
        return 2

    rows = []
    for job_c in job_dirs:
        tag = job_c.name[: -len("_job_c")]
        log = args.log_root / f"{tag}.out"
        if not log.is_file():
            # fallback: any log that starts with tag
            cands = sorted(args.log_root.glob(f"{tag}*.out"))
            log = cands[0] if cands else None
        row = summarise_one(tag, job_c, log)
        rows.append(row)
        print(
            f"{tag}: delta_pp={row['delta_pp']:+.3f} rare_go={row['rare_go'] or 'NA'} "
            f"n={row['n_rare']}",
            flush=True,
        )

    write_outputs(rows, args.out_tsv, args.out_tex)
    print(f"Wrote {args.out_tsv}", flush=True)
    print(f"Wrote {args.out_tex}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
