#!/usr/bin/env python3
"""Resolve Job C WGS / Beagle / GINC VCF paths from CLI layout (no dataset names).

WGS is derived from ``-chip_path`` by stripping a masked/missing suffix, then
optional globs under the dataset root. Beagle is globbed from
``<data_root>/beagle5.5/`` using the ``-data_name`` stem. GINC imputed VCF
matches ``ginc.sh``: ``<data_path>/ginc/<data_name>.imputed.vcf.gz``.

Env overrides (when set and the file exists) always win:
  GINC_WGS_VCF, BEAGLE_IMPUTED_VCF, GINC_IMPUTED_VCF,
  IMPUTATION_ACCURACY_CALCULATOR, GINC_DATA_ROOT
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

_CHIP_SUFFIXES = (
    "_masked.vcf.gz",
    "_masked.vcf",
    ".masked.vcf.gz",
    "_missing.vcf.gz",
    "_missing.vcf",
)

_DEFAULT_WGS_GLOBS = (
    "*lifted_for_phasing_imputation.vcf.gz",
    "*_for_phasing_imputation.vcf.gz",
    "*lifted.vcf.gz",
)


def _unique_existing(paths: Iterable[Path]) -> List[Path]:
    out: List[Path] = []
    seen = set()
    for p in paths:
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        key = str(rp)
        if key in seen:
            continue
        seen.add(key)
        if p.is_file():
            out.append(p)
    return out


def wgs_from_chip_path(chip_path: Path) -> Optional[Path]:
    """Unmasked sibling of a ``*_masked.vcf.gz`` (or ``*_missing``) chip VCF."""
    cands = wgs_candidates_from_chip(chip_path)
    return cands[0] if cands else None


def wgs_candidates_from_chip(chip_path: Path) -> List[Path]:
    """Ordered WGS guesses from a masked/missing chip filename (existence unchecked).

    Strips ``_missing`` / ``_masked``, then progressive ``_TOKEN`` drops.
    Preference: one-token strip first (HGDP ``STEM_OMNI_missing`` → ``STEM``),
    then deeper strips (GAsP ``…_10kb_omni_filled_tags_masked`` → ``…_10kb``),
    then the unstripped base. Dataset truth can still win via ``GINC_WGS_VCF``.
    """
    name = chip_path.name
    ordered: List[Path] = []
    for suf in _CHIP_SUFFIXES:
        if not name.endswith(suf):
            continue
        base = name[: -len(suf)]
        stems: List[str] = [base]
        cur = base
        while "_" in cur:
            cur = cur.rsplit("_", 1)[0]
            stems.append(cur)
        # stems[0]=base, stems[1]=1-strip, ... stems[-1]=shortest
        for stem in stems[1:]:
            ordered.append(chip_path.with_name(stem + ".vcf.gz"))
        ordered.append(chip_path.with_name(base + ".vcf.gz"))
        break
    return ordered


def infer_data_root(data_path: str, chip_path: str) -> Optional[Path]:
    env = os.environ.get("GINC_DATA_ROOT", "").strip()
    if env:
        return Path(env)
    if chip_path:
        return Path(chip_path).expanduser().resolve().parent
    if data_path:
        p = Path(data_path).expanduser()
        try:
            p = p.resolve()
        except OSError:
            p = p
        if p.name == "beagle" and p.parent.name == "beagle":
            return p.parent.parent
        return p.parent
    return None


def search_roots(data_path: str, chip_path: str) -> List[Path]:
    """Dataset dirs to glob (chip parent, data_path, beagle layout parents)."""
    roots: List[Path] = []
    inferred = infer_data_root(data_path, chip_path)
    if inferred is not None:
        roots.append(inferred)
    if chip_path:
        try:
            roots.append(Path(chip_path).expanduser().resolve().parent)
        except OSError:
            roots.append(Path(chip_path).expanduser().parent)
    if data_path:
        p = Path(data_path.rstrip("/\\")).expanduser()
        roots.append(p)
        roots.append(p.parent)
        if p.name == "beagle":
            roots.append(p.parent.parent)
    out: List[Path] = []
    seen = set()
    for r in roots:
        try:
            rp = r.resolve() if r.exists() else r
        except OSError:
            rp = r
        use = rp if rp.is_dir() else r
        if not use.is_dir():
            continue
        key = str(use)
        if key in seen:
            continue
        seen.add(key)
        out.append(use)
    return out


def data_name_stem(data_name: str) -> str:
    stem = data_name.strip()
    if stem.endswith(".imputed"):
        stem = stem[: -len(".imputed")]
    return stem


def wgs_candidates(
    chip_path: str,
    data_root: Optional[Path],
    explicit: str = "",
    extra_roots: Optional[Sequence[Path]] = None,
) -> List[Path]:
    ordered: List[Path] = []
    if explicit:
        ordered.append(Path(explicit))
    env = os.environ.get("GINC_WGS_VCF", "").strip()
    if env:
        ordered.append(Path(env))
    if chip_path:
        for derived in wgs_candidates_from_chip(Path(chip_path)):
            ordered.append(derived)
            if not str(derived).endswith(".vcf.gz"):
                ordered.append(Path(str(derived) + ".gz"))
    extra = os.environ.get("GINC_WGS_GLOBS", "").strip()
    globs = (
        tuple(g for g in extra.split(os.pathsep) if g)
        if extra
        else _DEFAULT_WGS_GLOBS
    )
    roots: List[Path] = []
    if data_root is not None:
        roots.append(data_root)
    if extra_roots:
        roots.extend(extra_roots)
    seen = set()
    for root in roots:
        if root is None or not root.is_dir():
            continue
        key = str(root.resolve()) if root.exists() else str(root)
        if key in seen:
            continue
        seen.add(key)
        for pat in globs:
            ordered.extend(sorted(root.glob(pat)))
    return _unique_existing(ordered)


def beagle_candidates(
    data_root: Optional[Path],
    data_name: str,
    explicit: str = "",
    extra_roots: Optional[Sequence[Path]] = None,
    chip_path: str = "",
) -> List[Path]:
    ordered: List[Path] = []
    if explicit:
        ordered.append(Path(explicit))
    env = os.environ.get("BEAGLE_IMPUTED_VCF", "").strip()
    if env:
        ordered.append(Path(env))
    stem = data_name_stem(data_name)
    chip_stem = ""
    if chip_path:
        chip_name = Path(chip_path).name
        for ext in (".vcf.gz", ".vcf"):
            if chip_name.endswith(ext):
                chip_stem = chip_name[: -len(ext)]
                break
        if not chip_stem:
            chip_stem = Path(chip_path).stem
    roots: List[Path] = []
    if data_root is not None:
        roots.append(data_root)
    if extra_roots:
        roots.extend(extra_roots)
    seen = set()
    stems = [s for s in (stem, chip_stem) if s]
    for root in roots:
        if root is None or not root.is_dir() or not stems:
            continue
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        bdir = root / "beagle5.5"
        if bdir.is_dir():
            for s in stems:
                ordered.extend(sorted(bdir.glob(f"{s}_*.imputed.beagle.vcf.gz")))
                ordered.extend(sorted(bdir.glob(f"{s}*.imputed.beagle.vcf.gz")))
        # Same-dir layout (e.g. data/example/*.imputed.vcf.gz) — no hard-coded cohort.
        for s in stems:
            ordered.append(root / f"{s}.imputed.vcf.gz")
            ordered.append(root / f"{s}.imputed.beagle.vcf.gz")
            ordered.extend(sorted(root.glob(f"{s}*.imputed.vcf.gz")))
            ordered.extend(sorted(root.glob(f"{s}*.imputed.beagle.vcf.gz")))
    return _unique_existing(ordered)


def ginc_imputed_vcf(data_path: str, data_name: str, explicit: str = "") -> Optional[Path]:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else p
    env = os.environ.get("GINC_IMPUTED_VCF", "").strip()
    if env:
        return Path(env)
    if data_path and data_name:
        return Path(data_path.rstrip("/\\")) / "ginc" / f"{data_name}.imputed.vcf.gz"
    return None


def compare_script_candidates(src_dir: Path) -> List[Path]:
    env = os.environ.get("IMPUTATION_ACCURACY_CALCULATOR", "").strip()
    ordered: List[Path] = []
    if env:
        ordered.append(Path(env))
    ordered.extend(
        [
            # GINC original haplotype-aware / GPU-capable bench (preferred).
            src_dir / "ginc" / "ginc_imputation_bench.py",
            src_dir.parent / "imputation_accuracy_calculator" / "Compare_imputation_to_WGS.py",
            src_dir / ".." / ".." / "imputation_accuracy_calculator" / "Compare_imputation_to_WGS.py",
            src_dir / "imputation_accuracy_calculator" / "Compare_imputation_to_WGS.py",
            src_dir / "ginc" / "compare_imputed_gt_r2.py",
        ]
    )
    return ordered


def pick_compare(src_dir: Path) -> Path:
    for p in compare_script_candidates(src_dir):
        if p.is_file():
            return p
    fallback = src_dir / "ginc" / "ginc_imputation_bench.py"
    if fallback.is_file():
        return fallback
    return src_dir / "ginc" / "compare_imputed_gt_r2.py"


def resolve(
    *,
    data_path: str,
    data_name: str,
    chip_path: str,
    wgs_vcf: str = "",
    beagle_vcf: str = "",
    ginc_vcf: str = "",
    src_dir: Optional[Path] = None,
) -> dict:
    src = src_dir or Path(__file__).resolve().parent.parent
    root = infer_data_root(data_path, chip_path)
    extra = search_roots(data_path, chip_path)
    wgs_hits = wgs_candidates(chip_path, root, wgs_vcf, extra_roots=extra)
    beagle_hits = beagle_candidates(
        root, data_name, beagle_vcf, extra_roots=extra, chip_path=chip_path
    )
    ginc = ginc_imputed_vcf(data_path, data_name, ginc_vcf)
    compare = pick_compare(src)
    return {
        "data_root": str(root) if root is not None else "",
        "wgs_vcf": str(wgs_hits[0]) if wgs_hits else "",
        "wgs_candidates": [str(p) for p in wgs_hits],
        "beagle_vcf": str(beagle_hits[0]) if beagle_hits else "",
        "beagle_candidates": [str(p) for p in beagle_hits],
        "ginc_vcf": str(ginc) if ginc is not None else "",
        "compare": str(compare),
        "compare_exists": compare.is_file(),
        "using_gt_fallback": compare.name == "compare_imputed_gt_r2.py",
        "using_ginc_bench": compare.name == "ginc_imputation_bench.py",
    }


def _print_env(res: dict) -> None:
    print(f"GINC_WGS_VCF={res['wgs_vcf']}")
    print(f"BEAGLE_IMPUTED_VCF={res['beagle_vcf']}")
    print(f"GINC_IMPUTED_VCF={res['ginc_vcf']}")
    print(f"IMPUTATION_ACCURACY_CALCULATOR={res['compare']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-path", default="")
    ap.add_argument("--data-name", default="")
    ap.add_argument("--chip-path", default="")
    ap.add_argument("--wgs-vcf", default="")
    ap.add_argument("--beagle-vcf", default="")
    ap.add_argument("--ginc-vcf", default="")
    ap.add_argument(
        "--write-env",
        default="",
        help="Write KEY=value lines for bash source",
    )
    ap.add_argument(
        "--print-exports",
        action="store_true",
        help="Print KEY=value (no export keyword)",
    )
    ap.add_argument(
        "--require-inputs",
        action="store_true",
        help="Exit 1 unless WGS and Beagle VCFs exist (preflight before A1)",
    )
    ap.add_argument(
        "--require-ginc",
        action="store_true",
        help="Exit 1 unless GINC imputed VCF exists (Job C runtime)",
    )
    args = ap.parse_args(argv)

    res = resolve(
        data_path=args.data_path,
        data_name=args.data_name,
        chip_path=args.chip_path,
        wgs_vcf=args.wgs_vcf,
        beagle_vcf=args.beagle_vcf,
        ginc_vcf=args.ginc_vcf,
    )
    print(f"Job C data_root={res['data_root'] or '(none)'}")
    print(f"Job C WGS={res['wgs_vcf'] or '(missing)'}")
    print(f"Job C Beagle={res['beagle_vcf'] or '(missing)'}")
    print(f"Job C GINC={res['ginc_vcf'] or '(unset)'}")
    print(
        f"Job C compare={res['compare']}"
        + (
            " (GINC hap/GPU bench)"
            if res.get("using_ginc_bench")
            else (" (GT-dosage fallback)" if res.get("using_gt_fallback") else "")
        )
    )
    if args.print_exports or args.write_env:
        _print_env(res)
    if args.write_env:
        Path(args.write_env).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write_env).write_text(
            "\n".join(
                [
                    f"GINC_WGS_VCF={res['wgs_vcf']}",
                    f"BEAGLE_IMPUTED_VCF={res['beagle_vcf']}",
                    f"GINC_IMPUTED_VCF={res['ginc_vcf']}",
                    f"IMPUTATION_ACCURACY_CALCULATOR={res['compare']}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        print(f"Job C env written: {args.write_env}")

    errors: List[str] = []
    if args.require_inputs:
        if not res["wgs_vcf"] or not Path(res["wgs_vcf"]).is_file():
            errors.append(
                "WGS/truth VCF not found. Set GINC_WGS_VCF or place the unmasked "
                "chip sibling (strip _masked/_missing from -chip_path)."
            )
        if not res["beagle_vcf"] or not Path(res["beagle_vcf"]).is_file():
            errors.append(
                "Beagle imputed VCF not found. Set BEAGLE_IMPUTED_VCF or put "
                "*.imputed.beagle.vcf.gz under <data_root>/beagle5.5/ "
                "(or <stem>.imputed.vcf.gz next to the chip VCF)."
            )
        if not res["compare_exists"]:
            errors.append(f"compare script missing: {res['compare']}")
    if args.require_ginc:
        gv = res["ginc_vcf"]
        if not gv or not Path(gv).is_file():
            errors.append(
                f"GINC imputed VCF missing: {gv or '(unset)'} "
                "(expected after B1 export)"
            )
    if errors:
        print("Job C path resolve FAIL:")
        for e in errors:
            print(f"  - {e}")
        return 1
    if args.require_inputs:
        print("Job C path resolve OK (WGS + Beagle + compare)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
