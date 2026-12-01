#!/bin/bash
# Imputation accuracy vs WGS (dosage bench by default: CR+IQS from rint(DS)).
# Opt-in haplotype allele scoring: GINC_BENCH_METRIC_BASIS=haplotype.
#
# GAsP / HGDP layout (nested ginc/):
#   {root}/{tool}/{phasing}/{data_name}.vcf.gz
#   {root}/{tool}/{phasing}/ginc/{data_name}.imputed.vcf.gz
#
# Batch (all tool × phasing under root):
#   bash evaluation.sh \
#     -wgs_vcf ../data/GAsP_chr19/GAsP_chr19_10kb.vcf.gz \
#     -root_dir ../data/GAsP_chr19 \
#     -data_name GAsP_chr19_10kb_omni_filled_tags.imputed \
#     -chromosome chr19
#
# Single GINC dir (job_submit / ideal_impute):
#   bash evaluation.sh \
#     -wgs_vcf ../data/GAsP_chr19/GAsP_chr19_10kb.vcf.gz \
#     -ginc_dir ../data/GAsP_chr19/beagle/beagle/ginc \
#     -data_name GAsP_chr19_10kb_omni_filled_tags.imputed \
#     -chromosome chr19
#
# Legacy aliases: -base_dir (parent of ginc/), -file_prefix (= data_name).

set -euo pipefail

usage() {
    echo "Usage:"
    echo "  $0 -wgs_vcf <path> -root_dir <dir> -data_name <name> [-tools ...] [-phasing-tools ...] [-chromosome chrN]"
    echo "  $0 -wgs_vcf <path> -ginc_dir <dir> -data_name <name> [-chromosome chrN] [-also_baseline]"
    echo "  $0 -wgs_vcf <path> -ginc_vcf <path>  # explicit VCF only"
    echo ""
    echo "Required:"
    echo "  -wgs_vcf          WGS / truth VCF (.vcf.gz)"
    echo ""
    echo "Batch mode:"
    echo "  -root_dir         Cohort root (…/GAsP_chr19) with {tool}/{phasing}/[+ginc/]"
    echo "  -data_name        Same as ginc.sh -data_name (e.g. …tags.imputed)"
    echo "  -tools            Imputation tools (default: beagle impute minimac)"
    echo "  -phasing-tools    Phasing tools (default: beagle eagle shapeit)"
    echo ""
    echo "Single-pair mode:"
    echo "  -ginc_dir         Directory with GINC output (…/{tool}/{phasing}/ginc)"
    echo "  -data_name        Same as ginc.sh -data_name"
    echo "  -also_baseline    Also score parent-dir baseline {data_name}.vcf.gz"
    echo "  -ginc_vcf         Explicit imputed VCF (skips ginc_dir/data_name join)"
    echo ""
    echo "Optional:"
    echo "  -chromosome       Label only (e.g. chr19)"
    echo "  -base_dir         Legacy: parent of ginc/ (sets -ginc_dir=\${base_dir}/ginc)"
    echo "  -file_prefix      Legacy alias for -data_name"
    echo "  -skip_existing    Skip VCF if per-variant results already exist"
    echo ""
    echo "Env: IMPUTATION_ACCURACY_CALCULATOR, GINC_BENCH_METRIC_BASIS, GINC_BENCH_DEVICE,"
    echo "     GINC_EVAL_BP_WINDOWS (experiment region; default: TRAIN_POS if set,"
    echo "     else all shared sites). Does NOT use GINC_JOB_C_BP_WINDOWS"
    echo "     (Job C / smoke core only — narrower than the experiment window)."
    exit 1
}

wgs_vcf=""
ginc_dir=""
data_name=""
chromosome=""
ginc_vcf=""
base_dir=""
root_dir=""
also_baseline=0
skip_existing=0
tools=("beagle" "impute" "minimac")
phasing_tools=("beagle" "eagle" "shapeit")
tools_set=0
phasing_set=0

while [[ "$#" -gt 0 ]]; do
    case $1 in
        -wgs_vcf) wgs_vcf="$2"; shift ;;
        -ginc_dir) ginc_dir="$2"; shift ;;
        -data_name) data_name="$2"; shift ;;
        -chromosome) chromosome="$2"; shift ;;
        -ginc_vcf) ginc_vcf="$2"; shift ;;
        -base_dir) base_dir="$2"; shift ;;
        -file_prefix) data_name="$2"; shift ;;
        -root_dir) root_dir="$2"; shift ;;
        -also_baseline) also_baseline=1 ;;
        -skip_existing) skip_existing=1 ;;
        -tools)
            tools=()
            tools_set=1
            shift
            while [[ "$#" -gt 0 && "$1" != -* ]]; do
                tools+=("$1")
                shift
            done
            continue
            ;;
        -phasing-tools)
            phasing_tools=()
            phasing_set=1
            shift
            while [[ "$#" -gt 0 && "$1" != -* ]]; do
                phasing_tools+=("$1")
                shift
            done
            continue
            ;;
        -h|--help) usage ;;
        *) echo "Unknown parameter: $1"; usage ;;
    esac
    shift
done

# Legacy: -base_dir …/beagle/beagle → ginc_dir …/beagle/beagle/ginc
if [[ -z "$ginc_dir" && -n "$base_dir" ]]; then
    ginc_dir="${base_dir%/}/ginc"
fi

if [[ -z "$wgs_vcf" ]]; then
    echo "Error: -wgs_vcf required."
    usage
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMPUTATION_ACCURACY_CALCULATOR="${IMPUTATION_ACCURACY_CALCULATOR:-$SCRIPT_DIR/ginc/ginc_imputation_bench.py}"
# Paper / Torkamani-style default: dosage basis so CR + IQS share rint(DS)
# (FORMAT/DS when present). Hap allele scoring is opt-in only.
#   GINC_BENCH_METRIC_BASIS=haplotype
if [[ -z "${GINC_BENCH_METRIC_BASIS:-}" ]]; then
  GINC_BENCH_METRIC_BASIS="dosage"
fi
GINC_BENCH_DEVICE="${GINC_BENCH_DEVICE:-auto}"

ensure_index() {
    local vcf="$1"
    if [[ ! -f "${vcf}.tbi" && ! -f "${vcf}.csi" ]]; then
        echo "Indexing ${vcf}..."
        if command -v bcftools >/dev/null 2>&1; then
            bcftools index -t -f "${vcf}" || bcftools index -f "${vcf}" || true
        elif command -v tabix >/dev/null 2>&1; then
            tabix -p vcf "${vcf}" || true
        else
            echo "WARNING: no bcftools/tabix to index ${vcf}" >&2
        fi
    fi
}

build_bench_extra() {
    BENCH_EXTRA=()
    if [[ "$(basename "${IMPUTATION_ACCURACY_CALCULATOR}")" == "ginc_imputation_bench.py" ]]; then
        BENCH_EXTRA+=(--metric-basis "${GINC_BENCH_METRIC_BASIS}" --device "${GINC_BENCH_DEVICE}")
        # Score the experiment region, not Job C core (core drops TRAIN flanks).
        # Priority: explicit GINC_EVAL_BP_WINDOWS → TRAIN_POS → all shared sites.
        # Job C keeps GINC_JOB_C_BP_WINDOWS in run_mlm_job_c_r2.sh only.
        _eval_win="${GINC_EVAL_BP_WINDOWS:-}"
        _eval_src="GINC_EVAL_BP_WINDOWS"
        if [[ -z "${_eval_win}" || "${_eval_win}" == "0" ]]; then
            _train="${GINC_TRAIN_POS_WINDOW:-}"
            if [[ -n "${_train}" && "${_train}" != "0" && "${_train}" != "full" ]]; then
                _eval_win="${_train}"
                _eval_src="GINC_TRAIN_POS_WINDOW"
            else
                _eval_win="0"
                _eval_src="all-shared"
            fi
        fi
        if [[ -n "${_eval_win}" && "${_eval_win}" != "0" ]]; then
            BENCH_EXTRA+=(--windows "${_eval_win}")
            echo "=== evaluation windows=${_eval_win} (from ${_eval_src}; not Job C core) ==="
        else
            echo "=== evaluation windows=all shared sites (no TRAIN_POS / EVAL window) ==="
        fi
        unset _eval_win _eval_src _train || true
    fi
}

print_mean_metrics() {
    local tag="$1"
    local sout="$2"
    local vout="$3"
    python3 - "$tag" "$sout" "$vout" <<'PY'
import sys
from pathlib import Path

import pandas as pd

tag, sout, vout = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])

def _mean(df, col):
    if col not in df.columns:
        return float("nan")
    return float(pd.to_numeric(df[col], errors="coerce").mean())

def _r2_mean(df):
    # Print as r2; prefer dosage_r2 column when present.
    x = _mean(df, "dosage_r2")
    if x == x:
        return x
    return _mean(df, "r2")

def _print_means(df, lead_cols):
    # Display dosage_r2 under the name r2 (keep TSV column names unchanged).
    cols = [c for c in lead_cols if c in df.columns]
    if "dosage_r2" in cols and "r2" in cols:
        cols = [c for c in cols if c != "r2"]
    means = df[cols].mean() if cols else None
    if means is None:
        print("(no metric columns)")
        return
    means = means.rename({"dosage_r2": "r2"})
    print(means.to_string())

r2_s = iqs = r2_v = float("nan")
if sout.is_file():
    df = pd.read_csv(sout, sep="\t")
    print(f"[{tag}] (Samples):")
    _print_means(
        df,
        ("dosage_r2", "r2", "concordance_P0", "F-score", "precision", "recall"),
    )
    r2_s = _r2_mean(df)
else:
    print(f"WARNING: missing {sout}")
if vout.is_file():
    df = pd.read_csv(vout, sep="\t")
    print(f"\n[{tag}] (Variants):")
    _print_means(
        df,
        (
            "dosage_r2",
            "IQS",
            "r2",
            "concordance_P0",
            "F-score",
            "precision",
            "recall",
        ),
    )
    r2_v = _r2_mean(df)
    iqs = _mean(df, "IQS")
else:
    print(f"WARNING: missing {vout}")

def _fmt(x):
    return "nan" if x != x else f"{x:.6f}"

print(
    f"\n[{tag}] SUMMARY r2(sample/variant)={_fmt(r2_s)}/{_fmt(r2_v)} "
    f"IQS={_fmt(iqs)}"
)
PY
}

# Score one imputed VCF; writes next to the VCF (same naming as prior evaluation.sh).
evaluate_one() {
    local label="$1"
    local imputed_vcf="$2"

    if [[ ! -f "$imputed_vcf" ]]; then
        echo "[SKIP] ${label}: VCF not found: ${imputed_vcf}"
        return 0
    fi

    local output_dir
    output_dir="$(dirname "$imputed_vcf")"
    mkdir -p "${output_dir}"
    local output_file_s="${output_dir}/$(basename "$imputed_vcf")_per_sample_results.txt"
    local output_file_v="${output_dir}/$(basename "$imputed_vcf")_per_variant_results.txt"

    if [[ "$skip_existing" -eq 1 && -f "$output_file_v" ]]; then
        echo "[SKIP] ${label}: existing ${output_file_v}"
        return 0
    fi

    echo "--- Evaluating ${label} ---"
    echo "  imputed: ${imputed_vcf}"
    echo "  sample:  ${output_file_s}"
    echo "  variant: ${output_file_v}"

    ensure_index "$imputed_vcf"
    build_bench_extra

    python3 "${IMPUTATION_ACCURACY_CALCULATOR}" \
        --imputed "${imputed_vcf}" \
        --wgs "${wgs_vcf}" \
        --sout "${output_file_s}" \
        --vout "${output_file_v}" \
        "${BENCH_EXTRA[@]}"

    echo "--- Mean metrics (${label}) ---"
    print_mean_metrics "$label" "$output_file_s" "$output_file_v"
    echo ""
}

# Resolve GINC VCF path for a ginc/ directory given data_name.
# Prefer {data_name}.imputed.vcf.gz (Ideal layout), fall back to {data_name}.vcf.gz.
resolve_ginc_vcf() {
    local dir="$1"
    local name="$2"
    local cand
    for cand in \
        "${dir%/}/${name}.imputed.vcf.gz" \
        "${dir%/}/${name}.vcf.gz"
    do
        if [[ -f "$cand" ]]; then
            echo "$cand"
            return 0
        fi
    done
    # Default expected Ideal path (may be missing — caller skips).
    echo "${dir%/}/${name}.imputed.vcf.gz"
}

# Resolve baseline VCF next to ginc/: {data_name}.vcf.gz
resolve_baseline_vcf() {
    local phase_dir="$1"
    local name="$2"
    echo "${phase_dir%/}/${name}.vcf.gz"
}

if [[ ! -f "$IMPUTATION_ACCURACY_CALCULATOR" ]]; then
    echo "ERROR: calculator not found: ${IMPUTATION_ACCURACY_CALCULATOR}" >&2
    exit 2
fi
if [[ ! -f "$wgs_vcf" ]]; then
    echo "ERROR: WGS VCF not found: ${wgs_vcf}" >&2
    exit 2
fi

ensure_index "$wgs_vcf"

echo "--- Imputation Evaluation ---"
echo "WGS VCF:       ${wgs_vcf}"
echo "Chromosome:    ${chromosome:-"(unset)"}"
echo "Benchmark:     ${IMPUTATION_ACCURACY_CALCULATOR}"
echo "Metric basis:  ${GINC_BENCH_METRIC_BASIS}"
echo "Device:        ${GINC_BENCH_DEVICE}"
echo "----------------------------------"

# ---------------------------------------------------------------------------
# Batch: -root_dir × tools × phasing (baseline + nested ginc/)
# ---------------------------------------------------------------------------
if [[ -n "$root_dir" ]]; then
    if [[ -z "$data_name" ]]; then
        echo "Error: -data_name required with -root_dir."
        usage
    fi
    root_dir="${root_dir%/}"
    if [[ ! -d "$root_dir" ]]; then
        echo "ERROR: -root_dir not a directory: ${root_dir}" >&2
        exit 2
    fi

    echo "Mode:          batch (-root_dir)"
    echo "Root:          ${root_dir}"
    echo "data_name:     ${data_name}"
    echo "Tools:         ${tools[*]}"
    echo "Phasing:       ${phasing_tools[*]}"
    echo "----------------------------------"

    n_ok=0
    n_skip=0
    for tool in "${tools[@]}"; do
        for phasing in "${phasing_tools[@]}"; do
            phase_dir="${root_dir}/${tool}/${phasing}"
            ginc_subdir="${phase_dir}/ginc"

            base_vcf="$(resolve_baseline_vcf "$phase_dir" "$data_name")"
            if [[ -f "$base_vcf" ]]; then
                evaluate_one "baseline ${tool}/${phasing}" "$base_vcf"
                n_ok=$((n_ok + 1))
            else
                echo "[SKIP] baseline ${tool}/${phasing}: missing ${base_vcf}"
                n_skip=$((n_skip + 1))
            fi

            if [[ -d "$ginc_subdir" ]]; then
                gv="$(resolve_ginc_vcf "$ginc_subdir" "$data_name")"
                if [[ -f "$gv" ]]; then
                    evaluate_one "ginc ${tool}/${phasing}" "$gv"
                    n_ok=$((n_ok + 1))
                else
                    echo "[SKIP] ginc ${tool}/${phasing}: missing ${gv}"
                    n_skip=$((n_skip + 1))
                fi
            else
                echo "[SKIP] ginc ${tool}/${phasing}: no ginc/ directory"
                n_skip=$((n_skip + 1))
            fi
        done
    done

    echo "--- Batch evaluation finished (scored=${n_ok}, skipped=${n_skip}) ---"
    exit 0
fi

# ---------------------------------------------------------------------------
# Single: explicit -ginc_vcf OR (-ginc_dir + -data_name)
# ---------------------------------------------------------------------------
if [[ -z "$ginc_vcf" ]]; then
    if [[ -z "$ginc_dir" || -z "$data_name" ]]; then
        echo "Error: need -root_dir, or -ginc_vcf, or (-ginc_dir and -data_name)."
        usage
    fi
    ginc_vcf="$(resolve_ginc_vcf "$ginc_dir" "$data_name")"
fi

echo "Mode:          single"
echo "GINC VCF:      ${ginc_vcf}"

if [[ ! -f "$ginc_vcf" ]]; then
    echo "ERROR: GINC imputed VCF not found: ${ginc_vcf}" >&2
    exit 2
fi

if [[ "$also_baseline" -eq 1 || -n "$base_dir" ]]; then
    # Parent of ginc/ holds baseline {data_name}.vcf.gz
    parent_dir=""
    if [[ -n "$base_dir" ]]; then
        parent_dir="${base_dir%/}"
    elif [[ -n "$ginc_dir" ]]; then
        parent_dir="$(dirname "${ginc_dir%/}")"
    else
        parent_dir="$(dirname "$(dirname "$ginc_vcf")")"
    fi
    if [[ -n "$data_name" ]]; then
        baseline_vcf="$(resolve_baseline_vcf "$parent_dir" "$data_name")"
        evaluate_one "baseline" "$baseline_vcf"
    fi
fi

evaluate_one "ginc" "$ginc_vcf"

echo "--- GINC imputation evaluation finished ---"
# Optional CLI flags retained for compatibility with callers that may set them.
: "${tools_set}" "${phasing_set}"
