#!/bin/bash
# Job C — optional: compare GINC imputed R² vs Beagle (needs WGS truth VCF).
# Not part of the MLM product pipeline (default GINC_MLM_RUN_JOB_C=0).
# Paths come from arguments / env (no dataset hard-coding).
#
# Preferred (paths from -data_path / -chip_path / env — no magic truth.vcf.gz):
#   bash run_mlm_job_c_r2.sh \
#     -data_path "$DATA_PATH" \
#     -data_name "$DATA_NAME" \
#     -chip_path "$CHIP_PATH" \
#     -output_dir "${DATA_PATH}/mlm_job_c_r2/"
# Explicit WGS/Beagle still work: -wgs_vcf / -beagle_imputed_vcf / GINC_WGS_VCF.
#
# Legacy evaluation.sh passthrough (optional):
#   bash run_mlm_job_c_r2.sh --legacy-eval \
#     -wgs_vcf ... -base_dir ... -file_prefix ... -chromosome chr19
#
# Env overrides: GINC_IMPUTED_VCF, BEAGLE_IMPUTED_VCF,
#   GINC_JOB_C_IMPUTE5_VCF, GINC_JOB_C_MINIMAC_VCF (optional baselines),
#   IMPUTATION_ACCURACY_CALCULATOR, EVAL_SCRIPT,
#   GINC_BENCH_METRIC_BASIS (haplotype|dosage), GINC_BENCH_DEVICE (auto|cpu|cuda|numpy)

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<EOF
Usage: $0 [path options]

Direct compare (recommended after MLM finetune):
  -data_path <dir>           ginc.sh -data_path (trailing slash optional)
  -data_name <name>          ginc.sh -data_name
  -chip_path <path>          chip VCF; WGS default = unmasked sibling (strip _masked)
  -ginc_imputed_vcf <path>   override; default: \${data_path}/ginc/\${data_name}.imputed.vcf.gz
  -beagle_imputed_vcf <path> override Beagle imputed VCF (required baseline)
  -impute5_imputed_vcf <path> optional Impute5 imputed VCF
  -minimac_imputed_vcf <path> optional Minimac imputed VCF
  -output_dir <dir>          write per-tool result TSVs here (created if missing)

Legacy:
  --legacy-eval              forward remaining args to evaluation.sh
  -base_dir -file_prefix -chromosome   (evaluation.sh convention)

Env: GINC_IMPUTED_VCF, BEAGLE_IMPUTED_VCF,
     GINC_JOB_C_IMPUTE5_VCF, GINC_JOB_C_MINIMAC_VCF (optional),
     IMPUTATION_ACCURACY_CALCULATOR
EOF
}

legacy_eval=0
wgs_vcf=""
data_path=""
data_name=""
chip_path=""
ginc_vcf=""
beagle_vcf=""
impute5_vcf=""
minimac_vcf=""
output_dir=""
legacy_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --legacy-eval) legacy_eval=1; shift ;;
    -wgs_vcf) wgs_vcf="${2:-}"; shift 2 ;;
    -data_path) data_path="${2%/}"; shift 2 ;;
    -data_name) data_name="${2:-}"; shift 2 ;;
    -chip_path) chip_path="${2:-}"; shift 2 ;;
    -ginc_imputed_vcf) ginc_vcf="${2:-}"; shift 2 ;;
    -beagle_imputed_vcf) beagle_vcf="${2:-}"; shift 2 ;;
    -impute5_imputed_vcf) impute5_vcf="${2:-}"; shift 2 ;;
    -minimac_imputed_vcf) minimac_vcf="${2:-}"; shift 2 ;;
    -output_dir) output_dir="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
      if [[ "$legacy_eval" -eq 1 ]]; then
        legacy_args+=("$1")
        shift
      else
        echo "Unknown argument: $1" >&2
        usage
        exit 2
      fi
      ;;
  esac
done

if [[ "$legacy_eval" -eq 1 ]]; then
  EVAL_SCRIPT="${EVAL_SCRIPT:-$SCRIPT_DIR/evaluation.sh}"
  if [[ ! -f "$EVAL_SCRIPT" ]]; then
    echo "ERROR: evaluation script not found: $EVAL_SCRIPT" >&2
    exit 2
  fi
  echo "Job C (legacy): R² via $EVAL_SCRIPT"
  bash "$EVAL_SCRIPT" -wgs_vcf "$wgs_vcf" "${legacy_args[@]}"
  echo "Job C finished. Confirm mean r2(GINC) > mean r2(Beagle) in per-sample results."
  exit 0
fi

RESOLVE_PY="$SCRIPT_DIR/ginc/resolve_mlm_job_c_paths.py"
if [[ ! -f "$RESOLVE_PY" ]]; then
  echo "ERROR: missing $RESOLVE_PY" >&2
  exit 2
fi
JOB_C_ENV="${JOB_C_ENV:-$SCRIPT_DIR/logs/mlm_job_c.env}"
python3 "$RESOLVE_PY" \
  --data-path "${data_path}" \
  --data-name "${data_name}" \
  --chip-path "${chip_path}" \
  --wgs-vcf "${wgs_vcf}" \
  --beagle-vcf "${beagle_vcf}" \
  --ginc-vcf "${ginc_vcf}" \
  --write-env "$JOB_C_ENV" \
  --require-inputs \
  --require-ginc \
  || exit 2
# shellcheck disable=SC1090
source "$JOB_C_ENV"
wgs_vcf="${GINC_WGS_VCF}"
beagle_vcf="${BEAGLE_IMPUTED_VCF}"
ginc_vcf="${GINC_IMPUTED_VCF}"
COMPARE="${IMPUTATION_ACCURACY_CALCULATOR}"
# Optional multi-baseline (CLI wins, then env, then convention under data_path).
# Missing → skip; never invent scores. No hard-coded cohort names in defaults.
if [[ -z "$impute5_vcf" ]]; then
  impute5_vcf="${GINC_JOB_C_IMPUTE5_VCF:-}"
fi
if [[ -z "$minimac_vcf" ]]; then
  minimac_vcf="${GINC_JOB_C_MINIMAC_VCF:-}"
fi
if [[ -z "$impute5_vcf" && -n "${data_path:-}" && -n "${data_name:-}" ]]; then
  for _ph in beagle eagle shapeit; do
    _cand="${data_path}/impute/${_ph}/${data_name}.imputed.vcf.gz"
    if [[ -f "${_cand}" ]]; then
      impute5_vcf="${_cand}"
      echo "Job C Impute5=auto ${_cand}"
      break
    fi
  done
  unset _ph _cand || true
fi
if [[ -z "$minimac_vcf" && -n "${data_path:-}" && -n "${data_name:-}" ]]; then
  for _ph in beagle eagle shapeit; do
    _cand="${data_path}/minimac/${_ph}/${data_name}.imputed.vcf.gz"
    if [[ -f "${_cand}" ]]; then
      minimac_vcf="${_cand}"
      echo "Job C Minimac=auto ${_cand}"
      break
    fi
  done
  unset _ph _cand || true
fi
if [[ ! -f "$COMPARE" ]]; then
  echo "ERROR: compare script not found: $COMPARE" >&2
  exit 2
fi
echo "Job C WGS=$wgs_vcf"
echo "Job C Beagle=$beagle_vcf"
echo "Job C GINC=$ginc_vcf"
if [[ -n "$impute5_vcf" && -f "$impute5_vcf" ]]; then
  echo "Job C Impute5=$impute5_vcf"
else
  echo "Job C Impute5=MISSING (set GINC_JOB_C_IMPUTE5_VCF or -impute5_imputed_vcf)"
  impute5_vcf=""
fi
if [[ -n "$minimac_vcf" && -f "$minimac_vcf" ]]; then
  echo "Job C Minimac=$minimac_vcf"
else
  echo "Job C Minimac=MISSING (set GINC_JOB_C_MINIMAC_VCF or -minimac_imputed_vcf)"
  minimac_vcf=""
fi
echo "JOB_C_NOTE=GATE_GO_DOES_NOT_IMPLY_JOB_C_GO"
echo "Job C compare=$COMPARE"

if [[ -z "$output_dir" ]]; then
  if [[ -n "$data_path" ]]; then
    output_dir="${data_path}/mlm_job_c_r2"
  else
    output_dir="${SCRIPT_DIR}/mlm_job_c_r2"
  fi
fi
mkdir -p "$output_dir"

run_one() {
  local tool="$1"
  local imputed="$2"
  local out_s="${output_dir}/${tool}_per_sample_results.txt"
  local out_v="${output_dir}/${tool}_per_variant_results.txt"
  if [[ ! -f "$imputed" ]]; then
    echo "ERROR: imputed VCF missing for ${tool}: $imputed" >&2
    return 1
  fi
  echo "--- Job C: ${tool} ---"
  echo "  imputed: $imputed"
  BENCH_EXTRA=()
  if [[ "$(basename "$COMPARE")" == "ginc_imputation_bench.py" ]]; then
    # Ideal Job C scores diploid DS (tools). Prefer_DS default 1 → dosage
    # unless GINC_BENCH_METRIC_BASIS is set explicitly.
    if [[ "${GINC_JOB_C_PREFER_DS:-1}" == "1" ]]; then
      _basis="${GINC_BENCH_METRIC_BASIS:-dosage}"
    else
      _basis="${GINC_BENCH_METRIC_BASIS:-haplotype}"
    fi
    BENCH_EXTRA+=(--metric-basis "${_basis}" --device "${GINC_BENCH_DEVICE:-auto}")
    # Same core as AF bins: smoke TRAIN_POS buffer flanks must not dilute mean.
    if [[ -n "${GINC_JOB_C_BP_WINDOWS:-}" && "${GINC_JOB_C_BP_WINDOWS}" != "0" ]]; then
      BENCH_EXTRA+=(--windows "${GINC_JOB_C_BP_WINDOWS}")
    fi
  fi
  python3 "$COMPARE" \
    --imputed "$imputed" \
    --wgs "$wgs_vcf" \
    --sout "$out_s" \
    --vout "$out_v" \
    "${BENCH_EXTRA[@]}"
  echo "  sample results: $out_s"
}

run_one ginc "$ginc_vcf"
run_one beagle5.5 "$beagle_vcf"
# Optional baselines: present VCF only (do not invent scores / fake PASS).
if [[ -n "$impute5_vcf" ]]; then
  run_one impute5 "$impute5_vcf" || echo "WARNING: Impute5 Job C bench failed (continuing)"
fi
if [[ -n "$minimac_vcf" ]]; then
  run_one minimac "$minimac_vcf" || echo "WARNING: Minimac Job C bench failed (continuing)"
fi

# --- Sample/variant aggregates: dosage R² + IQS (Beagle required; extras diagnostic) ---
python3 - "$output_dir" <<'PY'
import sys
from pathlib import Path

import pandas as pd

out = Path(sys.argv[1])
preferred = ("ginc", "beagle5.5", "impute5", "minimac")


def _mean(df, col):
    if col not in df.columns:
        return float("nan")
    return float(pd.to_numeric(df[col], errors="coerce").mean())


def _fmt(x):
    return "nan" if x != x else f"{x:.6f}"


found_s = {}
for p in sorted(out.glob("*_per_sample_results.txt")):
    tool = p.name[: -len("_per_sample_results.txt")]
    found_s[tool] = p
found_v = {}
for p in sorted(out.glob("*_per_variant_results.txt")):
    tool = p.name[: -len("_per_variant_results.txt")]
    found_v[tool] = p

tools = [t for t in preferred if t in found_s or t in found_v]
tools += sorted(set(found_s) | set(found_v) - set(tools))

rows = {}
print("\n=== Job C aggregates (r2 / IQS) ===")
for tool in tools:
    ps = found_s.get(tool)
    pv = found_v.get(tool)
    r2_s = r2_v = iqs = float("nan")
    if ps is not None:
        dfs = pd.read_csv(ps, sep="\t")
        # Print as r2; prefer dosage_r2 column when present.
        r2_s = _mean(dfs, "dosage_r2")
        if r2_s != r2_s:
            r2_s = _mean(dfs, "r2")
    if pv is not None:
        dfv = pd.read_csv(pv, sep="\t")
        r2_v = _mean(dfv, "dosage_r2")
        if r2_v != r2_v:
            r2_v = _mean(dfv, "r2")
        iqs = _mean(dfv, "IQS")
    rows[tool] = {"r2": r2_s, "IQS": iqs, "r2_variant": r2_v}
    print(
        f"  {tool}: r2(sample/variant)={_fmt(r2_s)}/{_fmt(r2_v)} "
        f"IQS={_fmt(iqs)}"
    )

if "ginc" in rows and "beagle5.5" in rows:
    for key, label in (("r2", "r2"), ("IQS", "IQS")):
        a, b = rows["ginc"][key], rows["beagle5.5"][key]
        if a == a and b == b:
            delta = a - b
            verdict = "PASS" if delta > 0 else "FAIL"
            print(f"  delta(ginc-beagle) {label}={delta:+.6f} -> {verdict}")
else:
    print("WARNING: could not compare ginc vs beagle (missing results).")
for basel in ("impute5", "minimac"):
    if "ginc" in rows and basel in rows:
        for key in ("r2", "IQS"):
            a, b = rows["ginc"][key], rows[basel][key]
            if a == a and b == b:
                print(f"  delta(ginc-{basel}) {key}={a - b:+.6f} (diagnostic mean)")
PY

# --- Ideal-Impute: AF-bin site R² (rare GO) ---
AF_BINS="${GINC_JOB_C_AF_BINS:-0,0.001,0.005,0.01,0.05,0.2,0.5}"
AF_PY="$SCRIPT_DIR/ginc/baseline_af_site_r2.py"
CMP_AF_PY="$SCRIPT_DIR/ginc/compare_af_site_r2_tools.py"
sample_rc=0
rare_rc=0

if [[ -f "$AF_PY" ]]; then
  # Score AF bins on Job C core when set (smoke TRAIN_POS includes IMPUTE
  # buffer flanks; rare bins must not dilute on edge effects).
  AF_WIN_ARGS=()
  if [[ -n "${GINC_JOB_C_BP_WINDOWS:-}" && "${GINC_JOB_C_BP_WINDOWS}" != "0" ]]; then
    AF_WIN_ARGS+=(--windows "${GINC_JOB_C_BP_WINDOWS}")
  fi
  echo "=== Job C AF-bin site R² (bins=${AF_BINS} windows=${GINC_JOB_C_BP_WINDOWS:-all}) ==="
  python3 "$AF_PY" \
    --imputed "$ginc_vcf" \
    --wgs "$wgs_vcf" \
    --out "${output_dir}/ginc_af_site_r2.tsv" \
    --af-bins "$AF_BINS" \
    "${AF_WIN_ARGS[@]}" || sample_rc=1
  python3 "$AF_PY" \
    --imputed "$beagle_vcf" \
    --wgs "$wgs_vcf" \
    --out "${output_dir}/beagle5.5_af_site_r2.tsv" \
    --af-bins "$AF_BINS" \
    "${AF_WIN_ARGS[@]}" || sample_rc=1
  if [[ -n "$impute5_vcf" ]]; then
    python3 "$AF_PY" \
      --imputed "$impute5_vcf" \
      --wgs "$wgs_vcf" \
      --out "${output_dir}/impute5_af_site_r2.tsv" \
      --af-bins "$AF_BINS" \
      "${AF_WIN_ARGS[@]}" || echo "WARNING: Impute5 AF-bin Job C failed"
  fi
  if [[ -n "$minimac_vcf" ]]; then
    python3 "$AF_PY" \
      --imputed "$minimac_vcf" \
      --wgs "$wgs_vcf" \
      --out "${output_dir}/minimac_af_site_r2.tsv" \
      --af-bins "$AF_BINS" \
      "${AF_WIN_ARGS[@]}" || echo "WARNING: Minimac AF-bin Job C failed"
  fi
  compare_rc=0
  if [[ -f "$CMP_AF_PY" ]]; then
    python3 "$CMP_AF_PY" \
      --ginc "${output_dir}/ginc_af_site_r2.tsv" \
      --beagle "${output_dir}/beagle5.5_af_site_r2.tsv" \
      || compare_rc=$?
  else
    echo "WARNING: missing $CMP_AF_PY"
    compare_rc=2
  fi
else
  echo "WARNING: missing $AF_PY — skip AF-bin Job C"
  compare_rc=2
fi

# Optional error/eval bp windows (default chr7 102–105 Mb)
WIN_PY="$SCRIPT_DIR/ginc/baseline_window_site_r2.py"
BP_WINDOWS="${GINC_JOB_C_BP_WINDOWS:-chr7:102000000-105000000}"
if [[ -f "$WIN_PY" && -n "$BP_WINDOWS" && "$BP_WINDOWS" != "0" ]]; then
  echo "=== Job C bp-window site R² (${BP_WINDOWS}) ==="
  python3 "$WIN_PY" \
    --imputed "$ginc_vcf" --wgs "$wgs_vcf" \
    --out "${output_dir}/ginc_window_site_r2.tsv" \
    --windows "$BP_WINDOWS" || true
  python3 "$WIN_PY" \
    --imputed "$beagle_vcf" --wgs "$wgs_vcf" \
    --out "${output_dir}/beagle5.5_window_site_r2.tsv" \
    --windows "$BP_WINDOWS" || true
  if [[ -n "$impute5_vcf" ]]; then
    python3 "$WIN_PY" \
      --imputed "$impute5_vcf" --wgs "$wgs_vcf" \
      --out "${output_dir}/impute5_window_site_r2.tsv" \
      --windows "$BP_WINDOWS" || true
  fi
  if [[ -n "$minimac_vcf" ]]; then
    python3 "$WIN_PY" \
      --imputed "$minimac_vcf" --wgs "$wgs_vcf" \
      --out "${output_dir}/minimac_window_site_r2.tsv" \
      --windows "$BP_WINDOWS" || true
  fi
fi

# Propagate identity / qc_mask from the parent Ideal/MLM log when present
# (I8 / C-F5). Env wins; do not invent Beagle-win CI.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  for _cand in \
    "${SCRIPT_DIR}/logs/ginc_ideal_refine_qc_${SLURM_JOB_ID}.out" \
    "${SCRIPT_DIR}/logs/ginc_ideal_mild_d_${SLURM_JOB_ID}.out" \
    "${SCRIPT_DIR}/logs/ginc_ideal_fast_${SLURM_JOB_ID}.out" \
    "${SCRIPT_DIR}/logs/ginc_ideal_impute_${SLURM_JOB_ID}.out" \
    "${SCRIPT_DIR}/logs/ginc_ideal_train_${SLURM_JOB_ID}.out" \
    "${SCRIPT_DIR}/logs/ginc_mlm_${SLURM_JOB_ID}.out"
  do
    if [[ -f "${_cand}" ]]; then
      _qc="$(grep -Eo 'MLM B1 export qc_mask cells=[0-9]+' "${_cand}" | tail -n1 | grep -Eo '[0-9]+$' || true)"
      if [[ -n "${_qc}" && -z "${GINC_EXPORT_QC_CELLS:-}" ]]; then
        export GINC_EXPORT_QC_CELLS="${_qc}"
      fi
      # Prefer final Patch GT OK over early stdlib/self-test identity lines.
      _last_ok="$(grep -E 'Patch GT OK:' "${_cand}" | tail -n1 || true)"
      if [[ -n "${_last_ok}" ]]; then
        _qc_hap="$(echo "${_last_ok}" | grep -Eo '[0-9]+ qc hap cells' | head -n1 | grep -Eo '^[0-9]+' || true)"
        _dos="$(echo "${_last_ok}" | grep -Eo '[0-9]+ GT dosages changed' | head -n1 | grep -Eo '^[0-9]+' || true)"
        if [[ "${_qc_hap:-0}" -gt 0 || "${_dos:-0}" -gt 0 ]]; then
          export GINC_EXPORT_IDENTITY=0
        elif [[ -z "${GINC_EXPORT_IDENTITY:-}" ]]; then
          export GINC_EXPORT_IDENTITY=1
        fi
      elif grep -Eq 'identity export \(template|qc_mask empty' "${_cand}"; then
        export GINC_EXPORT_IDENTITY="${GINC_EXPORT_IDENTITY:-1}"
      fi
      _ph="$(grep -Eo 'rare cover p_hat=[0-9.eE+-]+' "${_cand}" | tail -n1 | sed 's/.*p_hat=//' || true)"
      if [[ -n "${_ph}" && -z "${GINC_COVER_P_HAT:-}" ]]; then
        export GINC_COVER_P_HAT="${_ph}"
      fi
      break
    fi
  done
fi
echo "JOB_C_EXPORT_QC_CELLS=${GINC_EXPORT_QC_CELLS:-unset} IDENTITY=${GINC_EXPORT_IDENTITY:-0} P_HAT=${GINC_COVER_P_HAT:-unset}"

# score_ideal_job_c is the authoritative rare GO (same ε / n≥1 as Ideal).
# compare_af_site_r2_tools is diagnostic; a compare FAIL must not override PASS.
SCORE_PY="$SCRIPT_DIR/ginc/score_ideal_job_c.py"
if [[ -f "$SCORE_PY" ]]; then
  echo "=== Ideal Job C stratified score (JOB_C_* channel) ==="
  score_rc=0
  python3 "$SCORE_PY" --dir "${output_dir}" || score_rc=$?
  rare_rc=$score_rc
  if [[ "$score_rc" -eq 0 && "${compare_rc:-0}" -ne 0 ]]; then
    echo "NOTE: compare_af diagnostic rc=${compare_rc} (score PASS is authoritative)"
  fi
  if [[ -f "$SCRIPT_DIR/ginc/i8_i10_ops.py" ]]; then
    _rare_tag="FAIL"
    [[ "$score_rc" -eq 0 ]] && _rare_tag="PASS"
    python3 "$SCRIPT_DIR/ginc/i8_i10_ops.py" --phase job_c \
      --rare-go "${_rare_tag}" \
      ${GINC_EXPORT_QC_CELLS:+--qc-cells "${GINC_EXPORT_QC_CELLS}"} \
      ${GINC_COVER_P_HAT:+--p-cover "${GINC_COVER_P_HAT}"} \
      $([ "${GINC_EXPORT_IDENTITY:-0}" = "1" ] && echo --identity-export) \
      || true
  fi
elif [[ "${compare_rc:-0}" -ne 0 ]]; then
  rare_rc=$compare_rc
fi

# Prefer rare-bin verdict for Ideal-Impute; fall back to sample mean if AF skip.
if [[ "$rare_rc" -eq 0 ]]; then
  exit 0
fi
if [[ "$rare_rc" -eq 1 ]]; then
  exit 1
fi
# AF compare unavailable: use sample mean
python3 - "$output_dir" <<'PY'
import sys
from pathlib import Path
import pandas as pd
out = Path(sys.argv[1])
rows = {}
for tool, fname in (("ginc", "ginc_per_sample_results.txt"), ("beagle5.5", "beagle5.5_per_sample_results.txt")):
    p = out / fname
    if p.is_file():
        df = pd.read_csv(p, sep="\t")
        if "r2" in df.columns:
            rows[tool] = float(df["r2"].mean())
if "ginc" in rows and "beagle5.5" in rows:
    sys.exit(0 if rows["ginc"] > rows["beagle5.5"] else 1)
sys.exit(2)
PY
