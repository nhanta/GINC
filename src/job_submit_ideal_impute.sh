#!/bin/bash
#SBATCH --account=def-miktiger
#SBATCH -J GINC_IdealImpute
#SBATCH -o logs/ginc_ideal_impute_%j.out
#SBATCH -e logs/ginc_ideal_impute_%j.err
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
# Host OOM (2026-09-14): mem=128G + 4 GPU workers + LD_MERGE K=2048 →
# Slurm oom_kill ×4 / worker exit=-9 after gather_chunk. Prefer-DS needs headroom.
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#
# Ideal-Impute Alliance one-shot: set paths/knobs here, then:
#
#   cd src && sbatch job_submit_ideal_impute.sh
#
# Walltime 8h: GAsP smoke auto-sets TRAIN_POS (3 Mb core + IMPUTE BUFFER
# flanks). Job 21017628 hit 2h TIME LIMIT on full-chr B1. Override with
#   GINC_TRAIN_POS_WINDOW=chr19:START-END sbatch --time=2:00:00 …
# Full A1+B1 Prefer-DS emit (MLM→emission coupling removed; EMIT_SCALE ignored):
#   GINC_MLM_FULL_CONFIRM=1 sbatch --time=12:00:00 …
#
# After MLM/Job C: GINC_RUN_EVAL=1 (default) runs evaluation.sh on
#   ${GINC_DATA_PATH}/ginc/${GINC_DATA_NAME}.imputed.vcf.gz vs GINC_WGS_VCF.
# Post-train eval scores the experiment region: GINC_EVAL_BP_WINDOWS if set,
# else GINC_TRAIN_POS_WINDOW (e.g. 20 kb extract), else all shared sites.
# Does NOT use GINC_JOB_C_BP_WINDOWS (narrower Job C core).
# Disable: GINC_RUN_EVAL=0 sbatch …
#
# No long export list on the CLI. Override any default by exporting
# GINC_* before sbatch (env wins over the values below).
#
set -euo pipefail
# Force diagnostics into Slurm .out/.err even on early exit.
echo "=== Ideal-Impute job start jobid=${SLURM_JOB_ID:-local} pwd=$(pwd) SUBMIT=${SLURM_SUBMIT_DIR:-unset} ==="
echo "=== Ideal-Impute job start jobid=${SLURM_JOB_ID:-local} pwd=$(pwd) SUBMIT=${SLURM_SUBMIT_DIR:-unset} ===" >&2

# Login nodes / Git-Bash may only expose python3; Alliance modules often use python.
# WSL often only sees Windows python.exe when Python311 is on PATH.
if [[ -z "${GINC_PYTHON:-}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    GINC_PYTHON=python3
  elif command -v python >/dev/null 2>&1; then
    GINC_PYTHON=python
  elif command -v python.exe >/dev/null 2>&1; then
    GINC_PYTHON=python.exe
  else
    GINC_PYTHON=python3
  fi
fi
export GINC_PYTHON
ginc_py() { "${GINC_PYTHON}" "$@"; }

# Stay under SLURM_SUBMIT_DIR (cd src && sbatch …). Never dirname(BASH_SOURCE):
# that is the Slurm spool copy — not writable → mkdir logs → Permission denied,
# and job_submit_mlm.sh is missing there.
if [[ -n "${GINC_SRC:-}" && -f "${GINC_SRC}/job_submit_mlm.sh" ]]; then
  ROOT="${GINC_SRC}"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "${SLURM_SUBMIT_DIR}/job_submit_mlm.sh" ]]; then
  ROOT="${SLURM_SUBMIT_DIR}"
elif [[ -f job_submit_mlm.sh ]]; then
  ROOT="$(pwd)"
elif [[ -f src/job_submit_mlm.sh ]]; then
  ROOT="$(pwd)/src"
else
  echo "ERROR: job_submit_mlm.sh not found (pwd=$(pwd) SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset})" >&2
  echo "Hint: cd src && sbatch job_submit_ideal_impute.sh" >&2
  exit 1
fi
cd "${ROOT}"
if [[ ! -w "${ROOT}" ]]; then
  echo "ERROR: ROOT not writable: ${ROOT}" >&2
  exit 1
fi
mkdir -p logs
# Per-data_path flock is acquired after GINC_DATA_PATH is absolutized (below).
echo "=== Ideal-Impute wrapper cwd=${ROOT} ==="
# Belt-and-suspenders Round5 drop-in (same path as job_submit_ideal_train.sh).
# Covers stale train-wrapper spool copies that never sourced ideal_train.env.
_env_file="${GINC_IDEAL_ENV_FILE:-}"
if [[ -z "${_env_file}" && -f "${ROOT}/logs/ideal_train.env" ]]; then
  _env_file="${ROOT}/logs/ideal_train.env"
fi
if [[ -n "${_env_file}" && -f "${_env_file}" ]]; then
  echo "=== Ideal-Impute: sourcing env file ${_env_file} ==="
  # shellcheck disable=SC1090
  source "${_env_file}"
fi
unset _env_file || true

# ---------------------------------------------------------------------------
# Dataset — same Alliance layout as job_submit.sh / job_submit_mlm.sh (GAsP).
# Override any path with GINC_* / BEAGLE_* before sbatch.
# Fallback: HGDP (if WGS present) → data/example.
# ---------------------------------------------------------------------------
_pick_first_file() {
  local p
  for p in "$@"; do
    if [[ -f "${p}" ]]; then
      echo "${p}"
      return 0
    fi
    if [[ -f "${ROOT}/${p}" ]]; then
      echo "${p}"
      return 0
    fi
  done
  echo "${1}"
  return 1
}

_pick_first_dir() {
  local p
  for p in "$@"; do
    if [[ -d "${p}" ]]; then
      echo "${p}"
      return 0
    fi
    if [[ -d "${ROOT}/${p}" ]]; then
      echo "${p}"
      return 0
    fi
  done
  echo "${1}"
  return 1
}

# Detect which tree is available (GAsP first — matches job_submit.sh lines 109–123).
_GASP_CHIP="../data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz"
_HGDP_CHIP="../data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz"
_HGDP_WGS="../data/HGDP/HGDP_chr7_50Kb.vcf.gz"
_EX_CHIP="../data/example/HGDP_chr7_50Kb_OMNI_missing.vcf.gz"

_DATASET=""
if [[ -z "${GINC_CHIP_PATH:-}" ]]; then
  if [[ -f "${_GASP_CHIP}" || -f "${ROOT}/${_GASP_CHIP}" ]]; then
    _DATASET="gasp"
  elif [[ (-f "${_HGDP_CHIP}" || -f "${ROOT}/${_HGDP_CHIP}") \
       && (-f "${_HGDP_WGS}" || -f "${ROOT}/${_HGDP_WGS}") ]]; then
    _DATASET="hgdp"
  elif [[ -f "${_EX_CHIP}" || -f "${ROOT}/${_EX_CHIP}" ]]; then
    _DATASET="example"
  else
    _DATASET="gasp"  # still emit GAsP paths in errors (cluster default)
  fi
else
  case "${GINC_CHIP_PATH}" in
    *GAsP*|*gasp*) _DATASET="gasp" ;;
    *HGDP*|*hgdp*|*example*) _DATASET="hgdp" ;;
    *) _DATASET="gasp" ;;
  esac
fi
echo "=== Ideal-Impute dataset layout=${_DATASET} ==="

if [[ "${_DATASET}" == "gasp" ]]; then
  # Exact same files as job_submit.sh refine / job_submit_mlm.sh.
  export GINC_DATA_PATH="${GINC_DATA_PATH:-../data/GAsP_chr19/beagle/beagle/}"
  export GINC_DATA_NAME="${GINC_DATA_NAME:-GAsP_chr19_10kb_omni_filled_tags.imputed}"
  export GINC_CHIP_PATH="${GINC_CHIP_PATH:-${_GASP_CHIP}}"
  export GINC_REF_PANEL="${GINC_REF_PANEL:-../data/GAsP_chr19/Ref_GAsP_chr19_10kb_omni_filled_tags.vcf.gz}"
  export GINC_GENETIC_MAP="${GINC_GENETIC_MAP:-../data/GAsP_chr19/GAsP_gen_map_chr19_10kb_omni.txt}"
  # Truth for Job C / benchmark (user): dense GAsP chr19 WGS, not the OMNI tags file.
  if [[ -z "${GINC_WGS_VCF:-}" ]]; then
    GINC_WGS_VCF="$(_pick_first_file \
      ../data/GAsP_chr19/GAsP_chr19_10kb.vcf.gz \
      ../data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags.vcf.gz)" || true
  fi
  if [[ -z "${BEAGLE_IMPUTED_VCF:-}" ]]; then
    BEAGLE_IMPUTED_VCF="$(_pick_first_file \
      ../data/GAsP_chr19/beagle/beagle/GAsP_chr19_10kb_omni_filled_tags.imputed.vcf.gz)" || true
  fi
  # chr19 — do NOT force chr7 Job C / train window.
  export GINC_JOB_C_BP_WINDOWS="${GINC_JOB_C_BP_WINDOWS:-0}"
elif [[ "${_DATASET}" == "hgdp" ]]; then
  export GINC_DATA_NAME="${GINC_DATA_NAME:-HGDP_chr7_50Kb_OMNI_missing}"
  export GINC_CHIP_PATH="${GINC_CHIP_PATH:-${_HGDP_CHIP}}"
  export GINC_REF_PANEL="${GINC_REF_PANEL:-../data/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz}"
  export GINC_GENETIC_MAP="${GINC_GENETIC_MAP:-../data/genetic_map_hg38_withX.txt}"
  export GINC_WGS_VCF="${GINC_WGS_VCF:-${_HGDP_WGS}}"
  export BEAGLE_IMPUTED_VCF="${BEAGLE_IMPUTED_VCF:-../data/HGDP/beagle/beagle/HGDP_chr7_50Kb_OMNI_missing.imputed.vcf.gz}"
  if [[ -z "${GINC_DATA_PATH:-}" ]]; then
    GINC_DATA_PATH="$(_pick_first_dir ../data/HGDP/)" || true
  fi
  export GINC_JOB_C_BP_WINDOWS="${GINC_JOB_C_BP_WINDOWS:-chr7:102000000-105000000}"
else
  export GINC_DATA_NAME="${GINC_DATA_NAME:-HGDP_chr7_50Kb_OMNI_missing}"
  export GINC_CHIP_PATH="${GINC_CHIP_PATH:-${_EX_CHIP}}"
  export GINC_REF_PANEL="${GINC_REF_PANEL:-../data/example/ref_HGDP_chr7_50Kb_OMNI.vcf.gz}"
  export GINC_GENETIC_MAP="${GINC_GENETIC_MAP:-../data/genetic_map_hg38_withX.txt}"
  export GINC_WGS_VCF="${GINC_WGS_VCF:-../data/example/HGDP_chr7_50Kb.vcf.gz}"
  export BEAGLE_IMPUTED_VCF="${BEAGLE_IMPUTED_VCF:-../data/example/HGDP_chr7_50Kb_OMNI_missing.imputed.vcf.gz}"
  export GINC_DATA_PATH="${GINC_DATA_PATH:-../data/example/}"
  export GINC_JOB_C_BP_WINDOWS="${GINC_JOB_C_BP_WINDOWS:-chr7:102000000-105000000}"
fi

export GINC_DATA_PATH
export GINC_CHIP_PATH
export GINC_REF_PANEL
export GINC_GENETIC_MAP
export GINC_WGS_VCF
export BEAGLE_IMPUTED_VCF
# Smoke site window only when Job C window is a real region (not 0).
if [[ -n "${GINC_JOB_C_BP_WINDOWS}" && "${GINC_JOB_C_BP_WINDOWS}" != "0" ]]; then
  export GINC_SMOKE_POS_WINDOW="${GINC_SMOKE_POS_WINDOW:-${GINC_JOB_C_BP_WINDOWS}}"
fi

# ---------------------------------------------------------------------------
# Ideal-Impute product switches (smoke first; full = GINC_MLM_FULL_CONFIRM=1)
# ---------------------------------------------------------------------------
export GINC_MLM_SMOKE="${GINC_MLM_SMOKE:-1}"
export GINC_IDEAL_IMPUTE="${GINC_IDEAL_IMPUTE:-1}"
export GINC_MLM_RUN_JOB_C="${GINC_MLM_RUN_JOB_C:-1}"
# Product default: train/emit on the full experiment extract. Opt-out
# GINC_IDEAL_FULL_PANEL=0 only for intentional smoke TRAIN_POS narrowing.
export GINC_IDEAL_FULL_PANEL="${GINC_IDEAL_FULL_PANEL:-1}"
# Round-4 theory contracts (I1-T / I3-OA / I5 / I9) — env wins; defaults in ginc.py.
# I1-T: chip_only | named_teacher | imputed_qc (Mode-I: no Beagle labels as targets).
export GINC_MLM_TARGET_KIND="${GINC_MLM_TARGET_KIND:-chip_only}"
# I5: Catalog H_W residual on refine when Ideal (empty → resolve from IDEAL_IMPUTE).
export GINC_HMM_CONSTRAINT_USE_HW="${GINC_HMM_CONSTRAINT_USE_HW:-}"
export GINC_HMM_COPY_WINDOW_TAU="${GINC_HMM_COPY_WINDOW_TAU:-1}"
# Stage~B H_W hinge OFF (theory L_sup only). Opt-in: GINC_HMM_CONSTRAINT_ENABLED=1.
export GINC_HMM_CONSTRAINT_ENABLED="${GINC_HMM_CONSTRAINT_ENABLED:-0}"
# I3-OA: beta_max + residual open → FAIL_INFEASIBLE (not GO).
export GINC_I3_OA_EPS="${GINC_I3_OA_EPS:-1e-3}"
# Ideal Stage~B product = theory L_sup: BCE(soft ã, X; M), no STE, no P-head.
# Legacy STE+P-head: THEORY_LSUP=0 TRAIN_SHARPEN=ste_hard PHEAD_BCE_SCALE=1.
export GINC_MLM_THEORY_LSUP="${GINC_MLM_THEORY_LSUP:-1}"
export GINC_MLM_PHEAD_BCE_SCALE="${GINC_MLM_PHEAD_BCE_SCALE:-0}"
export GINC_TRAIN_SHARPEN="${GINC_TRAIN_SHARPEN:-soft}"
export GINC_DONOR_SHARPEN="${GINC_DONOR_SHARPEN:-${GINC_TRAIN_SHARPEN}}"
# I8/I10 falsifiable ops lines in GATE/Job C scorers.
export GINC_I8_I10_OPS_LOG="${GINC_I8_I10_OPS_LOG:-1}"
# Post-run GINC haplotype bench (evaluation.sh → ginc_imputation_bench.py).
# Default on; disable: GINC_RUN_EVAL=0 sbatch job_submit_ideal_impute.sh
export GINC_RUN_EVAL="${GINC_RUN_EVAL:-1}"
# Empty → PREFER_DS below defaults dosage (Beagle/Minimac DS). Do not
# :-haplotype here: that sets the var and blocks :-dosage.
export GINC_BENCH_METRIC_BASIS="${GINC_BENCH_METRIC_BASIS-}"
export GINC_BENCH_DEVICE="${GINC_BENCH_DEVICE:-auto}"
# Smoke: Job C core is set above; TRAIN_POS expands by IMPUTE buffer after
# paths resolve (CHIP_HMM flanks). See smoke block after abs path resolve.

# LS / PBWT — Ideal-Impute defaults (override with export before sbatch).
# soft = Minimac/IMPUTE/Beagle DS (sum γ) on all gaps. rare_map kept for A/B
# (hard MAP on rare); with rare_mmse it matched soft on covered rare only.
export GINC_LS_DECODE_MODE="${GINC_LS_DECODE_MODE:-soft}"
# MAP among TopK rare carriers when cover holds. Compact A/B CO=1: mid-rare
# 0.26→0.10, mean 0.67→0.47 — keep off (wrong carrier over-call).
export GINC_LS_RARE_MAP_CARRIER_ONLY="${GINC_LS_RARE_MAP_CARRIER_ONLY:-0}"
export GINC_LS_MAP_SCALE="${GINC_LS_MAP_SCALE:-1}"
# Oxford Genetic_Map(cM) → Li–Stephens Morgans (not a product K/AF).
export GINC_LS_CM_PER_MORGAN="${GINC_LS_CM_PER_MORGAN:-100}"
# IMPUTE5: HMM on chip sites, interpolate γ to WGS (env; 0 = all-site FB).
export GINC_LS_CHIP_HMM="${GINC_LS_CHIP_HMM:-1}"
# bridge = LS α/β through flat-emit gaps (low-LD/MHC rare); linear = γ mix.
export GINC_LS_CHIP_HMM_INTERP="${GINC_LS_CHIP_HMM_INTERP:-bridge}"
export GINC_PBWT_RARE_REWARD_WEIGHT="${GINC_PBWT_RARE_REWARD_WEIGHT:-100}"
# Chip gaps never observe rare ALT — inject carriers + missing-locus rare bias.
# Default set after LOCAL_UNION: union/storeRare already place local carriers;
# replace-inject then evicts global chip-IBS (K leftover / mean R²).
# Fixed inject slots (overrides FRAC when set/non-empty). Matched-slot A/B H=512:
# K64×frac0.65≈42 slots; K↑ with same 42 slots lifts mid/ultra without the
# K96×frac0.65 dilution (hi-rare regress). Empty SLOTS → fall back to FRAC
# (bash `${VAR-42}` not `:-` so explicit empty is allowed).
export GINC_PBWT_RARE_INJECT_SLOTS="${GINC_PBWT_RARE_INJECT_SLOTS-42}"
# Fallback when SLOTS unset/empty: ~65% of K (legacy rare-first at K=64).
export GINC_PBWT_RARE_INJECT_FRAC="${GINC_PBWT_RARE_INJECT_FRAC:-0.65}"
# 0 = all rare sites in the block (was 1024 hard cap).
export GINC_PBWT_RARE_INJECT_MAX_SITES="${GINC_PBWT_RARE_INJECT_MAX_SITES:-0}"
# Prefer ultra-rare sites in set-cover (weight ∝ MAF^{-pow}); IBD chip-agree boost.
export GINC_PBWT_RARE_INJECT_MAF_POW="${GINC_PBWT_RARE_INJECT_MAF_POW:-1}"
export GINC_PBWT_RARE_INJECT_IBD="${GINC_PBWT_RARE_INJECT_IBD:-1}"
export GINC_PBWT_RARE_INJECT_IBD_SCALE="${GINC_PBWT_RARE_INJECT_IBD_SCALE:-1}"
# Local chip IBD window for inject scoring (0 = full typed chip). Default 64.
export GINC_PBWT_RARE_INJECT_IBD_RADIUS="${GINC_PBWT_RARE_INJECT_IBD_RADIUS:-64}"
# site_ibd optional (per-site IBD carrier); default setcover — hotspot R² unchanged.
export GINC_PBWT_RARE_INJECT_MODE="${GINC_PBWT_RARE_INJECT_MODE:-setcover}"
# Chip-mask missing bias (now live via pbwt_inject_chip_mask). Compact hotspot:
# MS=1 mean↑ but MAF[0.005–0.01] 0.23→0.07 — keep 0 for rare Job C.
export GINC_PBWT_RARE_MISSING_SCALE="${GINC_PBWT_RARE_MISSING_SCALE:-0}"
# Rare-first K (inject path): K128+slots42. LOCAL_UNION product default is off
# (lean rare cover uses inject + rare_slots); opt-in union=1 for storeRare leftover.
# K=128, K_max=768 → leftover 640 when union on (export smaller K_MAX if walltime-bound).
export GINC_PBWT_K_CHOSEN="${GINC_PBWT_K_CHOSEN:-128}"
export GINC_PBWT_K_GRID="${GINC_PBWT_K_GRID:-128,256,512,768}"
export GINC_PBWT_K_MAX="${GINC_PBWT_K_MAX:-768}"
# Cover bump still off (frac×K dilution hurt hi-rare; slots stay fixed at 42).
export GINC_PBWT_COVER_PI_STAR="${GINC_PBWT_COVER_PI_STAR:-0.25}"
export GINC_PBWT_COVER_AUTO_BUMP="${GINC_PBWT_COVER_AUTO_BUMP:-0}"
export GINC_PBWT_COVER_AUTO_BUMP_MAX="${GINC_PBWT_COVER_AUTO_BUMP_MAX:-1}"
# Keep rare-carrier panel for uncov (else uncov silently off).
export GINC_PANEL_REF_MAX_MB="${GINC_PANEL_REF_MAX_MB:-8192}"
# If LS VRAM tight: export GINC_MLM_EVAL_BATCH_SIZE=8
# Global chip-IBD TopK augment: mean↑ but MAF[0.005–0.01]↓ on hotspot — off by default.
export GINC_PBWT_IBD_AUGMENT_FRAC="${GINC_PBWT_IBD_AUGMENT_FRAC:-0}"
export GINC_PBWT_IBD_AUGMENT_MAF_POW="${GINC_PBWT_IBD_AUGMENT_MAF_POW:-1}"
# Gap emit bias: leave 0 by default — bias=2 with heavy inject crashed mean
# sample R² (~0.81→0.44) without lifting rare. Enable via env after Job C.
export GINC_LS_RARE_GAP_EMIT_BIAS="${GINC_LS_RARE_GAP_EMIT_BIAS:-0}"
# Prefer TopK rare carriers that match chip (IBD×carrier log-emit). Default 0:
# scale=2 hurt mid-rare/mean on hotspot vs uncover-only; enable after Job C tune.
export GINC_LS_RARE_CARRIER_IBD_EMIT_SCALE="${GINC_LS_RARE_CARRIER_IBD_EMIT_SCALE:-0}"
export GINC_LS_RARE_MAP_MAF_MAX="${GINC_LS_RARE_MAP_MAF_MAX:-0.01}"
# IBD-gated rare fill when TopK lacks carrier. Full-panel Job C (H~4k):
# MARGIN=0 → hundreds of weak flips, mean 0.94→0.88; soft tau=2 → mean 0.55.
# MARGIN>0 → 0 fills. Ideal default OFF; compact A/B may set =1.
export GINC_LS_RARE_UNCOV_FILL="${GINC_LS_RARE_UNCOV_FILL:-0}"
export GINC_LS_RARE_UNCOV_RADIUS="${GINC_LS_RARE_UNCOV_RADIUS:-64}"
# Ultra/rare band: 0 = full block IBD (hotspot: mid-rare 0.22→0.32, mean 0.75→0.85).
export GINC_LS_RARE_UNCOV_RADIUS_ULTRA="${GINC_LS_RARE_UNCOV_RADIUS_ULTRA:-0}"
export GINC_LS_RARE_UNCOV_MAF_ULTRA="${GINC_LS_RARE_UNCOV_MAF_ULTRA:-0.01}"
# Weight typed chip IBD by rare markers + proximity (sparse OMNI chip).
export GINC_LS_RARE_UNCOV_CHIP_MAF_POW="${GINC_LS_RARE_UNCOV_CHIP_MAF_POW:-1}"
export GINC_LS_RARE_UNCOV_DIST_POW="${GINC_LS_RARE_UNCOV_DIST_POW:-1}"
export GINC_LS_RARE_UNCOV_MARGIN="${GINC_LS_RARE_UNCOV_MARGIN:-0}"
# Soft dosage from IBD gap — hotspot A/B hurt mid-rare/mean; keep off.
export GINC_LS_RARE_UNCOV_SOFT="${GINC_LS_RARE_UNCOV_SOFT:-0}"
export GINC_LS_RARE_UNCOV_SOFT_TAU="${GINC_LS_RARE_UNCOV_SOFT_TAU:-1}"
# Rescue when TopK has a carrier but MAP stayed major. K96+slots42 A/B:
# RESCUE=1 MARGIN=0 mid/hi 0.35/0.34→0.40/0.40 (mean 0.79→0.77). Margin=2
# starved fills (2 calls) and hurt rare. Soft dosage crashed mean — keep off.
export GINC_LS_RARE_UNCOV_RESCUE="${GINC_LS_RARE_UNCOV_RESCUE:-1}"
# Empty: with MMSE, do not overwrite covered soft DS (HGDP A/B: RESCUE_COVERED=1
# mean 0.91→0.87). Export 1 only for MHC-style leftover experiments.
export GINC_LS_RARE_UNCOV_RESCUE_COVERED="${GINC_LS_RARE_UNCOV_RESCUE_COVERED-}"
# Full-block IBD only (MAF_ULTRA=0.01 + RADIUS_ULTRA=0). Split/local windows
# over-called (15k–22k minors, mean 0.22). Carrier bonus / nc quantile:
# default 0 / 1.0 (max non-carrier); raise via env after A/B.
export GINC_LS_RARE_UNCOV_CARRIER_BONUS="${GINC_LS_RARE_UNCOV_CARRIER_BONUS:-0}"
export GINC_LS_RARE_UNCOV_NC_QUANTILE="${GINC_LS_RARE_UNCOV_NC_QUANTILE:-1}"
# panel = max over all non-carriers (conservative). topk = only TopK donors
# as competitors. Ideal default topk: H≈1024 + HMM_VS_NC=0 hotspot mean
# 0.837→0.861 and ultra-rare ↑ (older K96 stack preferred panel — override).
export GINC_LS_RARE_UNCOV_NC_POOL="${GINC_LS_RARE_UNCOV_NC_POOL:-topk}"
# Append rare carriers (grow K) vs replace trailing slots. A/B: append did not
# beat replace on rare (K96+s42 replace still best mid). Default off.
export GINC_PBWT_RARE_INJECT_APPEND="${GINC_PBWT_RARE_INJECT_APPEND:-0}"
# Pre-LS TopK slot transplant (rare_map sees minor when PBWT missed carrier). Default off until A/B.
export GINC_LS_RARE_UNCOV_TRANSPLANT="${GINC_LS_RARE_UNCOV_TRANSPLANT:-0}"
# Extra LS states = chip-IBD rare carriers (Beagle/IMPUTE keep them in the HMM).
# Set after storeRare depth below so empty smoke follows GINC_PBWT_RARE_DEPTH.
# IMPUTE5 --buffer-region analog (launch_function.sh BUFFER around --r).
# SNP flanks per chunk; 0 = current non-overlap chunks. Job C still exports core.
# Empty = auto SNP flanks from map spacing × IMPUTE/smoke bp (cap=chunk_size).
# Export 0 to keep abutting chunks (old default).
export GINC_CHUNK_BUFFER_SITES="${GINC_CHUNK_BUFFER_SITES-}"
# Job C AF R²: prefer FORMAT/DS (Minimac/IMPUTE/Beagle). 0 = GT-only.
export GINC_JOB_C_PREFER_DS="${GINC_JOB_C_PREFER_DS:-1}"
# Sample-mean Job C / evaluation.sh: diploid DS (same as AF bins / tools).
if [[ "${GINC_JOB_C_PREFER_DS}" == "1" ]]; then
  export GINC_BENCH_METRIC_BASIS="${GINC_BENCH_METRIC_BASIS:-dosage}"
fi
# Smoke TRAIN_POS flanks in bp. Unset/empty → read BUFFER= from
# other_tools/launch_function.sh (no new number here). Export 0 to disable.
export GINC_SMOKE_BP_BUFFER="${GINC_SMOKE_BP_BUFFER-}"
# Resolve IMPUTE BUFFER early so full-chr chunk SNP flanks auto-enable when
# GINC_CHUNK_BUFFER_SITES is empty (CHIP_HMM bridge needs seam chip).
# Smoke TRAIN_POS reuses the same bp. Export GINC_SMOKE_BP_BUFFER=0 to opt out.
if [[ -z "${GINC_SMOKE_BP_BUFFER:-}" ]]; then
  _ib=""
  if [[ -f "${ROOT}/ginc/suggest_train_pos_window.py" ]]; then
    _ib="$(
      ginc_py "${ROOT}/ginc/suggest_train_pos_window.py" \
        --print-impute-buffer 2>/dev/null | head -n1
    )" || true
  fi
  if [[ -n "${_ib}" && "${_ib}" != "0" ]]; then
    export GINC_SMOKE_BP_BUFFER="${_ib}"
    echo "=== Ideal IMPUTE buffer_bp=${GINC_SMOKE_BP_BUFFER} (chunk flanks / smoke) ==="
  else
    echo "WARNING: IMPUTE BUFFER bp unresolved — chunk flanks may be 0." >&2
    echo "  Sync src/other_tools/launch_function.sh or set GINC_SMOKE_BP_BUFFER / GINC_IMPUTE_BUFFER_BP." >&2
  fi
fi
# DIST_POW ultra uncov: empty = auto page of (N,H) GEMMs (not one site each).
export GINC_LS_UNCOV_AGREE_BATCH="${GINC_LS_UNCOV_AGREE_BATCH-}"
# Donor TopK on chip only (IMPUTE5/Beagle). Full-L Python PBWT was hour-scale.
# Override: GINC_PBWT_SCORE=pbwt | chip_pbwt | chip_agree
export GINC_PBWT_SCORE="${GINC_PBWT_SCORE:-chip_agree}"
# Lean rare cover (product default): mono PBWT + set-cover inject + rare slots.
# LOCAL_UNION off (wall/RAM); opt-in GINC_PBWT_LOCAL_UNION=1 for storeRare path.
# Export GINC_PBWT_LOCAL_UNION=1 to restore IMPUTE5/SHAPEIT5 local IBS union.
# K cap = UNION_K_MAX or K_MAX when union on.
export GINC_PBWT_LOCAL_UNION="${GINC_PBWT_LOCAL_UNION:-0}"
# Genetic-map LD sub-blocks: Fairwin 3k/8k LD-merge diluted rare ultra vs mono
# (3k ultra −0.27 vs mono −0.09). Ideal chip-first default OFF; opt-in =1 for
# cover A/B (merge_ld / PRIMARY_CAP still available).
export GINC_PBWT_GENETIC_LD_SUBBLOCKS="${GINC_PBWT_GENETIC_LD_SUBBLOCKS:-0}"
# Prefer-DS LD partition (cM/Mb Δ). Legacy hardcode thr=10 almost never split.
export GINC_LD_RECOMB_DIFF_THRESHOLD="${GINC_LD_RECOMB_DIFF_THRESHOLD:-0.5}"
export GINC_LD_MIN_BLOCK_SITES="${GINC_LD_MIN_BLOCK_SITES:-20}"
export GINC_LD_MAX_BLOCK_SITES="${GINC_LD_MAX_BLOCK_SITES:-1000}"
# Union on: inject default off (storeRare covers). Union off: inject on (set-cover).
if [[ "${GINC_PBWT_LOCAL_UNION}" == "1" ]]; then
  export GINC_PBWT_RARE_INJECT="${GINC_PBWT_RARE_INJECT:-0}"
else
  export GINC_PBWT_RARE_INJECT="${GINC_PBWT_RARE_INJECT:-1}"
fi
export GINC_PBWT_UNION_L="${GINC_PBWT_UNION_L-}"
export GINC_PBWT_UNION_MODULO_CM="${GINC_PBWT_UNION_MODULO_CM-}"
export GINC_PBWT_UNION_MODULO_SITES="${GINC_PBWT_UNION_MODULO_SITES-}"
export GINC_PBWT_UNION_WINDOW_SITES="${GINC_PBWT_UNION_WINDOW_SITES-}"
export GINC_PBWT_UNION_K_MAX="${GINC_PBWT_UNION_K_MAX:-${GINC_PBWT_K_MAX-}}"
export GINC_PBWT_UNION_SITE_CAP="${GINC_PBWT_UNION_SITE_CAP-}"
# Hap leftover ÷ rank hope → rare *site* budget. depth=16 → ~10 sites/block
# (MHC starve). Cap hope at 4 so more rare windows keep L_rare depth.
export GINC_PBWT_RARE_RANK_BUDGET="${GINC_PBWT_RARE_RANK_BUDGET:-2}"
# StoreRare dump share of leftover (default was 0.5). Lower → more rare-IBS sites.
export GINC_PBWT_STORERARE_LEFTOVER_FRAC="${GINC_PBWT_STORERARE_LEFTOVER_FRAC:-0.25}"
# Of (leftover−dump), share for rare-IBS vs chip-union (default was 0.5).
export GINC_PBWT_UNION_IBS_FRAC="${GINC_PBWT_UNION_IBS_FRAC:-0.75}"
# Soft Prefer-DS merge across LD sub-blocks. 2048 packs rare-IBS but with
# 4 GPU workers blew host RAM at 128G (oom_kill). Default 1024 under 256G;
# export 2048 only after A/B with enough --mem / lower prefetch.
export GINC_PBWT_LD_MERGE_K_MAX="${GINC_PBWT_LD_MERGE_K_MAX:-1024}"
# Cap how many LD-block rank-0 (chip-agree) IDs enter Prefer-DS merge before
# storeRare/union tails. Absolute Ideal default 64 (frac×K alone is a no-op
# when n_blocks ≤ 0.25×K_merge, e.g. fairwin 171 < 256). Empty CAP → Python
# soft-cap max(32, K//16). Optional FRAC overrides when CAP empty.
export GINC_PBWT_LD_MERGE_PRIMARY_CAP="${GINC_PBWT_LD_MERGE_PRIMARY_CAP:-64}"
export GINC_PBWT_LD_MERGE_PRIMARY_FRAC="${GINC_PBWT_LD_MERGE_PRIMARY_FRAC:-}"
# After LD-merge: optional chip-IBS core + uncovered-rare inject (A/B).
# Fairwin RERANK=1 core256/rare64: cover 0.46 / ultra −0.16 (worse than
# mono −0.055 and pri64 −0.14) — Ideal default OFF. Opt-in: RERANK=1.
export GINC_PBWT_LD_MERGE_RERANK="${GINC_PBWT_LD_MERGE_RERANK:-0}"
export GINC_PBWT_LD_MERGE_CORE_K="${GINC_PBWT_LD_MERGE_CORE_K:-256}"
export GINC_PBWT_LD_MERGE_CORE_FRAC="${GINC_PBWT_LD_MERGE_CORE_FRAC:-}"
export GINC_PBWT_LD_MERGE_RARE_KEEP="${GINC_PBWT_LD_MERGE_RARE_KEEP:-64}"
# One in-flight chunk job per queue slot (default was n_workers+1 → 5× npy
# payloads while 4 workers each copy ref). Cuts host RSS under Ideal K.
export GINC_PREFETCH_DEPTH="${GINC_PREFETCH_DEPTH:-1}"
# Cap gather / FB when merge K is large (empty = auto VRAM frac).
export GINC_PBWT_GATHER_BATCH="${GINC_PBWT_GATHER_BATCH:-16}"
export GINC_LS_FB_BATCH="${GINC_LS_FB_BATCH:-8}"
# SHAPEIT5 storeRare: depth=16 → L_rare=32. Empty UNION_L previously defaulted
# chip L=K (128) so leftover filled common-chip ranks after thin L_rare=4.
# Cap chip-union L so rare IBS can occupy leftover.
export GINC_PBWT_RARE_DEPTH="${GINC_PBWT_RARE_DEPTH:-16}"
if [[ "${GINC_PBWT_LOCAL_UNION}" == "1" ]]; then
  export GINC_PBWT_UNION_L="${GINC_PBWT_UNION_L:-8}"
fi
# Empty STATE_SLOTS → same as storeRare (no second hard-coded K). Soft+bridge
# needs per-target IBD carriers in K; dump-only left rare DS≈0 mid-gap.
# Walltime opt-out: export GINC_LS_RARE_STATE_SLOTS=0
export GINC_LS_RARE_STATE_SLOTS="${GINC_LS_RARE_STATE_SLOTS-${GINC_PBWT_RARE_DEPTH}}"
# Soft Prefer-DS: admit rare carriers into STATE_SLOTS by chip-rank (not vs
# non-carrier IBD). Uncov paste keeps MARGIN/vs-nc. Alliance smoke had
# mean_filled=0.00 with vs_nc on → rare DS≈major mid-gap.
export GINC_LS_RARE_HMM_VS_NC="${GINC_LS_RARE_HMM_VS_NC:-0}"
# Minimac/IMPUTE/Beagle DS = sum γ on covered rare. Two-cluster e2e:
# union+rare_map R²=0 (hard MAP stays on left hap); union+MMSE R²=1.
# Uncov rescue still runs when hat is major (fake inject cover / low γ).
export GINC_LS_RARE_MMSE="${GINC_LS_RARE_MMSE:-1}"
# Soft DS among rare-carrier states only. Local hotspot crushed mean
# (0.86→0.08) while γ on false HMM carriers is tiny — keep off until emit
# puts real mass on true carriers (override after Alliance A/B).
export GINC_LS_RARE_MMSE_CARRIER_ONLY="${GINC_LS_RARE_MMSE_CARRIER_ONLY:-0}"
# Partial mix toward carrier-renorm soft DS (0=off; 1=same as CARRIER_ONLY).
# Hotspot A/B: blend 0.25/0.5/1 crushed mean 0.92→0.68/0.31 — keep 0.
export GINC_LS_RARE_MMSE_CARRIER_BLEND="${GINC_LS_RARE_MMSE_CARRIER_BLEND:-0}"
# Round5 Rare-Emit (defaults no-op): preserve operator/env / ideal_train.env values.
export GINC_LS_RARE_CARRIER_GAMMA_BOOST="${GINC_LS_RARE_CARRIER_GAMMA_BOOST:-1}"
export GINC_LS_RARE_CARRIER_GAMMA_FLOOR="${GINC_LS_RARE_CARRIER_GAMMA_FLOOR:-0}"
# Cap post-boost γ mass on rare carriers (0=off). Mild A uses ~0.15.
export GINC_LS_RARE_CARRIER_GAMMA_MAX_FRAC="${GINC_LS_RARE_CARRIER_GAMMA_MAX_FRAC:-0}"
# Diluted γ≈0 carriers: admit if chip-IBS ≥ this and obs≥2 (0=off).
export GINC_LS_RARE_CARRIER_CHIP_AGREE_MIN="${GINC_LS_RARE_CARRIER_CHIP_AGREE_MIN:-0}"
export GINC_LS_RARE_MMSE_CARRIER_MIN_MASS="${GINC_LS_RARE_MMSE_CARRIER_MIN_MASS:-0}"
export GINC_LS_MLM_EMIT_RARE_CARRIER_SCALE="${GINC_LS_MLM_EMIT_RARE_CARRIER_SCALE:-0}"
# Exp H direct impute: no chip-target refine, no tool softblend at export.
export GINC_IDEAL_DIRECT_IMPUTE="${GINC_IDEAL_DIRECT_IMPUTE:-0}"
if [[ "${GINC_IDEAL_DIRECT_IMPUTE}" == "1" ]]; then
  export GINC_IDEAL_REFINE_QC_EXPORT=0
  export GINC_REFINE_EXPORT_BLEND=0
  export GINC_REFINE_BLEND_SCHEDULE=0
  echo "=== Ideal direct-impute: refine-qc export + softblend OFF ==="
fi
# Ideal option-1: export-only refine qc_mask (Beagle/tool outside Q; GINC on Q).
# Keeps Mode-I chip_only train; default 0 = legacy always-patch non-chip.
if [[ "${GINC_IDEAL_DIRECT_IMPUTE}" != "1" ]]; then
  export GINC_IDEAL_REFINE_QC_EXPORT="${GINC_IDEAL_REFINE_QC_EXPORT:-0}"
fi
# Softblend α/Q policy v2.1: on whenever refine-qc export is used (unless SCHEDULE=0).
if [[ "${GINC_IDEAL_REFINE_QC_EXPORT}" == "1" ]]; then
  export GINC_REFINE_BLEND_SCHEDULE="${GINC_REFINE_BLEND_SCHEDULE:-1}"
  export GINC_REFINE_BLEND_ALPHA_MILD="${GINC_REFINE_BLEND_ALPHA_MILD:-0.12}"
  # high-M + R² + mean_s_Q≥target: fixed α (trial default 0.9).
  export GINC_REFINE_BLEND_ALPHA_HIGH_M="${GINC_REFINE_BLEND_ALPHA_HIGH_M:-0.9}"
  export GINC_REFINE_BLEND_DR2_GATE="${GINC_REFINE_BLEND_DR2_GATE:-0}"
fi
if [[ "${GINC_IDEAL_DIRECT_IMPUTE}" == "1" ]]; then
  export GINC_REFINE_EXPORT_BLEND=0
else
  export GINC_REFINE_EXPORT_BLEND="${GINC_REFINE_EXPORT_BLEND:-1}"
fi
export GINC_REFINE_EXPORT_MODE="${GINC_REFINE_EXPORT_MODE:-replace}"
# 0 = no AF cap on refine Q (default). >0 keeps Beagle on higher-AF Q cells.
export GINC_REFINE_EXPORT_MAF_MAX="${GINC_REFINE_EXPORT_MAF_MAX:-0}"
export GINC_HAP_QC_MASK_MODE="${GINC_HAP_QC_MASK_MODE:-legacy}"
export GINC_HAP_QC_AUTO_SELECT="${GINC_HAP_QC_AUTO_SELECT:-}"
export GINC_HAP_QC_RANDOM_UNMASK_TO_TARGET="${GINC_HAP_QC_RANDOM_UNMASK_TO_TARGET:-}"
export GINC_HAP_QC_USE_TOOL_CONFIDENCE="${GINC_HAP_QC_USE_TOOL_CONFIDENCE:-}"
export GINC_HAP_QC_THEORY_BETA="${GINC_HAP_QC_THEORY_BETA:-}"
# Soft Prefer-DS: reweight γ by chip-IBS^pow (anti-dilution without dropping K).
# Fairwin A/B before Ideal flip; 0 = off.
export GINC_LS_CHIP_IBS_GAMMA_POW="${GINC_LS_CHIP_IBS_GAMMA_POW:-0}"
# chip_agree TopK: add MAF-weighted rare-gap carrier score (mid/ultra into K
# without LD-merge majors). Ideal default 0 until fairwin A/B.
export GINC_PBWT_CHIP_AGREE_RARE_SCALE="${GINC_PBWT_CHIP_AGREE_RARE_SCALE:-0}"
# Prefer rare_slots over rare_scale: chip core K−N then append rare-gap carriers
# (1/maf reward). Product lean rare cover default 16; export 0 to disable.
export GINC_PBWT_CHIP_AGREE_RARE_SLOTS="${GINC_PBWT_CHIP_AGREE_RARE_SLOTS:-16}"
# Uncov cover: 1 = require γ-mass on carriers (legacy; CHIP_HMM often fails this
# even when TopK has the allele). 0 = presence-only (Ideal Prefer-DS + MMSE).
export GINC_LS_RARE_UNCOV_GAMMA_COVER="${GINC_LS_RARE_UNCOV_GAMMA_COVER:-0}"
# MLM → LS emission coupling REMOVED (merge is identity). Keep env=0 for
# backward-compatible config; non-zero values are ignored by decode.
export GINC_LS_MLM_EMIT_SCALE="${GINC_LS_MLM_EMIT_SCALE:-0}"
export GINC_LS_MLM_EMIT_RARE_SCALE="${GINC_LS_MLM_EMIT_RARE_SCALE:-0}"
export GINC_LS_MLM_EMIT_RARE_COVERED_ONLY="${GINC_LS_MLM_EMIT_RARE_COVERED_ONLY:-0}"
export GINC_MLM_DONOR_EVAL_AGREE_ONLY="${GINC_MLM_DONOR_EVAL_AGREE_ONLY:-0}"
export GINC_MLM_DONOR_AGREE_SCALE="${GINC_MLM_DONOR_AGREE_SCALE:-0}"
export GINC_MLM_DONOR_AGREE_WINDOW_SCALE="${GINC_MLM_DONOR_AGREE_WINDOW_SCALE:-0}"
export GINC_MLM_DONOR_LOCAL_SCALE="${GINC_MLM_DONOR_LOCAL_SCALE:-0}"
# LS FB batch: empty/0 = auto from ~25% free VRAM (GINC_LS_FB_VRAM_FRAC).
# Do not leave this to "all N" — full-N α/β is an 80GB OOM after R stays on CPU.
# Intra-process shard default is 1 GPU (chunk workers already one card each).
# Set GINC_LS_FB_GPUS / GINC_PBWT_AGREE_GPUS only on a single-process job.
export GINC_MLM_EVAL_BATCH_SIZE="${GINC_MLM_EVAL_BATCH_SIZE-}"
export GINC_LS_FB_VRAM_FRAC="${GINC_LS_FB_VRAM_FRAC-}"
export GINC_LS_FB_BATCH="${GINC_LS_FB_BATCH-}"
# Smoke epochs (only when smoke); full run uses job_submit_mlm 500 or explicit env.
if [[ "${GINC_MLM_SMOKE}" == "1" ]]; then
  export GINC_MLM_PRETRAIN_EPOCHS="${GINC_MLM_PRETRAIN_EPOCHS:-40}"
  export GINC_MLM_FINETUNE_EPOCHS="${GINC_MLM_FINETUNE_EPOCHS:-40}"
fi
# Walltime trap: Alliance GENETIC_LD=1 + LD_MERGE K=1024 + D~15k can spend 8h+
# in PBWT gather (241 blocks) before any MLM epoch. Opt-in after all defaults:
#   GINC_IDEAL_FAST=1 sbatch --time=2:00:00 job_submit_ideal_impute.sh
if [[ "${GINC_IDEAL_FAST:-0}" == "1" ]]; then
  # Force (not :-): Alliance may export K=1024 / GENETIC_LD=1 from prior jobs.
  export GINC_PBWT_GENETIC_LD_SUBBLOCKS=0
  # Lean rare cover FAST: K_max=64. Wider leftover:
  #   GINC_IDEAL_FAST_WIDE=1 or GINC_IDEAL_FAST_K_MAX=768 (Ideal leftover).
  if [[ "${GINC_IDEAL_FAST_WIDE:-0}" == "1" ]]; then
    _fast_kmax="${GINC_IDEAL_FAST_K_MAX:-768}"
    # Wide: modest global TopK + leftover in K_MAX (historical Ideal).
    export GINC_PBWT_K_CHOSEN=128
  else
    _fast_kmax="${GINC_IDEAL_FAST_K_MAX:-64}"
    # Keep -clusters / R_sml / B1 donor K identical — K_CHOSEN>K_MAX used to
    # silently clamp PBWT while -clusters stayed 128 (SKIP/head mismatch risk).
    export GINC_PBWT_K_CHOSEN="${_fast_kmax}"
  fi
  export GINC_PBWT_K_MAX="${_fast_kmax}"
  export GINC_PBWT_UNION_K_MAX="${_fast_kmax}"
  # Cap merge even if a stale codepath still splits LD (must not become 1024).
  export GINC_PBWT_LD_MERGE_K_MAX="${_fast_kmax}"
  # Inject slots default 42 was tuned for K≥64; never exceed K-1 (fail soft in
  # Python anyway, but keep shell sane for logs / fairshare).
  if [[ -n "${GINC_PBWT_RARE_INJECT_SLOTS:-}" ]]; then
    _inj_cap=$((_fast_kmax - 1))
    if [[ "${GINC_PBWT_RARE_INJECT_SLOTS}" =~ ^[0-9]+$ ]] \
      && [[ "${GINC_PBWT_RARE_INJECT_SLOTS}" -gt "${_inj_cap}" ]]; then
      echo "WARNING: RARE_INJECT_SLOTS=${GINC_PBWT_RARE_INJECT_SLOTS} > K-1=${_inj_cap}; clamping" >&2
      export GINC_PBWT_RARE_INJECT_SLOTS="${_inj_cap}"
    fi
    unset _inj_cap || true
  fi
  export GINC_LS_RARE_UNCOV_FILL=0
  export GINC_MLM_SMOKE=1
  export GINC_MLM_PRETRAIN_EPOCHS=8
  export GINC_MLM_FINETUNE_EPOCHS=8
  export GINC_MLM_PRETRAIN_WINDOWS_PER_EPOCH=1
  export GINC_PREFETCH_DEPTH=1
  export GINC_PBWT_GATHER_BATCH=16
  export GINC_LS_FB_BATCH=8
  # Chip-first Prefer-DS (Bước 0) vs short A1/B1 + MLM emit (Bước 1 train).
  if [[ "${GINC_IDEAL_FAST_EMIT:-0}" == "1" ]]; then
    export GINC_IDEAL_FAST_WIDE=0
    export GINC_MLM_CHIP_FIRST_LS="${GINC_MLM_CHIP_FIRST_LS_REQUEST:-0}"
    # Preserve SKIP=1 from job_submit_ideal_train.sh when A1 ckpts match;
    # otherwise clear chip-first leftovers so A1 still runs.
    if [[ "${GINC_MLM_SKIP_PRETRAIN:-}" != "1" ]]; then
      unset GINC_MLM_SKIP_PRETRAIN || true
    fi
    export GINC_LS_MLM_EMIT_SCALE=0
    export GINC_MLM_FULL_CONFIRM=1
    export GINC_LS_MLM_EMIT_RARE_SCALE="${GINC_LS_MLM_EMIT_RARE_SCALE:-0}"
    export GINC_MLM_GAP_LOSS_POW="${GINC_MLM_GAP_LOSS_POW:-1}"
    export GINC_MLM_RARE_LOSS_POW="${GINC_MLM_RARE_LOSS_POW:-2}"
    export GINC_MLM_RARE_LOSS_MAF_MAX="${GINC_MLM_RARE_LOSS_MAF_MAX:-0.01}"
    echo "=== Ideal TRAIN (Bước 1): FAST=1 genetic_ld=0 K=${GINC_PBWT_K_CHOSEN} K_max=${_fast_kmax} epochs=8 EMIT=0 (coupling removed) RARE_EMIT=0 CHIP_FIRST=0 SKIP_PRETRAIN=${GINC_MLM_SKIP_PRETRAIN:-0} ==="
    echo "=== Expect A1 pretrain + B1 finetune then PBWT+LS Prefer-DS emit (chip LS emission) ==="
  else
    export GINC_LS_MLM_EMIT_SCALE=0
    echo "=== Ideal FAST=1 FORCED genetic_ld=0 K=${GINC_PBWT_K_CHOSEN} K_max=${_fast_kmax} ld_merge_k=${_fast_kmax} epochs=8 ==="
    echo "=== Ideal FAST (Bước 0 Prefer-DS): PBWT TopK K=${GINC_PBWT_K_CHOSEN} blocks=1  (NOT K=1024 / ld_merge) ==="
    echo "=== Bước 0 frozen — next: sbatch job_submit_ideal_train.sh (A1/B1 + EMIT=1) ==="
  fi
  if [[ "${GINC_PBWT_GENETIC_LD_SUBBLOCKS}" != "0" ]]; then
    echo "ERROR: Ideal FAST force failed (genetic_ld=${GINC_PBWT_GENETIC_LD_SUBBLOCKS})" >&2
    exit 1
  fi
  if [[ "${GINC_IDEAL_FAST_WIDE:-0}" != "1" && "${GINC_PBWT_K_CHOSEN}" != "${_fast_kmax}" ]]; then
    echo "ERROR: Ideal FAST K_CHOSEN=${GINC_PBWT_K_CHOSEN} != K_MAX=${_fast_kmax}" >&2
    exit 1
  fi
  if [[ "${GINC_PBWT_LOCAL_UNION:-0}" == "1" && "${GINC_PBWT_GENETIC_LD_SUBBLOCKS}" != "0" ]]; then
    echo "ERROR: LOCAL_UNION+GENETIC_LD together is a walltime trap — refuse" >&2
    exit 1
  fi
fi
# A1: upweight deep gaps + rare-MAF masked sites (budget-friendly rare focus).
export GINC_MLM_GAP_LOSS_POW="${GINC_MLM_GAP_LOSS_POW:-1}"
export GINC_MLM_RARE_LOSS_POW="${GINC_MLM_RARE_LOSS_POW:-2}"
export GINC_MLM_RARE_LOSS_MAF_MAX="${GINC_MLM_RARE_LOSS_MAF_MAX:-0.01}"
# Job C AF bins match Beagle baseline docs.
export GINC_JOB_C_AF_BINS="${GINC_JOB_C_AF_BINS:-0,0.001,0.005,0.01,0.05,0.2,0.5}"
export GINC_JOB_C_RARE_MAF_MAX="${GINC_JOB_C_RARE_MAF_MAX:-0.01}"
# Optional: GINC_PBWT_K_CHOSEN=...

echo "=== Ideal-Impute submit wrapper ==="
# Fingerprint: stale Alliance trees lack this line / show rare_sites=10 dump=320.
echo "  IDEAL_STACK=gather_chunk+rank2+dump0.25+ibs0.75+mono+hmm_vs_nc0+nc_topk+pres_cover+mem256+pf1+mlm_bridge+ld_part+pri64"
echo "  DATA_PATH=${GINC_DATA_PATH}"
echo "  DATA_NAME=${GINC_DATA_NAME}"
echo "  CHIP=${GINC_CHIP_PATH}"
echo "  REF=${GINC_REF_PANEL}"
echo "  MAP=${GINC_GENETIC_MAP}"
echo "  SMOKE=${GINC_MLM_SMOKE} IDEAL=${GINC_IDEAL_IMPUTE} JOB_C=${GINC_MLM_RUN_JOB_C} EVAL=${GINC_RUN_EVAL}"
echo "  TRAIN_POS=${GINC_TRAIN_POS_WINDOW:-pending-auto-or-full} JOB_C_WIN=${GINC_JOB_C_BP_WINDOWS}"
echo "  LS_DECODE=${GINC_LS_DECODE_MODE} MLM_EMIT=${GINC_LS_MLM_EMIT_SCALE} CHIP_HMM=${GINC_LS_CHIP_HMM} INTERP=${GINC_LS_CHIP_HMM_INTERP} RARE_EMIT=${GINC_LS_MLM_EMIT_RARE_SCALE} EVAL_BS=${GINC_MLM_EVAL_BATCH_SIZE:-auto} SCORE=${GINC_PBWT_SCORE:-chip_agree} rare_scale=${GINC_PBWT_CHIP_AGREE_RARE_SCALE:-0} rare_slots=${GINC_PBWT_CHIP_AGREE_RARE_SLOTS:-0} AGREE_GPUS=${GINC_PBWT_AGREE_GPUS:-1} LS_GPUS=${GINC_LS_FB_GPUS:-1}"
echo "  UNCOV fill=${GINC_LS_RARE_UNCOV_FILL} rescue=${GINC_LS_RARE_UNCOV_RESCUE} r=${GINC_LS_RARE_UNCOV_RADIUS} r_ultra=${GINC_LS_RARE_UNCOV_RADIUS_ULTRA} maf_pow=${GINC_LS_RARE_UNCOV_CHIP_MAF_POW} tx=${GINC_LS_RARE_UNCOV_TRANSPLANT} append=${GINC_PBWT_RARE_INJECT_APPEND} hmm_slots=${GINC_LS_RARE_STATE_SLOTS} hmm_vs_nc=${GINC_LS_RARE_HMM_VS_NC} nc_pool=${GINC_LS_RARE_UNCOV_NC_POOL} gamma_cover=${GINC_LS_RARE_UNCOV_GAMMA_COVER} chunk_buf=${GINC_CHUNK_BUFFER_SITES:-auto} pos_buf=${GINC_SMOKE_BP_BUFFER:-impute} uncov_batch=${GINC_LS_UNCOV_AGREE_BATCH:-auto} union=${GINC_PBWT_LOCAL_UNION} union_L=${GINC_PBWT_UNION_L:-K} rare_depth=${GINC_PBWT_RARE_DEPTH} rank_budget=${GINC_PBWT_RARE_RANK_BUDGET:-hope} dump_frac=${GINC_PBWT_STORERARE_LEFTOVER_FRAC} ibs_frac=${GINC_PBWT_UNION_IBS_FRAC} ld_merge_k=${GINC_PBWT_LD_MERGE_K_MAX} primary_cap=${GINC_PBWT_LD_MERGE_PRIMARY_CAP:-64} ld_rerank=${GINC_PBWT_LD_MERGE_RERANK:-0} core_k=${GINC_PBWT_LD_MERGE_CORE_K:-256} rare_keep=${GINC_PBWT_LD_MERGE_RARE_KEEP:-64} rare_mmse=${GINC_LS_RARE_MMSE} chip_ibs_pow=${GINC_LS_CHIP_IBS_GAMMA_POW:-0} genetic_ld=${GINC_PBWT_GENETIC_LD_SUBBLOCKS} ld_thr=${GINC_LD_RECOMB_DIFF_THRESHOLD} ld_max=${GINC_LD_MAX_BLOCK_SITES} prefetch=${GINC_PREFETCH_DEPTH} gather_batch=${GINC_PBWT_GATHER_BATCH} ls_fb_batch=${GINC_LS_FB_BATCH} job_c_ds=${GINC_JOB_C_PREFER_DS}"
echo "  WGS=${GINC_WGS_VCF:-unset} BEAGLE=${BEAGLE_IMPUTED_VCF:-unset}"
echo "  BENCH_BASIS=${GINC_BENCH_METRIC_BASIS} BENCH_DEVICE=${GINC_BENCH_DEVICE}"

# Resolve relative paths against ROOT and fail fast with a clear message.
_resolve() {
  local p="$1"
  if [[ "${p}" = /* ]]; then
    echo "${p}"
  else
    echo "${ROOT}/${p}"
  fi
}
CHIP_ABS="$(_resolve "${GINC_CHIP_PATH}")"
REF_ABS="$(_resolve "${GINC_REF_PANEL}")"
MAP_ABS="$(_resolve "${GINC_GENETIC_MAP}")"
WGS_ABS="$(_resolve "${GINC_WGS_VCF}")"
BEAGLE_ABS="$(_resolve "${BEAGLE_IMPUTED_VCF}")"
export GINC_CHIP_PATH="${CHIP_ABS}"
export GINC_REF_PANEL="${REF_ABS}"
export GINC_GENETIC_MAP="${MAP_ABS}"
export GINC_WGS_VCF="${WGS_ABS}"
export BEAGLE_IMPUTED_VCF="${BEAGLE_ABS}"
if [[ "${GINC_IDEAL_DIRECT_IMPUTE:-0}" == "1" ]]; then
  if [[ ! -f "${BEAGLE_IMPUTED_VCF}" || "${BEAGLE_IMPUTED_VCF}" != "${GINC_CHIP_PATH}" ]]; then
    export BEAGLE_IMPUTED_VCF="${GINC_CHIP_PATH}"
    BEAGLE_ABS="${GINC_CHIP_PATH}"
    echo "=== Direct impute: BEAGLE_IMPUTED_VCF = masked target template ${BEAGLE_IMPUTED_VCF} ==="
  fi
fi
# DATA_PATH must stay a directory for ginc.sh layout.
DATA_ABS="$(_resolve "${GINC_DATA_PATH}")"
export GINC_DATA_PATH="${DATA_ABS%/}/"

# Serialize Ideal jobs that share the *same* data_path (chip_data.hap / ref_panel.hap /
# ginc/). Different GINC_DATA_PATH → different lock files → multi-dataset train OK.
# Override: GINC_IDEAL_DATA_LOCK=0 (disable) or GINC_IDEAL_DATA_LOCK=/path/to/lock
_lock="${GINC_IDEAL_DATA_LOCK:-}"
if [[ "${_lock}" == "0" ]]; then
  :
elif [[ -z "${_lock}" ]]; then
  _lock_slug="$(printf '%s' "${GINC_DATA_PATH}" | sed 's|[^A-Za-z0-9._-]|_|g' | cut -c1-160)"
  _lock="${ROOT}/logs/ideal_data_${_lock_slug}.lock"
fi
if [[ -n "${_lock}" && "${_lock}" != "0" ]]; then
  exec 9>"${_lock}"
  if ! flock -n 9; then
    echo "ERROR: another Ideal job holds ${_lock} (same data_path=${GINC_DATA_PATH}). Wait, or set GINC_IDEAL_DATA_LOCK=0 if hap reuse is safe." >&2
    exit 75
  fi
  echo "=== Ideal data lock acquired ${_lock} data_path=${GINC_DATA_PATH} job=${SLURM_JOB_ID:-local} ==="
fi
unset _lock _lock_slug || true

# Smoke TRAIN_POS: Job C core ± IMPUTE buffer (CHIP_HMM flanks); Job C stays core.
# GAsP (JOB_C=0): auto-suggest span from map/VCF. After abs paths + buffer_bp.
# Classic chunk parallel on full panel (default FULL_PANEL=1): skip smoke
# TRAIN_POS narrowing. Opt-out: GINC_IDEAL_FULL_PANEL=0 for debug windows.
_skip_smoke_train_pos=0
if [[ "${GINC_IDEAL_CHUNK_PARALLEL:-0}" == "1" ]]; then
  if [[ "${GINC_IDEAL_FULL_PANEL:-1}" == "1" \
     || "${GINC_TRAIN_POS_WINDOW:-}" == "full" ]]; then
    unset GINC_TRAIN_POS_WINDOW || true
    _skip_smoke_train_pos=1
    echo "=== Ideal chunk-parallel FULL panel: skip smoke TRAIN_POS auto (EXPECT may be multi-block) ==="
  fi
fi
if [[ "${GINC_MLM_SMOKE}" == "1" && "${_skip_smoke_train_pos}" != "1" ]]; then
  if [[ -n "${GINC_JOB_C_BP_WINDOWS:-}" && "${GINC_JOB_C_BP_WINDOWS}" != "0" ]]; then
    _core="${GINC_JOB_C_BP_WINDOWS}"
    _need_expand=0
    if [[ -z "${GINC_TRAIN_POS_WINDOW:-}" || "${GINC_TRAIN_POS_WINDOW}" == "0" ]]; then
      _need_expand=1
    elif [[ "${GINC_TRAIN_POS_WINDOW}" == "${_core}" ]]; then
      # Equated to core (user/default) — still need buffer flanks for Prefer-DS.
      _need_expand=1
    fi
    if [[ "${_need_expand}" == "1" ]]; then
      _buf="${GINC_SMOKE_BP_BUFFER:-0}"
      _sug=""
      if [[ -n "${_buf}" && "${_buf}" != "0" && -f "${ROOT}/ginc/suggest_train_pos_window.py" ]]; then
        _sug="$(
          ginc_py "${ROOT}/ginc/suggest_train_pos_window.py" \
            --map "${GINC_GENETIC_MAP}" --vcf "${GINC_CHIP_PATH}" \
            --region "${_core}" --buffer "${_buf}" 2>/dev/null | head -n1
        )" || true
      fi
      if [[ -n "${_sug}" && "${_sug}" == *:* ]]; then
        export GINC_TRAIN_POS_WINDOW="${_sug}"
        echo "=== SMOKE TRAIN_POS=${GINC_TRAIN_POS_WINDOW} core=${_core} buffer=${_buf} (CHIP_HMM flanks) ==="
      else
        export GINC_TRAIN_POS_WINDOW="${_core}"
        echo "WARNING: could not expand TRAIN_POS by buffer=${_buf}; using core=${_core}" >&2
      fi
    fi
    export GINC_MLM_EXPECT_BLOCKS="${GINC_MLM_EXPECT_BLOCKS:-1}"
  elif [[ -z "${GINC_TRAIN_POS_WINDOW:-}" || "${GINC_TRAIN_POS_WINDOW}" == "0" ]]; then
    export GINC_SMOKE_BP_SPAN="${GINC_SMOKE_BP_SPAN:-3000000}"
    if [[ -z "${GINC_SMOKE_BP_BUFFER:-}" ]]; then
      _ib=""
      if [[ -f "${ROOT}/ginc/suggest_train_pos_window.py" ]]; then
        _ib="$(
          ginc_py "${ROOT}/ginc/suggest_train_pos_window.py" \
            --print-impute-buffer 2>/dev/null | head -n1
        )" || true
      fi
      export GINC_SMOKE_BP_BUFFER="${_ib:-0}"
    fi
    _sug=""
    _sug_core=""
    if [[ -f "${ROOT}/ginc/suggest_train_pos_window.py" ]]; then
      _sug_core="$(
        ginc_py "${ROOT}/ginc/suggest_train_pos_window.py" \
          --map "${GINC_GENETIC_MAP}" --vcf "${GINC_CHIP_PATH}" \
          --span "${GINC_SMOKE_BP_SPAN}" --buffer 0 2>/dev/null | head -n1
      )" || true
      _sug="$(
        ginc_py "${ROOT}/ginc/suggest_train_pos_window.py" \
          --map "${GINC_GENETIC_MAP}" --vcf "${GINC_CHIP_PATH}" \
          --span "${GINC_SMOKE_BP_SPAN}" --buffer "${GINC_SMOKE_BP_BUFFER}" \
          2>/dev/null | head -n1
      )" || true
    fi
    if [[ -n "${_sug}" && "${_sug}" == *:* ]]; then
      export GINC_TRAIN_POS_WINDOW="${_sug}"
      # Job C scores the core span; B1 may see IMPUTE-style flanks.
      if [[ -n "${_sug_core}" && "${_sug_core}" == *:* ]]; then
        export GINC_JOB_C_BP_WINDOWS="${_sug_core}"
      else
        export GINC_JOB_C_BP_WINDOWS="${_sug}"
      fi
      # Smoke window usually fits one chunk_size=5000 block — do not require 5.
      export GINC_MLM_EXPECT_BLOCKS="${GINC_MLM_EXPECT_BLOCKS:-1}"
      echo "=== SMOKE auto TRAIN_POS=${GINC_TRAIN_POS_WINDOW} core=${GINC_JOB_C_BP_WINDOWS} (span=${GINC_SMOKE_BP_SPAN} buffer=${GINC_SMOKE_BP_BUFFER}) EXPECT_BLOCKS=${GINC_MLM_EXPECT_BLOCKS} ==="
    else
      echo "WARNING: could not auto-suggest TRAIN_POS — full panel (need 8h walltime)"
      echo "  Job 21017628 died at 2h TIME LIMIT on full GAsP B1."
    fi
  fi
fi
# If user/export already set a train window, gate extract should not demand 5 blocks
# (unless chunk-parallel full panel left EXPECT unset for multi-block).
if [[ -n "${GINC_TRAIN_POS_WINDOW:-}" && "${GINC_TRAIN_POS_WINDOW}" != "0" \
   && "${GINC_TRAIN_POS_WINDOW}" != "full" ]]; then
  if [[ "${GINC_IDEAL_CHUNK_PARALLEL:-0}" != "1" || -z "${GINC_MLM_EXPECT_BLOCKS:-}" ]]; then
    export GINC_MLM_EXPECT_BLOCKS="${GINC_MLM_EXPECT_BLOCKS:-1}"
  fi
fi
unset _skip_smoke_train_pos || true
echo "=== Effective TRAIN_POS=${GINC_TRAIN_POS_WINDOW:-full} JOB_C_WIN=${GINC_JOB_C_BP_WINDOWS} EXPECT_BLOCKS=${GINC_MLM_EXPECT_BLOCKS:-5} chunk_parallel=${GINC_IDEAL_CHUNK_PARALLEL:-0} chunk_size=${GINC_CHUNK_SIZE:-} ==="

missing=0
for label_path in \
  "CHIP:${GINC_CHIP_PATH}" \
  "REF:${GINC_REF_PANEL}" \
  "MAP:${GINC_GENETIC_MAP}" \
  "BEAGLE:${BEAGLE_IMPUTED_VCF}"
do
  label="${label_path%%:*}"
  path="${label_path#*:}"
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: missing ${label} file: ${path}" >&2
    missing=1
  else
    echo "  OK ${label}=${path}"
  fi
done
# WGS required when Job C and/or haplotype evaluation is on.
if [[ "${GINC_MLM_RUN_JOB_C:-0}" == "1" || "${GINC_RUN_EVAL:-0}" == "1" ]]; then
  if [[ ! -f "${GINC_WGS_VCF}" ]]; then
    echo "ERROR: missing WGS file: ${GINC_WGS_VCF}" >&2
    echo "Hint: GAsP truth = ../data/GAsP_chr19/GAsP_chr19_10kb.vcf.gz" >&2
    missing=1
  else
    echo "  OK WGS=${GINC_WGS_VCF}"
  fi
else
  echo "  SKIP WGS (GINC_MLM_RUN_JOB_C=0 and GINC_RUN_EVAL=0)"
fi
if [[ ! -d "${GINC_DATA_PATH}" ]]; then
  echo "ERROR: missing DATA_PATH dir: ${GINC_DATA_PATH}" >&2
  missing=1
fi
TARGET_VCF="${GINC_DATA_PATH%/}/${GINC_DATA_NAME}.vcf.gz"
if [[ ! -f "${TARGET_VCF}" ]]; then
  echo "ERROR: missing target VCF for ginc.sh: ${TARGET_VCF}" >&2
  echo "Hint: GAsP layout needs DATA_PATH/DATA_NAME.vcf.gz (Beagle imputed)." >&2
  missing=1
else
  echo "  OK TARGET=${TARGET_VCF}"
fi
if [[ ! -f "${ROOT}/job_submit_mlm.sh" ]]; then
  echo "ERROR: missing ${ROOT}/job_submit_mlm.sh" >&2
  missing=1
fi
if [[ "${missing}" -ne 0 ]]; then
  echo "ERROR: Ideal-Impute preflight failed — fix paths then resubmit." >&2
  echo "Hint: default = same GAsP paths as job_submit.sh + WGS truth:" >&2
  echo "  ls ../data/GAsP_chr19/GAsP_chr19_10kb_omni_filled_tags_masked.vcf.gz" >&2
  echo "  ls ../data/GAsP_chr19/GAsP_chr19_10kb.vcf.gz" >&2
  echo "  ls ../data/GAsP_chr19/Ref_GAsP_chr19_10kb_omni_filled_tags.vcf.gz" >&2
  echo "  ls ../data/GAsP_chr19/beagle/beagle/GAsP_chr19_10kb_omni_filled_tags.imputed.vcf.gz" >&2
  echo "Or export GINC_CHIP_PATH GINC_REF_PANEL GINC_WGS_VCF BEAGLE_IMPUTED_VCF GINC_DATA_PATH" >&2
  exit 1
fi
echo "=== Ideal-Impute preflight OK — run job_submit_mlm.sh ==="
echo "  rare knobs: INJECT=${GINC_PBWT_RARE_INJECT:-0} inject_slots=${GINC_PBWT_RARE_INJECT_SLOTS:-frac} "
echo "    inject_frac=${GINC_PBWT_RARE_INJECT_FRAC} K=${GINC_PBWT_K_CHOSEN} "
echo "    cover_bump=${GINC_PBWT_COVER_AUTO_BUMP}/${GINC_PBWT_COVER_AUTO_BUMP_MAX} K_max=${GINC_PBWT_K_MAX} union_leftover=$((${GINC_PBWT_K_MAX:-0}-${GINC_PBWT_K_CHOSEN:-0}))"
echo "    panel_ref_max_mb=${GINC_PANEL_REF_MAX_MB} emit=${GINC_LS_MLM_EMIT_SCALE} (full REF_PANEL; no smoke H cap)"
echo "    Round5 emit: gamma_boost=${GINC_LS_RARE_CARRIER_GAMMA_BOOST:-1} gamma_floor=${GINC_LS_RARE_CARRIER_GAMMA_FLOOR:-0} max_frac=${GINC_LS_RARE_CARRIER_GAMMA_MAX_FRAC:-0} chip_agree_min=${GINC_LS_RARE_CARRIER_CHIP_AGREE_MIN:-0} rare_carrier_scale=${GINC_LS_MLM_EMIT_RARE_CARRIER_SCALE:-0} min_mass=${GINC_LS_RARE_MMSE_CARRIER_MIN_MASS:-0} RARE_SCALE=${GINC_LS_MLM_EMIT_RARE_SCALE:-0}"
echo "    Ideal refine-qc export: on=${GINC_IDEAL_REFINE_QC_EXPORT:-0} blend=${GINC_REFINE_EXPORT_BLEND:-1} mode=${GINC_REFINE_EXPORT_MODE:-replace} maf_max=${GINC_REFINE_EXPORT_MAF_MAX:-0} hap_qc=${GINC_HAP_QC_MASK_MODE:-legacy} auto_select=${GINC_HAP_QC_AUTO_SELECT:-default}"
# Do not exec: keep this shell so haplotype evaluation can run after MLM/Job C.
bash "${ROOT}/job_submit_mlm.sh"
mlm_rc=$?
if [[ "${mlm_rc}" -ne 0 ]]; then
  echo "ERROR: job_submit_mlm.sh exited ${mlm_rc}" >&2
  exit "${mlm_rc}"
fi

if [[ "${GINC_RUN_EVAL}" == "1" ]]; then
  GINC_DIR="${GINC_DATA_PATH%/}/ginc"
  case "${_DATASET}" in
    gasp) _EVAL_CHROM="${GINC_EVAL_CHROM:-chr19}" ;;
    hgdp|example) _EVAL_CHROM="${GINC_EVAL_CHROM:-chr7}" ;;
    *) _EVAL_CHROM="${GINC_EVAL_CHROM:-chr19}" ;;
  esac
  echo "=== GINC_RUN_EVAL=1: haplotype bench vs WGS ==="
  echo "  WGS=${GINC_WGS_VCF}"
  echo "  GINC_DIR=${GINC_DIR}"
  echo "  DATA_NAME=${GINC_DATA_NAME}"
  echo "  CHROM=${_EVAL_CHROM}"
  if [[ ! -f "${ROOT}/evaluation.sh" ]]; then
    echo "ERROR: missing ${ROOT}/evaluation.sh" >&2
    exit 2
  fi
  # job_submit_mlm.sh runs in a subshell — venv/modules do not persist here.
  # Re-activate so evaluation.sh has numpy + bcftools (21392170 FAILED without this).
  module load StdEnv/2023 2>/dev/null || true
  module load python/3.10 2>/dev/null || true
  module load bcftools 2>/dev/null || true
  _venv="${GINC_VENV:-/home/nhanta/links/projects/def-miktiger/nhanta/ginc_env/bin/activate}"
  if [[ -f "${_venv}" ]]; then
    # shellcheck disable=SC1090
    source "${_venv}"
    echo "  eval venv=${_venv} python=$(command -v python)"
  else
    echo "ERROR: eval venv missing ${_venv} (set GINC_VENV)" >&2
    exit 2
  fi
  unset _venv || true
  export GINC_BENCH_METRIC_BASIS="${GINC_BENCH_METRIC_BASIS:-dosage}"
  # Experiment-region TSV: explicit EVAL window, else TRAIN_POS, else all shared.
  # Never fall back to Job C core (that drops TRAIN flanks vs baseline).
  if [[ -z "${GINC_EVAL_BP_WINDOWS:-}" || "${GINC_EVAL_BP_WINDOWS}" == "0" ]]; then
    if [[ -n "${GINC_TRAIN_POS_WINDOW:-}" && "${GINC_TRAIN_POS_WINDOW}" != "0" \
        && "${GINC_TRAIN_POS_WINDOW}" != "full" ]]; then
      export GINC_EVAL_BP_WINDOWS="${GINC_TRAIN_POS_WINDOW}"
    else
      export GINC_EVAL_BP_WINDOWS=0
    fi
  fi
  echo "  EVAL_WIN=${GINC_EVAL_BP_WINDOWS} (TRAIN_POS=${GINC_TRAIN_POS_WINDOW:-unset} JobC=${GINC_JOB_C_BP_WINDOWS:-0})"
  bash "${ROOT}/evaluation.sh" \
    -wgs_vcf "${GINC_WGS_VCF}" \
    -ginc_dir "${GINC_DIR}" \
    -data_name "${GINC_DATA_NAME}" \
    -chromosome "${_EVAL_CHROM}"
else
  echo "GINC_RUN_EVAL=0 — skip haplotype evaluation.sh"
fi

echo "Ideal-Impute job ${SLURM_JOB_ID:-local} finished at $(date)"
