#!/usr/bin/env bash
# Time classical Beagle phase + Beagle impute for Exp B window only.
# Writes ONLY under results/paper_boost60/runtime/ — never touches data/HGDP/beagle/.
set -euo pipefail

ROOT="/home/nhanta/links/projects/def-miktiger/nhanta/GINC"
OUT_DIR="${OUT_DIR:-${ROOT}/results/paper_boost60/runtime/beagle_bb}"
CHIP_VCF="${CHIP_VCF:-${ROOT}/data/HGDP/HGDP_chr7_50Kb_OMNI_missing.vcf.gz}"
REF_VCF="${REF_VCF:-${ROOT}/data/HGDP/ref_HGDP_chr7_50Kb_OMNI.vcf.gz}"
RATE_MAP="${RATE_MAP:-${ROOT}/data/HGDP/sub_gen_map_chr7.txt}"
# Paper Exp B window (VCF contigs are chrN)
CHROM="${CHROM:-chr7}"
REGION="${REGION:-chr7:101548413-105629677}"
NTHREADS="${NTHREADS:-${SLURM_CPUS_PER_TASK:-8}}"
BEAGLE_JAR="${BEAGLE_JAR:-${ROOT}/src/other_tools/bin/beagle.27Feb25.75f.jar}"
XMX="${XMX:-48g}"
# Hard cap so a bad map cannot burn the full wall allocation
STAGE_TIMEOUT_SEC="${STAGE_TIMEOUT_SEC:-3300}"
# 1=build monotonic PLINK map from rate file; 0=omit map (Beagle default rate)
USE_PLINK_MAP="${USE_PLINK_MAP:-1}"

mkdir -p "${OUT_DIR}"/{phase,impute,logs}
cd "${OUT_DIR}"

# Cluster login/compute often inject JAVA_TOOL_OPTIONS=-Xmx2g — strip for Beagle.
unset JAVA_TOOL_OPTIONS || true
export JAVA_TOOL_OPTIONS=""

if ! command -v java >/dev/null 2>&1; then
  module load StdEnv/2023 java/17.0.6 2>/dev/null \
    || module load StdEnv/2023 java/21.0.1 2>/dev/null \
    || module load StdEnv/2023 java/1.8.0_192 2>/dev/null \
    || true
fi
command -v java >/dev/null 2>&1 || { echo "ERROR: java not found" >&2; exit 1; }
[[ -f "${BEAGLE_JAR}" ]] || { echo "ERROR: missing Beagle jar: ${BEAGLE_JAR}" >&2; exit 1; }
[[ -f "${CHIP_VCF}" ]] || { echo "ERROR: missing chip VCF: ${CHIP_VCF}" >&2; exit 1; }
[[ -f "${REF_VCF}" ]] || { echo "ERROR: missing ref VCF: ${REF_VCF}" >&2; exit 1; }

MAP_ARGS=()
if [[ "${USE_PLINK_MAP}" == "1" ]]; then
  [[ -f "${RATE_MAP}" ]] || { echo "ERROR: missing rate map: ${RATE_MAP}" >&2; exit 1; }
  # Beagle PLINK map: CHR SNP cM BP; enforce nondecreasing cM (cummax) + unique sorted bp.
  MAP="${OUT_DIR}/chr7_plink.map"
  python3 - <<PY
from pathlib import Path
src = Path("${RATE_MAP}")
dst = Path("${MAP}")
rows = []
for line in src.open():
    parts = line.split()
    if len(parts) < 4:
        continue
    chrom, bp, _rate, cm = parts[0], int(parts[1]), parts[2], float(parts[3])
    rows.append((bp, chrom, cm))
rows.sort(key=lambda t: t[0])
cm_max = None
n = 0
with dst.open("w") as fout:
    prev_bp = None
    for bp, chrom, cm in rows:
        if prev_bp is not None and bp == prev_bp:
            continue
        if cm_max is None or cm < cm_max:
            cm = cm_max if cm_max is not None else cm
        cm_max = cm
        fout.write(f"{chrom}\t.\t{cm:.10f}\t{bp}\n")
        prev_bp = bp
        n += 1
if n < 1:
    raise SystemExit("empty PLINK map conversion")
print(f"[lean_runtime] wrote PLINK map n={n} -> {dst}")
PY
  MAP_ARGS=(map="${MAP}")
else
  echo "[lean_runtime] USE_PLINK_MAP=0 — Beagle default recombination (no map=)"
fi
TIMING_TSV="${OUT_DIR}/timing.tsv"
SUMMARY="${OUT_DIR}/SUMMARY.md"
: >"${TIMING_TSV}"
echo -e "stage\telapsed_sec\telapsed_hms\tmax_rss_kb\tstatus" >>"${TIMING_TSV}"

# No /usr/bin/time on rorqual compute nodes — wall clock via date + SECONDS.
run_timed() {
  local stage="$1"
  shift
  local log="${OUT_DIR}/logs/${stage}.stdout.log"
  local t0 t1 elapsed status=0
  t0=$(date +%s)
  set +e
  if command -v timeout >/dev/null 2>&1; then
    timeout --signal=TERM --kill-after=30s "${STAGE_TIMEOUT_SEC}" "$@" >"${log}" 2>&1
  else
    "$@" >"${log}" 2>&1
  fi
  status=$?
  set -e
  t1=$(date +%s)
  elapsed=$((t1 - t0))
  local hms
  hms=$(printf '%d:%02d:%02d' $((elapsed / 3600)) $(((elapsed % 3600) / 60)) $((elapsed % 60)))
  echo -e "${stage}\t${elapsed}\t${hms}\tNA\t${status}" >>"${TIMING_TSV}"
  echo "[lean_runtime] ${stage}: ${hms} (${elapsed}s) status=${status}"
  if [[ "${status}" -ne 0 ]]; then
    echo "[lean_runtime] --- last 40 lines of ${log} ---" >&2
    tail -40 "${log}" >&2 || true
  fi
  return "${status}"
}

PHASE_OUT="${OUT_DIR}/phase/HGDP_chr7_50Kb_OMNI_missing.phased"
IMPUTE_OUT="${OUT_DIR}/impute/HGDP_chr7_50Kb_OMNI_missing.imputed"

echo "[lean_runtime] java=$(JAVA_TOOL_OPTIONS= java -version 2>&1 | head -1)"
echo "[lean_runtime] jar=${BEAGLE_JAR} Xmx=${XMX}"
echo "[lean_runtime] chrom=${CHROM} region=${REGION} nthreads=${NTHREADS}"
echo "[lean_runtime] out=${OUT_DIR}"

run_timed phase env -u JAVA_TOOL_OPTIONS java "-Xmx${XMX}" -jar "${BEAGLE_JAR}" \
  gt="${CHIP_VCF}" \
  ref="${REF_VCF}" \
  "${MAP_ARGS[@]}" \
  out="${PHASE_OUT}" \
  chrom="${REGION}" \
  impute=false \
  nthreads="${NTHREADS}" \
  || { echo "ERROR: phase failed" >&2; exit 1; }

PHASE_VCF="${PHASE_OUT}.vcf.gz"
if [[ ! -f "${PHASE_VCF}" ]]; then
  if [[ -f "${PHASE_OUT}.vcf" ]]; then
    PHASE_VCF="${PHASE_OUT}.vcf"
  else
    echo "ERROR: phased VCF not found under ${PHASE_OUT}*" >&2
    ls -la "${OUT_DIR}/phase/" >&2 || true
    exit 1
  fi
fi

run_timed impute env -u JAVA_TOOL_OPTIONS java "-Xmx${XMX}" -jar "${BEAGLE_JAR}" \
  gt="${PHASE_VCF}" \
  ref="${REF_VCF}" \
  "${MAP_ARGS[@]}" \
  out="${IMPUTE_OUT}" \
  chrom="${REGION}" \
  gp=true \
  ap=true \
  nthreads="${NTHREADS}" \
  || { echo "ERROR: impute failed" >&2; exit 1; }

PHASE_SEC=$(awk -F'\t' '$1=="phase"{print $2}' "${TIMING_TSV}")
IMPUTE_SEC=$(awk -F'\t' '$1=="impute"{print $2}' "${TIMING_TSV}")
TOTAL_SEC=$((PHASE_SEC + IMPUTE_SEC))
TOTAL_HMS=$(printf '%d:%02d:%02d' $((TOTAL_SEC / 3600)) $(((TOTAL_SEC % 3600) / 60)) $((TOTAL_SEC % 60)))

cat >"${SUMMARY}" <<EOF
# Classical Beagle×Beagle timing — Exp B window (lean)

| Field | Value |
|-------|-------|
| Window | \`${REGION}\` |
| Chip | \`${CHIP_VCF}\` |
| Ref | \`${REF_VCF}\` |
| Beagle jar | \`${BEAGLE_JAR}\` |
| Threads | ${NTHREADS} |
| Phase wall | $(awk -F'\t' '$1=="phase"{print $3}' "${TIMING_TSV}") (${PHASE_SEC}s) |
| Impute wall | $(awk -F'\t' '$1=="impute"{print $3}' "${TIMING_TSV}") (${IMPUTE_SEC}s) |
| **Total classical** | **${TOTAL_HMS} (${TOTAL_SEC}s)** |
| Output root | \`${OUT_DIR}\` (isolated; production \`data/HGDP/beagle/\` untouched) |

Scope: end-to-end chip→VCF classical latency for one hero cell. Not comparable 1:1 to GINC Ideal refine (post-imputation).
EOF

echo "[lean_runtime] DONE total=${TOTAL_HMS}"
cat "${TIMING_TSV}"
cat "${SUMMARY}"
