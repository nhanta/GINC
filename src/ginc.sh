#!/bin/bash

# Ensure tools are in PATH - Loaded via Slurm modules or environment activation
# export PATH="/home/minhnth/anaconda3/envs/gip/bin:$PATH"

# Default values
num_cpus=0
num_gpus=1
batch_size=200
alpha=100
beta=1000
hint_rate=0.7
ref_panel=""
genetic_map=""
clusters=256
num_epochs=1000
mode="refine"
chunk_size=0
ref_map_blend=1.0
impute_vcf=""
impute_confidence=""
impute_info_r2=""
impute_tool="auto"
use_impute_confidence="auto"
qc_tool_confidence_only=""
identity_mode=""
force_hap_convert=0
export_only=0
reuse_input_hap=0

# Lean rare-cover product defaults (same as Ideal shell; override via env).
# Keep LOCAL_UNION=0 + GENETIC_LD=0 — do not opt into those (RAM/wall).
export GINC_PBWT_LOCAL_UNION="${GINC_PBWT_LOCAL_UNION:-0}"
export GINC_PBWT_GENETIC_LD_SUBBLOCKS="${GINC_PBWT_GENETIC_LD_SUBBLOCKS:-0}"
export GINC_PBWT_RARE_INJECT="${GINC_PBWT_RARE_INJECT:-1}"
export GINC_PBWT_CHIP_AGREE_RARE_SLOTS="${GINC_PBWT_CHIP_AGREE_RARE_SLOTS:-16}"
export GINC_LS_RARE_STATE_SLOTS="${GINC_LS_RARE_STATE_SLOTS:-16}"
export GINC_PBWT_RARE_INJECT_APPEND="${GINC_PBWT_RARE_INJECT_APPEND:-0}"
export GINC_PBWT_LD_MERGE_RERANK="${GINC_PBWT_LD_MERGE_RERANK:-0}"
export GINC_PBWT_COVER_AUTO_BUMP="${GINC_PBWT_COVER_AUTO_BUMP:-0}"

# Patch selected GT cells into the original VCF template. Coordinates, samples,
# INFO, and non-GT FORMAT fields come from the template VCF.
export_imputed_vcf() {
    local template_vcf="$1"
    local legend_gz="$2"
    local imputed_hap="$3"
    local qc_mask_hap="$4"
    local out_vcf_gz="$5"

    local out_vcf="${out_vcf_gz%.gz}"
    local filled_tmp="${out_vcf_gz}.fill-tags.tmp"
    local qc_mask_args=()

    if [ -n "$qc_mask_hap" ] && [ -f "$qc_mask_hap" ]; then
        qc_mask_args=(--qc-mask "$qc_mask_hap")
    else
        echo "ERROR: qc_mask sidecar not found: ${qc_mask_hap}"
        return 1
    fi

    echo "- Patch model GT at qc_mask positions into template VCF -> ${out_vcf_gz}"
    local dose_args=()
    local dose_hap=""
    case "$imputed_hap" in
      *.hap.gz) dose_hap="${imputed_hap%.hap.gz}.dose.hap" ;;
      *.hap) dose_hap="${imputed_hap%.hap}.dose.hap" ;;
    esac
    if [ -n "$dose_hap" ] && [ -f "$dose_hap" ]; then
      dose_args=(--dosage-hap "$dose_hap")
      echo "- FORMAT/DS from ${dose_hap}"
      # Ideal refine softblend: blend template Beagle DS on Q (env-driven).
      if [ -n "${GINC_REFINE_EXPORT_BLEND:-}" ]; then
        dose_args+=(--dosage-blend "${GINC_REFINE_EXPORT_BLEND}")
        echo "- FORMAT/DS blend α=${GINC_REFINE_EXPORT_BLEND} (template∩model on Q)"
      fi
    fi

    python3 ginc/patch_vcf_gt.py \
        --template-vcf "$template_vcf" \
        --legend "$legend_gz" \
        --imputed-hap "$imputed_hap" \
        "${qc_mask_args[@]}" \
        "${dose_args[@]}" \
        --output-vcf "$out_vcf" \
        || { echo "ERROR: patch_vcf_gt.py failed"; return 1; }

    # Some source VCFs have records like "chr19" but lack the matching
    # ##contig header. bcftools +fill-tags can fail after GT patching in that
    # case, so add only the missing contig declarations before compression.
    local contig_tmp="${out_vcf}.missing_contigs.$$"
    local contig_vcf_tmp="${out_vcf}.with_contigs.$$"
    awk '
      BEGIN { FS = OFS = "\t" }
      /^##contig=<ID=/ {
        id = $0
        sub(/^##contig=<ID=/, "", id)
        sub(/[>,].*$/, "", id)
        contig[id] = 1
        next
      }
      /^#/ { next }
      {
        if (!seen[$1]++) {
          chrom[++n] = $1
        }
      }
      END {
        for (i = 1; i <= n; i++) {
          if (!(chrom[i] in contig)) {
            print "##contig=<ID=" chrom[i] ">"
          }
        }
      }
    ' "$out_vcf" > "$contig_tmp"
    if [ -s "$contig_tmp" ]; then
        echo "- Adding missing VCF contig header lines:"
        sed 's/^/  /' "$contig_tmp"
        awk '
          FNR == NR { extra = extra $0 ORS; next }
          /^#CHROM/ && !done { printf "%s", extra; done = 1 }
          { print }
        ' "$contig_tmp" "$out_vcf" > "$contig_vcf_tmp" \
            || { echo "ERROR: failed to inject contig headers"; rm -f "$contig_tmp" "$contig_vcf_tmp"; return 1; }
        mv -f "$contig_vcf_tmp" "$out_vcf"
    fi
    rm -f "$contig_tmp" "$contig_vcf_tmp"

    bgzip -f "$out_vcf" \
        || { echo "ERROR: bgzip failed for ${out_vcf}"; return 1; }
    rm -f "$filled_tmp"
    if bcftools +fill-tags "$out_vcf_gz" -Oz -o "$filled_tmp" -- -t AN,AC,AF; then
        mv -f "$filled_tmp" "$out_vcf_gz"
    else
        echo "WARNING: fill-tags on patched VCF failed; keeping patched GT VCF without refreshed INFO/AC,AN,AF."
        rm -f "$filled_tmp"
    fi

    bcftools index -f "$out_vcf_gz" \
        || { echo "ERROR: bcftools index failed"; return 1; }

    local n_out
    n_out=$(bcftools view -H "$out_vcf_gz" 2>/dev/null | wc -l | tr -d ' ')
    if [ "${n_out:-0}" -eq 0 ]; then
        echo "ERROR: export produced empty VCF: ${out_vcf_gz}"
        return 1
    fi
    echo "- Export OK: ${out_vcf_gz} (${n_out} variants)"
    return 0
}

# Normalize bcftools hap marker '*':
# - token "*" is missing -> "?"
# - suffix markers like "0*" / "1*" keep the allele -> "0" / "1"
map_hap_missing_chars() {
    local hap_file="$1"
    if [ -f "$hap_file" ] && grep -q '\*' "$hap_file" 2>/dev/null; then
        echo "- Normalizing '*' markers in ${hap_file} ..."
        sed -i -E 's/(^|[[:space:]])\*([[:space:]]|$)/\1?\2/g; s/\*//g' "$hap_file"
    fi
}

validate_hap_bundle() {
    local base="$1"
    local label="${2:-hap bundle}"

    if [ ! -s "${base}.hap" ]; then
        echo "ERROR: ${label} missing or empty hap: ${base}.hap"
        return 1
    fi
    if [ ! -s "${base}.legend.gz" ]; then
        echo "ERROR: ${label} missing or empty legend: ${base}.legend.gz"
        return 1
    fi
    if ! gzip -t "${base}.legend.gz" 2>/dev/null; then
        echo "ERROR: ${label} invalid gzip legend: ${base}.legend.gz"
        return 1
    fi
    if [ "$(zcat "${base}.legend.gz" | wc -l | tr -d ' ')" -le 1 ]; then
        echo "ERROR: ${label} legend has no variant rows: ${base}.legend.gz"
        return 1
    fi
    if [ ! -s "${base}.samples" ]; then
        echo "ERROR: ${label} missing or empty samples: ${base}.samples"
        return 1
    fi
}

# Convert VCF -> hap/legend/samples only when missing or source VCF is newer.
# Optional GINC_TRAIN_POS_WINDOW=chr:start-end (bcftools -r) restricts sites
# before convert — budget-focused smoke on hard regions; empty = full VCF.
ensure_hap_from_vcf() {
    local base="$1"
    local vcf_gz="$2"
    local force="${3:-0}"
    local region="${GINC_TRAIN_POS_WINDOW:-}"
    local convert_vcf="$vcf_gz"
    local region_tmp=""

    if [ -n "$region" ]; then
        # Region filter invalidates any prior full-chrom .hap cache.
        force=1
    fi

    local need=1
    if [ "$force" -eq 0 ] \
        && [ -f "${base}.hap" ] \
        && [ -f "${base}.legend.gz" ] \
        && [ -f "${base}.samples" ]; then
        if [ ! -f "$vcf_gz" ]; then
            need=0
            echo "- Reusing existing ${base}.hap (no VCF to compare)."
        elif [ ! "${base}.hap" -ot "$vcf_gz" ]; then
            need=0
            echo "- Reusing existing ${base}.hap (up-to-date with ${vcf_gz})."
        fi
    fi

    if [ "$need" -eq 1 ]; then
        if [ -n "$region" ]; then
            if [ ! -f "${vcf_gz}.tbi" ] && [ ! -f "${vcf_gz}.csi" ]; then
                echo "- Indexing ${vcf_gz} for region filter ${region}"
                bcftools index -t "$vcf_gz" \
                    || { echo "ERROR: bcftools index failed for ${vcf_gz}"; return 1; }
            fi
            region_tmp="${base}.train_region.$$.vcf.gz"
            echo "- bcftools view -r ${region} ${vcf_gz} -> ${region_tmp}"
            bcftools view -r "$region" -Oz -o "$region_tmp" "$vcf_gz" \
                || { echo "ERROR: bcftools view -r failed for ${region}"; rm -f "$region_tmp"; return 1; }
            bcftools index -t "$region_tmp" || true
            convert_vcf="$region_tmp"
        fi
        echo "- bcftools convert --haplegendsample ${base} ${convert_vcf}"
        rm -f "${base}.hap" "${base}.hap.gz" "${base}.legend.gz" "${base}.samples"
        bcftools convert --haplegendsample "${base}" "$convert_vcf" \
            || { echo "ERROR: bcftools convert failed for ${convert_vcf}"; rm -f "$region_tmp"; return 1; }
        if [ -n "$region_tmp" ]; then
            rm -f "$region_tmp" "${region_tmp}.tbi"
        fi
        [ -s "${base}.hap.gz" ] \
            || { echo "ERROR: bcftools convert did not produce ${base}.hap.gz"; return 1; }
        gunzip -f "${base}.hap.gz" \
            || { echo "ERROR: gunzip failed for ${base}.hap.gz"; return 1; }
        map_hap_missing_chars "${base}.hap"
    elif [ -f "${base}.hap.gz" ] && [ ! -f "${base}.hap" ]; then
        gunzip -f "${base}.hap.gz" \
            || { echo "ERROR: gunzip failed for ${base}.hap.gz"; return 1; }
        map_hap_missing_chars "${base}.hap"
    fi
    validate_hap_bundle "$base" "target/chip"
}

# Function to display usage
usage() {
    echo "Usage: $0 -data_path <path> -data_name <name> -ref_panel <path> [-genetic_map <path>] [-chip_path <path>] [-num_cpus <number>] [-num_gpus <number>] [-batch_size <number>] [-iterations <number>] [-clusters <number>] [-mode <infer|refine>] [-chunk_size <number>] [-impute_vcf <path>] [-impute_confidence <path>] [-impute_info_r2 <path>] [-impute_tool auto|beagle|minimac|impute] [-no_impute_confidence] [-qc_tool_confidence_only] [-identity_mode] [-force_hap_convert] [-export_only] [-reuse_input_hap]"
    exit 1
}

# Parse command line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -data_path) data_path="${2%/}"; shift ;;
        -data_name) data_name="${2%.}"; shift ;;
        -chip_path) chip_path="$2"; shift ;;
        -ref_panel) ref_panel="$2"; shift ;;
        -genetic_map) genetic_map="$2"; shift ;;
        -batch_size) batch_size="$2"; shift ;;
        -alpha) alpha="$2"; shift ;;
        -beta) beta="$2"; shift ;;
        -hint_rate) hint_rate="$2"; shift ;;
        -num_cpus) num_cpus="$2"; shift ;;
        -num_gpus) num_gpus="$2"; shift ;;
        -iterations) num_epochs="$2"; shift ;;
        -clusters) clusters="$2"; shift ;;
        -mode) mode="$2"; shift ;;
        -chunk_size) chunk_size="$2"; shift ;;
        -ref_map_blend) ref_map_blend="$2"; shift ;;
        -impute_vcf) impute_vcf="$2"; shift ;;
        -impute_confidence) impute_confidence="$2"; shift ;;
        -impute_info_r2) impute_info_r2="$2"; shift ;;
        -impute_tool) impute_tool="$2"; shift ;;
        # Boolean flags: do not inner-shift — the loop's trailing shift
        # consumes the flag. An extra shift here would eat the next argv.
        -no_impute_confidence) use_impute_confidence="off" ;;
        -qc_tool_confidence_only) qc_tool_confidence_only="1" ;;
        -identity_mode) identity_mode="1" ;;
        -force_hap_convert) force_hap_convert=1 ;;
        -export_only) export_only=1 ;;
        -reuse_input_hap) reuse_input_hap=1 ;;
        *) echo "Unknown parameter passed: $1"; usage ;;
    esac
    shift
done

# Check if required parameters are provided
if [ -z "$data_path" ] || [ -z "$data_name" ] ; then
    usage
fi

# Log the input parameters
echo "Running with the following parameters:"
echo "Data path: $data_path"
echo "Data name: $data_name"
echo "Reference panel: $ref_panel"
echo "Batch size: $batch_size"
echo "Genetic maps: $genetic_map"
echo "Alpha: $alpha"
echo "Beta: $beta"
echo "Hint rate: $hint_rate"
echo "Clusters: $clusters"
echo "Number of epochs: $num_epochs"
echo "CPUs: $num_cpus"
echo "GPUs: $num_gpus"
echo "Mode: $mode"
echo "Chunk size: $chunk_size"
echo "Identity mode: ${identity_mode:-0}"
echo "Force hap convert: $force_hap_convert"
echo "Export only: $export_only"
echo "Reuse input hap: $reuse_input_hap"

# Create output directory
output="${data_path}/ginc/"
mkdir -p "${output}"

log=$(readlink -f "${output}/${data_name}".log)
echo "Log file: ${log}"

{
set -o pipefail
IMPUTED_PREFIX="${output}/${data_name}.imputed"

if [ "$export_only" = "1" ]; then
  echo "Remove prior VCF outputs only (-export_only keeps .imputed.hap/.gz):"
  for f in \
    "${IMPUTED_PREFIX}.vcf" \
    "${IMPUTED_PREFIX}.vcf.gz" \
    "${IMPUTED_PREFIX}.vcf.gz.tbi" \
    "${IMPUTED_PREFIX}.gt.vcf" \
    "${IMPUTED_PREFIX}.gt.vcf.gz" \
    "${IMPUTED_PREFIX}.gt.vcf.gz.tbi" \
    "${IMPUTED_PREFIX}.vcf.gz.fill-tags.tmp"
  do
    if [ -e "$f" ]; then
      echo "- rm $f"
      rm -f "$f"
    fi
  done
else
  echo "Remove prior GINC output artifacts (full run — train from scratch):"
  for f in \
    "${IMPUTED_PREFIX}.hap" \
    "${IMPUTED_PREFIX}.hap.gz" \
    "${IMPUTED_PREFIX}.vcf" \
    "${IMPUTED_PREFIX}.vcf.gz" \
    "${IMPUTED_PREFIX}.vcf.gz.tbi" \
    "${IMPUTED_PREFIX}.gt.vcf" \
    "${IMPUTED_PREFIX}.gt.vcf.gz" \
    "${IMPUTED_PREFIX}.gt.vcf.gz.tbi" \
    "${IMPUTED_PREFIX}.qc_mask.hap" \
    "${IMPUTED_PREFIX}.vcf.gz.fill-tags.tmp" \
    "${IMPUTED_PREFIX}.samples" \
    "${IMPUTED_PREFIX}.legend.gz"
  do
    if [ -e "$f" ]; then
      echo "- rm $f"
      rm -f "$f"
    fi
  done
fi

gz="${data_path}/${data_name}.vcf.gz"

if [ "$export_only" = "1" ]; then
  echo "-export_only: skip training; VCF export from existing ginc/${data_name}.imputed.hap(.gz)"
  if [ ! -f "$gz" ]; then
    echo "ERROR: template VCF not found: ${gz}"
    exit 1
  fi
  if [ ! -f "${output}/${data_name}.imputed.hap" ] && [ ! -f "${output}/${data_name}.imputed.hap.gz" ]; then
    echo "ERROR: missing ${output}/${data_name}.imputed.hap or .imputed.hap.gz"
    exit 1
  fi
elif [ -n "$ref_panel" ]; then
  echo "Find intersection and convert diplotype reference panel to haplotype one:"

  if [ ! -f "$gz" ]; then
      bgzip -c "${data_path}/${data_name}.vcf" > "$gz"
      echo "Compressed ${data_path}/${data_name}.vcf to ${gz}."
  fi

  if [ ! -f "${gz}.tbi" ]; then
      tabix -p vcf "$gz"
      echo "Indexed ${gz} with tabix."
  fi

  # Full run: always refresh target/chip .hap from VCF (same as legacy ginc.sh rm+convert).
  # Opt-in -reuse_input_hap to skip when VCF unchanged.
  HAP_FORCE="$force_hap_convert"
  if [ "$reuse_input_hap" != "1" ]; then
    HAP_FORCE=1
  fi

  ensure_hap_from_vcf "${data_path}/${data_name}" "$gz" "$HAP_FORCE" \
    || exit 1

  if [ -n "$chip_path" ]; then
    echo "Convert Chip ground truth data:"
    ensure_hap_from_vcf "${data_path}/chip_data" "$chip_path" "$HAP_FORCE" \
      || exit 1
  fi

  if [ ! -f "${data_path}/ref_panel.hap" ] || [ "$force_hap_convert" -eq 1 ] \
      || [ -n "${GINC_TRAIN_POS_WINDOW:-}" ]; then
    echo "Convert reference panel from diplotype to haplotype:"
    ref_convert="${ref_panel}"
    ref_region_tmp=""
    if [ -n "${GINC_TRAIN_POS_WINDOW:-}" ]; then
      if [ ! -f "${ref_panel}.tbi" ] && [ ! -f "${ref_panel}.csi" ]; then
        echo "- Indexing ${ref_panel} for region filter ${GINC_TRAIN_POS_WINDOW}"
        bcftools index -t "${ref_panel}" \
          || { echo "ERROR: bcftools index failed for ${ref_panel}"; exit 1; }
      fi
      ref_region_tmp="${data_path}/ref_panel.train_region.$$.vcf.gz"
      echo "- bcftools view -r ${GINC_TRAIN_POS_WINDOW} ${ref_panel} -> ${ref_region_tmp}"
      bcftools view -r "${GINC_TRAIN_POS_WINDOW}" -Oz -o "${ref_region_tmp}" "${ref_panel}" \
        || { echo "ERROR: bcftools view -r failed for ref"; rm -f "${ref_region_tmp}"; exit 1; }
      ref_convert="${ref_region_tmp}"
    fi
    bcftools convert --haplegendsample "${data_path}/ref_panel" "${ref_convert}"
    if [ -n "${ref_region_tmp}" ]; then
      rm -f "${ref_region_tmp}" "${ref_region_tmp}.tbi"
    fi
    gunzip -f "${data_path}/ref_panel.hap.gz"
    map_hap_missing_chars "${data_path}/ref_panel.hap"
  else
    echo "- Reusing existing ${data_path}/ref_panel.hap"
    if [ -f "${data_path}/ref_panel.hap.gz" ] && [ ! -f "${data_path}/ref_panel.hap" ]; then
      gunzip -f "${data_path}/ref_panel.hap.gz"
      map_hap_missing_chars "${data_path}/ref_panel.hap"
    fi
    map_hap_missing_chars "${data_path}/ref_panel.hap"
  fi
fi

# --- Helper to run command with resource usage ---
run_with_time() {
    local name="$1"; shift
    echo "--- Running $name ---"
    # Find the 'time' binary (preferring the GNU version for the -f flag)
    local time_cmd
    if command -v time >/dev/null 2>&1; then
        time_cmd="time"
    elif [ -x "/usr/bin/time" ]; then
        time_cmd="/usr/bin/time"
    elif [ -x "/bin/time" ]; then
        time_cmd="/bin/time"
    fi

    if [ -n "$time_cmd" ]; then
        $time_cmd -f "\n[$name] Elapsed: %E | CPU: %P | MaxMem: %M KB | Exit: %x\n" "$@"
    else
        # Fallback to shell builtin time (doesn't support -f but prevents crash)
        time "$@"
    fi
    echo ""
}

if [ "$export_only" != "1" ] && [ -n "$ref_panel" ] && [ -n "$genetic_map" ]; then
  echo "Run imputation with the reference panel: ${gz}"

  # --- Align raw genetic map to target legend positions ---
  legend_gz="${data_path}/${data_name}.legend.gz"
  if [ ! -f "$legend_gz" ]; then
    echo "ERROR: legend file not found: ${legend_gz}"
    exit 1
  fi

  # Detect chromosome/contig from the target VCF (first data record).
  CHR=$(bcftools view -H "${data_path}/${data_name}.vcf.gz" 2>/dev/null | head -n 1 | awk '{print $1}')
  if [ -z "$CHR" ]; then
    echo "ERROR: could not detect chromosome from ${data_path}/${data_name}.vcf.gz"
    exit 1
  fi
  echo "- Detected chromosome: ${CHR}"

  aligned_gen_map="${data_path}/${data_name}.aligned_gen_map.txt"
  need_align=1
  if [ -s "$aligned_gen_map" ] \
      && [ ! "$genetic_map" -ot "$aligned_gen_map" ] \
      && [ ! "$legend_gz" -ot "$aligned_gen_map" ] \
      && { [ ! -f "${data_path}/ref_panel.hap" ] || [ ! "${data_path}/ref_panel.hap" -ot "$aligned_gen_map" ]; }; then
    need_align=0
    echo "- Reusing aligned genetic map: ${aligned_gen_map}"
  fi
  if [ "$need_align" -eq 1 ]; then
    echo "- Aligning raw genetic map to target legend positions (ref-LD blend=${ref_map_blend})..."
    python3 ginc/align_gen_map.py \
      --raw "${genetic_map}" \
      --legend "${legend_gz}" \
      --chr "${CHR}" \
      --out "${aligned_gen_map}" \
      --ref_hap "${data_path}/ref_panel.hap" \
      --ref_blend "${ref_map_blend}" \
      || { echo "ERROR: align_gen_map.py failed (raw=${genetic_map}, legend=${legend_gz}, chr=${CHR})"; exit 1; }
    if [ ! -s "${aligned_gen_map}" ]; then
      echo "ERROR: aligned genetic map not produced or empty: ${aligned_gen_map}"
      exit 1
    fi
  fi

  echo "python3 ginc/main.py --ref_panel ${data_path}/ref_panel.hap --missing_data ${data_path}/${data_name}.hap"

  # --- Refine QC: GP/DS/R2 from imputed VCF (Beagle/Minimac/IMPUTE) when available ---
  # Ideal B1 stays -mode infer (Mode-I chip_only) but option-1 export still needs
  # Beagle tool suspicion for hap_qc tool_topk / use_tool_confidence.
  impute_vcf_for_qc=""
  impute_confidence_for_qc=""
  impute_info_r2_for_qc=""
  _want_tool_qc=0
  if [ "$use_impute_confidence" != "off" ]; then
    if [ "$mode" = "refine" ]; then
      _want_tool_qc=1
    elif [ "${GINC_IDEAL_REFINE_QC_EXPORT:-0}" = "1" ]; then
      _want_tool_qc=1
      echo "- QC tool confidence: Ideal refine-qc export on (mode=${mode}; load Beagle GP/DS if present)"
    fi
  fi

  if [ "$_want_tool_qc" = "1" ]; then
    # Prefer explicit sidecar/VCF flags from caller (Ideal cached suspicion.hap)
    # before auto-detecting ${gz} -- otherwise every infer run re-streams Beagle VCF (~5min).
    if [ -n "$impute_confidence" ] && [ -f "$impute_confidence" ]; then
      impute_confidence_for_qc="$impute_confidence"
      echo "- QC tool confidence: -impute_confidence ${impute_confidence}"
    elif [ -n "$impute_vcf" ] && [ -f "$impute_vcf" ]; then
      if [ ! -f "${impute_vcf}.tbi" ] && [ ! -f "${impute_vcf}.csi" ]; then
        echo "- Indexing imputed VCF for QC confidence: ${impute_vcf}"
        tabix -p vcf "$impute_vcf" || {
          echo "WARNING: tabix failed for ${impute_vcf}; QC may fail to read VCF."
        }
      fi
      impute_vcf_for_qc="$impute_vcf"
      echo "- QC tool confidence: -impute_vcf ${impute_vcf}"
    else
      resolved_vcf="${gz}"
      if [ -f "$resolved_vcf" ]; then
        if [ ! -f "${resolved_vcf}.tbi" ] && [ ! -f "${resolved_vcf}.csi" ]; then
          echo "- Indexing imputed VCF for QC confidence: ${resolved_vcf}"
          tabix -p vcf "$resolved_vcf" || {
            echo "WARNING: tabix failed for ${resolved_vcf}; QC may fail to read VCF."
          }
        fi
        impute_vcf_for_qc="$resolved_vcf"
        echo "- QC tool confidence: -impute_vcf ${resolved_vcf}"
      elif [ -f "${data_path}/${data_name}.suspicion.hap" ]; then
        impute_confidence_for_qc="${data_path}/${data_name}.suspicion.hap"
        echo "- QC tool confidence: -impute_confidence ${impute_confidence_for_qc}"
      else
        echo "- QC tool confidence: no VCF/sidecar found (heuristic QC only)."
      fi
    fi

    if [ -z "$impute_vcf_for_qc" ] && [ -z "$impute_confidence_for_qc" ]; then
      resolved_r2=""
      if [ -n "$impute_info_r2" ] && [ -f "$impute_info_r2" ]; then
        resolved_r2="$impute_info_r2"
      elif [ -f "${data_path}/${data_name}.r2.txt" ]; then
        resolved_r2="${data_path}/${data_name}.r2.txt"
      elif [ -f "${data_path}/${data_name}.info_r2.txt" ]; then
        resolved_r2="${data_path}/${data_name}.info_r2.txt"
      fi
      if [ -n "$resolved_r2" ]; then
        impute_info_r2_for_qc="$resolved_r2"
        echo "- QC tool confidence: -impute_info_r2 ${resolved_r2}"
      fi
    fi
  elif [ "$use_impute_confidence" = "off" ]; then
    echo "- QC tool confidence: disabled (-no_impute_confidence)."
  fi
  unset _want_tool_qc || true
  SECONDS=0
  ginc_exit=0
  if [ "$identity_mode" = "1" ]; then
    echo "- Identity mode: skipping GINC model (output VCF = source VCF)."
  else
    # Optional line coverage (cleanup audits): GINC_COVERAGE_RC names a coverage
    # rcfile and GINC_COVERAGE_LIB the directory that holds the coverage package.
    _ginc_py=(python3)
    if [[ -n "${GINC_COVERAGE_RC:-}" ]]; then
      export PYTHONPATH="${GINC_COVERAGE_LIB:?set GINC_COVERAGE_LIB}:$(cd ginc && pwd)${PYTHONPATH:+:${PYTHONPATH}}"
      _ginc_py=(python3 -m coverage run --rcfile="${GINC_COVERAGE_RC}")
    fi
    run_with_time "GINC 0.1" \
    "${_ginc_py[@]}" ginc/main.py \
    -ref_panel "${data_path}/ref_panel.hap" \
    -missing_data "${data_path}/${data_name}.hap" \
    ${chip_path:+-chip_path "${data_path}/chip_data.hap"} \
    ${impute_vcf_for_qc:+-impute_vcf "${impute_vcf_for_qc}"} \
    ${impute_confidence_for_qc:+-impute_confidence "${impute_confidence_for_qc}"} \
    ${impute_info_r2_for_qc:+-impute_info_r2 "${impute_info_r2_for_qc}"} \
    ${impute_vcf_for_qc:+-impute_tool "${impute_tool}"} \
    -aligned_gen_map "${aligned_gen_map}" \
    -output_data "${output}/${data_name}.imputed.hap" \
    -qc_mask_output "${output}/${data_name}.imputed.qc_mask.hap" \
    -dosage_output "${output}/${data_name}.imputed.dose.hap" \
    -batch_size "${batch_size}" \
    -alpha "${alpha}" \
    -beta "${beta}" \
    -hint_rate "${hint_rate}" \
    -iterations "${num_epochs}" \
    -num_cpus "${num_cpus}" \
    -num_gpus "${num_gpus}" \
    -clusters "${clusters}" \
    -mode "${mode}" \
    -chunk_size "${chunk_size}" \
    ${qc_tool_confidence_only:+-qc_tool_confidence_only}
    ginc_exit=$?
    if [ "$ginc_exit" -ne 0 ]; then
      echo "ERROR: GINC main.py failed (exit ${ginc_exit}). Skipping VCF export."
      exit "$ginc_exit"
    fi
  fi
else
  echo "Lack of input data, check existence of reference panel and genetic map file" 
fi

echo -e "- Sample: ${data_name}\n $(date -d@${SECONDS} -u +%H:%M:%S) seconds elapsed.\n"

if [ "$export_only" = "1" ] || { [ -n "$ref_panel" ] && [ -n "$genetic_map" ] && [ -n "$gz" ]; }; then
echo "Export imputed data:"

if [ "$identity_mode" = "1" ]; then
  echo "- Identity mode: copy ${gz} -> ${output}/${data_name}.imputed.vcf.gz"
  cp "${gz}" "${output}/${data_name}.imputed.vcf.gz"
  bcftools index -f "${output}/${data_name}.imputed.vcf.gz"
else
  echo "- Patch model GT at qc_mask positions into original VCF"
  if ! validate_hap_bundle "${data_path}/${data_name}" "target export input"; then
    echo "- Rebuilding target hap/legend bundle for export..."
    ensure_hap_from_vcf "${data_path}/${data_name}" "$gz" 1 \
      || exit 1
  fi
  HAP_PREFIX="${output}/${data_name}.imputed"
  QC_MASK_HAP="${HAP_PREFIX}.qc_mask.hap"
  HAP_FILE=""
  # Prefer uncompressed .hap from this run. A leftover .hap.gz from an older
  # job would otherwise supply stale GT while dose.hap is new (Job C DS/GT skew).
  if [ -f "${HAP_PREFIX}.hap" ]; then
    HAP_FILE="${HAP_PREFIX}.hap"
  elif [ -f "${HAP_PREFIX}.hap.gz" ]; then
    echo "- Using existing ${HAP_PREFIX}.hap.gz"
    HAP_FILE="${HAP_PREFIX}.hap.gz"
  else
    echo "ERROR: missing ${HAP_PREFIX}.hap or ${HAP_PREFIX}.hap.gz (GINC did not produce output)."
    exit 1
  fi

  # Hap/legend may be TRAIN_POS-clipped; template must match 1:1 for patch+DS.
  TEMPLATE_VCF="$gz"
  TEMPLATE_TMP=""
  _export_region="${GINC_TRAIN_POS_WINDOW:-}"
  if [ -n "$_export_region" ] && [ "$_export_region" != "0" ]; then
    if [ ! -f "${gz}.tbi" ] && [ ! -f "${gz}.csi" ]; then
      echo "- Indexing ${gz} for export template region ${_export_region}"
      bcftools index -t "$gz" \
        || { echo "ERROR: bcftools index failed for ${gz}"; exit 1; }
    fi
    TEMPLATE_TMP="${output}/${data_name}.export_template.$$.vcf.gz"
    echo "- Export template: bcftools view -r ${_export_region} ${gz} -> ${TEMPLATE_TMP}"
    bcftools view -r "$_export_region" -Oz -o "$TEMPLATE_TMP" "$gz" \
      || { echo "ERROR: bcftools view -r failed for export template"; rm -f "$TEMPLATE_TMP"; exit 1; }
    bcftools index -t "$TEMPLATE_TMP" || true
    TEMPLATE_VCF="$TEMPLATE_TMP"
  fi

  export_imputed_vcf "$TEMPLATE_VCF" "${data_path}/${data_name}.legend.gz" "$HAP_FILE" "$QC_MASK_HAP" "${output}/${data_name}.imputed.vcf.gz" \
    || { rm -f "$TEMPLATE_TMP" "${TEMPLATE_TMP}.tbi" "${TEMPLATE_TMP}.csi"; exit 1; }
  rm -f "$TEMPLATE_TMP" "${TEMPLATE_TMP}.tbi" "${TEMPLATE_TMP}.csi"
fi
fi

} |& tee -a "${log}"
pipe_exit=${PIPESTATUS[0]}
if [ "$pipe_exit" -ne 0 ]; then
  # Plain message only — do not embed nested paren forms in comments here.
  echo "ERROR: ginc.sh failed exit=${pipe_exit}. See ${log}"
  exit "$pipe_exit"
fi

echo "Execution complete."
