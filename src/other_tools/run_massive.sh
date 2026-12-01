#!/usr/bin/env bash
# run_massive.sh
set -o errexit
set -o nounset
set -o pipefail

# go to script dir and source functions
pushd "$(dirname "$0")" >/dev/null
source launch_function.sh
popd >/dev/null

# usage
usage() {
  cat <<'USAGE'
Usage: run_massive.sh
  -input_dir|-i <path> (required)
  -file_name|-f <name> (required)
  -output_dir|-o <path> (required)
  -ref_panel|-r <path> (required)
  -ref_panel_msav|-rv <path> (optional)
  -genetic_map_beagle|-gb <path> (required)
  -genetic_map_eagle|-ge <path> (required)
  -genetic_map_shapeit|-gs <path> (required)
  -genetic_map_impute|-gi <path> (required)
  -regions <range>|-c (required)
  -num_threads|-n <number> (optional)
  -help|-h
USAGE
}

# parse args
# initialize defaults
num_threads="$(default_num_threads)"
ref_panel_msav=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -input_dir|-i) input_dir="$2"; shift ;;
    -file_name|-f) file_name="$2"; shift ;;
    -output_dir|-o) output_dir="$2"; shift ;;
    -ref_panel|-r) ref_panel="$2"; shift ;;
    -ref_panel_msav|-rv) ref_panel_msav="$2"; shift ;;
    -genetic_map_beagle|-gb) genetic_map_beagle="$2"; shift ;;
    -genetic_map_eagle|-ge) genetic_map_eagle="$2"; shift ;;
    -genetic_map_shapeit|-gs) genetic_map_shapeit="$2"; shift ;;
    -genetic_map_impute|-gi) genetic_map_impute="$2"; shift ;;
    -regions|-c) regions="$2"; shift ;;
    -num_threads|-n) num_threads="$2"; shift ;;
    -help|-h) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 1 ;;
  esac
  shift || true
done

# validate required
if [[ -z "${input_dir:-}" || -z "${file_name:-}" || -z "${output_dir:-}" || -z "${ref_panel:-}" || -z "${genetic_map_beagle:-}" || -z "${genetic_map_eagle:-}" || -z "${genetic_map_shapeit:-}" || -z "${regions:-}" || -z "${genetic_map_impute:-}" ]]; then
  echo "Missing required argument(s)." >&2
  usage
  exit 1
fi

# ensure bcftools etc.
ensure_requirements || true

# prepare minimac msav file if not provided
if [[ -z "${ref_panel_msav:-}" ]]; then
  ref_panel_noext="${ref_panel%.vcf.gz}"
  ref_panel_msav="${ref_panel_noext}.msav"
  if [[ ! -f "${ref_panel_msav}" ]]; then
    echo "Creating .msav from ${ref_panel} (minimac compress-reference)"
    # load minimac first (sets $tool variable)
    load_minimac
    # run compress
    # shellcheck disable=SC2086
    mkdir -p "$(dirname "${ref_panel_msav}")"
    ${tool} --compress-reference "${ref_panel}" > "${ref_panel_msav}"
  fi
fi

# build common param strings
params_phasing="-input_dir ${input_dir} -file_name ${file_name} -regions ${regions} -num_threads ${num_threads} -output_dir ${output_dir}"
params_imputing="-input_dir ${input_dir} -file_name ${file_name} -regions ${regions} -num_threads ${num_threads} -output_dir ${output_dir} -ref_panel ${ref_panel}"

# tabix impute data
echo "- tabix -fp vcf ${input_dir}/${file_name}.vcf.gz"
tabix -fp vcf "${input_dir}/${file_name}.vcf.gz"
# Run phasing w/ ref

echo "=== Running phasing (reference) ==="

check_supported "beagle" "phasing"
run_with_log beagle phasing ${params_phasing} -genetic_map "${genetic_map_beagle}" -ref_panel "${ref_panel}"

phased_vcf_pre="${output_dir}/phasing/beagle/${file_name}.pre.phased.vcf.gz"
phased_vcf_final="${output_dir}/phasing/beagle/${file_name}.phased.vcf.gz"
phased_bcf_final="${output_dir}/phasing/beagle/${file_name}.phased.bcf"

echo "  - Copying ${phased_vcf_final} to ${phased_vcf_pre}"
cp "${phased_vcf_final}" "${phased_vcf_pre}"

echo "  - Removing ${phased_vcf_final}"
rm "${phased_vcf_final}"

echo "  - Indexing ${phased_vcf_pre}"
tabix -fp vcf "${phased_vcf_pre}"

echo "  - Adding INFO tags AN, AC, AF to ${phased_vcf_pre} and saving to ${phased_vcf_final}"
# Corrected the -- -t AN,AC part and paths for clarity and correctness
bcftools +fill-tags "${phased_vcf_pre}" -Oz -o "${phased_vcf_final}" -- -t AN,AC,AF

if [[ -f "${phased_vcf_final}" ]]; then
  tabix -p vcf "${phased_vcf_final}"
fi
bcftools view -O b -o "${phased_bcf_final}" "${phased_vcf_final}"
bcftools index "${phased_bcf_final}"

check_supported "eagle" "phasing"
run_with_log eagle phasing ${params_phasing} -genetic_map "${genetic_map_eagle}" -ref_panel "${ref_panel}"

phased_vcf_pre="${output_dir}/phasing/eagle/${file_name}.pre.phased.vcf.gz"
phased_vcf_final="${output_dir}/phasing/eagle/${file_name}.phased.vcf.gz"
phased_bcf_final="${output_dir}/phasing/eagle/${file_name}.phased.bcf"

echo "  - Copying ${phased_vcf_final} to ${phased_vcf_pre}"
cp "${phased_vcf_final}" "${phased_vcf_pre}"

echo "  - Removing ${phased_vcf_final}"
rm "${phased_vcf_final}"

echo "  - Indexing ${phased_vcf_pre}"
tabix -fp vcf "${phased_vcf_pre}"

echo "  - Adding INFO tags AN, AC, AF to ${phased_vcf_pre} and saving to ${phased_vcf_final}"
# Corrected the -- -t AN,AC part and paths for clarity and correctness
bcftools +fill-tags "${phased_vcf_pre}" -Oz -o "${phased_vcf_final}" -- -t AN,AC,AF

if [[ -f "${phased_vcf_final}" ]]; then
  tabix -p vcf "${phased_vcf_final}"
fi
bcftools view -O b -o "${phased_bcf_final}" "${phased_vcf_final}"
bcftools index "${phased_bcf_final}"

check_supported "shapeit" "phasing"
run_with_log shapeit phasing ${params_phasing} -genetic_map "${genetic_map_shapeit}" -ref_panel "${ref_panel}"

# If shapeit produced bcf, convert to vcf.gz (safe check)
shapeit_bcf="${output_dir}/phasing/shapeit/${file_name}.phased.bcf"
phased_vcf_pre="${output_dir}/phasing/shapeit/${file_name}.pre.phased.vcf.gz"
phased_vcf_final="${output_dir}/phasing/shapeit/${file_name}.phased.vcf.gz"

if [[ -f "${shapeit_bcf}" ]]; then
  echo "Converting BCF to VCF.GZ for shapeit output..."
  bcftools view -Oz -o "${phased_vcf_final}" "${shapeit_bcf}"
fi

rm "${shapeit_bcf}"

echo "  - Copying ${phased_vcf_final} to ${phased_vcf_pre}"
cp "${phased_vcf_final}" "${phased_vcf_pre}"

echo "  - Removing ${phased_vcf_final}"
rm "${phased_vcf_final}"

echo "  - Indexing ${phased_vcf_pre}"
tabix -fp vcf "${phased_vcf_pre}"

echo "  - Adding INFO tags AN, AC, AF to ${phased_vcf_pre} and saving to ${phased_vcf_final}"
# Corrected the -- -t AN,AC part and paths for clarity and correctness
bcftools +fill-tags "${phased_vcf_pre}" -Oz -o "${phased_vcf_final}" -- -t AN,AC,AF

if [[ -f "${phased_vcf_final}" ]]; then
  tabix -p vcf "${phased_vcf_final}"
fi

bcftools view -O b -o "${shapeit_bcf}" "${phased_vcf_final}"
bcftools index "${shapeit_bcf}"

echo "=== Running imputing for each phasing tool ==="

for phasing_tool_current in beagle eagle shapeit; do
  echo ">>> Imputing with reference panel; phasing tool: ${phasing_tool_current}"
  # beagle imputing (uses genetic_map_beagle)
  check_supported "beagle" "imputing"
  run_with_log beagle imputing ${params_imputing} -phasing_tool "${phasing_tool_current}" -genetic_map "${genetic_map_beagle}"

  # impute5 imputing (uses genetic_map_impute)
  check_supported "impute" "imputing"
  run_with_log impute imputing ${params_imputing} -phasing_tool "${phasing_tool_current}" -genetic_map "${genetic_map_impute}"

  # minimac imputing (uses compressed reference .msav)
  check_supported "minimac" "imputing"
  run_with_log minimac imputing ${params_imputing} -phasing_tool "${phasing_tool_current}" -ref_panel "${ref_panel_msav}" -genetic_map "${genetic_map_beagle}"
done

echo "All done."
