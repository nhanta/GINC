#!/usr/bin/env bash
# launch_function.sh
# Định nghĩa các hàm dùng chung cho phasing/imputing pipelines.
# Không chạy gì khi file được source; chỉ khi gọi các hàm.

set -o errexit
set -o nounset
set -o pipefail

# --- Paths to tools (adjust if cần) ---
beagle_exec_path="$(readlink -f "bin/beagle.27Feb25.75f.jar" 2>/dev/null || true)"
eagle_exec_path="$(readlink -f "bin/eagle_v2.4.1" 2>/dev/null || true)"
minimac_exec_path="$(readlink -f "bin/minimac4.1.6" 2>/dev/null || true)"
impute_exec_path="$(readlink -f "bin/impute5_v1.2.0" 2>/dev/null || true)"
shapeit_exec_path="$(readlink -f "bin/shapeit_phase_common_staticv5.1.1" 2>/dev/null || true)"

# Check command existence helper
command_exists() {
  command -v "$1" >/dev/null 2>&1
}

# Load/check specific tools
load_beagle() {
  if ! java -version 2>&1 | grep -E "1\.8|openjdk version \"1\.8" >/dev/null 2>&1; then
    echo "Java 1.8 is required for Beagle (java -version shows other)."
    return 1
  fi
  if [[ -z "$beagle_exec_path" ]] || [[ ! -f "$beagle_exec_path" ]]; then
    echo "Beagle jar not found at: ${beagle_exec_path}" >&2
    return 1
  fi
  tool="java -Xmx70g -jar \"${beagle_exec_path}\""
}

load_eagle() {
  if [[ -z "$eagle_exec_path" ]] || [[ ! -x "$eagle_exec_path" && ! -f "$eagle_exec_path" ]]; then
    echo "Eagle binary not found at: ${eagle_exec_path}" >&2
    return 1
  fi
  tool="${eagle_exec_path}"
}

load_minimac() {
  if [[ -z "$minimac_exec_path" ]] || [[ ! -x "$minimac_exec_path" && ! -f "$minimac_exec_path" ]]; then
    echo "Minimac not found at: ${minimac_exec_path}" >&2
    return 1
  fi
  tool="${minimac_exec_path}"
}

load_impute() {
  if [[ -z "$impute_exec_path" ]] || [[ ! -x "$impute_exec_path" && ! -f "$impute_exec_path" ]]; then
    echo "Impute5 not found at: ${impute_exec_path}" >&2
    return 1
  fi
  tool="${impute_exec_path}"
}

load_shapeit() {
  if [[ -z "$shapeit_exec_path" ]] || [[ ! -x "$shapeit_exec_path" && ! -f "$shapeit_exec_path" ]]; then
    echo "Shapeit not found at: ${shapeit_exec_path}" >&2
    return 1
  fi
  tool="${shapeit_exec_path}"
}

# Basic checks used when sourced
ensure_requirements() {
  if ! command_exists bcftools ; then
    echo "bcftools not found in PATH." >&2
    return 1
  fi
  if ! command_exists /usr/bin/time && ! command_exists time ; then
    echo "Warning: /usr/bin/time not found; performance measurement will fail." >&2
  fi
}

# default num_threads: at least 1, prefer nproc/3
default_num_threads() {
  local n
  n=$(nproc 2>/dev/null || echo 1)
  echo $(( n/3 > 0 ? n/3 : 1 ))
}

# Parser chung: nhận flags giống như bạn đã dùng.
# Usage: parse_common_args "$@"
parse_common_args() {
  # Will populate variables: input_dir, file_name, output_dir, ref_panel, genetic_map, num_threads, regions, extra_params, phasing_tool, phased_data, enable_log, enable_silent, log
  enable_log=false
  enable_silent=false
  extra_params=""
  num_threads="$(default_num_threads)"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      -input_dir|-i) input_dir="$2"; shift ;;
      -file_name|-f) file_name="$2"; shift ;;
      -output_dir|-o) output_dir="$2"; shift ;;
      -ref_panel|-r) ref_panel="$2"; shift ;;
      -genetic_map|-g) genetic_map="$2"; shift ;;
      -num_threads|-n) num_threads="$2"; shift ;;
      -regions|-c) regions="$2"; shift ;;
      -extra_params|-e) extra_params="$2"; shift ;;
      -phasing_tool|-p) phasing_tool="$2"; shift ;;
      -phased_data|-pd) phased_data="$2"; shift ;;
      -log) enable_log=true ;;
      -silent) enable_silent=true ;;
      -log_file) log="$2"; shift ;;
      -help|-h) echo "display help"; return 2 ;;
      *)
        # unknown -> append to extra_params
        extra_params="${extra_params} $1"
        ;;
    esac
    shift || true
  done

  # basic required checks can be performed by caller
  return 0
}

# Build params_final based on type and toolname. Must be called after parse_common_args and after variables set.
build_params_final() {
  params_final=""
  # compute chromosome/start/end if regions given
  if [[ -n "${regions:-}" ]]; then
    CHR=$(echo "${regions}" | cut -d: -f1)
    START=$(echo "${regions}" | cut -d: -f2 | cut -d- -f1)
    END=$(echo "${regions}" | cut -d: -f2 | cut -d- -f2)
    BUFFER=5000000
    NEW_START=$(( START - BUFFER ))
    NEW_END=$(( END + BUFFER ))
    # Make sure it's not negative
    if [ "$NEW_START" -lt 1 ]; then
      NEW_START=1
    fi
    buffer_region="${CHR}:${NEW_START}-${NEW_END}"
  else
    CHR=""
    START=""
    END=""
    buffer_region=""
  fi

  # ensure output directories exist
  output_dir="${output_dir:-.}"
  output="${output_dir}/${type}/${toolname}"
  mkdir -p "${output}"
  imputed_output="${output}/${phasing_tool:-unphased}"
  mkdir -p "${imputed_output}"

  case "${type}-${toolname}" in
    phasing-beagle)
      params_final="gt=${input_dir}/${file_name}.vcf.gz map=${genetic_map} out=${output}/${file_name}.phased chrom=${regions} impute=false nthreads=${num_threads}"
      if [[ -n "${ref_panel:-}" ]]; then
        params_final="ref=${ref_panel} ${params_final}"
      fi
      ;;
    phasing-eagle)
      params_final="--vcfTarget ${input_dir}/${file_name}.vcf.gz --geneticMapFile ${genetic_map}"
      if [[ -n "${ref_panel:-}" ]]; then
        params_final="--vcfRef ${ref_panel} ${params_final}"
      fi
      if [[ -n "${CHR}" ]]; then
        params_final="--chrom ${CHR} ${params_final}"
      fi
      params_final="${params_final} --outPrefix=${output}/${file_name}.phased --numThreads ${num_threads}"
      ;;
    phasing-shapeit)
      params_final="--input ${input_dir}/${file_name}.vcf.gz --map ${genetic_map} --region ${regions}"
      if [[ -n "${ref_panel:-}" ]]; then
        params_final="--reference ${ref_panel} ${params_final}"
      fi
      params_final="${params_final} --output ${output}/${file_name}.phased.bcf --thread ${num_threads}"
      ;;
    imputing-beagle)
      params_final="gt=${output_dir}/phasing/${phasing_tool}/${file_name}.phased.vcf.gz ref=${ref_panel} map=${genetic_map} out=${imputed_output}/${file_name}.imputed chrom=${regions} gp=true ap=true nthreads=${num_threads}"
      ;;
    imputing-impute)
      params_final="--h ${ref_panel} --g ${output_dir}/phasing/${phasing_tool}/${file_name}.phased.vcf.gz --m ${genetic_map} --r ${regions} --o ${imputed_output}/${file_name}.imputed.vcf.gz --buffer-region ${buffer_region}"
      ;;
    imputing-minimac)
      params_final="${ref_panel} ${output_dir}/phasing/${phasing_tool}/${file_name}.phased.bcf -o ${imputed_output}/${file_name}.imputed.vcf.gz -m ${genetic_map} -r ${regions} -t ${num_threads} --format GT,DS"
      ;;
    *)
      echo "Unsupported type-tool combo: ${type}-${toolname}" >&2
      return 1
      ;;
  esac

  # append extra params if any
  if [[ -n "${extra_params}" ]]; then
    params_final="${params_final} ${extra_params}"
  fi

  return 0
}

# check that the requested tool/type combination is supported and set tool variable by calling loader
check_supported() {
  local _toolname="$1"
  local _type="$2"
  local supported_list=("phasing-beagle" "phasing-eagle" "phasing-shapeit" "imputing-minimac" "imputing-impute" "imputing-beagle")
  local found=false
  for s in "${supported_list[@]}"; do
    if [[ "$s" == "${_type}-${_toolname}" ]]; then
      found=true
      break
    fi
  done
  if ! $found; then
    echo "Tool not supported: ${_type}-${_toolname}" >&2
    return 1
  fi

  # call loader
  case "${_toolname}" in
    beagle) load_beagle ;;
    eagle) load_eagle ;;
    minimac) load_minimac ;;
    impute) load_impute ;;
    shapeit) load_shapeit ;;
    *) echo "Unknown tool loader: ${_toolname}" >&2; return 1 ;;
  esac
}

# run command and log performance (uses params_final and $tool set)
run_with_log_core() {
  local _log_file="$1"
  shift
  local _cmd
  # tool may be a string (with spaces) so we evaluate it safely using eval
  _cmd="${tool} ${params_final}"

  # create tmp log
  tmp_log="$(mktemp)"
  # run and measure
  # shellcheck disable=SC2086
  ( /usr/bin/time -v bash -c "${_cmd}" ) >>"${_log_file}" 2>>"${tmp_log}" || exit_code=$? && exit_code=${exit_code:-0}
  exit_code=${exit_code:-0}

  # parse /usr/bin/time output if present
  elapsed="$(grep -m1 "Elapsed (wall clock) time" "${tmp_log}" | awk -F': ' '{print $2}' | xargs || true)"
  user_time="$(grep -m1 "User time (seconds)" "${tmp_log}" | awk -F': ' '{print $2}' || true)"
  sys_time="$(grep -m1 "System time (seconds)" "${tmp_log}" | awk -F': ' '{print $2}' || true)"
  max_mem="$(grep -m1 "Maximum resident set size" "${tmp_log}" | awk -F': ' '{print $2}' || true)"

  cpu_perc="$(awk -v u="${user_time:-0}" -v s="${sys_time:-0}" -v e="${elapsed:-0}" '
    function hms2sec(t, a, n) {
      n = split(t, a, ":")
      if (n == 3) return a[1]*3600 + a[2]*60 + a[3]
      if (n == 2) return a[1]*60 + a[2]
      return t
    }
    BEGIN {
      sec = hms2sec(e)
      if (sec > 0) printf "%.0f", ((u+s)/sec*100)
      else print 0
    }')"

  {
    echo "[${toolname}] Elapsed: ${elapsed:-N/A} | CPU: ${cpu_perc:-N/A}% | MaxMem: ${max_mem:-N/A} KB | Exit: ${exit_code}"
  } | tee -a "${_log_file}"

  rm -f "${tmp_log}"
  return ${exit_code}
}

# Public run_with_log wrapper: arguments: toolname type and the common args (flags...)
# Example: run_with_log beagle phasing -input_dir ... -file_name ... -regions ...
run_with_log() {
  toolname="$1"; shift
  type="$1"; shift
  # parse remaining args
  parse_common_args "$@"
  # basic validation
  if [[ -z "${input_dir:-}" || -z "${file_name:-}" || -z "${output_dir:-}" ]]; then
    echo "input_dir, file_name and output_dir are required." >&2
    return 1
  fi
  # check support & loader
  check_supported "${toolname}" "${type}"
  # build params_final
  build_params_final || return 1

  # log file
  log_dir="${log_dir:-./logs}"
  mkdir -p "${log_dir}"
  log_file="${log_dir}/${toolname}.log"

  {
    echo "[INFO] ${type} by ${toolname} with the following parameters:"
    echo "  Input directory: ${input_dir}"
    echo "  Prefix name: ${file_name}"
    echo "  Output directory: ${output_dir}"
    echo "  Log file: ${log_file}"
    echo "  Reference panel: ${ref_panel:-}"
    echo "  Genetic map: ${genetic_map:-}"
    if [[ "${type}" == "imputing" ]]; then
      echo "  Phasing tool: ${phasing_tool:-}"
      echo "  Phased data: ${phased_data:-}"
    fi
    echo "  Number of threads: ${num_threads:-}"
    echo "  Regions: ${regions:-}"
    echo "  Extra params: ${extra_params:-}"
    echo "Command: ${toolname} ${params_final}"
  } | tee -a "${log_file}"

  run_with_log_core "${log_file}"
}

# impute_with_log wrapper (similar to run_with_log but tailored naming)
impute_with_log() {
  toolname="$1"; shift
  type="$1"; shift
  parse_common_args "$@"
  if [[ -z "${file_name:-}" || -z "${output_dir:-}" || -z "${ref_panel:-}" || -z "${genetic_map:-}" || -z "${regions:-}" ]]; then
    echo "Missing required parameters for impute_with_log" >&2
    return 1
  fi
  check_supported "${toolname}" "${type}"
  build_params_final || return 1

  log_dir="${log_dir:-./logs}"
  mkdir -p "${log_dir}"
  log_file="${log_dir}/${toolname}_${file_name}.log"

  {
    echo "[INFO] Imputing by ${toolname} with parameters:"
    echo "  Prefix name:      ${file_name}"
    echo "  Output directory: ${output_dir}"
    echo "  Log file:         ${log_file}"
    echo "  Reference panel:  ${ref_panel}"
    echo "  Genetic map:      ${genetic_map}"
    echo "  Phasing tool:     ${phasing_tool:-}"
    echo "  Phased data:      ${phased_data:-}"
    echo "  Threads:          ${num_threads:-}"
    echo "  Regions:          ${regions:-}"
    echo "  Extra params:     ${extra_params:-}"
    echo "Command: ${toolname} ${params_final}"
  } | tee -a "${log_file}"

  run_with_log_core "${log_file}"
}

# run_silent: just run the tool (no logging wrapper)
run_silent() {
  toolname="$1"; shift
  type="$1"; shift
  parse_common_args "$@"
  check_supported "${toolname}" "${type}"
  build_params_final || return 1
  # execute without logging
  eval "${tool} ${params_final}"
}

# export helper functions if needed (optional)
export -f parse_common_args run_with_log impute_with_log run_silent check_supported default_num_threads ensure_requirements
