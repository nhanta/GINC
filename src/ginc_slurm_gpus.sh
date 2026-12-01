#!/bin/bash
# Resolve GINC_NUM_GPUS from the Slurm allocation (or CUDA_VISIBLE_DEVICES).
# Source from submit wrappers; do not hard-code GPU counts.
#
# Precedence:
#   1) GINC_NUM_GPUS already set (operator override)
#   2) CUDA_VISIBLE_DEVICES (Slurm frequently sets this after --gres)
#   3) SLURM_GPUS_ON_NODE / SLURM_JOB_GPUS / SLURM_STEP_GPUS
#   4) fallback 1
#
# Usage:
#   source "${ROOT}/ginc_slurm_gpus.sh"
#   ginc_export_num_gpus
#   # → exports GINC_NUM_GPUS

ginc_slurm_ngpu() {
  local cvd="${CUDA_VISIBLE_DEVICES-}"
  local raw n

  # Explicit comma list of device indices (ignore "NoDevFiles").
  if [[ -n "${cvd}" && "${cvd}" != "NoDevFiles" ]]; then
    # Trim spaces; count fields.
    n="$(printf '%s' "${cvd}" | tr -d '[:space:]' | awk -F',' 'NF>=1 {print NF; exit} {print 0}')"
    if [[ -n "${n}" && "${n}" -ge 1 ]]; then
      printf '%s\n' "${n}"
      return 0
    fi
  fi

  # SLURM_GPUS_ON_NODE: "4", "gpu:4", "v100:2", "gpu:2(IDX:0,1)"
  raw="${SLURM_GPUS_ON_NODE-}"
  if [[ -n "${raw}" ]]; then
    if [[ "${raw}" =~ ^[0-9]+$ ]]; then
      printf '%s\n' "${raw}"
      return 0
    fi
    # Prefer count of IDX list when present.
    if [[ "${raw}" =~ IDX:([0-9,]+) ]]; then
      n="$(printf '%s' "${BASH_REMATCH[1]}" | awk -F',' '{print NF}')"
      if [[ -n "${n}" && "${n}" -ge 1 ]]; then
        printf '%s\n' "${n}"
        return 0
      fi
    fi
    # type:N → take N (last integer run is usually the count).
    n="$(printf '%s' "${raw}" | grep -oE '[0-9]+' | head -n1 || true)"
    if [[ -n "${n}" && "${n}" -ge 1 ]]; then
      printf '%s\n' "${n}"
      return 0
    fi
  fi

  # SLURM_JOB_GPUS / SLURM_STEP_GPUS: often "0,1,2,3"
  for raw in "${SLURM_JOB_GPUS-}" "${SLURM_STEP_GPUS-}"; do
    if [[ -n "${raw}" ]]; then
      n="$(printf '%s' "${raw}" | tr -d '[:space:]' | awk -F',' 'NF>=1 {print NF; exit} {print 0}')"
      if [[ -n "${n}" && "${n}" -ge 1 ]]; then
        printf '%s\n' "${n}"
        return 0
      fi
    fi
  done

  printf '1\n'
}

ginc_export_num_gpus() {
  local n
  if [[ -n "${GINC_NUM_GPUS:-}" ]]; then
    n="${GINC_NUM_GPUS}"
  else
    n="$(ginc_slurm_ngpu)"
  fi
  # Sanitize: digits only. Explicit 0 = CPU-only; empty → 1.
  n="$(printf '%s' "${n}" | tr -cd '0-9')"
  if [[ -z "${n}" ]]; then
    n=1
  fi
  export GINC_NUM_GPUS="${n}"
  echo "=== GINC_NUM_GPUS=${GINC_NUM_GPUS} (Slurm/CUDA auto unless pre-set) ==="
}

# Available GPUs with evidence only (0 if CPU-only / NoDevFiles / no Slurm GPU vars).
ginc_slurm_ngpu_available() {
  local cvd="${CUDA_VISIBLE_DEVICES-}"
  local raw n

  if [[ "${cvd}" == "NoDevFiles" ]]; then
    printf '0\n'
    return 0
  fi
  if [[ -n "${cvd}" ]]; then
    n="$(printf '%s' "${cvd}" | tr -d '[:space:]' | awk -F',' 'NF>=1 {print NF; exit} {print 0}')"
    if [[ -n "${n}" && "${n}" -ge 1 ]]; then
      printf '%s\n' "${n}"
      return 0
    fi
  fi

  raw="${SLURM_GPUS_ON_NODE-}"
  if [[ -n "${raw}" ]]; then
    if [[ "${raw}" =~ ^[0-9]+$ ]]; then
      printf '%s\n' "${raw}"
      return 0
    fi
    if [[ "${raw}" =~ IDX:([0-9,]+) ]]; then
      n="$(printf '%s' "${BASH_REMATCH[1]}" | awk -F',' '{print NF}')"
      if [[ -n "${n}" && "${n}" -ge 1 ]]; then
        printf '%s\n' "${n}"
        return 0
      fi
    fi
    n="$(printf '%s' "${raw}" | grep -oE '[0-9]+' | head -n1 || true)"
    if [[ -n "${n}" && "${n}" -ge 1 ]]; then
      printf '%s\n' "${n}"
      return 0
    fi
  fi

  for raw in "${SLURM_JOB_GPUS-}" "${SLURM_STEP_GPUS-}"; do
    if [[ -n "${raw}" ]]; then
      n="$(printf '%s' "${raw}" | tr -d '[:space:]' | awk -F',' 'NF>=1 {print NF; exit} {print 0}')"
      if [[ -n "${n}" && "${n}" -ge 1 ]]; then
        printf '%s\n' "${n}"
        return 0
      fi
    fi
  done

  # Inside a Slurm job with no GPU allocation → 0 (CPU partition).
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    printf '0\n'
    return 0
  fi
  # Interactive / local: fall back to legacy probe (may be 1).
  ginc_slurm_ngpu
}

ginc_slurm_ncpu() {
  local raw n
  if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    n="$(printf '%s' "${SLURM_CPUS_PER_TASK}" | tr -cd '0-9')"
    if [[ -n "${n}" && "${n}" -ge 1 ]]; then
      printf '%s\n' "${n}"
      return 0
    fi
  fi
  raw="${SLURM_JOB_CPUS_PER_NODE-}"
  if [[ -n "${raw}" ]]; then
    # Forms: "32", "32(x2)", "16(x2)" → take leading integer.
    n="$(printf '%s' "${raw}" | grep -oE '^[0-9]+' || true)"
    if [[ -n "${n}" && "${n}" -ge 1 ]]; then
      printf '%s\n' "${n}"
      return 0
    fi
  fi
  if command -v nproc >/dev/null 2>&1; then
    nproc
    return 0
  fi
  printf '1\n'
}

# Ideal multi-GPU decode: 1 process + shard PBWT/LS across min(want, available).
# If 0 GPUs available → CPU-only (GINC_NUM_GPUS=0, GINC_NUM_CPUS=max).
# Precedence for want: GINC_IDEAL_MGPU_WANT → GINC_MGPU_WANT → 4
# Operator may pre-set GINC_PBWT_AGREE_GPUS / GINC_LS_FB_GPUS (clamped to avail).
ginc_export_ideal_mgpu_shard() {
  local want avail n_use n_cpu agree ls_fb

  want="${GINC_IDEAL_MGPU_WANT:-${GINC_MGPU_WANT:-4}}"
  want="$(printf '%s' "${want}" | tr -cd '0-9')"
  if [[ -z "${want}" || "${want}" -lt 1 ]]; then
    want=4
  fi
  export GINC_IDEAL_MGPU_WANT="${want}"

  avail="$(ginc_slurm_ngpu_available)"
  avail="$(printf '%s' "${avail}" | tr -cd '0-9')"
  if [[ -z "${avail}" ]]; then
    avail=0
  fi

  if [[ "${avail}" -ge 1 ]]; then
    if [[ "${want}" -le "${avail}" ]]; then
      n_use="${want}"
    else
      n_use="${avail}"
      echo "=== Ideal mGPU: want=${want} > avail=${avail} → using ${n_use} ==="
    fi
    # Single process so AGREE/LS can shard all visible cards (see pbwt.visible_cuda_count).
    export GINC_NUM_GPUS=1
    agree="${GINC_PBWT_AGREE_GPUS:-${n_use}}"
    ls_fb="${GINC_LS_FB_GPUS:-${n_use}}"
    agree="$(printf '%s' "${agree}" | tr -cd '0-9')"
    ls_fb="$(printf '%s' "${ls_fb}" | tr -cd '0-9')"
    [[ -z "${agree}" || "${agree}" -lt 1 ]] && agree="${n_use}"
    [[ -z "${ls_fb}" || "${ls_fb}" -lt 1 ]] && ls_fb="${n_use}"
    [[ "${agree}" -gt "${avail}" ]] && agree="${avail}"
    [[ "${ls_fb}" -gt "${avail}" ]] && ls_fb="${avail}"
    export GINC_PBWT_AGREE_GPUS="${agree}"
    export GINC_LS_FB_GPUS="${ls_fb}"
    unset GINC_NUM_CPUS || true
    echo "=== Ideal mGPU shard: avail=${avail} want=${want} → -num_gpus=1 AGREE=${agree} LS_FB=${ls_fb} ==="
  else
    n_cpu="${GINC_NUM_CPUS:-$(ginc_slurm_ncpu)}"
    n_cpu="$(printf '%s' "${n_cpu}" | tr -cd '0-9')"
    if [[ -z "${n_cpu}" || "${n_cpu}" -lt 1 ]]; then
      n_cpu=1
    fi
    export GINC_NUM_GPUS=0
    export GINC_NUM_CPUS="${n_cpu}"
    export GINC_PBWT_AGREE_GPUS=0
    export GINC_LS_FB_GPUS=0
    echo "=== Ideal mGPU: no GPUs available → CPU-only NUM_CPUS=${n_cpu} ==="
  fi
}

# Classic chunk multi-GPU: one process per GPU (-num_gpus=N), AGREE/LS=1.
# Each worker runs PBWT+A1/B1+LS on one -chunk_size window; main.py vstack merge.
# Do NOT combine with AGREE/LS > 1 (OOM). Want clamped to Slurm avail.
# 0 GPU → same CPU fallback as shard helper.
ginc_export_ideal_chunk_mgpu() {
  local want avail n_use n_cpu

  want="${GINC_IDEAL_MGPU_WANT:-${GINC_MGPU_WANT:-4}}"
  want="$(printf '%s' "${want}" | tr -cd '0-9')"
  if [[ -z "${want}" || "${want}" -lt 1 ]]; then
    want=4
  fi
  export GINC_IDEAL_MGPU_WANT="${want}"

  avail="$(ginc_slurm_ngpu_available)"
  avail="$(printf '%s' "${avail}" | tr -cd '0-9')"
  if [[ -z "${avail}" ]]; then
    avail=0
  fi

  if [[ "${avail}" -ge 1 ]]; then
    if [[ "${want}" -le "${avail}" ]]; then
      n_use="${want}"
    else
      n_use="${avail}"
      echo "=== Ideal chunk-mGPU: want=${want} > avail=${avail} → using ${n_use} ==="
    fi
    export GINC_NUM_GPUS="${n_use}"
    export GINC_PBWT_AGREE_GPUS=1
    export GINC_LS_FB_GPUS=1
    unset GINC_NUM_CPUS || true
    echo "=== Ideal chunk-mGPU: avail=${avail} want=${want} → -num_gpus=${n_use} AGREE=1 LS_FB=1 (per-chunk workers) ==="
  else
    n_cpu="${GINC_NUM_CPUS:-$(ginc_slurm_ncpu)}"
    n_cpu="$(printf '%s' "${n_cpu}" | tr -cd '0-9')"
    if [[ -z "${n_cpu}" || "${n_cpu}" -lt 1 ]]; then
      n_cpu=1
    fi
    export GINC_NUM_GPUS=0
    export GINC_NUM_CPUS="${n_cpu}"
    export GINC_PBWT_AGREE_GPUS=0
    export GINC_LS_FB_GPUS=0
    echo "=== Ideal chunk-mGPU: no GPUs → CPU-only NUM_CPUS=${n_cpu} ==="
  fi
}
