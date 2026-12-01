#!/usr/bin/env python3
"""Run all MLM unit/smoke tests (requires torch).

Usage (from src/, in venv):
  python ginc/run_all_mlm_tests.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_TESTS = (
    "test_mlm_pretrain_unit.py",
    "test_mlm_finetune_unit.py",
    "test_ls_gamma_cover_unit.py",
    "run_ideal_impute_synth_rare_r2.py",
    "run_ideal_impute_mlm_emission_smoke.py",
    "test_mlm_job_c_paths.py",
)


def main() -> int:
    import os

    here = Path(__file__).resolve().parent
    failed = []
    clean = {
        k: ""
        for k in (
            "GINC_WGS_VCF",
            "BEAGLE_IMPUTED_VCF",
            "GINC_IMPUTED_VCF",
            "GINC_DATA_ROOT",
            "GINC_WGS_GLOBS",
        )
    }
    for name in _TESTS:
        path = here / name
        if not path.is_file():
            print(f"SKIP missing {name}")
            failed.append(name)
            continue
        print(f"=== {name} ===")
        env = os.environ.copy()
        if name == "test_mlm_job_c_paths.py":
            env.update(clean)
        r = subprocess.run(
            [sys.executable, str(path)], cwd=str(here), check=False, env=env
        )
        if r.returncode != 0:
            failed.append(name)
    if failed:
        print(f"MLM tests FAILED: {failed}")
        return 1
    print("MLM tests: ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
