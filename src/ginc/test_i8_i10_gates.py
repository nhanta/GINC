#!/usr/bin/env python3
"""Unit tests for I8 GATE vs Job C + I10 falsifiable ops (no torch)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import i8_i10_ops as ops  # noqa: E402


def _clear_ops_env() -> None:
    for k in list(os.environ):
        if k.startswith("GINC_CF") or k in (
            "GINC_I8_I10_OPS_LOG",
            "GINC_HMM_CONSTRAINT_DETACH_SIGMA",
            "GINC_HMM_CONSTRAINT_DETACH_RATE",
            "GINC_COVER_P_HAT",
            "GINC_COVER_NEAR_ZERO",
            "GINC_MLM_CHIP_ONLY_TARGET",
            "GINC_LS_DECODE_MODE",
            "GINC_DONOR_SHARPEN",
            "GINC_TRAIN_SHARPEN",
            "GINC_I3_OA_ALERT",
            "GINC_I3_OA_H_DELTA",
            "GINC_I3_OA_STRICT",
            "GINC_LS_MLM_EMIT_SCALE",
            "GINC_I4_H4_PRIME",
        ):
            os.environ.pop(k, None)
    os.environ["GINC_I8_I10_OPS_LOG"] = "1"


def test_model_claim_requires_nonempty_qc() -> None:
    assert ops.model_job_c_claim(qc_cells=0, identity_export=False) == "IDENTITY_TEMPLATE"
    assert ops.model_job_c_claim(qc_cells=12, identity_export=False) == "GO"
    assert (
        ops.model_job_c_claim(qc_cells=99, identity_export=True) == "IDENTITY_TEMPLATE"
    )
    assert ops.model_job_c_claim(qc_cells=None, identity_export=False) == "UNKNOWN_QC"
    print("OK test_model_claim_requires_nonempty_qc")


def test_parse_qc_and_identity() -> None:
    text = (
        "chip_val export: err_GINC_mu=0.01 accept_frac=0.6 GATE=GO\n"
        "MLM B1 export qc_mask cells=0\n"
        "Patch GT: qc_mask empty — identity export (template GT unchanged).\n"
    )
    assert ops.parse_qc_cells(text) == 0
    assert ops.parse_identity_export(text) is True
    assert ops.parse_gate_verdict(text) == "GO"
    print("OK test_parse_qc_and_identity")


def test_parse_identity_ignores_early_self_test() -> None:
    """TRAIN logs print an early identity self-test before real B1 export."""
    text = (
        "Patch GT OK: 1 variants, 2 samples, 0 qc hap cells, 0 sample GT replaced "
        "from model hap, 0 GT strings changed, 0 GT dosages changed, "
        "0 phase/order-only changes, 0 dosage-non-comparable changes.\n"
        "Patch GT: qc_mask empty — identity export (template GT unchanged).\n"
        "MLM B1 export qc_mask cells=20766844 (non-chip; always patch model GT)\n"
        "Export imputed data:\n"
        "Patch GT OK: 24267 variants, 1163 samples, 54051264 qc hap cells, "
        "27025632 sample GT replaced from model hap, 1758432 GT strings changed, "
        "1259777 GT dosages changed, 498655 phase/order-only changes, "
        "0 dosage-non-comparable changes.\n"
    )
    assert ops.parse_qc_cells(text) == 20766844
    assert ops.parse_identity_export(text) is False
    assert (
        ops.model_job_c_claim(qc_cells=20766844, identity_export=False) == "GO"
    )
    print("OK test_parse_identity_ignores_early_self_test")


def test_c_f4_near_zero_forbids_rare_lift(capsys_lines=None) -> None:
    _clear_ops_env()
    os.environ["GINC_COVER_NEAR_ZERO"] = "0.01"
    # Capture via return path — hooks print; check string in joined output.
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        ops.log_falsifiable_hooks(p_cover=0.0, qc_cells=10, identity_export=False)
    out = buf.getvalue()
    assert "C-F4_RARE_LIFT_CLAIM=FORBIDDEN" in out
    assert "C-F4_COVER=NEAR_ZERO" in out
    print("OK test_c_f4_near_zero_forbids_rare_lift")


def test_c_f5_empty_mask_pass() -> None:
    _clear_ops_env()
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        ops.log_falsifiable_hooks(p_cover=0.5, qc_cells=0, identity_export=True)
    out = buf.getvalue()
    assert "C-F5_EMPTY_MASK_IDENTITY=PASS" in out
    print("OK test_c_f5_empty_mask_pass")


def test_gate_ne_job_c_and_identity_rare_go_fail() -> None:
    _clear_ops_env()
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "j.out"
        log.write_text(
            "chip_val export: err_GINC_mu=0.005 accept_frac=0.7 GATE=GO\n"
            "MLM B1 export qc_mask cells=0\n"
            "Patch GT: qc_mask empty — identity export (template GT unchanged).\n"
            "rare cover p_hat=0.44\n",
            encoding="utf-8",
        )
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = ops.run_from_log(log, phase="all", rare_go="PASS")
        out = buf.getvalue()
        assert "GATE_NOTE=GATE_GO_DOES_NOT_IMPLY_JOB_C_GO" in out
        assert "JOB_C_MODEL_CLAIM=IDENTITY_TEMPLATE" in out
        assert "JOB_C_C_F5=identity_export_equals_template" in out
        assert rc == 1  # cannot claim rare-GO on identity
        print("OK test_gate_ne_job_c_and_identity_rare_go_fail")


def test_c_f1_ablate_warns_if_detach_still_on() -> None:
    _clear_ops_env()
    os.environ["GINC_CF1_DETACH_ABLATE"] = "1"
    os.environ["GINC_HMM_CONSTRAINT_DETACH_SIGMA"] = "1"
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        ops.log_falsifiable_hooks()
    assert "C-F1_WARN=ablate flag on but detach still enabled" in buf.getvalue()
    print("OK test_c_f1_ablate_warns_if_detach_still_on")


def test_c_f2_skip_without_budget_when_opted_in() -> None:
    _clear_ops_env()
    os.environ["GINC_CF2_HW_VS_HJ"] = "1"
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        status = ops.run_cf2_hw_vs_hj()
    out = buf.getvalue()
    assert status == "SKIP"
    assert "C-F2_HW_VS_HJ=SKIP" in out
    assert "no_dual_budget" in out
    print("OK test_c_f2_skip_without_budget_when_opted_in")


def test_c_f2_run_side_by_side_means() -> None:
    _clear_ops_env()
    os.environ["GINC_CF2_HW_VS_HJ"] = "1"
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        status = ops.run_cf2_hw_vs_hj(mean_hw=1.25, mean_hj=0.80)
    out = buf.getvalue()
    assert status == "RUN"
    assert "C-F2_HW_VS_HJ=RUN" in out
    assert "mean_H_W=1.25" in out
    assert "mean_H_j=0.8" in out
    assert "delta_Hw_minus_Hj=0.45" in out
    # Also via log parse.
    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        status2 = ops.run_cf2_hw_vs_hj(
            log_text="train diag mean(H_W)=0.91 mean(H_j)=1.02\n"
        )
    assert status2 == "RUN"
    assert "mean_H_W=0.91" in buf2.getvalue()
    print("OK test_c_f2_run_side_by_side_means")


def test_c_f3_ste_ablate_pass() -> None:
    _clear_ops_env()
    os.environ["GINC_CF3_STE_ABLATE"] = "1"
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        status = ops.run_cf3_ste_ablate(
            train_sharpen="ste_hard", decode_mode="soft"
        )
    out = buf.getvalue()
    assert status == "PASS"
    assert "C-F3_STE_ABLATE=PASS" in out
    assert "C-F3_STE_VS_SOFT=LOG" in out
    assert "bias_pure=" in out
    print("OK test_c_f3_ste_ablate_pass")


def test_unknown_qc_refuses_rare_go_pass() -> None:
    """I8: scorer without GINC_EXPORT_QC_CELLS must not fail-open as PASS."""
    _clear_ops_env()
    for k in (
        "GINC_EXPORT_QC_CELLS",
        "GINC_EXPORT_IDENTITY",
        "GINC_COVER_P_HAT",
        "GINC_JOB_C_WINDOW_GATE",
    ):
        os.environ.pop(k, None)
    import io
    from contextlib import redirect_stdout
    import score_ideal_job_c as score

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        hdr = "maf_lo\tmaf_hi\tn_sites\tmean_site_r2\n"
        # GINC wins rare bin vs Beagle — still must FAIL rare-GO without qc claim.
        (d / "ginc_af_site_r2.tsv").write_text(
            hdr + "0.0\t0.001\t10\t0.90\n", encoding="utf-8"
        )
        (d / "beagle5.5_af_site_r2.tsv").write_text(
            hdr + "0.0\t0.001\t10\t0.50\n", encoding="utf-8"
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            old = sys.argv[:]
            try:
                sys.argv = ["score_ideal_job_c.py", "--dir", str(d)]
                rc = score.main()
            finally:
                sys.argv = old
        out = buf.getvalue()
        assert "JOB_C_MODEL_CLAIM=UNKNOWN_QC" in out
        assert "JOB_C_I8=UNKNOWN_QC" in out
        assert "JOB_C_RARE_GO=FAIL" in out
        assert rc == 1
    print("OK test_unknown_qc_refuses_rare_go_pass")


def test_i4_path_bonus_forbidden_without_h4() -> None:
    _clear_ops_env()
    import io
    from contextlib import redirect_stdout

    os.environ["GINC_LS_MLM_EMIT_SCALE"] = "1"
    os.environ.pop("GINC_I4_H4_PRIME", None)
    buf = io.StringIO()
    with redirect_stdout(buf):
        ops.log_falsifiable_hooks(p_cover=0.5, qc_cells=10, identity_export=False)
    out = buf.getvalue()
    assert "I4_PATH_BONUS_CLAIM=FORBIDDEN" in out
    os.environ["GINC_I4_H4_PRIME"] = "1"
    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        ops.log_falsifiable_hooks(p_cover=0.5, qc_cells=10, identity_export=False)
    assert "I4_PATH_BONUS_CLAIM=ALLOWED" in buf2.getvalue()
    print("OK test_i4_path_bonus_forbidden_without_h4")


def main() -> int:
    test_model_claim_requires_nonempty_qc()
    test_parse_qc_and_identity()
    test_parse_identity_ignores_early_self_test()
    test_c_f4_near_zero_forbids_rare_lift()
    test_c_f5_empty_mask_pass()
    test_gate_ne_job_c_and_identity_rare_go_fail()
    test_c_f1_ablate_warns_if_detach_still_on()
    test_c_f2_skip_without_budget_when_opted_in()
    test_c_f2_run_side_by_side_means()
    test_c_f3_ste_ablate_pass()
    test_unknown_qc_refuses_rare_go_pass()
    test_i4_path_bonus_forbidden_without_h4()
    print("ALL test_i8_i10_gates PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
