"""Locus-level MLM pretrain (Job A1) — ref panel only, no donor sharpening.

Params come from ``ginc_params`` / env (see ``apply_mlm_env_to_params``).
Legacy MLP refine path is untouched when ``mlm_phase`` is not ``pretrain``.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Token ids — overridable via ginc_params keys mlm_tok_mask / mlm_tok_pad.
_DEFAULT_TOK_MASK = 2
_DEFAULT_TOK_PAD = 3
_CE_IGNORE_INDEX = -100

_ENV_TO_PARAM = (
    ("GINC_MLM_PHASE", "mlm_phase", str),
    ("GINC_MLM_SEQ_LEN", "mlm_seq_len", int),
    ("GINC_MLM_STRIDE", "mlm_stride", int),
    ("GINC_MLM_MASK_SCHEME", "mlm_mask_scheme", str),
    ("GINC_MLM_MASK_FRAC", "mlm_mask_frac", float),
    ("GINC_MLM_MASK_SPAN", "mlm_mask_span", int),
    ("GINC_MLM_GAP_LOSS_POW", "mlm_gap_loss_pow", float),
    ("GINC_MLM_RARE_LOSS_POW", "mlm_rare_loss_pow", float),
    ("GINC_MLM_RARE_LOSS_MAF_MAX", "mlm_rare_loss_maf_max", float),
    ("GINC_MLM_D_MODEL", "mlm_d_model", int),
    ("GINC_MLM_NHEAD", "mlm_nhead", int),
    ("GINC_MLM_LAYERS", "mlm_layers", int),
    ("GINC_MLM_FFN", "mlm_ffn", int),
    ("GINC_MLM_LOCUS_MODE", "mlm_locus_mode", str),
    ("GINC_MLM_DROPOUT", "mlm_dropout", float),
    ("GINC_MLM_PRETRAIN_EPOCHS", "mlm_pretrain_epochs", int),
    ("GINC_MLM_PRETRAIN_FULL_EPOCHS", "mlm_pretrain_full_epochs", int),
    ("GINC_MLM_PRETRAIN_BATCH", "mlm_pretrain_batch", int),
    ("GINC_MLM_PRETRAIN_PATIENCE", "mlm_pretrain_patience", int),
    ("GINC_MLM_PRETRAIN_EVAL_WINDOWS", "mlm_pretrain_eval_windows", int),
    ("GINC_MLM_PRETRAIN_EVAL_MASK_FRACS", "mlm_pretrain_eval_mask_fracs", str),
    ("GINC_MLM_FINETUNE_EPOCHS", "mlm_finetune_epochs", int),
    ("GINC_MLM_SKIP_FINETUNE", "mlm_skip_finetune", str),
    ("GINC_MLM_REF_HOLDOUT_FRAC", "mlm_ref_holdout_frac", float),
    ("GINC_MLM_LR", "mlm_lr", float),
    ("GINC_MLM_CKPT_DIR", "mlm_ckpt_dir", str),
    ("GINC_MLM_CKPT", "mlm_ckpt", str),
    ("GINC_MLM_FREEZE_MODE", "mlm_freeze_mode", str),
    ("GINC_MLM_DONOR_EVAL_MODE", "mlm_donor_eval_mode", str),
    ("GINC_MLM_DONOR_EVAL_AGREE_ONLY", "mlm_donor_eval_agree_only", str),
    ("GINC_MLM_PIECEWISE_CHIP_RADIUS", "mlm_piecewise_chip_radius", int),
    ("GINC_LS_NE", "ls_n_e", float),
    ("GINC_LS_MAP_SCALE", "ls_map_scale", float),
    ("GINC_LS_CM_PER_MORGAN", "ls_cm_per_morgan", float),
    ("GINC_LS_CHIP_HMM", "ls_chip_hmm", str),
    ("GINC_LS_CHIP_HMM_INTERP", "ls_chip_hmm_interp", str),
    ("GINC_LS_EMIT_EPS", "ls_emit_eps", float),
    ("GINC_LS_MLM_EMIT_SCALE", "ls_mlm_emit_scale", float),
    ("GINC_LS_HYBRID_EMIT", "ls_hybrid_emit", str),
    ("GINC_LS_HYBRID_SIGMA", "ls_hybrid_sigma", float),
    ("GINC_LS_HYBRID_SIGMA_MODE", "ls_hybrid_sigma_mode", str),
    ("GINC_LS_HYBRID_SIGMA_GRID", "ls_hybrid_sigma_grid", str),
    ("GINC_LS_MLM_EMIT_GAP_ONLY", "ls_mlm_emit_gap_only", str),
    ("GINC_LS_MLM_EMIT_RARE_SCALE", "ls_mlm_emit_rare_scale", float),
    ("GINC_LS_MLM_EMIT_RARE_COVERED_ONLY", "ls_mlm_emit_rare_covered_only", str),
    ("GINC_LS_MLM_EMIT_RARE_CARRIER_SCALE", "ls_mlm_emit_rare_carrier_scale", float),
    ("GINC_LS_DECODE_MODE", "ls_decode_mode", str),
    ("GINC_LS_RARE_MAP_MAF_MAX", "ls_rare_map_maf_max", float),
    ("GINC_LS_RARE_MAP_CARRIER_ONLY", "ls_rare_map_carrier_only", str),
    ("GINC_LS_RARE_GAP_EMIT_BIAS", "ls_rare_gap_emit_bias", float),
    ("GINC_LS_RARE_CARRIER_IBD_EMIT_SCALE", "ls_rare_carrier_ibd_emit_scale", float),
    ("GINC_LS_RARE_UNCOV_FILL", "ls_rare_uncov_fill", str),
    ("GINC_LS_RARE_UNCOV_RADIUS", "ls_rare_uncov_radius", float),
    ("GINC_LS_RARE_UNCOV_RADIUS_ULTRA", "ls_rare_uncov_radius_ultra", float),
    ("GINC_LS_RARE_UNCOV_MAF_ULTRA", "ls_rare_uncov_maf_ultra", float),
    ("GINC_LS_RARE_UNCOV_CHIP_MAF_POW", "ls_rare_uncov_chip_maf_pow", float),
    ("GINC_LS_RARE_UNCOV_DIST_POW", "ls_rare_uncov_dist_pow", float),
    ("GINC_LS_RARE_UNCOV_SOFT", "ls_rare_uncov_soft", str),
    ("GINC_LS_RARE_UNCOV_SOFT_TAU", "ls_rare_uncov_soft_tau", float),
    ("GINC_LS_RARE_UNCOV_MARGIN", "ls_rare_uncov_margin", float),
    ("GINC_LS_RARE_UNCOV_RESCUE", "ls_rare_uncov_rescue", str),
    ("GINC_LS_RARE_UNCOV_RESCUE_COVERED", "ls_rare_uncov_rescue_covered", str),
    ("GINC_LS_RARE_UNCOV_CARRIER_BONUS", "ls_rare_uncov_carrier_bonus", float),
    ("GINC_LS_RARE_UNCOV_NC_QUANTILE", "ls_rare_uncov_nc_quantile", float),
    ("GINC_LS_RARE_UNCOV_NC_POOL", "ls_rare_uncov_nc_pool", str),
    ("GINC_LS_RARE_UNCOV_GAMMA_COVER", "ls_rare_uncov_gamma_cover", str),
    ("GINC_LS_RARE_UNCOV_TRANSPLANT", "ls_rare_uncov_transplant", str),
    ("GINC_LS_RARE_STATE_SLOTS", "ls_rare_state_slots", int),
    ("GINC_LS_RARE_HMM_K_PICK", "ls_rare_hmm_k_pick", int),
    ("GINC_LS_RARE_HMM_VS_NC", "ls_rare_hmm_vs_nc", str),
    ("GINC_LS_RARE_HMM_AGREE_DEVICE", "ls_rare_hmm_agree_device", str),
    ("GINC_LS_RARE_HMM_AGREE_SPARSE", "ls_rare_hmm_agree_sparse", str),
    ("GINC_LS_RARE_MMSE", "ls_rare_mmse", str),
    ("GINC_LS_RARE_MMSE_CARRIER_ONLY", "ls_rare_mmse_carrier_only", str),
    ("GINC_LS_RARE_MMSE_CARRIER_BLEND", "ls_rare_mmse_carrier_blend", float),
    ("GINC_LS_RARE_MMSE_CARRIER_MIN_MASS", "ls_rare_mmse_carrier_min_mass", float),
    ("GINC_LS_RARE_CARRIER_GAMMA_BOOST", "ls_rare_carrier_gamma_boost", float),
    ("GINC_LS_RARE_CARRIER_GAMMA_FLOOR", "ls_rare_carrier_gamma_floor", float),
    ("GINC_LS_RARE_CARRIER_GAMMA_MAX_FRAC", "ls_rare_carrier_gamma_max_frac", float),
    ("GINC_LS_RARE_CARRIER_CHIP_AGREE_MIN", "ls_rare_carrier_chip_agree_min", float),
    ("GINC_LS_FB_JOINT_CHECK", "ls_fb_joint_check", str),
    ("GINC_LS_CHIP_IBS_GAMMA_POW", "ls_chip_ibs_gamma_pow", float),
    ("GINC_PBWT_SCORE", "pbwt_score", str),
    ("GINC_PBWT_CHIP_AGREE_RARE_SCALE", "pbwt_chip_agree_rare_scale", float),
    ("GINC_PBWT_CHIP_AGREE_RARE_SLOTS", "pbwt_chip_agree_rare_slots", int),
    ("GINC_PBWT_AGREE_GPUS", "pbwt_agree_gpus", int),
    ("GINC_LS_FB_GPUS", "ls_fb_gpus", int),
    ("GINC_PBWT_CACHE_DIR", "pbwt_cache_dir", str),
    ("GINC_PBWT_CACHE_SAVE", "pbwt_cache_save", str),
    ("GINC_PBWT_CACHE_LOAD", "pbwt_cache_load", str),
    ("GINC_LS_HAP_CACHE_DIR", "ls_hap_cache_dir", str),
    ("GINC_LS_HAP_CACHE_SAVE", "ls_hap_cache_save", str),
    ("GINC_LS_HAP_CACHE_LOAD", "ls_hap_cache_load", str),
    ("GINC_LS_FB_BATCH", "ls_fb_batch", int),
    ("GINC_PBWT_GATHER_BATCH", "pbwt_gather_batch", int),
    ("GINC_PBWT_GATHER_VRAM_FRAC", "pbwt_gather_vram_frac", float),
    ("GINC_LS_FB_VRAM_FRAC", "ls_fb_vram_frac", float),
    ("GINC_LS_UNCOV_AGREE_BATCH", "ls_uncov_agree_batch", int),
    ("GINC_PBWT_LOCAL_UNION", "pbwt_local_union", str),
    ("GINC_PBWT_UNION_L", "pbwt_union_l", int),
    ("GINC_LD_RECOMB_DIFF_THRESHOLD", "ld_recomb_diff_threshold", float),
    ("GINC_LD_MIN_BLOCK_SITES", "ld_min_block_sites", int),
    ("GINC_LD_MAX_BLOCK_SITES", "ld_max_block_sites", int),
    ("GINC_PBWT_UNION_MODULO_CM", "pbwt_union_modulo_cm", float),
    ("GINC_PBWT_UNION_MODULO_SITES", "pbwt_union_modulo_sites", int),
    ("GINC_PBWT_UNION_WINDOW_SITES", "pbwt_union_window_sites", int),
    ("GINC_PBWT_UNION_K_MAX", "pbwt_union_k_max", int),
    ("GINC_PBWT_UNION_SITE_CAP", "pbwt_union_site_cap", int),
    ("GINC_PBWT_RARE_DEPTH", "pbwt_rare_depth", int),
    ("GINC_PBWT_RARE_RANK_BUDGET", "pbwt_rare_rank_budget", int),
    ("GINC_PBWT_STORERARE_LEFTOVER_FRAC", "pbwt_storerare_leftover_frac", float),
    ("GINC_PBWT_UNION_IBS_FRAC", "pbwt_union_ibs_frac", float),
    ("GINC_PBWT_LD_MERGE_K_MAX", "pbwt_ld_merge_k_max", int),
    ("GINC_PBWT_LD_MERGE_PRIMARY_FRAC", "pbwt_ld_merge_primary_frac", float),
    ("GINC_PBWT_LD_MERGE_PRIMARY_CAP", "pbwt_ld_merge_primary_cap", int),
    ("GINC_PBWT_LD_MERGE_RERANK", "pbwt_ld_merge_rerank", str),
    ("GINC_PBWT_LD_MERGE_CORE_K", "pbwt_ld_merge_core_k", int),
    ("GINC_PBWT_LD_MERGE_CORE_FRAC", "pbwt_ld_merge_core_frac", float),
    ("GINC_PBWT_LD_MERGE_RARE_KEEP", "pbwt_ld_merge_rare_keep", int),
    ("GINC_CHUNK_BUFFER_SITES", "chunk_buffer_sites", int),
    ("GINC_PANEL_REF_MAX_MB", "panel_ref_max_mb", float),
    ("GINC_PBWT_RARE_REWARD_WEIGHT", "pbwt_rare_reward_weight", float),
    ("GINC_PBWT_RARE_REWARD_CLIP", "pbwt_rare_reward_clip", float),
    ("GINC_PBWT_RARE_TEMPERATURE", "pbwt_rare_temperature", float),
    ("GINC_PBWT_RARE_INJECT", "pbwt_rare_inject", str),
    ("GINC_PBWT_RARE_INJECT_SLOTS", "pbwt_rare_inject_slots", int),
    ("GINC_PBWT_RARE_INJECT_FRAC", "pbwt_rare_inject_frac", float),
    ("GINC_PBWT_RARE_INJECT_APPEND", "pbwt_rare_inject_append", str),
    ("GINC_PBWT_RARE_INJECT_MAX_SITES", "pbwt_rare_inject_max_sites", int),
    ("GINC_PBWT_RARE_INJECT_MAF_POW", "pbwt_rare_inject_maf_pow", float),
    ("GINC_PBWT_RARE_INJECT_IBD", "pbwt_rare_inject_ibd", str),
    ("GINC_PBWT_RARE_INJECT_IBD_RADIUS", "pbwt_rare_inject_ibd_radius", float),
    ("GINC_PBWT_RARE_INJECT_IBD_SCALE", "pbwt_rare_inject_ibd_scale", float),
    ("GINC_PBWT_RARE_INJECT_MODE", "pbwt_rare_inject_mode", str),
    ("GINC_PBWT_RARE_MISSING_SCALE", "pbwt_rare_missing_scale", float),
    ("GINC_PBWT_IBD_AUGMENT_SLOTS", "pbwt_ibd_augment_slots", int),
    ("GINC_PBWT_IBD_AUGMENT_FRAC", "pbwt_ibd_augment_frac", float),
    ("GINC_PBWT_IBD_AUGMENT_MAF_POW", "pbwt_ibd_augment_maf_pow", float),
    ("GINC_PBWT_COVER_PI_STAR", "pbwt_cover_pi_star", float),
    ("GINC_PBWT_COVER_AUTO_BUMP", "pbwt_cover_auto_bump", str),
    ("GINC_PBWT_COVER_AUTO_BUMP_MAX", "pbwt_cover_auto_bump_max", int),
    ("GINC_PBWT_K_GRID", "pbwt_k_grid", str),
    ("GINC_PBWT_K_MAX", "pbwt_k_max", int),
    ("GINC_PBWT_K_CHOSEN", "pbwt_k_chosen", int),
    ("GINC_PBWT_COVER_MAF_MAX", "pbwt_cover_maf_max", float),
    ("GINC_GENERATOR_KIND", "generator_kind", str),
    ("GINC_DONOR_SHARPEN", "donor_sharpen", str),
    ("GINC_MLM_CHIP_ONLY_TARGET", "mlm_b1_chip_only_target", str),
    ("GINC_MLM_CHIP_FIRST_LS", "mlm_chip_first_ls", str),
    ("GINC_MLM_STOP_ON_GATE_GO", "mlm_stop_on_gate_go", str),
    ("GINC_MLM_EVAL_BATCH_SIZE", "mlm_eval_batch_size", int),
    ("GINC_MLM_DECODE_MODE", "mlm_decode_mode", str),
    ("GINC_MLM_WINDOWS_PER_EPOCH", "mlm_windows_per_epoch", int),
    ("GINC_MLM_PRETRAIN_WINDOWS_PER_EPOCH", "mlm_pretrain_windows_per_epoch", int),
    ("GINC_MLM_DONOR_LOCAL_RADIUS", "mlm_donor_local_radius", int),
    ("GINC_MLM_DONOR_LOCAL_SCALE", "mlm_donor_local_scale", float),
    ("GINC_MLM_DONOR_AGREE_SCALE", "mlm_donor_agree_scale", float),
    ("GINC_MLM_DONOR_AGREE_WINDOW_SCALE", "mlm_donor_agree_window_scale", float),
    ("GINC_MLM_CHIP_GAP_QUANTILE", "mlm_chip_gap_quantile", float),
    ("GINC_MLM_PIECEWISE_GAP_MULT", "mlm_piecewise_gap_mult", float),
    ("GINC_MLM_DISAGREE_GAP_MULT", "mlm_disagree_gap_mult", float),
    ("GINC_MLM_DISAGREE_RADIUS", "mlm_disagree_radius", int),
    ("GINC_MLM_PHEAD_SWITCH_SCALE", "mlm_phead_switch_scale", float),
    ("GINC_MLM_PHEAD_VISIBLE_SCALE", "mlm_phead_visible_scale", float),
    ("GINC_MLM_PHEAD_SWITCH_CONF", "mlm_phead_switch_conf", float),
    ("GINC_MLM_HYBRID_GAP_COPY_DIV", "mlm_hybrid_gap_copy_div", float),
    ("GINC_MLM_STE_SWITCH_SCALE", "mlm_ste_switch_scale", float),
    ("GINC_MLM_CHIP_DROPOUT", "mlm_chip_dropout", float),
    ("GINC_MLM_DIAGNOSE_GATE", "mlm_diagnose_gate", str),
    ("GINC_MLM_LOG_EVERY", "mlm_log_every", int),
    ("GINC_MLM_EXPORT_MAX_ERR", "export_max_err", float),
    ("GINC_MLM_EXPORT_MIN_ACCEPT_FRAC", "export_min_accept_frac", float),
    # Exp H: direct impute — GINC on missing only; no tool softblend/qc export.
    ("GINC_IDEAL_DIRECT_IMPUTE", "ideal_direct_impute", str),
    # Ideal option-1: export-only refine qc_mask blend (Beagle outside Q).
    ("GINC_IDEAL_REFINE_QC_EXPORT", "ideal_refine_qc_export", str),
    ("GINC_REFINE_EXPORT_BLEND", "refine_export_blend", float),
    ("GINC_REFINE_EXPORT_MODE", "refine_export_mode", str),
    # Cap refine Q to rare AF (0 = off). Mid-rare Beagle-safe when Prefer-DS hurts.
    ("GINC_REFINE_EXPORT_MAF_MAX", "refine_export_maf_max", float),
    ("GINC_REFINE_EXPORT_MAF_SOURCE", "refine_export_maf_source", str),
    ("GINC_REFINE_EXPORT_CONF_MARGIN", "refine_export_conf_margin", float),
    # Softblend α schedule from Q% × phaser × mean tool suspicion (Exp B).
    ("GINC_REFINE_BLEND_SCHEDULE", "refine_blend_schedule", str),
    ("GINC_REFINE_BLEND_Q_LOW", "refine_blend_q_low", float),
    ("GINC_REFINE_BLEND_Q_MID", "refine_blend_q_mid", float),
    ("GINC_REFINE_BLEND_ALPHA_LOW", "refine_blend_alpha_low", float),
    ("GINC_REFINE_BLEND_ALPHA_MID", "refine_blend_alpha_mid", float),
    ("GINC_REFINE_BLEND_ALPHA_HIGH_BEAGLE", "refine_blend_alpha_high_beagle", float),
    # Mild α for flat mean_s_Q and high-M no-R² (default 0.12 = ALPHA_LOW).
    ("GINC_REFINE_BLEND_ALPHA_MILD", "refine_blend_alpha_mild", float),
    # Fixed α for high-M + R² when mean_s_Q ≥ S_TARGET (default 0.9).
    ("GINC_REFINE_BLEND_ALPHA_HIGH_M", "refine_blend_alpha_high_m", float),
    ("GINC_REFINE_BLEND_WEAK_MAF_MAX", "refine_blend_weak_maf_max", float),
    ("GINC_REFINE_BLEND_WEAK_MAF_MIN", "refine_blend_weak_maf_min", float),
    ("GINC_REFINE_BLEND_WEAK_MAF_SOURCE", "refine_blend_weak_maf_source", str),
    # mean_s_Q < S_TARGET → AF0∪tool + ALPHA_MILD (both M; no site-budget).
    ("GINC_REFINE_FLAT_S_Q_SHRINK_S_TARGET", "refine_flat_s_q_shrink_s_target", float),
    # Low-M only: mean s on eligible < thresh → AF0-only Q (no tool) + ALPHA_ULTRA_FLAT.
    ("GINC_REFINE_ULTRA_FLAT_S_Q_THRESH", "refine_ultra_flat_s_q_thresh", float),
    ("GINC_REFINE_BLEND_ALPHA_ULTRA_FLAT", "refine_blend_alpha_ultra_flat", float),
    ("GINC_REFINE_Q_EXPAND", "refine_q_expand", int),
    ("GINC_REFINE_Q_EXPAND_BETA", "refine_q_expand_beta", float),
    ("GINC_REFINE_Q_EXPAND_Q_MAX", "refine_q_expand_q_max", float),
    # Legacy DR2_* kept: MIN_FRAC = usable INFO R² floor; GATE/THRESH unused.
    ("GINC_REFINE_BLEND_DR2_GATE", "refine_blend_dr2_gate", str),
    ("GINC_REFINE_BLEND_DR2_THRESH", "refine_blend_dr2_thresh", float),
    ("GINC_REFINE_BLEND_DR2_MIN_FRAC", "refine_blend_dr2_min_frac", float),
    ("GINC_REFINE_MISMATCH_THRESH", "refine_mismatch_thresh", float),
    ("GINC_REFINE_MISMATCH_M", "refine_mismatch_m", float),
    ("GINC_REFINE_MISMATCH_TIGHTEN_Q", "refine_mismatch_tighten_q", str),
    ("GINC_REFINE_MISMATCH_Q_BETA", "refine_mismatch_q_beta", float),
    # Legacy SITE_CHANGE_* (soft site-budget removed from emit; kept for compat).
    ("GINC_REFINE_SITE_CHANGE_CAP", "refine_site_change_cap", float),
    ("GINC_REFINE_SITE_CHANGE_TRIGGER", "refine_site_change_trigger", float),
    ("GINC_REFINE_SITE_CHANGE_EPS", "refine_site_change_eps", float),
    ("GINC_REFINE_SITE_CHANGE_PROTECT_RARE", "refine_site_change_protect_rare", str),
    ("GINC_REFINE_SITE_CHANGE_PROTECT_MAF", "refine_site_change_protect_maf", float),
    ("GINC_REFINE_SITE_CHANGE_SKIP_FLOOR", "refine_site_change_skip_floor", str),
    ("GINC_REFINE_SITE_CHANGE_ALPHA_PRE_Q", "refine_site_change_alpha_pre_q", str),
    # Legacy alias for ALPHA_MILD (same resolve path).
    ("GINC_REFINE_SITE_CHANGE_ALPHA_MILD", "refine_site_change_alpha_mild", float),
    ("GINC_EXPORT_PHASER", "export_phaser", str),
    ("GINC_EXPORT_IMPUTER", "export_imputer", str),
    ("GINC_HAP_QC_MASK_MODE", "hap_qc_mask_mode", str),
    ("GINC_HAP_QC_THEORY_BETA", "hap_qc_theory_beta", float),
    ("GINC_HAP_QC_COPY_LAMBDA", "hap_qc_copy_lambda", float),
    # Ideal refine-qc emit: disable multi-tier auto-select (env "0"/"1").
    ("GINC_HAP_QC_AUTO_SELECT", "hap_qc_auto_select", str),
    ("GINC_HAP_QC_RANDOM_UNMASK_TO_TARGET", "hap_qc_random_unmask_to_target", str),
    ("GINC_HAP_QC_USE_TOOL_CONFIDENCE", "hap_qc_use_tool_confidence", str),
)


def apply_mlm_env_to_params(ginc_params: Dict[str, Any]) -> Dict[str, Any]:
    """Stamp ``ginc_params`` from env when the env var is explicitly set.

    Explicit env always wins (Ideal recipe / operator override), including
    numeric ``0`` (e.g. ``GINC_PBWT_CHIP_AGREE_RARE_SLOTS=0`` must disable
    slots even if a prior value was 16). Empty / unset env leaves params
    unchanged.
    """
    for env_key, param_key, caster in _ENV_TO_PARAM:
        raw = os.environ.get(env_key)
        if raw is None or raw == "":
            continue
        try:
            ginc_params[param_key] = caster(raw)
        except (TypeError, ValueError):
            print(f"WARNING: ignore invalid {env_key}={raw!r}")
    return ginc_params


def setdefault_mlm_params(ginc_params: Dict[str, Any]) -> Dict[str, Any]:
    """Defaults for MLM; does not activate pretrain unless phase/env says so."""
    apply_mlm_env_to_params(ginc_params)
    ginc_params.setdefault("generator_kind", "mlp")
    ginc_params.setdefault("mlm_phase", "")
    ginc_params.setdefault("mlm_seq_len", 256)
    ginc_params.setdefault("mlm_stride", 128)
    ginc_params.setdefault("mlm_mask_scheme", "m0")
    ginc_params.setdefault("mlm_mask_frac", 0.15)
    ginc_params.setdefault("mlm_mask_span", 0)
    ginc_params.setdefault("mlm_gap_loss_pow", 0.0)
    ginc_params.setdefault("mlm_rare_loss_pow", 0.0)
    ginc_params.setdefault("mlm_rare_loss_maf_max", 0.01)
    ginc_params.setdefault("mlm_replace_mask", 0.80)
    ginc_params.setdefault("mlm_replace_random", 0.10)
    ginc_params.setdefault("mlm_d_model", 256)
    ginc_params.setdefault("mlm_nhead", 8)
    ginc_params.setdefault("mlm_layers", 4)
    ginc_params.setdefault("mlm_ffn", 1024)
    ginc_params.setdefault("mlm_dropout", 0.1)
    ginc_params.setdefault("mlm_locus_mode", "off")
    ginc_params.setdefault("mlm_tok_mask", _DEFAULT_TOK_MASK)
    ginc_params.setdefault("mlm_tok_pad", _DEFAULT_TOK_PAD)
    ginc_params.setdefault("mlm_pretrain_epochs", None)  # fall back to iterations
    ginc_params.setdefault("mlm_ref_holdout_frac", 0.10)
    ginc_params.setdefault("mlm_lr", 1e-3)
    ginc_params.setdefault("mlm_ckpt_dir", "./ginc_checkpoints")
    ginc_params.setdefault("mlm_log_every", 50)
    raw_stop = ginc_params.get("mlm_stop_on_gate_go")
    if isinstance(raw_stop, str):
        ginc_params["mlm_stop_on_gate_go"] = raw_stop.strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    else:
        ginc_params.setdefault("mlm_stop_on_gate_go", False)
    raw_chip_only = ginc_params.get("mlm_b1_chip_only_target")
    if isinstance(raw_chip_only, str):
        ginc_params["mlm_b1_chip_only_target"] = raw_chip_only.strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    else:
        # Product default: impute-from-chip (env GINC_MLM_CHIP_ONLY_TARGET=1).
        ginc_params.setdefault("mlm_b1_chip_only_target", True)
    raw_diag = ginc_params.get("mlm_diagnose_gate")
    if isinstance(raw_diag, str):
        ginc_params["mlm_diagnose_gate"] = raw_diag.strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    else:
        ginc_params.setdefault("mlm_diagnose_gate", False)
    # After env apply so GINC_MLM_WINDOWS_PER_EPOCH=0 is kept (setdefault would
    # not replace 0; apply must run first so 0 is not treated as missing).
    ginc_params.setdefault("mlm_windows_per_epoch", 1)
    # A1 window count is separate: B1 `GINC_MLM_WINDOWS_PER_EPOCH=0` (all)
    # trained every window in A1 and hybrid missed GATE (err=0.025 vs 0).
    ginc_params.setdefault("mlm_pretrain_windows_per_epoch", 1)
    ginc_params.setdefault("mlm_decode_mode", "auto")
    ginc_params.setdefault("mlm_phead_visible_scale", 0.0)
    ginc_params.setdefault("mlm_chip_dropout", 0.0)
    return ginc_params


def mlm_windows_per_epoch(raw: Any, n_windows: int) -> int:
    """0 / negative = all windows. ``or 1`` would treat 0 as missing."""
    n_win = max(1, int(n_windows))
    if raw is None or raw == "":
        n = 1
    else:
        n = int(raw)
    if n <= 0:
        return n_win
    return max(1, min(n, n_win))


def mlm_sliding_windows(
    block_len: int, seq_len: int, stride: int
) -> List[Tuple[int, int]]:
    """Inclusive-start, exclusive-end windows along a block.

    Full-size windows via ``range(0, block_len - seq_len + 1, stride)``, then
    append a final window ending at ``block_len`` if the tip is not covered.
    """
    if block_len <= 0:
        return []
    if seq_len <= 0 or stride <= 0:
        raise ValueError("mlm_seq_len and mlm_stride must be positive")
    if block_len <= seq_len:
        return [(0, block_len)]
    starts = list(range(0, block_len - seq_len + 1, stride))
    last_start = block_len - seq_len
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return [(s, s + seq_len) for s in starts]


def _span_mask_positions(
    t_len: int, n_mask: int, span_len: int, rng: np.random.Generator
) -> np.ndarray:
    """Contiguous spans totaling ``n_mask`` loci (chip-gap style corruption)."""
    span = max(2, min(int(span_len), int(t_len)))
    chosen: list[int] = []
    seen = set()
    guard = 0
    while len(chosen) < n_mask and guard < t_len * 32:
        guard += 1
        start = int(rng.integers(0, t_len))
        for j in range(start, min(start + span, t_len)):
            if j in seen:
                continue
            seen.add(j)
            chosen.append(j)
            if len(chosen) >= n_mask:
                break
    if len(chosen) < n_mask:
        rest = np.array(
            [i for i in range(t_len) if i not in seen], dtype=np.int64
        )
        rng.shuffle(rest)
        chosen.extend(int(x) for x in rest[: n_mask - len(chosen)])
    return np.asarray(chosen[:n_mask], dtype=np.int64)


def _m2_observe_positions(
    t_len: int, n_obs: int, rng: np.random.Generator
) -> np.ndarray:
    """One observed locus per equal bin (chip-like spacing, no fixed stride)."""
    n_obs = max(1, min(int(n_obs), int(t_len)))
    bins = np.array_split(np.arange(t_len, dtype=np.int64), n_obs)
    picks = []
    for b in bins:
        if b.size:
            picks.append(int(b[int(rng.integers(0, b.size))]))
    return np.asarray(picks, dtype=np.int64)


def apply_mlm_m2(
    alleles_bt: torch.Tensor,
    mask_frac: float,
    tok_mask: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chip-density mask: sparse observed alleles, all else ``[MASK]`` + CE labels.

    Matches B1 ``_encode_chip_context`` (visible chip_train, rest MASK). No
    80/10/10 identity leak — that extra context made M0/M1 unlike OMNI chip.
    """
    if alleles_bt.dim() != 2:
        raise ValueError("alleles_bt must be (B, T)")
    B, T = alleles_bt.shape
    n_mask = max(1, int(round(float(mask_frac) * T)))
    n_mask = min(n_mask, T - 1) if T > 1 else T
    n_obs = max(1, T - n_mask) if T > 1 else 0
    input_ids = alleles_bt.clone()
    labels = torch.full(
        (B, T), _CE_IGNORE_INDEX, dtype=torch.long, device=alleles_bt.device
    )
    alleles_np = alleles_bt.detach().cpu().numpy().astype(np.int64)
    for b in range(B):
        if n_obs <= 0:
            obs = np.array([], dtype=np.int64)
        else:
            obs = _m2_observe_positions(T, n_obs, rng)
        obs_set = set(int(x) for x in obs.tolist())
        for j in range(T):
            if j in obs_set:
                input_ids[b, j] = int(alleles_np[b, j])
            else:
                input_ids[b, j] = tok_mask
                labels[b, j] = int(alleles_np[b, j])
    return input_ids, labels


def apply_mlm_corruption(
    alleles_bt: torch.Tensor,
    mask_frac: float,
    replace_mask: float,
    replace_random: float,
    tok_mask: int,
    rng: np.random.Generator,
    span_len: int = 0,
    scheme: str = "m0",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dispatch M0/M1 (BERT 80/10/10, optional spans) vs M2 (chip density)."""
    s = str(scheme or "m0").lower()
    if s in ("m2", "chip", "chip_density"):
        return apply_mlm_m2(alleles_bt, mask_frac, tok_mask, rng)
    return apply_mlm_m0(
        alleles_bt,
        mask_frac,
        replace_mask,
        replace_random,
        tok_mask,
        rng,
        span_len=span_len,
    )


def nearest_visible_distance(
    input_ids: torch.Tensor, tok_mask: int, tok_pad: int
) -> torch.Tensor:
    """Per-locus distance to nearest non-MASK, non-PAD token (chip-gap geometry)."""
    if input_ids.dim() != 2:
        raise ValueError("input_ids must be (B, T)")
    B, T = input_ids.shape
    vis = (input_ids != int(tok_mask)) & (input_ids != int(tok_pad))
    dist = torch.full(
        (B, T), float(T), device=input_ids.device, dtype=torch.float32
    )
    pos = torch.arange(T, device=input_ids.device, dtype=torch.float32)
    for b in range(B):
        idx = vis[b].nonzero(as_tuple=False).flatten()
        if idx.numel() == 0:
            continue
        dist[b] = (pos.unsqueeze(0) - idx.float().unsqueeze(1)).abs().amin(dim=0)
    return dist


def mlm_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    input_ids: torch.Tensor,
    tok_mask: int,
    tok_pad: int,
    gap_pow: float,
    rare_pow: float = 0.0,
    rare_maf_max: float = 0.01,
    alleles_bt: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CE on MLM labels; optional gap-distance and rare-MAF upweights."""
    ce = F.cross_entropy(
        logits.reshape(-1, 2),
        labels.reshape(-1),
        ignore_index=_CE_IGNORE_INDEX,
        reduction="none",
    ).view_as(labels)
    valid = labels != _CE_IGNORE_INDEX
    if not bool(valid.any()):
        return logits.new_zeros(())
    pow_g = float(gap_pow or 0)
    pow_r = float(rare_pow or 0)
    if pow_g <= 0 and pow_r <= 0:
        return ce[valid].mean()
    w = torch.ones_like(ce, dtype=torch.float32)
    if pow_g > 0:
        w = w * nearest_visible_distance(input_ids, tok_mask, tok_pad).clamp_min(
            1.0
        ).pow(pow_g)
    if pow_r > 0 and alleles_bt is not None:
        af = alleles_bt.detach().float().mean(dim=0)
        maf = torch.minimum(af, 1.0 - af)
        rare = (maf <= float(rare_maf_max)).to(dtype=w.dtype)
        w = w * (1.0 + pow_r * rare.unsqueeze(0).expand_as(w))
    w = torch.where(valid, w, torch.zeros_like(w))
    return (ce * w).sum() / w.sum().clamp_min(1e-8)


def apply_mlm_m0(
    alleles_bt: torch.Tensor,
    mask_frac: float,
    replace_mask: float,
    replace_random: float,
    tok_mask: int,
    rng: np.random.Generator,
    span_len: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """BERT-style M0 mask on binary alleles (no PAD). Labels use ignore_index off-mask.

    ``span_len`` >= 2 masks contiguous runs (OMNI chip gaps); 0 keeps i.i.d. sites.
    """
    if alleles_bt.dim() != 2:
        raise ValueError("alleles_bt must be (B, T)")
    B, T = alleles_bt.shape
    n_mask = max(1, int(round(float(mask_frac) * T)))
    n_mask = min(n_mask, T)
    input_ids = alleles_bt.clone()
    labels = torch.full(
        (B, T), _CE_IGNORE_INDEX, dtype=torch.long, device=alleles_bt.device
    )
    alleles_np = alleles_bt.detach().cpu().numpy().astype(np.int64)
    span = int(span_len or 0)
    for b in range(B):
        if span >= 2:
            idx = _span_mask_positions(T, n_mask, span, rng)
        else:
            idx = rng.choice(T, size=n_mask, replace=False)
        for j in idx:
            labels[b, j] = int(alleles_np[b, j])
            u = float(rng.random())
            if u < replace_mask:
                input_ids[b, j] = tok_mask
            elif u < replace_mask + replace_random:
                input_ids[b, j] = int(rng.integers(0, 2))
            # else keep original allele
    return input_ids, labels


def pad_window_alleles(
    alleles_1d: torch.Tensor, seq_len: int, tok_pad: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad a length-L allele row to ``seq_len``. Returns (ids, key_padding_mask)."""
    L = int(alleles_1d.numel())
    if L > seq_len:
        raise ValueError("window longer than mlm_seq_len")
    ids = torch.full(
        (seq_len,), tok_pad, dtype=torch.long, device=alleles_1d.device
    )
    ids[:L] = alleles_1d.to(dtype=torch.long)
    # nn.Transformer: True = ignore
    key_padding = torch.zeros(seq_len, dtype=torch.bool, device=alleles_1d.device)
    if L < seq_len:
        key_padding[L:] = True
    return ids, key_padding


def masked_allele_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Accuracy on positions where labels != ignore_index."""
    pred = logits.argmax(dim=-1)
    mask = labels != _CE_IGNORE_INDEX
    if not bool(mask.any()):
        return float("nan")
    return float((pred[mask] == labels[mask]).float().mean().item())


LOCUS_MODES = ("off", "embed", "af", "embed_af")
_AF_LOGIT_CLAMP = 1e-4  # panel AF clamp before logit, about +-9.2


class LocusAlleleMLM(nn.Module):
    """Per-locus allele Transformer MLM (seq_len = window of loci).

    ``mlm_locus_mode`` gives the encoder the absolute locus (block-relative
    index) that ``pos_embed`` alone cannot, since windows slide:

    - ``off``: window position only (all ckpts before this option).
    - ``embed``: add a learned per-locus vector (``mlm_n_loci`` rows).
    - ``af``: add a projection of logit(panel AF) at the input, and add
      logit(panel AF) to the allele-1 logit. The head starts at zero, so an
      untrained model predicts the panel AF, and the encoder learns the
      context-driven shift from it.
    - ``embed_af``: both.

    Locus modes need ``locus_start`` (window start within the block) in
    ``forward``; the panel AF comes from ``set_locus_af``.
    """

    def __init__(self, ginc_params: Dict[str, Any]):
        super().__init__()
        d_model = int(ginc_params["mlm_d_model"])
        nhead = int(ginc_params["mlm_nhead"])
        layers = int(ginc_params["mlm_layers"])
        ffn = int(ginc_params["mlm_ffn"])
        dropout = float(ginc_params["mlm_dropout"])
        seq_len = int(ginc_params["mlm_seq_len"])
        tok_pad = int(ginc_params["mlm_tok_pad"])
        mode = str(ginc_params.get("mlm_locus_mode") or "off").lower()
        if mode not in LOCUS_MODES:
            raise ValueError(f"mlm_locus_mode={mode!r}; expected one of {LOCUS_MODES}")
        vocab = 4  # 0,1,MASK,PAD
        self.seq_len = seq_len
        self.tok_pad = tok_pad
        self.locus_mode = mode
        self.n_loci = int(ginc_params.get("mlm_n_loci") or 0)
        if mode != "off" and self.n_loci < 1:
            raise ValueError(f"mlm_locus_mode={mode} needs mlm_n_loci >= 1")
        self.allele_embed = nn.Embedding(vocab, d_model, padding_idx=tok_pad)
        self.pos_embed = nn.Embedding(seq_len, d_model)
        if mode in ("embed", "embed_af"):
            self.locus_embed = nn.Embedding(self.n_loci, d_model)
            nn.init.normal_(self.locus_embed.weight, std=0.02)
        if mode in ("af", "embed_af"):
            # NaN until set_locus_af, so a missing AF fails loudly.
            self.register_buffer(
                "locus_af_logit", torch.full((self.n_loci,), float("nan"))
            )
            self.af_proj = nn.Linear(1, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Linear(d_model, 2)
        if mode in ("af", "embed_af"):
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    @property
    def uses_af(self) -> bool:
        return self.locus_mode in ("af", "embed_af")

    def set_locus_af(self, af: torch.Tensor) -> None:
        """Store logit of the panel allele-1 frequency per locus (train haps only)."""
        if not self.uses_af:
            return
        a = af.detach().reshape(-1).float()
        if a.numel() != self.n_loci:
            raise ValueError(f"locus AF has {a.numel()} loci, model has {self.n_loci}")
        a = a.clamp(_AF_LOGIT_CLAMP, 1.0 - _AF_LOGIT_CLAMP)
        self.locus_af_logit.copy_(torch.log(a) - torch.log1p(-a))

    def _loci(self, locus_start: Any, B: int, T: int, device: torch.device) -> torch.Tensor:
        if locus_start is None:
            raise ValueError(
                f"mlm_locus_mode={self.locus_mode} needs locus_start in forward"
            )
        st = torch.as_tensor(locus_start, dtype=torch.long, device=device).reshape(-1)
        if st.numel() not in (1, B):
            raise ValueError(f"locus_start has {st.numel()} entries for batch {B}")
        if bool((st < 0).any()) or bool((st >= self.n_loci).any()):
            raise ValueError(f"locus_start out of range [0, {self.n_loci})")
        loci = st.view(-1, 1) + torch.arange(T, device=device).view(1, -1)
        # Only padded tail positions can pass the end; they are ignored downstream.
        return loci.clamp(max=self.n_loci - 1).expand(B, T)

    def forward(
        self,
        input_ids: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        locus_start: Any = None,
    ) -> torch.Tensor:
        B, T = input_ids.shape
        if T > self.seq_len:
            raise ValueError(
                f"input T={T} exceeds mlm_seq_len={self.seq_len}"
            )
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, -1)
        h = self.allele_embed(input_ids) + self.pos_embed(pos)
        loci = None
        if self.locus_mode != "off":
            loci = self._loci(locus_start, B, T, input_ids.device)
            if hasattr(self, "locus_embed"):
                h = h + self.locus_embed(loci)
            if self.uses_af:
                al = self.locus_af_logit[loci]
                if bool(torch.isnan(al).any()):
                    raise RuntimeError("locus AF not set; call set_locus_af first")
                h = h + self.af_proj((al / 5.0).unsqueeze(-1))
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)
        logits = self.head(h)
        if loci is not None and self.uses_af:
            # Two-class softmax: adding to class 1 shifts the log-odds.
            bias = torch.zeros_like(logits)
            bias[..., 1] = self.locus_af_logit[loci].to(logits.dtype)
            logits = logits + bias
        return logits


def _binary_ref_long(ref_bt: torch.Tensor) -> torch.Tensor:
    """Map float alleles to {0,1} long."""
    x = ref_bt.detach()
    return (x >= 0.5).to(dtype=torch.long)


def _build_window_batch(
    ref_haps: torch.Tensor,
    hap_indices: Sequence[int],
    win_start: int,
    win_end: int,
    seq_len: int,
    tok_pad: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Stack padded windows for selected haplotypes. Returns ids, pad_mask, true_len."""
    true_len = win_end - win_start
    rows = []
    pads = []
    for i in hap_indices:
        slice_a = _binary_ref_long(ref_haps[i, win_start:win_end])
        ids, kpm = pad_window_alleles(slice_a, seq_len, tok_pad)
        rows.append(ids)
        pads.append(kpm)
    return (
        torch.stack(rows, dim=0).to(device),
        torch.stack(pads, dim=0).to(device),
        true_len,
    )


@torch.no_grad()
def _eval_masked_acc(
    model: LocusAlleleMLM,
    ref_haps: torch.Tensor,
    hap_ids: np.ndarray,
    windows: List[Tuple[int, int]],
    ginc_params: Dict[str, Any],
    device: torch.device,
    rng: np.random.Generator,
    max_batches: int = 8,
) -> float:
    if hap_ids.size == 0 or not windows:
        return float("nan")
    model.eval()
    tok_mask = int(ginc_params["mlm_tok_mask"])
    tok_pad = int(ginc_params["mlm_tok_pad"])
    seq_len = int(ginc_params["mlm_seq_len"])
    batch_size = max(1, int(ginc_params.get("batch_size", 32)))
    accs = []
    for _ in range(max_batches):
        choose_n = min(batch_size, hap_ids.size)
        batch_haps = rng.choice(hap_ids, size=choose_n, replace=False)
        w_i = int(rng.integers(0, len(windows)))
        ws, we = windows[w_i]
        alleles, kpm, true_len = _build_window_batch(
            ref_haps, batch_haps, ws, we, seq_len, tok_pad, device
        )
        real = alleles[:, :true_len]
        inp_real, labels_real = apply_mlm_corruption(
            real,
            float(ginc_params["mlm_mask_frac"]),
            float(ginc_params["mlm_replace_mask"]),
            float(ginc_params["mlm_replace_random"]),
            tok_mask,
            rng,
            span_len=int(ginc_params.get("mlm_mask_span") or 0),
            scheme=str(ginc_params.get("mlm_mask_scheme") or "m0"),
        )
        input_ids = alleles.clone()
        input_ids[:, :true_len] = inp_real
        labels = torch.full(
            alleles.shape, _CE_IGNORE_INDEX, dtype=torch.long, device=device
        )
        labels[:, :true_len] = labels_real
        logits = model(input_ids, key_padding_mask=kpm, locus_start=ws)
        accs.append(masked_allele_accuracy(logits, labels))
    model.train()
    finite = [a for a in accs if a == a]
    if not finite:
        return float("nan")
    return float(sum(finite) / len(finite))


def apply_mlm_m2_fast(
    alleles_bt: torch.Tensor,
    mask_frac: float,
    tok_mask: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorised ``apply_mlm_m2``: one observed locus per equal bin, rest MASK."""
    if alleles_bt.dim() != 2:
        raise ValueError("alleles_bt must be (B, T)")
    B, T = alleles_bt.shape
    if T <= 1:
        return apply_mlm_m2(alleles_bt, mask_frac, tok_mask, rng)
    n_mask = max(1, int(round(float(mask_frac) * T)))
    n_mask = min(n_mask, T - 1)
    n_obs = max(1, T - n_mask)
    bins = np.array_split(np.arange(T, dtype=np.int64), n_obs)
    starts = np.array([b[0] for b in bins], dtype=np.int64)
    sizes = np.array([b.size for b in bins], dtype=np.int64)
    offs = (rng.random((B, n_obs)) * sizes[None, :]).astype(np.int64)
    picks = starts[None, :] + np.minimum(offs, sizes[None, :] - 1)
    dev = alleles_bt.device
    obs = torch.zeros((B, T), dtype=torch.bool, device=dev)
    obs[torch.arange(B, device=dev).unsqueeze(1), torch.as_tensor(picks, device=dev)] = True
    input_ids = torch.where(obs, alleles_bt, torch.full_like(alleles_bt, int(tok_mask)))
    labels = torch.where(obs, torch.full_like(alleles_bt, _CE_IGNORE_INDEX), alleles_bt)
    return input_ids, labels


def _holdout_ce(
    model: "LocusAlleleMLM",
    ref_haps: torch.Tensor,
    hold_ids: np.ndarray,
    eval_windows: List[Tuple[int, int]],
    train_af: torch.Tensor,
    train_mean: float,
    mask_frac: float,
    tok_mask: int,
    batch: int,
    seed: int,
) -> Dict[str, float]:
    """Unweighted CE on M2-masked loci of held-out haplotypes, with two baselines.

    Both baselines score the same masked loci: a constant (train allele-1 rate)
    and the per-locus train allele frequency. An encoder that ignores its input
    lands near the constant; the per-locus baseline needs locus information the
    encoder can only infer from visible alleles. A fixed seed keeps the masks
    identical across epochs.
    """
    rng = np.random.default_rng(seed)
    was_training = model.training
    model.eval()
    eps = 1e-6
    c = min(max(float(train_mean), eps), 1.0 - eps)
    lc1, lc0 = math.log(c), math.log(1.0 - c)
    tot = {"ce": 0.0, "ce_const": 0.0, "ce_site_af": 0.0, "p": 0.0, "y": 0.0}
    n = 0
    with torch.no_grad():
        for ws, we in eval_windows:
            a = train_af[ws:we].clamp(eps, 1.0 - eps)
            for s0 in range(0, hold_ids.size, batch):
                idx = torch.as_tensor(hold_ids[s0:s0 + batch], device=ref_haps.device)
                real = (ref_haps[idx, ws:we] >= 0.5).long()
                inp, lab = apply_mlm_m2_fast(real, mask_frac, tok_mask, rng)
                p = F.softmax(model(inp, locus_start=ws).float(), dim=-1)[..., 1].clamp(eps, 1.0 - eps)
                sel = lab != _CE_IGNORE_INDEX
                y = real[sel].float()
                pp = p[sel]
                aa = a.unsqueeze(0).expand_as(p)[sel]
                tot["ce"] += float(-(y * pp.log() + (1 - y) * (1 - pp).log()).sum())
                tot["ce_site_af"] += float(-(y * aa.log() + (1 - y) * (1 - aa).log()).sum())
                tot["ce_const"] += float(-(y * lc1 + (1 - y) * lc0).sum())
                tot["p"] += float(pp.sum())
                tot["y"] += float(y.sum())
                n += int(sel.sum())
    model.train(was_training)
    out = {k: v / max(n, 1) for k, v in tot.items()}
    out["n"] = float(n)
    return out


def _run_full_epochs(
    model: "LocusAlleleMLM",
    opt: torch.optim.Optimizer,
    ref_haps: torch.Tensor,
    train_ids: np.ndarray,
    hold_ids: np.ndarray,
    windows: List[Tuple[int, int]],
    ginc_params: Dict[str, Any],
    rng: np.random.Generator,
    full_epochs: int,
    ckpt_dir: str,
) -> Tuple[float, float, Dict[str, Any]]:
    """True epochs: every (window, haplotype batch) pair once per epoch, shuffled.

    Keeps the state with the lowest held-out CE at the first eval mask fraction,
    writes it to ``mlm_pretrain_full_best_partial.pt`` after each improvement so
    a timeout keeps the best model, and stops after ``mlm_pretrain_patience``
    epochs without improvement.
    """
    tok_mask = int(ginc_params["mlm_tok_mask"])
    tok_pad = int(ginc_params["mlm_tok_pad"])
    scheme = str(ginc_params.get("mlm_mask_scheme") or "m0").lower()
    mask_frac = float(ginc_params["mlm_mask_frac"])
    batch = max(1, int(ginc_params.get("mlm_pretrain_batch") or 128))
    patience = max(1, int(ginc_params.get("mlm_pretrain_patience") or 3))
    n_eval_w = max(1, int(ginc_params.get("mlm_pretrain_eval_windows") or 48))
    fr_raw = ginc_params.get("mlm_pretrain_eval_mask_fracs") or str(mask_frac)
    eval_fracs = [float(x) for x in str(fr_raw).split(",") if x.strip()]
    gap_pow = float(ginc_params.get("mlm_gap_loss_pow") or 0)
    rare_pow = float(ginc_params.get("mlm_rare_loss_pow") or 0)
    rare_max = float(ginc_params.get("mlm_rare_loss_maf_max") or 0.01)
    if hold_ids.size == 0:
        raise ValueError("full-epoch A1 needs held-out haplotypes (mlm_ref_holdout_frac > 0)")
    dev = ref_haps.device
    train_af = torch.zeros(ref_haps.shape[1], dtype=torch.float32, device=dev)
    for s0 in range(0, train_ids.size, 512):
        idx = torch.as_tensor(train_ids[s0:s0 + 512], device=dev)
        train_af += (ref_haps[idx] >= 0.5).float().sum(dim=0)
    train_af /= float(train_ids.size)
    train_mean = float(train_af.mean())
    ev_idx = np.unique(
        np.linspace(0, len(windows) - 1, min(n_eval_w, len(windows))).round().astype(np.int64)
    )
    eval_windows = [windows[int(i)] for i in ev_idx]
    n_chunks = int(math.ceil(train_ids.size / batch))
    print(
        f"A1 full epochs: max_epochs={full_epochs} batch={batch} "
        f"steps_per_epoch={len(windows) * n_chunks} windows={len(windows)} "
        f"train_haps={train_ids.size} holdout_haps={hold_ids.size} "
        f"eval_windows={len(eval_windows)} eval_mask_fracs={eval_fracs} "
        f"gap_pow={gap_pow} rare_pow={rare_pow} patience={patience} "
        f"train_mean_af={train_mean:.4f}",
        flush=True,
    )
    best_ce, best_state, best_epoch, bad = float("inf"), None, 0, 0
    history: List[Dict[str, Any]] = []
    steps = 0
    last_acc = float("nan")
    ep_loss = float("nan")
    partial = os.path.join(ckpt_dir, "mlm_pretrain_full_best_partial.pt")
    os.makedirs(ckpt_dir, exist_ok=True)

    def _eval_all() -> Tuple[Dict[float, Dict[str, float]], str]:
        evs = {
            f: _holdout_ce(
                model, ref_haps, hold_ids, eval_windows, train_af, train_mean,
                f, tok_mask, batch, seed=12345,
            )
            for f in eval_fracs
        }
        line = " | ".join(
            f"mask={f}: ce={v['ce']:.4f} const={v['ce_const']:.4f} "
            f"site_af={v['ce_site_af']:.4f} mean_p={v['p']:.4f} mean_y={v['y']:.4f}"
            for f, v in evs.items()
        )
        return evs, line

    # Before any step: with locus AF the model must equal the site-AF baseline.
    evs0, line0 = _eval_all()
    history.append({"epoch": 0, "steps": 0, "train_loss": float("nan"),
                    "eval": {str(f): v for f, v in evs0.items()}})
    print(f"A1 epoch=0/{full_epochs} steps=0 locus_mode={model.locus_mode} "
          f"holdout {line0}", flush=True)
    # The untrained state competes too: with locus AF it is the site-AF
    # baseline, and the saved model must never be worse than that.
    best_ce = evs0[eval_fracs[0]]["ce"]
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(full_epochs):
        model.train()
        hap_perm = rng.permutation(train_ids)
        chunks = [hap_perm[s0:s0 + batch] for s0 in range(0, hap_perm.size, batch)]
        pairs = [(w, c) for w in range(len(windows)) for c in range(len(chunks))]
        order = rng.permutation(len(pairs))
        run_sum, run_n = 0.0, 0
        logits = lab = None
        for k, oi in enumerate(order):
            w, c = pairs[int(oi)]
            ws, we = windows[w]
            idx = torch.as_tensor(chunks[c], device=dev)
            real = (ref_haps[idx, ws:we] >= 0.5).long()
            if scheme in ("m2", "chip", "chip_density"):
                inp, lab = apply_mlm_m2_fast(real, mask_frac, tok_mask, rng)
            else:
                inp, lab = apply_mlm_corruption(
                    real, mask_frac,
                    float(ginc_params["mlm_replace_mask"]),
                    float(ginc_params["mlm_replace_random"]),
                    tok_mask, rng,
                    span_len=int(ginc_params.get("mlm_mask_span") or 0),
                    scheme=scheme,
                )
            logits = model(inp, locus_start=ws)
            loss = mlm_ce_loss(
                logits, lab, inp, tok_mask, tok_pad, gap_pow,
                rare_pow=rare_pow, rare_maf_max=rare_max, alleles_bt=real,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
            run_sum += float(loss.item())
            run_n += 1
            if (k + 1) % 1000 == 0:
                print(
                    f"A1 epoch={epoch + 1} step={k + 1}/{len(order)} "
                    f"train_loss_mean={run_sum / run_n:.4f}",
                    flush=True,
                )
        if logits is not None:
            last_acc = masked_allele_accuracy(logits.detach(), lab)
        ep_loss = run_sum / max(run_n, 1)
        evs, line = _eval_all()
        prim = evs[eval_fracs[0]]
        history.append({"epoch": epoch + 1, "steps": steps, "train_loss": ep_loss,
                        "eval": {str(f): v for f, v in evs.items()}})
        print(
            f"A1 epoch={epoch + 1}/{full_epochs} steps={steps} "
            f"train_loss={ep_loss:.4f} holdout {line}",
            flush=True,
        )
        if prim["ce"] < best_ce - 1e-4:
            best_ce, best_epoch, bad = prim["ce"], epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save({"model_state": best_state, "best_epoch": best_epoch,
                        "holdout_ce": best_ce, "holdout_history": history}, partial)
        else:
            bad += 1
            if bad >= patience:
                print(f"A1 early stop at epoch {epoch + 1}; best epoch {best_epoch}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    meta = {
        "pretrain_unit": "full_epoch",
        "optimizer_steps": steps,
        "best_epoch": best_epoch,
        "holdout_ce": best_ce,
        "holdout_history": history,
        "train_mean_af": train_mean,
    }
    return ep_loss, last_acc, meta


def run_mlm_pretrain(
    ref_haps: torch.Tensor,
    ginc_params: Dict[str, Any],
    device: torch.device,
    ld_start: int = 0,
) -> Dict[str, Any]:
    """Train ``LocusAlleleMLM`` on reference haplotypes only.

    ``ref_haps``: (N_ref, D) float/binary on ``device``.
    Returns metrics dict and writes ``mlm_pretrain_block_{ld_start}.pt``.
    """
    setdefault_mlm_params(ginc_params)
    sharpen = str(ginc_params.get("donor_sharpen", "off")).lower()
    if sharpen not in ("", "off", "none", "false", "0"):
        print(
            f"WARNING: mlm_phase=pretrain forces donor_sharpen=off "
            f"(was {sharpen!r})"
        )
    ginc_params["donor_sharpen"] = "off"

    scheme = str(ginc_params.get("mlm_mask_scheme", "m0")).lower()
    if scheme not in ("m0", "m1", "m2", "chip", "chip_density"):
        print(
            f"WARNING: mlm_mask_scheme={scheme!r} unknown; using m0"
        )
        scheme = "m0"
        ginc_params["mlm_mask_scheme"] = "m0"
    else:
        ginc_params["mlm_mask_scheme"] = scheme

    n_ref, n_loci = ref_haps.shape
    seq_len = int(ginc_params["mlm_seq_len"])
    stride = int(ginc_params["mlm_stride"])
    windows = mlm_sliding_windows(n_loci, seq_len, stride)
    if not windows:
        raise RuntimeError("no MLM windows for empty block")

    holdout_frac = float(ginc_params["mlm_ref_holdout_frac"])
    holdout_frac = min(max(holdout_frac, 0.0), 0.5)
    rng = np.random.default_rng(int(ginc_params.get("mlm_seed", 0)))
    perm = rng.permutation(n_ref)
    n_hold = int(round(holdout_frac * n_ref)) if n_ref >= 10 else 0
    if n_hold > 0 and n_hold < n_ref:
        hold_ids = perm[:n_hold]
        train_ids = perm[n_hold:]
    else:
        hold_ids = np.array([], dtype=np.int64)
        train_ids = perm

    epochs = ginc_params.get("mlm_pretrain_epochs")
    if epochs is None:
        epochs = int(ginc_params.get("iterations", 100))
    epochs = max(1, int(epochs))
    batch_size = max(1, int(ginc_params.get("batch_size", 32)))
    tok_mask = int(ginc_params["mlm_tok_mask"])
    tok_pad = int(ginc_params["mlm_tok_pad"])
    log_every = max(1, int(ginc_params.get("mlm_log_every", 50)))

    ginc_params["mlm_n_loci"] = int(n_loci)
    model = LocusAlleleMLM(ginc_params).to(device)
    if model.uses_af:
        # Train haplotypes only, so held-out CE does not see its own alleles.
        af_cnt = torch.zeros(n_loci, dtype=torch.float32, device=ref_haps.device)
        for s0 in range(0, train_ids.size, 512):
            idx = torch.as_tensor(train_ids[s0:s0 + 512], device=ref_haps.device)
            af_cnt += (ref_haps[idx] >= 0.5).float().sum(dim=0)
        model.set_locus_af((af_cnt / float(max(train_ids.size, 1))).to(device))
    opt = torch.optim.Adam(model.parameters(), lr=float(ginc_params["mlm_lr"]))

    n_win_ep = mlm_windows_per_epoch(
        ginc_params.get("mlm_pretrain_windows_per_epoch"), len(windows)
    )
    if n_win_ep >= len(windows) and len(windows) > 1:
        print(
            "WARNING: A1 windows_per_epoch uses every sliding window; "
            "all-window A1 raised MLM holdout but hybrid missed chip_val GATE "
            "on the product test. Prefer mlm_pretrain_windows_per_epoch=1 "
            "(GINC_MLM_PRETRAIN_WINDOWS_PER_EPOCH). "
            "GINC_MLM_WINDOWS_PER_EPOCH is B1-only."
        )

    print(
        f"MLM phase=pretrain mask={scheme.upper()} seq_len={seq_len} stride={stride} "
        f"mask_frac={ginc_params.get('mlm_mask_frac')} "
        f"mask_span={ginc_params.get('mlm_mask_span', 0)} "
        f"gap_pow={ginc_params.get('mlm_gap_loss_pow', 0)} "
        f"rare_pow={ginc_params.get('mlm_rare_loss_pow', 0)} "
        f"donor_sharpen=off windows={len(windows)} windows_per_epoch={n_win_ep} "
        f"n_ref={n_ref} train={train_ids.size} holdout={hold_ids.size} "
        f"legacy_step_epochs={epochs} "
        f"full_epochs={int(ginc_params.get('mlm_pretrain_full_epochs') or 0)} "
        f"locus_mode={model.locus_mode} n_loci={n_loci}"
    )

    last_loss = float("nan")
    last_acc = float("nan")
    extra_meta: Dict[str, Any] = {}
    full_epochs = int(ginc_params.get("mlm_pretrain_full_epochs") or 0)
    if full_epochs <= 0:
        n_b = min(batch_size, train_ids.size)
        seen = epochs * n_win_ep * n_b
        total = len(windows) * max(1, int(train_ids.size))
        print(
            f"WARNING: legacy A1 loop: GINC_MLM_PRETRAIN_EPOCHS={epochs} counts "
            f"optimizer steps, not passes over the data ({epochs} steps x "
            f"{n_win_ep} window(s) x {n_b} haps = {seen} of {total} "
            f"haplotype-windows, {100.0 * seen / total:.3f}%). "
            "Set GINC_MLM_PRETRAIN_FULL_EPOCHS for true epochs.",
            flush=True,
        )
    model.train()
    for epoch in range(epochs if full_epochs <= 0 else 0):
        choose_n = min(batch_size, train_ids.size)
        if choose_n < 1:
            break
        batch_haps = rng.choice(train_ids, size=choose_n, replace=False)
        if n_win_ep <= 1:
            win_order = (int(rng.integers(0, len(windows))),)
        else:
            win_order = rng.permutation(len(windows))[:n_win_ep]
        for w_i in win_order:
            w_i = int(w_i)
            ws, we = windows[w_i]
            alleles, kpm, true_len = _build_window_batch(
                ref_haps, batch_haps, ws, we, seq_len, tok_pad, device
            )
            real = alleles[:, :true_len]
            inp_real, labels_real = apply_mlm_corruption(
                real,
                float(ginc_params["mlm_mask_frac"]),
                float(ginc_params["mlm_replace_mask"]),
                float(ginc_params["mlm_replace_random"]),
                tok_mask,
                rng,
                span_len=int(ginc_params.get("mlm_mask_span") or 0),
                scheme=str(ginc_params.get("mlm_mask_scheme") or "m0"),
            )
            input_ids = alleles.clone()
            input_ids[:, :true_len] = inp_real
            labels = torch.full(
                alleles.shape, _CE_IGNORE_INDEX, dtype=torch.long, device=device
            )
            labels[:, :true_len] = labels_real

            logits = model(input_ids, key_padding_mask=kpm, locus_start=ws)
            loss = mlm_ce_loss(
                logits,
                labels,
                input_ids,
                tok_mask,
                tok_pad,
                float(ginc_params.get("mlm_gap_loss_pow") or 0),
                rare_pow=float(ginc_params.get("mlm_rare_loss_pow") or 0),
                rare_maf_max=float(
                    ginc_params.get("mlm_rare_loss_maf_max") or 0.01
                ),
                alleles_bt=real,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            last_loss = float(loss.item())
            last_acc = masked_allele_accuracy(logits.detach(), labels)
        if (epoch + 1) % log_every == 0 or epoch == 0 or epoch + 1 == epochs:
            print(
                f"MLM ep={epoch + 1}/{epochs} mlm_loss={last_loss:.4f} "
                f"mlm_masked_acc={last_acc:.4f}"
            )

    if full_epochs > 0:
        last_loss, last_acc, extra_meta = _run_full_epochs(
            model, opt, ref_haps, train_ids, hold_ids, windows, ginc_params,
            rng, full_epochs, str(ginc_params["mlm_ckpt_dir"]),
        )
    holdout_acc = _eval_masked_acc(
        model, ref_haps, hold_ids, windows, ginc_params, device, rng
    )
    print(
        f"mlm_loss={last_loss:.4f} mlm_masked_acc={last_acc:.4f} "
        f"mlm_holdout_acc={holdout_acc:.4f} mlm_seq_len={seq_len} "
        f"mask_scheme={scheme.upper()}"
    )

    ckpt_dir = str(ginc_params["mlm_ckpt_dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_name = f"mlm_pretrain_block_{ld_start}.pt"
    ckpt_path = os.path.join(ckpt_dir, ckpt_name)
    snapshot = {
        k: ginc_params[k]
        for k in (
            "mlm_seq_len",
            "mlm_stride",
            "mlm_mask_frac",
            "mlm_mask_span",
            "mlm_gap_loss_pow",
            "mlm_rare_loss_pow",
            "mlm_rare_loss_maf_max",
            "mlm_d_model",
            "mlm_nhead",
            "mlm_layers",
            "mlm_ffn",
            "mlm_dropout",
            "mlm_tok_mask",
            "mlm_tok_pad",
            "mlm_mask_scheme",
            "mlm_locus_mode",
            "mlm_n_loci",
        )
        if k in ginc_params
    }
    torch.save(
        {
            "model_state": model.state_dict(),
            "params_snapshot": snapshot,
            "ld_start": ld_start,
            "mlm_masked_acc": last_acc,
            "mlm_holdout_acc": holdout_acc,
            "mlm_loss": last_loss,
            **extra_meta,
        },
        ckpt_path,
    )
    print(f"mlm_ckpt={ckpt_path}")

    return {
        "mlm_loss": last_loss,
        "mlm_masked_acc": last_acc,
        "mlm_holdout_acc": holdout_acc,
        "mlm_ckpt": ckpt_path,
        "mlm_seq_len": seq_len,
        "n_windows": len(windows),
        "windows_per_epoch": n_win_ep,
        "model": model,
    }


def is_mlm_pretrain_enabled(ginc_params: Dict[str, Any]) -> bool:
    setdefault_mlm_params(ginc_params)
    phase = str(ginc_params.get("mlm_phase", "")).strip().lower()
    return phase == "pretrain"
