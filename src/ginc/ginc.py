import os
import torch

import numpy as np


from pbwt import get_representative_haps
from pbwt_cache import resolve_cache_ld_start, save_pbwt_rsml, try_load_pbwt_rsml
from ls_hap_cache import save_ls_hap_ginc, try_load_ls_hap_ginc
from pbwt_cover import resolve_k_per_block

# Utility functions
from utils import (
    compute_empirical_AF,
    select_hap_qc_mask,
)
from mlm_pretrain import (
    is_mlm_pretrain_enabled,
    run_mlm_pretrain,
    setdefault_mlm_params,
)
from mlm_finetune import (
    assemble_ideal_direct_impute_export,
    assemble_ideal_refine_qc_export,
    build_mlm_b1_chip_only_target,
    build_mlm_b1_refine_context,
    build_pbwt_query_chip_train,
    fixed_chip_train_val_split,
    is_chip_first_ls,
    is_mlm_finetune_enabled,
    local_ld_blocks_for_chunk,
    b1_export_allele_matrix,
    mlm_b1_export_qc_mask,
    resolve_ideal_direct_impute,
    resolve_ideal_refine_qc_export,
    run_mlm_finetune,
)


# --- Checkpoint directory configuration ---
CHECKPOINT_DIR = './ginc_checkpoints'
if not os.path.exists(CHECKPOINT_DIR):
    os.makedirs(CHECKPOINT_DIR)
# -----------------------------------

# ---------------------------------------------------------------------------
# Mode-I / I1-T / I3-OA / I9 contracts (READY_TO_CODE; weights via config/env)
# L_I1 = a_val*BCE_val + a_tr*BCE_train + λ_NLL*NLL_chip + λ_MLM*L_MLM
#       + Σ_W μ_W m_W ρ_W,  ρ_W = ReLU(H_W - δ_W)
# L_MLM backprops to s_θ / emission only (I1-T); constraint detach σ,r (I2).
# ---------------------------------------------------------------------------

# Named MLM target kinds (I1-T). Mode-I allows chip_only / named_teacher only.
MLM_TARGET_KIND_CHIP_ONLY = "chip_only"
MLM_TARGET_KIND_NAMED_TEACHER = "named_teacher"
MLM_TARGET_KIND_IMPUTED_QC = "imputed_qc"
MODE_I_MLM_TARGET_KINDS = (
    MLM_TARGET_KIND_CHIP_ONLY,
    MLM_TARGET_KIND_NAMED_TEACHER,
)

# Env → ginc_params for Mode-I loss / OA (no prompt hard-codes).
_MODE_I_ENV_TO_PARAM = (
    ("GINC_MODE_I", "mode_i_enabled", str),
    ("GINC_MLM_TARGET_KIND", "mlm_target_kind", str),
    ("GINC_CHIP_VAL_BCE_WEIGHT", "chip_val_bce_weight", float),
    ("GINC_CHIP_TRAIN_BCE_WEIGHT", "chip_train_bce_weight", float),
    ("GINC_HMM_NLL_LAMBDA", "hmm_nll_lambda", float),
    ("GINC_I3_OA_EPS", "i3_oa_eps", float),
    ("GINC_I3_OA_MU_SAT_TOL", "i3_oa_mu_sat_tol", float),
    ("GINC_TRAIN_SHARPEN", "train_sharpen", str),
    ("GINC_DECODE_MODE", "decode_mode", str),
    ("GINC_SUPERVISE_CHIP_BCE_WEIGHT", "supervise_chip_bce_weight", float),
    ("GINC_SUPERVISE_OTHER_BCE_WEIGHT", "supervise_other_bce_weight", float),
    ("GINC_CONSTRAINT_CHIP_WEIGHT", "constraint_chip_weight", float),
    ("GINC_HMM_CONSTRAINT_USE_HW", "hmm_constraint_use_Hw", str),
    ("GINC_HMM_CONSTRAINT_HINGE", "hmm_constraint_hinge", str),
    # Ablation: set GINC_HMM_CONSTRAINT_ENABLED=0 to retrain Stage~B without
    # the train-time copying entropy constraint (Prefer-DS decode still runs).
    ("GINC_HMM_CONSTRAINT_ENABLED", "hmm_constraint_enabled", str),
)


def _as_bool_flag(val, default=False):
    if val is None:
        return bool(default)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("",):
        return bool(default)
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    return bool(default)


def _apply_env_overrides(ginc_params, env_table):
    """Copy env into ginc_params when the key is missing or empty."""
    for env_key, param_key, caster in env_table:
        cur = ginc_params.get(param_key, None)
        if cur is not None and cur != "":
            continue
        raw = os.environ.get(env_key)
        if raw is None or raw == "":
            continue
        try:
            ginc_params[param_key] = caster(raw)
        except (TypeError, ValueError):
            print(f"WARNING: ignore invalid {env_key}={raw!r}")
    return ginc_params


def apply_mode_i_train_loss_defaults(ginc_params):
    """I1 / I1-T / I3-OA / I9: named Mode-I loss keys from ginc_params / GINC_* env.

    Does not delete existing keys. Loss weights are never hard-coded in prompts;
    numeric defaults below are named setdefaults only.
    """
    _apply_env_overrides(ginc_params, _MODE_I_ENV_TO_PARAM)

    # Keep legacy chip-only bool in sync with named kind (I1-T).
    raw_kind = ginc_params.get("mlm_target_kind")
    if raw_kind is not None and str(raw_kind).strip() != "":
        kind = str(raw_kind).strip().lower()
        ginc_params["mlm_target_kind"] = kind
        if kind == MLM_TARGET_KIND_CHIP_ONLY:
            ginc_params["mlm_b1_chip_only_target"] = True
        elif kind in (MLM_TARGET_KIND_IMPUTED_QC, MLM_TARGET_KIND_NAMED_TEACHER):
            # named_teacher: Mode-I labels from an explicitly named teacher
            # panel — still no silent Beagle template alleles.
            if kind == MLM_TARGET_KIND_IMPUTED_QC:
                ginc_params["mlm_b1_chip_only_target"] = False
    else:
        chip_only = ginc_params.get("mlm_b1_chip_only_target", True)
        if isinstance(chip_only, str):
            chip_only = _as_bool_flag(chip_only, True)
            ginc_params["mlm_b1_chip_only_target"] = chip_only
        ginc_params.setdefault(
            "mlm_target_kind",
            MLM_TARGET_KIND_CHIP_ONLY if chip_only else MLM_TARGET_KIND_IMPUTED_QC,
        )

    raw_mode_i = ginc_params.get("mode_i_enabled")
    if isinstance(raw_mode_i, str):
        ginc_params["mode_i_enabled"] = _as_bool_flag(raw_mode_i, True)
    else:
        # Ideal stack defaults Mode-I on; legacy refine leaves it unset→False.
        ideal = _as_bool_flag(ginc_params.get("ideal_impute"), False) or _as_bool_flag(
            os.environ.get("GINC_IDEAL_IMPUTE"), False
        )
        ginc_params.setdefault("mode_i_enabled", bool(ideal))

    # Mode-I: forbid Beagle/tool alleles in context (I1). Keep chip-only target.
    if _as_bool_flag(ginc_params.get("mode_i_enabled"), True):
        kind = str(ginc_params.get("mlm_target_kind", "")).strip().lower()
        if kind not in MODE_I_MLM_TARGET_KINDS:
            ginc_params["mlm_target_kind"] = MLM_TARGET_KIND_CHIP_ONLY
            ginc_params["mlm_b1_chip_only_target"] = True

    # L_I1 term weights (named; env may override). Do not remove legacy keys.
    ginc_params.setdefault("chip_val_bce_weight", 10.0)
    ginc_params.setdefault("chip_train_bce_weight", 1.0)
    ginc_params.setdefault("supervise_chip_bce_weight", float(ginc_params["chip_val_bce_weight"]))
    ginc_params.setdefault("supervise_other_bce_weight", 1.0)
    ginc_params.setdefault("constraint_chip_weight", 5.0)
    ginc_params.setdefault("hmm_nll_lambda", ginc_params.get("hmm_nll_lambda", 1.0))
    ginc_params.setdefault("i3_oa_eps", 1e-3)
    ginc_params.setdefault("i3_oa_mu_sat_tol", 1e-6)

    # I2: Ideal constraint branch must detach σ/r (never silently off).
    ginc_params.setdefault("hmm_constraint_detach_sigma", True)
    ginc_params.setdefault("hmm_constraint_detach_rate", True)

    # I1 / C5.4: ρ_W = ReLU(H_W − δ_W). Mode-I defaults hinge on.
    # Env GINC_HMM_CONSTRAINT_HINGE wins; curriculum dual may force False later.
    _hinge_env = os.environ.get("GINC_HMM_CONSTRAINT_HINGE")
    if _hinge_env is not None and str(_hinge_env).strip() != "":
        ginc_params["hmm_constraint_hinge"] = _as_bool_flag(_hinge_env, True)
    elif _as_bool_flag(ginc_params.get("mode_i_enabled"), False):
        ginc_params["hmm_constraint_hinge"] = True
    else:
        ginc_params.setdefault("hmm_constraint_hinge", False)

    # Ablation / Mode-I: GINC_HMM_CONSTRAINT_ENABLED wins when set (bool, not
    # Python truthiness of the string "0"). Unset → leave for setdefault True.
    _c_en = os.environ.get("GINC_HMM_CONSTRAINT_ENABLED")
    if _c_en is not None and str(_c_en).strip() != "":
        ginc_params["hmm_constraint_enabled"] = _as_bool_flag(_c_en, True)
    elif "hmm_constraint_enabled" in ginc_params:
        ginc_params["hmm_constraint_enabled"] = _as_bool_flag(
            ginc_params.get("hmm_constraint_enabled"), True
        )

    # I5: genetic-window H_W residual (Ideal / env on; legacy keeps H_j).
    resolve_hmm_constraint_use_Hw(ginc_params)

    # I9: train_sharpen ↔ donor_sharpen; decode_mode ↔ ls/mlm decode.
    if not ginc_params.get("train_sharpen"):
        ginc_params["train_sharpen"] = str(
            ginc_params.get("donor_sharpen")
            or os.environ.get("GINC_DONOR_SHARPEN")
            or "soft"
        )
    if not ginc_params.get("decode_mode"):
        ginc_params["decode_mode"] = str(
            ginc_params.get("ls_decode_mode")
            or ginc_params.get("mlm_decode_mode")
            or os.environ.get("GINC_LS_DECODE_MODE")
            or "soft"
        )
    # Mirror train_sharpen into donor_sharpen when unset (legacy callers).
    if not ginc_params.get("donor_sharpen"):
        ginc_params["donor_sharpen"] = str(ginc_params["train_sharpen"])
    return ginc_params


def resolve_hmm_constraint_use_Hw(ginc_params=None):
    """I5: whether train constraint residual uses Catalog H_W (vs legacy H_j).

    True when ``hmm_constraint_use_Hw`` / ``GINC_HMM_CONSTRAINT_USE_HW`` is set,
    or Ideal (``ideal_impute`` / ``GINC_IDEAL_IMPUTE``). Else False (legacy H_j).
    Mutates ginc_params when provided; returns bool.
    """
    gp = ginc_params if ginc_params is not None else {}
    raw = gp.get("hmm_constraint_use_Hw", None)
    if raw is None or raw == "":
        env_raw = os.environ.get("GINC_HMM_CONSTRAINT_USE_HW")
        if env_raw is not None and env_raw != "":
            use_hw = _as_bool_flag(env_raw, True)
        else:
            ideal = _as_bool_flag(gp.get("ideal_impute"), False) or _as_bool_flag(
                os.environ.get("GINC_IDEAL_IMPUTE"), False
            )
            use_hw = bool(ideal)
    else:
        use_hw = _as_bool_flag(raw, False)
    if ginc_params is not None:
        ginc_params["hmm_constraint_use_Hw"] = bool(use_hw)
    return bool(use_hw)


def mode_i_l_i1_weight_keys(ginc_params=None):
    """Named L_I1 weight keys (I1). Values come from ginc_params / env only."""
    gp = ginc_params or {}
    return {
        "alpha_val": "chip_val_bce_weight",
        "alpha_tr": "chip_train_bce_weight",
        "lambda_nll": "hmm_nll_lambda",
        "lambda_mlm": "ls_mlm_emit_scale",
        "copy_scale": "refine_copy_scale",
        "mlm_target_kind": "mlm_target_kind",
        "mode_i_enabled": "mode_i_enabled",
    }


def resolve_mlm_target_kind(ginc_params):
    """I1-T: return named MLM targets kind; Mode-I restricts to chip_only/teacher."""
    apply_mode_i_train_loss_defaults(ginc_params)
    kind = str(ginc_params.get("mlm_target_kind", MLM_TARGET_KIND_CHIP_ONLY)).lower()
    if _as_bool_flag(ginc_params.get("mode_i_enabled"), True):
        if kind not in MODE_I_MLM_TARGET_KINDS:
            kind = MLM_TARGET_KIND_CHIP_ONLY
            ginc_params["mlm_target_kind"] = kind
            ginc_params["mlm_b1_chip_only_target"] = True
    return kind


def log_train_decode_mode_pair(ginc_params, prefix="I9"):
    """I9-OA: log (train_sharpen, decode_mode) when Ideal train runs."""
    apply_mode_i_train_loss_defaults(ginc_params)
    train_sharpen = str(ginc_params.get("train_sharpen") or "soft")
    decode_mode = str(ginc_params.get("decode_mode") or "soft")
    print(
        f"{prefix}: (train_sharpen={train_sharpen}, decode_mode={decode_mode}) "
        f"[Ideal default (soft, ls_gamma soft)]"
    )
    return train_sharpen, decode_mode


class GINCModel:
    def __init__(
        self,
        data_x,
        ginc_params,
        system_params,
        genetic_map,
        reference_data=None,
        chip_data=None,
        impute_confidence=None,
        device='cuda:0',
        clusters=256,
        mode='refine',
    ):
        self.mode = mode
        self.data_x = data_x.T # Samples x SNPs (after imputing)
        self.chip_data = chip_data.T if chip_data is not None else None # Samples x SNPs (original sparse Chip)
        self.use_chip = self.chip_data is not None
        self.reference_data = reference_data
        self.ginc_params = ginc_params
        # Mode-I / I1-T / I3-OA / I9 named keys (config/env only; no prompt hard-codes).
        apply_mode_i_train_loss_defaults(self.ginc_params)
        self.ginc_params.setdefault('hap_qc_use_af_prior', True)
        self.ginc_params.setdefault('hap_qc_af_prior_only', False)
        self.ginc_params.setdefault('hap_qc_af_prior_min_ref_alt', 0.0)
        # hap_qc_mask_mode / theory_beta / copy_* / refine_export_* :
        # defaults after setdefault_mlm_params (env apply first). Explicit env
        # always stamps (including numeric 0) via apply_mlm_env_to_params.
        self.ginc_params.setdefault('hmm_constraint_enabled', True)
        # Copying-constraint formulation. Each flag isolates one property.
        # True  -> forward-backward gamma = p(s_j | y_1:D); uses CUDA beta_forward
        #         when the hmm_cuda extension is rebuilt, else Python O(K) loop.
        # False -> forward-only lambda = p(s_j | y_<=j); no beta sweep (faster).
        self.ginc_params.setdefault('hmm_use_smoothed_posterior', True)
        # Remaining flags: detach sigma/r from the constraint, entropy floor from
        # duplicated panel states, and hinge on positive violations only.
        self.ginc_params.setdefault('hmm_constraint_detach_sigma', True)
        self.ginc_params.setdefault('hmm_constraint_detach_rate', True)
        # delta_j = sum_k lambda_k log|g_k| when True (see hmm_delta_entropy_floor.md).
        self.ginc_params.setdefault('hmm_entropy_floor_enabled', True)
        # False: classic durable dual, β*(H-δ) without ReLU/mask in G_loss.
        # True: one-sided ReLU violation, masked and weight-normalized.
        self.ginc_params.setdefault('hmm_constraint_hinge', False)
        # Optional constant slack per locus on top of duplicate floor (default 0).
        self.ginc_params.setdefault('hmm_delta_min', 0.0)
        # Kept for API compatibility; prefer curriculum_*_frac schedules.
        self.ginc_params.setdefault('hmm_nll_warmup_epochs', 0)
        # BCE weight vs iteration: hold 1.0 through warmup, then decay to floor.
        # Cosine is preferred (smooth handoff to Adv + HMM copying); linear optional.
        self.ginc_params.setdefault('bce_decay_enabled', True)
        self.ginc_params.setdefault('bce_decay_schedule', 'cosine')
        self.ginc_params.setdefault('bce_decay_min', 0.2)
        self.ginc_params.setdefault('bce_decay_warmup_frac', 0.1)
        # Donor curriculum (docs/refine_donor_curriculum_design.md).
        self.ginc_params.setdefault('curriculum_enabled', True)
        self.ginc_params.setdefault('curriculum_phase_a_frac', 0.10)
        self.ginc_params.setdefault('curriculum_phase_b_frac', 0.85)
        self.ginc_params.setdefault('nll_balance_mode', 'fixed')
        self.ginc_params.setdefault('nll_energy_rho_a', 0.10)
        self.ginc_params.setdefault('nll_energy_calibrate_frac', 0.02)
        self.ginc_params.setdefault('hmm_nll_lambda_min_frac', 0.05)
        # Classic dual λ_copy: 0 through phase A, cosine ramp [start,end] → plateau.
        self.ginc_params.setdefault('refine_copy_start_frac', 0.2)
        self.ginc_params.setdefault('refine_copy_end_frac', 0.85)
        self.ginc_params.setdefault('gamma_decode_eta_phase_a', 0.35)
        self.ginc_params.setdefault('gamma_decode_eta_phase_c', 0.85)
        self.ginc_params.setdefault('curriculum_entropy_ok_frac', 0.70)
        self.ginc_params.setdefault('curriculum_entropy_fail_frac', 0.90)
        # "dual" = schedule λ_copy + classic β(H-δ); not ReLU hinge.
        self.ginc_params.setdefault('curriculum_sharpen_mode', 'dual')
        # GAN-refine PR1: locus Transformer + donor soft-copy.
        self.ginc_params.setdefault('generator_kind', 'copying_refine')
        self.ginc_params.setdefault('copying_d_model', 128)
        self.ginc_params.setdefault('copying_nhead', 4)
        self.ginc_params.setdefault('copying_num_layers', 2)
        self.ginc_params.setdefault('copying_dim_ff', 256)
        self.ginc_params.setdefault('copying_dropout', 0.1)
        self.ginc_params.setdefault('copying_tau', 1.0)
        self.ginc_params.setdefault('copying_residual_scale', 0.1)
        self.ginc_params.setdefault('copying_attn_window', 128)
        self.ginc_params.setdefault('refine_adv_scale', 1.0)
        # Plateau λ_copy* for classic dual (0 disables copy term under curriculum).
        self.ginc_params.setdefault('refine_copy_scale', 0.5)
        # PR2: attention emission → HMM NLL + γ-decode mix on qc.
        self.ginc_params.setdefault('hmm_emission_source', 'attention')
        # Temporary: NLL off — sharpen donors via λ_copy / dual only.
        self.ginc_params.setdefault('hmm_nll_lambda', 1.0)
        self.ginc_params.setdefault('gamma_decode_eta', 0.85)
        self.ginc_params.setdefault('gamma_decode_eta_other', 0.0)
        self.ginc_params.setdefault('attention_emission_mode', 'pi')
        # Discriminator allele support: Bernoulli/threshold STE on Adv/D only.
        # Soft p remains for BCE, default HMM constraint, eval, and final decode.
        # True -> missing alleles fed to D/Adv are binary {0,1} via STE.
        self.ginc_params.setdefault('disc_allele_ste_enabled', False)
        self.ginc_params.setdefault('disc_allele_ste_mode', 'bernoulli')
        self.ginc_params.setdefault('disc_allele_ste_eps', 1e-6)
        self.ginc_params.setdefault('disc_allele_ste_threshold', 0.5)
        self.ginc_params.setdefault('disc_allele_ste_start_epoch', 0)
        self.ginc_params.setdefault('hmm_constraint_use_ste_allele', False)
        # Slack above the floor: H(pi_j), the uncertainty one recombination step
        # injects. Only meaningful on top of the floor, never as the whole target.
        self.ginc_params.setdefault('hmm_delta_slack_from_map', False)
        # Sigma training: floor + slower LR so the entropy constraint cannot
        # collapse emission width and NaN the generator (BCE then asserts).
        self.ginc_params.setdefault('hmm_sigma_min', 0.05)
        self.ginc_params.setdefault('hmm_sigma_lr_scale', 0.1)
        # Generator input at hidden/masked positions. "af" prevents leaking the
        # sample's imputed allele while keeping a locus-specific population prior.
        self.ginc_params.setdefault('generator_mask_fill_source', 'af')
        self.ginc_params.setdefault('generator_mask_fill_value', 0.5)
        # MLM Job A1 params / env (inactive unless mlm_phase=pretrain).
        setdefault_mlm_params(self.ginc_params)
        # After env stamp: only fill hap/refine QC keys still unset.
        self.ginc_params.setdefault('hap_qc_use_tool_confidence', True)
        self.ginc_params.setdefault('hap_qc_tool_confidence_only', False)
        self.ginc_params.setdefault('hap_qc_random_unmask_to_target', False)
        self.ginc_params.setdefault('hap_qc_mask_mode', 'legacy')
        self.ginc_params.setdefault('hap_qc_theory_beta', 0.10)
        self.ginc_params.setdefault('hap_qc_copy_lambda', 1.0)
        self.ginc_params.setdefault('hap_qc_copy_mode', 'hard')
        self.ginc_params.setdefault('hap_qc_theory_per_haplotype', True)
        self.ginc_params.setdefault('hap_qc_theory_score_floor', 0.0)
        self.ginc_params.setdefault('hap_qc_theory_force_fill', False)
        self.ginc_params.setdefault('refine_export_mode', 'replace')
        self.ginc_params.setdefault('refine_export_blend', 1.0)
        self.ginc_params.setdefault('refine_export_maf_max', 0.0)
        self.impute_confidence = impute_confidence
        self.system_params = system_params
        if genetic_map is not None:
            self.genetic_map = genetic_map
        self.ref_data = reference_data.T if reference_data is not None else None
        self.device = torch.device(device) if isinstance(device, str) else device
        self.clusters = clusters
    
        # if reference_data is not None:
        #    self.cross_attn = CrossAttention(self.ref_data.shape[1], self.data_x.shape[1], device=self.device).to(
        #        self.device)

    def _build_hmm_observation(self, hy_imputed, x_true, m_chip, use_chip_obs=True):
        """Fixed HMM observations for map step: chip truth where available, else detached imputation."""
        hy = hy_imputed.detach()
        if use_chip_obs and self.mode == 'refine' and m_chip is not None:
            hy = torch.where(m_chip > 0.5, x_true, hy)
        return hy

    def _tool_suspicion_tensor(self, num_haplotypes, num_features):
        """Optional (N, D) tool suspicion on device; rows/cols match norm_data_x."""
        if self.impute_confidence is None:
            return None
        conf = np.asarray(self.impute_confidence, dtype=np.float32)
        if conf.ndim == 1:
            conf = conf[:, None]
        if conf.shape[0] == num_features and conf.shape[1] == num_haplotypes:
            conf = conf.T
        elif conf.shape[0] != num_haplotypes or conf.shape[1] != num_features:
            raise ValueError(
                f"impute_confidence shape {conf.shape} does not match "
                f"(n_hap={num_haplotypes}, n_loci={num_features})"
            )
        return torch.tensor(conf, dtype=torch.float32, device=self.device)

    def impute(self):
        # ========================
        # 1. Load parameters
        # ========================
        # Only override threads if explicitly requested in system_params and > 0
        num_cpus_override = self.system_params.get('num_cpus', 0)
        if num_cpus_override > 0:
            torch.set_num_threads(num_cpus_override)
        blocks = self.ginc_params['ld_blocks'] 

        self.ginc_params.setdefault('early_stopping_enabled', False)
        self.ginc_params.setdefault('early_stopping_metric', 'chip_val_r2')
        self.ginc_params.setdefault('early_stopping_min_frac', 0.10)
        self.ginc_params.setdefault('chip_val_frac', 0.20)
        self.ginc_params.setdefault('chip_val_split_seed', 0)
        early_stopping_enabled = bool(self.ginc_params['early_stopping_enabled'])
        early_stopping_metric = str(
            self.ginc_params['early_stopping_metric']
        ).lower()
        early_stop_mode = (
            'max' if early_stopping_metric in ('chip_val_r2', 'r2') else 'min'
        )

        # ========================
        # 2. Load data
        # ========================
        num_haplotypes, num_features = self.data_x.shape
        data_mask = (1 - np.isnan(self.data_x)).astype(np.float32)
        data_mask = torch.tensor(data_mask, dtype=torch.float32, device=self.device)
        
        # Identify Chip mask (the 3-5% "Gold Standard" measured SNPs)
        if self.use_chip:
            # Handle only standalone missing markers as missing. Values such as
            # "0*" or legacy "0?" are allele calls with marker suffixes.
            chip_str = self.chip_data.astype(str)
            chip_observed = (chip_str != '?') & (chip_str != '*')
            M_chip = chip_observed.astype(np.float32)
            M_chip = torch.tensor(M_chip, dtype=torch.float32, device=self.device)
            # Chip regions = Regions marked observed in input but MISSING in Chip
            M_imputed = data_mask - M_chip 
            M_imputed = torch.clamp(M_imputed, 0.0, 1.0)
            print(f"Chip Anchor: {torch.sum(M_chip).item()} SNPs. Imputed regions: {torch.sum(M_imputed).item()} SNPs.")
        else:
            # No Chip data: ALL observed positions are from imputation tool
            M_chip = torch.zeros_like(data_mask)
            M_imputed = data_mask

        num_ones = torch.sum(data_mask).item()
        num_zeros = (data_mask.numel() - num_ones)

        print(f"Missing rate: {num_zeros / (num_ones + num_zeros)} for the chunk")

        ref = np.nan_to_num(self.ref_data, 0)
        norm_ref_data_x = torch.tensor(ref, dtype=torch.float32, device=self.device)
        norm_data_x = torch.tensor(self.data_x, dtype=torch.float32, device=self.device)

        # ----- Job A1: MLM pretrain on reference only (skip GAN/HMM refine) -----
        if is_mlm_pretrain_enabled(self.ginc_params):
            if self.ref_data is None:
                raise RuntimeError(
                    "mlm_phase=pretrain requires a reference panel"
                )
            kind = str(self.ginc_params["generator_kind"]).lower()
            if kind not in ("locus_mlm", "mlm", ""):
                print(
                    f"NOTE: mlm_phase=pretrain with generator_kind={kind!r}; "
                    "running LocusAlleleMLM anyway."
                )
            self.ginc_params["generator_kind"] = "locus_mlm"
            ld_start = resolve_cache_ld_start(self.ginc_params)
            if self.ginc_params.get("mlm_ckpt_dir") in (None, ""):
                self.ginc_params["mlm_ckpt_dir"] = CHECKPOINT_DIR
            run_mlm_pretrain(
                norm_ref_data_x,
                self.ginc_params,
                self.device,
                ld_start=ld_start,
            )
            print(
                "MLM pretrain done: returning target haplotypes unchanged "
                "(no refine / no donor sharpen)."
            )
            out = np.round(np.nan_to_num(self.data_x.T, 0))
            out = np.clip(out, 0.0, 1.0)
            qc = np.zeros_like(out, dtype=np.float32)
            return out, qc
        
        # Use Chip data to fix the ground truth values in norm_data_x if available
        if self.chip_data is not None:
            chip_missing = (chip_str == '?') | (chip_str == '*')
            chip_clean = np.char.replace(np.char.replace(chip_str, '*', ''), '?', '')
            chip_float = np.where(chip_missing, 0.0, chip_clean).astype(np.float32)
            chip_torch = torch.tensor(chip_float, dtype=torch.float32, device=self.device)
            norm_data_x = torch.where(M_chip == 1, chip_torch, norm_data_x)

        norm_data_x = torch.where(torch.isnan(norm_data_x), 0.0, norm_data_x)

        # Early-stop holdout: fixed chip_val split (eval-only; train masks unchanged).
        M_chip_val = torch.zeros_like(M_chip)
        M_chip_train = M_chip.clone()
        if self.use_chip and float(M_chip.sum().item()) > 0:
            tr_np, va_np = fixed_chip_train_val_split(
                M_chip.detach().cpu().numpy(),
                float(self.ginc_params['chip_val_frac']),
                int(self.ginc_params['chip_val_split_seed']),
            )
            M_chip_train = torch.tensor(tr_np, device=self.device, dtype=torch.float32)
            M_chip_val = torch.tensor(va_np, device=self.device, dtype=torch.float32)
            print(
                "Early-stop chip split: "
                f"train={int(M_chip_train.sum().item())} "
                f"val={int(M_chip_val.sum().item())} "
                f"metric={early_stopping_metric} "
                f"enabled={early_stopping_enabled}"
            )
        elif early_stopping_enabled:
            print(
                "Early-stop: no chip alleles — fallback metric=supervise_mse (min)."
            )
            early_stopping_metric = 'supervise_mse'
            early_stop_mode = 'min'
        # Calculate allele frequencies from target panel.
        AF = compute_empirical_AF(norm_data_x)  # (num_features,)

        generator_mask_fill_source = str(
            self.ginc_params.get('generator_mask_fill_source', 'af')
        ).lower()
        if generator_mask_fill_source == 'af':
            generator_fill_prior = AF.detach().view(1, -1)
        elif generator_mask_fill_source in {'constant', 'value'}:
            generator_fill_prior = torch.full(
                (1, num_features),
                float(self.ginc_params['generator_mask_fill_value']),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            raise ValueError(
                "generator_mask_fill_source must be 'af', 'constant', or 'value'"
            )
        print(
            "Generator masked input fill: "
            f"source={generator_mask_fill_source}, "
            f"mean={generator_fill_prior.mean().item():.4f}."
        )

        def generator_context_input(x, context_mask):
            """Hide non-context alleles before the generator sees x.

            context_mask uses the GAIN convention already used by M_batch:
            1 = visible/context, 0 = hidden/generated.
            """
            fill = generator_fill_prior.to(dtype=x.dtype, device=x.device)
            return x * context_mask + fill * (1.0 - context_mask)

        # ============================================================
        # 3. Calculate similar and representative reference haplotypes
        # ============================================================
        gm = np.diff(self.genetic_map)
        gm = torch.tensor(gm, dtype=torch.float32, device=self.device)

        # Get similar reference (Personalized for each target)
        # Store on CPU to save GPU VRAM for the training loop
        # ----- Job B1: MLM fine-tune (chip_train PBWT + STE hard + gate) -----
        if is_mlm_finetune_enabled(self.ginc_params):
            if self.ref_data is None:
                raise RuntimeError("mlm_phase=finetune requires a reference panel")
            if float(M_chip.sum().item()) <= 0:
                raise RuntimeError(
                    "mlm_phase=finetune requires chip data in this block"
                )
            self.ginc_params["generator_kind"] = "locus_mlm"
            ld_start = resolve_cache_ld_start(self.ginc_params)
            if self.ginc_params.get("mlm_ckpt_dir") in (None, ""):
                self.ginc_params["mlm_ckpt_dir"] = CHECKPOINT_DIR
            tr_np, va_np = fixed_chip_train_val_split(
                M_chip.detach().cpu().numpy(),
                float(self.ginc_params.get("chip_val_frac", 0.20)),
                int(self.ginc_params.get("chip_val_split_seed", 0)),
            )
            M_train = torch.tensor(tr_np, device=self.device, dtype=torch.float32)
            M_val = torch.tensor(va_np, device=self.device, dtype=torch.float32)
            af_prior = compute_empirical_AF(norm_ref_data_x)
            # I1-T: named MLM targets; Mode-I → chip_only / named_teacher only.
            apply_mode_i_train_loss_defaults(self.ginc_params)
            mlm_kind = resolve_mlm_target_kind(self.ginc_params)
            chip_only = mlm_kind == MLM_TARGET_KIND_CHIP_ONLY or bool(
                self.ginc_params.get("mlm_b1_chip_only_target", False)
            )
            if _as_bool_flag(self.ginc_params.get("mode_i_enabled"), False):
                # I1: no Beagle/tool alleles in Mode-I context.
                if mlm_kind not in MODE_I_MLM_TARGET_KINDS:
                    mlm_kind = MLM_TARGET_KIND_CHIP_ONLY
                chip_only = True
                self.ginc_params["mlm_b1_chip_only_target"] = True
                self.ginc_params["mlm_target_kind"] = mlm_kind
            export_qc = None
            M_context = None
            # I9: Ideal/STE train logs (train_sharpen, decode_mode).
            log_train_decode_mode_pair(self.ginc_params, prefix="I9 Ideal/STE train")
            print(
                f"I1-T mlm_target_kind={mlm_kind} "
                f"mode_i={bool(self.ginc_params.get('mode_i_enabled'))} "
                f"(L_MLM → s_θ/emission only; weights from ginc_params/env)"
            )
            if chip_only or mlm_kind == MLM_TARGET_KIND_NAMED_TEACHER:
                mlm_target = build_mlm_b1_chip_only_target(norm_data_x, M_chip)
                print(
                    f"MLM B1: I1-T target={mlm_kind} "
                    "(Mode-I labels; gaps NaN; no Beagle/imputed template alleles)."
                )
            else:
                if str(self.mode).lower() != "refine":
                    print(
                        "WARNING: MLM B1 imputed+qc path expects -mode refine "
                        f"(got mode={self.mode!r}); using input hap as-is."
                    )
                mlm_target = torch.nan_to_num(norm_data_x, nan=0.0)
                print(
                    "MLM B1: imputed-hap target + select_hap_qc_mask "
                    "(refine-style; Mode-I off; chip_train + reliable imputed)."
                )
            # chip_val is the early-stopping set: it never enters the PBWT
            # query or the LS decode, with or without the network.
            pbwt_vis = M_train
            print(
                "R_sml PBWT: chip_val holdout excluded from PBWT query "
                "(chip_train only; holdout-safe gate)."
            )
            pbwt_query = build_pbwt_query_chip_train(
                mlm_target, pbwt_vis, af_prior
            )
            chunk_start = int(self.ginc_params.get("ld_block", (0, 0))[0])
            local_blocks = local_ld_blocks_for_chunk(
                blocks, chunk_start, int(norm_data_x.shape[1])
            )
            print(
                f"R_sml PBWT: local_ld_blocks={len(local_blocks)} "
                f"(chunk_start={chunk_start}, n_loci={norm_data_x.shape[1]})"
            )
            pbwt_bs = max(1, int(self.ginc_params.get("batch_size", 100)))
            _cf = is_chip_first_ls(self.ginc_params)
            print(
                f"R_sml PBWT: target_batch_size={pbwt_bs} "
                f"T={int(pbwt_query.shape[0])} H={int(norm_ref_data_x.shape[0])} "
                f"L={int(norm_ref_data_x.shape[1])} "
                + (
                    "(chip-first: no MLM train; next logs are PBWT batches)"
                    if _cf
                    else "(B1 train path; PBWT then MLM finetune / Prefer-DS)"
                ),
                flush=True,
            )
            self.ginc_params.setdefault("pbwt_rare_reward_weight", None)
            self.ginc_params.setdefault("pbwt_rare_reward_clip", None)
            self.ginc_params.setdefault("pbwt_rare_temperature", None)
            # ΔcM for Ideal-Impute LS FB decode (mlm_donor_eval_mode=ls_gamma).
            self.ginc_params["mlm_ls_recomb_rate"] = gm.detach().cpu()
            # Full-panel MAF for rare_map / rare-gap emit (not TopK-biased).
            ref_af = norm_ref_data_x.detach().float().mean(dim=0).cpu()
            self.ginc_params["panel_site_af"] = ref_af
            self.ginc_params["panel_site_maf"] = torch.minimum(ref_af, 1.0 - ref_af)
            # Keep panel on CPU for rare uncovered fill (Ideal-Impute).
            # Cap via GINC_PANEL_REF_MAX_MB; prefer rare carriers when subsampling.
            _pref = norm_ref_data_x.detach().float()
            _max_mb = float(
                os.environ.get("GINC_PANEL_REF_MAX_MB")
                or self.ginc_params.get("panel_ref_max_mb")
                or 4096
            )
            _maf_max = float(
                self.ginc_params.get("ls_rare_map_maf_max")
                or os.environ.get("GINC_LS_RARE_MAP_MAF_MAX")
                or 0.01
            )
            try:
                from pbwt_cover import panel_ref_for_uncov

                _kept = panel_ref_for_uncov(_pref, _max_mb, maf_max=_maf_max)
            except Exception as _pref_exc:
                print(f"WARNING: panel_ref_for_uncov failed: {_pref_exc}")
                _kept = None
            if _kept is not None:
                self.ginc_params["panel_ref_haps"] = _kept.detach().cpu().contiguous()
                print(
                    f"panel_ref_haps ready: H={int(_kept.shape[0])} "
                    f"D={int(_kept.shape[1])} budget_mb={_max_mb:.0f} (cpu)"
                )
            else:
                self.ginc_params.pop("panel_ref_haps", None)
                print(
                    "WARNING: panel_ref_haps unset — rare uncov fill disabled "
                    f"(raise GINC_PANEL_REF_MAX_MB; tried {_max_mb:.0f}MB)"
                )
            # Chip mask for IBD-aware rare-carrier inject into TopK.
            self.ginc_params["pbwt_inject_chip_mask"] = M_chip.detach().float()
            k_pbwt = resolve_k_per_block(self.clusters, self.ginc_params)
            if k_pbwt != int(self.clusters):
                print(
                    f"R_sml PBWT: K={k_pbwt} "
                    f"(clusters={self.clusters}; cover/k_max policy)"
                )
            ld_start_cache = resolve_cache_ld_start(self.ginc_params)
            R_sml = try_load_pbwt_rsml(
                self.ginc_params,
                ld_start=ld_start_cache,
                expect_n=int(pbwt_query.shape[0]),
                expect_d=int(norm_ref_data_x.shape[1]),
                expect_k=int(k_pbwt),
            )
            _pbwt_from_cache = R_sml is not None
            if not _pbwt_from_cache:
                # None → pbwt.py reads GINC_PBWT_RARE_* env (Ideal-Impute rare cover).
                R_sml = get_representative_haps(
                    norm_ref_data_x,
                    pbwt_query,
                    local_blocks,
                    K_per_block=k_pbwt,
                    target_batch_size=pbwt_bs,
                    rare_reward_weight=self.ginc_params.get("pbwt_rare_reward_weight"),
                    rare_reward_clip=self.ginc_params.get("pbwt_rare_reward_clip"),
                    rare_temperature=self.ginc_params.get("pbwt_rare_temperature"),
                    ginc_params=self.ginc_params,
                ).float()
                if R_sml.is_cuda:
                    R_sml = R_sml.cpu()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                print(
                    f"=== PHASE PBWT done: R_sml on CPU {tuple(R_sml.shape)} "
                    f"(NOT MLM train; next=rare cover then Prefer-DS LS FB) ===",
                    flush=True,
                )
                # Ideal-Impute: empirical rare-ALT cover (theory §11.2) for Job C triage.
                # Optional multi-step K bump when p_hat < pi_star (Alliance rare gap).
                try:
                    from pbwt_cover import (
                        cover_auto_bump_enabled,
                        cover_auto_bump_max,
                        estimate_p_cover,
                        next_k_on_cover_miss,
                        parse_k_grid,
                        resolve_cover_params,
                    )

                    _ref = self.ginc_params.get("panel_ref_haps")
                    if _ref is None:
                        print(
                            "WARNING: rare cover audit skipped "
                            "(no panel_ref_haps; uncov/cover triage offline)"
                        )
                    elif R_sml.dim() == 3:
                        _caps = resolve_cover_params(self.ginc_params)
                        _ref_f = _ref.to(dtype=torch.float32)
                        _p = estimate_p_cover(R_sml, _ref_f, _caps["maf_max"])
                        _k_now = int(R_sml.shape[1])
                        print(
                            f"R_sml rare cover p_hat={_p:.4f} "
                            f"maf_max={_caps['maf_max']} "
                            f"K={_k_now} H={int(_ref.shape[0])} "
                            f"D={int(_ref.shape[1])}"
                        )
                        _pi = _caps.get("pi_star")
                        if _pi is not None:
                            _ok = float(_p) >= float(_pi)
                            # Do not print GO/NO-GO for rare cover (p_hat line above).
                            if (not _ok) and cover_auto_bump_enabled(self.ginc_params):
                                _grid = parse_k_grid(self.ginc_params)
                                _max_steps = cover_auto_bump_max(self.ginc_params)
                                _p0, _k0 = float(_p), int(_k_now)
                                _bumped = 0
                                for _step in range(_max_steps):
                                    if float(_p) >= float(_pi):
                                        break
                                    _k_next = next_k_on_cover_miss(
                                        _k_now,
                                        _p,
                                        _pi,
                                        k_grid=_grid,
                                        k_max=_caps.get("k_max"),
                                    )
                                    if _k_next is None or int(_k_next) <= _k_now:
                                        print(
                                            "R_sml rare cover AUTO_BUMP: no larger K "
                                            "(check GINC_PBWT_K_GRID / GINC_PBWT_K_MAX)"
                                        )
                                        break
                                    print(
                                        f"R_sml rare cover AUTO_BUMP: "
                                        f"K={_k_now}->{int(_k_next)} "
                                        f"(step {_step + 1}/{_max_steps}; "
                                        f"GINC_PBWT_COVER_AUTO_BUMP)"
                                    )
                                    self.ginc_params["pbwt_k_chosen"] = int(_k_next)
                                    k_pbwt = int(_k_next)
                                    R_sml = get_representative_haps(
                                        norm_ref_data_x,
                                        pbwt_query,
                                        local_blocks,
                                        K_per_block=k_pbwt,
                                        target_batch_size=pbwt_bs,
                                        rare_reward_weight=self.ginc_params.get(
                                            "pbwt_rare_reward_weight"
                                        ),
                                        rare_reward_clip=self.ginc_params.get(
                                            "pbwt_rare_reward_clip"
                                        ),
                                        rare_temperature=self.ginc_params.get(
                                            "pbwt_rare_temperature"
                                        ),
                                        ginc_params=self.ginc_params,
                                    ).float()
                                    if R_sml.is_cuda:
                                        R_sml = R_sml.cpu()
                                    if self.device.type == "cuda":
                                        torch.cuda.empty_cache()
                                    _k_now = int(R_sml.shape[1])
                                    _p = estimate_p_cover(
                                        R_sml, _ref_f, _caps["maf_max"]
                                    )
                                    _bumped += 1
                                    print(
                                        f"R_sml rare cover after bump "
                                        f"p_hat={_p:.4f} K={_k_now} "
                                        f"(was {_p0:.4f}@{_k0})"
                                    )
                                if _bumped:
                                    print(
                                        f"R_sml rare cover after bumps={_bumped} "
                                        f"p_hat={_p:.4f} K={_k_now} "
                                        f"pi_star={float(_pi):.4f}"
                                    )
                except Exception as _cover_exc:
                    print(f"WARNING: rare cover audit skipped: {_cover_exc}")
                save_pbwt_rsml(R_sml, self.ginc_params, ld_start=ld_start_cache)
            else:
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                print(
                    f"=== PHASE PBWT cache: R_sml on CPU {tuple(R_sml.shape)} "
                    f"ld_start={ld_start_cache} (skip get_representative_haps) ===",
                    flush=True,
                )
            if not chip_only:
                tool_suspicion = self._tool_suspicion_tensor(
                    int(norm_data_x.shape[0]), int(norm_data_x.shape[1])
                )
                qc_mask, percent_reliable, qc_preset_name, qc_kwargs = select_hap_qc_mask(
                    mlm_target,
                    R_sml,
                    AF,
                    M_imputed,
                    M_chip,
                    self.ginc_params,
                    self.device,
                    tool_suspicion=tool_suspicion,
                )
                print(
                    f"MLM B1 qc QC preset={qc_preset_name} "
                    f"{percent_reliable:.2f}% reliable; "
                    f"qc_cells={int((qc_mask > 0.5).sum().item())}"
                )
                M_context = build_mlm_b1_refine_context(
                    M_train, M_val, M_imputed, qc_mask
                )
                export_qc = qc_mask
            _ls_cached = try_load_ls_hap_ginc(
                self.ginc_params,
                ld_start=ld_start,
                expect_n=int(mlm_target.shape[0]),
                expect_d=int(mlm_target.shape[1]),
            )
            if _ls_cached is not None:
                decoded, decode_chosen = _ls_cached
                ft = {
                    "decoded": decoded,
                    "decode_chosen": decode_chosen,
                    "mlm_ft_ckpt": "ls_hap_cache",
                    "last_loss": None,
                }
                print(
                    f"=== PHASE LS hap cache: skip B1 train + Prefer-DS LS "
                    f"ld_start={ld_start} ===",
                    flush=True,
                )
            else:
                ft = run_mlm_finetune(
                    mlm_target,
                    M_chip,
                    R_sml,
                    self.ginc_params,
                    self.device,
                    ld_start=ld_start,
                    M_train=M_train,
                    M_val=M_val,
                    M_context=M_context,
                )
                decoded = ft["decoded"]
                save_ls_hap_ginc(
                    decoded,
                    self.ginc_params,
                    ld_start=ld_start,
                    decode_chosen=str(ft.get("decode_chosen") or "ls_gamma"),
                )
            decoded = ft["decoded"]
            # Chip alleles from measured data; model GT on all non-chip loci.
            # Do not rint here: main.py writes FORMAT/DS from this matrix
            # (γ MMSE) and rints only the GT hap.
            # ls_gamma returns CPU decoded (VRAM safety); align devices for where().
            if decoded.device != norm_data_x.device:
                decoded = decoded.to(device=norm_data_x.device, dtype=norm_data_x.dtype)
            elif decoded.dtype != norm_data_x.dtype:
                decoded = decoded.to(dtype=norm_data_x.dtype)
            # Option-1 Ideal: keep Mode-I chip_only train; at export only, blend
            # Prefer-DS onto Beagle/tool template via refine qc_mask (env).
            if resolve_ideal_refine_qc_export(self.ginc_params):
                tool_suspicion = self._tool_suspicion_tensor(
                    int(norm_data_x.shape[0]), int(norm_data_x.shape[1])
                )
                out_haps, export_qc, _qc_meta = assemble_ideal_refine_qc_export(
                    tool_alleles=norm_data_x,
                    decoded=decoded,
                    M_chip=M_chip,
                    M_imputed=M_imputed,
                    R_sml=R_sml,
                    AF=AF,
                    ginc_params=self.ginc_params,
                    device=self.device,
                    tool_suspicion=tool_suspicion,
                )
                print(
                    "MLM B1 Ideal refine-qc export: "
                    f"preset={_qc_meta.get('qc_preset')} "
                    f"reliable={_qc_meta.get('percent_reliable', 0):.2f}% "
                    f"qc_cells={_qc_meta.get('qc_cells')} "
                    f"imputed={_qc_meta.get('imputed_cells')} "
                    f"blend={_qc_meta.get('refine_export_blend')} "
                    f"mode={_qc_meta.get('refine_export_mode')} "
                    f"maf_max={_qc_meta.get('refine_export_maf_max', 0)} "
                    "(Beagle/tool outside Q; GINC on Q; chip pinned)"
                )
            else:
                out_haps = assemble_ideal_direct_impute_export(
                    norm_data_x,
                    decoded,
                    M_chip,
                    M_imputed,
                    self.ginc_params,
                )
                if resolve_ideal_direct_impute(self.ginc_params):
                    print(
                        "MLM B1 Ideal direct-impute export: "
                        "GINC on missing genotypes only (no tool softblend)",
                        flush=True,
                    )
            out = b1_export_allele_matrix(out_haps)
            qc = mlm_b1_export_qc_mask(out, M_imputed, M_qc=export_qc)
            decode_chosen = ft.get("decode_chosen", "")
            print(
                "MLM finetune done: "
                f"ld_start={ld_start} decode={decode_chosen or 'n/a'}"
            )
            qc_note = (
                "refine qc_mask (unreliable imputed only; Ideal export blend)"
                if export_qc is not None
                else (
                    "direct impute: missing cells only"
                    if resolve_ideal_direct_impute(self.ginc_params)
                    else "non-chip; always patch model GT into template VCF"
                )
            )
            print(
                f"MLM B1 export qc_mask cells={int(qc.sum())} "
                f"({qc_note})"
            )
            # Free TopK panel before the next LD chunk returns to the
            # scheduler. Block0 R≈(N,384,10k)~35GiB + block1 D=15k~53GiB
            # concurrent peak OOMed Ideal TRAIN 21249173 at --mem=96G.
            del R_sml, ft, decoded, out_haps
            self.ginc_params.pop("panel_ref_haps", None)
            import gc

            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            return out, qc

        # The legacy GAN/HMM refine loop that followed here was removed in the
        # core cleanup; production always runs through run_mlm_phase1.sh.
        raise RuntimeError(
            "GINCModel.impute: GINC_MLM_PHASE must be 'pretrain' or 'finetune' "
            "(launch main.py through run_mlm_phase1.sh)"
        )