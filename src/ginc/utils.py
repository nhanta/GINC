import numpy as np
import pandas as pd
import subprocess
import tempfile
import os
import torch
from typing import Optional, Tuple
import torch.nn.functional as F

def sample_binary(p, rows, cols):
    """Generates binary samples based on probability.

    Args:
        p (float): Probability of 1.
        rows (int): Number of rows.
        cols (int): Number of columns.

    Returns:
        np.ndarray: Binary matrix with entries 1 or 0.
    """
    # np.random.seed(7)
    return (np.random.uniform(0., 1., size=[rows, cols]) < p).astype(int)


def sample_uniform(low, high, rows, cols):
    """Generates samples from a uniform distribution.

    Args:
        low (float): Lower bound.
        high (float): Upper bound.
        rows (int): Number of rows.
        cols (int): Number of columns.

    Returns:
        np.ndarray: Matrix of uniformly distributed samples.
    """
    # np.random.seed(7)
    return np.random.uniform(low, high, size=[rows, cols])

def sample_batch_indices(total_samples, batch_size, exclude=None):
    """Samples random indices for mini-batch selection.

    Args:
        total_samples (int): Total number of samples.
        batch_size (int): Size of the batch.

    Returns:
        idx (np.ndarray): Array of batch indices.
    """

    while True:
        idx = np.random.permutation(total_samples)[:batch_size]
        if exclude is None or not np.array_equal(idx, exclude):
            return idx

def save_large_dataset(data, output_path, chunk_size=1000):
    """Saves large datasets in chunks to prevent memory overflow.

    Args:
        data (np.ndarray or pd.DataFrame): Data to save.
        output_path (str): File path for saving.
        chunk_size (int): Number of rows per chunk.
    """
    with open(output_path, 'w') as f:
        pass

    if isinstance(data, np.ndarray):
        data = pd.DataFrame(data)

    for start in range(0, data.shape[0], chunk_size):
        chunk = data.iloc[start:start + chunk_size]

        with tempfile.NamedTemporaryFile(delete=False, mode='w', suffix='.tmp') as temp_file:
            chunk.to_csv(temp_file.name, header=False, index=False, sep=" ")

        subprocess.run(f"cat {temp_file.name} >> {output_path}", shell=True)
        os.remove(temp_file.name)

def plot_distributions(epoch, real_data, soft_fake_data, hard_fake_data, ginc_function, feature_indices, plot_dir):
    """
            Vẽ biểu đồ phân phối KDE cho dữ liệu thực và giả.

            Args:
                epoch (int): Số epoch hiện tại để đặt tên file.
                real_data (np.ndarray): Dữ liệu thực (X_batch) (NumPy array).
                fake_data (np.ndarray): Dữ liệu giả (X_fake) (NumPy array).
                feature_indices (list): Danh sách các chỉ số feature muốn vẽ.
                plot_dir (str): Thư mục để lưu biểu đồ.
            """

def resolve_ld_block_params(ginc_params=None):
    """Env/CLI knobs for genetic-map LD partitioning (no product hardcodes).

    ``GINC_LD_RECOMB_DIFF_THRESHOLD`` — split when Δ(cM/Mb) exceeds this
    (Ideal default 0.5; legacy main used 10 and almost never split hotspots).
    ``GINC_LD_MIN_BLOCK_SITES`` / ``GINC_LD_MAX_BLOCK_SITES`` — size clamps
    (max keeps Prefer-DS PBWT windows bounded when rate jumps are rare).
    """
    g = ginc_params or {}

    def _num(key, env, default):
        raw = g.get(key)
        if raw is None or raw == "":
            raw = os.environ.get(env, "")
        if raw is None or str(raw).strip() == "":
            return default
        try:
            return type(default)(float(raw)) if isinstance(default, float) else int(float(raw))
        except (TypeError, ValueError):
            return default

    thr = _num("ld_recomb_diff_threshold", "GINC_LD_RECOMB_DIFF_THRESHOLD", 0.5)
    mn = _num("ld_min_block_sites", "GINC_LD_MIN_BLOCK_SITES", 20)
    mx = _num("ld_max_block_sites", "GINC_LD_MAX_BLOCK_SITES", 1000)
    return {
        "threshold": float(thr),
        "min_block_size": max(1, int(mn)),
        "max_block_size": max(int(mn), int(mx)),
    }


class LDRepresentativeSelector:
    """
    Selects representative haplotypes from a reference panel using 
    LD block partitioning and GPU-accelerated KMeans.
    """

    def __init__(self, K=8, threshold=1e-3, min_block_size=10, max_block_size=1000, device="cpu"):
        self.K = K
        self.threshold = threshold
        self.min_block_size = min_block_size
        self.max_block_size = max_block_size
        self.device = torch.device(device) if isinstance(device, str) else device

    def _make_ld_blocks(self, recomb_rate: np.ndarray):
        """Dùng NumPy vectorization để tìm điểm cắt block nhanh chóng."""
        diffs = np.diff(recomb_rate)
        # Tìm vị trí nơi tốc độ tái tổ hợp nhảy vọt
        potential_splits = np.where(diffs > self.threshold)[0] + 1
        
        blocks = []
        start = 0
        
        for split in potential_splits:
            while (split - start) >= self.max_block_size:
                end = start + self.max_block_size
                blocks.append((start, end))
                start = end
                
            if  self.min_block_size <= (split - start):
                blocks.append((start, split))
                start = split
   
        D = len(recomb_rate)
        while (D - start) >= self.max_block_size:
            end = start + self.max_block_size
            blocks.append((start, end))
            start = end
            
        if start < D:
            blocks.append((start, D))
        return blocks

def compute_empirical_AF(R):
    """
    Compute empirical allele frequencies from reference haplotypes.
    R: (H, D) haplotypes, values {0,1}
    Returns: (D,) AF
    """
    return R.float().mean(dim=0)  # (D,)

def compute_empirical_MAF(R):
    """
    Compute empirical minor allele frequencies from reference haplotypes.
    R: (H, D) haplotypes, values {0,1}
    Returns: (D,) MAF
    """
    af = R.float().mean(dim=0)          # (D,)
    maf = torch.minimum(af, 1.0 - af)   # (D,)
    return maf

def genetic_interval_rates_cmpmb(pos, cm):
    """Recombination rate cM/Mb per adjacent interval (N-1)."""
    pos = np.asarray(pos, dtype=np.float64)
    cm = np.asarray(cm, dtype=np.float64)
    if cm.size < 2:
        return np.zeros(max(0, cm.size - 1), dtype=np.float64)
    dbp = np.diff(pos)
    delta = np.diff(cm)
    return delta / np.maximum(dbp, 1.0) * 1e6


def interval_blocks_to_snp_blocks(interval_blocks, n_loci):
    """Map rate-interval blocks [s, e) to a non-overlapping SNP partition of [0, n).

    Interval [s, e) spans SNPs s..e inclusive. Adjacent intervals share a
    boundary SNP; assign it to the earlier block so PBWT gather stays
    D-aligned (concat/scatter must not duplicate sites).
    """
    n_loci = int(n_loci)
    raw = []
    for s, e in interval_blocks or []:
        snp_start = int(s)
        snp_end = min(int(e) + 1, n_loci)
        if snp_end > snp_start:
            raw.append((snp_start, snp_end))
    if not raw:
        return [(0, n_loci)] if n_loci > 0 else []
    raw.sort(key=lambda x: (x[0], x[1]))
    out = []
    cursor = 0
    for s, e in raw:
        s2 = max(int(s), cursor)
        e2 = int(e)
        if e2 > s2:
            out.append((s2, e2))
            cursor = e2
    if not out:
        return [(0, n_loci)] if n_loci > 0 else []
    if out[0][0] > 0:
        out[0] = (0, out[0][1])
    if out[-1][1] < n_loci:
        out[-1] = (out[-1][0], n_loci)
    return out


def hmm_sequence_log_likelihood(log_alpha):
    """
    Marginal log-likelihood per sample from HMM forward messages.

    log_alpha: (B, D, K) unnormalized log forward probs
    returns: (B,) log P(y | R, r)
    """
    return torch.logsumexp(log_alpha[:, -1, :], dim=-1)


def posterior_log_gamma(log_alpha, log_beta):
    """
    Smoothed posterior over copying states.

    log gamma_{k,j} = log p(s_j = k | y_1:D), obtained from
    alpha_{k,j} beta_{k,j} = p(s_j = k, y_1:D) by the Markov factorization.

    log_alpha, log_beta: (B, D, K)
    returns: (B, D, K), log-normalized over the state axis
    """
    return torch.log_softmax(log_alpha + log_beta, dim=-1)


def resolve_hmm_copy_window_params(ginc_params=None):
    """I5 window knobs from ginc_params / env (no hard-coded loss scales).

    Keys: ``hmm_copy_window_cm`` (default 1.0), ``hmm_copy_window_min_loci`` (2),
    ``hmm_copy_window_tau`` / ``GINC_HMM_COPY_WINDOW_TAU`` (τ_W default **1**).
    """
    import os

    g = ginc_params or {}

    def _f(key, env, default):
        raw = g.get(key)
        if raw is None or raw == "":
            raw = os.environ.get(env, "")
        if raw is None or raw == "":
            return float(default)
        return float(raw)

    def _i(key, env, default):
        raw = g.get(key)
        if raw is None or raw == "":
            raw = os.environ.get(env, "")
        if raw is None or raw == "":
            return int(default)
        return max(1, int(float(raw)))

    tau = _f("hmm_copy_window_tau", "GINC_HMM_COPY_WINDOW_TAU", 1.0)
    return {
        "window_cm": _f("hmm_copy_window_cm", "GINC_HMM_COPY_WINDOW_CM", 1.0),
        "min_loci": _i(
            "hmm_copy_window_min_loci", "GINC_HMM_COPY_WINDOW_MIN_LOCI", 2
        ),
        "tau": max(float(tau), 1e-6),
        # Ideal CHIP_HMM H_W indexing (I5/I6): full-D bridged γ, not chip tiles.
        "chip_hmm_hw_mode": "a_full_d_bridged",
    }


def segment_donor_logits_from_gamma(probs, win_starts, win_ends, eps=1e-8):
    """
    Segment donor logits = ∑_{j∈W} log γ_{k,j} = −score_k(W) (I5 catalog).

    π_W = softmax(logits / τ_W) with τ_W from ``hmm_copy_window_tau`` (default 1).
    Do **not** use occupancy mean_j γ (``window_occupancy_probs``) for GOAL H_W.

    ``probs`` should already exclude the last locus (shape (B, D-1, K)), matching
    the historical λ / H_j drop_last convention / ``genetic_map[:-1]`` windows.

    Uses all loci in each window (identity over the tract). Lagrangian mask
    ``m_W`` weights the dual/primal on ρ(H_W), not the score itself.

    probs: (B, L, K) with L = D-1 typically
    returns: (B, W, K)
    """
    # NaN in γ must not become log(NaN); zeros are floored then rows renormed.
    probs = torch.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    probs = torch.clamp(probs, min=0.0)
    row = torch.clamp(probs.sum(dim=-1, keepdim=True), min=eps)
    probs = probs / row
    log_p = torch.log(torch.clamp(probs, min=eps))
    B, L, K = probs.shape
    W = int(win_starts.numel())
    logits = probs.new_zeros(B, W, K)
    starts = win_starts.tolist()
    ends = win_ends.tolist()
    for w, (a, b) in enumerate(zip(starts, ends)):
        a = max(0, min(int(a), L))
        b = max(a, min(int(b), L))
        if b <= a:
            continue
        logits[:, w, :] = log_p[:, a:b, :].sum(dim=1)
    # Softmax(all -inf) → NaN; keep finite logits for the π_W step.
    logits = torch.where(
        torch.isfinite(logits),
        logits,
        torch.full_like(logits, -1.0e30),
    )
    return logits


def segment_donor_probs_from_gamma(
    probs, win_starts, win_ends, eps=1e-8, tau=1.0
):
    """
    π_W = softmax_k(∑_j log γ_{k,j} / τ_W). τ_W default 1 (I5).

    probs: (B, L, K)
    returns: (B, W, K)
    """
    logits = segment_donor_logits_from_gamma(
        probs, win_starts, win_ends, eps=eps
    )
    t = max(float(tau), 1e-6)
    return torch.softmax(logits / t, dim=-1)


def segment_donor_scores_from_gamma(probs, win_starts, win_ends, eps=1e-8):
    """
    score_k(W) = −∑_j log γ_{k,j}. Lower = better copy source on the window.

    probs: (B, L, K)
    returns: (B, W, K)
    """
    return -segment_donor_logits_from_gamma(
        probs, win_starts, win_ends, eps=eps
    )


def segment_H_W_from_gamma(
    probs, win_starts, win_ends, eps=1e-8, tau=1.0, ginc_params=None
):
    """H_W = H(π_W) from sum-log scores + softmax; not H(mean γ) (I5).

    When ``tau`` is None, resolve ``hmm_copy_window_tau`` (default 1).
    """
    if tau is None:
        tau = resolve_hmm_copy_window_params(ginc_params)["tau"]
    pi = segment_donor_probs_from_gamma(
        probs, win_starts, win_ends, eps=eps, tau=tau
    )
    return entropy_from_occupancy(pi)


def count_nonfinite(t):
    """Return (n_nan, n_inf) for a tensor; (0, 0) if t is None."""
    if t is None:
        return 0, 0
    return int(torch.isnan(t).sum().item()), int(torch.isinf(t).sum().item())


def entropy_from_occupancy(p_occ):
    """
    Entropy of a window-level simplex over donors (π_W or occupancy).

    p_occ: (B, W, K)
    returns: H_W of shape (B, W)
    """
    log_p = torch.log(p_occ)
    plogp = torch.where(
        torch.isfinite(log_p), p_occ * log_p, torch.zeros_like(p_occ)
    )
    return -torch.sum(plogp, dim=-1)


def resolve_hmm_delta_base(ginc_params):
    """
    Optional scalar slack on top of the duplicate floor in ``delta_j``.

    Default ``0``: the threshold is only ``sum_k lambda_k log|g_k|`` (see
    ``compose_hmm_delta_j``). Set ``hmm_delta_min`` in ``ginc_params`` to add
    a constant per locus.
    """
    return float(ginc_params.get("hmm_delta_min", 0.0))


def build_hmm_delta_min(
    num_loci,
    device,
    *,
    ginc_params,
    recombination_rate=None,
    clusters=None,
    dtype=torch.float32,
):
    """
    Per-locus constant base ``delta_min`` (D-1,) before duplicate floor.

    The main threshold comes from ``irreducible_entropy_floor`` in
    ``compose_hmm_delta_j`` (sum_k lambda_k log|g_k|). This returns only the
    optional scalar slack ``hmm_delta_min`` (default 0).

    ``hmm_delta_slack_from_map`` is ignored here; do not use ``compute_delta``
    as ``delta_min`` (see docs/hmm_delta_entropy_floor.md).
    """
    n = int(num_loci) - 1
    delta_base = resolve_hmm_delta_base(ginc_params)
    return torch.full((n,), delta_base, device=device, dtype=dtype)


class ImputeHaplotypeQC:
    """
    QC mask for refine mode combining:
      (A) best matching reference hap in a sliding window (top-K panel per target),
      (B) local deviation vs a wide moving average (haplotype break / spike proxy),
      (C) consensus among top-K refs vs target (soft threshold).

    Returns ``adjusted_mask`` in {0, 1}, 1 = more pressure for Lagrangian / QC.
    On non-imputed positions (e.g. chip), mask is 0.
    """

    def __init__(
        self,
        window_radius: int = 65,
        baseline_kernel: int = 121,
        distance_scale: float = 0.80,
        z_threshold: float = 4.25,
        consensus_margin: float = 0.5,
        mask_threshold: float = 0.88,
        af_prior_only: bool = False,
        use_af_prior: bool = True,
        use_tool_confidence: bool = True,
        af_prior_min_ref_alt: float = 0.0,
    ):
        self.window_radius = int(window_radius)
        self.baseline_kernel = int(baseline_kernel)
        if self.baseline_kernel % 2 == 0:
            self.baseline_kernel += 1
        self.distance_scale = float(distance_scale)
        self.z_threshold = float(z_threshold)
        self.consensus_margin = float(consensus_margin)
        self.mask_threshold = float(mask_threshold)
        self.af_prior_only = bool(af_prior_only)
        self.use_af_prior = bool(use_af_prior)
        self.use_tool_confidence = bool(use_tool_confidence)
        self.af_prior_min_ref_alt = float(af_prior_min_ref_alt)

    @staticmethod
    def _moving_mean_1d(x_n1d: torch.Tensor, kernel_size: int) -> torch.Tensor:
        """x: (N, 1, D) -> (N, 1, D) replicate-padded moving average."""
        if kernel_size <= 1:
            return x_n1d
        pad = kernel_size // 2
        y = F.avg_pool1d(
            F.pad(x_n1d, (pad, pad), mode="replicate"),
            kernel_size,
            stride=1,
        )
        return y

    def _layer_a_best_ref_distance(
        self, targets: torch.Tensor, R_sml: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Layer A: per-locus argmin over K of window-averaged |target - R_k|.
        Returns (d_best, k_star) both (N, D).
        """
        N, D = targets.shape
        N_r, K, D_r = R_sml.shape
        if N_r != N or D_r != D:
            raise ValueError(
                f"targets shape {(N, D)} vs R_sml {(N_r, K, D_r)} mismatch"
            )
        diff = (targets.unsqueeze(1) - R_sml).abs()
        w = max(0, self.window_radius)
        L = 2 * w + 1
        x = diff.reshape(N * K, 1, D)
        win_mean = self._moving_mean_1d(x, L).view(N, K, D)
        k_star = win_mean.argmin(dim=1).long()
        h_best = torch.gather(R_sml, 1, k_star.unsqueeze(1)).squeeze(1)
        d_best = (targets - h_best).abs()
        return d_best, k_star

    def _layer_b_spike_score(self, d_best: torch.Tensor) -> torch.Tensor:
        """Layer B: high-frequency residual vs wide moving mean, per row z-scored."""
        N, D = d_best.shape
        if D == 0:
            return d_best
        x = d_best.unsqueeze(1)
        base = self._moving_mean_1d(x, self.baseline_kernel).squeeze(1)
        high = (d_best - base).abs()
        mu = high.mean(dim=1, keepdim=True)
        sd = high.std(dim=1, keepdim=True).clamp_min(1e-3)
        z = (high - mu) / sd
        return torch.sigmoid(z - self.z_threshold)

    def _layer_c_consensus_disagree(
        self, targets: torch.Tensor, R_sml: torch.Tensor
    ) -> torch.Tensor:
        """Layer C: majority vote on ref panel at each locus vs target (soft)."""
        if R_sml.shape[1] < 2:
            return torch.zeros_like(targets)
        cons = (R_sml.float().mean(dim=1) >= 0.5).float()
        return ((targets - cons).abs() > self.consensus_margin).float()

    def haplotype_suspicion(
        self, targets: torch.Tensor, R_sml: torch.Tensor
    ) -> torch.Tensor:
        """Scalar suspicion in [0, 1], shape (N, D)."""
        d_best, _ = self._layer_a_best_ref_distance(targets, R_sml)
        a = torch.sigmoid((d_best - self.distance_scale) * 10.0)
        b = self._layer_b_spike_score(d_best)
        c = self._layer_c_consensus_disagree(targets, R_sml)
        return torch.clamp(0.45 * a + 0.35 * b + 0.20 * c, 0.0, 1.0)

    def adjusted_mask(
        self,
        targets: torch.Tensor,
        R_sml: torch.Tensor,
        AF: torch.Tensor,
        m_imputed: torch.Tensor,
        tool_suspicion: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        targets : (N, D) float, typically norm_data_x on device.
        R_sml : (N, K, D) float, may be on CPU (moved to targets.device internally).
        AF : (D,) float allele frequency (same source as passed from ``ginc.py``, typically target panel).
        m_imputed : (N, D) float mask, 1 on imputed-only regions for refine QC.
        tool_suspicion : optional (N, D) in [0, 1] from GP/DS/R2 or sidecar; higher = refine more.
        """
        device = targets.device
        R = R_sml.to(device=device, dtype=targets.dtype)
        af_prior = (AF == 0.0).float().to(device)
        af_prior = af_prior.unsqueeze(0).expand_as(targets)
        if self.af_prior_min_ref_alt > 0.0:
            ref_alt_support = R.mean(dim=1).clamp(0.0, 1.0)
            ref_alt_supported = (ref_alt_support >= self.af_prior_min_ref_alt).to(dtype=targets.dtype)
            af_prior = af_prior * ref_alt_supported
        mi = m_imputed.to(device=device, dtype=targets.dtype).clamp(0.0, 1.0)
        imputed = mi > 0.5
        primary = None
        if self.af_prior_only:
            if self.use_af_prior:
                primary = af_prior
        else:
            hap = self.haplotype_suspicion(targets, R_sml.to(device=device, dtype=targets.dtype))
            primary = hap
            if self.use_af_prior:
                primary = torch.maximum(primary, af_prior)

        if self.use_tool_confidence and tool_suspicion is not None:
            tool = tool_suspicion.to(device=device, dtype=targets.dtype).clamp(0.0, 1.0)
            # Union: tool-uncertain ∪ AF==0 (and hap primary if present).
            combined = tool if primary is None else torch.maximum(primary, tool)
        elif primary is not None:
            combined = primary
        else:
            combined = torch.zeros_like(af_prior)

        if combined is not None:
            combined = torch.where(imputed, combined, torch.zeros_like(af_prior))
        return (combined >= self.mask_threshold).to(dtype=targets.dtype)


def copy_disagreement_score(
    targets: torch.Tensor,
    R_sml: torch.Tensor,
    mode: str = "hard",
    consensus_margin: float = 0.5,
) -> torch.Tensor:
    """
    s_copy in [0, 1], shape (N, D): disagreement between target (Beagle) and panel copy.

    Reuses ImputeHaplotypeQC layer-C majority for ``hard``; soft uses |p_copy - p_target|.
    """
    mode = str(mode).lower()
    device = targets.device
    R = R_sml.to(device=device, dtype=targets.dtype)
    if R.shape[1] < 2:
        return torch.zeros_like(targets)
    p_copy = R.mean(dim=1).clamp(0.0, 1.0)
    p_tgt = targets.to(device=device, dtype=targets.dtype).clamp(0.0, 1.0)
    if mode == "soft":
        return (p_copy - p_tgt).abs()
    # hard: same rule as _layer_c_consensus_disagree
    cons = (p_copy >= 0.5).float()
    return ((p_tgt - cons).abs() > float(consensus_margin)).float()


def _normalize_theory_beta(beta: float) -> float:
    """β = fraction of eligible cells to refine in (0, 1]. Values >1 mean percent."""
    b = float(beta)
    if b > 1.0:
        b = b / 100.0
    return min(max(b, 0.0), 1.0)


def topk_fraction_mask(
    score: torch.Tensor,
    eligible: torch.Tensor,
    beta: float,
    per_haplotype: bool = True,
    score_floor: float = 0.0,
    force_fill: bool = False,
) -> torch.Tensor:
    """
    Binary mask: among eligible cells, set 1 on the top fraction ``beta`` by ``score``.

    By default only cells with ``score > score_floor`` compete (no random fill when
    all scores are tied at/below the floor). Set ``force_fill=True`` to always take
    ``ceil(beta * n_eligible)`` cells even if scores are flat.
    """
    beta = _normalize_theory_beta(beta)
    out = torch.zeros_like(score)
    if beta <= 0.0:
        return out
    elig = eligible > 0.5
    floor = float(score_floor)
    # Candidates: eligible and (force_fill or score above floor)
    if force_fill:
        cand = elig
    else:
        cand = elig & (score > floor)
    score_masked = torch.where(
        cand, score, torch.full_like(score, -1e9)
    )

    if per_haplotype:
        n_rows = score.shape[0]
        for i in range(n_rows):
            row_cand = cand[i]
            n_c = int(row_cand.sum().item())
            if n_c <= 0:
                continue
            n_e = int(elig[i].sum().item())
            k_budget = max(1, int(np.ceil(beta * max(n_e, 1))))
            k = min(k_budget, n_c)
            if k <= 0:
                continue
            _, idx = torch.topk(score_masked[i], k=k, largest=True, sorted=False)
            out[i, idx] = 1.0
            out[i] = out[i] * row_cand.float()
    else:
        n_c = int(cand.sum().item())
        if n_c <= 0:
            return out
        n_e = int(elig.sum().item())
        k_budget = max(1, int(np.ceil(beta * max(n_e, 1))))
        k = min(k_budget, n_c)
        flat_score = score_masked.reshape(-1)
        _, idx = torch.topk(flat_score, k=k, largest=True, sorted=False)
        flat_out = out.reshape(-1)
        flat_out[idx] = 1.0
        flat_out = flat_out * cand.reshape(-1).float()
        out = flat_out.view_as(out)
    return out


def build_theory_refine_mask(
    targets: torch.Tensor,
    R_sml: torch.Tensor,
    m_imputed: torch.Tensor,
    m_chip: torch.Tensor,
    tool_suspicion: Optional[torch.Tensor] = None,
    hap_suspicion: Optional[torch.Tensor] = None,
    copy_mode: str = "hard",
    copy_lambda: float = 1.0,
    beta: float = 0.10,
    per_haplotype: bool = True,
    consensus_margin: float = 0.5,
    score_floor: float = 0.0,
    force_fill: bool = False,
    AF: Optional[torch.Tensor] = None,
    use_af_prior: bool = False,
    af_prior_min_ref_alt: float = 0.0,
):
    """
    Theory mask: Q = top-beta of S = s_tool + λ_c * s_copy on imputed \\ chip.

    When ``use_af_prior`` and ``AF`` are set, Q is the **union** of
    (1) top-β tool/copy-uncertain cells and (2) target-data AF==0 loci
    (same AF vector as ``ginc.py`` ``compute_empirical_AF(norm_data_x)``).
    ``af_prior_min_ref_alt`` optionally requires panel alt support on AF==0.

    Returns (qc_mask, score_S, s_tool, s_copy).
    """
    device = targets.device
    dtype = targets.dtype
    mi = m_imputed.to(device=device, dtype=dtype)
    mc = m_chip.to(device=device, dtype=dtype)
    eligible = (mi > 0.5) & (mc <= 0.5)

    if tool_suspicion is not None:
        s_tool = tool_suspicion.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        # Guard: NaN DS/GP (or NaN-poisoned INFO merge) must not empty top-β.
        s_tool = torch.nan_to_num(s_tool, nan=0.0)
    elif hap_suspicion is not None:
        s_tool = hap_suspicion.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        s_tool = torch.nan_to_num(s_tool, nan=0.0)
    else:
        s_tool = torch.zeros_like(targets)

    s_copy = copy_disagreement_score(
        targets,
        R_sml,
        mode=copy_mode,
        consensus_margin=consensus_margin,
    )
    s_copy = torch.nan_to_num(s_copy, nan=0.0)
    # Avoid IEEE ``0 * nan = nan`` when λ_c=0 (tool_topk).
    if abs(float(copy_lambda)) < 1e-12:
        score_S = s_tool
    else:
        score_S = s_tool + float(copy_lambda) * s_copy
    score_S = torch.where(eligible, score_S, torch.zeros_like(score_S))
    qc_tool = topk_fraction_mask(
        score_S,
        eligible.float(),
        beta=beta,
        per_haplotype=per_haplotype,
        score_floor=score_floor,
        force_fill=force_fill,
    )

    if use_af_prior and AF is not None:
        af_vec = torch.as_tensor(AF, device=device, dtype=dtype).view(-1)
        if int(af_vec.numel()) != int(targets.shape[1]):
            raise ValueError(
                f"AF length {int(af_vec.numel())} != n_loci {int(targets.shape[1])}"
            )
        # Target AF==0 prior (AF from empirical target haplotypes in ginc.py).
        af_prior = (af_vec == 0.0).to(dtype=dtype).view(1, -1).expand_as(score_S)
        if float(af_prior_min_ref_alt) > 0.0:
            R = R_sml.to(device=device, dtype=dtype)
            ref_alt_support = R.mean(dim=1).clamp(0.0, 1.0)
            ref_alt_supported = (
                ref_alt_support >= float(af_prior_min_ref_alt)
            ).to(dtype=dtype)
            af_prior = af_prior * ref_alt_supported
        qc_af0 = af_prior * eligible.to(dtype=dtype)
        # Union: tool-uncertain (top-β) ∪ target AF==0.
        qc_mask = torch.maximum(qc_tool, qc_af0)
        score_S = torch.maximum(score_S, af_prior)
        score_S = torch.where(eligible, score_S, torch.zeros_like(score_S))
    else:
        qc_mask = qc_tool

    return qc_mask, score_S, s_tool, s_copy


def apply_refine_qc_maf_cap(
    qc_mask: torch.Tensor,
    AF: torch.Tensor,
    maf_max: float,
) -> torch.Tensor:
    """Zero refine Q on sites with MAF above ``maf_max`` (env-driven rare focus).

    ``maf_max <= 0`` → no-op (keep Q). Used so mid-rare Beagle stays when
    Prefer-DS on Q is systematically worse (Job C **21497925** mid-rare
    worse≈68%). AF may be length-D or broadcastable to ``qc_mask``.
    """
    cap = float(maf_max)
    if not (cap > 0.0) or qc_mask is None or AF is None:
        return qc_mask
    af = torch.as_tensor(AF, device=qc_mask.device, dtype=qc_mask.dtype).view(-1)
    d = int(qc_mask.shape[-1])
    if int(af.numel()) != d:
        raise ValueError(
            f"apply_refine_qc_maf_cap AF len {int(af.numel())} != D={d}"
        )
    keep = (af <= cap).to(dtype=qc_mask.dtype).view(
        *([1] * (qc_mask.dim() - 1) + [d])
    )
    return qc_mask * keep


def apply_refine_qc_maf_floor(
    qc_mask: torch.Tensor,
    AF: torch.Tensor,
    maf_min: float,
) -> torch.Tensor:
    """Zero refine Q on sites with MAF at or below ``maf_min`` (rare protect).

    ``maf_min <= 0`` → no-op. Optional for Eagle/SHAPEIT emit (default off):
    historically used to keep Beagle on rare while refining only MAF > maf_min.
    """
    floor = float(maf_min)
    if not (floor > 0.0) or qc_mask is None or AF is None:
        return qc_mask
    af = torch.as_tensor(AF, device=qc_mask.device, dtype=qc_mask.dtype).view(-1)
    d = int(qc_mask.shape[-1])
    if int(af.numel()) != d:
        raise ValueError(
            f"apply_refine_qc_maf_floor AF len {int(af.numel())} != D={d}"
        )
    keep = (af > floor).to(dtype=qc_mask.dtype).view(
        *([1] * (qc_mask.dim() - 1) + [d])
    )
    return qc_mask * keep


def blend_refine_export(
    x_beagle: torch.Tensor,
    x_refine: torch.Tensor,
    qc_mask: torch.Tensor,
    blend: float = 0.5,
    mode: str = "replace",
    conf_margin: float = 0.0,
    site_blend: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Export on refine cells (qc_mask=1); outside Q keep Beagle.

    mode:
      - ``replace``: (1-α)*Beagle + α*refine on Q (α=blend, or per-site
        ``site_blend`` of length D when provided).
      - ``confidence_gate``: on Q, take refine only if it is at least as
        peaked as Beagle (|p-0.5|) by ``conf_margin``; else keep Beagle.
        ``blend`` / ``site_blend`` unused.
    """
    m = (qc_mask > 0.5).to(dtype=x_beagle.dtype)
    mode = str(mode).lower()
    if mode in ("confidence_gate", "gate", "conf_gate"):
        g_peak = (x_refine - 0.5).abs()
        b_peak = (x_beagle - 0.5).abs()
        margin = float(max(conf_margin, 0.0))
        take_g = m * (g_peak >= (b_peak + margin)).to(dtype=m.dtype)
        return x_beagle * (1.0 - take_g) + x_refine * take_g

    if site_blend is not None:
        alpha = torch.as_tensor(
            site_blend, device=x_beagle.device, dtype=x_beagle.dtype
        ).reshape(-1)
        d = int(x_beagle.shape[-1])
        if int(alpha.numel()) != d:
            raise ValueError(
                f"site_blend length {int(alpha.numel())} != D={d}"
            )
        view = [1] * (x_beagle.dim() - 1) + [d]
        alpha = alpha.view(*view).clamp(0.0, 1.0)
        mixed = (1.0 - alpha) * x_beagle + alpha * x_refine
        return x_beagle * (1.0 - m) + mixed * m

    alpha = float(min(max(blend, 0.0), 1.0))
    mixed = (1.0 - alpha) * x_beagle + alpha * x_refine
    return x_beagle * (1.0 - m) + mixed * m


def info_r2_is_usable(
    info_r2: Optional[torch.Tensor],
    *,
    min_frac: float = 0.01,
) -> bool:
    """True if ``info_r2`` has enough finite values to drive the DR2 α gate.

    All-missing / empty vectors (e.g. IMPUTE5 VCFs with no INFO R²) return
    False so callers can fall back on the mismatch-gated no-R² path instead
    of treating every site as R²=1 (which leaves schedule α=0.5 untouched
    and over-blends on GAsP).
    """
    if info_r2 is None:
        return False
    r = torch.as_tensor(info_r2, dtype=torch.float32).reshape(-1)
    if int(r.numel()) <= 0:
        return False
    frac = float(torch.isfinite(r).float().mean().item())
    return frac >= float(min_frac)


def estimate_chip_panel_mismatch_l1(
    alleles: "torch.Tensor",
    M_chip: "torch.Tensor",
    panel_af: Optional["torch.Tensor"],
    *,
    min_typed_frac: float = 0.5,
) -> Optional[float]:
    """Cohort mismatch ``M`` = mean |AF_chip − AF_panel| on typed sites.

    ``alleles`` / ``M_chip`` are ``(N, D)`` (or broadcastable); chip AF uses
    only cells with ``M_chip > 0.5``. Returns ``None`` if panel AF is missing
    or too few typed sites. Empirically HGDP≈0.008, GAsP≈0.035 on OMNI.
    """
    if panel_af is None:
        return None
    # Scalar diagnostic: run on CPU so panel_af (often CPU) and GPU alleles mix.
    a = torch.as_tensor(alleles, dtype=torch.float32, device="cpu")
    m = torch.as_tensor(M_chip, dtype=torch.float32, device="cpu")
    while a.dim() > 2:
        a = a.reshape(-1, a.shape[-1])
    while m.dim() > 2:
        m = m.reshape(-1, m.shape[-1])
    if a.dim() != 2 or m.dim() != 2:
        return None
    if int(a.shape[-1]) != int(m.shape[-1]):
        return None
    p = torch.as_tensor(panel_af, dtype=torch.float32, device="cpu").reshape(-1)
    d = int(a.shape[-1])
    if int(p.numel()) != d:
        return None
    typed = m > 0.5
    n_typed = typed.to(dtype=torch.float32).sum(dim=0)
    n_hap = float(max(int(a.shape[0]), 1))
    ok = (n_typed >= float(min_typed_frac) * n_hap) & torch.isfinite(p)
    if int(ok.sum().item()) <= 0:
        return None
    chip_sum = torch.where(typed, a, torch.zeros_like(a)).sum(dim=0)
    chip_af = chip_sum / n_typed.clamp_min(1.0)
    return float((chip_af[ok] - p[ok]).abs().mean().item())


_HAP_QC_PARAM_KEYS = (
    "window_radius",
    "baseline_kernel",
    "distance_scale",
    "z_threshold",
    "consensus_margin",
    "mask_threshold",
)
'''
HAP_QC_BASELINE_PRESET = {
    "window_radius": 65,
    "baseline_kernel": 121,
    "distance_scale": 0.80,
    "z_threshold": 4.25,
    "consensus_margin": 0.5,
    "mask_threshold": 0.88,
}
'''
HAP_QC_BASELINE_PRESET = {
    "window_radius": 50,
    "baseline_kernel": 90,
    "distance_scale": 0.7,
    "z_threshold": 3.5,
    "consensus_margin": 0.5,
    "mask_threshold": 0.75,
}

HAP_QC_TIGHTER_PRESETS = (
    {
        "name": "tier1",
        "window_radius": 72,
        "baseline_kernel": 128,
        "distance_scale": 0.84,
        "z_threshold": 4.50,
        "consensus_margin": 0.5,
        "mask_threshold": 0.90,
    },
    {
        "name": "tier2",
        "window_radius": 80,
        "baseline_kernel": 136,
        "distance_scale": 0.88,
        "z_threshold": 4.75,
        "consensus_margin": 0.5,
        "mask_threshold": 0.92,
    },
    {
        "name": "tier3",
        "window_radius": 90,
        "baseline_kernel": 146,
        "distance_scale": 0.92,
        "z_threshold": 5.00,
        "consensus_margin": 0.5,
        "mask_threshold": 0.94,
    },
    {
        "name": "tier4",
        "window_radius": 100,
        "baseline_kernel": 156,
        "distance_scale": 0.96,
        "z_threshold": 5.35,
        "consensus_margin": 0.5,
        "mask_threshold": 0.95,
    },
    {
        "name": "tier5",
        "window_radius": 110,
        "baseline_kernel": 166,
        "distance_scale": 1.00,
        "z_threshold": 5.70,
        "consensus_margin": 0.5,
        "mask_threshold": 0.96,
    },
    {
        "name": "tier6",
        "window_radius": 120,
        "baseline_kernel": 176,
        "distance_scale": 1.05,
        "z_threshold": 6.10,
        "consensus_margin": 1.0,
        "mask_threshold": 0.97,
    },
    {
        "name": "tier7",
        "af_prior_only": True,
        "window_radius": 65,
        "baseline_kernel": 121,
        "distance_scale": 0.80,
        "z_threshold": 4.25,
        "consensus_margin": 0.5,
        "mask_threshold": 0.5,
    },
)


def _hap_qc_kwargs_from_preset(ginc_params, preset, apply_ginc_overrides=True):
    """Build ImputeHaplotypeQC kwargs from a preset; optional hap_qc_* overrides (baseline only)."""
    out = {}
    for key in _HAP_QC_PARAM_KEYS:
        ginc_key = f"hap_qc_{key}"
        default = preset[key]
        if apply_ginc_overrides and ginc_key in ginc_params:
            val = ginc_params[ginc_key]
        else:
            val = default
        if key in ("window_radius", "baseline_kernel"):
            out[key] = int(val)
        else:
            out[key] = float(val)
    tool_only = bool(ginc_params.get("hap_qc_tool_confidence_only", False))
    if apply_ginc_overrides and tool_only:
        out["af_prior_only"] = True
        out["use_af_prior"] = False
        out["use_tool_confidence"] = True
        return out

    af_only = bool(preset.get("af_prior_only", False))
    if apply_ginc_overrides and "hap_qc_af_prior_only" in ginc_params:
        _ao = ginc_params["hap_qc_af_prior_only"]
        if isinstance(_ao, str):
            af_only = _ao.strip().lower() in ("1", "true", "yes", "on")
        else:
            af_only = bool(_ao)
    out["af_prior_only"] = af_only

    use_af = bool(preset.get("use_af_prior", True))
    if apply_ginc_overrides and "hap_qc_use_af_prior" in ginc_params:
        _ua = ginc_params["hap_qc_use_af_prior"]
        if isinstance(_ua, str):
            use_af = _ua.strip().lower() in ("1", "true", "yes", "on")
        else:
            use_af = bool(_ua)
    if af_only and not (
        apply_ginc_overrides and "hap_qc_use_af_prior" in ginc_params
    ):
        use_af = True
    out["use_af_prior"] = use_af
    out["af_prior_min_ref_alt"] = float(
        ginc_params.get("hap_qc_af_prior_min_ref_alt", preset.get("af_prior_min_ref_alt", 0.0))
    )

    use_tool = bool(preset.get("use_tool_confidence", True))
    if apply_ginc_overrides and "hap_qc_use_tool_confidence" in ginc_params:
        _ut = ginc_params["hap_qc_use_tool_confidence"]
        if isinstance(_ut, str):
            use_tool = _ut.strip().lower() in ("1", "true", "yes", "on")
        else:
            use_tool = bool(_ut)
    out["use_tool_confidence"] = use_tool
    return out


def _hap_qc_mask_and_reliable_pct(
    norm_data_x, R_sml, AF, M_imputed, M_chip, qc_kwargs, device, tool_suspicion=None,
):
    qc = ImputeHaplotypeQC(**qc_kwargs)
    qc_mask = qc.adjusted_mask(
        norm_data_x, R_sml, AF, M_imputed, tool_suspicion=tool_suspicion
    ) - M_chip
    qc_mask = torch.clamp(qc_mask, 0.0, 1.0)
    total_elements = qc_mask.numel()
    num_reliable = torch.sum(qc_mask == 0).item()
    percent_reliable = (num_reliable / total_elements) * 100.0 if total_elements else 100.0
    return qc_mask, percent_reliable


def _random_unmask_qc_to_target(qc_mask, target_pct, eligible_mask=None, seed=None):
    """
    Randomly clear qc_mask (1 -> 0) until percent_reliable >= target_pct.

    qc_mask: (N, D), 1 = unreliable / refine, 0 = reliable.
    eligible_mask: optional (N, D); only unmask cells where eligible_mask > 0.5
        (typically M_imputed so chip-only cells are excluded).
    Returns (updated_mask, percent_reliable, num_unmasked).
    """
    mask = qc_mask.clone()
    total = mask.numel()
    if total == 0:
        return mask, 100.0, 0

    num_reliable = int((mask <= 0.5).sum().item())
    pct = num_reliable / total * 100.0
    if pct >= target_pct:
        return mask, pct, 0

    target_reliable = int(np.ceil(target_pct / 100.0 * total))
    need_unmask = target_reliable - num_reliable
    if need_unmask <= 0:
        return mask, pct, 0

    masked = mask > 0.5
    if eligible_mask is not None:
        masked = masked & (eligible_mask > 0.5)
    candidates = torch.nonzero(masked, as_tuple=False)
    n_cand = candidates.shape[0]
    if n_cand == 0:
        return mask, pct, 0

    pick = min(need_unmask, n_cand)
    gen = torch.Generator(device=mask.device)
    if seed is not None:
        gen.manual_seed(int(seed))
    perm = torch.randperm(n_cand, generator=gen, device=mask.device)[:pick]
    chosen = candidates[perm]
    mask[chosen[:, 0], chosen[:, 1]] = 0.0

    num_reliable = int((mask <= 0.5).sum().item())
    pct = num_reliable / total * 100.0
    return mask, pct, pick


def select_hap_qc_mask(
    norm_data_x, R_sml, AF, M_imputed, M_chip, ginc_params, device, verbose=True,
    tool_suspicion=None,
):
    """
    Pick QC mask parameters for refine mode.

    Modes (``hap_qc_mask_mode``):
    - ``legacy`` (default path name for threshold + reliable% + optional random unmask):
      baseline / tighter presets vs ``hap_qc_reliable_target_pct``.
    - ``theory_topk`` / ``score_tool_plus_copy``: top-β of
      ``S = s_tool + λ_c * s_copy`` on imputed \\ chip (no random unmask).
    - ``tool_topk``: same budget mask with ``λ_c = 0`` (tool / hap suspicion only).
      With ``hap_qc_use_af_prior``, Q is the **union** of top-β tool-uncertain
      cells and target AF==0 loci (``compute_empirical_AF`` on target data).
    """
    verbose = verbose and bool(ginc_params.get("hap_qc_verbose", True))
    mask_mode = str(ginc_params.get("hap_qc_mask_mode", "legacy")).lower()
    theory_modes = ("theory_topk", "score_tool_plus_copy", "tool_topk")
    if mask_mode in theory_modes:
        return _select_hap_qc_mask_theory(
            norm_data_x,
            R_sml,
            AF,
            M_imputed,
            M_chip,
            ginc_params,
            device,
            verbose=verbose,
            tool_suspicion=tool_suspicion,
            mask_mode=mask_mode,
        )

    target_pct = float(ginc_params.get("hap_qc_reliable_target_pct", 70.0))
    # Env may pass "0"/"1" strings — bool("0") is True in Python.
    _auto_raw = ginc_params.get("hap_qc_auto_select", True)
    if isinstance(_auto_raw, str):
        auto_select = _auto_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        auto_select = bool(_auto_raw)
    _ru_raw = ginc_params.get("hap_qc_random_unmask_to_target", True)
    if isinstance(_ru_raw, str):
        random_unmask = _ru_raw.strip().lower() in ("1", "true", "yes", "on")
    else:
        random_unmask = bool(_ru_raw)
    unmask_seed = ginc_params.get("hap_qc_random_unmask_seed", None)

    baseline_kwargs = _hap_qc_kwargs_from_preset(
        ginc_params, HAP_QC_BASELINE_PRESET, apply_ginc_overrides=True
    )
    if verbose:
        print(
            "qc QC: computing baseline mask "
            f"(auto_select={int(auto_select)}; Ideal emit-only may disable tiers)",
            flush=True,
        )
    qc_mask, pct = _hap_qc_mask_and_reliable_pct(
        norm_data_x, R_sml, AF, M_imputed, M_chip, baseline_kwargs, device, tool_suspicion
    )
    chosen_name = "baseline"
    chosen_kwargs = baseline_kwargs

    if verbose:
        print(
            f"qc QC auto-select: baseline {pct:.2f}% reliable "
            f"(target>={target_pct:.0f}%).",
            flush=True,
        )

    if not auto_select or pct >= target_pct:
        qc_mask, pct, chosen_name, chosen_kwargs = _maybe_random_unmask_qc(
            qc_mask, pct, chosen_name, chosen_kwargs, target_pct, M_imputed,
            random_unmask, unmask_seed, verbose,
        )
        return qc_mask, pct, chosen_name, chosen_kwargs

    best_mask, best_pct, best_name, best_kwargs = qc_mask, pct, chosen_name, chosen_kwargs
    for tier in HAP_QC_TIGHTER_PRESETS:
        tier_kwargs = _hap_qc_kwargs_from_preset(ginc_params, tier, apply_ginc_overrides=False)
        tier_mask, tier_pct = _hap_qc_mask_and_reliable_pct(
            norm_data_x, R_sml, AF, M_imputed, M_chip, tier_kwargs, device, tool_suspicion
        )
        if verbose:
            print(f"qc QC auto-select: {tier['name']} {tier_pct:.2f}% reliable.")
        if tier_pct > best_pct:
            best_mask, best_pct, best_name, best_kwargs = tier_mask, tier_pct, tier["name"], tier_kwargs
        if tier_pct >= target_pct:
            tier_mask, tier_pct, tier_name, tier_kwargs = _maybe_random_unmask_qc(
                tier_mask, tier_pct, tier["name"], tier_kwargs, target_pct, M_imputed,
                random_unmask, unmask_seed, verbose,
            )
            return tier_mask, tier_pct, tier_name, tier_kwargs

    if verbose and best_pct < target_pct:
        print(
            f"qc QC auto-select: no preset reached {target_pct:.0f}% — "
            f"using best={best_name} at {best_pct:.2f}%."
        )
    best_mask, best_pct, best_name, best_kwargs = _maybe_random_unmask_qc(
        best_mask, best_pct, best_name, best_kwargs, target_pct, M_imputed,
        random_unmask, unmask_seed, verbose,
    )
    return best_mask, best_pct, best_name, best_kwargs


def _select_hap_qc_mask_theory(
    norm_data_x,
    R_sml,
    AF,
    M_imputed,
    M_chip,
    ginc_params,
    device,
    verbose=True,
    tool_suspicion=None,
    mask_mode="theory_topk",
):
    """Top-β budget mask; ignores reliable% target and random unmask.

    Optional AF==0 prior (``hap_qc_use_af_prior``): Q = top-β(tool/copy)
    ∪ {target AF==0} on imputed \\ chip.
    """
    baseline_kwargs = _hap_qc_kwargs_from_preset(
        ginc_params, HAP_QC_BASELINE_PRESET, apply_ginc_overrides=True
    )
    beta = _normalize_theory_beta(
        float(ginc_params.get("hap_qc_theory_beta", 0.10))
    )
    copy_lambda = float(ginc_params.get("hap_qc_copy_lambda", 1.0))
    if mask_mode == "tool_topk":
        copy_lambda = 0.0
    copy_mode = str(ginc_params.get("hap_qc_copy_mode", "hard"))
    per_hap = bool(ginc_params.get("hap_qc_theory_per_haplotype", True))
    consensus_margin = float(
        ginc_params.get("hap_qc_consensus_margin", baseline_kwargs["consensus_margin"])
    )
    score_floor = float(ginc_params.get("hap_qc_theory_score_floor", 0.0))
    force_fill = bool(ginc_params.get("hap_qc_theory_force_fill", False))
    tool_only = bool(ginc_params.get("hap_qc_tool_confidence_only", False))
    # Theory historically ignored AF; only gate on AF==0 when explicitly enabled
    # (GINC.__init__ setdefaults hap_qc_use_af_prior=True for Ideal).
    if "hap_qc_use_af_prior" in ginc_params:
        _ua = ginc_params["hap_qc_use_af_prior"]
        if isinstance(_ua, str):
            use_af = _ua.strip().lower() in ("1", "true", "yes", "on")
        else:
            use_af = bool(_ua)
    else:
        use_af = False
    af_min_ref = float(
        ginc_params.get(
            "hap_qc_af_prior_min_ref_alt",
            baseline_kwargs.get("af_prior_min_ref_alt", 0.0),
        )
        or 0.0
    )

    hap_suspicion = None
    if tool_suspicion is None:
        if tool_only:
            # Match ginc.py warning: no VCF/sidecar → empty refine mask.
            qc_mask = torch.zeros_like(norm_data_x)
            pct = 100.0
            chosen_kwargs = dict(baseline_kwargs)
            chosen_kwargs.update(
                {
                    "mask_mode": mask_mode,
                    "hap_qc_theory_beta": beta,
                    "empty_reason": "tool_confidence_only_without_tool",
                    "beta_effective": 0.0,
                    "n_eligible": int(
                        ((M_imputed > 0.5) & (M_chip <= 0.5)).sum().item()
                    ),
                    "n_Q": 0,
                    "use_af_prior": use_af,
                }
            )
            if verbose:
                print(
                    f"qc QC theory mask ({mask_mode}): empty — "
                    "hap_qc_tool_confidence_only without impute confidence."
                )
            return qc_mask, pct, f"{mask_mode}_empty", chosen_kwargs
        qc = ImputeHaplotypeQC(**baseline_kwargs)
        hap_suspicion = qc.haplotype_suspicion(norm_data_x, R_sml)

    qc_mask, score_S, s_tool, s_copy = build_theory_refine_mask(
        norm_data_x,
        R_sml,
        M_imputed,
        M_chip,
        tool_suspicion=tool_suspicion,
        hap_suspicion=hap_suspicion,
        copy_mode=copy_mode,
        copy_lambda=copy_lambda,
        beta=beta,
        per_haplotype=per_hap,
        consensus_margin=consensus_margin,
        score_floor=score_floor,
        force_fill=force_fill,
        AF=AF,
        use_af_prior=use_af,
        af_prior_min_ref_alt=af_min_ref,
    )
    qc_mask = torch.clamp(qc_mask - M_chip.to(device=device, dtype=qc_mask.dtype), 0.0, 1.0)
    total = qc_mask.numel()
    pct = (torch.sum(qc_mask == 0).item() / total) * 100.0 if total else 100.0

    eligible = (M_imputed > 0.5) & (M_chip <= 0.5)
    n_elig = int(eligible.sum().item())
    n_q = int((qc_mask > 0.5).sum().item())
    beta_eff = (n_q / n_elig) if n_elig > 0 else 0.0
    mean_s_on_q = float(score_S[qc_mask > 0.5].mean().item()) if n_q > 0 else 0.0
    mean_tool_on_q = float(s_tool[qc_mask > 0.5].mean().item()) if n_q > 0 else 0.0
    mean_tool_all = float(s_tool[eligible].mean().item()) if n_elig > 0 else 0.0
    n_af0 = 0
    if use_af and AF is not None:
        af_vec = torch.as_tensor(AF, device=device).view(-1)
        n_af0 = int((af_vec == 0.0).sum().item())

    chosen_kwargs = dict(baseline_kwargs)
    chosen_kwargs.update(
        {
            "mask_mode": mask_mode,
            "hap_qc_theory_beta": beta,
            "hap_qc_copy_lambda": copy_lambda,
            "hap_qc_copy_mode": copy_mode,
            "hap_qc_theory_per_haplotype": per_hap,
            "hap_qc_theory_score_floor": score_floor,
            "hap_qc_theory_force_fill": force_fill,
            "beta_effective": beta_eff,
            "mean_score_on_Q": mean_s_on_q,
            "mean_tool_on_Q": mean_tool_on_q,
            "mean_tool_eligible": mean_tool_all,
            "n_eligible": n_elig,
            "n_Q": n_q,
            "use_af_prior": use_af,
            "n_af0_sites": n_af0,
        }
    )
    chosen_name = mask_mode
    if verbose:
        af_note = (
            f", AF==0∪tool ({n_af0} AF==0 sites)" if use_af else ", AF==0 prior off"
        )
        print(
            f"qc QC theory mask ({mask_mode}): β={beta:.3f} (eff={beta_eff:.3f}), "
            f"λ_c={copy_lambda:.3f}, copy={copy_mode}, floor={score_floor:.3f}, "
            f"|Q|={n_q}/{n_elig} eligible, {pct:.2f}% reliable cells, "
            f"mean S on Q={mean_s_on_q:.4f}, mean s_tool Q/elig="
            f"{mean_tool_on_q:.4f}/{mean_tool_all:.4f}{af_note}."
        )
        if beta_eff > max(beta * 1.5, beta + 0.05) and n_elig > 0:
            print(
                f"qc QC WARNING: beta_effective={beta_eff:.3f} >> β={beta:.3f} "
                "(check hap_qc_theory_beta; values>1 are treated as percent)."
            )
        if n_q > 0 and mean_tool_on_q + 1e-6 < mean_tool_all:
            print(
                "qc QC WARNING: mean s_tool on Q < mean on eligible — "
                "possible inverted confidence (high=good) used as suspicion."
            )
    return qc_mask, pct, chosen_name, chosen_kwargs


def _maybe_random_unmask_qc(
    qc_mask, pct, chosen_name, chosen_kwargs, target_pct, M_imputed,
    random_unmask, unmask_seed, verbose,
):
    if not random_unmask or pct >= target_pct:
        return qc_mask, pct, chosen_name, chosen_kwargs

    updated_mask, new_pct, n_unmasked = _random_unmask_qc_to_target(
        qc_mask,
        target_pct,
        eligible_mask=M_imputed,
        seed=unmask_seed,
    )
    if n_unmasked <= 0:
        if verbose:
            print(
                f"qc QC random unmask: no eligible masked cells — "
                f"stays at {pct:.2f}% reliable (target>={target_pct:.0f}%)."
            )
        return qc_mask, pct, chosen_name, chosen_kwargs

    suffix = f"+random_unmask({n_unmasked})"
    new_name = f"{chosen_name}{suffix}"
    if verbose:
        print(
            f"qc QC random unmask: cleared {n_unmasked} cells "
            f"{pct:.2f}% -> {new_pct:.2f}% reliable (target>={target_pct:.0f}%)."
        )
    return updated_mask, new_pct, new_name, chosen_kwargs


def masked_soft_mse(pred, target, mask, eps=1e-8):
    """Mean squared error on masked cells (soft alleles in [0,1])."""
    w = mask.float()
    denom = torch.clamp(w.sum(), min=eps)
    return ((pred - target) ** 2 * w).sum() / denom


# Cross-Attention for Reference Panel
# Read a vcf file
def read_vcf(vcf_path):
    with open(vcf_path, "rt") as ifile:
          for line in ifile:
            if line.startswith("#CHROM"):
                  vcf_names = [x for x in line.split('\t')]
                  break
    ifile.close()
    data = pd.read_csv(vcf_path, comment='#', sep="\s+", header=None, names=vcf_names)
    return data

class AdvancedHaplotypeClustering:
    """
    Experimental class for advanced, high-performance clustering methods.
    Does not modify legacy LDRepresentativeSelector.
    """
    def __init__(self, device="cpu"):
        self.device = torch.device(device) if isinstance(device, str) else device

    @staticmethod
    def select_best(samples, centers):
        """Standard selection logic."""
        dists = torch.cdist(samples, centers)
        closest_idx = torch.argmin(dists, dim=1)
        return centers[closest_idx]

def save_vcf(data, output_VCF, header):
    """Save a DataFrame as a VCF file using an existing header."""

    # Ensure header ends with newline
    if not header.endswith("\n"):
        header += "\n"

    # Write header
    with open(output_VCF, 'w') as vcf:
        vcf.write(header)

    # Append body without adding column names again
    data.to_csv(output_VCF, sep="\t", mode='a', index=False, header=False)