
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

# Lazy-load hmm_forward to avoid unintended CUDA context initialization
_hmm_forward_cached = None

def get_hmm_forward():
    global _hmm_forward_cached
    if _hmm_forward_cached is not None:
        return _hmm_forward_cached
    
    try:
        import sys
        import os
        # Use absolute or relative path correctly
        sys.path.append(os.path.join(os.path.dirname(__file__), "..", "hmm_cuda"))
        import hmm_forward
        _hmm_forward_cached = hmm_forward
        return _hmm_forward_cached
    except ImportError:
        _hmm_forward_cached = "FAILED"
        return None


def _hmm_forward_module():
    """CUDA extension module, or None when it is unavailable.

    get_hmm_forward() caches the sentinel string "FAILED", so a bare
    `is not None` test passes on every call after the first failed import.
    """
    mod = get_hmm_forward()
    if mod is None or mod == "FAILED":
        return None
    return mod

from torch.autograd import Function
import torch
import math


class HMMFunction(Function):
    @staticmethod
    def forward(ctx, log_emission, log_T_all, log_alpha_init):
        mod = _hmm_forward_module()
        if mod is None:
            raise RuntimeError("hmm_forward module not found. Check CUDA extensions.")
        log_alpha = mod.forward(
            log_emission, log_T_all, log_alpha_init
        )[0]  # (B, D, K)

        ctx.save_for_backward(log_alpha, log_T_all)
        return log_alpha

    @staticmethod
    def _backward_dense_python(log_alpha, log_T_all, grad_log_alpha, need_grad_emission,
                               need_grad_log_T):
        """Dense-transition HMM backward on GPU/CPU (reference implementation)."""
        B, D, K = log_alpha.shape
        grad_emission_bdk = torch.zeros_like(log_alpha) if need_grad_emission else None
        need_grad_log_T = True
        grad_log_T_all = torch.zeros_like(log_T_all) if need_grad_log_T else None
        g = grad_log_alpha.contiguous().clone()

        for j in range(D - 1, 0, -1):
            grad_curr = g[:, j, :]
            if need_grad_emission:
                grad_emission_bdk[:, j, :] += grad_curr

            alpha_prev = log_alpha[:, j - 1, :]
            log_T = log_T_all[j - 1]
            logits = alpha_prev.unsqueeze(2) + log_T.unsqueeze(0)
            trans_prob = torch.softmax(logits, dim=1)
            if need_grad_log_T:
                grad_log_T_all[j - 1] += torch.einsum("bt,bit->it", grad_curr, trans_prob)
            grad_prev = torch.einsum("bt,bit->bi", grad_curr, trans_prob)
            g[:, j - 1, :] += grad_prev

        if need_grad_emission:
            grad_emission_bdk[:, 0, :] += g[:, 0, :]
            grad_log_emission = grad_emission_bdk.permute(0, 2, 1).contiguous()
        else:
            grad_log_emission = None

        return grad_log_emission, grad_log_T_all

    @staticmethod
    def backward(ctx, grad_log_alpha):
        need_grad_emission = ctx.needs_input_grad[0]
        need_grad_log_T = ctx.needs_input_grad[1]

        log_alpha, log_T_all = ctx.saved_tensors
        # log_alpha: (B, D, K), log_T_all: (D-1, K, K)

        mod = get_hmm_forward()
        use_cuda_bw = (
            mod is not None
            and mod != "FAILED"
            and hasattr(mod, "backward")
            and grad_log_alpha.is_cuda
            and log_alpha.is_cuda
            and log_T_all.is_cuda
        )
        if use_cuda_bw:
            try:
                outs = mod.backward(
                    log_alpha,
                    log_T_all,
                    grad_log_alpha.contiguous(),
                    bool(need_grad_emission),
                    bool(need_grad_log_T),
                )
                grad_log_emission = outs[0] if need_grad_emission else None
                grad_log_T_all = outs[1] if need_grad_log_T else None
                return grad_log_emission, grad_log_T_all, None
            except Exception as exc:
                print(f"HMM CUDA backward failed ({exc}); falling back to Python BPTT.")

        return (
            *HMMFunction._backward_dense_python(
                log_alpha,
                log_T_all,
                grad_log_alpha,
                need_grad_emission,
                need_grad_log_T,
            ),
            None,
        )

    '''
    def forward(ctx, log_emission, log_T_all, log_alpha_init):
        ctx.save_for_backward(log_emission, log_T_all, log_alpha_init)
        # out = hmm_forward.forward(log_emission, log_T_all, log_alpha_init)[0]  # shape [B]
        loglik, log_alpha = hmm_forward.forward(log_emission, log_T_all, log_alpha_init)
        return loglik, log_alpha

    @staticmethod
    def backward(ctx, grad_loglik, grad_log_alpha):
        log_emission, log_T_all, log_alpha_init = ctx.saved_tensors
        B, k = log_alpha_init.shape
        d = log_emission.shape[2]

        # Recompute forward path for gradient
        log_alpha = log_alpha_init
        grad_log_emission = torch.zeros_like(log_emission)

        for j in range(d - 1):
            log_T = log_T_all[j]  # [k, k]
            log_trans = log_alpha.unsqueeze(2) + log_T.unsqueeze(0)  # [B, k, k]
            log_alpha = torch.logsumexp(log_trans, dim=1) + log_emission[:, :, j + 1]
            norm = torch.logsumexp(log_alpha, dim=1, keepdim=True)
            grad_log_emission[:, :, j + 1] = grad_output.view(-1, 1) * torch.exp(log_alpha - norm)

        # First position gradient
        norm0 = torch.logsumexp(log_alpha_init, dim=1, keepdim=True)
        grad_log_emission[:, :, 0] = grad_output.view(-1, 1) * torch.exp(log_alpha_init - norm0)

        return grad_log_emission, None, None
    '''
    
    '''
    def backward(ctx, grad_loglik, grad_log_alpha):
        """
        grad_loglik: [B, D]
        grad_log_alpha: ignored
        """
        log_emission, log_T_all, log_alpha_init = ctx.saved_tensors
        B, k = log_alpha_init.shape
        d = log_emission.shape[2]

        log_alpha = log_alpha_init
        grad_log_emission = torch.zeros_like(log_emission)

        # j = 0
        norm0 = torch.logsumexp(log_alpha_init, dim=1, keepdim=True)  # [B,1]
        posterior0 = torch.exp(log_alpha_init - norm0)               # [B,k]
        grad_log_emission[:, :, 0] = (
            grad_loglik[:, 0].unsqueeze(1) * posterior0
        )

        # j = 1..D-1
        for j in range(d - 1):
            log_T = log_T_all[j]                                     # [k,k]
            log_trans = log_alpha.unsqueeze(2) + log_T.unsqueeze(0) # [B,k,k]

            log_alpha = (
                torch.logsumexp(log_trans, dim=1)
                + log_emission[:, :, j + 1]
            )                                                        # [B,k]

            norm = torch.logsumexp(log_alpha, dim=1, keepdim=True)   # [B,1]
            posterior = torch.exp(log_alpha - norm)                  # [B,k]

            grad_log_emission[:, :, j + 1] = (
                grad_loglik[:, j + 1].unsqueeze(1) * posterior
            )

        return grad_log_emission, None, None
        '''

class HMMAlphaFunction(Function):
    """Li-Stephens structured alpha messages: O(K) per locus, no KxK table.

    Algebraically identical to the dense HMMFunction path for
    T = jump * ones(K,K) + stay * I. Prefer this whenever the CUDA
    extension exposes alpha_forward / alpha_backward.
    """

    @staticmethod
    def forward(ctx, log_emission, log_stay, log_jump, log_alpha_init):
        mod = _hmm_forward_module()
        if mod is None or not hasattr(mod, "alpha_forward"):
            raise RuntimeError(
                "hmm_forward module has no alpha_forward. Rebuild the CUDA "
                "extension in src/hmm_cuda."
            )
        log_alpha = mod.alpha_forward(
            log_emission.contiguous(),
            log_stay.contiguous(),
            log_jump.contiguous(),
            log_alpha_init.contiguous(),
        )[0]
        ctx.save_for_backward(log_emission, log_alpha, log_stay, log_jump)
        return log_alpha

    @staticmethod
    def backward(ctx, grad_log_alpha):
        log_emission, log_alpha, log_stay, log_jump = ctx.saved_tensors
        need_grad_rate = ctx.needs_input_grad[1] or ctx.needs_input_grad[2]

        mod = _hmm_forward_module()
        outs = mod.alpha_backward(
            log_emission,
            log_alpha,
            log_stay,
            log_jump,
            grad_log_alpha.contiguous(),
            bool(need_grad_rate),
        )

        grad_emission = outs[0] if ctx.needs_input_grad[0] else None
        grad_stay = outs[1] if ctx.needs_input_grad[1] else None
        grad_jump = outs[2] if ctx.needs_input_grad[2] else None
        grad_init = outs[3] if ctx.needs_input_grad[3] else None
        return grad_emission, grad_stay, grad_jump, grad_init


class HMMBetaFunction(Function):
    """ Backward messages of the Li-Stephens HMM in a single CUDA launch.

    The python fallback in CopyingHMM._backward_messages walks the loci one by
    one, which costs a few kernel launches per locus. This fuses the whole
    sweep, and its gradient covers both the emission table and the per-interval
    log_stay / log_jump so the genetic-map step keeps working.
    """

    @staticmethod
    def forward(ctx, log_emission, log_stay, log_jump):
        mod = _hmm_forward_module()
        if mod is None or not hasattr(mod, "beta_forward"):
            raise RuntimeError(
                "hmm_forward module has no beta_forward. Rebuild the CUDA "
                "extension in src/hmm_cuda."
            )
        log_beta = mod.beta_forward(
            log_emission.contiguous(),
            log_stay.contiguous(),
            log_jump.contiguous(),
        )[0]
        ctx.save_for_backward(log_emission, log_beta, log_stay, log_jump)
        return log_beta

    @staticmethod
    def backward(ctx, grad_log_beta):
        log_emission, log_beta, log_stay, log_jump = ctx.saved_tensors
        need_grad_rate = ctx.needs_input_grad[1] or ctx.needs_input_grad[2]

        mod = _hmm_forward_module()
        outs = mod.beta_backward(
            log_emission,
            log_beta,
            log_stay,
            log_jump,
            grad_log_beta.contiguous(),
            bool(need_grad_rate),
        )

        grad_emission = outs[0] if ctx.needs_input_grad[0] else None
        grad_stay = outs[1] if ctx.needs_input_grad[1] else None
        grad_jump = outs[2] if ctx.needs_input_grad[2] else None
        return grad_emission, grad_stay, grad_jump


class HMMWrapper(nn.Module):
    def forward(self, log_emission, log_T_all, log_alpha_init):
        return HMMFunction.apply(log_emission, log_T_all, log_alpha_init)

def _inv_softplus(y, eps=1e-8):
    """Stable inverse of softplus: returns x such that softplus(x) == y."""
    y = torch.clamp(y, min=eps)
    # For large y, softplus(x) ~ x; for small y, use log(exp(y)-1) via expm1.
    return torch.where(y > 20.0, y, torch.log(torch.expm1(y)))


# Fixed Gaussian emission variance when learnable_sigma=False (not sigma=sqrt(1/2)).
FIXED_EMISSION_VARIANCE = 0.5
_FIXED_LOG_NORM = -0.5 * math.log(math.pi * FIXED_EMISSION_VARIANCE)

# Effective population size in the Li-Stephens jump probability.
DEFAULT_NE = 10000


class CopyingHMM(nn.Module):
    """HMM over copying states with three parameterization modes for
    recombination rates (shape `(d - 1,)`):

    * ``learn_mask is None and not learnable_r``: fully fixed (buffer).
    * ``learn_mask is None and learnable_r``: fully learnable via softplus.
    * ``learn_mask is not None``: hybrid mode; entries where
      ``learn_mask == 0`` are kept at the provided raw value, entries where
      ``learn_mask == 1`` are learned via softplus-parameterized free entries.
    """

    def __init__(self, k, d, recombination_rate=None,
                 learnable_r=False, learn_mask=None,
                 sigma=None, learnable_sigma=False, sigma_min=1e-8):
        super().__init__()
        self.k = k  # number of haplotypes
        self.d = d  # number of loci
        self.sigma_min = float(sigma_min)

        if learn_mask is not None:
            if recombination_rate is None:
                raise ValueError(
                    "recombination_rate must be provided when learn_mask is set"
                )
            r_init = recombination_rate.detach().clone().float()
            mask = learn_mask.detach().to(
                dtype=r_init.dtype, device=r_init.device
            ).clone()
            if mask.shape != r_init.shape:
                raise ValueError(
                    f"learn_mask shape {tuple(mask.shape)} must match "
                    f"recombination_rate shape {tuple(r_init.shape)}"
                )
            self.register_buffer("_gm_fixed", r_init)
            self.register_buffer("_learn_mask", mask)
            self._gm_free_raw = nn.Parameter(_inv_softplus(r_init))
        elif learnable_r:
            if recombination_rate is not None:
                init_val = recombination_rate.detach().clone().float()
            else:
                init_val = torch.full((d - 1,), 0.01)
            self.register_buffer("_gm_fixed", torch.zeros_like(init_val))
            self.register_buffer("_learn_mask", torch.ones_like(init_val))
            self._gm_free_raw = nn.Parameter(_inv_softplus(init_val))
        else:
            if recombination_rate is None:
                raise ValueError(
                    "recombination_rate must be provided in fixed mode"
                )
            r_init = recombination_rate.detach().clone()
            self.register_buffer("_gm_fixed", r_init)
            self.register_buffer("_learn_mask", torch.zeros_like(r_init))
            self.register_parameter("_gm_free_raw", None)

        self.learnable_emission_sigma = learnable_sigma
        if learnable_sigma:
            if sigma is None:
                sigma = math.sqrt(FIXED_EMISSION_VARIANCE)
            sigma_init = torch.as_tensor(
                sigma, dtype=torch.float32, device=self._gm_fixed.device
            )
            sigma_init = sigma_init.expand(d).clone()
            sigma_init = torch.clamp(sigma_init, min=1e-6)
            self._sigma_raw = nn.Parameter(_inv_softplus(sigma_init))
            self.register_buffer("_sigma_fixed", torch.zeros_like(sigma_init))
        else:
            self.register_parameter("_sigma_raw", None)
            self.register_buffer("_sigma_fixed", torch.zeros(0))

    @property
    def recombination_rate(self):
        """Effective recombination rate tensor of shape ``(d - 1,)``."""
        if self._gm_free_raw is None:
            return self._gm_fixed
        free = F.softplus(self._gm_free_raw)
        return (
            self._gm_fixed * (1.0 - self._learn_mask) + free * self._learn_mask
        )

    @property
    def emission_sigma(self):
        """Effective per-locus sigma; only defined when learnable_emission_sigma."""
        if not self.learnable_emission_sigma:
            raise RuntimeError(
                "emission_sigma is undefined in fixed-variance mode "
                f"(variance={FIXED_EMISSION_VARIANCE})."
            )
        return F.softplus(self._sigma_raw) + 1e-6

    def free_parameters(self):
        """Yields only the trainable recombination parameters (if any).

        Convenient for building optimizers with a dedicated parameter group
        for the HMM's free recombination entries.
        """
        if self._gm_free_raw is not None:
            yield self._gm_free_raw

    def sigma_parameters(self):
        """Yields trainable sigma parameter (if enabled)."""
        if self._sigma_raw is not None:
            yield self._sigma_raw

    def _log_emission(self, H, hy_batch, detach_sigma=False):
        """Per-state log emission, shape [B, k, d].

        ``detach_sigma`` cuts the gradient path to the emission scale. Any loss
        that rewards a sharp posterior can otherwise be reduced by shrinking
        sigma, which sharpens every posterior without changing ``hy_batch``.
        """
        hy_exp = hy_batch.unsqueeze(1)  # [B, 1, d]

        # Support both [k, d] and [B, k, d] for H
        if H.dim() == 2:
            H_exp = H.unsqueeze(0)  # [1, k, d]
        else:
            H_exp = H  # [B, k, d]

        diff = hy_exp - H_exp
        if not self.learnable_emission_sigma:
            # log N(y|R_k; var=1/2) = -(y-R_k)^2 - 0.5*log(2*pi*var)
            return -(diff ** 2) + _FIXED_LOG_NORM

        sigma_t = self.emission_sigma
        if detach_sigma:
            sigma_t = sigma_t.detach()
        sigma_t = sigma_t.to(dtype=hy_exp.dtype, device=hy_exp.device)
        # Floor sigma so entropy constraints cannot collapse the Gaussian and
        # send Inf/NaN gradients into the generator through (diff/sigma)^2.
        sigma_t = torch.clamp(sigma_t, min=self.sigma_min)
        return (
            -0.5 * (diff / sigma_t) ** 2
            - torch.log(sigma_t)
            - 0.5 * math.log(2.0 * math.pi)
        )

    def _transition_scalars(self, detach_rate=False, n_e=DEFAULT_NE):
        """Li-Stephens stay/jump probabilities per interval, both shape [d-1].

        ``detach_rate`` blocks the second shortcut available to an entropy-style
        loss: lowering r raises stay, which makes the posterior persist and its
        entropy fall without the observation improving.
        """
        r = self.recombination_rate
        if detach_rate:
            r = r.detach()
        r = torch.clamp(r, min=1e-8)  # [d-1]
        stay = torch.exp(-4 * n_e * r / self.k)  # [d-1]
        jump = (1 - stay) / self.k  # [d-1]
        return stay, jump

    def _forward_messages(self, log_emission, stay, jump, use_kernel=True):
        """log alpha_{k,j} = log p(s_j = k, y_<=j), shape [B, d, k].

        Prefer structured O(K) CUDA ``hmm_alpha_forward_kernel`` via
        ``HMMAlphaFunction`` / ``alpha_forward``. Fall back to dense
        ``HMMFunction`` (``log_T_all`` [d-1,K,K]) for older extensions, then
        to the Python O(K) loop.
        """
        device = log_emission.device
        B, k, d = log_emission.shape

        log_alpha_init = torch.log(
            torch.ones((B, k), device=device, dtype=log_emission.dtype) / k
        )

        log_stay = torch.log(torch.clamp(stay, min=1e-12))
        log_jump = torch.log(torch.clamp(jump, min=1e-12))

        mod = _hmm_forward_module() if use_kernel else None
        if (
            mod is not None
            and hasattr(mod, "alpha_forward")
            and log_emission.is_cuda
            and log_emission.dtype == torch.float32
        ):
            return HMMAlphaFunction.apply(
                log_emission, log_stay, log_jump, log_alpha_init
            )

        if mod is not None and log_emission.is_cuda:
            # Legacy dense path: hmm_forward_alpha_kernel (mod.forward).
            diag_mask = torch.eye(k, device=device)  # [k, k]
            off_diag_mask = 1.0 - diag_mask
            stay_v = stay.view(-1, 1, 1)  # [d-1, 1, 1]
            jump_v = jump.view(-1, 1, 1)  # [d-1, 1, 1]
            T_all = jump_v * off_diag_mask + (stay_v + jump_v) * diag_mask  # [d-1, k, k]
            T_all = torch.clamp(T_all, min=1e-10)
            log_T_all = torch.log(T_all)  # [d-1, k, k]

            return HMMFunction.apply(
                log_emission.contiguous(),
                log_T_all.contiguous(),
                log_alpha_init.contiguous(),
            )

        # store per-locus likelihood matching GPU output shape (B, D, K)
        log_alpha_all = torch.zeros((B, d, k), device=device, dtype=log_emission.dtype)

        # locus 0
        log_alpha = log_alpha_init + log_emission[:, :, 0]
        log_alpha_all[:, 0, :] = log_alpha

        for j in range(d - 1):
            # Transition using O(K) trick for Li & Stephens model
            # Transition: alpha_next[t] = alpha_prev[t]*stay_j + sum(alpha_prev)*jump_j
            log_sum_alpha = torch.logsumexp(log_alpha, dim=1, keepdim=True)

            # logsumexp for numerical stability
            m1 = log_alpha + log_stay[j]
            m2 = log_sum_alpha + log_jump[j]
            log_alpha = torch.logsumexp(torch.stack([m1, m2.expand_as(m1)], dim=0), dim=0)

            # Emission
            log_alpha = log_alpha + log_emission[:, :, j + 1]
            log_alpha_all[:, j + 1, :] = log_alpha

        return log_alpha_all

    def _backward_messages(self, log_emission, stay, jump, use_kernel=True):
        """log beta_{k,j} = log p(y_>j | s_j = k), shape [B, d, k].

        Same O(K) structure as the forward pass. With u_{k,j+1} = e_{k,j+1}
        beta_{k,j+1}, the Li-Stephens transition gives
        beta_{k,j} = stay_j * u_{k,j+1} + jump_j * sum_k' u_{k',j+1}.
        Note the emission of locus j+1 enters before the transition here,
        whereas the forward pass applies it after.
        """
        device = log_emission.device
        B, k, d = log_emission.shape

        log_stay = torch.log(torch.clamp(stay, min=1e-12))
        log_jump = torch.log(torch.clamp(jump, min=1e-12))

        mod = _hmm_forward_module() if use_kernel else None
        if (
            mod is not None
            and hasattr(mod, "beta_forward")
            and log_emission.is_cuda
            and log_emission.dtype == torch.float32
        ):
            return HMMBetaFunction.apply(log_emission, log_stay, log_jump)

        log_beta = torch.zeros((B, k), device=device, dtype=log_emission.dtype)
        reversed_messages = [log_beta]

        for j in range(d - 2, -1, -1):
            log_u = log_emission[:, :, j + 1] + log_beta
            log_sum_u = torch.logsumexp(log_u, dim=1, keepdim=True)

            m1 = log_u + log_stay[j]
            m2 = log_sum_u + log_jump[j]
            log_beta = torch.logsumexp(torch.stack([m1, m2.expand_as(m1)], dim=0), dim=0)
            reversed_messages.append(log_beta)

        return torch.stack(reversed_messages[::-1], dim=1)

    def forward(self, H, hy_batch, detach_sigma=False, detach_rate=False, log_emission=None):
        """
        H: reference haplotypes (shape: [k, d] or [B, k, d])
        hy_batch: novel haplotypes (shape: [B, d])
        log_emission: optional external table (B, K, D). When set, skips
            Gaussian ``_log_emission`` (used by attention emission in ginc.py).
            Pass None to restore the historical Gaussian path.
        Return: forward messages log alpha (shape: [B, d, k])
        """
        # --- Legacy Gaussian emission (kept intact; used when log_emission is None) ---
        # log_emission = self._log_emission(H, hy_batch, detach_sigma=detach_sigma)
        if log_emission is None:
            log_emission = self._log_emission(H, hy_batch, detach_sigma=detach_sigma)
        stay, jump = self._transition_scalars(detach_rate=detach_rate)
        use_kernel = log_emission.is_cuda
        return self._forward_messages(log_emission, stay, jump, use_kernel=use_kernel)

    def forward_backward(
        self, H, hy_batch, detach_sigma=False, detach_rate=False, log_emission=None
    ):
        """Forward and backward messages sharing one emission table.

        Returns ``(log_alpha, log_beta)``, both [B, d, k]. The smoothed posterior
        is ``softmax(log_alpha + log_beta)`` over the state axis, which equals
        p(s_j = k | y_1:d) instead of the forward-only p(s_j = k | y_<=j).

        Alpha and beta both prefer structured O(K) CUDA kernels
        (``alpha_forward`` / ``beta_forward``) when available; otherwise
        dense alpha or Python O(K) loops.

        ``log_emission`` optional (B, K, D): when provided, Gaussian
        ``_log_emission`` is not called (see ``forward``).
        """
        # --- Legacy Gaussian emission (kept intact; used when log_emission is None) ---
        # log_emission = self._log_emission(H, hy_batch, detach_sigma=detach_sigma)
        if log_emission is None:
            log_emission = self._log_emission(H, hy_batch, detach_sigma=detach_sigma)
        stay, jump = self._transition_scalars(detach_rate=detach_rate)
        use_kernel = log_emission.is_cuda
        log_alpha = self._forward_messages(
            log_emission, stay, jump, use_kernel=use_kernel
        )
        log_beta = self._backward_messages(
            log_emission, stay, jump, use_kernel=use_kernel
        )
        return log_alpha, log_beta

# ---------------------- Loss Function ------------------------ #
def hmm_nll_loss(model, H, hy_batch):
    log_alpha = model(H, hy_batch)
    return log_alpha # -model(H, hy_batch).mean()


def hmm_forward_backward(
    model, H, hy_batch, detach_sigma=True, detach_rate=True, log_emission=None
):
    """Forward-backward messages under the gradient policy of the copying constraint.

    Both the emission scale and the recombination rate are detached by default,
    so a loss built on the resulting posterior can only be lowered by changing
    ``hy_batch``. Pass ``detach_rate=False`` from the genetic-map step, where r
    is the quantity being optimized.

    ``log_emission`` optional (B, K, D) overrides Gaussian ``_log_emission``.
    """
    return model.forward_backward(
        H,
        hy_batch,
        detach_sigma=detach_sigma,
        detach_rate=detach_rate,
        log_emission=log_emission,
    )