import os
import time
from typing import Optional

import torch

# ========================= PBWT vectorized =========================
def pad_rep_haps_to_k(parts, k_max=None, return_k_real=False):
    """Align (T,K,D) batches on K before cat (local-union K varies by batch).

    Pads by repeating the last donor column (no new panel hap). Truncates if
    a part somehow exceeds ``k_max``.

    Soft Prefer-DS: duplicate pad columns steal γ mass. Callers should stamp
    ``_pbwt_rep_k_real`` / ``_pbwt_rep_k_pad`` and mask pad slots in LS emit
    (see ``_mask_pbwt_pad_emit``). With ``return_k_real=True``, also returns
    per-target real K before pad as a length-T long tensor.
    """
    usable = [p for p in parts if p is not None and int(p.numel()) > 0]
    if not usable:
        raise ValueError("pad_rep_haps_to_k: empty parts")
    if k_max is None:
        k_max = max(int(p.shape[1]) for p in usable)
    k_max = max(1, int(k_max))
    out = []
    k_reals = []
    for p in usable:
        k = int(p.shape[1])
        t = int(p.shape[0])
        k_reals.append(
            torch.full((t,), k, dtype=torch.long, device=torch.device("cpu"))
        )
        if k == k_max:
            out.append(p)
        elif k < k_max:
            pad = p[:, -1:, ...].expand(-1, k_max - k, *p.shape[2:])
            out.append(torch.cat([p, pad], dim=1))
        else:
            out.append(p[:, :k_max, ...])
            k_reals[-1].fill_(k_max)
    if return_k_real:
        return out, torch.cat(k_reals, dim=0), k_max
    return out


def merge_ld_block_topk_ids(
    ids_list, k_max=None, return_k_real=False, primary_cap=None
):
    """Merge per-LD-block TopK hap IDs into one (T,K) panel.

    Soft Prefer-DS needs true panel haplotypes across SNPs. Allele-padding
    unequal block K then cat on D builds chimeric states; truncating to min K
    drops rare carriers that only appear in a larger-K block.

    Merge order (unique, capped at ``k_max``):
    1. primary (rank-0) from each block (at most ``primary_cap``),
    2. rank-interleave from each block's tail (union/rare extras),
    3. remaining middle ranks forward.

    Short rows pad by repeating the last id; ``return_k_real=True`` yields
    per-target unique counts before that pad for LS Prefer-DS masking.
    """
    usable = [x for x in ids_list if x is not None and int(x.numel()) > 0]
    if not usable:
        raise ValueError("merge_ld_block_topk_ids: empty ids_list")
    if len(usable) == 1:
        ids = usable[0]
        if k_max is not None and int(k_max) > 0 and int(ids.shape[1]) > int(k_max):
            ids = ids[:, : int(k_max)].contiguous()
        if return_k_real:
            # Unique-then-pad (same as merge_topk_append_unique).
            t0, k0 = int(ids.shape[0]), int(ids.shape[1])
            kr = torch.empty(t0, dtype=torch.long)
            x = ids.detach().to(dtype=torch.int64).cpu()
            for i in range(t0):
                seen = set()
                n = 0
                for j in range(k0):
                    vi = int(x[i, j].item())
                    if vi in seen:
                        break
                    seen.add(vi)
                    n += 1
                kr[i] = max(1, n)
            return ids, kr
        return ids

    T = int(usable[0].shape[0])
    device = usable[0].device
    dtype = usable[0].dtype
    max_k = max(int(x.shape[1]) for x in usable)
    if k_max is None or int(k_max) <= 0:
        k_cap = sum(int(x.shape[1]) for x in usable)
    else:
        k_cap = int(k_max)
    k_cap = max(1, max(k_cap, max_k))
    n_blocks = len(usable)
    if primary_cap is None or int(primary_cap) <= 0:
        n_primary_max = n_blocks
    else:
        n_primary_max = max(1, min(int(primary_cap), n_blocks, k_cap))

    out = torch.empty((T, k_cap), dtype=dtype, device=device)
    k_real = torch.empty(T, dtype=torch.long)
    for t in range(T):
        seen = set()
        merged = []

        def _add(h: int) -> bool:
            if h < 0 or h in seen or len(merged) >= k_cap:
                return False
            seen.add(h)
            merged.append(h)
            return True

        n_pri = 0
        if n_primary_max >= n_blocks:
            primary_idxs = list(range(n_blocks))
        else:
            # Spread primaries across the LD window (do not take only the
            # first N blocks — that starves distal rare sites of chip-agree
            # donors while capping γ dilution).
            primary_idxs = []
            seen_bi = set()
            for i in range(n_primary_max):
                if n_primary_max == 1:
                    bi = n_blocks // 2
                else:
                    bi = int(round(i * (n_blocks - 1) / float(n_primary_max - 1)))
                bi = max(0, min(n_blocks - 1, bi))
                if bi in seen_bi:
                    continue
                seen_bi.add(bi)
                primary_idxs.append(bi)
        for bi in primary_idxs:
            if n_pri >= n_primary_max:
                break
            if _add(int(usable[bi][t, 0].item())):
                n_pri += 1
        # Tail-first: storeRare / union extras sit at the end of each block.
        for off in range(max_k - 1):
            for ids in usable:
                j = int(ids.shape[1]) - 1 - off
                if j < 1:
                    continue
                _add(int(ids[t, j].item()))
            if len(merged) >= k_cap:
                break
        if len(merged) < k_cap:
            for j in range(1, max_k):
                for ids in usable:
                    if j >= int(ids.shape[1]):
                        continue
                    _add(int(ids[t, j].item()))
                if len(merged) >= k_cap:
                    break
        if not merged:
            merged = [0]
        k_real[t] = len(merged)
        while len(merged) < k_cap:
            merged.append(merged[-1])
        out[t] = torch.as_tensor(merged[:k_cap], dtype=dtype, device=device)
    if return_k_real:
        return out, k_real
    return out


def _env_flag(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name, default)
    if raw is None or raw == "":
        return str(default).strip().lower() in ("1", "true", "yes", "on")
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def resolve_pbwt_score_mode(
    chip_mask=None,
    missing_scale: float = 0.0,
    ginc_params=None,
) -> str:
    """Donor score: chip_agree (default with mask) | chip_pbwt | pbwt.

    IMPUTE5/Beagle pick templates on **chip**, not every WGS site. Full-L
    Python PBWT was hour-scale on GAsP (L=5000 × T × H=5008).
    """
    g = ginc_params or {}
    raw = g.get("pbwt_score")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_SCORE", "")
    if raw is not None and str(raw).strip() != "":
        mode = str(raw).strip().lower()
        if mode in ("chip", "agree", "chip_hamming", "ibs"):
            return "chip_agree"
        if mode in ("chip_pbwt", "pbwt_chip"):
            return "chip_pbwt"
        return "pbwt"
    if chip_mask is not None and float(missing_scale) <= 0.0:
        return "chip_agree"
    return "pbwt"


def map_cuda_shards(n_items: int, n_gpu: int, fn):
    """Run ``fn(lo, hi, device)`` on each GPU shard in parallel threads."""
    from concurrent.futures import ThreadPoolExecutor

    step = (int(n_items) + int(n_gpu) - 1) // int(n_gpu)

    def _one(gi: int):
        lo = int(gi) * step
        hi = min(int(n_items), lo + step)
        if lo >= hi:
            return None
        dev = torch.device(f"cuda:{int(gi)}")
        with torch.cuda.device(dev):
            return fn(lo, hi, dev)

    with ThreadPoolExecutor(max_workers=int(n_gpu)) as pool:
        parts = list(pool.map(_one, range(int(n_gpu))))
    return [p for p in parts if p is not None]


def visible_cuda_count(env_name: str = "GINC_PBWT_AGREE_GPUS") -> int:
    """GPUs to shard inside one process.

    Default **1** (current ``set_device``): Alliance ``-num_gpus 4`` already
    runs one chunk worker per card. Using all visible devices from every
    worker would OOM. Set the env only on a single-process job.
    """
    if not torch.cuda.is_available():
        return 0
    n = int(torch.cuda.device_count())
    raw = os.environ.get(env_name, "")
    if raw is None or str(raw).strip() == "":
        return 1 if n > 0 else 0
    return max(0, min(n, int(raw)))


def _chip_agree_gemm(ref_c: torch.Tensor, tgt_c: torch.Tensor, m_c: torch.Tensor):
    """Exact typed 0/1 match counts via two GEMMs: (T,C)@(C,H)."""
    q = (tgt_c >= 0.5).to(dtype=torch.float32)
    r = (ref_c >= 0.5).to(dtype=torch.float32)
    mq = m_c * q
    m1 = m_c * (1.0 - q)
    rt = r.transpose(0, 1).contiguous()
    return mq.matmul(rt) + m1.matmul(1.0 - rt)


def resolve_chip_agree_rare_scale(
    ginc_params=None,
) -> float:
    """Additive rare-gap carrier term on chip_agree TopK (Ideal A/B).

    Env ``GINC_PBWT_CHIP_AGREE_RARE_SCALE``. Unset/0 → off (pure chip IBS).
    Fairwin scale=1 crushed ultra — prefer ``RARE_SLOTS`` instead.
    """
    g = ginc_params or {}
    raw = g.get("pbwt_chip_agree_rare_scale")
    if raw is None or raw == "":
        raw = os.environ.get("GINC_PBWT_CHIP_AGREE_RARE_SCALE", "0")
    if raw is None or str(raw).strip() == "":
        return 0.0
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return 0.0


def resolve_chip_agree_rare_slots(
    ginc_params=None,
    *,
    k: int,
) -> int:
    """Reserve trailing TopK slots for rare-gap carriers (chip core first).

    Env ``GINC_PBWT_CHIP_AGREE_RARE_SLOTS`` wins when set (including ``0``).
    Unset → param, else product default **16**. Caps at ``k-1``.
    """
    g = ginc_params or {}
    env_raw = os.environ.get("GINC_PBWT_CHIP_AGREE_RARE_SLOTS")
    if env_raw is not None and str(env_raw).strip() != "":
        raw = env_raw
    else:
        raw = g.get("pbwt_chip_agree_rare_slots")
    if raw is None or str(raw).strip() == "":
        return max(0, min(16, max(0, int(k) - 1)))
    try:
        v = int(float(raw))
    except (TypeError, ValueError):
        return 0
    if v <= 0:
        return 0
    return max(0, min(int(v), max(0, int(k) - 1)))


def rare_gap_carrier_scores(
    ref_block,
    chip_mask,
    *,
    maf_max: float = 0.01,
    reward_clip: float = 10.0,
):
    """(T, H) MAF-weighted rare-minor carries on chip-gap sites.

    Pulls mid/ultra carriers into chip_agree TopK without LD-merge majors.
    ``reward`` per site = min(1/maf, clip) on rare gap columns only.
    """
    from pbwt_cover import rare_site_mask

    ref_c = ref_block.detach().float()
    mask_c = chip_mask.detach().float()
    h, l = int(ref_c.shape[0]), int(ref_c.shape[1])
    device = ref_c.device
    rare = rare_site_mask(ref_c, float(maf_max)).to(device=device)
    af = ref_c.mean(dim=0)
    maf = torch.minimum(af, 1.0 - af).clamp_min(1e-3)
    locus_w = torch.clamp(1.0 / maf, max=float(reward_clip))
    minor_is_one = af <= 0.5
    carry = torch.where(
        minor_is_one.unsqueeze(0),
        ref_c >= 0.5,
        ref_c < 0.5,
    ).to(dtype=torch.float32)  # (H, L)
    gap = mask_c < 0.5  # (T, L)
    # site weight active only when rare: (L,)
    site_w = locus_w * rare.to(dtype=torch.float32)
    # per-target column weights: gap * site_w → (T, L)
    tw = gap.to(dtype=torch.float32) * site_w.unsqueeze(0)
    # score[t,h] = sum_j carry[h,j] * tw[t,j]
    return tw @ carry.transpose(0, 1).contiguous()


def chip_agree_scores(
    ref_block,
    target_block,
    chip_mask=None,
    col_idx=None,
):
    """(T, H) typed-site match counts. GPU GEMM; split T across visible GPUs."""
    H, L = int(ref_block.shape[0]), int(ref_block.shape[1])
    T = int(target_block.shape[0])
    device = ref_block.device
    if col_idx is None:
        if chip_mask is None:
            col_idx = torch.arange(L, device=device)
        else:
            col_idx = (chip_mask > 0.5).any(dim=0).nonzero(as_tuple=False).view(-1)
    if int(col_idx.numel()) == 0:
        return torch.zeros(T, H, device=device, dtype=torch.float32)
    ref_c = ref_block.index_select(1, col_idx)
    tgt_c = target_block.index_select(1, col_idx)
    if chip_mask is None:
        m_c = torch.ones(T, int(col_idx.numel()), device=device, dtype=torch.float32)
    else:
        m_c = (chip_mask.index_select(1, col_idx) > 0.5).to(
            dtype=torch.float32, device=device
        )
    n_gpu = visible_cuda_count()
    if (
        n_gpu > 1
        and device.type == "cuda"
        and T >= n_gpu * 2
    ):
        def _shard(lo, hi, dev):
            sc = _chip_agree_gemm(
                ref_c.to(dev, non_blocking=True),
                tgt_c[lo:hi].to(dev, non_blocking=True),
                m_c[lo:hi].to(dev, non_blocking=True),
            )
            return sc.to(device, non_blocking=True)

        parts = map_cuda_shards(T, n_gpu, _shard)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return torch.cat(parts, dim=0)
    return _chip_agree_gemm(ref_c, tgt_c, m_c)


def rerank_ld_merge_ids_chip_ibs(
    merged_ids,
    k_real,
    ref,
    targets,
    chip_mask,
    *,
    core_k: int,
    rare_keep: Optional[int] = None,
    maf_max: float = 0.01,
):
    """Shrink LD-merged TopK: chip-IBS core, then uncovered rare inject.

    Soft Prefer-DS dilutes when K_merge≃1024 majors enter via many LD blocks.
    "Any rare somewhere" keep is a no-op on real panels (~all haps carry ≥1
    rare gap allele). Instead: take top ``core_k`` by chip-IBS, then add
    carriers that cover rare *gap* sites still uncovered by that core
    (budget ``rare_keep``). Re-rank within the merged pool only.
    """
    from pbwt_cover import rare_site_mask

    if merged_ids is None or int(merged_ids.numel()) == 0:
        return merged_ids, k_real
    ids = merged_ids.detach().to(dtype=torch.int64).cpu()
    kr = k_real.detach().to(dtype=torch.int64).cpu()
    ref_c = ref.detach().cpu()
    tgt_c = targets.detach().cpu()
    if chip_mask is None:
        mask_c = torch.ones_like(tgt_c, dtype=torch.float32)
    else:
        mask_c = chip_mask.detach().cpu().float()
    t_n, k_w = int(ids.shape[0]), int(ids.shape[1])
    core_k = max(1, min(int(core_k), k_w))
    if rare_keep is None:
        rare_budget = min(64, max(0, k_w - core_k))
    elif int(rare_keep) <= 0:
        rare_budget = 0
    else:
        rare_budget = max(0, min(int(rare_keep), k_w))
    maf_mask = rare_site_mask(ref_c, float(maf_max))
    af = ref_c.float().mean(dim=0)
    minor_is_one = af <= 0.5
    out = torch.empty_like(ids)
    out_kr = torch.empty(t_n, dtype=torch.long)
    n_rare_kept = 0
    n_core = 0
    for t in range(t_n):
        n0 = max(1, min(int(kr[t].item()), k_w))
        row = []
        seen = set()
        for j in range(n0):
            h = int(ids[t, j].item())
            if h < 0 or h in seen:
                continue
            seen.add(h)
            row.append(h)
        if not row:
            row = [0]
        cand = torch.tensor(row, dtype=torch.long)
        ref_sub = ref_c.index_select(0, cand)
        sc = chip_agree_scores(
            ref_sub, tgt_c[t : t + 1], chip_mask=mask_c[t : t + 1]
        ).view(-1)
        order = sorted(
            range(len(row)),
            key=lambda i: float(sc[i].item()),
            reverse=True,
        )
        core_idx = order[: min(core_k, len(order))]
        core_set = set(core_idx)
        kept = [row[i] for i in core_idx]
        n_core += len(kept)
        gap = mask_c[t] < 0.5
        need = maf_mask & gap
        if bool(need.any().item()) and rare_budget > 0:
            carry = torch.where(
                minor_is_one.unsqueeze(0),
                ref_sub >= 0.5,
                ref_sub < 0.5,
            )
            covered = torch.zeros_like(need)
            for i in core_idx:
                covered |= carry[i] & need
            uncovered = need & ~covered
            if bool(uncovered.any().item()):
                rest = [i for i in order if i not in core_set]
                scored = []
                for i in rest:
                    hit = int((carry[i] & uncovered).sum().item())
                    if hit > 0:
                        scored.append((hit, float(sc[i].item()), i))
                scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
                for _, _, i in scored[:rare_budget]:
                    kept.append(row[i])
                    n_rare_kept += 1
                    uncovered = uncovered & ~(carry[i] & need)
                    if not bool(uncovered.any().item()):
                        break
        if not kept:
            kept = [row[0]]
        kept = kept[:k_w]
        out_kr[t] = len(kept)
        while len(kept) < k_w:
            kept.append(kept[-1])
        out[t] = torch.tensor(kept[:k_w], dtype=ids.dtype)
    print(
        f"  R_sml PBWT ld_merge_rerank: core_k={core_k} "
        f"rare_budget={rare_budget} "
        f"mean_k_real={float(out_kr.float().mean()):.1f} "
        f"rare_inj≈{n_rare_kept / max(t_n, 1):.1f}/t "
        f"core≈{n_core / max(t_n, 1):.1f}/t",
        flush=True,
    )
    return out.to(device=merged_ids.device, dtype=merged_ids.dtype), out_kr


def _topk_from_scores(score, K, device):
    H = int(score.shape[1])
    kk = max(1, min(int(K), H))
    return torch.topk(score, k=kk, dim=1, largest=True).indices


def topk_chip_agree_with_rare_slots(
    agree: torch.Tensor,
    rare_bonus: torch.Tensor,
    K: int,
    rare_slots: int,
):
    """Chip-IBS core of size K−slots, then rare-gap carriers in trailing slots.

    Unlike additive ``rare_scale``, this does not displace chip-matched donors
    in the Prefer-DS core (fairwin scale=1 ultra crash).
    """
    t_n, h = int(agree.shape[0]), int(agree.shape[1])
    k = max(1, min(int(K), h))
    rs = max(0, min(int(rare_slots), k - 1))
    if rs <= 0:
        return _topk_from_scores(agree, k, agree.device)
    n_core = k - rs
    core = torch.topk(agree, k=n_core, dim=1, largest=True).indices
    taken = torch.zeros(t_n, h, dtype=torch.bool, device=agree.device)
    taken.scatter_(1, core, True)
    sc = rare_bonus.masked_fill(taken | (rare_bonus <= 0), float("-inf"))
    rare_ids = torch.topk(sc, k=rs, dim=1, largest=True).indices
    valid = torch.gather(sc, 1, rare_ids).isfinite()
    out = torch.empty(t_n, k, dtype=torch.long, device=agree.device)
    out[:, :n_core] = core
    agree_order = torch.topk(agree, k=min(k + rs, h), dim=1, largest=True).indices
    for t in range(t_n):
        used = {int(x) for x in core[t].tolist()}
        slot = n_core
        for j in range(rs):
            if not bool(valid[t, j].item()):
                continue
            h_id = int(rare_ids[t, j].item())
            if h_id in used:
                continue
            out[t, slot] = h_id
            used.add(h_id)
            slot += 1
        if slot < k:
            for h_id in (int(x) for x in agree_order[t].tolist()):
                if h_id in used:
                    continue
                out[t, slot] = h_id
                used.add(h_id)
                slot += 1
                if slot >= k:
                    break
        while slot < k:
            out[t, slot] = out[t, slot - 1]
            slot += 1
    return out


# ========================= PBWT batch query optimized =========================
def pbwt_query_batch_vectorized(
    ref_block,
    target_block,
    K=2,
    rare_reward_weight=None,
    rare_reward_clip=None,
    rare_temperature=None,
    chip_mask=None,
    ginc_params=None,
):
    """
    Vectorized batch PBWT query using Longest Exact Match (LEM) and Rare Allele Reward.
    SELF-CONTAINED version: Maintains its own permutation to avoid IndexError.
    
    ref_block: (H,L)
    target_block: (T,L)
    chip_mask: optional (T,L) — typed=1; gaps use rare-carrier missing bias
      (AF-filled queries never sit in (0.25,0.75), so mask is required for Ideal).
    Returns: top-K indices (T,K)

    Rare-reward knobs default from env if unset (no magic in call sites):
      GINC_PBWT_RARE_REWARD_WEIGHT, GINC_PBWT_RARE_REWARD_CLIP, GINC_PBWT_RARE_TEMPERATURE
      GINC_PBWT_RARE_MISSING_SCALE
    """
    H, L = ref_block.shape
    T = target_block.shape[0]
    device = ref_block.device

    if rare_reward_weight is None:
        rare_reward_weight = float(os.environ.get("GINC_PBWT_RARE_REWARD_WEIGHT", "100"))
    if rare_reward_clip is None:
        rare_reward_clip = float(os.environ.get("GINC_PBWT_RARE_REWARD_CLIP", "10"))
    if rare_temperature is None:
        rare_temperature = float(os.environ.get("GINC_PBWT_RARE_TEMPERATURE", "2"))
    missing_scale_raw = os.environ.get("GINC_PBWT_RARE_MISSING_SCALE", "0")
    try:
        missing_scale = float(missing_scale_raw) if missing_scale_raw != "" else 0.0
    except ValueError:
        missing_scale = 0.0

    K = max(1, min(int(K), H))
    if L == 0:
        return torch.arange(K, device=device).unsqueeze(0).expand(T, -1)

    mask_m = None
    if chip_mask is not None:
        mask_m = chip_mask.to(device=device, dtype=torch.float32)
        if tuple(mask_m.shape) != (T, L):
            raise ValueError(
                f"chip_mask shape {tuple(mask_m.shape)} != target {(T, L)}"
            )

    score_mode = resolve_pbwt_score_mode(mask_m, missing_scale, ginc_params)
    if score_mode == "chip_agree" and mask_m is not None:
        score = chip_agree_scores(ref_block, target_block, mask_m)
        rare_scale = resolve_chip_agree_rare_scale(ginc_params)
        rare_slots = resolve_chip_agree_rare_slots(ginc_params, k=K)
        n_chip = int((mask_m > 0.5).any(dim=0).sum().item())
        need_bonus = rare_scale > 0.0 or rare_slots > 0
        bonus = None
        if need_bonus:
            caps = {}
            if ginc_params is not None:
                from pbwt_cover import resolve_cover_params

                caps = resolve_cover_params(ginc_params)
            maf_max = float(caps.get("maf_max") or 0.01)
            clip = float(
                (ginc_params or {}).get("pbwt_rare_reward_clip")
                or os.environ.get("GINC_PBWT_RARE_REWARD_CLIP", "10")
                or 10
            )
            bonus = rare_gap_carrier_scores(
                ref_block,
                mask_m,
                maf_max=maf_max,
                reward_clip=clip,
            )
        if rare_slots > 0 and bonus is not None:
            ids = topk_chip_agree_with_rare_slots(score, bonus, K, rare_slots)
            print(
                f"  pbwt_score=chip_agree T={T} H={H} L={L} C={n_chip} K={K} "
                f"rare_slots={rare_slots} rare_scale={rare_scale:g} "
                f"gpus={visible_cuda_count()}",
                flush=True,
            )
            return ids
        if rare_scale > 0.0 and bonus is not None:
            score = score + float(rare_scale) * bonus
        print(
            f"  pbwt_score=chip_agree T={T} H={H} L={L} C={n_chip} K={K} "
            f"rare_scale={rare_scale:g} rare_slots={rare_slots} "
            f"gpus={visible_cuda_count()}",
            flush=True,
        )
        return _topk_from_scores(score, K, device)
    if score_mode == "chip_pbwt" and mask_m is not None:
        chip_col = (mask_m > 0.5).any(dim=0)
        if bool(chip_col.any().item()):
            cj = chip_col.nonzero(as_tuple=False).view(-1)
            print(
                f"  pbwt_score=chip_pbwt T={T} H={H} L={L} C={int(cj.numel())} K={K}",
                flush=True,
            )
            return pbwt_query_batch_vectorized(
                ref_block.index_select(1, cj),
                target_block.index_select(1, cj),
                K=K,
                rare_reward_weight=rare_reward_weight,
                rare_reward_clip=rare_reward_clip,
                rare_temperature=rare_temperature,
                chip_mask=mask_m.index_select(1, cj),
                ginc_params={"pbwt_score": "pbwt"},
            )

    # 1. Precompute Allele Frequencies
    allele_freq = ref_block.float().mean(dim=0)
    maf = torch.where(allele_freq < 0.5, allele_freq, 1.0 - allele_freq)
    # Stabilize rare-locus rewards to avoid overwhelming match-based PBWT scores.
    inv_maf = rare_reward_weight / (maf + 1e-3)
    locus_reward = torch.clamp(inv_maf, max=rare_reward_clip)
    locus_reward = locus_reward / max(float(rare_temperature), 1e-6)

    # 2. Track scores in moving sorted order
    current_run = torch.zeros((T, H), device=device, dtype=torch.float32)
    max_run = torch.zeros((T, H), device=device, dtype=torch.float32)
    rare_score = torch.zeros((T, H), device=device, dtype=torch.float32)
    
    # Internal PBWT permutation
    a_curr = torch.arange(H, device=device)

    # 3. Iterate over the SNPs (L)
    for d in range(L):
        # Alleles at current locus in current sorted order
        ref_col_sorted = ref_block[a_curr, d] # (H,)
        target_col = target_block[:, d].unsqueeze(1) # (T,1)
        
        # Matches in current sorted order
        matches_sorted = (ref_col_sorted.unsqueeze(0) == target_col) # (T, H)

        # Update scores (Order: a_curr)
        current_run = torch.where(matches_sorted, current_run + 1.0, torch.zeros_like(current_run))
        max_run = torch.maximum(max_run, current_run)
        
        # Rare reward
        freq_is_minor = allele_freq[d] < 0.5
        if freq_is_minor:
            is_target_minor = (target_block[:, d] == 1)
        else:
            is_target_minor = (target_block[:, d] == 0)
        
        if is_target_minor.any():
            reward = locus_reward[d].item()
            is_target_minor_exp = is_target_minor.unsqueeze(1)
            rare_score += torch.where(matches_sorted & is_target_minor_exp, reward, 0.0)

        # Chip gaps: query allele unknown — still bias toward minor carriers (cover).
        if missing_scale > 0.0:
            if mask_m is not None:
                is_missing = mask_m[:, d] < 0.5
            else:
                tc = target_block[:, d]
                is_missing = (tc > 0.25) & (tc < 0.75)
            if is_missing.any():
                reward_m = locus_reward[d].item() * missing_scale
                if freq_is_minor:
                    ref_minor_sorted = ref_col_sorted == 1
                else:
                    ref_minor_sorted = ref_col_sorted == 0
                rare_score += torch.where(
                    is_missing.unsqueeze(1) & ref_minor_sorted.unsqueeze(0),
                    reward_m,
                    0.0,
                )

        # Update PBWT Permutation for NEXT SNP
        zeros_mask = (ref_col_sorted == 0)
        zeros_idx = torch.where(zeros_mask)[0]
        ones_idx = torch.where(~zeros_mask)[0]
        reorder_idx = torch.cat([zeros_idx, ones_idx])

        # Step towards next order
        a_curr = a_curr[reorder_idx]
        current_run = current_run[:, reorder_idx]
        max_run = max_run[:, reorder_idx]
        rare_score = rare_score[:, reorder_idx]

    # 4. Final selection
    block_len = max(float(L), 1.0)
    run_score = max_run / block_len
    if rare_score is None:
        total_score_sorted = run_score
    else:
        total_score_sorted = run_score + (rare_score / block_len)
    topK_sorted_ids = torch.topk(total_score_sorted, k=K, dim=1, largest=True).indices
    
    # Map back to ORIGINAL indices using final a_curr
    topK_original_ids = a_curr[topK_sorted_ids]
    
    return topK_original_ids # (T,K)

# ============================== Make_LD block ==============================

def _gather_topk_reps_to_cpu(ref_block, merged_ids, target_batch_size=0):
    """Gather ``ref[ids]`` → CPU ``(T,K,L)`` without one-shot GPU OOM.

    Alliance: local-union K≈750 × load L≈15k × T≤batch_size skipped the old
    ``T > bs`` slice path (smoke T=26, batch_size=100) → worker SIGKILL after
    ``R_sml PBWT done`` and parent ``Chunk workers finished 0/N``.

    Chunk width from free VRAM × ``GINC_PBWT_GATHER_VRAM_FRAC`` (default 0.25),
    optional hard cap ``GINC_PBWT_GATHER_BATCH``, and ``target_batch_size``.
    On CUDA, also split to ≤¼ of T so PBWT scratch fragmentation cannot hide
    behind a large ``mem_get_info`` reading.
    """
    ids = merged_ids
    if ids.device != ref_block.device:
        ids = ids.to(device=ref_block.device)
    t = int(ids.shape[0])
    k = int(ids.shape[1])
    l = int(ref_block.shape[1])
    if t <= 0 or k <= 0 or l <= 0:
        return ref_block[ids].detach().cpu()
    per_t = max(1, k * l * 4)
    chunk_t = t
    raw_batch = os.environ.get("GINC_PBWT_GATHER_BATCH", "")
    explicit_batch = raw_batch is not None and str(raw_batch).strip() != ""
    if explicit_batch:
        try:
            chunk_t = max(1, min(t, int(float(raw_batch))))
        except (TypeError, ValueError):
            chunk_t = t
    elif ref_block.is_cuda:
        try:
            free_b, _tot = torch.cuda.mem_get_info(ref_block.device)
        except Exception:
            free_b = 2 * 1024 * 1024 * 1024
        frac_raw = os.environ.get("GINC_PBWT_GATHER_VRAM_FRAC", "")
        try:
            frac = float(frac_raw) if frac_raw not in (None, "") else 0.25
        except ValueError:
            frac = 0.25
        frac = min(max(frac, 0.05), 0.90)
        budget = int(float(free_b) * frac)
        vram_chunk = max(1, budget // per_t)
        # Fragmentation after PBWT: never one-shot full-(T,K,L) on CUDA.
        # Alliance T=26 ≤ batch_size used to skip slicing → SIGKILL after PBWT done.
        frag_chunk = max(1, (t + 3) // 4)
        chunk_t = max(1, min(t, vram_chunk, frag_chunk))
        # Tall windows (L·K large): ≤2 targets/alloc unless GATHER_BATCH set.
        if l * k >= 5_000 * 500:
            chunk_t = max(1, min(chunk_t, 2))
    bs = int(target_batch_size or 0)
    if bs > 0 and not explicit_batch:
        # batch_size is often ≫ T (smoke); only tighten, never force full T.
        chunk_t = max(1, min(chunk_t, bs))
    if chunk_t >= t and not ref_block.is_cuda:
        return ref_block[ids].detach().cpu()
    if chunk_t < t or ref_block.is_cuda:
        print(
            f"  R_sml PBWT gather_chunk: T={t} chunk={chunk_t} "
            f"K={k} L={l} bytes/t={per_t}",
            flush=True,
        )
    parts = []
    for gs in range(0, t, chunk_t):
        sl = slice(gs, min(gs + chunk_t, t))
        parts.append(ref_block[ids[sl]].detach().cpu())
        if ref_block.is_cuda:
            torch.cuda.empty_cache()
    return torch.cat(parts, dim=0)


# ========================= Representative haplotypes by LD block =========================

def get_representative_haps(
    ref,
    targets,
    ld_blocks,
    K_per_block=2,
    target_batch_size=0,
    rare_reward_weight=None,
    rare_reward_clip=None,
    rare_temperature=None,
    ginc_params=None,
):
    """
    ref: (H,D)
    targets: (T,D)
    ld_blocks: list of (start,end)
    Returns: reps tensor (T,K,D)

    ``target_batch_size`` > 0 slices targets so (T,K,D) gather fits VRAM
    (GAsP-scale T×128×5000). Batched output is on CPU.

    Rare-reward args passed through to ``pbwt_query_batch_vectorized`` (env fallback).
    Optional rare-carrier inject via ``ginc_params`` / ``GINC_PBWT_RARE_INJECT``.
    """
    from pbwt_cover import (
        cap_topk_prefer_tail,
        inject_chip_ibd_haps_into_topk,
        inject_rare_carriers_into_topk,
        reserve_k_max_for_inject,
        resolve_cover_params,
        resolve_ibd_augment_slots,
        resolve_ld_merge_core_k,
        resolve_ld_merge_k_max,
        resolve_ld_merge_primary_cap,
        resolve_ld_merge_rare_keep,
        resolve_ld_merge_rerank_on,
        resolve_local_union_on,
        resolve_local_union_params,
        resolve_rare_inject_append,
        resolve_rare_inject_slots,
        split_union_suffix,
        stitch_union_suffix,
        union_local_pbwt_ids,
    )

    T = int(targets.shape[0])
    bs = int(target_batch_size or 0)
    rare_kw = dict(
        rare_reward_weight=rare_reward_weight,
        rare_reward_clip=rare_reward_clip,
        rare_temperature=rare_temperature,
    )
    gp = ginc_params
    chip_preview = None if gp is None else gp.get("pbwt_inject_chip_mask")
    miss_raw = os.environ.get("GINC_PBWT_RARE_MISSING_SCALE", "0")
    try:
        miss_sc = float(miss_raw) if miss_raw != "" else 0.0
    except ValueError:
        miss_sc = 0.0
    full_t_query = (
        resolve_pbwt_score_mode(chip_preview, miss_sc, gp) == "chip_agree"
        and chip_preview is not None
    )
    if bs > 0 and T > bs and not full_t_query:
        parts = []
        k_real_parts = []
        n_batch = (T + bs - 1) // bs
        for bi, start in enumerate(range(0, T, bs)):
            sl = slice(start, min(start + bs, T))
            # Always copy params so the recursive call can stamp per-batch
            # _pbwt_rep_k_real (and so we do not inherit a stale parent vector).
            gp_b = dict(gp) if gp is not None else {}
            gp_b.pop("_pbwt_rep_k_real", None)
            gp_b.pop("_pbwt_rep_k_pad", None)
            chip_full = gp_b.get("pbwt_inject_chip_mask")
            if chip_full is not None:
                # Chip mask must match the target batch (Alliance GAsP T≫batch).
                gp_b["pbwt_inject_chip_mask"] = chip_full[sl]
            print(
                f"  R_sml PBWT batch {bi + 1}/{n_batch} "
                f"targets={start}:{int(sl.stop)}/{T} K={K_per_block} "
                f"L={int(ref.shape[1])} H={int(ref.shape[0])}",
                flush=True,
            )
            part = get_representative_haps(
                ref,
                targets[sl],
                ld_blocks,
                K_per_block=K_per_block,
                target_batch_size=0,
                ginc_params=gp_b,
                **rare_kw,
            )
            parts.append(part.detach().cpu())
            kr = gp_b.get("_pbwt_rep_k_real")
            if kr is None or int(kr.numel()) != int(part.shape[0]):
                # Non-batched path must stamp unique-before-pad counts.
                raise RuntimeError(
                    "get_representative_haps batch path missing _pbwt_rep_k_real "
                    f"(batch {bi + 1}/{n_batch}, T={int(part.shape[0])}, "
                    f"got={None if kr is None else int(kr.numel())})"
                )
            k_real_parts.append(kr.detach().cpu().long())
            del part
            if ref.is_cuda:
                torch.cuda.empty_cache()
        # Local union / storeRare grow K per target batch differently
        # (Alliance: Expected size 730 but got size 734).
        padded, k_batch_w, k_pad = pad_rep_haps_to_k(parts, return_k_real=True)
        cat = torch.cat(padded, dim=0)
        # Within-batch unique k_real, capped by each batch's pre-pad width.
        k_real = torch.minimum(torch.cat(k_real_parts, dim=0), k_batch_w)
        if gp is not None:
            gp["_pbwt_rep_k_real"] = k_real
            gp["_pbwt_rep_k_pad"] = int(k_pad)
            n_pad = int((k_real < int(k_pad)).sum().item())
            if n_pad > 0:
                print(
                    f"  R_sml PBWT pad_k: targets_padded={n_pad}/{int(k_real.numel())} "
                    f"k_pad={int(k_pad)} k_real=[{int(k_real.min())},{int(k_real.max())}]",
                    flush=True,
                )
        return cat

    # ld_blocks = make_ld_blocks(recomb_rate)
    T, D = targets.shape[0], targets.shape[1]
    K = K_per_block
    device = ref.device
    inject_append = resolve_rare_inject_append(gp)
    inject_slots = resolve_rare_inject_slots(K, gp)
    ibd_slots = resolve_ibd_augment_slots(K, gp)
    maf_max = float(resolve_cover_params(gp)["maf_max"])
    union_k_cap = resolve_local_union_params(gp)["k_max"]

    ids_per_block = []
    block_ranges = []

    for s, e in ld_blocks:
        if s >= e:
            continue # Skip empty blocks
        ref_block = ref[:, s:e]
        target_block = targets[:, s:e]

        # PBWT precompute
        # query top-K for each target
        chip_m = None
        if gp is not None:
            chip_m = gp.get("pbwt_inject_chip_mask")
        chip_block = None
        if chip_m is not None:
            if int(chip_m.shape[0]) != T:
                raise ValueError(
                    f"pbwt_inject_chip_mask rows {int(chip_m.shape[0])} != "
                    f"targets T={T} (slice mask when target_batch_size>0)"
                )
            chip_block = chip_m[:, s:e]
        t0 = time.perf_counter()
        topK_ids = pbwt_query_batch_vectorized(
            ref_block,
            target_block,
            K=K,
            chip_mask=chip_block,
            ginc_params=gp,
            **rare_kw,
        )
        t_query = time.perf_counter() - t0
        want_union = resolve_local_union_on(gp)
        want_rare = int(resolve_local_union_params(gp)["rare_depth"] or 0) > 0
        t_union = 0.0
        if want_union or want_rare:
            delta_cm = None
            if gp is not None:
                delta_cm = gp.get("mlm_ls_recomb_rate")
                if delta_cm is None:
                    delta_cm = gp.get("pbwt_union_delta_cm")
            if delta_cm is not None:
                delta_cm = torch.as_tensor(delta_cm, dtype=torch.float32).view(-1)
                # Block-local ΔcM when a full-chrom map was stamped.
                if int(delta_cm.numel()) > int(e - s) and s < e:
                    lo = max(0, int(s))
                    hi = min(int(delta_cm.numel()), max(lo, int(e) - 1))
                    if hi > lo:
                        delta_cm = delta_cm[lo:hi]
            t1 = time.perf_counter()
            topK_ids = union_local_pbwt_ids(
                topK_ids,
                ref_block,
                target_block,
                chip_block,
                ginc_params=gp,
                delta_cm=delta_cm,
                rare_kw=rare_kw,
                default_l=K,
            )
            t_union = time.perf_counter() - t1
        # Inject/IBD replace the global-K tail only. Union extras sit after
        # that prefix (merge_topk_append_unique); do not evict them.
        work_ids, union_suffix = split_union_suffix(topK_ids, K)
        # Append rare: do not reserve trailing PBWT slots for inject.
        reserved_tail = 0 if inject_append else inject_slots
        t_inj = 0.0
        t2 = time.perf_counter()
        if ibd_slots > 0 and chip_block is not None:
            work_ids = inject_chip_ibd_haps_into_topk(
                work_ids,
                ref_block,
                query=target_block,
                chip_mask=chip_block,
                n_slots=ibd_slots,
                ginc_params=gp,
                reserved_tail=reserved_tail,
            )
        # With local-union, rare inject runs *after* stitch so uncovered
        # mid-rare get carriers against the full TopK (prefix-only inject
        # was a no-op when storeRare already covered ultra in the suffix).
        if inject_slots > 0 and union_suffix is None:
            work_ids = inject_rare_carriers_into_topk(
                work_ids,
                ref_block,
                maf_max=maf_max,
                n_slots=inject_slots,
                query=target_block,
                chip_mask=chip_block,
                ginc_params=gp,
                append=inject_append,
            )
        # Leave room inside K_max for post-union append inject (else
        # append+prefix-truncate drops carriers when union saturates cap).
        stitch_cap = union_k_cap
        if inject_slots > 0 and union_suffix is not None:
            stitch_cap = reserve_k_max_for_inject(
                union_k_cap, inject_slots, global_k=K
            )
        topK_ids = stitch_union_suffix(work_ids, union_suffix, k_max=stitch_cap)
        inject_kept = 0
        inject_drop = 0
        if inject_slots > 0 and union_suffix is not None:
            k_pre_inj = int(topK_ids.shape[1])
            topK_ids = inject_rare_carriers_into_topk(
                topK_ids,
                ref_block,
                maf_max=maf_max,
                n_slots=inject_slots,
                query=target_block,
                chip_mask=chip_block,
                ginc_params=gp,
                # Grow K — do not evict union/storeRare donors.
                append=True,
            )
            topK_ids, inject_kept, inject_drop = cap_topk_prefer_tail(
                topK_ids, k_pre=k_pre_inj, k_max=union_k_cap
            )
        t_inj = time.perf_counter() - t2
        inj_note = ""
        if inject_slots > 0 and union_suffix is not None:
            inj_note = f" inject_kept={inject_kept} inject_drop={inject_drop}"
        print(
            f"  R_sml PBWT done T={T} K={int(topK_ids.shape[1])} "
            f"L={int(e - s)} H={int(ref_block.shape[0])} "
            f"query_s={t_query:.1f} union_s={t_union:.1f} inject_s={t_inj:.1f}"
            f"{inj_note}",
            flush=True,
        )
        ids_per_block.append(topK_ids)
        block_ranges.append((s, e))

    if not ids_per_block:
        raise ValueError("get_representative_haps: no non-empty ld_blocks")

    # Same hap IDs across LD blocks → true haplotypes for soft Prefer-DS
    # (no allele-pad chimera; rare carriers from any block kept up to merge k).
    # Per-block leftover uses union_k_cap; merge may be larger so genetic LD
    # splits do not reclaim rare-IBS packed in each window.
    merge_k_cap = resolve_ld_merge_k_max(
        gp, n_blocks=len(ids_per_block), union_k_cap=union_k_cap
    )
    k_for_pri = (
        int(merge_k_cap)
        if merge_k_cap is not None and int(merge_k_cap) > 0
        else max(int(x.shape[1]) for x in ids_per_block)
    )
    primary_cap = resolve_ld_merge_primary_cap(
        gp, k_cap=k_for_pri, n_blocks=len(ids_per_block)
    )
    merged_ids, k_real = merge_ld_block_topk_ids(
        ids_per_block,
        k_max=merge_k_cap,
        return_k_real=True,
        primary_cap=primary_cap,
    )
    if len(ids_per_block) > 1:
        print(
            f"  R_sml PBWT ld_merge blocks={len(ids_per_block)} "
            f"K={int(merged_ids.shape[1])} k_max={merge_k_cap} "
            f"primary_cap={primary_cap} union_k={union_k_cap}",
            flush=True,
        )
        if resolve_ld_merge_rerank_on(gp, n_blocks=len(ids_per_block)):
            chip_m = None if gp is None else gp.get("pbwt_inject_chip_mask")
            if chip_m is not None:
                core_k = resolve_ld_merge_core_k(gp, k_cap=int(merged_ids.shape[1]))
                rare_keep = resolve_ld_merge_rare_keep(gp)
                caps = resolve_cover_params(gp)
                merged_ids, k_real = rerank_ld_merge_ids_chip_ibs(
                    merged_ids,
                    k_real,
                    ref,
                    targets,
                    chip_m,
                    core_k=core_k,
                    rare_keep=rare_keep,
                    maf_max=float(caps.get("maf_max") or 0.01),
                )
                # Drop pad width so gather/FB pay for real Prefer-DS K only.
                max_kr = max(1, int(k_real.max().item()))
                if max_kr < int(merged_ids.shape[1]):
                    merged_ids = merged_ids[:, :max_kr].contiguous()
                    print(
                        f"  R_sml PBWT ld_merge_rerank compact K->{max_kr}",
                        flush=True,
                    )
            else:
                print(
                    "  R_sml PBWT ld_merge_rerank skipped (no chip mask)",
                    flush=True,
                )

    reps_per_block = None
    t_m = int(merged_ids.shape[0])
    k_m = int(merged_ids.shape[1])
    d_ref = int(ref.shape[1])
    # Scatter into full-D (site-aligned). Concat of overlapping LD SNP windows
    # used to inflate D past delta_cm length and break LS FB.
    reps_full = torch.empty(
        (t_m, k_m, d_ref),
        dtype=ref.dtype if hasattr(ref, "dtype") else torch.float32,
        device="cpu",
    )
    covered = torch.zeros(d_ref, dtype=torch.bool)
    for bi, (s, e) in enumerate(block_ranges):
        s_i, e_i = int(s), int(e)
        if s_i < 0 or e_i > d_ref or s_i >= e_i:
            raise ValueError(
                f"ld block [{s_i},{e_i}) outside ref D={d_ref}"
            )
        ref_block = ref[:, s_i:e_i]
        print(
            f"  R_sml PBWT gather_start: block={bi + 1}/{len(block_ranges)} "
            f"T={t_m} K={k_m} L={e_i - s_i}",
            flush=True,
        )
        block_reps = _gather_topk_reps_to_cpu(
            ref_block, merged_ids, target_batch_size=bs
        )
        bl = e_i - s_i
        if int(block_reps.shape[2]) != bl:
            raise RuntimeError(
                f"gather width {int(block_reps.shape[2])} != block L={bl}"
            )
        reps_full[:, :, s_i:e_i].copy_(block_reps)
        covered[s_i:e_i] = True
        del block_reps
    if not bool(covered.all().item()):
        n_miss = int((~covered).sum().item())
        raise RuntimeError(
            f"gather left {n_miss}/{d_ref} sites uncovered "
            f"(check LD SNP partition / interval_blocks_to_snp_blocks)"
        )
    if gp is not None:
        k_pad = int(reps_full.shape[1])
        gp["_pbwt_rep_k_real"] = k_real.detach().cpu().long()
        gp["_pbwt_rep_k_pad"] = k_pad
        n_pad = int((k_real < k_pad).sum().item())
        print(
            f"  R_sml PBWT gather_ok: T={int(reps_full.shape[0])} "
            f"K={k_pad} D={int(reps_full.shape[2])} "
            f"targets_padded={n_pad}/{int(k_real.numel())} "
            f"k_real=[{int(k_real.min())},{int(k_real.max())}]",
            flush=True,
        )
        # Alliance: next step is LS FB (no log until rare_hmm/ls_fb). Large
        # K×D looks "stuck" after gather_ok — surface the handoff explicitly.
        nbytes = int(reps_full.numel()) * 4
        print(
            f"  R_sml PBWT next: LS Prefer-DS FB on R≈"
            f"({int(reps_full.shape[0])},{k_pad},{int(reps_full.shape[2])}) "
            f"~{nbytes / (1024 ** 3):.2f} GiB fp32; "
            f"expect rare_hmm_states / ls_fb logs next "
            f"(K≥1024 + D≥10k can take hours — use GINC_IDEAL_FAST=1 / "
            f"K=128 mono if walltime-bound)",
            flush=True,
        )
    if ref.is_cuda:
        torch.cuda.empty_cache()
    return reps_full

# ========================= Example =========================
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(42)
    ref = torch.randint(0, 2, (6, 30), dtype=torch.int8, device=device)
    targets = torch.randint(0, 2, (3, 12), dtype=torch.int8, device=device)

    num_snps = targets.shape[1]
    recomb_rate = torch.cumsum(torch.rand(num_snps, device=device) * 0.001, dim=0)
    # ld_blocks = [(0, 6), (6, 12)]  # example LD blocks
    K_per_block = 1

    # reps = get_representative_haps(ref, targets, ld_blocks, K_per_block=K_per_block)
    reps = get_representative_haps(ref, targets, recomb_rate, K_per_block=K_per_block)

    print("Reference haplotypes:\n", ref)
    print("Targets:\n", targets)
    print("Representative haplotypes shape:", reps.shape)
    print("Representative haplotypes:\n", reps.reshape(-1, reps.size(-1)))
