"""Pure-tensor reference helpers for group-decoupled advantage aggregation.

Standalone helpers that depend only on torch, so unit tests can exercise the
aggregation logic on CPU-only environments without loading the model stack.

Scope — read this before relying on the numbers here:

* The **production Stream-GDPO path** used by ``scripts/grpo_train_verl.sh``
  lives in the vendored veRL trainer
  (``verl/verl/trainer/ppo/ray_trainer.py::_compute_recurrent_gdpo_advantages``).
  It normalizes each reward component *within its rollout group by mean AND
  standard deviation*, ``(x - mean) / (std + eps)`` (veRL's
  ``norm_adv_by_std_in_grpo=True`` default), over five components
  (``outcome``, ``answer_decision``, ``format``, ``recall_answer``,
  ``compress_quality``) weighted by ``THINKSTREAM_HDPO_WEIGHTS``.
* The helpers **in this file** are a lightweight reference implementation
  over the three trajectory-level components listed in
  ``V12_REWARD_DICT_KEYS``. ``per_reward_group_norm`` only *centers* each
  component within its group (no division by the group std);
  ``aggregate_gdpo`` then applies a single batch-level whitening to the
  weighted sum. They also provide the default reward weights consumed by the
  reward function in ``thinkstream/rl/thinkstream.py``.

References:
- GDPO (arXiv 2601.05242): per-reward group normalization + batch whitening
- ReMemR1 (arXiv 2509.23040): recurrent multi-level advantage mixing
- Memex(RL) (arXiv 2603.04257): compress-quality reward on the compress turn
"""
from __future__ import annotations

from typing import Dict, List

import torch


# ===========================================================================
# Reward components exposed by this module
# ===========================================================================
# Trajectory-level components scored by ``thinkstream.trainer.rewards``:
#   - outcome:         per-question answer correctness (dominant signal).
#   - answer_decision: streaming answer/no-answer timing. Evaluated only at
#     answer slots and explicit false-positive answer events (early=-1,
#     on_time=+1, late decays, missed=-1). Ordinary silent chunks score 0, so
#     long videos cannot earn reward just by staying silent.
#   - format:          proportion of protocol-valid non-compress turns.
# Positive auxiliary rewards are gated by answer correctness, so a wrong
# answer cannot be rescued by timing or format.
#
# Recall and memory-compaction credit (``recall_answer`` and
# ``compress_quality``) is NOT derived from chunk-level gold tool targets.
# Those two components are computed per action and assigned to the
# corresponding action rows by the recurrent trainer (see the module
# docstring); they are intentionally absent from the key tuple below.
#
V12_REWARD_DICT_KEYS: tuple = (
    "outcome",          # 0/1 per-question correctness; dominant signal
    "answer_decision",  # slot/event answer timing: no reward for ordinary silence
    "format",           # [0,1] — CASIA-like valid non-compress turn proportion
)

_V12_PRODUCTION_WEIGHTS: Dict[str, float] = {
    "outcome":          1.0,    # primary signal — DeepEyesV2 0.8 ↑ to 1.0 (drop format weight)
    "answer_decision":  0.5,    # answer/no-answer timing decision; CASIA correctness:time is 2:1
    "format":           0.1,    # light protocol-quality signal; compression owns memory quality
}


def _load_reward_weights() -> Dict[str, float]:
    """Resolve reward weights, honoring THINKSTREAM_REWARD_WEIGHTS_PATH override.

    The env var may point at a JSON file of per-component weight overrides
    (used for ablations); it is read at module-import time. Falls back to the
    default weights if the env var is unset or the file is missing/malformed.
    """
    import json as _json
    import os as _os
    p = _os.environ.get("THINKSTREAM_REWARD_WEIGHTS_PATH")
    if p:
        try:
            with open(p) as _f:
                override = _json.load(_f)
            if isinstance(override, dict):
                merged = dict(_V12_PRODUCTION_WEIGHTS)
                merged.update({
                    k: float(v) for k, v in override.items()
                    if k in _V12_PRODUCTION_WEIGHTS
                })
                return merged
        except (OSError, ValueError):
            pass
    return dict(_V12_PRODUCTION_WEIGHTS)


V12_DEFAULT_REWARD_WEIGHTS: Dict[str, float] = _load_reward_weights()

# Multi-level advantage mixing coefficient. final_adv = α·outcome + (1-α)·state
V12_ADVANTAGE_MIX_ALPHA: float = 0.7


def per_reward_group_norm(
    reward_col: torch.Tensor,
    mask_col: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Group-wise centering (mean subtraction) with mask handling.

    Args:
        reward_col: [B] = [N_samples * G] raw reward for one component.
        mask_col:   [B] applicability mask (1.0 = apply, 0.0 = skip).
        group_size: G — number of rollouts per sample.

    Returns:
        [B] per-sample mean-zero advantage (within each group of G).
        Masked-out rows produce 0 advantage. Empty groups (all rows masked)
        also produce 0 (no NaN leak).

    Note:
        This reference helper subtracts the group mean only; it does not
        divide by the group standard deviation (scale is handled once, at
        batch level, in ``aggregate_gdpo``). This differs from the production
        Stream-GDPO trainer path, which standardizes each component within
        its group as ``(x - mean) / (std + eps)`` and skips groups whose std
        is degenerate. See the module docstring.
    """
    B = reward_col.shape[0]
    assert B % group_size == 0, (
        f"reward_col len {B} not divisible by group_size={group_size}"
    )
    N = B // group_size

    # NaN-mask before nanmean so masked rows are excluded from the group
    # mean computation.
    masked = torch.where(
        mask_col > 0,
        reward_col,
        torch.full_like(reward_col, float("nan")),
    )
    grouped = masked.view(N, group_size)                              # [N, G]
    g_mean = torch.nanmean(grouped, dim=1, keepdim=True)              # [N, 1]
    # Empty groups → nanmean returns NaN; replace with 0 so subtraction
    # below produces NaN-only rows that nan_to_num converts to 0.
    g_mean = torch.nan_to_num(g_mean, nan=0.0)
    adv = (grouped - g_mean).flatten()                                # [B]
    adv = torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)
    return adv


def aggregate_gdpo(
    rewards_per_func: Dict[str, torch.Tensor],
    rewards_masks: torch.Tensor,
    group_size: int,
    weights: Dict[str, float] = None,
    keys: List[str] = None,
):
    """Full GDPO-style aggregation: per-reward group-norm → weighted sum → batch-whiten.

    Args:
        rewards_per_func: {key: [B]} per-component raw rewards.
        rewards_masks: [B, num_rewards] applicability mask, columns
            ordered by ``keys`` (defaults to ``V12_REWARD_DICT_KEYS``).
        group_size: G — rollouts per sample.
        weights: per-reward weights dict; defaults to ``V12_DEFAULT_REWARD_WEIGHTS``.
        keys: column ordering; defaults to ``V12_REWARD_DICT_KEYS``.

    Returns:
        Tuple of:
        - advantages: [B] post-batch-whiten advantage scalars
        - diag: dict of per-reward and total diagnostic stats for logging
    """
    keys = list(keys or V12_REWARD_DICT_KEYS)
    weights = weights or V12_DEFAULT_REWARD_WEIGHTS

    rewards_cols = torch.stack(
        [rewards_per_func[k].float() for k in keys], dim=1
    )  # [B, R]
    masks_cols = rewards_masks.float()
    if masks_cols.shape != rewards_cols.shape:
        raise ValueError(
            f"rewards_masks shape {tuple(masks_cols.shape)} != "
            f"rewards shape {tuple(rewards_cols.shape)}"
        )

    # Step 1: per-reward group-norm
    adv_per_reward = torch.zeros_like(rewards_cols)
    diag: Dict[str, float] = {}
    for ki, k in enumerate(keys):
        adv_k = per_reward_group_norm(
            rewards_cols[:, ki], masks_cols[:, ki], group_size
        )
        adv_per_reward[:, ki] = adv_k
        diag[f"adv_{k}_mean"] = adv_k.mean().item()
        diag[f"adv_{k}_std"] = adv_k.std().item() if adv_k.numel() > 1 else 0.0
        diag[f"mask_{k}_rate"] = masks_cols[:, ki].mean().item()

    # Step 2: weighted sum across rewards
    w = torch.tensor(
        [weights[k] for k in keys], dtype=torch.float32, device=adv_per_reward.device
    )
    weighted = (adv_per_reward * w.unsqueeze(0)).sum(dim=1)            # [B]

    # Step 3: batch-wide whiten — keeps advantage scale stable across runs
    # with different reward weights or new components added.
    if weighted.numel() > 1:
        b_mean = weighted.mean()
        b_std = weighted.std()
        adv = (weighted - b_mean) / (b_std + 1e-4)
    else:
        adv = weighted - weighted.mean()

    diag["adv_total_mean"] = adv.mean().item()
    diag["adv_total_var"] = adv.var().item() if adv.numel() > 1 else 0.0

    return adv, diag


def aggregate_grpo(
    rewards_per_func: Dict[str, torch.Tensor],
    rewards_masks: torch.Tensor,
    group_size: int,
    weights: Dict[str, float] = None,
    keys: List[str] = None,
):
    """Vanilla GRPO aggregation: weighted scalar reward → group (z-)norm.

    Alternative to ``aggregate_gdpo`` for ablations. Standard DeepSeekMath GRPO
    formulation (arxiv 2402.03300):

      R_i = Σ_k w_k * r_k(i) * mask_k(i)         # weighted scalar per rollout
      μ_g = mean of R within each group of G
      σ_g = std  of R within each group of G
      A_i = (R_i − μ_g) / (σ_g + ε)              # group z-norm

    Differences from aggregate_gdpo:
      - Components are aggregated BEFORE normalization (lossy: a small
        but well-discriminated reward gets drowned by a large noisy one).
      - Single group-level z-norm on the aggregated scalar — assumes
        intra-group variance is non-degenerate, which holds for the
        outcome-driven primary reward (correctness) but not for sparse
        signals with high mask-rate.
      - No batch-whiten — advantage scale floats with reward weights.

    When to use which:
      GDPO (default): when you care about each component pulling the
        policy independently (every sparse signal is normalized on its
        own, so its weight stays meaningful).
      GRPO (this fn): cleaner when the reward is dominated by a single
        outcome (e.g. correctness >> 0.7 weight); also the standard
        baseline most papers compare against, useful for ablations.

    Args / Returns: same shape as aggregate_gdpo.
    """
    keys = list(keys or V12_REWARD_DICT_KEYS)
    weights = weights or V12_DEFAULT_REWARD_WEIGHTS

    rewards_cols = torch.stack(
        [rewards_per_func[k].float() for k in keys], dim=1
    )  # [B, R]
    masks_cols = rewards_masks.float()
    if masks_cols.shape != rewards_cols.shape:
        raise ValueError(
            f"rewards_masks shape {tuple(masks_cols.shape)} != "
            f"rewards shape {tuple(rewards_cols.shape)}"
        )
    w = torch.tensor(
        [weights[k] for k in keys], dtype=torch.float32, device=rewards_cols.device
    )

    # Step 1: weighted sum across components (mask-gated).
    # Σ_k w_k * r_k * mask_k — gives a single scalar reward per rollout.
    weighted_per_row = (rewards_cols * masks_cols * w.unsqueeze(0)).sum(dim=1)  # [B]

    # Step 2: per-group z-norm.
    B = weighted_per_row.shape[0]
    if B % group_size != 0:
        raise ValueError(
            f"weighted_per_row len {B} not divisible by group_size={group_size}"
        )
    N = B // group_size
    grouped = weighted_per_row.view(N, group_size)              # [N, G]
    g_mean = grouped.mean(dim=1, keepdim=True)                  # [N, 1]
    g_std = grouped.std(dim=1, keepdim=True, unbiased=False)    # [N, 1]
    adv = ((grouped - g_mean) / (g_std + 1e-4)).flatten()       # [B]
    adv = torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0)

    # Diagnostics: per-component pre-aggregation stats so we can still
    # see which signals drove the scalar advantage.
    diag: Dict[str, float] = {}
    for ki, k in enumerate(keys):
        col = rewards_cols[:, ki]
        msk = masks_cols[:, ki]
        applied = col[msk > 0]
        diag[f"reward_{k}_mean"] = applied.mean().item() if applied.numel() else 0.0
        diag[f"reward_{k}_std"] = (
            applied.std().item() if applied.numel() > 1 else 0.0
        )
        diag[f"mask_{k}_rate"] = msk.mean().item()
    diag["adv_total_mean"] = adv.mean().item()
    diag["adv_total_var"] = adv.var().item() if adv.numel() > 1 else 0.0

    return adv, diag


def aggregate_advantages(
    rewards_per_func: Dict[str, torch.Tensor],
    rewards_masks: torch.Tensor,
    group_size: int,
    *,
    mode: str = "gdpo",
    weights: Dict[str, float] = None,
    keys: List[str] = None,
):
    """Dispatch to aggregate_gdpo or aggregate_grpo based on mode flag.

    ``mode == "gdpo"`` (default): per-reward group-norm + weighted sum +
    batch-whiten. Best when sparse signals have meaningful but bimodal
    distributions — each component pulls advantage independently.

    ``mode == "grpo"``: weighted sum first → single z-norm per group.
    Standard DeepSeekMath formulation; cleaner ablation baseline.
    """
    if mode == "gdpo":
        return aggregate_gdpo(
            rewards_per_func, rewards_masks, group_size,
            weights=weights, keys=keys,
        )
    if mode == "grpo":
        return aggregate_grpo(
            rewards_per_func, rewards_masks, group_size,
            weights=weights, keys=keys,
        )
    if mode == "remem":
        # v12.11 P0.4 fix (2026-05-01): "remem" mode — produce trajectory-level
        # advantage via gdpo (the canonical outcome path), then let the
        # downstream prepare_grpo_micro_batches REPLACE this with the proper
        # ReMemR1 mixed advantage (outcome × α + state × (1-α)) computed
        # against per-chunk state rewards. This dispatch returns a usable
        # placeholder so the upstream node doesn't crash; the actual mixed
        # advantage is computed later when chunk-level structure is known.
        return aggregate_gdpo(
            rewards_per_func, rewards_masks, group_size,
            weights=weights, keys=keys,
        )
    raise ValueError(
        f"unknown advantage mode: {mode!r} (choose 'gdpo' | 'grpo' | 'remem')"
    )
