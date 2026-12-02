from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor


class Losses(NamedTuple):
    total: Tensor
    expert: Tensor
    router: Tensor
    kl: Tensor


def _step_mean(values, mask, lengths, step_count):
    tokens = values.new_zeros(mask.shape).masked_scatter(mask, values)
    return (tokens.sum(dim=1) / lengths.clamp_min(1)).sum() / step_count


def cfmoe_loss(
    route_log_probs: Tensor,
    new_log_probs: Tensor,
    old_log_probs: Tensor,
    ref_log_probs: Tensor,
    route_advantages: Tensor,
    expert_advantages: Tensor,
    token_mask: Tensor,
    *,
    clip_epsilon: float = 0.2,
    clip_c: float | None = 3.0,
    router_weight: float = 1.0,
    kl_weight: float = 0.01,
    model_log_probs: Tensor | None = None,
    kl_cap: float | None = None,
) -> Losses:
    if new_log_probs.ndim != 2 or any(
        value.shape != new_log_probs.shape for value in (old_log_probs, ref_log_probs, token_mask)
    ):
        raise ValueError("Expected token log probabilities and mask shaped [steps, tokens]")
    if any(value.shape != new_log_probs.shape[:1] for value in (route_log_probs, route_advantages, expert_advantages)):
        raise ValueError("Expected one routing log probability and two advantages per step")
    if not 0 <= clip_epsilon < 1 or (clip_c is not None and not clip_c > 1):
        raise ValueError("Expected 0 <= clip_epsilon < 1 and clip_c > 1")
    if model_log_probs is not None and model_log_probs.shape != new_log_probs.shape:
        raise ValueError("Expected full-policy log probabilities shaped [steps, tokens]")
    if kl_cap is not None and (not math.isfinite(kl_cap) or kl_cap <= 0):
        raise ValueError("kl_cap must be positive and finite")

    mask = token_mask.bool()
    lengths = mask.sum(dim=1)
    valid_steps = lengths > 0
    step_count = valid_steps.sum().clamp_min(1)
    dtype = torch.promote_types(new_log_probs.dtype, torch.float32)
    current = new_log_probs[mask].to(dtype)
    old = old_log_probs.detach()[mask].to(dtype)
    if not torch.isfinite(old).all():
        raise ValueError("A sampled token must have finite old behavior log probability")
    log_ratio = current - old
    advantage = expert_advantages.detach()[:, None].expand_as(mask)[mask].to(dtype)
    upper = math.log1p(clip_epsilon)
    lower = math.log1p(-clip_epsilon)
    negative_log_ratio = log_ratio.clamp_min(lower)
    if clip_c is not None:
        negative_log_ratio = negative_log_ratio.clamp_max(math.log(clip_c))
    clipped_log_ratio = torch.where(advantage < 0, negative_log_ratio, log_ratio.clamp_max(upper))
    expert = -_step_mean(clipped_log_ratio.exp() * advantage, mask, lengths, step_count)

    kl = current.new_zeros(())
    if kl_weight:
        kl_current = current if model_log_probs is None else model_log_probs[mask].to(dtype)
        ref = ref_log_probs.detach()[mask].to(dtype)
        if not (torch.isfinite(kl_current) & torch.isfinite(ref)).all():
            raise ValueError("KL needs finite, untruncated model_log_probs and ref_log_probs")
        delta = ref - kl_current
        if kl_cap is not None:
            delta = delta.clamp_max(1 + math.log1p(kl_cap))
        per_token_kl = torch.expm1(delta) - delta
        if kl_cap is not None:
            per_token_kl = per_token_kl.clamp_max(kl_cap)
        kl = _step_mean(per_token_kl, mask, lengths, step_count)
    route = route_log_probs[valid_steps].to(dtype)
    router = -(route * route_advantages.detach()[valid_steps].to(dtype)).sum() / step_count
    total = expert + router_weight * router + kl_weight * kl
    return Losses(total, expert, router, kl)
