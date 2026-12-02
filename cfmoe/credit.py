from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import torch


@dataclass(frozen=True)
class Credit:
    route: torch.Tensor
    action: torch.Tensor
    route_target: torch.Tensor
    action_target: torch.Tensor
    context_mean: torch.Tensor
    shrunk_mean: torch.Tensor
    pair_count: torch.Tensor


def _vector(values, name, device=None):
    vector = torch.as_tensor(values, device=device).detach()
    if vector.ndim != 1 or vector.numel() == 0 or vector.is_complex():
        raise ValueError(f"{name} must be a nonempty real vector")
    if vector.dtype != torch.float64:
        vector = vector.float()
    if not torch.isfinite(vector).all():
        raise ValueError(f"{name} must be finite")
    return vector


def _keys(values, length, name):
    if isinstance(values, torch.Tensor):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        values = values.tolist()
    if len(values) != length:
        raise ValueError(f"{name} must contain one entry per valid step")
    for value in values:
        if value is None:
            raise ValueError(f"Missing {name} identifier")
        hash(value)
    return values


def _groups(keys):
    groups = defaultdict(list)
    for row, key in enumerate(keys):
        groups[key].append(row)
    return groups


@torch.no_grad()
def factorize_credit(base, anchors, phases, experts, progress=None, *, alpha=4.0,
                     min_group_size=2, eta_route=0.5, eta_action=0.5):
    if not isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    if not isinstance(min_group_size, Integral) or min_group_size < 1:
        raise ValueError("min_group_size must be a positive integer")
    if not all(map(isfinite, (eta_route, eta_action))):
        raise ValueError("Progress weights must be finite")
    base = _vector(base, "base")
    size = len(base)
    anchors = _keys(anchors, size, "anchors")
    phases = _keys(phases, size, "phases")
    experts = _keys(experts, size, "experts")
    if any(isinstance(e, bool) or not isinstance(e, Integral) or e < 0 for e in experts):
        raise ValueError("Recorded experts must be nonnegative integers")
    if progress is None:
        if eta_route or eta_action:
            raise ValueError("Progress values are required with nonzero progress weights")
        progress = torch.zeros_like(base)
    progress = _vector(progress, "progress", base.device)
    if progress.shape != base.shape:
        raise ValueError("progress must contain one value per valid step")

    route_target = base + eta_route * progress
    action_target = base + eta_action * progress
    context_mean = torch.empty_like(route_target)
    contexts = list(zip(anchors, phases))
    for rows in _groups(contexts).values():
        context_mean[rows] = route_target[rows].mean()

    shrunk = context_mean.clone()
    count = torch.empty_like(base, dtype=torch.long)
    for rows in _groups(zip(contexts, experts)).values():
        n = len(rows)
        count[rows] = n
        if n >= min_group_size:
            mean = context_mean[rows[0]]
            shrunk[rows] = mean + n / (n + alpha) * (route_target[rows].mean() - mean)
    return Credit(shrunk - context_mean, action_target - shrunk, route_target,
                  action_target, context_mean, shrunk, count)


def _relative_advantages(values, groups, mode, episode_level=False):
    result = torch.empty_like(values)
    for rows in groups.values():
        group = values[rows]
        if len(rows) == 1:
            centered = group if episode_level else torch.zeros_like(group)
            scale = 1.0
        else:
            centered = group - group.mean()
            scale = group.std() if mode == "mean_std_norm" else 1.0
        if mode == "mean_std_norm":
            centered = centered / (scale + 1e-6)
        result[rows] = centered
    return result


@torch.no_grad()
def gigpo_credit(rewards, tasks, episodes, anchors, *, gamma=0.95, step_weight=1.0,
                 mode="mean_std_norm"):
    if not 0 <= gamma <= 1 or not isfinite(step_weight):
        raise ValueError("gamma must lie in [0, 1] and step_weight must be finite")
    if mode not in {"mean_std_norm", "mean_norm"}:
        raise ValueError("mode must be mean_std_norm or mean_norm")
    rewards = _vector(rewards, "rewards")
    size = len(rewards)
    tasks = _keys(tasks, size, "tasks")
    episodes = _keys(episodes, size, "episodes")
    anchors = _keys(anchors, size, "anchors")

    episode_returns = torch.empty_like(rewards)
    step_returns = torch.empty_like(rewards)
    for rows in _groups(zip(tasks, episodes)).values():
        episode_returns[rows] = rewards[rows].sum()
        future = 0.0
        for row in reversed(rows):
            future = rewards[row] + gamma * future
            step_returns[row] = future

    macro = _relative_advantages(episode_returns, _groups(tasks), mode, episode_level=True)
    micro = _relative_advantages(step_returns, _groups(zip(tasks, anchors)), mode)
    return macro + step_weight * micro
