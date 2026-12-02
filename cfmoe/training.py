from copy import deepcopy

import torch

from .credit import factorize_credit, gigpo_credit
from .objective import cfmoe_loss
from .rollout import RECIPES


class Trainer:
    def __init__(self, policy, benchmark):
        recipe = RECIPES[benchmark]
        self.policy = policy
        self.policy.router.float()
        frozen = {id(p): p for p in policy.parameters() if not p.requires_grad}
        self.reference = deepcopy(policy, frozen).requires_grad_(False).eval()
        self.minibatch_steps = None if benchmark == "bfcl" else recipe.task_batch_size
        self.train_top_p = recipe.train_top_p
        self.kl_cap = None if benchmark == "bfcl" else 10.0
        self.optimizer = torch.optim.AdamW(
            [p for p in policy.parameters() if p.requires_grad],
            lr=recipe.actor_lr, weight_decay=0.0,
        )

    def _step_loss(self, step, route_advantage, action_advantage):
        args = (step.prompt_ids, step.action_ids, step.expert, step.temperature)
        top_p = step.top_p if step.top_p is not None else 1.0
        with torch.no_grad():
            ref = self.reference.action_log_probs(*args)
        selected = self.policy.route_log_probs(step.prompt_ids)[step.expert]
        if top_p == 1.0:
            current = model_log_probs = self.policy.action_log_probs(*args)
        else:
            current, model_log_probs = self.policy.action_scores(*args, top_p=top_p)
        current = current.unsqueeze(0)
        return cfmoe_loss(
            selected.view(1), current, step.old_log_probs.to(current).unsqueeze(0), ref.unsqueeze(0),
            route_advantage.view(1), action_advantage.view(1), torch.ones_like(current, dtype=torch.bool),
            model_log_probs=model_log_probs.unsqueeze(0), kl_cap=self.kl_cap,
        )

    def update(self, steps, base_credit=None):
        steps = list(steps)
        if not steps:
            raise ValueError("A rollout batch must contain at least one valid step")
        for step in steps:
            if step.top_p is None and self.train_top_p < 1:
                raise ValueError("BFCL replay requires the rollout top_p and post-filter old_log_probs")
            if step.top_p is not None and not 0 < step.top_p <= 1:
                raise ValueError("Recorded top_p must lie in (0, 1]")
        device = next(self.policy.router.parameters()).device
        anchors = [s.anchor for s in steps]
        if base_credit is None:
            base_credit = gigpo_credit(
                [s.reward for s in steps], [s.task for s in steps],
                [s.episode for s in steps], anchors,
            )
        credit = factorize_credit(
            base_credit, anchors, [s.phase for s in steps], [s.expert for s in steps],
            [s.progress for s in steps],
        )
        route, action = credit.route.to(device), credit.action.to(device)
        totals = torch.zeros(4, device=device)
        norms = []
        size = self.minibatch_steps or len(steps)
        for start in range(0, len(steps), size):
            stop = min(start + size, len(steps))
            self.optimizer.zero_grad(set_to_none=True)
            for i in range(start, stop):
                losses = self._step_loss(steps[i], route[i], action[i])
                (losses.total / (stop - start)).backward()
                totals += torch.stack(losses).detach()
            norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            norms.append(norm.detach())
        total, expert, router, kl = (totals / len(steps)).tolist()
        return {
            "loss": total, "expert_loss": expert, "router_loss": router,
            "reference_kl": kl, "grad_norm": torch.stack(norms).mean().item(),
            "optimizer_steps": len(norms), "steps": len(steps),
            "tokens": sum(s.action_ids.numel() for s in steps),
        }
