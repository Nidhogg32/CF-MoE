import ast
from dataclasses import dataclass
from typing import Hashable, Mapping, Optional

import torch


@dataclass(frozen=True)
class Recipe:
    horizon: int
    branches: int
    max_new_tokens: int
    actor_lr: float
    dropout: float
    train_top_p: float
    eval_temperature: float
    task_batch_size: int
    iterations: int


RECIPES = {
    "bfcl": Recipe(
        horizon=1, branches=3, max_new_tokens=512, actor_lr=2e-6, dropout=0.03,
        train_top_p=0.95, eval_temperature=0.7, task_batch_size=30, iterations=28,
    ),
    "webshop": Recipe(
        horizon=15, branches=3, max_new_tokens=256, actor_lr=2e-6, dropout=0.05,
        train_top_p=1.0, eval_temperature=0.7, task_batch_size=30, iterations=8,
    ),
    "alfworld": Recipe(
        horizon=50, branches=4, max_new_tokens=32, actor_lr=1e-6, dropout=0.05,
        train_top_p=1.0, eval_temperature=0.4, task_batch_size=8, iterations=120,
    ),
}


@dataclass(frozen=True)
class Observation:
    prompt_ids: torch.Tensor
    raw_text: str
    rendered_text: str
    category: Optional[str] = None


@dataclass(frozen=True)
class Transition:
    observation: Optional[Observation]
    reward: float
    done: bool
    info: Mapping
    raw_after: str


@dataclass(frozen=True)
class Step:
    task: Hashable
    episode: Hashable
    anchor: Hashable
    phase: str
    prompt_ids: torch.Tensor
    expert: int
    action_ids: torch.Tensor
    old_log_probs: torch.Tensor
    reward: float
    progress: float
    temperature: float
    top_p: Optional[float] = None


def _webshop_phase(state):
    rendered = state.rendered_text.lower()
    current = rendered.rpartition("your current observation is:")[2]
    for text in (state.raw_text.lower(), current):
        if "buy now" in text:
            return "product"
        if any(marker in text for marker in ("[prev]", "[next]", "next >", "< prev", "total results:")):
            return "results"
        if "search[<your query>]" in text or text.strip(" []'\n\t") == "search":
            return "search"
    return "search"


def comparison_key(benchmark, task, state):
    if benchmark == "bfcl":
        if not state.category:
            raise ValueError("BFCL observations require a category")
        return task, state.category
    if benchmark == "webshop":
        phase = _webshop_phase(state)
    elif benchmark == "alfworld":
        text = state.rendered_text.lower()
        if "carrying" in text or "holding" in text:
            phase = "object_in_hand"
        elif "nothing happens" in text or "not a valid" in text:
            phase = "recovery"
        else:
            phase = "exploration"
    else:
        raise ValueError(f"Unknown benchmark {benchmark!r}")
    return (task, state.raw_text), phase


def transition_progress(benchmark, action, before, transition):
    if benchmark == "bfcl":
        try:
            tree = ast.parse(action.split("</think>")[-1].strip())
        except (SyntaxError, ValueError):
            return 0.0
        return float(any(isinstance(node, ast.Call) for node in ast.walk(tree)))
    if "progress" in transition.info:
        return float(transition.info["progress"])
    valid = transition.info.get("is_action_valid", True)
    return 0.02 if valid and before != transition.raw_after else 0.0


def collect_rollouts(policy, benchmark, tasks, make_env, decode, *, recipe=None, eos_token_id=None):
    settings = recipe or RECIPES[benchmark]
    tasks = list(tasks)
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("Expected a nonempty batch of distinct task IDs")
    if min(settings.horizon, settings.branches, settings.max_new_tokens) < 1:
        raise ValueError("Rollout lengths and branch count must be positive")
    records = []
    for task in tasks:
        for branch in range(settings.branches):
            env = make_env(task)
            try:
                state = env.reset()
                for _ in range(settings.horizon):
                    anchor, phase = comparison_key(benchmark, task, state)
                    prompt = torch.as_tensor(state.prompt_ids).detach().cpu().clone()
                    expert, action, old = policy.sample_action(
                        prompt, settings.max_new_tokens, temperature=0.7, top_p=settings.train_top_p,
                        eos_token_id=eos_token_id, sample_router=True,
                    )
                    text = decode(action.tolist())
                    before = state.raw_text
                    transition = env.step(text)
                    records.append(Step(
                        task, branch, anchor, phase, prompt, expert, action.detach().cpu(),
                        old.detach().cpu(), float(transition.reward),
                        transition_progress(benchmark, text, before, transition), 0.7, settings.train_top_p,
                    ))
                    if transition.done:
                        break
                    state = transition.observation
                    if state is None:
                        raise ValueError("A nonterminal transition requires the next observation")
            finally:
                close = getattr(env, "close", None)
                if close is not None:
                    close()
    return records


def inference_action(policy, prompt_ids, benchmark, *, eos_token_id=None):
    recipe = RECIPES[benchmark]
    expert, tokens, _ = policy.sample_action(
        prompt_ids, recipe.max_new_tokens, temperature=recipe.eval_temperature,
        top_p=1.0, eos_token_id=eos_token_id, sample_router=False, record_log_probs=False,
    )
    return expert, tokens
