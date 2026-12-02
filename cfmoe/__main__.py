import json
import math
from dataclasses import replace

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from . import CFMoEPolicy, Observation, RECIPES, Trainer, Transition, collect_rollouts


class ExampleEnv:
    def __init__(self, reward):
        self.reward = reward

    def reset(self):
        self.in_room = True
        return Observation(torch.tensor([1, 7, 2]), "room", "room")

    def step(self, text):
        token = int(text.split()[0])
        if self.in_room:
            self.in_room = False
            state = Observation(torch.tensor([1, 7, 2, token, 3]), "hall", "carrying a mug in the hall")
            return Transition(state, 0.0, False, {"is_action_valid": True}, "hall")
        return Transition(None, self.reward, True, {"is_action_valid": True}, "shelf")


def check():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    config = Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, head_dim=8,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
        max_position_embeddings=64, eos_token_id=31, pad_token_id=0,
    )
    model = CFMoEPolicy(Qwen3ForCausalLM(config), dropout=RECIPES["alfworld"].dropout)
    trainer = Trainer(model, "alfworld")
    recipe = replace(RECIPES["alfworld"], max_new_tokens=3, branches=8)
    rewards = iter([0.0, 1.0] * 4)
    steps = collect_rollouts(
        model, "alfworld", ["fixture"], lambda task: ExampleEnv(next(rewards)),
        lambda ids: " ".join(map(str, ids)), recipe=recipe,
    )
    metrics = trainer.update(steps)
    if not math.isfinite(metrics["loss"]) or metrics["grad_norm"] <= 0:
        raise RuntimeError("CPU self-check produced an invalid update")
    if not any(not torch.equal(p, r) for p, r in zip(model.parameters(), trainer.reference.parameters())):
        raise RuntimeError("The optimizer did not update the policy")
    print(json.dumps({"status": "ok", "model": "tiny-random-qwen3", **metrics}, indent=2))


if __name__ == "__main__":
    check()
