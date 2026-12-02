import math
import unittest
from dataclasses import replace

import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from cfmoe import (
    CFMoEPolicy, Observation, RECIPES, Step, Trainer, Transition, cfmoe_loss,
    collect_rollouts, comparison_key, factorize_credit,
)
from cfmoe.model import RoutedLinear


def small_policy(vocab_size=32, dtype=torch.float32, dropout=0.05):
    config = Qwen3Config(
        vocab_size=vocab_size, hidden_size=16, intermediate_size=32, head_dim=8,
        num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=1,
        max_position_embeddings=64, eos_token_id=vocab_size - 1, pad_token_id=0,
    )
    model = CFMoEPolicy(Qwen3ForCausalLM(config).to(dtype), dropout=dropout)
    with torch.no_grad():
        for layer in model.modules():
            if isinstance(layer, RoutedLinear):
                layer.shared.up.weight.normal_(std=0.04)
                for adapter in layer.private:
                    adapter.up.weight.normal_(std=0.04)
    return model


class ScalarPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(1, 1)
        self.value = nn.Parameter(torch.tensor(-4.0))

    def route_log_probs(self, prompt):
        return self.router.weight.view(1).log_softmax(dim=0)

    def action_log_probs(self, prompt, action, expert, temperature):
        return self.value.expand(action.numel())


def record(length, episode=0, top_p=1.0):
    ids = torch.ones(length, dtype=torch.long)
    return Step("task", episode, "obs", "phase", ids[:1], 0, ids,
                torch.full((length,), -4.0), 0.0, 0.0, 0.7, top_p)


class ConsistencyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(87)
        torch.set_num_threads(1)

    def test_credit_shrinkage_and_singleton(self):
        base = torch.tensor([0.0, 2.0, 4.0, 6.0, 3.0])
        credit = factorize_credit(base, ["x"] * 5, ["p"] * 5, [0, 0, 1, 1, 2], [0] * 5)
        torch.testing.assert_close(credit.route, torch.tensor([-2/3, -2/3, 2/3, 2/3, 0]))
        torch.testing.assert_close(credit.action + credit.route, base - base.mean())

    def test_dropout_replay_and_gradient_boundaries(self):
        policy = small_policy().train()
        trainer = Trainer(policy, "bfcl")
        prompt = torch.tensor([1, 3, 5])
        for top_p in (0.95, 1.0):
            expert, ids, old = policy.sample_action(prompt, 5, top_p=top_p)
            replay = policy.action_log_probs(prompt, ids, expert, top_p=top_p)
            torch.testing.assert_close((replay - old).exp(), torch.ones_like(old), rtol=2e-5, atol=2e-6)
            step = Step("t", 0, "x", "p", prompt, expert, ids, old, 1.0, 0.0, 0.7, top_p)
            losses = trainer._step_loss(step, torch.tensor(1.0), torch.tensor(1.0))
            torch.testing.assert_close(losses.kl, torch.tensor(0.0), rtol=0, atol=1e-7)
            self.assertTrue(policy.backbone.training)
            torch.testing.assert_close(policy.route_log_probs(prompt), policy.route_log_probs(prompt))
            policy.zero_grad(set_to_none=True)
            losses.router.backward()
            self.assertTrue(all(p.grad is None for p in policy.backbone.parameters()))
            self.assertGreater(float(policy.router[-1].weight.grad.norm()), 0)
            policy.zero_grad(set_to_none=True)
            (losses.expert + 0.01 * losses.kl).backward()
            self.assertTrue(all(p.grad is None for p in policy.router.parameters()))
            layer = next(m for m in policy.modules() if isinstance(m, RoutedLinear))
            self.assertGreater(float(layer.shared.up.weight.grad.norm()), 0)
            self.assertGreater(float(layer.private[expert].up.weight.grad.norm()), 0)
            self.assertTrue(all(adapter.up.weight.grad is None for i, adapter in enumerate(layer.private) if i != expert))
            self.assertTrue(all(p.grad is None for p in trainer.reference.parameters()))

    def test_bfcl_sampling_and_current_support_change(self):
        policy = small_policy(vocab_size=3, dropout=0.03)
        logits = nn.Parameter(torch.tensor([0.96, 0.03, 0.01]).log())
        policy.backbone.lm_head.register_forward_hook(lambda module, inputs, out: (0.7 * logits).expand_as(out))
        policy.backbone.generation_config.repetition_penalty = 4.0

        class Env:
            def reset(self):
                return Observation(torch.tensor([1, 0]), "question", "question", "simple")

            def step(self, text):
                return Transition(None, 1.0, True, {}, "")

        rows = collect_rollouts(policy, "bfcl", ["task"], lambda task: Env(), lambda ids: "lookup()",
                                recipe=replace(RECIPES["bfcl"], branches=1, max_new_tokens=1))
        step = rows[0]
        self.assertEqual(step.top_p, 0.95)
        self.assertEqual(step.action_ids.tolist(), [0])
        torch.testing.assert_close(step.old_log_probs.exp(), torch.ones(1))
        args = (step.prompt_ids, step.action_ids, step.expert, step.temperature)
        behavior, raw = policy.action_scores(*args, top_p=step.top_p)
        torch.testing.assert_close(behavior, step.old_log_probs)
        torch.testing.assert_close(raw.exp(), torch.tensor([0.96]))
        reference = raw.detach()
        with torch.no_grad():
            logits.copy_(torch.tensor([0.02, 0.96, 0.02]).log())
        current, raw = policy.action_scores(*args, top_p=step.top_p)
        self.assertEqual((current - step.old_log_probs).exp().item(), 0.0)
        loss = cfmoe_loss(torch.zeros(1), current[None], step.old_log_probs[None], reference[None],
                          torch.zeros(1), torch.ones(1), torch.ones(1, 1, dtype=torch.bool),
                          model_log_probs=raw[None])
        self.assertEqual(loss.expert.item(), 0.0)
        self.assertTrue(torch.isfinite(loss.total).item())
        loss.total.backward()
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_router_master_precision(self):
        policy = small_policy(dtype=torch.bfloat16)
        trainer = Trainer(policy, "alfworld")
        weight = policy.router[-1].weight
        self.assertEqual(weight.dtype, torch.float32)
        before = weight.detach().clone()
        (-policy.route_log_probs([1, 3, 5, 7])[1]).backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        trainer.optimizer.step()
        expected = weight.grad.ne(0)
        self.assertGreater(expected.sum().item(), 0)
        self.assertTrue((before != weight)[expected].all().item())
        self.assertEqual(trainer.optimizer.state[weight]["exp_avg"].dtype, torch.float32)

    def test_interactive_phases(self):
        history = "Earlier: click[buy now]. Your current observation is: "
        cases = [
            ("Results Next >", history + "click[next >]", "results"),
            ("Page 2", history + "click[< prev]", "results"),
            ("Page 1 (Total results: 2)", history + "2 products", "results"),
            ("Products", "[next]", "results"),
            ("Detail", "Buy Now [prev]", "product"),
            ("Search", history + "search[<your query>]", "search"),
        ]
        for raw, rendered, expected in cases:
            state = Observation(torch.ones(1, dtype=torch.long), raw, rendered)
            self.assertEqual(comparison_key("webshop", "task", state), (("task", raw), expected))
        for raw, expected in (("room", "exploration"), ("carrying a mug in the hall", "object_in_hand")):
            state = Observation(torch.ones(1, dtype=torch.long), raw, raw)
            self.assertEqual(comparison_key("alfworld", "task", state), (("task", raw), expected))

    def test_masked_loss_and_trainer_reduction(self):
        model = ScalarPolicy()
        trainer = Trainer(model, "bfcl")
        metrics = trainer.update([record(1), record(3, 1)], base_credit=[1.0, -1.0])
        value = torch.tensor(-4.0, requires_grad=True)
        mask = torch.tensor([[1, 0, 0], [1, 1, 1], [0, 0, 0]], dtype=torch.bool)
        new = value.expand(3, 3).masked_fill(~mask, float("-inf"))
        loss = cfmoe_loss(torch.zeros(3), new, new.detach(), new.detach(), torch.zeros(3),
                          torch.tensor([1.0, -1.0, 99.0]), mask)
        self.assertEqual(loss.expert.item(), metrics["expert_loss"])
        loss.total.backward()
        torch.testing.assert_close(value.grad, model.value.grad)
        torch.testing.assert_close(loss.expert, torch.tensor(0.0))
        empty = torch.full((2, 3), float("-inf"), requires_grad=True)
        empty_mask = torch.zeros_like(empty, dtype=torch.bool)
        zero = cfmoe_loss(torch.zeros(2), empty, empty.detach(), empty.detach(), torch.zeros(2),
                          torch.ones(2), empty_mask)
        self.assertEqual(zero.total.item(), 0.0)
        zero.total.backward()
        torch.testing.assert_close(empty.grad, torch.zeros_like(empty))
        with self.assertRaisesRegex(ValueError, "rollout top_p"):
            trainer.update([record(1, top_p=None)])

    def test_reference_kl_by_benchmark(self):
        for benchmark in ("bfcl", "alfworld", "webshop"):
            model = ScalarPolicy()
            trainer = Trainer(model, benchmark)
            with torch.no_grad():
                trainer.reference.value.fill_(-1.0)
            values = trainer._step_loss(record(1), torch.zeros(1), torch.zeros(1))
            values.kl.backward()
            if benchmark == "bfcl":
                self.assertAlmostEqual(values.kl.item(), math.expm1(3) - 3, places=5)
            else:
                self.assertEqual(values.kl.item(), 10.0)
                self.assertEqual(model.value.grad.item(), 0.0)
                with torch.no_grad():
                    model.value.fill_(-200.0)
                model.zero_grad()
                extreme = trainer._step_loss(record(1), torch.zeros(1), torch.zeros(1))
                extreme.total.backward()
                self.assertEqual(extreme.kl.item(), 10.0)
                self.assertEqual(model.value.grad.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
