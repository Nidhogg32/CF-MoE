import json
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationConfig, TopPLogitsWarper


TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
_active_expert = ContextVar("cfmoe_active_expert", default=None)


@contextmanager
def _policy_branch(backbone, expert):
    training = backbone.training
    token = _active_expert.set(expert)
    try:
        if training:
            backbone.eval()
        yield
    finally:
        _active_expert.reset(token)
        if training:
            backbone.train()


def _selected_log_probs(scores, tokens):
    return F.log_softmax(scores, dim=-1).gather(-1, tokens[:, None]).squeeze(-1)


class LoRA(nn.Module):
    def __init__(self, linear, rank, alpha, dropout):
        super().__init__()
        options = {"device": linear.weight.device, "dtype": torch.float32}
        self.down = nn.Linear(linear.in_features, rank, bias=False, **options)
        self.up = nn.Linear(rank, linear.out_features, bias=False, **options)
        self.dropout = nn.Dropout(dropout)
        self.scale = alpha / rank
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs):
        x = self.dropout(inputs.to(self.down.weight.dtype))
        return self.up(self.down(x)) * self.scale


class RoutedLinear(nn.Module):
    def __init__(self, linear, num_experts, shared_rank, private_rank, private_alpha, dropout):
        super().__init__()
        self.base = linear
        self.shared = LoRA(linear, shared_rank, 2 * shared_rank, dropout)
        self.private = nn.ModuleList(
            LoRA(linear, private_rank, private_alpha, dropout) for _ in range(num_experts)
        )

    def forward(self, inputs):
        base = self.base(inputs)
        result = base + self.shared(inputs)
        expert = _active_expert.get()
        if expert is not None:
            result = result + self.private[expert](inputs)
        return result.to(base.dtype)


def _sft_weights(directory):
    safe = directory / "adapter_model.safetensors"
    if safe.is_file():
        from safetensors.torch import load_file

        return load_file(str(safe))
    for name in ("adapter_model.bin", "pytorch_model.bin"):
        if (directory / name).is_file():
            state = torch.load(directory / name, map_location="cpu", weights_only=True)
            return state.get("state_dict", state)
    raise FileNotFoundError(f"Missing PEFT adapter weights in {directory}")


def _initialize_private(sft_adapter, private_rank, targets):
    config = json.loads((Path(sft_adapter) / "adapter_config.json").read_text())
    if (config["r"] != private_rank or set(config["target_modules"]) != TARGETS
            or config.get("bias", "none") != "none"
            or any(config.get(k) for k in ("use_rslora", "use_dora", "rank_pattern", "alpha_pattern",
                                           "fan_in_fan_out", "modules_to_save"))):
        raise ValueError("Expected a uniform-rank standard LoRA SFT adapter on the seven Qwen projections")
    state = _sft_weights(Path(sft_adapter))
    source = {k.removeprefix("base_model.model."): v for k, v in state.items()}
    expected = {f"{path}.lora_{side}.weight" for path, _ in targets for side in ("A", "B")}
    if set(source) != expected:
        raise ValueError("SFT tensor names do not match the backbone's LoRA projection names")
    return float(config["lora_alpha"]), source


class CFMoEPolicy(nn.Module):
    def __init__(self, backbone, num_experts=4, shared_rank=8, private_rank=32,
                 dropout=0.05, sft_adapter=None):
        super().__init__()
        if min(num_experts, shared_rank, private_rank) < 1:
            raise ValueError("Expert count and LoRA ranks must be positive")
        if getattr(backbone, "is_gradient_checkpointing", False):
            backbone.gradient_checkpointing_disable()
        targets = [(path, layer) for path, layer in backbone.named_modules()
                   if path.rsplit(".", 1)[-1] in TARGETS and isinstance(layer, nn.Linear)]
        if {name.rsplit(".", 1)[-1] for name, _ in targets} != TARGETS:
            raise ValueError("Backbone must expose all seven Qwen linear projections")
        private_alpha, source = 2 * private_rank, {}
        if sft_adapter is not None:
            private_alpha, source = _initialize_private(sft_adapter, private_rank, targets)
        self.backbone = backbone.requires_grad_(False)
        for path, layer in targets:
            wrapped = RoutedLinear(layer, num_experts, shared_rank, private_rank, private_alpha, dropout)
            if source:
                with torch.no_grad():
                    for adapter in wrapped.private:
                        for name, matrix in (("A", adapter.down), ("B", adapter.up)):
                            tensor = source[f"{path}.lora_{name}.weight"]
                            if tensor.shape != matrix.weight.shape:
                                raise ValueError(f"Wrong SFT tensor shape for {path}.lora_{name}")
                            matrix.weight.copy_(tensor)
            parent, _, name = path.rpartition(".")
            setattr(backbone.get_submodule(parent), name, wrapped)
        self.num_experts = num_experts
        width = backbone.config.hidden_size
        hidden = max(width // 2, 128)
        self.router = nn.Sequential(
            nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, num_experts + 1)
        ).to(device=targets[0][1].weight.device, dtype=torch.float32)
        self.train(backbone.training)

    @classmethod
    def from_pretrained(cls, model_path, sft_adapter, benchmark, *, device, dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM
        from .rollout import RECIPES

        dropout = RECIPES[benchmark].dropout
        backbone = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dtype, attn_implementation="sdpa",
        )
        return cls(backbone, sft_adapter=sft_adapter, dropout=dropout).to(device)

    def _ids(self, values):
        ids = torch.as_tensor(values, device=self.router[0].weight.device, dtype=torch.long)
        if ids.ndim != 1 or ids.numel() == 0:
            raise ValueError("Expected a nonempty unpadded sequence of token ids")
        return ids

    def route_log_probs(self, prompt_ids):
        ids = self._ids(prompt_ids)
        with torch.no_grad(), _policy_branch(self.backbone, None):
            output = self.backbone.base_model(input_ids=ids[None], use_cache=False, return_dict=True)
            state = output.last_hidden_state[0, -1]
        logits = self.router(state.detach().to(self.router[0].weight.dtype))
        return F.log_softmax(logits[:self.num_experts].float(), dim=-1)

    def action_scores(self, prompt_ids, action_ids, expert, temperature=0.7, top_p=1.0):
        if not 0 <= expert < self.num_experts or not isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid expert, temperature or top_p")
        prompt, action = self._ids(prompt_ids), self._ids(action_ids)
        prefix = torch.cat((prompt, action[:-1]))
        with _policy_branch(self.backbone, expert):
            output = self.backbone(
                input_ids=prefix[None], logits_to_keep=action.numel(), use_cache=False, return_dict=True,
            )
        logits = output.logits[0, -action.numel():].float() / temperature
        model_log_probs = _selected_log_probs(logits, action)
        if top_p == 1.0:
            return model_log_probs, model_log_probs
        nucleus = TopPLogitsWarper(float(top_p))(None, logits)
        return _selected_log_probs(nucleus, action), model_log_probs

    def action_log_probs(self, prompt_ids, action_ids, expert, temperature=0.7, top_p=1.0):
        behavior, _ = self.action_scores(prompt_ids, action_ids, expert, temperature, top_p)
        return behavior

    @torch.no_grad()
    def sample_action(self, prompt_ids, max_new_tokens, temperature=0.7, top_p=1.0,
                      eos_token_id=None, sample_router=True, record_log_probs=True):
        if max_new_tokens < 1 or not isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid decoding parameters")
        prompt = self._ids(prompt_ids)
        route = self.route_log_probs(prompt)
        selection = torch.multinomial(route.exp(), 1) if sample_router else route.argmax()
        expert = int(selection.item())
        options = {}
        if eos_token_id is not None:
            options["eos_token_id"] = eos_token_id
            options["pad_token_id"] = eos_token_id if isinstance(eos_token_id, int) else eos_token_id[0]
        with _policy_branch(self.backbone, expert):
            result = self.backbone.generate(
                input_ids=prompt[None], attention_mask=torch.ones_like(prompt[None]),
                generation_config=GenerationConfig(), use_model_defaults=False,
                max_new_tokens=max_new_tokens, do_sample=True, num_beams=1, top_k=0, top_p=top_p,
                temperature=temperature, return_dict_in_generate=record_log_probs,
                output_scores=record_log_probs, use_cache=True, **options,
            )
        if not record_log_probs:
            return expert, result[0, prompt.numel():], None
        action = result.sequences[0, prompt.numel():]
        old = torch.cat([
            _selected_log_probs(scores, token.view(1)) for scores, token in zip(result.scores, action)
        ])
        return expert, action, old
