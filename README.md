# CF-MoE

**[Oral] AAAI 2027** · [Paper](https://arxiv.org/abs/2612.16587) · [PDF](https://arxiv.org/pdf/2612.16587) · [Quick start](#quick-start) · [Training and inference](#training-and-inference) · [Citation](#citation)

**Decision-Aligned Credit Factorization for Mixture-of-Experts Agents**

Qiwei Zeng, Linhao Wang, Jinghao Lin, Kaixing Zhu, Yixi Tang, Jiawei Li, Zongbo Yu, Yuhao Sun, Shengjie Zhu, Kai Ruan, Hao Wang, Jinman Kim, Lei Bi

A shopping agent can choose the right expert for a product search and still write a poor query. Should the router and the expert both be penalized for that query?

CF-MoE separates these two decisions. At each environment step, the router selects one expert, and that expert generates the entire action. Each receives a different learning signal:

- **Expert selection.** The router’s signal is the selected expert’s estimated performance minus the average for that context. When observations are scarce, CF-MoE pulls the estimate toward the context average.
- **Action generation.** The expert’s signal is the action’s training target minus that expert’s estimated performance in the same context.

**[Try the interactive example](https://nidhogg32.github.io/#credit)** ([Chinese version](https://nidhogg32.github.io/?lang=zh#credit)). Adjust the shrinkage parameter to see how the credit for a single action can change sign even when the five observations from the [unit test](tests/test_consistency.py) stay fixed.

See [credit.py](cfmoe/credit.py) for the two signals and [objective.py](cfmoe/objective.py) for the losses that use them.

## Results

CF-MoE outperformed PA-MoE in all nine comparisons at the original matched training budgets. The table shows **gains in percentage points** over PA-MoE, averaged across three seeds. See [Table 1A of the paper](https://arxiv.org/html/2612.16587v4) for absolute scores and confidence intervals.

| Benchmark | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
| :--- | ---: | ---: | ---: |
| BFCL v4 | +5.625 | +6.000 | +3.667 |
| WebShop | +4.800 | +13.800 | +8.200 |
| ALFWorld | +9.762 | +10.476 | +10.238 |

## Quick start

Use Python 3.9 or later in a clean environment. Run these commands from the repository root:

```sh
python3 -m pip install .
python3 -m cfmoe
python3 -m unittest discover -s tests -v
```

The [CPU self-check](cfmoe/__main__.py) runs one training update with a tiny, randomly initialized Qwen3 model in a two-step environment. It prints `"status": "ok"` on success. You can run this check without a checkpoint or benchmark data. The last command runs the [consistency tests](tests/test_consistency.py).

## Training and inference

For benchmark training, supply a Qwen3 checkpoint (`model_path`), a rank-32 PEFT LoRA adapter (`sft_adapter`), and your own task environments. The adapter must cover the Q, K, V, O, gate, up, and down projections. Set `benchmark` to `bfcl`, `webshop`, or `alfworld`.

### Training loop

```python
from functools import partial

from transformers import AutoTokenizer

from cfmoe import CFMoEPolicy, Trainer, collect_rollouts


def train(model_path, sft_adapter, benchmark, task_batches, make_env, device="cuda"):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    decode = partial(tokenizer.decode, skip_special_tokens=True)
    policy = CFMoEPolicy.from_pretrained(model_path, sft_adapter, benchmark, device=device)
    trainer = Trainer(policy, benchmark)
    for task_ids in task_batches:
        steps = collect_rollouts(policy, benchmark, task_ids, make_env, decode)
        trainer.update(steps)
    return policy
```

### Environment interface

Each batch in `task_batches` must contain at least one task ID, with no duplicates. Each call to `make_env(task_id)` must return a fresh environment with two methods:

- `reset()` returns `Observation(prompt_ids, raw_text, rendered_text, category)`. Pass a nonempty, unpadded 1D token tensor, the current observation text, and the prompt with history. BFCL also requires `category`.
- `step(action_text)` returns `Transition(observation, reward, done, info, raw_after)`. Set `raw_after` to the observation text after the action. Only terminal steps may use `None` for the next observation.

### Inference

Call `cfmoe.inference_action(policy, prompt_ids, benchmark)` to get the selected expert ID and the generated action token IDs. See [rollout.py](cfmoe/rollout.py) for the environment interface and benchmark settings.

## Citation

```bibtex
@inproceedings{zeng2027cfmoe,
  title     = {{CF-MoE}: Decision-Aligned Credit Factorization for Mixture-of-Experts Agents},
  author    = {Zeng, Qiwei and Wang, Linhao and Lin, Jinghao and
               Zhu, Kaixing and Tang, Yixi and Li, Jiawei and
               Yu, Zongbo and Sun, Yuhao and Zhu, Shengjie and
               Ruan, Kai and Wang, Hao and Kim, Jinman and
               Bi, Lei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.16587}
}
```
