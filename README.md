# CF-MoE

**[Oral] AAAI 2027** · [Paper](https://arxiv.org/abs/2612.16587) · [PDF](https://arxiv.org/pdf/2612.16587) · [Quick start](#quick-start) · [中文说明](#中文说明) · [Citation](#citation)

**Decision-Aligned Credit Factorization for Mixture-of-Experts Agents**

Qiwei Zeng, Linhao Wang, Jinghao Lin, Kaixing Zhu, Yixi Tang, Jiawei Li, Zongbo Yu, Yuhao Sun, Shengjie Zhu, Kai Ruan, Hao Wang, Jinman Kim, Lei Bi

A shopping agent can choose the right expert for a product search and still write a poor query. Should both decisions receive the same feedback? In CF-MoE, the router chooses one expert per environment step. That expert generates the entire action. Reinforcement learning assigns a separate signal to each decision.

- **Expert selection.** The router learns how well the selected expert performs relative to the average in comparable contexts. With few observations, CF-MoE shrinks the estimate toward that average.
- **Action generation.** The expert learns from the difference between the action’s training target and the estimated performance of that expert in the same context.

**[Try the interactive example](https://nidhogg32.github.io/#credit)** to see why the same action can receive negative or positive credit. Adjust the shrinkage parameter while holding the five synthetic observations from the [unit test](tests/test_consistency.py) fixed.

See [credit.py](cfmoe/credit.py) for the two signals and [objective.py](cfmoe/objective.py) for the losses that use them.

## Results

CF-MoE outperformed PA-MoE in all nine comparisons at the original matched training budgets. The table shows **gains in percentage points** over PA-MoE, averaged across three seeds. See [Table 1A of the paper](https://arxiv.org/html/2612.16587v4) for absolute scores and confidence intervals.

| Benchmark | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
| :--- | ---: | ---: | ---: |
| BFCL v4 | +5.625 | +6.000 | +3.667 |
| WebShop | +4.800 | +13.800 | +8.200 |
| ALFWorld | +9.762 | +10.476 | +10.238 |

## Quick start

From the repository root, use Python 3.9 or later in a clean environment.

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

Each batch in `task_batches` must contain at least one task ID, with no duplicates. Each call to `make_env(task_id)` must return a fresh environment with the following methods.

- `reset()` returns `Observation(prompt_ids, raw_text, rendered_text, category)`. Pass a nonempty, unpadded 1D token tensor, the current observation text, and the prompt with history. BFCL also requires `category`.
- `step(action_text)` returns `Transition(observation, reward, done, info, raw_after)`. Set `raw_after` to the observation text after the action. Only terminal steps may use `None` for the next observation.

For inference, `cfmoe.inference_action(policy, prompt_ids, benchmark)` returns the expert ID and generated action token IDs. See [rollout.py](cfmoe/rollout.py) for the environment interface and benchmark settings.

## 中文说明

CF-MoE 在每个环境步选择一个专家生成完整动作，分别为专家选择和动作生成分配信用。

例如，购物智能体可能选对了专家，却生成了不合适的检索词。CF-MoE 将所选专家在相似情境下的表现与该情境的平均水平进行比较，用差值更新路由器。样本较少时，专家表现的估计值会向情境均值收缩。专家则根据当前动作的训练目标与该估计值之差来更新。

[交互示例](https://nidhogg32.github.io/?lang=zh#credit)使用[单元测试](tests/test_consistency.py)中的五条模拟记录。保持得分不变，拖动滑块调整收缩强度，就能看到同一个动作的信用如何从负变正。

在论文设定的原始训练预算下，CF-MoE 在三个基准和三种 Qwen3 模型规模组成的九组对比中均优于 PA-MoE。[结果表](#results)列出了三个随机种子的平均提升，单位为百分点。

### 安装

在源码目录安装并运行 CPU 自检。自检使用随机初始化的小型 Qwen3 模型，无需下载预训练权重或基准数据。

```sh
python3 -m pip install .
python3 -m cfmoe
```

### 使用

`model_path` 指向 Qwen3 模型，`sft_adapter` 指向覆盖 Q/K/V/O 和 gate/up/down 投影的 rank-32 PEFT LoRA 适配器。`benchmark` 可取 `bfcl`、`webshop` 或 `alfworld`。

上方的[训练示例](#training-loop)需要自行提供任务批次和环境。每批任务 ID 互不重复。`make_env(task_id)` 每次创建一个独立环境。

- `reset()` 返回 `Observation(prompt_ids, raw_text, rendered_text, category)`。提示 token 为一维无填充序列，两个文本字段分别对应当前原始观测和含历史的提示。BFCL 需要填写 `category`。
- `step(action_text)` 返回 `Transition(observation, reward, done, info, raw_after)`。`raw_after` 是动作后的原始观测文本。终止步可将 `observation` 设为 `None`。

推理时调用 `cfmoe.inference_action(policy, prompt_ids, benchmark)`，返回专家编号和动作 token。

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
