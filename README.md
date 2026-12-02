# CF-MoE

CF-MoE 在每个环境步选择一个专家生成完整动作，分别为专家选择和动作生成分配信用。

## 安装

在源码目录安装并运行 CPU 自检。

```sh
python3 -m pip install .
python3 -m cfmoe
```

## 使用

`model_path` 指向 Qwen3 模型，`sft_adapter` 指向覆盖 Q/K/V/O 和 gate/up/down 投影的 rank-32 PEFT LoRA 适配器。`benchmark` 可取 `bfcl`、`webshop` 或 `alfworld`。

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

每批任务 ID 互不重复。`make_env(task_id)` 每次创建一个独立环境。

- `reset()` 返回 `Observation(prompt_ids, raw_text, rendered_text, category)`。提示 token 为一维无填充序列，两个文本字段分别对应当前原始观测和含历史的提示。BFCL 需要填写 `category`。
- `step(action_text)` 返回 `Transition(observation, reward, done, info, raw_after)`。`raw_after` 是动作后的原始观测文本。终止步可将 `observation` 设为 `None`。

推理时调用 `cfmoe.inference_action(policy, prompt_ids, benchmark)`，返回专家编号和动作 token。
