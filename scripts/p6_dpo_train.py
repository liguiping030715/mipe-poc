
import json
import math
import random
import time
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)
from peft import LoraConfig, get_peft_model

# ==================================================
# 1. 实验配置
# ==================================================

MODEL_PATH = "models/merged/M2"
DATA_PATH = Path("data/dpo/smoke_train.jsonl")

ADAPTER_PATH = Path("models/checkpoints/M3_dpo_adapter")
MERGED_PATH = Path("models/merged/M3")

EPOCHS = 2
MAX_LENGTH = 1024
LEARNING_RATE = 5e-5
BETA = 0.1
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

assert torch.cuda.is_available()
assert torch.cuda.is_bf16_supported()

for path in [ADAPTER_PATH, MERGED_PATH]:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(
            f"Output already exists: {path}"
        )

# ==================================================
# 2. 前置实验及数据完整性检查
# ==================================================

previous = json.loads(
    Path("results/p5_sft_train.json").read_text(
        encoding="utf-8"
    )
)

assert previous["status"] == "PASS"
assert previous["output_model"] == MODEL_PATH

audit = json.loads(
    Path("results/p2_data_audit.json").read_text(
        encoding="utf-8"
    )
)

assert audit["status"] == "PASS"

manifest = json.loads(
    Path("results/p2_smoke_manifest.json").read_text(
        encoding="utf-8"
    )
)

data_hash = hashlib.sha256(
    DATA_PATH.read_bytes()
).hexdigest()

expected = next(
    item for item in manifest["datasets"]
    if item["path"] == str(DATA_PATH)
)

assert data_hash == expected["sha256"]

rows = [
    json.loads(line)
    for line in DATA_PATH.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert len(rows) == expected["rows"]

print("Input model:", MODEL_PATH)
print("DPO preference pairs:", len(rows))
print("Data integrity: PASS")

# ==================================================
# 3. 构造偏好训练样本
# ==================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

SYSTEM = {
    "role": "system",
    "content": "你是密码技术专业知识问答助手。"
}


def encode_answer(prompt, answer):

    prefix = [SYSTEM] + prompt

    prompt_text = tokenizer.apply_chat_template(
        prefix,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    full_text = tokenizer.apply_chat_template(
        prefix + answer,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False
    )

    assert full_text.startswith(prompt_text)

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False
    )["input_ids"]

    n = len(prompt_ids)

    assert n > 0
    assert full_ids[:n] == prompt_ids
    assert n < len(full_ids) <= MAX_LENGTH

    target_text = tokenizer.decode(
        full_ids[n:],
        skip_special_tokens=True
    ).strip()

    assert target_text == answer[0]["content"].strip()

    return {
        "input_ids": full_ids,
        "prompt_ids": prompt_ids,
        "prompt_length": n,
        "target_tokens": len(full_ids) - n
    }


samples = []

for row in rows:

    assert len(row["prompt"]) == 1
    assert len(row["chosen"]) == 1
    assert len(row["rejected"]) == 1

    assert row["prompt"][0]["role"] == "user"
    assert row["chosen"][0]["role"] == "assistant"
    assert row["rejected"][0]["role"] == "assistant"

    chosen = encode_answer(
        row["prompt"],
        row["chosen"]
    )

    rejected = encode_answer(
        row["prompt"],
        row["rejected"]
    )

    assert chosen["prompt_ids"] == rejected["prompt_ids"]

    assert (
        chosen["input_ids"]
        != rejected["input_ids"]
    )

    samples.append({
        "id": row["id"],
        "chosen": chosen,
        "rejected": rejected
    })

    print(
        row["id"],
        "| Chosen tokens:", chosen["target_tokens"],
        "| Rejected tokens:", rejected["target_tokens"]
    )

print("Preference template validation: PASS")

# ==================================================
# 4. 加载M2参考模型
# ==================================================

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True
).to("cuda")

model.config.use_cache = False

model.requires_grad_(False)
model.eval()

assert not any(
    p.requires_grad
    for p in model.parameters()
)

# ==================================================
# 5. 计算回答序列Log Probability
# ==================================================

def sequence_logprob(model, item):

    ids = torch.tensor(
        [item["input_ids"]],
        dtype=torch.long,
        device="cuda"
    )

    p = item["prompt_length"]

    outputs = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False
    )

    # 自回归预测：位置t预测位置t+1
    # 只计算回答部分，不计算用户提示
    answer_logits = (
        outputs.logits[0, p - 1:-1, :]
        .float()
    )

    targets = ids[0, p:]

    assert answer_logits.shape[0] == targets.numel()

    # 使用FP32计算数值稳定的对数概率
    # 原始DPO使用序列log probability之和
    logprob = -F.cross_entropy(
        answer_logits,
        targets,
        reduction="sum"
    )

    assert torch.isfinite(logprob).item()

    return logprob

# ==================================================
# 6. 预计算并冻结参考模型概率
# ==================================================

reference = {}

print("\nComputing frozen reference log probabilities")

with torch.no_grad():

    for item in samples:

        ref_chosen = sequence_logprob(
            model,
            item["chosen"]
        ).item()

        ref_rejected = sequence_logprob(
            model,
            item["rejected"]
        ).item()

        reference[item["id"]] = {
            "chosen": ref_chosen,
            "rejected": ref_rejected
        }

        print(
            item["id"],
            "| Reference chosen:", round(ref_chosen, 4),
            "| Reference rejected:", round(ref_rejected, 4)
        )

reference_snapshot = json.dumps(
    reference,
    sort_keys=True
)

print("Reference log probability cache: PASS")

# ==================================================
# 7. 注入LoRA，构造Policy Model
# ==================================================

config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.0,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, config)

model.eval()
model.print_trainable_parameters()

trainable = {
    name: p
    for name, p in model.named_parameters()
    if p.requires_grad
}

assert trainable

assert all(
    "lora_" in name
    for name in trainable
)

before = {
    name: p.detach().cpu().clone()
    for name, p in trainable.items()
}

# ==================================================
# 8. 定义标准DPO Loss
# ==================================================

def preference_loss(model, item):

    chosen = sequence_logprob(
        model,
        item["chosen"]
    )

    rejected = sequence_logprob(
        model,
        item["rejected"]
    )

    ref = reference[item["id"]]

    chosen_reward = BETA * (
        chosen - ref["chosen"]
    )

    rejected_reward = BETA * (
        rejected - ref["rejected"]
    )

    margin = (
        chosen_reward - rejected_reward
    )

    loss = -F.logsigmoid(margin)

    return loss, margin


# ==================================================
# 9. 初始DPO数学一致性验证
# ==================================================

initial_losses = []

with torch.no_grad():

    for item in samples:

        # 初始LoRA应保持原模型输出不变
        for key in ["chosen", "rejected"]:

            policy_lp = sequence_logprob(
                model,
                item[key]
            ).item()

            ref_lp = reference[item["id"]][key]

            assert abs(policy_lp - ref_lp) < 0.01, (
                "Initial policy/reference mismatch"
            )

        loss, margin = preference_loss(
            model,
            item
        )

        initial_losses.append(loss.item())

        assert abs(margin.item()) < 0.002

initial_loss = sum(initial_losses) / len(initial_losses)

print("\nInitial DPO Loss:", initial_loss)
print("Expected theoretical Loss:", math.log(2))

assert abs(initial_loss - math.log(2)) < 0.002

print("DPO initial mathematical check: PASS")

# ==================================================
# 10. 正式执行DPO训练
# ==================================================

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

model.train()

optimizer = torch.optim.AdamW(
    trainable.values(),
    lr=LEARNING_RATE
)

history = []
step = 0

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start = time.perf_counter()

for epoch in range(EPOCHS):

    order = list(range(len(samples)))
    random.shuffle(order)

    for index in order:

        item = samples[index]

        optimizer.zero_grad(set_to_none=True)

        loss, margin = preference_loss(
            model,
            item
        )

        assert torch.isfinite(loss).item()

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable.values(),
            max_norm=1.0,
            error_if_nonfinite=True
        )

        assert grad_norm.item() > 0

        optimizer.step()

        step += 1

        record = {
            "epoch": epoch + 1,
            "step": step,
            "sample_id": item["id"],
            "loss": loss.item(),
            "reward_margin": margin.item(),
            "grad_norm": grad_norm.item()
        }

        history.append(record)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Step {step} | "
            f"Loss: {loss.item():.6f} | "
            f"Margin: {margin.item():.6f}"
        )

        del loss, margin

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

peak_allocated = (
    torch.cuda.max_memory_allocated() / 1024**2
)

peak_reserved = (
    torch.cuda.max_memory_reserved() / 1024**2
)

# ==================================================
# 11. 检查参数更新和参考缓存完整性
# ==================================================

assert step == EPOCHS * len(samples)

assert all(
    torch.isfinite(p).all().item()
    for p in trainable.values()
)

changed = sum(
    not torch.equal(
        before[name],
        param.detach().cpu()
    )
    for name, param in trainable.items()
)

assert changed > 0

assert json.dumps(
    reference,
    sort_keys=True
) == reference_snapshot

print("Updated LoRA tensors:", changed)
print("Reference cache unchanged: PASS")

optimizer.zero_grad(set_to_none=True)

del optimizer, before

# ==================================================
# 12. 检查训练后的偏好变化
# ==================================================

model.eval()
model.gradient_checkpointing_disable()

final_preferences = []

with torch.no_grad():

    for item in samples:

        loss, margin = preference_loss(
            model,
            item
        )

        final_preferences.append({
            "id": item["id"],
            "loss": loss.item(),
            "reward_margin": margin.item()
        })

final_loss = sum(
    item["loss"]
    for item in final_preferences
) / len(final_preferences)

mean_margin = sum(
    item["reward_margin"]
    for item in final_preferences
) / len(final_preferences)

positive_count = sum(
    item["reward_margin"] > 0
    for item in final_preferences
)

print("\nInitial DPO Loss:", initial_loss)
print("Final training-pair DPO Loss:", final_loss)
print("Mean reward margin:", mean_margin)

print(
    "Positive reward margins:",
    positive_count,
    "/",
    len(samples)
)

# ==================================================
# 13. 保存DPO适配器
# ==================================================

model.save_pretrained(str(ADAPTER_PATH))
tokenizer.save_pretrained(str(ADAPTER_PATH))

assert (
    ADAPTER_PATH / "adapter_model.safetensors"
).is_file()

print("Adapter saved:", ADAPTER_PATH)

# ==================================================
# 14. 合并LoRA权重
# ==================================================

base_weights = {}

for name, module in model.get_base_model().named_modules():

    if hasattr(module, "lora_A") and hasattr(
        module, "get_base_layer"
    ):

        base_weights[name] = (
            module.get_base_layer()
            .weight.detach().cpu().clone()
        )

assert base_weights

merged_model = model.merge_and_unload(
    safe_merge=True
)

merged_model.config.use_cache = True

merged_changed = sum(
    not torch.equal(
        old_weight,
        merged_model.get_submodule(name)
        .weight.detach().cpu()
    )
    for name, old_weight in base_weights.items()
)

assert merged_changed > 0

assert not any(
    "lora_" in name
    for name, _ in merged_model.named_parameters()
)

del base_weights

merged_model.save_pretrained(
    str(MERGED_PATH),
    safe_serialization=True
)

tokenizer.save_pretrained(str(MERGED_PATH))

print("Merged weight tensors changed:", merged_changed)
print("Merged model saved:", MERGED_PATH)

# ==================================================
# 15. 保存实验结果
# ==================================================

result = {
    "experiment": "P6",
    "stage": "DPO",
    "input_model": MODEL_PATH,
    "reference_model": MODEL_PATH,
    "reference_strategy": "precomputed_log_probabilities",
    "reference_cache_unchanged": True,
    "output_model": str(MERGED_PATH),
    "adapter_path": str(ADAPTER_PATH),
    "dataset": str(DATA_PATH),
    "dataset_sha256": data_hash,
    "preference_pairs": len(samples),
    "epochs": EPOCHS,
    "beta": BETA,
    "learning_rate": LEARNING_RATE,
    "training_steps": step,
    "initial_loss": initial_loss,
    "final_training_pair_loss": final_loss,
    "mean_reward_margin": mean_margin,
    "positive_reward_margin_count": positive_count,
    "updated_lora_tensors": changed,
    "merged_changed_tensors": merged_changed,
    "training_seconds": round(elapsed, 3),
    "peak_allocated_mib": round(peak_allocated, 2),
    "peak_reserved_mib": round(peak_reserved, 2),
    "reference_logprobs": reference,
    "final_preferences": final_preferences,
    "history": history,
    "status": "PASS"
}

Path("results/p6_dpo_train.json").write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("Training steps:", step)
print("Training seconds:", round(elapsed, 3))
print("Peak allocated MiB:", round(peak_allocated, 2))
print("Peak reserved MiB:", round(peak_reserved, 2))
print("P6 DPO training: PASS")
