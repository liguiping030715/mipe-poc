
import json
import random
import time
import hashlib
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)
from peft import LoraConfig, get_peft_model

# ==================================================
# 1. 实验配置
# ==================================================

MODEL_PATH = "models/merged/M1"
DATA_PATH = Path("data/sft/smoke_train.jsonl")

ADAPTER_PATH = Path("models/checkpoints/M2_sft_adapter")
MERGED_PATH = Path("models/merged/M2")

EPOCHS = 2
MAX_LENGTH = 1024
LEARNING_RATE = 1e-4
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
# 2. 检查前置实验及数据完整性
# ==================================================

previous = json.loads(
    Path("results/p4_cpt_train.json").read_text(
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
print("SFT samples:", len(rows))
print("Data integrity: PASS")

# ==================================================
# 3. 加载分词器并构造SFT样本
# ==================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

samples = []

for row in rows:

    messages = row["messages"]

    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"

    # 与评测程序保持相同的系统提示
    messages = [
        {
            "role": "system",
            "content": "你是密码技术专业知识问答助手。"
        }
    ] + messages

    # 仅包含系统提示、用户问题和生成前缀
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    # 完整训练对话
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False
    )

    # 验证训练模板与推理模板一致
    assert full_text.startswith(prompt_text), (
        f"Chat template mismatch: {row['id']}"
    )

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False
    )["input_ids"]

    # 确保Token级前缀完全一致
    assert full_ids[:len(prompt_ids)] == prompt_ids, (
        f"Token prefix mismatch: {row['id']}"
    )

    # 冒烟实验不允许静默截断
    assert len(full_ids) <= MAX_LENGTH
    assert len(full_ids) > len(prompt_ids)

    # 用户提示及生成前缀不参与Loss计算
    labels = (
        [-100] * len(prompt_ids)
        + full_ids[len(prompt_ids):]
    )

    assert len(labels) == len(full_ids)

    assert all(
        value == -100
        for value in labels[:len(prompt_ids)]
    )

    target_ids = [
        value for value in labels
        if value != -100
    ]

    assert target_ids

    target_text = tokenizer.decode(
        target_ids,
        skip_special_tokens=True
    ).strip()

    expected_answer = messages[-1]["content"].strip()

    assert target_text == expected_answer, (
        f"Unexpected supervised text: {row['id']}"
    )

    samples.append({
        "id": row["id"],
        "input_ids": full_ids,
        "labels": labels,
        "prompt_tokens": len(prompt_ids),
        "target_tokens": len(target_ids)
    })

    print(
        row["id"],
        "| Prompt tokens:", len(prompt_ids),
        "| Target tokens:", len(target_ids)
    )

    print("Supervised answer:", target_text)

print("\nChat template consistency: PASS")
print("Assistant-only loss masking: PASS")

# ==================================================
# 4. 加载M1模型
# ==================================================

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True
).to("cuda")

config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, config)

model.config.use_cache = False

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

model.train()
model.print_trainable_parameters()

trainable = {
    name: param
    for name, param in model.named_parameters()
    if param.requires_grad
}

assert trainable
assert all("lora_" in name for name in trainable)

before = {
    name: param.detach().cpu().clone()
    for name, param in trainable.items()
}

optimizer = torch.optim.AdamW(
    trainable.values(),
    lr=LEARNING_RATE
)

# ==================================================
# 5. 执行SFT训练
# ==================================================

history = []
step = 0

torch.cuda.reset_peak_memory_stats()
torch.cuda.synchronize()

start = time.perf_counter()

for epoch in range(EPOCHS):

    order = list(range(len(samples)))
    random.shuffle(order)

    for index in order:

        item = samples[index]

        input_ids = torch.tensor(
            [item["input_ids"]],
            dtype=torch.long,
            device="cuda"
        )

        labels = torch.tensor(
            [item["labels"]],
            dtype=torch.long,
            device="cuda"
        )

        attention_mask = torch.ones_like(input_ids)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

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
            "sequence_length": len(item["input_ids"]),
            "prompt_tokens": item["prompt_tokens"],
            "target_tokens": item["target_tokens"],
            "loss": loss.item(),
            "grad_norm": grad_norm.item()
        }

        history.append(record)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Step {step} | "
            f"Loss: {loss.item():.6f}"
        )

        del outputs, loss

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

peak_allocated = (
    torch.cuda.max_memory_allocated() / 1024**2
)

peak_reserved = (
    torch.cuda.max_memory_reserved() / 1024**2
)

# ==================================================
# 6. 检查参数更新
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

print("Updated LoRA tensors:", changed)

optimizer.zero_grad(set_to_none=True)

del optimizer, before

# ==================================================
# 7. 保存SFT适配器
# ==================================================

model.eval()

model.save_pretrained(str(ADAPTER_PATH))
tokenizer.save_pretrained(str(ADAPTER_PATH))

assert (
    ADAPTER_PATH / "adapter_model.safetensors"
).is_file()

print("Adapter saved:", ADAPTER_PATH)

# ==================================================
# 8. 合并LoRA权重
# ==================================================

model.gradient_checkpointing_disable()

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
# 9. 保存实验结果
# ==================================================

result = {
    "experiment": "P5",
    "stage": "SFT",
    "input_model": MODEL_PATH,
    "output_model": str(MERGED_PATH),
    "adapter_path": str(ADAPTER_PATH),
    "dataset": str(DATA_PATH),
    "dataset_sha256": data_hash,
    "dataset_samples": len(samples),
    "loss_mask": "assistant_only",
    "chat_template_consistency": "PASS",
    "loss_mask_validation": "PASS",
    "dataset_prompt_tokens": sum(
        item["prompt_tokens"] for item in samples
    ),
    "dataset_target_tokens": sum(
        item["target_tokens"] for item in samples
    ),
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "training_steps": step,
    "updated_lora_tensors": changed,
    "merged_changed_tensors": merged_changed,
    "training_seconds": round(elapsed, 3),
    "peak_allocated_mib": round(peak_allocated, 2),
    "peak_reserved_mib": round(peak_reserved, 2),
    "history": history,
    "status": "PASS"
}

Path("results/p5_sft_train.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("Training steps:", step)
print("Training seconds:", round(elapsed, 3))
print("Peak allocated MiB:", round(peak_allocated, 2))
print("Peak reserved MiB:", round(peak_reserved, 2))
print("P5 SFT training: PASS")
