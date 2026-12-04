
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

MODEL_PATH = "models/base/Qwen3-0.6B"
DATA_PATH = Path("data/cpt/smoke_train.jsonl")

ADAPTER_PATH = Path("models/checkpoints/M1_cpt_adapter")
MERGED_PATH = Path("models/merged/M1")

EPOCHS = 2
MAX_LENGTH = 1024
LEARNING_RATE = 2e-4
SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

assert torch.cuda.is_available()
assert torch.cuda.is_bf16_supported()

# 防止覆盖已经生成的实验产物
for path in [ADAPTER_PATH, MERGED_PATH]:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Output already exists: {path}")

# ==================================================
# 2. 数据完整性检查
# ==================================================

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

print("CPT samples:", len(rows))
print("Data integrity: PASS")

# ==================================================
# 3. 加载模型和分词器
# ==================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True
).to("cuda")

# ==================================================
# 4. 配置LoRA
# ==================================================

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
# 5. 构建CPT训练序列
# ==================================================

samples = []

assert tokenizer.eos_token_id is not None

for row in rows:

    ids = tokenizer(
        row["text"],
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LENGTH - 1
    )["input_ids"]

    ids.append(tokenizer.eos_token_id)

    assert len(ids) >= 2

    samples.append({
        "id": row["id"],
        "input_ids": ids
    })

dataset_tokens = sum(
    len(item["input_ids"])
    for item in samples
)

print("Dataset tokens including EOS:", dataset_tokens)
print("Total training steps:", EPOCHS * len(samples))

# ==================================================
# 6. 执行CPT训练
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

        attention_mask = torch.ones_like(input_ids)

        # CPT直接预测原始文本中的下一个Token
        labels = input_ids.clone()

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
# 7. 验证LoRA参数确实发生变化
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
# 8. 保存CPT适配器
# ==================================================

model.eval()

model.save_pretrained(str(ADAPTER_PATH))
tokenizer.save_pretrained(str(ADAPTER_PATH))

assert (
    ADAPTER_PATH / "adapter_model.safetensors"
).is_file()

print("Adapter saved:", ADAPTER_PATH)

# ==================================================
# 9. 合并模型权重
# ==================================================

model.gradient_checkpointing_disable()

# 保存待合并模块的原始权重，用于验证合并结果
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

# 检查BF16合并后，基座权重确实发生改变
merged_changed = sum(
    not torch.equal(
        old_weight,
        merged_model.get_submodule(name)
        .weight.detach().cpu()
    )
    for name, old_weight in base_weights.items()
)

assert merged_changed > 0, "Merged weights did not change"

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
# 10. 保存实验结果
# ==================================================

result = {
    "experiment": "P4",
    "stage": "CPT",
    "input_model": MODEL_PATH,
    "output_model": str(MERGED_PATH),
    "adapter_path": str(ADAPTER_PATH),
    "dataset": str(DATA_PATH),
    "dataset_sha256": data_hash,
    "dataset_samples": len(samples),
    "dataset_tokens_including_eos": dataset_tokens,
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

Path("results/p4_cpt_train.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("Training steps:", step)
print("Training seconds:", round(elapsed, 3))
print("Peak allocated MiB:", round(peak_allocated, 2))
print("Peak reserved MiB:", round(peak_reserved, 2))
print("P4 CPT training: PASS")
