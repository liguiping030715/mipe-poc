
import json
import time
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

MODEL_PATH = "models/base/Qwen3-0.6B"
OUTPUT_PATH = "models/checkpoints/p0_lora_adapter"

torch.manual_seed(42)
assert torch.cuda.is_available()

torch.cuda.reset_peak_memory_stats()

# 1. 加载分词器
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

# 2. 加载原始模型
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True
).to("cuda")

# 3. 配置LoRA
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

# 4. 获取可训练参数
trainable = {
    name: param
    for name, param in model.named_parameters()
    if param.requires_grad
}

assert trainable
assert all("lora_" in name for name in trainable)

optimizer = torch.optim.AdamW(
    trainable.values(),
    lr=2e-5
)

# 5. 准备测试文本
# 仅用于训练流程和显存压力测试
text = (
    "商用密码应用安全性评估需要结合"
    "适用标准、密码应用方案及客观证据。"
    "SM2是公钥密码算法，SM3是密码杂凑算法，"
    "SM4是分组密码算法。"
    "证据不足时应补充核查，"
    "不能直接给出确定性符合结论。"
)

token_ids = tokenizer(
    text,
    add_special_tokens=False
)["input_ids"]

records = []

# 6. 逐级验证序列长度
for seq_len in [256, 1024]:

    print(f"\nTesting sequence length: {seq_len}")

    # 构造指定长度的测试序列
    repeats = seq_len // len(token_ids) + 1

    input_ids = torch.tensor(
        [(token_ids * repeats)[:seq_len]],
        dtype=torch.long,
        device="cuda"
    )

    attention_mask = torch.ones_like(input_ids)

    # 保存更新前的适配器参数
    before = {
        name: param.detach().cpu().clone()
        for name, param in trainable.items()
    }

    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.synchronize()
    start = time.perf_counter()

    # 7. 前向传播
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids.clone()
    )

    loss = outputs.loss

    assert torch.isfinite(loss).item(), "Loss异常"

    # 8. 反向传播
    loss.backward()

    grads = [
        param.grad
        for param in trainable.values()
        if param.grad is not None
    ]

    assert grads, "没有生成梯度"

    assert all(
        torch.isfinite(grad).all().item()
        for grad in grads
    ), "梯度异常"

    assert any(
        grad.abs().max().item() > 0
        for grad in grads
    ), "梯度全部为零"

    # 9. 更新参数
    optimizer.step()
    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    assert all(
        torch.isfinite(param).all().item()
        for param in trainable.values()
    ), "更新后的参数异常"

    changed = sum(
        not torch.equal(
            before[name],
            param.detach().cpu()
        )
        for name, param in trainable.items()
    )

    assert changed > 0, "LoRA参数没有更新"

    loss_value = loss.item()

    record = {
        "sequence_length": seq_len,
        "loss": loss_value,
        "updated_parameter_tensors": changed,
        "training_seconds": round(elapsed, 3),
        "peak_allocated_mib": round(
            torch.cuda.max_memory_allocated() / 1024**2,
            2
        ),
        "peak_reserved_mib": round(
            torch.cuda.max_memory_reserved() / 1024**2,
            2
        ),
        "status": "PASS"
    }

    records.append(record)

    print(json.dumps(record, indent=2))

    del outputs, loss, grads, before

    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

# 10. 保存LoRA权重
model.save_pretrained(OUTPUT_PATH)
tokenizer.save_pretrained(OUTPUT_PATH)

assert Path(
    OUTPUT_PATH,
    "adapter_model.safetensors"
).is_file()

# 11. 保存实验结果
result = {
    "experiment": "P0-10",
    "model": "Qwen3-0.6B",
    "gpu": torch.cuda.get_device_name(0),
    "method": "BF16 LoRA",
    "trainable_parameters": sum(
        param.numel()
        for param in trainable.values()
    ),
    "tests": records,
    "adapter_path": OUTPUT_PATH,
    "status": "PASS"
}

Path("results").mkdir(exist_ok=True)

Path("results/p0_lora_test.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 50)
print("LoRA adapter saved:", OUTPUT_PATH)
print("P0-10: PASS")
