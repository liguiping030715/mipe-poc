
import json
import gc
import math
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def read_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


# 1. 检查完整训练链路
stages = [
    read_json("results/p4_cpt_train.json"),
    read_json("results/p5_sft_train.json"),
    read_json("results/p6_dpo_train.json")
]

for stage in stages:
    assert stage["status"] == "PASS"
    assert stage["training_steps"] == 16
    assert stage["updated_lora_tensors"] > 0
    assert stage["merged_changed_tensors"] > 0

assert stages[0]["input_model"] == (
    "models/base/Qwen3-0.6B"
)

assert stages[0]["output_model"] == (
    stages[1]["input_model"]
)

assert stages[1]["output_model"] == (
    stages[2]["input_model"]
)

assert stages[2]["reference_model"] == (
    stages[1]["output_model"]
)

print("Training chain: PASS")


# 2. 检查四个模型评测口径
evaluations = [
    read_json(f"results/M{i}_smoke_eval.json")
    for i in range(4)
]

hashes = {
    item["dataset_sha256"]
    for item in evaluations
}

assert len(hashes) == 1

for item in evaluations:
    assert item["status"] == "PASS"
    assert item["total_questions"] == 4

print("Evaluation dataset consistency: PASS")


# 3. 检查DPO数据
dpo_path = Path("data/dpo/smoke_train.jsonl")

data_hash = hashlib.sha256(
    dpo_path.read_bytes()
).hexdigest()

dpo_record = stages[2]

assert data_hash == dpo_record["dataset_sha256"]

rows = read_jsonl(dpo_path)
beta = dpo_record["beta"]

SYSTEM = {
    "role": "system",
    "content": "你是密码技术专业知识问答助手。"
}


# 4. 构建与训练一致的Token序列
def encode(tokenizer, prompt, answer):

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

    assert full_ids[:n] == prompt_ids
    assert 0 < n < len(full_ids) <= 1024

    return full_ids, n


# 5. 回答部分的序列对数概率
def sequence_logprob(model, ids, prompt_length):

    ids = torch.tensor(
        [ids],
        dtype=torch.long,
        device="cuda"
    )

    outputs = model(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        use_cache=False
    )

    logits = outputs.logits[
        0, prompt_length - 1:-1, :
    ].float()

    targets = ids[0, prompt_length:]

    assert logits.shape[0] == targets.numel()

    value = -F.cross_entropy(
        logits,
        targets,
        reduction="sum"
    )

    assert torch.isfinite(value).item()

    return value.item()


# 6. 分别加载M2、M3
# 两个模型不同时占用GPU显存
def evaluate_preferences(model_path):

    print("\nLoading:", model_path)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True
    ).to("cuda")

    model.eval()
    model.requires_grad_(False)

    results = {}

    with torch.no_grad():

        for row in rows:

            record = {}

            for key in ["chosen", "rejected"]:

                ids, n = encode(
                    tokenizer,
                    row["prompt"],
                    row[key]
                )

                record[key] = sequence_logprob(
                    model,
                    ids,
                    n
                )

                record[key + "_tokens"] = ids
                record[key + "_prefix"] = n

            results[row["id"]] = record

    del model, tokenizer

    gc.collect()
    torch.cuda.empty_cache()

    return results


reference = evaluate_preferences(
    "models/merged/M2"
)

policy = evaluate_preferences(
    "models/merged/M3"
)


# 7. 验证冻结参考模型
cached = dpo_record["reference_logprobs"]

max_reference_error = max(
    abs(
        reference[row["id"]][key]
        - cached[row["id"]][key]
    )
    for row in rows
    for key in ["chosen", "rejected"]
)

print(
    "\nMaximum reference error:",
    max_reference_error
)

assert max_reference_error < 0.01

print("Frozen reference verification: PASS")


# 8. 重新计算合并后偏好效果
before_merge = {
    item["id"]: item
    for item in dpo_record["final_preferences"]
}

records = []

for row in rows:

    sample_id = row["id"]

    ref = reference[sample_id]
    pol = policy[sample_id]

    # 确保两个模型采用完全相同的输入
    for key in ["chosen", "rejected"]:

        assert (
            ref[key + "_tokens"]
            == pol[key + "_tokens"]
        )

        assert (
            ref[key + "_prefix"]
            == pol[key + "_prefix"]
        )

    margin = beta * (
        (pol["chosen"] - ref["chosen"])
        -
        (pol["rejected"] - ref["rejected"])
    )

    loss = -F.logsigmoid(
        torch.tensor(margin)
    ).item()

    previous_margin = (
        before_merge[sample_id]["reward_margin"]
    )

    record = {
        "id": sample_id,
        "margin_before_merge": previous_margin,
        "margin_after_merge": margin,
        "margin_difference": (
            margin - previous_margin
        ),
        "chosen_logprob": pol["chosen"],
        "rejected_logprob": pol["rejected"],
        "absolute_preference_correct": (
            pol["chosen"] > pol["rejected"]
        ),
        "loss": loss
    }

    records.append(record)

    print(
        sample_id,
        "| Before:", round(previous_margin, 6),
        "| After:", round(margin, 6)
    )


# 9. 汇总偏好对齐保留情况
mean_margin = sum(
    item["margin_after_merge"]
    for item in records
) / len(records)

mean_loss = sum(
    item["loss"]
    for item in records
) / len(records)

positive = sum(
    item["margin_after_merge"] > 0
    for item in records
)

absolute_positive = sum(
    item["absolute_preference_correct"]
    for item in records
)

max_merge_drift = max(
    abs(item["margin_difference"])
    for item in records
)

# 工程观察门禁：整体Loss优于参考基线，
# 且多数训练对保留正向偏好变化
retained = (
    mean_loss < math.log(2)
    and positive > len(records) / 2
)

summary = {
    "experiment": "P7",
    "training_chain": "PASS",
    "evaluation_consistency": "PASS",
    "reference_verification": "PASS",
    "max_reference_error": max_reference_error,
    "dpo_loss_before_merge": (
        dpo_record["final_training_pair_loss"]
    ),
    "dpo_loss_after_merge": mean_loss,
    "mean_margin_after_merge": mean_margin,
    "positive_margin_pairs": positive,
    "absolute_preference_correct_pairs": (
        absolute_positive
    ),
    "total_pairs": len(records),
    "max_merge_margin_drift": max_merge_drift,
    "preference_retention": (
        "PASS" if retained else "REVIEW_REQUIRED"
    ),
    "records": records,
    "status": (
        "PASS" if retained else "REVIEW_REQUIRED"
    )
}

Path("results/p7_pipeline_verify.json").write_text(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("DPO Loss after merge:", mean_loss)
print("Mean reward margin:", mean_margin)
print("Positive margins:", positive, "/", len(rows))
print("Absolute preference:", absolute_positive, "/", len(rows))
print("Maximum merge drift:", max_merge_drift)
print("P7 Pipeline verification:", summary["status"])
