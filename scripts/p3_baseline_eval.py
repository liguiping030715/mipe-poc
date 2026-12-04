
import json
import re
import argparse
import time
import hashlib
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# 1. 参数配置
parser = argparse.ArgumentParser()

parser.add_argument(
    "--model",
    default="models/base/Qwen3-0.6B"
)

parser.add_argument(
    "--name",
    default="M0"
)

parser.add_argument(
    "--dataset",
    default="data/eval/smoke_test.jsonl"
)

args = parser.parse_args()

torch.manual_seed(42)

assert torch.cuda.is_available()

# 2. 加载评测数据
dataset_path = Path(args.dataset)

questions = [
    json.loads(line)
    for line in dataset_path.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
]

assert questions

dataset_hash = hashlib.sha256(
    dataset_path.read_bytes()
).hexdigest()

# 3. 加载模型
tokenizer = AutoTokenizer.from_pretrained(
    args.model,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    args.model,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    low_cpu_mem_usage=True
).to("cuda")

model.eval()

results = []

torch.cuda.reset_peak_memory_stats()

# 4. 逐题评测
for item in questions:

    options = "\n".join(
        f"{key}. {value}"
        for key, value in item["choices"].items()
    )

    prompt = (
        f"{item['question']}\n\n"
        f"{options}\n\n"
        "请选择正确选项。"
        "只输出选项字母，不要解释。"
    )

    messages = [
        {
            "role": "system",
            "content": "你是密码技术专业知识问答助手。"
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    ).to("cuda")

    torch.cuda.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    generated = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()

    # 5. 严格提取答案
    # 不从解释内容中随意寻找选项字母
    match = re.fullmatch(
        r"([A-Z])[.。]?",
        response.upper()
    )

    prediction = (
        match.group(1)
        if match else None
    )

    if prediction not in item["choices"]:
        prediction = None

    correct = prediction == item["answer"]

    record = {
        "id": item["id"],
        "question": item["question"],
        "expected": item["answer"],
        "prediction": prediction,
        "raw_response": response,
        "format_valid": prediction is not None,
        "correct": correct,
        "seconds": round(elapsed, 4)
    }

    results.append(record)

    print("\n" + "=" * 50)
    print("Question:", item["question"])
    print("Expected:", item["answer"])
    print("Response:", response)
    print("Correct:", correct)

# 6. 统计指标
total = len(results)

correct_count = sum(
    row["correct"] for row in results
)

valid_count = sum(
    row["format_valid"] for row in results
)

summary = {
    "experiment": "P3",
    "model_name": args.name,
    "model_path": args.model,
    "dataset": args.dataset,
    "dataset_sha256": dataset_hash,
    "total_questions": total,
    "correct_questions": correct_count,
    "valid_answers": valid_count,
    "accuracy": correct_count / total,
    "format_compliance": valid_count / total,
    "peak_allocated_mib": round(
        torch.cuda.max_memory_allocated()
        / 1024**2,
        2
    ),
    "results": results,
    "status": "PASS"
}

# 7. 保存结果
output_path = Path(
    f"results/{args.name}_smoke_eval.json"
)

output_path.parent.mkdir(exist_ok=True)

output_path.write_text(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 50)
print("Model:", args.name)
print("Correct:", correct_count, "/", total)
print("Accuracy:", f"{correct_count / total:.2%}")
print("Format compliance:", f"{valid_count / total:.2%}")
print("Saved:", output_path)
print("Evaluation execution: PASS")
