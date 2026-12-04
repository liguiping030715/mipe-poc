
import json
import hashlib

from pathlib import Path
from collections import Counter

from transformers import AutoTokenizer


ROOT = Path(
    "data/raw/public_audit/squad_samples"
)

OUTPUT = Path(
    "data/processed/public_quarantine"
)

REPORT = Path(
    "results/p11_09c_squad_convert.json"
)

AUDIT = Path(
    "results/p11_09b_squad_inspect.json"
)

MODEL_PATH = "models/base/Qwen3-0.6B"

MAX_LENGTH = 1024

OUTPUT.mkdir(parents=True, exist_ok=True)


# ==========================================
# 1. 检查前置审计结果
# ==========================================

audit = json.loads(
    AUDIT.read_text(encoding="utf-8")
)

if audit["structural_audit"] != "PASS":

    raise RuntimeError(
        "Structural audit not passed"
    )

if audit["training_enabled"] is not False:

    raise RuntimeError(
        "Unexpected training permission"
    )


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


# ==========================================
# 2. 加载本地Qwen tokenizer
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

SYSTEM_PROMPT = """
你是基于证据的阅读理解助手。

只能根据提供的证据回答问题，
不得使用外部知识补充答案。

如果证据明确支持答案：
status为ANSWERABLE，
answer为证据中的原始答案文本，
source_refs为支持答案的证据编号。

如果证据不足：
status为UNKNOWN，
answer为null，
source_refs为空数组。

只输出JSON，不输出其他解释。
""".strip()


# ==========================================
# 3. 转换真实样本
# ==========================================

def convert(row):

    context = row["context"]

    question = row["question"]

    if row["is_impossible"]:

        target = {
            "status": "UNKNOWN",
            "answer": None,
            "source_refs": []
        }

    else:

        target = {
            "status": "ANSWERABLE",
            "answer": row["answers"]["text"][0],
            "source_refs": ["B1"]
        }

    messages = [

        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },

        {
            "role": "user",
            "content": (
                "证据材料：\n"
                "[B1]\n"
                + context
                + "\n\n问题："
                + question
            )
        },

        {
            "role": "assistant",
            "content": json.dumps(
                target,
                ensure_ascii=False
            )
        }
    ]

    # 使用真实Qwen非思考模式模板

    prompt = tokenizer.apply_chat_template(
        messages[:-1],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    full = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False
    )

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False
    )["input_ids"]

    full_ids = tokenizer(
        full,
        add_special_tokens=False
    )["input_ids"]

    prefix_valid = (
        full_ids[:len(prompt_ids)]
        == prompt_ids
    )

    supervised_tokens = (
        len(full_ids) - len(prompt_ids)
        if prefix_valid
        else 0
    )

    if not prefix_valid:
        format_status = "PREFIX_MISMATCH"

    elif supervised_tokens <= 0:
        format_status = "NO_SUPERVISION"

    elif len(full_ids) > MAX_LENGTH:
        format_status = "OVER_LENGTH"

    else:
        format_status = "PASS"

    return {

        "sample_id": (
            "SQUAD-ZH-"
            + row["source_id"]
        ),

        "task":
            "evidence_based_qa",

        "source_repo":
            row["source_repo"],

        "source_revision":
            row["source_revision"],

        "source_split":
            row["source_split"],

        "source_license":
            row["source_license"],

        "source_id":
            row["source_id"],

        "context_sha256":
            row["context_sha256"],

        "translation_source":
            row["translation_source"],

        "original_answers":
            row["answers"],

        "original_label":
            row["label"],

        "messages":
            messages,

        "prompt_tokens":
            len(prompt_ids),

        "total_tokens":
            len(full_ids),

        "supervised_tokens":
            supervised_tokens,

        "format_status":
            format_status,

        "semantic_review_status":
            "PENDING",

        "training_enabled":
            False
    }


# ==========================================
# 4. 分集合转换
# ==========================================

reports = []

all_records = []

for split in ["train", "validation"]:

    source = ROOT / f"{split}_audit.json"

    metadata = next(

        item for item in audit["splits"]

        if item["split"] == split
    )

    if sha256(source) != metadata["sample_sha256"]:

        raise RuntimeError(
            f"Source changed: {split}"
        )

    rows = json.loads(
        source.read_text(encoding="utf-8")
    )

    records = [
        convert(row)
        for row in rows
    ]

    path = OUTPUT / (
        f"squad_{split}_candidate.jsonl"
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for row in records:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                )
                + "\n"
            )

    format_counts = Counter(

        row["format_status"]

        for row in records
    )

    labels = Counter(

        row["original_label"]

        for row in records
    )

    lengths = [

        row["total_tokens"]

        for row in records
    ]

    report = {

        "split": split,

        "sample_count": len(records),

        "label_counts": dict(labels),

        "format_counts": dict(format_counts),

        "min_tokens": min(lengths),

        "max_tokens": max(lengths),

        "mean_tokens": (
            sum(lengths) / len(lengths)
        ),

        "output_file": str(path),

        "output_sha256": sha256(path),

        "training_enabled": False
    }

    reports.append(report)

    all_records.extend(records)

    print("\nSplit:", split)

    print("Samples:", len(records))

    print("Labels:", dict(labels))

    print("Format:", dict(format_counts))

    print("Min tokens:", min(lengths))

    print("Max tokens:", max(lengths))

    print("Mean tokens:", report["mean_tokens"])

    print("Output:", path)


# ==========================================
# 5. 检查训练和验证隔离
# ==========================================

train_ids = {

    row["sample_id"]

    for row in all_records

    if row["source_split"] == "train"
}

validation_ids = {

    row["sample_id"]

    for row in all_records

    if row["source_split"] == "validation"
}

if train_ids & validation_ids:

    raise RuntimeError(
        "Train-validation ID overlap"
    )

if len(train_ids) != 60:

    raise RuntimeError(
        "Unexpected train sample count"
    )

if len(validation_ids) != 20:

    raise RuntimeError(
        "Unexpected validation count"
    )

assert all(

    row["training_enabled"] is False

    for row in all_records
)


# ==========================================
# 6. 保存转换报告
# ==========================================

passed = sum(

    row["format_status"] == "PASS"

    for row in all_records
)

result = {

    "experiment": "P11-09C",

    "dataset":
        "real-jiakai/chinese-squadv2",

    "revision":
        audit["revision"],

    "model_tokenizer":
        MODEL_PATH,

    "maximum_length":
        MAX_LENGTH,

    "sample_count":
        len(all_records),

    "format_pass_count":
        passed,

    "format_review_count":
        len(all_records) - passed,

    "splits":
        reports,

    "semantic_review":
        "PENDING",

    "license_review":
        "REVIEW_REQUIRED",

    "training_enabled":
        False,

    "status":
        "CONVERSION_COMPLETED"
}

REPORT.write_text(

    json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ),

    encoding="utf-8"
)

print("\n" + "=" * 60)

print("Experiment: P11-09C")

print("Converted:", len(all_records))

print("Train candidates:", len(train_ids))

print("Validation candidates:", len(validation_ids))

print("Format passed:", passed)

print(
    "Format review required:",
    len(all_records) - passed
)

print("Semantic review: PENDING")

print("Training enabled: NO")

print("Results saved:", REPORT)

print("P11-09C: CONVERSION_COMPLETED")
