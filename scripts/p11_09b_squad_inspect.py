
import json
import random
import hashlib

from pathlib import Path
from collections import Counter

import pyarrow.parquet as pq

from huggingface_hub import hf_hub_download


# ==========================================
# 1. 实验配置
# ==========================================

REPO_ID = "real-jiakai/chinese-squadv2"

AUDIT = Path(
    "results/p11_09a_dataset_audit.json"
)

ROOT = Path(
    "data/raw/public_audit/squad_samples"
)

OUTPUT = Path(
    "results/p11_09b_squad_inspect.json"
)

ROOT.mkdir(parents=True, exist_ok=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

SEED = 2026

FILES = {
    "train": {
        "filename":
            "data/train-00000-of-00001.parquet",
        "per_label": 30
    },
    "validation": {
        "filename":
            "data/validation-00000-of-00001.parquet",
        "per_label": 10
    }
}


# ==========================================
# 2. 读取P11-09A审计结果
# ==========================================

audit = json.loads(
    AUDIT.read_text(encoding="utf-8")
)

matches = [
    item
    for item in audit["huggingface_datasets"]
    if item["repo_id"] == REPO_ID
]

if len(matches) != 1:
    raise RuntimeError("Dataset audit record missing")

record = matches[0]

if record["repository_access"] != "PASS":
    raise RuntimeError("Dataset access not verified")

revision = record["revision"]

license_metadata = record["license_metadata"]

if license_metadata not in (
    "cc-by-sa-4.0",
    ["cc-by-sa-4.0"]
):
    raise RuntimeError("Unexpected license metadata")

print("Repository:", REPO_ID)
print("Frozen revision:", revision)
print("License:", license_metadata)
print("Purpose: INSPECTION ONLY")


# ==========================================
# 3. 文件及数据指纹
# ==========================================

def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def text_hash(text):

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def save_json(path, data):

    Path(path).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


# ==========================================
# 4. 单样本结构和答案位置检查
# ==========================================

REQUIRED_FIELDS = {
    "id",
    "title",
    "context",
    "question",
    "answers",
    "is_impossible"
}


def validate_row(row):

    if not REQUIRED_FIELDS.issubset(row):
        return "MISSING_FIELDS"

    for field in [
        "id",
        "title",
        "context",
        "question"
    ]:

        value = row[field]

        if (
            not isinstance(value, str)
            or not value.strip()
        ):
            return "INVALID_TEXT_FIELD"

    impossible = row["is_impossible"]

    if type(impossible) is not bool:
        return "INVALID_ANSWERABILITY_LABEL"

    answers = row["answers"]

    if not isinstance(answers, dict):
        return "INVALID_ANSWER_STRUCTURE"

    texts = answers.get("text")

    starts = answers.get("answer_start")

    if (
        not isinstance(texts, list)
        or not isinstance(starts, list)
        or len(texts) != len(starts)
    ):
        return "INVALID_ANSWER_ARRAYS"

    if impossible:

        if texts or starts:
            return "IMPOSSIBLE_WITH_ANSWER"

        return None

    if not texts:
        return "ANSWERABLE_WITHOUT_ANSWER"

    for text, start in zip(texts, starts):

        if (
            not isinstance(text, str)
            or not text.strip()
            or type(start) is not int
            or start < 0
        ):
            return "INVALID_ANSWER_SPAN"

        context = row["context"]

        if start + len(text) > len(context):
            return "ANSWER_OUTSIDE_CONTEXT"

        if context[start:start + len(text)] != text:
            return "ANSWER_SPAN_MISMATCH"

    return None


# ==========================================
# 5. 平衡随机抽样
#
# Reservoir sampling:
# 不需要把全部训练数据加载到内存。
# ==========================================

def reservoir_add(bucket, seen, item, limit, rng):

    if len(bucket) < limit:
        bucket.append(item)
        return

    index = rng.randrange(seen)

    if index < limit:
        bucket[index] = item


# ==========================================
# 6. 下载并审查真实Parquet文件
# ==========================================

reports = []

all_samples = []

split_ids = {}

split_contexts = {}

split_titles = {}


for split, config in FILES.items():

    print("\n" + "=" * 60)
    print("Split:", split)

    path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=revision,
        filename=config["filename"]
    )

    digest = file_hash(path)

    parquet = pq.ParquetFile(path)

    schema_fields = set(
        parquet.schema_arrow.names
    )

    if not REQUIRED_FIELDS.issubset(
        schema_fields
    ):
        raise RuntimeError(
            "Unexpected parquet schema"
        )

    print("Rows:", parquet.metadata.num_rows)
    print("Fields:", parquet.schema_arrow.names)

    rng = random.Random(
        SEED + (0 if split == "train" else 1)
    )

    counts = Counter()

    errors = Counter()

    reservoirs = {
        "ANSWERABLE": [],
        "UNANSWERABLE": []
    }

    ids = set()

    contexts = set()

    titles = set()

    scanned = 0

    duplicate_ids = 0

    for batch in parquet.iter_batches(
        batch_size=1024
    ):

        for row in batch.to_pylist():

            scanned += 1

            error = validate_row(row)

            if error is not None:

                errors[error] += 1

                continue

            sample_id = row["id"]

            if sample_id in ids:

                duplicate_ids += 1

                continue

            ids.add(sample_id)

            label = (
                "UNANSWERABLE"
                if row["is_impossible"]
                else "ANSWERABLE"
            )

            counts[label] += 1

            context_sha = text_hash(
                row["context"]
            )

            contexts.add(context_sha)

            titles.add(
                row.get("title_en")
                or row["title"]
            )

            sample = {
                "source_repo": REPO_ID,
                "source_revision": revision,
                "source_license": "CC-BY-SA-4.0",
                "source_split": split,
                "source_id": sample_id,
                "context_sha256": context_sha,
                "title": row["title"],
                "title_en": row.get("title_en"),
                "context": row["context"],
                "question": row["question"],
                "answers": row["answers"],
                "is_impossible":
                    row["is_impossible"],
                "label": label,
                "translation_source":
                    row.get("translation_source"),
                "training_enabled": False,
                "semantic_review_status":
                    "PENDING"
            }

            reservoir_add(
                reservoirs[label],
                counts[label],
                sample,
                config["per_label"],
                rng
            )

    selected = (
        reservoirs["ANSWERABLE"]
        + reservoirs["UNANSWERABLE"]
    )

    rng.shuffle(selected)

    if len(selected) != 2 * config["per_label"]:
        raise RuntimeError(
            "Insufficient balanced samples"
        )

    sample_path = ROOT / f"{split}_audit.json"

    save_json(
        sample_path,
        selected
    )

    split_ids[split] = ids

    split_contexts[split] = contexts

    split_titles[split] = titles

    all_samples.extend(selected)

    reports.append({
        "split": split,
        "source_file": config["filename"],
        "source_file_sha256": digest,
        "file_size_bytes":
            Path(path).stat().st_size,
        "rows_in_metadata":
            parquet.metadata.num_rows,
        "rows_scanned": scanned,
        "fields":
            parquet.schema_arrow.names,
        "valid_label_counts":
            dict(counts),
        "invalid_row_counts":
            dict(errors),
        "duplicate_ids": duplicate_ids,
        "sample_count": len(selected),
        "sample_path": str(sample_path),
        "sample_sha256": file_hash(sample_path)
    })

    print("Scanned:", scanned)
    print("Valid labels:", dict(counts))
    print("Invalid rows:", dict(errors))
    print("Duplicate IDs:", duplicate_ids)
    print("Selected samples:", len(selected))


# ==========================================
# 7. 检查训练集和验证集重叠
# ==========================================

id_overlap = (
    split_ids["train"]
    & split_ids["validation"]
)

context_overlap = (
    split_contexts["train"]
    & split_contexts["validation"]
)

title_overlap = (
    split_titles["train"]
    & split_titles["validation"]
)

print("\nCross-split ID overlap:", len(id_overlap))

print(
    "Cross-split context overlap:",
    len(context_overlap)
)

print(
    "Cross-split article title overlap:",
    len(title_overlap)
)


# ==========================================
# 8. 展示真实样本
# ==========================================

for label in [
    "ANSWERABLE",
    "UNANSWERABLE"
]:

    selected = [
        item
        for item in all_samples
        if item["label"] == label
    ]

    print("\n" + "=" * 60)

    print("Sample type:", label)

    for item in selected[:2]:

        print("Source ID:", item["source_id"])

        print("Context:", item["context"])

        print("Question:", item["question"])

        print("Answers:", item["answers"])

        print(
            "Translation source:",
            item["translation_source"]
        )

        print("-" * 40)


# ==========================================
# 9. 保存审计结果
# ==========================================

label_counts = Counter(
    item["label"]
    for item in all_samples
)

invalid_total = sum(
    sum(item["invalid_row_counts"].values())
    for item in reports
)

duplicate_total = sum(
    item["duplicate_ids"]
    for item in reports
)

row_count_match = all(
    item["rows_scanned"]
    == item["rows_in_metadata"]
    for item in reports
)

structural_pass = (
    invalid_total == 0
    and duplicate_total == 0
    and len(id_overlap) == 0
    and len(context_overlap) == 0
    and row_count_match
    and len(all_samples) == 80
)

result = {
    "experiment": "P11-09B",
    "dataset": REPO_ID,
    "revision": revision,
    "license": "CC-BY-SA-4.0",
    "inspection_only": True,
    "splits": reports,
    "sample_count": len(all_samples),
    "sample_label_counts": dict(label_counts),
    "invalid_rows": invalid_total,
    "duplicate_ids": duplicate_total,
    "cross_split_id_overlap": len(id_overlap),
    "cross_split_context_overlap":
        len(context_overlap),
    "cross_split_title_overlap":
        len(title_overlap),
    "structural_audit":
        "PASS" if structural_pass
        else "REVIEW_REQUIRED",
    "semantic_audit": "PENDING",
    "license_review": "REVIEW_REQUIRED",
    "training_enabled": False,
    "commercial_use_approved": False,
    "status": "INSPECTION_COMPLETED"
}

save_json(OUTPUT, result)


# ==========================================
# 10. 输出实验汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P11-09B")

print("Dataset:", REPO_ID)

print("Revision:", revision)

print("Sample count:", len(all_samples))

print("Sample labels:", dict(label_counts))

print("Invalid rows:", invalid_total)

print("Duplicate IDs:", duplicate_total)

print("ID overlap:", len(id_overlap))

print("Context overlap:", len(context_overlap))

print("Title overlap:", len(title_overlap))

print(
    "Structural audit:",
    result["structural_audit"]
)

print("Semantic audit: PENDING")

print("Training enabled: NO")

print("Results saved:", OUTPUT)

print("P11-09B: INSPECTION_COMPLETED")
