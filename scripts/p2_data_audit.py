
import json
import hashlib
from pathlib import Path

MANIFEST = Path("results/p2_smoke_manifest.json")

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

data = {}

# 1. 检查文件完整性和记录数量
for item in manifest["datasets"]:

    path = Path(item["path"])

    assert path.is_file(), f"文件缺失: {path}"

    actual_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    assert actual_hash == item["sha256"], (
        f"文件哈希不一致: {path}"
    )

    rows = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    assert len(rows) == item["rows"]

    ids = [row["id"] for row in rows]

    assert len(ids) == len(set(ids)), "ID重复"

    data[str(path)] = rows

    print(f"Integrity PASS: {path}")

cpt = data["data/cpt/smoke_train.jsonl"]
sft = data["data/sft/smoke_train.jsonl"]
dpo = data["data/dpo/smoke_train.jsonl"]
dev = data["data/eval/smoke_dev.jsonl"]
test = data["data/eval/smoke_test.jsonl"]

# 2. CPT字段检查
for row in cpt:

    assert isinstance(row["text"], str)
    assert row["text"].strip()

print("CPT format: PASS")

# 3. SFT字段检查
for row in sft:

    messages = row["messages"]

    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"

    assert all(
        isinstance(m["content"], str)
        and m["content"].strip()
        for m in messages
    )

print("SFT format: PASS")

# 4. DPO字段检查
for row in dpo:

    assert len(row["prompt"]) == 1
    assert len(row["chosen"]) == 1
    assert len(row["rejected"]) == 1

    assert row["prompt"][0]["role"] == "user"
    assert row["chosen"][0]["role"] == "assistant"
    assert row["rejected"][0]["role"] == "assistant"

    for key in ["prompt", "chosen", "rejected"]:
        assert isinstance(row[key][0]["content"], str)
        assert row[key][0]["content"].strip()

    chosen = row["chosen"][0]["content"]
    rejected = row["rejected"][0]["content"]

    assert chosen.strip() != rejected.strip()

print("DPO format: PASS")

# 5. Eval字段检查
for row in dev + test:

    assert row["question"].strip()
    assert len(row["choices"]) >= 2
    assert row["answer"] in row["choices"]

print("Eval format: PASS")

# 6. 数据来源隔离检查
train_sources = {
    row["source_id"]
    for row in cpt + sft + dpo
}

dev_sources = {
    row["source_id"] for row in dev
}

test_sources = {
    row["source_id"] for row in test
}

assert not train_sources & dev_sources
assert not train_sources & test_sources
assert not dev_sources & test_sources

print("Source isolation: PASS")

# 7. 检查完全重复的问题
def normalize(text):
    return "".join(text.casefold().split())

train_questions = {
    normalize(row["messages"][0]["content"])
    for row in sft
} | {
    normalize(row["prompt"][0]["content"])
    for row in dpo
}

dev_questions = {
    normalize(row["question"])
    for row in dev
}

test_questions = {
    normalize(row["question"])
    for row in test
}

assert not train_questions & dev_questions
assert not train_questions & test_questions
assert not dev_questions & test_questions

print("Exact question overlap: NONE")

# 8. 保存审计结果
result = {
    "experiment": "P2-02",
    "file_integrity": "PASS",
    "schema_validation": "PASS",
    "source_id_isolation": "PASS",
    "exact_question_overlap": "NONE",
    "semantic_overlap_review": "NOT_PERFORMED",
    "expert_review": "NOT_PERFORMED",
    "status": "PASS"
}

Path("results/p2_data_audit.json").write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("\nP2-02 Data audit: PASS")
