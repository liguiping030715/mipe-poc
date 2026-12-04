
import json
import hashlib
from pathlib import Path
from transformers import AutoTokenizer

MODEL_PATH = "models/base/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

# 1. 自建训练知识单元
# 仅用于工程流程验证，不是正式密评判定依据
knowledge = [
    {
        "id": "knowledge_001",
        "text": "SM2属于公钥密码算法，可用于数字签名、公钥加密和密钥交换。",
        "question": "SM2属于什么类型的密码算法？",
        "answer": "SM2属于公钥密码算法。",
        "wrong_answer": "SM2属于分组密码算法。"
    },
    {
        "id": "knowledge_002",
        "text": "SM3属于密码杂凑算法，其输出长度为256比特。",
        "question": "SM3的杂凑输出长度是多少？",
        "answer": "256比特。",
        "wrong_answer": "128比特。"
    },
    {
        "id": "knowledge_003",
        "text": "SM4属于分组密码算法，其分组长度和密钥长度均为128比特。",
        "question": "SM4的密钥长度是多少？",
        "answer": "128比特。",
        "wrong_answer": "256比特。"
    },
    {
        "id": "knowledge_004",
        "text": "对称密码算法使用共享秘密密钥完成相应的密码运算。",
        "question": "对称加密是否依赖共享秘密密钥？",
        "answer": "是。",
        "wrong_answer": "否，只需要公开密钥。"
    },
    {
        "id": "knowledge_005",
        "text": "证据不足时，应进一步核查相关事实，不应直接认定测评对象符合要求。",
        "question": "缺少必要证据时能否直接判定符合？",
        "answer": "不能，应补充核查必要证据。",
        "wrong_answer": "可以直接判定符合。"
    },
    {
        "id": "knowledge_006",
        "text": "密码应用评估不能仅依据算法名称，还应结合实际使用方式、密钥管理和适用要求。",
        "question": "系统使用SM4是否足以证明密码应用整体符合要求？",
        "answer": "不足以证明，还需核查实际使用方式、密钥管理及适用要求。",
        "wrong_answer": "只要使用SM4就一定符合全部要求。"
    },
    {
        "id": "knowledge_007",
        "text": "历史测评报告只能作为参考，当前项目的判定需要结合当前有效证据。",
        "question": "能否直接使用其他项目的历史结论替代当前项目证据？",
        "answer": "不能，历史结论只能作为参考。",
        "wrong_answer": "可以直接复制其他项目的测评结论。"
    },
    {
        "id": "knowledge_008",
        "text": "整改建议应针对已识别的问题，并结合系统实际情况，不应虚构未发现的缺陷。",
        "question": "整改建议可以建立在未经证实的缺陷上吗？",
        "answer": "不应当，整改建议应建立在有依据的问题之上。",
        "wrong_answer": "可以虚构缺陷并据此生成整改建议。"
    }
]

# 2. 独立的开发集和测试集
# 不从上述训练样本直接转换
dev = [
    {
        "id": "dev_001",
        "question": "公开密钥是否必须作为秘密信息保存？",
        "choices": {"A": "是", "B": "否"},
        "answer": "B",
        "category": "密钥管理",
        "source_id": "dev_knowledge_001"
    },
    {
        "id": "dev_002",
        "question": "撤销的数字证书是否仍应被无条件信任？",
        "choices": {"A": "是", "B": "否"},
        "answer": "B",
        "category": "数字证书",
        "source_id": "dev_knowledge_002"
    }
]

test = [
    {
        "id": "eval_001",
        "question": "数字签名是否天然提供数据保密性？",
        "choices": {"A": "是", "B": "否"},
        "answer": "B",
        "category": "数字签名",
        "source_id": "eval_knowledge_001"
    },
    {
        "id": "eval_002",
        "question": "密码学安全随机数能否使用固定常量替代？",
        "choices": {"A": "不能", "B": "可以"},
        "answer": "A",
        "category": "随机数",
        "source_id": "eval_knowledge_002"
    },
    {
        "id": "eval_003",
        "question": "编码与加密是否属于完全相同的操作？",
        "choices": {"A": "是", "B": "否"},
        "answer": "B",
        "category": "密码基础",
        "source_id": "eval_knowledge_003"
    },
    {
        "id": "eval_004",
        "question": "数字证书是否可以用于建立身份与公钥之间的关联？",
        "choices": {"A": "可以", "B": "不可以"},
        "answer": "A",
        "category": "数字证书",
        "source_id": "eval_knowledge_004"
    }
]

cpt = []
sft = []
dpo = []

# 3. 从同一知识单元构建三种训练数据
for i, item in enumerate(knowledge, start=1):

    cpt.append({
        "id": f"cpt_{i:04d}",
        "text": item["text"],
        "source_id": item["id"]
    })

    sft.append({
        "id": f"sft_{i:04d}",
        "messages": [
            {
                "role": "user",
                "content": item["question"]
            },
            {
                "role": "assistant",
                "content": item["answer"]
            }
        ],
        "source_id": item["id"]
    })

    dpo.append({
        "id": f"dpo_{i:04d}",
        "prompt": [
            {
                "role": "user",
                "content": item["question"]
            }
        ],
        "chosen": [
            {
                "role": "assistant",
                "content": item["answer"]
            }
        ],
        "rejected": [
            {
                "role": "assistant",
                "content": item["wrong_answer"]
            }
        ],
        "source_id": item["id"]
    })

# 4. 检查数据来源隔离
train_sources = {
    item["id"] for item in knowledge
}

dev_sources = {
    item["source_id"] for item in dev
}

test_sources = {
    item["source_id"] for item in test
}

assert not train_sources & dev_sources
assert not train_sources & test_sources
assert not dev_sources & test_sources

# 5. 将冒烟数据与正式数据分开保存
datasets = {
    "data/cpt/smoke_train.jsonl": cpt,
    "data/sft/smoke_train.jsonl": sft,
    "data/dpo/smoke_train.jsonl": dpo,
    "data/eval/smoke_dev.jsonl": dev,
    "data/eval/smoke_test.jsonl": test
}

manifest = []

for filename, rows in datasets.items():

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                ) + "\n"
            )

    sha256 = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    record = {
        "path": filename,
        "rows": len(rows),
        "sha256": sha256
    }

    manifest.append(record)

    print(filename, ":", len(rows), "rows")

# 6. 统计CPT实际Token数量
cpt_tokens = sum(
    len(tokenizer(
        row["text"],
        add_special_tokens=False
    )["input_ids"])
    for row in cpt
)

result = {
    "experiment": "P2-01",
    "dataset_type": "synthetic_smoke_test",
    "expert_reviewed": False,
    "cpt_tokens": cpt_tokens,
    "source_id_isolation": "PASS",
    "datasets": manifest,
    "status": "PASS"
}

Path("results").mkdir(exist_ok=True)

Path("results/p2_smoke_manifest.json").write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\nCPT tokens:", cpt_tokens)
print("Source ID isolation: PASS")
print("P2-01 Smoke dataset build: PASS")
