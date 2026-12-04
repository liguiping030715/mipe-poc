
import json
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_PATH = Path(
    "knowledge_base/knowledge_schema.json"
)

DATA_PATH = Path(
    "knowledge_base/demo_knowledge.json"
)

schema = json.loads(
    SCHEMA_PATH.read_text(encoding="utf-8")
)

knowledge = json.loads(
    DATA_PATH.read_text(encoding="utf-8")
)

# 1. 检查Schema自身合法性
Draft202012Validator.check_schema(schema)

validator = Draft202012Validator(schema)

print("JSON Schema definition: PASS")


# 2. 知识结构及业务约束检查
def validate_knowledge(item):

    validator.validate(item)

    provenance = item["provenance"]

    # 未经审核的知识不能启用生产判定
    if provenance["production_enabled"]:

        if provenance["source_type"] == "synthetic_demo":
            raise ValueError(
                "Synthetic knowledge cannot enter production"
            )

        if provenance["review_status"] != "approved":
            raise ValueError(
                "Production knowledge requires approval"
            )

        if not all(
            basis["verified"] and basis["clause"]
            for basis in item["normative_basis"]
        ):
            raise ValueError(
                "Normative basis is not verified"
            )

    # 已声明的等级必须有审核依据
    severity = item["severity"]

    if severity["level"] is not None:

        if not severity["verified"] or not severity["basis"]:
            raise ValueError(
                "Severity requires a verified basis"
            )

    # 证据编号不得重复
    ids = [
        e["evidence_id"]
        for e in item["evidence_types"]
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evidence IDs")


validate_knowledge(knowledge)

print("Knowledge structure: PASS")
print("Production approval guard: PASS")
print("Knowledge ID:", knowledge["knowledge_id"])


# 3. 构造异常样本
negative_cases = []

# 缺少必要字段
bad = deepcopy(knowledge)
del bad["normative_basis"]
negative_cases.append(("Missing normative basis", bad))

# 非法规则操作符
bad = deepcopy(knowledge)
bad["applicability"]["operator"] = "eval"
negative_cases.append(("Invalid operator", bad))

# 模拟知识非法进入生产
bad = deepcopy(knowledge)
bad["provenance"]["production_enabled"] = True
negative_cases.append(("Unapproved production use", bad))

# 无依据的风险等级
bad = deepcopy(knowledge)
bad["severity"]["level"] = "高风险"
negative_cases.append(("Unsupported severity", bad))

# 缺少部分符合聚合机制
bad = deepcopy(knowledge)
del bad["decision_rule"]["partial_criteria"]
negative_cases.append(("Missing partial criteria", bad))

# 重复证据编号
bad = deepcopy(knowledge)
bad["evidence_types"].append(
    deepcopy(bad["evidence_types"][0])
)
negative_cases.append(("Duplicate evidence ID", bad))


# 4. 执行负向测试
records = []

for name, item in negative_cases:

    try:
        validate_knowledge(item)
        rejected = False

    except Exception:
        rejected = True

    records.append({
        "test": name,
        "rejected": rejected
    })

    print(
        name,
        ": PASS" if rejected else ": FAIL"
    )

assert all(
    row["rejected"]
    for row in records
)

# 5. 保存验证结果
result = {
    "experiment": "P8-01",
    "knowledge_id": knowledge["knowledge_id"],
    "schema_validation": "PASS",
    "positive_cases": 1,
    "negative_cases": len(records),
    "negative_cases_rejected": sum(
        row["rejected"]
        for row in records
    ),
    "production_enabled": False,
    "records": records,
    "status": "PASS"
}

Path("results").mkdir(exist_ok=True)

Path("results/p8_01_validate.json").write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\nP8-01 Knowledge schema validation: PASS")
