
import json
import sqlite3

from copy import deepcopy
from pathlib import Path
from contextlib import closing

from src.knowledge_store import KnowledgeStore
from src.rule_engine import (
    RuleEngine,
    UnsupportedRuleError
)

PROJECT_ID = "PROJECT-DEMO-001"

OBJECTS = [
    "DB-01",
    "DB-02",
    "DB-03",
    "DB-04"
]

# ==================================================
# 1. 从数据库加载固定版本知识
# ==================================================

with closing(
    sqlite3.connect(
        "knowledge_base/mipe_knowledge.db"
    )
) as conn:

    store = KnowledgeStore(conn)

    knowledge = store.get(
        "MIPE-DEMO-001",
        "0.1.0"
    )

    placeholder = store.get(
        "MIPE-DEMO-002",
        "0.1.0"
    )

engine = RuleEngine(knowledge)

print("Knowledge loaded: MIPE-DEMO-001")
print("Executable rule initialized: PASS")

# ==================================================
# 2. 构造模拟证据
# ==================================================

FIELDS = {
    "requires_confidentiality": "SCOPE",
    "encryption_enabled": "E01",
    "algorithm_usage_verified": "E02",
    "key_management_verified": "E03"
}


def build_evidence():

    evidence = []

    for obj in OBJECTS:

        for field, evidence_type in FIELDS.items():

            evidence.append({
                "evidence_id": (
                    f"EV-{obj}-{evidence_type}"
                ),
                "project_id": PROJECT_ID,
                "object_id": obj,
                "evidence_type": evidence_type,
                "field": field,
                "value": True,
                "verified": True,
                "source_ref": (
                    f"synthetic/{obj}/{evidence_type}"
                )
            })

    return evidence


def find_fact(evidence, obj, field):

    return next(
        item for item in evidence
        if item["object_id"] == obj
        and item["field"] == field
    )


records = []


def run_case(
    name,
    evidence,
    expected,
    expected_defects=0,
    inventory_complete=True,
    object_ids=None,
    expected_pending=None
):

    if object_ids is None:
        object_ids = OBJECTS

    result = engine.evaluate(
        PROJECT_ID,
        object_ids,
        evidence,
        inventory_complete
    )

    passed = (
        result["status"] == expected
        and len(result["confirmed_defects"])
        == expected_defects
    )

    if expected_pending is not None:

        passed = (
            passed
            and set(result["pending_objects"])
            == set(expected_pending)
        )

    print(
        name,
        "| Expected:", expected,
        "| Actual:", result["status"],
        "| Defects:", len(
            result["confirmed_defects"]
        ),
        "|", "PASS" if passed else "FAIL"
    )

    records.append({
        "test": name,
        "expected_status": expected,
        "passed": passed,
        "result": result
    })

    assert passed, name

    return result


# ==================================================
# 3. 正常判定测试
# ==================================================

# T01：全部符合
run_case(
    "T01 All compliant",
    build_evidence(),
    "PASS"
)

# T02：全部不符合
evidence = build_evidence()

for obj in OBJECTS:

    find_fact(
        evidence,
        obj,
        "encryption_enabled"
    )["value"] = False

run_case(
    "T02 All noncompliant",
    evidence,
    "FAIL",
    expected_defects=4
)

# T03：3个符合、1个不符合
evidence = build_evidence()

find_fact(
    evidence,
    "DB-04",
    "encryption_enabled"
)["value"] = False

partial_result = run_case(
    "T03 Partial compliance",
    evidence,
    "PARTIAL",
    expected_defects=1
)

# 保存完整部分符合案例
Path("results/p8_04_demo_result.json").write_text(
    json.dumps(
        partial_result,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

# ==================================================
# 4. 证据不足及缺陷保留
# ==================================================

# T04：证据缺失
evidence = [
    item for item in build_evidence()
    if item["evidence_id"] != "EV-DB-04-E03"
]

run_case(
    "T04 Missing evidence",
    evidence,
    "UNKNOWN",
    expected_pending=["DB-04"]
)

# T05：确认缺陷和证据不足同时存在
evidence = [
    item for item in build_evidence()
    if item["evidence_id"] != "EV-DB-04-E03"
]

find_fact(
    evidence,
    "DB-04",
    "encryption_enabled"
)["value"] = False

run_case(
    "T05 Preserve confirmed defect",
    evidence,
    "UNKNOWN",
    expected_defects=1,
    expected_pending=["DB-04"]
)

# ==================================================
# 5. 适用性检查
# ==================================================

# T06：全部不适用
evidence = build_evidence()

for obj in OBJECTS:

    find_fact(
        evidence,
        obj,
        "requires_confidentiality"
    )["value"] = False

run_case(
    "T06 Not applicable",
    evidence,
    "NA"
)

# T07：部分对象不适用
evidence = build_evidence()

find_fact(
    evidence,
    "DB-04",
    "requires_confidentiality"
)["value"] = False

run_case(
    "T07 Exclude inapplicable object",
    evidence,
    "PASS"
)

# T08：缺少适用性依据
evidence = [
    item for item in build_evidence()
    if item["evidence_id"] != "EV-DB-04-SCOPE"
]

run_case(
    "T08 Unknown applicability",
    evidence,
    "UNKNOWN",
    expected_pending=["DB-04"]
)

# ==================================================
# 6. 证据归属及可信状态
# ==================================================

# T09：未核查证据
evidence = build_evidence()

find_fact(
    evidence,
    "DB-04",
    "encryption_enabled"
)["verified"] = False

run_case(
    "T09 Unverified evidence",
    evidence,
    "UNKNOWN",
    expected_pending=["DB-04"]
)

# T10：其他项目的证据
evidence = build_evidence()

find_fact(
    evidence,
    "DB-04",
    "encryption_enabled"
)["project_id"] = "OTHER-PROJECT"

run_case(
    "T10 Cross-project isolation",
    evidence,
    "UNKNOWN",
    expected_pending=["DB-04"]
)

# T11：其他对象的证据
evidence = build_evidence()

find_fact(
    evidence,
    "DB-04",
    "encryption_enabled"
)["object_id"] = "DB-03"

run_case(
    "T11 Cross-object isolation",
    evidence,
    "UNKNOWN",
    expected_pending=["DB-04"]
)

# T12：证据类型不匹配
evidence = build_evidence()

find_fact(
    evidence,
    "DB-04",
    "encryption_enabled"
)["evidence_type"] = "E03"

run_case(
    "T12 Wrong evidence type",
    evidence,
    "UNKNOWN",
    expected_pending=["DB-04"]
)

# ==================================================
# 7. 数据异常检查
# ==================================================

# T13：相互冲突的证据
evidence = build_evidence()

conflict = deepcopy(
    find_fact(
        evidence,
        "DB-04",
        "encryption_enabled"
    )
)

conflict["evidence_id"] = "EV-CONFLICT-001"
conflict["value"] = False

evidence.append(conflict)

run_case(
    "T13 Conflicting evidence",
    evidence,
    "UNKNOWN",
    expected_pending=["DB-04"]
)

# T14：错误的事实类型
evidence = build_evidence()

find_fact(
    evidence,
    "DB-04",
    "encryption_enabled"
)["value"] = "true"

run_case(
    "T14 Invalid fact type",
    evidence,
    "UNKNOWN",
    expected_pending=["DB-04"]
)

# T15：对象清单不完整
run_case(
    "T15 Incomplete inventory",
    build_evidence(),
    "REVIEW",
    inventory_complete=False
)

# T16：空对象清单
run_case(
    "T16 Empty inventory",
    [],
    "REVIEW",
    object_ids=[]
)

# ==================================================
# 8. 禁止执行占位规则
# ==================================================

rejected = False

try:
    RuleEngine(placeholder)

except UnsupportedRuleError:
    rejected = True

assert rejected

records.append({
    "test": "T17 Placeholder rule rejection",
    "passed": rejected
})

print("T17 Placeholder rule rejection | PASS")

# ==================================================
# 9. 重复对象检查
# ==================================================

rejected = False

try:

    engine.evaluate(
        PROJECT_ID,
        ["DB-01", "DB-01"],
        build_evidence(),
        True
    )

except ValueError:
    rejected = True

assert rejected

records.append({
    "test": "T18 Duplicate object rejection",
    "passed": rejected
})

print("T18 Duplicate object rejection | PASS")

# ==================================================
# 10. 保存完整结果
# ==================================================

result = {
    "experiment": "P8-04",
    "mode": "synthetic_demo_only",
    "knowledge_id": knowledge["knowledge_id"],
    "knowledge_version": knowledge["version"],
    "total_tests": len(records),
    "passed_tests": sum(
        item["passed"]
        for item in records
    ),
    "records": records,
    "status": "PASS"
}

Path("results/p8_04_rule_engine.json").write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("P8-04 Rule engine: PASS")
