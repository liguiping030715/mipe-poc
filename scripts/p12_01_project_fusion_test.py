
import json

from copy import deepcopy
from pathlib import Path

from src.evidence_fusion import FusionError

from src.project_evidence_fusion import (
    fuse_project_evidence
)


PROJECT_ID = "PROJECT-P12-DEMO"

OBJECTS = [
    "DB-01",
    "DB-02",
    "DB-03",
    "DB-04"
]

OUTPUT = Path(
    "results/p12_01_project_fusion_test.json"
)

tests = []


def check(name, condition):

    tests.append({

        "test": name,

        "passed": bool(condition)
    })

    print(
        name,
        ": PASS" if condition else ": FAIL"
    )

    if not condition:
        raise AssertionError(name)


# ======================================
# 1. 构建模拟解析记录
# ======================================

def make_document(
    document_id,
    object_id,
    value,
    method="RULE"
):

    text = (
        f"数据库{object_id}目前"
        + (
            "已启用"
            if value
            else "未启用"
        )
        + "存储加密功能。"
    )

    block = {

        "block_id": "B1",

        "location": "Paragraph:1",

        "content": text
    }

    parsed = {

        "project_id": PROJECT_ID,

        "document_id": document_id,

        "filename": document_id + ".docx",

        "sha256": "0" * 64,

        "blocks": [block]
    }

    candidate = {

        "project_id": PROJECT_ID,

        "document_id": document_id,

        "filename": parsed["filename"],

        "file_sha256": parsed["sha256"],

        "object_id": object_id,

        "field": "encryption_enabled",

        "value": value,

        "semantic_type":
            "INSPECTION_DECLARATION",

        "source_blocks": [
            deepcopy(block)
        ],

        "verified": False
    }

    return {

        "parsed": parsed,

        "rule_candidates": (
            [candidate]
            if method == "RULE"
            else []
        ),

        "model_candidates": (
            [candidate]
            if method == "MODEL"
            else []
        )
    }


def fuse(documents):

    return fuse_project_evidence(

        PROJECT_ID,

        documents,

        OBJECTS
    )


# ======================================
# 2. 同一对象跨文件一致
# ======================================

yes1 = make_document(
    "DOC-001",
    "DB-01",
    True
)

yes2 = make_document(
    "DOC-002",
    "DB-01",
    True
)

result = fuse([yes1, yes2])

check(
    "T01 Cross-file agreement merged",

    len(result["ordinary_review"]) == 1

    and len(
        result["ordinary_review"][0][
            "proposals"
        ]
    ) == 2
)


# ======================================
# 3. 跨文件规则证据冲突
# ======================================

no1 = make_document(
    "DOC-003",
    "DB-01",
    False
)

result = fuse([yes1, no1])

check(
    "T02 Cross-file evidence conflict isolated",

    len(result["evidence_conflicts"]) == 1

    and not result["ordinary_review"]

    and result["evidence_conflicts"][0][
        "value"
    ] is None
)


# ======================================
# 4. 模型与规则分歧
# ======================================

model_no = make_document(
    "DOC-004",
    "DB-01",
    False,
    method="MODEL"
)

result = fuse([yes1, model_no])

check(
    "T03 Model disagreement distinguished",

    len(result["model_disagreements"]) == 1

    and not result["evidence_conflicts"]

    and not result["ordinary_review"]

    and result["model_disagreements"][0][
        "rule_values"
    ] == [True]

    and result["model_disagreements"][0][
        "model_values"
    ] == [False]

    and result["model_disagreements"][0][
        "value"
    ] is None
)


# ======================================
# 5. 模型独有线索
# ======================================

model_only = make_document(
    "DOC-005",
    "DB-02",
    True,
    method="MODEL"
)

result = fuse([model_only])

check(
    "T04 Model-only priority review",

    len(result["priority_review"]) == 1

    and not result["ordinary_review"]
)


# ======================================
# 6. 不同对象不能错误合并
# ======================================

other = make_document(
    "DOC-006",
    "DB-03",
    False
)

result = fuse([yes1, other])

check(
    "T05 Different objects remain separate",

    len(result["ordinary_review"]) == 2

    and not result["evidence_conflicts"]
)


# ======================================
# 7. 多模型候选之间存在分歧
# ======================================

model_other = make_document(
    "DOC-007",
    "DB-02",
    False,
    method="MODEL"
)

result = fuse([
    model_only,
    model_other
])

check(
    "T06 Model-only disagreement isolated",

    len(result["model_disagreements"]) == 1

    and not result["priority_review"]
)


# ======================================
# 8. 异常数据拒绝测试
# ======================================

def rejected(documents):

    try:

        fuse(documents)

    except FusionError:

        return True

    return False


bad_project = deepcopy(yes1)

bad_project["parsed"]["project_id"] = (
    "OTHER-PROJECT"
)

check(
    "T07 Cross-project input rejected",

    rejected([bad_project])
)


unknown_object = make_document(
    "DOC-008",
    "DB-99",
    True
)

check(
    "T08 Unknown object rejected",

    rejected([unknown_object])
)


check(
    "T09 Duplicate document rejected",

    rejected([yes1, yes1])
)


bad_source = deepcopy(yes1)

bad_source["rule_candidates"][0][
    "source_blocks"
][0]["content"] = "Changed content"

check(
    "T10 Invalid source rejected",

    rejected([bad_source])
)


bad_approval = deepcopy(yes1)

bad_approval["rule_candidates"][0][
    "verified"
] = True

check(
    "T11 Automatic approval rejected",

    rejected([bad_approval])
)


# ======================================
# 9. 项目级组合测试
# ======================================

result = fuse([

    yes1,

    no1,

    model_only,

    other
])


check(
    "T12 All review groups remain unverified",

    all(

        item["verified"] is False

        and all(

            proposal["candidate"]["verified"]
            is False

            for proposal in item["proposals"]
        )

        for group in result.values()

        for item in group
    )
)


check(
    "T13 Project review routing correct",

    len(result["ordinary_review"]) == 1

    and len(result["priority_review"]) == 1

    and len(result["evidence_conflicts"]) == 1

    and len(result["model_disagreements"]) == 0
)


check(
    "T14 Empty input does not create facts",

    all(
        not group
        for group in fuse([]).values()
    )
)


# ======================================
# 10. 保存测试结果
# ======================================

report = {

    "experiment": "P12-01A",

    "test_type":
        "synthetic_project_fusion_unit_test",

    "automatic_approval": False,

    "total_tests": len(tests),

    "passed_tests": sum(
        item["passed"]
        for item in tests
    ),

    "tests": tests,

    "demo_result": result,

    "status": "PASS"
}

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT.write_text(

    json.dumps(
        report,
        ensure_ascii=False,
        indent=2
    ),

    encoding="utf-8"
)

print("\n" + "=" * 60)

print("Experiment: P12-01A")

print("Cross-file fusion: PASS")

print("Project isolation: PASS")

print("Inventory validation: PASS")

print("Evidence conflict isolation: PASS")

print("Model disagreement isolation: PASS")

print("Automatic approval: NO")

print(
    "Tests:",
    report["passed_tests"],
    "/",
    report["total_tests"]
)

print("Results saved:", OUTPUT)

print("P12-01A Project evidence fusion: PASS")
