
import json
import hashlib

from copy import deepcopy
from pathlib import Path
from collections import Counter

from src.evidence_fusion import (
    fuse_candidates,
    FusionError
)


# ==========================================
# 1. 文件配置
# ==========================================

ROOT = Path("results")

OUTPUT = ROOT / (
    "p11_07_fusion_test.json"
)

MANIFEST = Path(
    "evidence/p11_semantic_dev/manifest.json"
)

PROJECT_ID = "PROJECT-P11-SEMANTIC-001"


def load(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


manifest = load(MANIFEST)

p05 = load(
    ROOT / "p11_05_semantic_test.json"
)

p06 = load(
    ROOT / "p11_06_rag_semantic_test.json"
)

if p05["status"] != "EXPERIMENT_COMPLETED":
    raise RuntimeError("P11-05 not completed")

if p06["status"] != "EXPERIMENT_COMPLETED":
    raise RuntimeError("P11-06 not completed")


files = {
    item["case_id"]: item
    for item in manifest["files"]
}

old_records = {
    item["case_id"]: item
    for item in p05["records"]
}

new_records = {
    item["case_id"]: item
    for item in p06["records"]
}

cases = manifest["definitions"]

if not (
    len(cases)
    == len(files)
    == len(old_records)
    == len(new_records)
    == 10
):

    raise RuntimeError(
        "Unexpected case count"
    )


# ==========================================
# 2. 测试辅助函数
# ==========================================

tests = []


def check(name, passed):

    tests.append({
        "test": name,
        "passed": bool(passed)
    })

    print(
        name,
        ": PASS" if passed else ": FAIL"
    )

    if not passed:
        raise AssertionError(name)


def pairs(candidates):

    return [
        (
            item["object_id"],
            item["value"]
        )
        for item in candidates
        if type(item["value"]) is bool
    ]


def evaluate(expected, actual):

    expected = Counter(expected)

    actual = Counter(actual)

    tp = sum(
        (expected & actual).values()
    )

    fp = sum(
        (actual - expected).values()
    )

    fn = sum(
        (expected - actual).values()
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "exact_match": expected == actual,
        "actual": list(actual.elements())
    }


# ==========================================
# 3. 冻结材料检查
# ==========================================

for case in cases:

    cid = case["case_id"]

    source = files[cid]

    digest = hashlib.sha256(
        Path(source["path"]).read_bytes()
    ).hexdigest()

    if not (
        digest
        == source["sha256"]
        == old_records[cid]["file_sha256"]
        == new_records[cid]["file_sha256"]
    ):

        raise RuntimeError(
            f"Evidence changed: {cid}"
        )

    if not (
        case["expected"]
        == old_records[cid]["expected"]
        == new_records[cid]["expected"]
    ):

        raise RuntimeError(
            f"Expected facts changed: {cid}"
        )


check(
    "T01 Frozen evidence consistency",
    True
)


# ==========================================
# 4. 独立融合机制测试
# ==========================================

probe = {
    "project_id": "PROJECT-PROBE",
    "document_id": "PROBE",
    "filename": "probe.docx",
    "sha256": "0" * 64,
    "blocks": [
        {
            "block_id": "B1",
            "location": "Paragraph:1",
            "content": (
                "数据库DB-01已启用存储加密。"
            )
        },
        {
            "block_id": "B2",
            "location": "Paragraph:2",
            "content": (
                "数据库DB-01未启用存储加密。"
            )
        }
    ]
}


def make_candidate(value, index):

    return {
        "project_id": probe["project_id"],
        "document_id": probe["document_id"],
        "filename": probe["filename"],
        "file_sha256": probe["sha256"],
        "object_id": "DB-01",
        "field": "encryption_enabled",
        "value": value,
        "semantic_type": (
            "INSPECTION_DECLARATION"
        ),
        "source_blocks": [
            deepcopy(
                probe["blocks"][index]
            )
        ],
        "verified": False
    }


yes = make_candidate(True, 0)

no = make_candidate(False, 1)


# T02: 规则和模型一致

result = fuse_candidates(
    probe,
    [yes],
    [yes]
)

check(
    "T02 Agreement routed to ordinary review",

    len(result["ordinary_review"]) == 1
    and len(
        result["ordinary_review"][0]["proposals"]
    ) == 2
    and not result["conflicts"]
)


# T03: 模型独有候选

result = fuse_candidates(
    probe,
    [],
    [yes]
)

check(
    "T03 Model-only fact requires priority review",

    len(result["priority_review"]) == 1
    and not result["ordinary_review"]
)


# T04: 规则独有候选

result = fuse_candidates(
    probe,
    [yes],
    []
)

check(
    "T04 Rule-only fact retained",

    len(result["ordinary_review"]) == 1
    and not result["priority_review"]
)


# T05: 规则与模型冲突

result = fuse_candidates(
    probe,
    [yes],
    [no]
)

check(
    "T05 Cross-method conflict isolated",

    len(result["conflicts"]) == 1
    and result["conflicts"][0]["value"] is None
    and not result["ordinary_review"]
    and not result["priority_review"]
)


# T06: 规则内部冲突

result = fuse_candidates(
    probe,
    [yes, no],
    [yes]
)

check(
    "T06 Internal rule conflict isolated",

    len(result["conflicts"]) == 1
    and not result["ordinary_review"]
)


# T07: 相同事实去重

result = fuse_candidates(
    probe,
    [yes, yes],
    []
)

check(
    "T07 Duplicate facts merged",

    len(result["ordinary_review"]) == 1
    and len(
        result["ordinary_review"][0]["proposals"]
    ) == 2
)


# T08: 没有候选事实

result = fuse_candidates(
    probe,
    [],
    []
)

check(
    "T08 Empty evidence remains unknown",

    all(
        not items
        for items in result.values()
    )
)


# T09: 非法候选拒绝

bad_source = deepcopy(yes)

bad_source["source_blocks"][0]["content"] = (
    "Tampered content"
)

bad_approval = deepcopy(yes)

bad_approval["verified"] = True

bad_project = deepcopy(yes)

bad_project["project_id"] = (
    "OTHER-PROJECT"
)

bad_file = deepcopy(yes)

bad_file["file_sha256"] = "1" * 64

bad_value = deepcopy(yes)

bad_value["value"] = "true"

bad_candidates = [
    bad_source,
    bad_approval,
    bad_project,
    bad_file,
    bad_value
]

rejected = 0

for candidate in bad_candidates:

    try:

        fuse_candidates(
            probe,
            [candidate],
            []
        )

    except FusionError:

        rejected += 1


check(
    "T09 Invalid candidates rejected",

    rejected == len(bad_candidates)
)


# ==========================================
# 5. 实际材料融合实验
# ==========================================

records = []

for case in cases:

    cid = case["case_id"]

    old = old_records[cid]

    new = new_records[cid]

    parsed = {
        "project_id": PROJECT_ID,
        "document_id": cid,
        "filename": Path(
            files[cid]["path"]
        ).name,
        "sha256": files[cid]["sha256"],
        "blocks": old["parsed_blocks"]
    }

    rule_candidates = new["A2"]["candidates"]

    model_candidates = new["A4"]["candidates"]

    if new["A4"]["contract_status"] != "PASS":

        if model_candidates:

            raise RuntimeError(
                "Invalid model output has candidates"
            )

    expected = [
        (
            item["object_id"],
            item["value"]
        )
        for item in case["expected"]
    ]

    # --------------------------------------
    # A2-C: 规则＋冲突处理
    # --------------------------------------

    a2c = fuse_candidates(
        parsed,
        rule_candidates,
        []
    )

    # --------------------------------------
    # A5-U: 无控制并集
    # 同值去重，但保留矛盾状态
    # --------------------------------------

    union_pairs = sorted(
        set(
            pairs(rule_candidates)
            + pairs(model_candidates)
        )
    )

    # --------------------------------------
    # A5: 完整分级候选管理
    # --------------------------------------

    fused = fuse_candidates(
        parsed,
        rule_candidates,
        model_candidates
    )

    ordinary = pairs(
        fused["ordinary_review"]
    )

    priority = pairs(
        fused["priority_review"]
    )

    ordinary_metrics = evaluate(
        expected,
        ordinary
    )

    # 重点复核线索单独统计，
    # 不与普通审核候选混为一谈

    priority_correct = sum(
        pair in expected
        for pair in priority
    )

    priority_incorrect = (
        len(priority)
        - priority_correct
    )

    # 所有非冲突候选中的覆盖情况，
    # 仅用于估算人工复核的潜在收益

    review_metrics = evaluate(
        expected,
        ordinary + priority
    )

    record = {
        "case_id": cid,
        "description": case["description"],
        "expected": expected,

        "A2_C": evaluate(
            expected,
            pairs(a2c["ordinary_review"])
        ),

        "A5_U": evaluate(
            expected,
            union_pairs
        ),

        "A5_ordinary": ordinary_metrics,

        "A5_all_review": review_metrics,

        "priority_review_count":
            len(priority),

        "priority_correct":
            priority_correct,

        "priority_incorrect":
            priority_incorrect,

        "conflict_count":
            len(fused["conflicts"]),

        "model_contract_status":
            new["A4"]["contract_status"],

        "fusion":
            fused
    }

    records.append(record)

    print("\n" + "=" * 60)

    print("Case:", cid)

    print(case["description"])

    print("Expected:", expected)

    print(
        "A2-C:",
        record["A2_C"]["actual"]
    )

    print("A5-U:", union_pairs)

    print("Ordinary review:", ordinary)

    print("Priority review:", priority)

    print(
        "Conflicts:",
        record["conflict_count"]
    )


# ==========================================
# 6. 整体安全约束检查
# ==========================================

by_id = {
    item["case_id"]: item
    for item in records
}


check(
    "T10 S10 conflict isolated",

    by_id["S10"]["conflict_count"] >= 1

    and not by_id["S10"]["A5_ordinary"]["actual"]

    and not by_id["S10"]["A5_all_review"]["actual"]
)


check(
    "T11 Model-only facts never enter ordinary review",

    all(
        "RULE" in candidate["supporting_methods"]

        for record in records

        for candidate in record["fusion"][
            "ordinary_review"
        ]
    )
)


check(
    "T12 No automatic evidence approval",

    all(

        candidate["verified"] is False

        and all(
            proposal["candidate"]["verified"]
            is False

            for proposal in candidate["proposals"]
        )

        for record in records

        for group in record["fusion"].values()

        for candidate in group
    )
)


# ==========================================
# 7. 汇总指标
# ==========================================

def summarize(method):

    tp = sum(
        row[method]["tp"]
        for row in records
    )

    fp = sum(
        row[method]["fp"]
        for row in records
    )

    fn = sum(
        row[method]["fn"]
        for row in records
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,

        "precision": (
            tp / (tp + fp)
            if tp + fp
            else None
        ),

        "recall": (
            tp / (tp + fn)
            if tp + fn
            else None
        ),

        "f1": (
            2 * tp / (2 * tp + fp + fn)
            if 2 * tp + fp + fn
            else None
        ),

        "exact_match_count": sum(
            row[method]["exact_match"]
            for row in records
        )
    }


metrics = {
    "A2_original": p06["A2_rule"],
    "A2_conflict_control": summarize("A2_C"),
    "A3_m3": p06["A3_m3"],
    "A4_m3_rag": p06["A4_m3_rag"],
    "A5_uncontrolled_union": summarize("A5_U"),
    "A5_ordinary_review": summarize("A5_ordinary"),
    "A5_all_nonconflict_review": summarize(
        "A5_all_review"
    )
}


priority_count = sum(
    row["priority_review_count"]
    for row in records
)

priority_correct = sum(
    row["priority_correct"]
    for row in records
)

priority_incorrect = sum(
    row["priority_incorrect"]
    for row in records
)

conflict_count = sum(
    row["conflict_count"]
    for row in records
)


# ==========================================
# 8. 保存实验结果
# ==========================================

result = {
    "experiment": "P11-07",

    "dataset": (
        "synthetic_semantic_development"
    ),

    "document_count": len(records),

    "new_model_inference": False,

    "same_evidence_files": True,

    "metrics": metrics,

    "priority_review_count":
        priority_count,

    "priority_review_correct":
        priority_correct,

    "priority_review_incorrect":
        priority_incorrect,

    "isolated_conflicts":
        conflict_count,

    "automatic_approval": False,

    "records": records,

    "tests": tests,

    "total_tests": len(tests),

    "passed_tests": sum(
        test["passed"]
        for test in tests
    ),

    "status": "PASS"
}


OUTPUT.write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    ),
    encoding="utf-8"
)


# ==========================================
# 9. 输出实验汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P11-07")

print("Documents:", len(records))

print("New model inference: NO")

for method, values in metrics.items():

    print("\n" + method)

    for name in [
        "tp",
        "fp",
        "fn",
        "precision",
        "recall",
        "f1",
        "exact_match_count"
    ]:

        print(name + ":", values[name])


print("\nReview workload:")

print(
    "Priority review count:",
    priority_count
)

print(
    "Priority review correct:",
    priority_correct
)

print(
    "Priority review incorrect:",
    priority_incorrect
)

print(
    "Isolated conflicts:",
    conflict_count
)

print(
    "Automatic approval:",
    "NO"
)

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("Results saved:", OUTPUT)

print("P11-07 Evidence fusion: PASS")
