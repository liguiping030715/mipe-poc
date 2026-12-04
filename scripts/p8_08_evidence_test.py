
import json
import sqlite3

from copy import deepcopy
from pathlib import Path
from contextlib import closing

from src.knowledge_store import KnowledgeStore
from src.rule_engine import RuleEngine
from src.evidence_pipeline import (
    EvidencePipeline,
    EvidenceError
)

PROJECT_ID = "PROJECT-DEMO-001"

OBJECTS = [
    "DB-01",
    "DB-02",
    "DB-03",
    "DB-04"
]

ROOT = Path("results")

pipeline = EvidencePipeline(PROJECT_ID)

# ==========================================
# 1. 加载已有解析结果
# ==========================================

sources = [
    (
        "p8_05_document_test.json",
        "p8_05_parsed_documents.json",
        "evidence/demo_documents",
        True
    ),
    (
        "p8_06_image_test.json",
        "p8_06_parsed_images.json",
        "evidence/demo_images",
        False
    ),
    (
        "p8_07_pcap_test.json",
        "p8_07_parsed_pcaps.json",
        "evidence/demo_pcaps",
        True
    )
]

documents = []
candidates = []
loaded_sources = []
skipped_sources = []
document_ids = set()

for report_name, data_name, folder, required in sources:

    report_path = ROOT / report_name
    data_path = ROOT / data_name

    if not (
        report_path.is_file()
        and data_path.is_file()
    ):

        if required:
            raise FileNotFoundError(data_path)

        print("Optional source skipped:", data_name)
        skipped_sources.append(data_name)

        continue

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    assert report["status"] == "PASS"

    batch = json.loads(
        data_path.read_text(encoding="utf-8")
    )

    assert len(batch) == report["documents"]

    for doc in batch:

        doc_id = doc["document_id"]

        assert doc_id not in document_ids
        document_ids.add(doc_id)

        extracted = pipeline.extract(
            doc,
            folder
        )

        candidates.extend(extracted)
        documents.append(doc)

        print(
            doc["filename"],
            "| Candidates:", len(extracted)
        )

    loaded_sources.append(data_name)

print("\nTotal documents:", len(documents))
print("Candidate facts:", len(candidates))

# ==========================================
# 2. 测试记录
# ==========================================

records = []


def check(name, passed):

    records.append({
        "test": name,
        "passed": bool(passed)
    })

    print(
        name,
        ": PASS" if passed else ": FAIL"
    )

    assert passed, name


def expect_rejection(name, action):

    rejected = False

    try:
        action()

    except EvidenceError:
        rejected = True

    check(name, rejected)


check(
    "T01 All candidates remain unverified",
    bool(candidates)
    and all(
        item["verified"] is False
        for item in candidates
    )
)

check(
    "T02 Unique candidate identifiers",
    len({
        item["candidate_id"]
        for item in candidates
    }) == len(candidates)
)

# ==========================================
# 3. 检查实际Excel抽取结果
# ==========================================

excel_facts = [
    item for item in candidates
    if item["semantic_type"] == "CONFIG_DECLARATION"
    and item["field"] == "encryption_enabled"
]

actual_states = {
    item["object_id"]: item["value"]
    for item in excel_facts
}

expected_states = {
    "DB-01": True,
    "DB-02": True,
    "DB-03": True,
    "DB-04": False
}

check(
    "T03 Excel configuration extraction",
    len(excel_facts) == 4
    and actual_states == expected_states
)

# ==========================================
# 4. 检查PDF及Word语义
# ==========================================

pdf_facts = [
    item for item in candidates
    if item["semantic_type"]
    == "INSPECTION_DECLARATION"
]

check(
    "T04 PDF negative configuration",
    any(
        item["object_id"] == "DB-04"
        and item["value"] is False
        for item in pdf_facts
    )
)

design_facts = [
    item for item in candidates
    if item["semantic_type"]
    == "DESIGN_REQUIREMENT"
]

check(
    "T05 Word design semantic separation",
    bool(design_facts)
    and all(
        item["field"] == "planned_algorithm"
        for item in design_facts
    )
)

network_facts = [
    item for item in candidates
    if item["semantic_type"]
    == "NETWORK_OBSERVATION"
]

check(
    "T06 PCAP observation isolation",
    bool(network_facts)
    and all(
        item["object_id"] is None
        and item["field"] == "protocol_observation"
        for item in network_facts
    )
)

check(
    "T07 No automatic algorithm compliance",
    not any(
        item["field"] == "algorithm_usage_verified"
        for item in candidates
    )
)

if "p8_06_parsed_images.json" in loaded_sources:

    image_facts = [
        item for item in candidates
        if item["semantic_type"]
        == "SCREENSHOT_DECLARATION"
    ]

    check(
        "T08 OCR candidate extraction",
        len(image_facts) == 2
        and {
            item["object_id"]: item["value"]
            for item in image_facts
        } == {
            "DB-01": True,
            "DB-04": False
        }
    )

# ==========================================
# 5. 未审批候选事实不得进入规则引擎
# ==========================================

verified_before = pipeline.materialize_verified(
    candidates,
    []
)

check(
    "T09 No approval means no verified facts",
    verified_before == []
)

# ==========================================
# 6. 构造模拟审批记录
# 注意：这里不是实际专家审核
# ==========================================

def demo_approval(candidate):

    return {
        "candidate_id": candidate["candidate_id"],
        "project_id": PROJECT_ID,
        "reviewer_id": "DEMO-REVIEWER",
        "decision": "APPROVE",
        "review_mode": "synthetic_demo"
    }


# 本轮只模拟核查Excel中的4条加密状态
approvals = [
    demo_approval(item)
    for item in excel_facts
]

verified = pipeline.materialize_verified(
    candidates,
    approvals
)

check(
    "T10 Explicit approval conversion",
    len(verified) == 4
    and all(
        item["verified"] is True
        and item["evidence_type"] == "E01"
        for item in verified
    )
)

check(
    "T11 Original candidates unchanged",
    all(
        item["verified"] is False
        for item in candidates
    )
)

check(
    "T12 Verified source traceability",
    all(
        item["source_ref"]
        and item["candidate_id"]
        for item in verified
    )
)

# ==========================================
# 7. 负向安全检查
# ==========================================

expect_rejection(
    "T13 Design requirement approval rejected",
    lambda: pipeline.materialize_verified(
        candidates,
        [demo_approval(design_facts[0])]
    )
)

expect_rejection(
    "T14 Network observation approval rejected",
    lambda: pipeline.materialize_verified(
        candidates,
        [demo_approval(network_facts[0])]
    )
)

tampered = deepcopy(candidates)

target = next(
    item for item in tampered
    if item["candidate_id"]
    == excel_facts[0]["candidate_id"]
)

target["value"] = not target["value"]

expect_rejection(
    "T15 Candidate tampering rejected",
    lambda: pipeline.materialize_verified(
        tampered,
        approvals
    )
)

bad_approval = deepcopy(approvals[0])
bad_approval["project_id"] = "OTHER-PROJECT"

expect_rejection(
    "T16 Cross-project approval rejected",
    lambda: pipeline.materialize_verified(
        candidates,
        [bad_approval]
    )
)

bad_approval = deepcopy(approvals[0])
bad_approval["candidate_id"] = "unknown-candidate"

expect_rejection(
    "T17 Unknown approval target rejected",
    lambda: pipeline.materialize_verified(
        candidates,
        [bad_approval]
    )
)

# ==========================================
# 8. 加载确定性密评规则
# ==========================================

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

engine = RuleEngine(knowledge)

# ==========================================
# 9. 模拟独立范围核查记录
#
# 这些范围事实不是从Excel自动推断出来的。
# 仅模拟测评人员已经确认对象适用性。
# ==========================================

scope_evidence = [
    {
        "evidence_id": f"EV-{obj}-SCOPE",
        "project_id": PROJECT_ID,
        "object_id": obj,
        "evidence_type": "SCOPE",
        "field": "requires_confidentiality",
        "value": True,
        "verified": True,
        "source_ref": f"synthetic_scope_review/{obj}",
        "review_mode": "synthetic_demo"
    }
    for obj in OBJECTS
]

# ==========================================
# 10. 审批前规则判定
# ==========================================

before_result = engine.evaluate(
    PROJECT_ID,
    OBJECTS,
    scope_evidence + verified_before,
    inventory_complete=True
)

check(
    "T18 Unreviewed evidence cannot confirm defects",
    before_result["status"] == "UNKNOWN"
    and before_result["confirmed_defects"] == []
)

# ==========================================
# 11. 审批后规则判定
# ==========================================

after_result = engine.evaluate(
    PROJECT_ID,
    OBJECTS,
    scope_evidence + verified,
    inventory_complete=True
)

check(
    "T19 Verified defect detected",
    len(after_result["confirmed_defects"]) == 1
    and after_result["confirmed_defects"][0][
        "object_id"
    ] == "DB-04"
)

check(
    "T20 Missing evidence prevents final compliance",
    after_result["status"] == "UNKNOWN"
    and set(after_result["pending_objects"])
    == set(OBJECTS)
)

# ==========================================
# 12. 保存全链路实验产物
# ==========================================

def save(name, content):

    (ROOT / name).write_text(
        json.dumps(
            content,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


save(
    "p8_08_candidate_facts.json",
    candidates
)

save(
    "p8_08_demo_approvals.json",
    approvals
)

save(
    "p8_08_verified_facts.json",
    verified
)

save(
    "p8_08_scope_evidence.json",
    scope_evidence
)

save(
    "p8_08_assessment_result.json",
    after_result
)

summary = {
    "experiment": "P8-08",
    "mode": "synthetic_demo_only",
    "documents": len(documents),
    "loaded_sources": loaded_sources,
    "skipped_sources": skipped_sources,
    "candidate_facts": len(candidates),
    "approved_facts": len(verified),
    "scope_facts": len(scope_evidence),
    "status_before_review": before_result["status"],
    "status_after_review": after_result["status"],
    "confirmed_defects": len(
        after_result["confirmed_defects"]
    ),
    "pending_objects": after_result["pending_objects"],
    "total_tests": len(records),
    "passed_tests": sum(
        item["passed"] for item in records
    ),
    "tests": records,
    "status": "PASS"
}

save("p8_08_evidence_test.json", summary)

print("\n" + "=" * 60)

print("Documents:", len(documents))
print("Candidate facts:", len(candidates))
print("Approved facts:", len(verified))

print(
    "Before review:",
    before_result["status"]
)

print(
    "After review:",
    after_result["status"]
)

print(
    "Confirmed defects:",
    len(after_result["confirmed_defects"])
)

print(
    "Pending objects:",
    after_result["pending_objects"]
)

print(
    "Tests:",
    summary["passed_tests"],
    "/",
    summary["total_tests"]
)

print("P8-08 Evidence pipeline: PASS")
