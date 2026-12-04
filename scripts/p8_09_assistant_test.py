
import json
import sqlite3

from copy import deepcopy
from pathlib import Path
from contextlib import closing

from src.knowledge_store import KnowledgeStore
from src.knowledge_retriever import KnowledgeRetriever
from src.evidence_pipeline import EvidencePipeline
from src.rule_engine import RuleEngine

from src.assessment_assistant import (
    AssessmentAssistant,
    OutputValidationError,
    build_context,
    validate_output,
    render_report
)


ROOT = Path("results")

PROJECT_ID = "PROJECT-DEMO-001"

OBJECTS = [
    "DB-01",
    "DB-02",
    "DB-03",
    "DB-04"
]

QUESTION = (
    "当前项目的数据库重要数据存储保密性"
    "核查结果是什么？"
    "请说明已发现的问题及需要补充的证据。"
)


def load(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def save(name, data):

    (ROOT / name).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )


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


# ==========================================
# 1. 检查前置实验
# ==========================================

previous = load(
    ROOT / "p8_08_evidence_test.json"
)

assert previous["status"] == "PASS"

assert load(
    ROOT / "p7_pipeline_verify.json"
)["status"] == "PASS"

print("Previous pipeline verification: PASS")


# ==========================================
# 2. 加载结构化知识库
# ==========================================

manifest = load(
    "knowledge_base/demo_units.json"
)

with closing(
    sqlite3.connect(
        "knowledge_base/mipe_knowledge.db"
    )
) as conn:

    store = KnowledgeStore(conn)

    units = [
        store.get(
            item["knowledge_id"],
            item["version"]
        )
        for item in manifest
    ]

    # 规则执行使用任务预先绑定的知识版本，
    # 而不是由模型任意选择执行规则。
    knowledge = store.get(
        "MIPE-DEMO-001",
        "0.1.0"
    )

check(
    "T01 Knowledge integrity",
    units == manifest
)


# ==========================================
# 3. 执行真实混合检索
# ==========================================

retriever = KnowledgeRetriever(units)

hits = retriever.search(
    QUESTION,
    top_k=3
)

print("\nRetrieval results:")

for i, hit in enumerate(hits, 1):

    print(
        i,
        hit["knowledge_id"],
        hit["knowledge"]["assessment_item"]["name"]
    )

check(
    "T02 Correct knowledge retrieval",
    bool(hits)
    and hits[0]["knowledge_id"]
    == knowledge["knowledge_id"]
    and hits[0]["version"]
    == knowledge["version"]
)


# ==========================================
# 4. 重新抽取候选事实
# 检查原始文件及解析结果对应关系
# ==========================================

pipeline = EvidencePipeline(PROJECT_ID)

sources = {
    "p8_05_parsed_documents.json":
        "evidence/demo_documents",

    "p8_06_parsed_images.json":
        "evidence/demo_images",

    "p8_07_parsed_pcaps.json":
        "evidence/demo_pcaps"
}

reconstructed = []

for name in previous["loaded_sources"]:

    documents = load(ROOT / name)

    for doc in documents:

        reconstructed.extend(
            pipeline.extract(
                doc,
                sources[name]
            )
        )

candidates = load(
    ROOT / "p8_08_candidate_facts.json"
)

check(
    "T03 Candidate reconstruction",
    reconstructed == candidates
)

approvals = load(
    ROOT / "p8_08_demo_approvals.json"
)

verified = pipeline.materialize_verified(
    reconstructed,
    approvals
)

check(
    "T04 Verified facts reconstruction",
    verified == load(
        ROOT / "p8_08_verified_facts.json"
    )
)

scope = load(
    ROOT / "p8_08_scope_evidence.json"
)

evidence = scope + verified


# ==========================================
# 5. 重新执行确定性规则
# ==========================================

engine = RuleEngine(knowledge)

result = engine.evaluate(
    PROJECT_ID,
    OBJECTS,
    evidence,
    inventory_complete=True
)

previous_result = load(
    ROOT / "p8_08_assessment_result.json"
)

check(
    "T05 Rule result reproduction",
    result == previous_result
)

check(
    "T06 Confirmed defect retained",
    len(result["confirmed_defects"]) == 1
    and result["confirmed_defects"][0][
        "object_id"
    ] == "DB-04"
)

check(
    "T07 Missing evidence retained",
    result["status"] == "UNKNOWN"
    and set(result["pending_objects"])
    == set(OBJECTS)
)


# ==========================================
# 6. 构建知识与证据上下文
# ==========================================

context = build_context(
    QUESTION,
    knowledge,
    result,
    evidence
)

save(
    "p8_09_context.json",
    context
)

check(
    "T08 Context construction",
    context["status"] == "UNKNOWN"
    and len(context["defects"]) == 1
    and len(context["pending"]) == 4
)


# ==========================================
# 7. 独立测试输出校验器
# 以下数据仅用于验证程序，不是模型输出
# ==========================================

valid = {
    "status": "UNKNOWN",
    "defect_refs": ["D1"],
    "pending_refs": ["P1", "P2", "P3", "P4"],
    "draft": (
        "DB-04存在未启用存储加密的问题，"
        "还需补充算法及密钥管理核查证据。"
    )
}

check(
    "T09 Valid output accepted",
    validate_output(
        json.dumps(valid, ensure_ascii=False),
        context
    ) == valid
)


def expect_rejection(name, payload):

    rejected = False

    try:

        validate_output(payload, context)

    except OutputValidationError:

        rejected = True

    check(name, rejected)


bad = deepcopy(valid)
bad["status"] = "PASS"

expect_rejection(
    "T10 Wrong compliance status rejected",
    json.dumps(bad)
)

bad = deepcopy(valid)
bad["defect_refs"] = []

expect_rejection(
    "T11 Missing defect rejected",
    json.dumps(bad)
)

bad = deepcopy(valid)
bad["defect_refs"].append("D999")

expect_rejection(
    "T12 Invented defect reference rejected",
    json.dumps(bad)
)

bad = deepcopy(valid)
bad["pending_refs"].remove("P4")

expect_rejection(
    "T13 Missing pending object rejected",
    json.dumps(bad)
)

bad = deepcopy(valid)
bad["severity"] = "高风险"

expect_rejection(
    "T14 Unsupported output field rejected",
    json.dumps(bad)
)

expect_rejection(
    "T15 Invalid JSON rejected",
    "所有数据库均符合要求。"
)

bad = deepcopy(valid)
bad["pending_refs"].append("P1")

expect_rejection(
    "T16 Duplicate reference rejected",
    json.dumps(bad)
)


# ==========================================
# 8. 执行真实M3模型推理
# ==========================================

print("\n" + "=" * 60)
print("Loading M3 model")

assistant = AssessmentAssistant()

inference = assistant.generate(context)

raw_output = inference["response"]

print("\nM3 raw output:")
print(raw_output)

save(
    "p8_09_model_inference.json",
    inference
)

check(
    "T17 Real model inference",
    bool(raw_output.strip())
    and inference["generated_tokens"] > 0
)


# ==========================================
# 9. 校验真实模型输出
# 不通过时不修改原始输出
# ==========================================

try:

    validated = validate_output(
        raw_output,
        context
    )

    model_contract = "PASS"
    validation_error = None

    save(
        "p8_09_model_draft.json",
        {
            "review_status": "PENDING",
            "semantic_correctness": "UNVERIFIED",
            "output": validated
        }
    )

except OutputValidationError as error:

    model_contract = "REVIEW_REQUIRED"
    validation_error = str(error)

    save(
        "p8_09_model_draft.json",
        {
            "review_status": "REJECTED_BY_VALIDATOR",
            "semantic_correctness": "UNVERIFIED",
            "raw_output": raw_output,
            "error": validation_error
        }
    )

print("\nModel output contract:", model_contract)

if validation_error:
    print("Validation error:", validation_error)


# ==========================================
# 10. 生成确定性辅助评估报告
# 模型失败不影响可信规则结果
# ==========================================

report = render_report(context)

report_path = (
    ROOT / "p8_09_assessment_report.md"
)

report_path.write_text(
    report,
    encoding="utf-8"
)

check(
    "T18 Deterministic report generation",
    "证据不足" in report
    and "DB-04" in report
    and "尚未核实" in report
)

check(
    "T19 Evidence citation retained",
    all(
        source["source_ref"] in report
        for defect in context["defects"]
        for source in defect["sources"]
    )
)

check(
    "T20 All pending objects retained",
    all(
        item["object_id"] in report
        for item in context["pending"]
    )
)


# ==========================================
# 11. 实验汇总
# ==========================================

summary = {
    "experiment": "P8-09",
    "mode": "synthetic_demo_only",
    "model": "models/merged/M3",
    "question": QUESTION,
    "retrieved_knowledge": [
        hit["knowledge_id"]
        for hit in hits
    ],
    "assessment_status": result["status"],
    "confirmed_defects": len(
        result["confirmed_defects"]
    ),
    "pending_objects": result["pending_objects"],
    "model_inference": "PASS",
    "model_output_contract": model_contract,
    "model_validation_error": validation_error,
    "model_semantic_correctness": "UNVERIFIED",
    "deterministic_report": "PASS",
    "report_path": str(report_path),
    "prompt_tokens": inference["prompt_tokens"],
    "generated_tokens": inference["generated_tokens"],
    "inference_seconds": inference["inference_seconds"],
    "peak_allocated_mib": inference["peak_allocated_mib"],
    "total_tests": len(records),
    "passed_tests": sum(
        item["passed"]
        for item in records
    ),
    "tests": records,
    "integration_status": "PASS",
    "status": (
        "PASS"
        if model_contract == "PASS"
        else "REVIEW_REQUIRED"
    )
}

save(
    "p8_09_assistant_test.json",
    summary
)

print("\n" + "=" * 60)

print("Assessment status:", result["status"])
print("Confirmed defects:", len(context["defects"]))
print("Pending objects:", len(context["pending"]))
print("Model inference seconds:", inference["inference_seconds"])
print("Peak allocated MiB:", inference["peak_allocated_mib"])
print("Model output contract:", model_contract)
print("Deterministic report: PASS")

print(
    "Tests:",
    summary["passed_tests"],
    "/",
    summary["total_tests"]
)

print("Integration:", summary["integration_status"])
print("P8-09 Assistant:", summary["status"])
