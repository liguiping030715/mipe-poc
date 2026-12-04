"""Local acceptance tests; genuine DOCX parsing, synthetic candidate inputs.
No GPU, DB or real project data required. Run from MIPE-PoC root.
"""
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document
from src.document_parser import DocumentParser
from src.evidence_pipeline import EvidencePipeline, EvidenceError
from src.safe_review import build_review, apply_review, REVIEWER
from src.evidence_fusion import FusionError

P = "PROJECT-P12-REVIEW"
OBJECTS = ["DB-01", "DB-02", "DB-03", "DB-04"]
BATCH = 1
pipeline = EvidencePipeline(P)
parser = DocumentParser()
tests = []


def check(name, condition):
    if not condition:
        raise AssertionError(name)
    tests.append({"test": name, "passed": True})
    print(name + ": PASS")


def blocked(fn):
    try:
        fn()
    except (EvidenceError, FusionError):
        return True
    return False


def fixture(folder, did, text, oid, value, method="RULE", semantic="INSPECTION_DECLARATION", field="encryption_enabled"):
    path = Path(folder) / (did + ".docx")
    doc = Document()
    doc.add_paragraph(text)
    doc.save(path)
    parsed = parser.parse(path, P, did)
    pipeline.validate_document(parsed, folder)
    cand = pipeline.make_candidate(parsed, parsed["blocks"], oid, field, value, semantic)
    if method == "MODEL":
        cand.pop("candidate_id")
        cand["extraction_method"] = "M3_SEMANTIC_V1"
    return ({"parsed": parsed, "rule_candidates": [cand] if method == "RULE" else [],
             "model_candidates": [cand] if method == "MODEL" else []},
            {"filename": path.name, "data": path.read_bytes()})


def pack(*items):
    return [item[0] for item in items], {item[0]["parsed"]["document_id"]: item[1] for item in items}


def build(data, batch=BATCH, objects=OBJECTS):
    return build_review(P, *data, objects, batch)


def apply(data, decisions, batch=BATCH, objects=OBJECTS):
    return apply_review(P, *data, objects, batch, decisions)


def decision(view, queue, action, cid=None, reason="模拟审核：核查完整原文及对象归属。"):
    group = view["queues"][queue][0]
    if cid is None and action in ("APPROVE", "RESOLVE"):
        cid = group["proposals"][0]["candidate"]["candidate_id"]
    return {"project_id": P, "snapshot_id": view["snapshot_id"], "group_id": group["group_id"],
            "reviewer_id": REVIEWER, "decision": action, "reason": reason,
            "confirmed": True, "candidate_id": cid}


with TemporaryDirectory() as temp:
    yes = fixture(temp, "D1", "经现场核查，DB-01目前已启用存储加密功能。", "DB-01", True)
    no = fixture(temp, "D2", "经现场核查，DB-01目前未启用存储加密功能。", "DB-01", False)
    model_no = fixture(temp, "D3", "DB-01目前已启用存储加密功能。", "DB-01", False, "MODEL")
    plan = fixture(temp, "D4", "DB-02计划启用存储加密，目前状态尚未核实。", "DB-02", True, "MODEL")
    design = fixture(temp, "D5", "DB-03拟启用存储加密。", "DB-03", True, semantic="DESIGN_REQUIREMENT")
    absent = fixture(temp, "D6", "DB-010已启用存储加密。", "DB-01", True, "MODEL")
    outsider = fixture(temp, "D7", "DB-99已启用存储加密。", "DB-99", True, "MODEL")
    same = fixture(temp, "D8", "DB-01当前已启用存储加密功能。", "DB-01", True)
    one = pack(yes)
    view = build(one)
    cid = yes[0]["rule_candidates"][0]["candidate_id"]
    check("T01 Legacy candidate ID preserved", view["queues"]["ordinary_review"][0]["proposals"][0]["candidate"]["candidate_id"] == cid)
    check("T02 No decision means no verified fact", not apply(one, [])["verified_facts"])
    approve = decision(view, "ordinary_review", "APPROVE")
    out = apply(one, [approve])
    check("T03 Legacy E01 conversion", len(out["verified_facts"]) == 1 and out["verified_facts"][0]["evidence_id"] == "EV-" + cid and out["verified_facts"][0]["value"] is True and out["verified_facts"][0]["evidence_type"] == "E01" and out["verified_facts"][0]["verified"] is True)
    check("T04 Source trace preserved", yes[0]["parsed"]["sha256"] in out["verified_facts"][0]["source_ref"] and "Paragraph:" in out["verified_facts"][0]["source_ref"])
    data = pack(plan)
    v = build(data)
    check("T05 Semantically wrong but valid model candidate pending", len(v["queues"]["priority_review"]) == 1 and not apply(data, [])["verified_facts"])
    reject = decision(v, "priority_review", "REJECT", reason="计划不是实施证据；当前状态未知。")
    out = apply(data, [reject])
    check("T06 Explicit rejection recorded and not materialized", not out["verified_facts"] and out["review_records"][0]["decision"] == "REJECT" and set(out["review_records"][0]["candidate_dispositions"].values()) == {"REJECTED"})
    # Approval path is tested using a semantically valid model candidate, not the wrong plan.
    valid_model = fixture(temp, "D9", "DB-02的数据文件未经加密直接落盘。", "DB-02", False, "MODEL")
    data = pack(valid_model)
    v = build(data)
    out = apply(data, [decision(v, "priority_review", "APPROVE")])
    check("T07 Model-only candidate needs and accepts explicit review", len(out["verified_facts"]) == 1 and out["verified_facts"][0]["value"] is False)
    data = pack(yes, no)
    v = build(data)
    check("T08 Cross-file conflict blocks normal approval", blocked(lambda: apply(data, [decision(v, "evidence_conflicts", "APPROVE")])))
    check("T09 Unresolved conflict has no verified fact", not apply(data, [])["verified_facts"])
    out = apply(data, [decision(v, "evidence_conflicts", "RESOLVE", cid, "模拟复核选择D1；D2不作为当前状态依据。")])
    check("T10 Explicit resolution retains both proposals", len(out["verified_facts"]) == 1 and out["verified_facts"][0]["value"] is True and len(out["review_records"][0]["candidate_dispositions"]) == 2)
    data = pack(yes, model_no)
    v = build(data)
    check("T11 Model cannot overwrite rule", len(v["queues"]["model_disagreements"]) == 1 and v["queues"]["model_disagreements"][0]["rule_values"] == [True] and not apply(data, [])["verified_facts"])
    out = apply(data, [decision(v, "model_disagreements", "RESOLVE", cid, "原文支持规则状态；模型解释错误。")])
    check("T12 Rule recoverable after explicit disagreement review", len(out["verified_facts"]) == 1 and out["verified_facts"][0]["value"] is True)
    check("T13 Old approval invalid after upload generation changes", blocked(lambda: apply(one, [approve], batch=2)))
    check("T14 Old approval invalid after inventory changes", blocked(lambda: apply(one, [approve], objects=OBJECTS[:3])))
    check("T15 Old approval invalid when candidate set changes", blocked(lambda: apply(pack(yes, same), [approve])))
    bad = deepcopy(one)
    bad[1]["D1"]["data"] += b"changed"
    check("T16 Raw file modification rejected", blocked(lambda: build(bad)))
    bad = deepcopy(pack(plan))
    bad[0][0]["model_candidates"][0]["source_blocks"][0]["content"] = "forged"
    check("T17 Forged source content rejected", blocked(lambda: build(bad)))
    bad = deepcopy(pack(plan))
    bad[0][0]["model_candidates"][0]["source_blocks"][0]["block_id"] = "MISSING"
    check("T18 Missing source reference rejected", blocked(lambda: build(bad)))
    check("T19 Exact object reference mismatch rejected", blocked(lambda: build(pack(absent))))
    check("T20 Inventory outsider rejected", blocked(lambda: build(pack(outsider))))
    bad = deepcopy(pack(plan))
    bad[0][0]["model_candidates"][0]["project_id"] = "OTHER"
    check("T21 Cross-project candidate rejected", blocked(lambda: build(bad)))
    bad = deepcopy(pack(plan))
    bad[0][0]["model_candidates"][0]["verified"] = True
    check("T22 Pre-verified model candidate rejected", blocked(lambda: build(bad)))
    bad = deepcopy(one)
    bad[0][0]["rule_candidates"][0]["value"] = False
    check("T23 Tampered legacy candidate ID rejected", blocked(lambda: build(bad)))
    bad_decision = dict(approve, candidate_id="NONEXISTENT")
    check("T24 Fabricated selection rejected", blocked(lambda: apply(one, [bad_decision])))
    check("T25 Duplicate group decision rejected", blocked(lambda: apply(one, [approve, approve])))
    check("T26 Explicit reason required", blocked(lambda: apply(one, [dict(approve, reason=" ")])))
    check("T27 Explicit confirmation required", blocked(lambda: apply(one, [dict(approve, confirmed=False)])))
    check("T28 Non-E01 design remains excluded", len(build(pack(design))["excluded_observations"]) == 1 and not apply(pack(design), [])["verified_facts"])
    check("T29 Pending cannot select fact", blocked(lambda: apply(one, [dict(approve, decision="PENDING")])))
    check("T30 Repeatable snapshot and order invariance", build(pack(yes, same))["snapshot_id"] == build(pack(same, yes))["snapshot_id"])
    # A missing candidate cannot become a false fact by default.
    empty_doc = deepcopy(plan)
    empty_doc[0]["model_candidates"] = []
    check("T31 Missing extraction creates no evidence", not apply(pack(empty_doc), [])["verified_facts"])
    check("T32 Wrong reviewer rejected", blocked(lambda: apply(one, [dict(approve, reviewer_id="OTHER")])))
    check("T33 Approval from other project rejected", blocked(lambda: apply(one, [dict(approve, project_id="OTHER")])))
    # Retain the actual wrong-plan rejection as a regression record.
    data = pack(plan)
    v = build(data)
    rejected = apply(data, [decision(v, "priority_review", "REJECT", reason="计划不是实施证据。")])

report = {"experiment": "P12-01B", "test_type": "real_docx_parse_synthetic_candidates",
          "tests": tests, "passed_tests": len(tests), "total_tests": 33,
          "wrong_plan_review": rejected, "automatic_approval": False, "production_enabled": False,
          "status": "PASS" if len(tests) == 33 else "FAIL"}
path = Path("results/p12_01b_safe_review_test.json")
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
print("\nTests:", len(tests), "/ 33")
print("Automatic approval: NO")
print("Results saved:", path)
print("P12-01B Safe review:", report["status"])
