"""P12-01B: server-side review gate for the synthetic E01 PoC.

Inputs must come from the trusted application parser/extractors, not a browser
JSON endpoint. Hashes bind snapshots; they are not authentication/signatures.
"""
import hashlib
import re
from copy import deepcopy

from src.evidence_pipeline import EvidencePipeline, EvidenceError, content_hash
from src.evidence_fusion import validate_candidate
from src.project_evidence_fusion import fuse_project_evidence

ALLOWED_TYPES = {
    "CONFIG_DECLARATION", "INSPECTION_DECLARATION", "SCREENSHOT_DECLARATION"
}
QUEUES = ("ordinary_review", "priority_review", "evidence_conflicts", "model_disagreements")
CONFLICTS = {"evidence_conflicts", "model_disagreements"}
REVIEWER = "DEMO-REVIEWER"


class ReviewError(EvidenceError):
    pass


def require(condition, message):
    if not condition:
        raise ReviewError(message)


def _candidate(pipeline, parsed, candidate, method):
    require(isinstance(candidate, dict), "Invalid candidate")
    body = deepcopy(candidate)
    if "candidate_id" in body:
        cid = body.pop("candidate_id")
        require(cid == content_hash(body), "Candidate integrity mismatch")
    for ck, dk in (("project_id", "project_id"), ("document_id", "document_id"),
                   ("filename", "filename"), ("file_sha256", "sha256")):
        require(body.get(ck) == parsed[dk], "Candidate document identity mismatch: " + ck)
    require(body.get("verified") is False, "Candidate cannot be pre-verified")
    source = body.get("source_blocks")
    require(isinstance(source, list) and bool(source), "Missing source blocks")
    blocks = {b["block_id"]: b for b in parsed["blocks"]}
    seen = set()
    for b in source:
        require(isinstance(b, dict), "Invalid source block")
        bid = b.get("block_id")
        require(isinstance(bid, str) and bid in blocks and bid not in seen,
                "Invalid or duplicate source block")
        seen.add(bid)
        for k in ("location", "content"):
            require(isinstance(b.get(k), str) and bool(b[k].strip()) and b[k] == blocks[bid][k],
                    "Source block mismatch: " + k)
    # Non-E01 legacy observations remain visible but cannot be approved here.
    eligible = body.get("field") == "encryption_enabled" and body.get("semantic_type") in ALLOWED_TYPES
    if not eligible:
        require(method == "RULE", "Unexpected model candidate outside E01 scope")
        body["candidate_id"] = content_hash(body)
        return body, False
    require(type(body.get("value")) is bool, "Expected exact boolean E01 value")
    oid = body.get("object_id")
    require(isinstance(oid, str) and re.fullmatch(r"DB-[0-9]+", oid) is not None,
            "Invalid demo database ID")
    # Exact identifier occurrence, not mere substring (DB-01 != DB-010).
    pattern = r"(?<![A-Za-z0-9_-])" + re.escape(oid) + r"(?![A-Za-z0-9_-])"
    require(any(re.search(pattern, b["content"], re.ASCII | re.IGNORECASE) for b in source),
            "Object absent from cited evidence")
    canonical = pipeline.make_candidate(parsed, source, oid, body["field"], body["value"], body["semantic_type"])
    if "extraction_method" in body:
        require(isinstance(body["extraction_method"], str) and bool(body["extraction_method"].strip()),
                "Invalid extraction method")
        canonical.pop("candidate_id")
        canonical["extraction_method"] = body["extraction_method"]
        canonical["candidate_id"] = content_hash(canonical)
    # Existing validator provides the P11 candidate contract.
    validate_candidate(canonical, parsed)
    return canonical, True


def build_review(project_id, documents, raw_files, allowed_objects, batch_id):
    """documents: list of {parsed, rule_candidates, model_candidates}.
    raw_files: original app mapping document_id -> {filename, data: bytes}.
    A new upload/inventory change must invalidate earlier decisions.
    """
    require(isinstance(project_id, str) and bool(project_id.strip()), "Invalid project ID")
    require(type(batch_id) is int and batch_id >= 0, "Invalid batch ID")
    inventory = sorted(set(allowed_objects))
    require(bool(inventory) and all(isinstance(x, str) and re.fullmatch(r"DB-[0-9]+", x) for x in inventory),
            "Invalid demo inventory")
    require(isinstance(documents, list) and isinstance(raw_files, dict), "Invalid document batch")
    pipeline = EvidencePipeline(project_id)
    normalized, excluded, seen = [], [], set()
    for entry in documents:
        parsed = deepcopy(entry["parsed"])
        did = parsed["document_id"]
        require(isinstance(did, str) and bool(did.strip()) and did not in seen, "Duplicate or invalid document ID")
        seen.add(did)
        require(parsed["project_id"] == project_id and parsed["verified"] is False, "Invalid parsed document identity")
        require(did in raw_files, "Missing original file")
        raw = raw_files[did]
        require(raw["filename"] == parsed["filename"] and isinstance(raw["data"], bytes), "Original file identity mismatch")
        require(hashlib.sha256(raw["data"]).hexdigest() == parsed["sha256"], "Source file fingerprint mismatch")
        require(parsed["block_count"] == len(parsed["blocks"]), "Block count mismatch")
        ids = [b["block_id"] for b in parsed["blocks"]]
        require(len(ids) == len(set(ids)), "Duplicate source block identifiers")
        clean = {"parsed": parsed, "rule_candidates": [], "model_candidates": []}
        for method, key in (("RULE", "rule_candidates"), ("MODEL", "model_candidates")):
            require(isinstance(entry[key], list), "Invalid candidate list")
            require(parsed["parse_status"] != "REVIEW_REQUIRED" or not entry[key], "Unusable parsed document has candidates")
            by_id = {}
            for item in entry[key]:
                cand, eligible = _candidate(pipeline, parsed, item, method)
                if not eligible:
                    excluded.append({"method": method, "candidate": cand, "reason": "OUTSIDE_E01_SCOPE"})
                    continue
                require(cand["object_id"] in inventory, "Object outside inventory")
                by_id[cand["candidate_id"]] = cand
            clean[key] = [by_id[cid] for cid in sorted(by_id)]
        normalized.append(clean)
    require(set(raw_files) == seen, "Unexpected raw file outside current batch")
    normalized.sort(key=lambda e: e["parsed"]["document_id"])
    excluded.sort(key=content_hash)
    queues = fuse_project_evidence(project_id, normalized, inventory)
    # Bind the full parsed snapshot, both candidate streams, excluded observations,
    # inventory and upload batch. Reordering documents does not change identity.
    snapshot = content_hash({"version": "P12-01B-v1", "project_id": project_id,
                             "batch_id": batch_id, "inventory": inventory,
                             "documents": normalized, "excluded": excluded})
    for queue in QUEUES:
        for group in queues[queue]:
            group["queue"] = queue
            group["group_id"] = content_hash({"snapshot_id": snapshot, "project_id": project_id,
                                               "object_id": group["object_id"], "field": group["field"]})
    return {"snapshot_id": snapshot, "project_id": project_id, "batch_id": batch_id,
            "allowed_objects": inventory, "queues": queues, "excluded_observations": excluded,
            "mode": "synthetic_demo_only", "production_enabled": False}


def apply_review(project_id, documents, raw_files, allowed_objects, batch_id, decisions):
    """Rebuild current snapshot. decisions is the FULL current set of decisions.
    Missing groups stay pending. APPROVE for normal/priority, RESOLVE for conflict,
    REJECT or PENDING for any group. Each non-pending action needs a reason.
    APPROVE/RESOLVE select one existing proposal by candidate_id (never a new value).
    All unselected proposals stay unverified. Rejected/pending never materialize.
    """
    view = build_review(project_id, documents, raw_files, allowed_objects, batch_id)
    groups = {g["group_id"]: g for q in QUEUES for g in view["queues"][q]}
    require(isinstance(decisions, list), "Invalid decisions")
    indexed = {}
    for d in decisions:
        require(isinstance(d, dict), "Invalid decision")
        require(d.get("project_id") == project_id, "Cross-project review decision")
        require(d.get("snapshot_id") == view["snapshot_id"], "STALE approval snapshot")
        require(d.get("reviewer_id") == REVIEWER, "Unsupported demo reviewer")
        gid = d.get("group_id")
        require(isinstance(gid, str) and gid in groups and gid not in indexed, "Unknown or duplicate review group")
        action = d.get("decision")
        require(action in ("APPROVE", "RESOLVE", "REJECT", "PENDING"), "Invalid review decision")
        reason = d.get("reason", "")
        require(isinstance(reason, str) and len(reason) <= 4000, "Invalid review reason")
        require(action == "PENDING" or bool(reason.strip()), "Review reason required")
        indexed[gid] = d
    selected, legacy_approvals, audit = [], [], []
    for gid, group in groups.items():
        d = indexed.get(gid, {})
        action = d.get("decision", "PENDING")
        reason = d.get("reason", "")
        cid = d.get("candidate_id")
        candidates = {p["candidate"]["candidate_id"]: p["candidate"] for p in group["proposals"]}
        if action in ("APPROVE", "RESOLVE"):
            require((action == "RESOLVE") == (group["queue"] in CONFLICTS), "Conflict requires explicit resolution; ordinary group requires approval")
            require(d.get("confirmed") is True, "Explicit review confirmation required")
            require(isinstance(cid, str) and cid in candidates, "Selected candidate not in group")
            selected.append(candidates[cid])
            legacy_approvals.append({"project_id": project_id, "candidate_id": cid,
                                     "reviewer_id": REVIEWER, "decision": "APPROVE", "review_mode": "synthetic_demo"})
        else:
            require(cid is None, "Reject/pending cannot select a candidate")
            if action == "REJECT":
                require(d.get("confirmed") is True, "Explicit review confirmation required")
        audit.append({"snapshot_id": view["snapshot_id"], "group_id": gid, "project_id": project_id,
                      "object_id": group["object_id"], "field": group["field"], "queue": group["queue"],
                      "decision": action, "reason": reason, "reviewer_id": d.get("reviewer_id"),
                      "selected_candidate_id": cid,
                      "candidate_dispositions": {k: ("APPROVED" if k == cid and action in ("APPROVE", "RESOLVE") else
                                                      "REJECTED" if action == "REJECT" else
                                                      "NOT_SELECTED" if action in ("APPROVE", "RESOLVE") else "PENDING")
                                                 for k in candidates}})
    verified = EvidencePipeline(project_id).materialize_verified(selected, legacy_approvals)
    require(len(verified) == len(selected), "Unexpected legacy materialization result")
    return {"snapshot_id": view["snapshot_id"], "verified_facts": verified, "review_records": audit,
            "review_view": view, "automatic_approval": False, "production_enabled": False}
