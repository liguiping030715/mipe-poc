
from collections import defaultdict

from src.evidence_fusion import (
    FusionError,
    validate_candidate
)


def fuse_project_evidence(
    project_id,
    documents,
    allowed_objects
):
    """
    documents:
    [
        {
            "parsed": parsed_document,
            "rule_candidates": [...],
            "model_candidates": [...]
        }
    ]

    本模块只生成审核队列，
    不执行审批及符合性判定。
    """

    allowed_objects = set(allowed_objects)

    if not allowed_objects:
        raise FusionError("Empty object inventory")

    groups = defaultdict(list)

    seen_documents = set()

    result = {
        "ordinary_review": [],
        "priority_review": [],
        "evidence_conflicts": [],
        "model_disagreements": []
    }

    # ==================================
    # 1. 汇总项目内所有文件的候选事实
    # ==================================

    for document in documents:

        parsed = document["parsed"]

        if parsed["project_id"] != project_id:

            raise FusionError(
                "Cross-project document rejected"
            )

        document_id = parsed["document_id"]

        if document_id in seen_documents:

            raise FusionError(
                "Duplicate document ID"
            )

        seen_documents.add(document_id)

        for method, candidates in [

            (
                "RULE",
                document["rule_candidates"]
            ),

            (
                "MODEL",
                document["model_candidates"]
            )

        ]:

            for candidate in candidates:

                validate_candidate(
                    candidate,
                    parsed
                )

                object_id = candidate["object_id"]

                if object_id not in allowed_objects:

                    raise FusionError(
                        "Object outside inventory: "
                        + object_id
                    )

                key = (
                    project_id,
                    object_id,
                    candidate["field"]
                )

                groups[key].append({

                    "method": method,

                    "candidate": candidate
                })

    # ==================================
    # 2. 分别统计规则与模型的状态
    # ==================================

    for key in sorted(groups):

        proposals = groups[key]

        rule_values = {

            item["candidate"]["value"]

            for item in proposals

            if item["method"] == "RULE"
        }

        model_values = {

            item["candidate"]["value"]

            for item in proposals

            if item["method"] == "MODEL"
        }

        all_values = (
            rule_values | model_values
        )

        record = {

            "project_id": key[0],

            "object_id": key[1],

            "field": key[2],

            "rule_values": sorted(
                rule_values
            ),

            "model_values": sorted(
                model_values
            ),

            "proposals": proposals,

            "verified": False,

            "value": None,

            "requires_resolution": False
        }

        # ==============================
        # 3. 规则证据存在相反状态
        # ==============================

        if len(rule_values) > 1:

            record["status"] = (
                "EVIDENCE_CONFLICT"
            )

            record[
                "requires_resolution"
            ] = True

            result[
                "evidence_conflicts"
            ].append(record)

            continue

        # ==============================
        # 4. 模型与规则分歧
        # 或不同模型候选之间存在分歧
        # ==============================

        if len(all_values) > 1:

            record["status"] = (
                "MODEL_DISAGREEMENT"
            )

            record[
                "requires_resolution"
            ] = True

            result[
                "model_disagreements"
            ].append(record)

            continue

        # ==============================
        # 5. 无已发现冲突的候选
        # ==============================

        record["value"] = next(
            iter(all_values)
        )

        if rule_values:

            record["status"] = (
                "ORDINARY_REVIEW"
            )

            result[
                "ordinary_review"
            ].append(record)

        else:

            record["status"] = (
                "PRIORITY_REVIEW"
            )

            result[
                "priority_review"
            ].append(record)

    return result
