
from collections import defaultdict


class FusionError(ValueError):
    pass


def validate_candidate(candidate, parsed):

    required = {
        "project_id",
        "document_id",
        "filename",
        "file_sha256",
        "object_id",
        "field",
        "value",
        "semantic_type",
        "source_blocks",
        "verified"
    }

    if not required.issubset(candidate):

        raise FusionError(
            "Missing candidate fields"
        )

    # 1. 证据归属及文件身份

    expected = {
        "project_id": parsed["project_id"],
        "document_id": parsed["document_id"],
        "filename": parsed["filename"],
        "file_sha256": parsed["sha256"]
    }

    for field, value in expected.items():

        if candidate[field] != value:

            raise FusionError(
                f"Evidence identity mismatch: {field}"
            )

    # 2. 当前实验只处理存储加密状态

    if candidate["field"] != "encryption_enabled":

        raise FusionError(
            "Unsupported fact field"
        )

    if type(candidate["value"]) is not bool:

        raise FusionError(
            "Invalid boolean state"
        )

    if candidate["semantic_type"] not in {
        "CONFIG_DECLARATION",
        "INSPECTION_DECLARATION",
        "SCREENSHOT_DECLARATION"
    }:

        raise FusionError(
            "Unsupported semantic type"
        )

    # 3. 禁止自动审批

    if candidate["verified"] is not False:

        raise FusionError(
            "Candidate must remain unverified"
        )

    # 4. 来源块必须真实存在

    block_map = {
        block["block_id"]: block
        for block in parsed["blocks"]
    }

    if len(block_map) != len(parsed["blocks"]):

        raise FusionError(
            "Duplicate parsed block ID"
        )

    refs = candidate["source_blocks"]

    if not isinstance(refs, list) or not refs:

        raise FusionError(
            "Missing source blocks"
        )

    seen_refs = set()

    for ref in refs:

        block_id = ref["block_id"]

        if block_id in seen_refs:

            raise FusionError(
                "Duplicate source block"
            )

        seen_refs.add(block_id)

        original = block_map.get(block_id)

        if original is None:

            raise FusionError(
                "Unknown source block"
            )

        if (
            original["location"] != ref["location"]
            or original["content"] != ref["content"]
        ):

            raise FusionError(
                "Source content mismatch"
            )

    return True


def fact_key(candidate):

    return (
        candidate["project_id"],
        candidate["object_id"],
        candidate["field"]
    )


def fuse_candidates(
    parsed,
    rule_candidates,
    model_candidates
):

    groups = defaultdict(list)

    # ======================================
    # 1. 保留原始候选及其抽取方式
    # ======================================

    for method, candidates in [
        ("RULE", rule_candidates),
        ("MODEL", model_candidates)
    ]:

        for candidate in candidates:

            validate_candidate(
                candidate,
                parsed
            )

            groups[
                fact_key(candidate)
            ].append({
                "method": method,
                "candidate": candidate
            })

    result = {
        "ordinary_review": [],
        "priority_review": [],
        "conflicts": []
    }

    # ======================================
    # 2. 按对象和属性进行融合
    # ======================================

    for key in sorted(groups):

        proposals = groups[key]

        values = {
            item["candidate"]["value"]
            for item in proposals
        }

        methods = sorted({
            item["method"]
            for item in proposals
        })

        record = {
            "project_id": key[0],
            "object_id": key[1],
            "field": key[2],
            "verified": False,
            "supporting_methods": methods,
            "proposals": proposals
        }

        # ==================================
        # 3. 冲突优先处理
        # ==================================

        if len(values) > 1:

            record["status"] = "CONFLICT"

            record["value"] = None

            record["observed_values"] = sorted(
                values
            )

            result["conflicts"].append(
                record
            )

            continue

        # ==================================
        # 4. 无冲突时按来源分级
        # ==================================

        record["value"] = next(
            iter(values)
        )

        if "RULE" in methods:

            record["status"] = (
                "ORDINARY_REVIEW"
            )

            result["ordinary_review"].append(
                record
            )

        else:

            record["status"] = (
                "PRIORITY_REVIEW"
            )

            result["priority_review"].append(
                record
            )

    return result
