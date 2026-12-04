
from collections import Counter


# 当前只启用已经具体定义的模拟规则。
# 其他五个检索知识单元的占位规则禁止执行。
RULE_BINDINGS = {
    ("MIPE-DEMO-001", "0.1.0"): {
        "requires_confidentiality": "SCOPE",
        "encryption_enabled": "E01",
        "algorithm_usage_verified": "E02",
        "key_management_verified": "E03"
    }
}

STATUS_NAMES = {
    "PASS": "符合",
    "FAIL": "不符合",
    "PARTIAL": "部分符合",
    "UNKNOWN": "证据不足",
    "NA": "不适用",
    "REVIEW": "待人工核查"
}


class UnsupportedRuleError(ValueError):
    pass


class RuleEngine:

    def __init__(self, knowledge):

        self.knowledge = knowledge

        key = (
            knowledge["knowledge_id"],
            knowledge["version"]
        )

        if key not in RULE_BINDINGS:
            raise UnsupportedRuleError(
                "Rule is not executable in this PoC"
            )

        provenance = knowledge["provenance"]

        if (
            provenance["source_type"] != "synthetic_demo"
            or provenance["production_enabled"]
        ):
            raise ValueError("Demo mode only")

        self.bindings = RULE_BINDINGS[key]

        rule = knowledge["decision_rule"]

        self.applicability = knowledge["applicability"]
        self.conditions = rule["conditions"]
        self.object_logic = rule["object_logic"]

        if self.object_logic not in ("all", "any"):
            raise ValueError("Unsupported object logic")

        if rule["aggregation_logic"] != "object_status_count":
            raise ValueError("Unsupported aggregation logic")

        if rule["partial_criteria"] != (
            "pass_count_gt_0_and_fail_count_gt_0"
        ):
            raise ValueError("Unsupported partial criteria")

        if rule["unknown_policy"] != "require_review":
            raise ValueError("Unsupported unknown policy")

        for condition in [
            self.applicability,
            *self.conditions
        ]:

            if condition["field"] not in self.bindings:
                raise UnsupportedRuleError(
                    "Missing evidence binding"
                )

            if condition["operator"] not in ("eq", "neq"):
                raise UnsupportedRuleError(
                    "Unsupported operator"
                )

    # ==================================================
    # 1. 获取已核查且归属正确的事实
    # ==================================================

    def resolve_fact(
        self,
        project_id,
        object_id,
        condition,
        evidence
    ):

        field = condition["field"]
        expected_type = type(condition["value"])

        evidence_type = self.bindings[field]

        candidates = [
            item for item in evidence
            if item.get("project_id") == project_id
            and item.get("object_id") == object_id
            and item.get("field") == field
            and item.get("evidence_type") == evidence_type
            and item.get("verified") is True
            and isinstance(item.get("source_ref"), str)
            and item["source_ref"].strip()
        ]

        if not candidates:
            return {
                "state": "UNKNOWN",
                "reason": "Missing verified evidence",
                "evidence_ids": []
            }

        ids = [
            item["evidence_id"]
            for item in candidates
        ]

        # 严格类型检查，避免 True == 1 等隐式比较
        if any(
            type(item.get("value")) is not expected_type
            for item in candidates
        ):
            return {
                "state": "UNKNOWN",
                "reason": "Invalid fact type",
                "evidence_ids": ids
            }

        value = candidates[0]["value"]

        # 多个证据产生相互矛盾的事实
        if any(
            item["value"] != value
            for item in candidates[1:]
        ):
            return {
                "state": "UNKNOWN",
                "reason": "Conflicting evidence",
                "evidence_ids": ids
            }

        return {
            "state": "KNOWN",
            "value": value,
            "evidence_ids": ids
        }

    # ==================================================
    # 2. 执行确定性条件
    # ==================================================

    def evaluate_condition(
        self,
        project_id,
        object_id,
        condition,
        evidence
    ):

        fact = self.resolve_fact(
            project_id,
            object_id,
            condition,
            evidence
        )

        result = {
            "field": condition["field"],
            "operator": condition["operator"],
            "expected": condition["value"],
            "evidence_ids": fact["evidence_ids"]
        }

        if fact["state"] == "UNKNOWN":

            result["status"] = "UNKNOWN"
            result["reason"] = fact["reason"]

            return result

        actual = fact["value"]
        expected = condition["value"]

        if condition["operator"] == "eq":
            satisfied = actual == expected

        elif condition["operator"] == "neq":
            satisfied = actual != expected

        else:
            raise UnsupportedRuleError(
                "Unsupported operator"
            )

        result["actual"] = actual

        result["status"] = (
            "PASS" if satisfied else "FAIL"
        )

        return result

    # ==================================================
    # 3. 单个对象判定
    # ==================================================

    def evaluate_object(
        self,
        project_id,
        object_id,
        evidence
    ):

        applicability = self.evaluate_condition(
            project_id,
            object_id,
            self.applicability,
            evidence
        )

        result = {
            "object_id": object_id,
            "applicability": applicability,
            "conditions": [],
            "confirmed_defects": [],
            "review_required": False
        }

        if applicability["status"] == "UNKNOWN":

            result["status"] = "UNKNOWN"
            result["review_required"] = True

            return result

        if applicability["status"] == "FAIL":

            result["status"] = "NA"

            return result

        checks = [
            self.evaluate_condition(
                project_id,
                object_id,
                condition,
                evidence
            )
            for condition in self.conditions
        ]

        result["conditions"] = checks

        states = [
            check["status"]
            for check in checks
        ]

        has_unknown = "UNKNOWN" in states

        result["review_required"] = has_unknown

        # AND：任意必要条件失败即确认失败
        if self.object_logic == "all":

            if "FAIL" in states:
                status = "FAIL"

            elif has_unknown:
                status = "UNKNOWN"

            else:
                status = "PASS"

        # OR：任意充分条件成立即可满足
        else:

            if "PASS" in states:
                status = "PASS"

            elif has_unknown:
                status = "UNKNOWN"

            else:
                status = "FAIL"

        result["status"] = status

        # 保留已确认缺陷，不因证据不足而删除
        if status == "FAIL":

            for check in checks:

                if check["status"] == "FAIL":

                    result["confirmed_defects"].append({
                        "object_id": object_id,
                        "field": check["field"],
                        "expected": check["expected"],
                        "actual": check["actual"],
                        "evidence_ids": check["evidence_ids"]
                    })

        return result

    # ==================================================
    # 4. 项目级聚合
    # ==================================================

    def evaluate(
        self,
        project_id,
        object_ids,
        evidence,
        inventory_complete
    ):

        if not isinstance(project_id, str):
            raise ValueError("Invalid project ID")

        if not project_id.strip():
            raise ValueError("Empty project ID")

        if type(inventory_complete) is not bool:
            raise ValueError("Invalid inventory state")

        if any(
            not isinstance(obj, str) or not obj.strip()
            for obj in object_ids
        ):
            raise ValueError("Invalid object ID")

        if len(object_ids) != len(set(object_ids)):
            raise ValueError("Duplicate object IDs")

        # 不允许其他项目的证据参与判定
        local_evidence = [
            item for item in evidence
            if item.get("project_id") == project_id
        ]

        evidence_ids = [
            item["evidence_id"]
            for item in local_evidence
        ]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("Duplicate evidence IDs")

        objects = [
            self.evaluate_object(
                project_id,
                object_id,
                local_evidence
            )
            for object_id in object_ids
        ]

        counts = Counter(
            item["status"]
            for item in objects
        )

        defects = [
            defect
            for item in objects
            for defect in item["confirmed_defects"]
        ]

        pending = [
            item["object_id"]
            for item in objects
            if item["review_required"]
        ]

        # 指标级聚合
        if not inventory_complete or not objects:

            status = "REVIEW"

        elif pending or counts["UNKNOWN"]:

            status = "UNKNOWN"

        elif counts["PASS"] + counts["FAIL"] == 0:

            status = "NA"

        elif counts["FAIL"] == 0:

            status = "PASS"

        elif counts["PASS"] == 0:

            status = "FAIL"

        else:

            status = "PARTIAL"

        return {
            "project_id": project_id,
            "knowledge_id": self.knowledge[
                "knowledge_id"
            ],
            "knowledge_version": self.knowledge[
                "version"
            ],
            "mode": "synthetic_demo_only",
            "production_enabled": False,
            "inventory_complete": inventory_complete,
            "status": status,
            "status_name": STATUS_NAMES[status],
            "counts": {
                key: counts[key]
                for key in [
                    "PASS", "FAIL", "UNKNOWN", "NA"
                ]
            },
            "confirmed_defects": defects,
            "pending_objects": pending,
            "objects": objects
        }
