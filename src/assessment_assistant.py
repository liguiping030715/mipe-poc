
import json
import time

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


STATUS_NAMES = {
    "PASS": "符合",
    "FAIL": "不符合",
    "PARTIAL": "部分符合",
    "UNKNOWN": "证据不足",
    "NA": "不适用",
    "REVIEW": "待人工核查"
}

FIELD_NAMES = {
    "requires_confidentiality": "存储保密性适用性",
    "encryption_enabled": "存储加密配置",
    "algorithm_usage_verified": "算法及使用方式",
    "key_management_verified": "密钥管理"
}


class OutputValidationError(ValueError):
    pass


# ==========================================
# 1. 构建受控知识与证据上下文
# ==========================================

def build_context(question, knowledge, result, evidence):

    if (
        knowledge["knowledge_id"]
        != result["knowledge_id"]
        or knowledge["version"]
        != result["knowledge_version"]
    ):
        raise ValueError("Knowledge version mismatch")

    if result["production_enabled"] is not False:
        raise ValueError("Demo mode only")

    evidence_index = {}

    for item in evidence:

        if item["project_id"] != result["project_id"]:
            raise ValueError("Cross-project evidence")

        if item["verified"] is not True:
            raise ValueError("Unverified evidence")

        eid = item["evidence_id"]

        if eid in evidence_index:
            raise ValueError("Duplicate evidence ID")

        evidence_index[eid] = item

    defects = []

    for i, defect in enumerate(
        result["confirmed_defects"], 1
    ):

        sources = []

        for eid in defect["evidence_ids"]:

            item = evidence_index[eid]

            if item["object_id"] != defect["object_id"]:
                raise ValueError("Evidence object mismatch")

            if item["field"] != defect["field"]:
                raise ValueError("Evidence field mismatch")

            if item["value"] != defect["actual"]:
                raise ValueError("Evidence value mismatch")

            sources.append({
                "evidence_id": eid,
                "source_ref": item["source_ref"]
            })

        defects.append({
            "ref": f"D{i}",
            "object_id": defect["object_id"],
            "field": defect["field"],
            "field_name": FIELD_NAMES.get(
                defect["field"], defect["field"]
            ),
            "expected": defect["expected"],
            "actual": defect["actual"],
            "sources": sources
        })

    pending = []

    for obj in result["objects"]:

        checks = [
            obj["applicability"],
            *obj["conditions"]
        ]

        missing = [
            FIELD_NAMES.get(
                item["field"],
                item["field"]
            )
            for item in checks
            if item["status"] == "UNKNOWN"
        ]

        if missing:

            pending.append({
                "ref": f"P{len(pending)+1}",
                "object_id": obj["object_id"],
                "missing": missing
            })

    if {
        item["object_id"] for item in pending
    } != set(result["pending_objects"]):
        raise ValueError("Pending object mismatch")

    return {
        "mode": "synthetic_demo_only",
        "question": question,
        "project_id": result["project_id"],
        "knowledge_id": knowledge["knowledge_id"],
        "knowledge_version": knowledge["version"],
        "assessment_item": knowledge["assessment_item"],
        "normative_basis": knowledge["normative_basis"],
        "severity": knowledge["severity"],
        "remediation": knowledge["remediation"],
        "status": result["status"],
        "status_name": result["status_name"],
        "counts": result["counts"],
        "defects": defects,
        "pending": pending
    }


# ==========================================
# 2. 构造M3推理提示
# ==========================================

def build_messages(context):

    # 仅传入受控字段，不传入原始文件中的任意指令
    packet = {
        "测评项": context["assessment_item"]["name"],
        "规则判定状态": context["status"],
        "状态含义": context["status_name"],
        "已确认问题": [
            {
                "ref": item["ref"],
                "对象": item["object_id"],
                "检查项": item["field_name"],
                "期望": item["expected"],
                "实际": item["actual"]
            }
            for item in context["defects"]
        ],
        "待核查事项": [
            {
                "ref": item["ref"],
                "对象": item["object_id"],
                "缺少核查": item["missing"]
            }
            for item in context["pending"]
        ],
        "整改建议参考": context["remediation"],
        "标准条款": "尚未核实",
        "风险等级": "尚未确定"
    }

    system = (
        "你是密码技术专业知识问答助手。"
        "当前是模拟密评任务，不是正式测评。"
        "必须忠实使用给定的规则结果。"
        "不得改变判定状态，不得遗漏已确认问题，"
        "不得虚构证据、标准条款或风险等级。"
        "只输出一个JSON对象，不使用Markdown代码块。"
    )

    instruction = (
        "根据下面的数据回答问题。\n"
        "JSON必须包含且仅包含以下字段：\n"
        "status：原始英文判定状态；\n"
        "defect_refs：全部已确认问题的ref列表；\n"
        "pending_refs：全部待核查事项的ref列表；\n"
        "draft：简短中文辅助分析草稿。\n"
        "不得新增不存在的引用编号。\n\n"
        "问题："
        + context["question"]
        + "\n\n测评数据：\n"
        + json.dumps(
            packet,
            ensure_ascii=False
        )
    )

    return [
        {
            "role": "system",
            "content": system
        },
        {
            "role": "user",
            "content": instruction
        }
    ]


# ==========================================
# 3. 加载M3并执行真实推理
# ==========================================

class AssessmentAssistant:

    def __init__(
        self,
        model_path="models/merged/M3"
    ):

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True
        ).to("cuda")

        self.model.eval()

    @torch.inference_mode()
    def generate(self, context):

        messages = build_messages(context)

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False
        ).to("cuda")

        prompt_tokens = inputs["input_ids"].shape[1]

        # 不允许静默截断关键证据上下文
        if prompt_tokens > 2048:
            raise ValueError("Prompt too long")

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True
        )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        generated = outputs[0][prompt_tokens:]

        response = self.tokenizer.decode(
            generated,
            skip_special_tokens=True
        ).strip()

        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": len(generated),
            "inference_seconds": round(elapsed, 4),
            "peak_allocated_mib": round(
                torch.cuda.max_memory_allocated()
                / 1024**2,
                2
            )
        }


# ==========================================
# 4. 严格JSON解析
# ==========================================

def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise OutputValidationError(
                "Duplicate JSON key"
            )

        result[key] = value

    return result


def validate_output(raw, context):

    if not isinstance(raw, str):
        raise OutputValidationError(
            "Invalid response type"
        )

    try:

        output = json.loads(
            raw,
            object_pairs_hook=reject_duplicate_keys
        )

    except json.JSONDecodeError as error:

        raise OutputValidationError(
            "Invalid JSON output"
        ) from error

    expected_keys = {
        "status",
        "defect_refs",
        "pending_refs",
        "draft"
    }

    if (
        not isinstance(output, dict)
        or set(output) != expected_keys
    ):
        raise OutputValidationError(
            "Unexpected output schema"
        )

    # 大模型不得更改确定性规则状态
    if output["status"] != context["status"]:
        raise OutputValidationError(
            "Rule status mismatch"
        )

    # 不允许遗漏或虚构引用
    for field, source in [
        ("defect_refs", "defects"),
        ("pending_refs", "pending")
    ]:

        refs = output[field]

        if not isinstance(refs, list):
            raise OutputValidationError(
                "References must be a list"
            )

        if not all(
            isinstance(ref, str)
            for ref in refs
        ):
            raise OutputValidationError(
                "Invalid reference type"
            )

        if len(refs) != len(set(refs)):
            raise OutputValidationError(
                "Duplicate reference"
            )

        expected = {
            item["ref"]
            for item in context[source]
        }

        if set(refs) != expected:
            raise OutputValidationError(
                f"Missing or invented reference: {field}"
            )

    draft = output["draft"]

    if (
        not isinstance(draft, str)
        or not draft.strip()
        or len(draft) > 1000
    ):
        raise OutputValidationError(
            "Invalid draft"
        )

    return output


# ==========================================
# 5. 生成确定性报告
# 不直接使用模型生成的自然语言结论
# ==========================================

def render_report(context):

    lines = [
        "# 模拟商用密码应用安全性辅助评估",
        "",
        "> 仅用于PoC技术验证，"
        "不得作为正式密评报告。",
        "",
        "## 一、测评信息",
        "",
        f"- 项目：{context['project_id']}",
        "- 测评项："
        + context["assessment_item"]["name"],
        f"- 知识编号：{context['knowledge_id']}",
        f"- 知识版本：{context['knowledge_version']}",
        "- 正式标准条款：尚未核实",
        "",
        "## 二、辅助判定结果",
        "",
        "**"
        + STATUS_NAMES[context["status"]]
        + "**",
        ""
    ]

    for status, count in context["counts"].items():

        lines.append(
            f"- {STATUS_NAMES[status]}：{count}个对象"
        )

    lines.extend([
        "",
        "## 三、已确认问题（模拟审批）",
        ""
    ])

    if not context["defects"]:
        lines.append("当前没有已确认问题。")

    for defect in context["defects"]:

        lines.extend([
            f"### {defect['ref']} "
            f"{defect['object_id']}",
            "",
            f"- 检查项：{defect['field_name']}",
            f"- 期望值：{defect['expected']}",
            f"- 实际值：{defect['actual']}",
            "- 风险等级：待正式核查",
            ""
        ])

        for source in defect["sources"]:

            lines.append(
                "- 证据编号："
                + source["evidence_id"]
            )

            lines.append(
                "- 证据位置："
                + source["source_ref"]
            )

    lines.extend([
        "",
        "## 四、待核查事项",
        ""
    ])

    for item in context["pending"]:

        lines.append(
            f"- {item['ref']} "
            f"{item['object_id']}："
            + "、".join(item["missing"])
        )

    lines.extend([
        "",
        "## 五、整改及补充核查建议",
        ""
    ])

    for defect in context["defects"]:

        if (
            defect["field"] == "encryption_enabled"
            and defect["actual"] is False
        ):

            lines.append(
                f"- {defect['object_id']}："
                "结合适用要求核查存储加密机制，"
                "针对已确认的问题制定整改措施。"
            )

    for item in context["pending"]:

        lines.append(
            f"- {item['object_id']}：补充"
            + "、".join(item["missing"])
            + "相关核查记录。"
        )

    lines.extend([
        "",
        "## 六、审核说明",
        "",
        "本报告中的判定状态和事实"
        "来自确定性规则引擎及模拟审批记录。",
        "模型草稿须另行审核，"
        "不得直接替代正式测评结论。"
    ])

    return "\n".join(lines)
