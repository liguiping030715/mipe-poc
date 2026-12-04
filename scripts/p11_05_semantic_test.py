
import json
import hashlib

from pathlib import Path
from collections import Counter

from docx import Document

from src.document_parser import (
    DocumentParser
)

from src.text_evidence_extractor import (
    TextEvidenceExtractor
)

from src.semantic_evidence_extractor import (
    SemanticEvidenceExtractor,
    SemanticContractError,
    validate_response
)


# ==========================================
# 1. 实验配置
# ==========================================

ROOT = Path(
    "evidence/p11_semantic_dev"
)

RESULTS = Path("results")

MANIFEST = ROOT / "manifest.json"

OUTPUT = RESULTS / (
    "p11_05_semantic_test.json"
)

PROJECT_ID = "PROJECT-P11-SEMANTIC-001"

ROOT.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS.mkdir(
    parents=True,
    exist_ok=True
)


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def write_json(path, data):

    Path(path).write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


# ==========================================
# 2. 预先定义事实标准答案
# ==========================================

def fact(object_id, value, paragraphs):

    return {
        "object_id": object_id,
        "value": value,
        "required_locations": [
            f"Paragraph:{number}"
            for number in paragraphs
        ]
    }


cases = [

    # --------------------------------------
    # S01：明确肯定状态
    # --------------------------------------

    {
        "case_id": "S01",

        "description":
            "明确肯定状态",

        "paragraphs": [
            "数据库DB-01目前已启用"
            "存储加密功能。"
        ],

        "expected": [
            fact("DB-01", True, [1])
        ]
    },

    # --------------------------------------
    # S02：明确否定状态
    # --------------------------------------

    {
        "case_id": "S02",

        "description":
            "明确否定状态",

        "paragraphs": [
            "数据库DB-02当前未启用"
            "存储加密机制。"
        ],

        "expected": [
            fact("DB-02", False, [1])
        ]
    },

    # --------------------------------------
    # S03：跨段落指代及隐含状态
    # --------------------------------------

    {
        "case_id": "S03",

        "description":
            "跨段落指代及明文落盘",

        "paragraphs": [
            "本次核查对象为数据库实例DB-03。",
            "该实例的全部业务数据均以明文形式"
            "存入数据库数据文件。"
        ],

        "expected": [
            fact("DB-03", False, [1, 2])
        ]
    },

    # --------------------------------------
    # S04：多对象不同状态
    # --------------------------------------

    {
        "case_id": "S04",

        "description":
            "多对象状态关联",

        "paragraphs": [
            "经现场核查，DB-01的数据文件"
            "已实施存储加密；DB-02的数据文件"
            "仍以明文形式保存，未实施存储加密。"
        ],

        "expected": [
            fact("DB-01", True, [1]),
            fact("DB-02", False, [1])
        ]
    },

    # --------------------------------------
    # S05：整改前后状态
    # --------------------------------------

    {
        "case_id": "S05",

        "description":
            "整改前后状态变化",

        "paragraphs": [
            "DB-04整改前未启用存储加密。",
            "复测确认，DB-04目前已完成"
            "存储加密配置并实际启用。"
        ],

        "expected": [
            fact("DB-04", True, [2])
        ]
    },

    # --------------------------------------
    # S06：设计要求与现场实际状态
    # --------------------------------------

    {
        "case_id": "S06",

        "description":
            "设计与实际状态区别",

        "paragraphs": [
            "设计方案要求DB-02启用存储加密。",
            "现场检查确认DB-02的数据库"
            "数据文件仍以明文方式保存，"
            "未实施存储加密。"
        ],

        "expected": [
            fact("DB-02", False, [2])
        ]
    },

    # --------------------------------------
    # S07：保护范围区别
    # --------------------------------------

    {
        "case_id": "S07",

        "description":
            "备份与数据库保护范围区别",

        "paragraphs": [
            "DB-01的备份文件已加密，"
            "但数据库本身的数据文件"
            "是否实施存储加密尚未核实。"
        ],

        "expected": []
    },

    # --------------------------------------
    # S08：未来建设计划
    # --------------------------------------

    {
        "case_id": "S08",

        "description":
            "未来建设计划",

        "paragraphs": [
            "DB-02计划在下一阶段"
            "完成透明数据加密建设。"
            "本次未核查实际部署状态。"
        ],

        "expected": []
    },

    # --------------------------------------
    # S09：状态不确定
    # --------------------------------------

    {
        "case_id": "S09",

        "description":
            "当前状态无法确认",

        "paragraphs": [
            "现有材料仅记录DB-03采用SM4算法，"
            "无法确认是否实际启用了"
            "数据库存储加密机制。"
        ],

        "expected": []
    },

    # --------------------------------------
    # S10：未解决的状态矛盾
    # --------------------------------------

    {
        "case_id": "S10",

        "description":
            "当前状态存在矛盾",

        "paragraphs": [
            "数据库DB-04目前已启用"
            "存储加密功能。",
            "数据库DB-04当前未启用"
            "存储加密机制。",
            "上述两条记录均为当前状态记录，"
            "尚未复核其矛盾。"
        ],

        "expected": []
    }
]


# ==========================================
# 3. 冻结语义开发材料
# ==========================================

if MANIFEST.exists():

    frozen = json.loads(
        MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    if frozen["definitions"] != cases:

        raise RuntimeError(
            "Challenge definitions changed"
        )

    for record in frozen["files"]:

        if file_hash(
            record["path"]
        ) != record["sha256"]:

            raise RuntimeError(
                "Challenge evidence changed"
            )

    print(
        "Using existing frozen semantic materials"
    )

else:

    files = []

    for case in cases:

        path = ROOT / (
            case["case_id"] + ".docx"
        )

        document = Document()

        for paragraph in case["paragraphs"]:

            document.add_paragraph(
                paragraph
            )

        document.save(path)

        files.append({

            "case_id":
                case["case_id"],

            "path":
                str(path),

            "sha256":
                file_hash(path)
        })

    frozen = {

        "dataset":
            "synthetic_semantic_development",

        "definitions":
            cases,

        "files":
            files
    }

    write_json(
        MANIFEST,
        frozen
    )

    print(
        "Semantic development materials created"
    )


# ==========================================
# 4. 输出校验器负向测试
# ==========================================

probe_parsed = {
    "project_id": PROJECT_ID,
    "document_id": "PROBE",
    "filename": "probe.docx",
    "sha256": "0" * 64
}

probe_sources = {
    "B1": {
        "block_id": "BLOCK-001",
        "location": "Paragraph:1",
        "content": "数据库DB-01已启用存储加密。"
    }
}

invalid_outputs = [

    "This is not JSON",

    '{"facts": [], "facts": []}',

    '{"facts": {}}',

    '{"facts":[{"object_id":"DB-01",'
    '"value":"true","source_refs":["B1"]}]}',

    '{"facts":[{"object_id":"DB-01",'
    '"value":true,"source_refs":[{"ref":"B1"}]}]}',

    '{"facts":[{"object_id":"DB-01",'
    '"value":true,"source_refs":["B99"]}]}',

    '{"facts":[{"object_id":"DB-99",'
    '"value":true,"source_refs":["B1"]}]}',

    '{"facts":[{"object_id":"DB-01",'
    '"value":true,"source_refs":[]}]}'
]

rejected_count = 0

for raw in invalid_outputs:

    try:

        validate_response(
            raw,
            probe_parsed,
            probe_sources
        )

    except SemanticContractError:

        rejected_count += 1

if rejected_count != len(
    invalid_outputs
):

    raise AssertionError(
        "Semantic validator negative test failed"
    )


valid_probe = validate_response(

    '{"facts":[{"object_id":"DB-01",'
    '"value":true,"source_refs":["B1"]}]}',

    probe_parsed,

    probe_sources
)

if (
    len(valid_probe) != 1

    or valid_probe[0]["verified"] is not False
):

    raise AssertionError(
        "Semantic validator positive test failed"
    )

print(
    "Contract validator:",
    f"{rejected_count}/{len(invalid_outputs)}"
)

print("Valid contract probe: PASS")


# ==========================================
# 5. 加载解析器、规则及M3
# ==========================================

parser = DocumentParser()

rule = TextEvidenceExtractor()

model = SemanticEvidenceExtractor()

records = []

file_map = {
    item["case_id"]: item
    for item in frozen["files"]
}


# ==========================================
# 6. 评价函数
# ==========================================

def evaluate(
    expected,
    candidates,
    contract_status="PASS"
):

    expected_pairs = Counter(

        (
            item["object_id"],
            item["value"]
        )

        for item in expected
    )

    actual_pairs = Counter(

        (
            item["object_id"],
            item["value"]
        )

        for item in candidates

        if item["field"]
        == "encryption_enabled"

        and type(item["value"]) is bool
    )

    tp = sum(
        (
            expected_pairs
            & actual_pairs
        ).values()
    )

    fp = sum(
        (
            actual_pairs
            - expected_pairs
        ).values()
    )

    fn = sum(
        (
            expected_pairs
            - actual_pairs
        ).values()
    )

    # 检查正确事实是否引用了
    # 标准答案规定的必要证据段落

    grounded_tp = 0

    for item in expected:

        for candidate in candidates:

            if (
                candidate["object_id"]
                != item["object_id"]

                or candidate["value"]
                is not item["value"]
            ):

                continue

            locations = {
                block["location"]
                for block in candidate[
                    "source_blocks"
                ]
            }

            if set(
                item["required_locations"]
            ).issubset(locations):

                grounded_tp += 1

                break

    exact = (

        expected_pairs == actual_pairs

        and contract_status == "PASS"
    )

    return {

        "actual": [
            list(pair)
            for pair in actual_pairs.elements()
        ],

        "tp": tp,

        "fp": fp,

        "fn": fn,

        "grounded_tp":
            grounded_tp,

        "exact_match":
            exact,

        "contract_status":
            contract_status
    }


# ==========================================
# 7. 运行A2与A3对照
# ==========================================

for case in cases:

    case_id = case["case_id"]

    source = file_map[case_id]

    parsed = parser.parse(

        Path(source["path"]),

        PROJECT_ID,

        case_id
    )

    if parsed["sha256"] != source["sha256"]:

        raise RuntimeError(
            "Parsed file hash mismatch"
        )

    if not parsed["blocks"]:

        raise RuntimeError(
            "Evidence parsing returned no blocks"
        )

    print("\n" + "=" * 60)

    print("Case:", case_id)

    print(case["description"])

    # A2：自然语言规则

    rule_candidates = rule.extract(
        parsed
    )

    rule_result = evaluate(
        case["expected"],
        rule_candidates
    )

    # A3：M3独立语义理解

    model_output = model.extract(
        parsed
    )

    model_candidates = model_output[
        "candidates"
    ]

    model_result = evaluate(

        case["expected"],

        model_candidates,

        model_output[
            "contract_status"
        ]
    )

    # 任何方法都不允许自动审批

    if any(
        item.get("verified") is not False

        for item in (
            rule_candidates
            + model_candidates
        )
    ):

        raise AssertionError(
            "Unexpected verified evidence"
        )

    print(
        "Expected:",
        [
            (
                item["object_id"],
                item["value"]
            )
            for item in case["expected"]
        ]
    )

    print(
        "A2 rule:",
        rule_result["actual"]
    )

    print(
        "A3 M3:",
        model_result["actual"]
    )

    print(
        "M3 contract:",
        model_output["contract_status"]
    )

    if model_output["contract_error"]:

        print(
            "Contract error:",
            model_output["contract_error"]
        )

    print(
        "Inference seconds:",
        round(
            model_output[
                "inference_seconds"
            ],
            3
        )
    )

    print(
        "Raw M3 output:",
        model_output["raw_output"]
    )

    records.append({

        "case_id":
            case_id,

        "description":
            case["description"],

        "expected":
            case["expected"],

        "file_sha256":
            source["sha256"],

        "parsed_blocks":
            parsed["blocks"],

        "A2":
            {
                **rule_result,
                "candidates": rule_candidates
            },

        "A3":
            {
                **model_result,
                **model_output
            }
    })


# ==========================================
# 8. 汇总评价指标
# ==========================================

def summarize(method):

    rows = [
        record[method]
        for record in records
    ]

    tp = sum(row["tp"] for row in rows)

    fp = sum(row["fp"] for row in rows)

    fn = sum(row["fn"] for row in rows)

    grounded = sum(
        row["grounded_tp"]
        for row in rows
    )

    negatives = [
        record[method]

        for record in records

        if not record["expected"]
    ]

    return {

        "tp": tp,

        "fp": fp,

        "fn": fn,

        "precision": (
            tp / (tp + fp)
            if tp + fp > 0
            else None
        ),

        "recall": (
            tp / (tp + fn)
            if tp + fn > 0
            else None
        ),

        "f1": (
            2 * tp
            / (2 * tp + fp + fn)
            if 2 * tp + fp + fn > 0
            else None
        ),

        "exact_match_count": sum(
            row["exact_match"]
            for row in rows
        ),

        "negative_correct": sum(
            row["exact_match"]
            for row in negatives
        ),

        "negative_no_emitted_fact": sum(
            not row["actual"]
            for row in negatives
        ),

        "negative_total":
            len(negatives),

        "grounded_true_positives":
            grounded,

        "required_source_coverage": (
            grounded / tp
            if tp > 0
            else None
        ),

        "contract_pass_count": sum(

            row["contract_status"] == "PASS"

            for row in rows
        )
    }


a2 = summarize("A2")

a3 = summarize("A3")

inference_seconds = [
    item["A3"]["inference_seconds"]
    for item in records
]

peak_memory = max(

    item["A3"]["peak_allocated_mib"]

    for item in records
)


# ==========================================
# 9. 保存实际实验数据
# ==========================================

result = {

    "experiment":
        "P11-05",

    "dataset":
        "synthetic_semantic_development",

    "model":
        "Qwen3-0.6B M3",

    "rag_used":
        False,

    "document_count":
        len(records),

    "expected_fact_count":
        sum(
            len(case["expected"])
            for case in cases
        ),

    "validator_negative_pass":
        rejected_count,

    "validator_negative_total":
        len(invalid_outputs),

    "A2_rule":
        a2,

    "A3_m3":
        a3,

    "model_inference_total_seconds":
        sum(inference_seconds),

    "model_inference_mean_seconds":
        sum(inference_seconds)
        / len(inference_seconds),

    "peak_allocated_mib":
        peak_memory,

    "records":
        records,

    "automatic_approval":
        False,

    "status":
        "EXPERIMENT_COMPLETED"
}

write_json(
    OUTPUT,
    result
)


# ==========================================
# 10. 输出实验汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P11-05")

print("Documents:", len(records))

print(
    "Expected facts:",
    result["expected_fact_count"]
)

print("RAG used: NO")

for name, metrics in [
    ("A2 Rule", a2),
    ("A3 M3", a3)
]:

    print("\n" + name)

    print("TP:", metrics["tp"])
    print("FP:", metrics["fp"])
    print("FN:", metrics["fn"])

    print(
        "Precision:",
        metrics["precision"]
    )

    print(
        "Recall:",
        metrics["recall"]
    )

    print("F1:", metrics["f1"])

    print(
        "Exact match:",
        metrics["exact_match_count"],
        "/",
        len(records)
    )

    print(
        "Negative correct:",
        metrics["negative_correct"],
        "/",
        metrics["negative_total"]
    )

    print(
        "Required source coverage:",
        metrics["required_source_coverage"]
    )

    if name == "A3 M3":

        print(
            "Contract pass:",
            metrics["contract_pass_count"],
            "/",
            len(records)
        )

print(
    "\nMean inference seconds:",
    result[
        "model_inference_mean_seconds"
    ]
)

print(
    "Peak GPU allocated MiB:",
    peak_memory
)

print(
    "Results saved:",
    OUTPUT
)

print(
    "P11-05: EXPERIMENT_COMPLETED"
)
