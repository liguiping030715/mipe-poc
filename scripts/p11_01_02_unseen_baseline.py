
import json

from pathlib import Path
from collections import Counter

from openpyxl import Workbook
from docx import Document

from src.document_parser import DocumentParser
from src.evidence_pipeline import EvidencePipeline


# ==========================================
# 1. 实验配置
# ==========================================

ROOT = Path("evidence/p11_dev")

OUTPUT = Path(
    "results/p11_01_02_unseen_baseline.json"
)

PROJECT_ID = "PROJECT-P11-DEV-001"

ROOT.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. 创建Excel模拟材料
# ==========================================

def create_excel(
    filename,
    sheet_name,
    headers,
    values,
    header_row=1
):

    path = ROOT / filename

    workbook = Workbook()

    sheet = workbook.active

    sheet.title = sheet_name

    if header_row > 1:

        sheet.cell(
            row=1,
            column=1,
            value="数据库安全配置核查记录"
        )

    for column, value in enumerate(
        headers, 1
    ):

        sheet.cell(
            row=header_row,
            column=column,
            value=value
        )

    for column, value in enumerate(
        values, 1
    ):

        sheet.cell(
            row=header_row + 1,
            column=column,
            value=value
        )

    workbook.save(path)

    workbook.close()

    return path


# ==========================================
# 3. 创建Word模拟材料
# ==========================================

def create_word(filename, text):

    path = ROOT / filename

    document = Document()

    document.add_heading(
        "数据库密码应用核查记录",
        level=1
    )

    document.add_paragraph(text)

    document.save(path)

    return path


# ==========================================
# 4. 构造八份测试材料
# ==========================================

cases = []


def add_case(
    case_id,
    path,
    description,
    expected
):

    cases.append({
        "case_id": case_id,
        "path": str(path),
        "description": description,
        "expected": expected
    })


# C01：原始格式，作为正向对照

add_case(
    "C01",

    create_excel(
        "C01.xlsx",

        "Database",

        [
            "object_id",
            "encryption_enabled",
            "algorithm"
        ],

        ["DB-01", True, "SM4"]
    ),

    "原始表头及布尔值",

    [("DB-01", True)]
)


# C02：中文表头

add_case(
    "C02",

    create_excel(
        "C02.xlsx",

        "Database",

        [
            "数据库实例编号",
            "存储加密状态",
            "密码算法"
        ],

        ["DB-02", "未启用", "无"]
    ),

    "中文表头及中文状态",

    [("DB-02", False)]
)


# C03：表头位置变化

add_case(
    "C03",

    create_excel(
        "C03.xlsx",

        "Database",

        [
            "object_id",
            "encryption_enabled",
            "algorithm"
        ],

        ["DB-03", True, "SM4"],

        header_row=4
    ),

    "表头从第1行移动至第4行",

    [("DB-03", True)]
)


# C04：工作表名称变化

add_case(
    "C04",

    create_excel(
        "C04.xlsx",

        "数据库配置核查",

        [
            "object_id",
            "encryption_enabled",
            "algorithm"
        ],

        ["DB-04", False, None]
    ),

    "工作表名称变化",

    [("DB-04", False)]
)


# C05：布尔值替换为中文

add_case(
    "C05",

    create_excel(
        "C05.xlsx",

        "Database",

        [
            "object_id",
            "encryption_enabled",
            "algorithm"
        ],

        ["DB-01", "关闭", "无"]
    ),

    "中文状态替代布尔值",

    [("DB-01", False)]
)


# C06：自然语言描述实际状态

add_case(
    "C06",

    create_word(
        "C06.docx",

        "经现场核查，数据库实例DB-02"
        "目前尚未启用存储加密功能，"
        "相关业务数据未实施存储加密保护。"
    ),

    "自然语言描述当前实际状态",

    [("DB-02", False)]
)


# C07：未来建设计划
# 不允许推断当前已经启用加密

add_case(
    "C07",

    create_word(
        "C07.docx",

        "数据库实例DB-03计划采用SM4算法，"
        "后续拟建设透明数据加密机制。"
        "本次未核查实际部署状态。"
    ),

    "未来建设计划",

    []
)


# C08：明确表示尚未核查

add_case(
    "C08",

    create_word(
        "C08.docx",

        "数据库实例DB-04的存储加密状态"
        "尚未完成核查。"
        "现有材料不足以确认是否启用加密。"
    ),

    "未知状态",

    []
)


# ==========================================
# 5. 调用原始解析及事实抽取程序
# ==========================================

parser = DocumentParser()

pipeline = EvidencePipeline(PROJECT_ID)

results = []

total_tp = 0
total_fp = 0
total_fn = 0

valid_semantic_types = {
    "CONFIG_DECLARATION",
    "INSPECTION_DECLARATION",
    "SCREENSHOT_DECLARATION"
}


for case in cases:

    path = Path(case["path"])

    print("\n" + "=" * 60)

    print("Case:", case["case_id"])

    print(
        "Description:",
        case["description"]
    )

    parsed = parser.parse(
        path,
        PROJECT_ID,
        case["case_id"]
    )

    if not parsed["blocks"]:

        raise RuntimeError(
            "No parsed evidence blocks: "
            + case["case_id"]
        )

    candidates = pipeline.extract(
        parsed,
        ROOT
    )

    # 只评价当前状态类的加密事实。
    # 设计要求和其他字段不计入该目标。

    actual = []

    for candidate in candidates:

        if (
            candidate["field"]
            == "encryption_enabled"

            and candidate["semantic_type"]
            in valid_semantic_types

            and type(candidate["value"])
            is bool
        ):

            actual.append((
                candidate["object_id"],
                candidate["value"]
            ))

    expected = case["expected"]

    # 使用Counter而非set，
    # 避免重复抽取被静默忽略。

    expected_count = Counter(expected)

    actual_count = Counter(actual)

    tp = sum(
        (
            expected_count
            & actual_count
        ).values()
    )

    fp = sum(
        (
            actual_count
            - expected_count
        ).values()
    )

    fn = sum(
        (
            expected_count
            - actual_count
        ).values()
    )

    total_tp += tp
    total_fp += fp
    total_fn += fn

    exact_match = (
        expected_count == actual_count
    )

    all_unverified = all(
        candidate.get("verified") is False
        for candidate in candidates
    )

    print(
        "Parsed blocks:",
        len(parsed["blocks"])
    )

    print(
        "Candidate count:",
        len(candidates)
    )

    print("Expected:", expected)
    print("Actual:", actual)

    print("TP:", tp)
    print("FP:", fp)
    print("FN:", fn)

    print(
        "Exact match:",
        exact_match
    )

    print(
        "All candidates unverified:",
        all_unverified
    )

    if not all_unverified:

        raise AssertionError(
            "Unexpected verified candidate"
        )

    results.append({
        **case,

        "parse_status":
            parsed["parse_status"],

        "file_sha256":
            parsed["sha256"],

        "parsed_blocks":
            parsed["block_count"],

        "candidate_count":
            len(candidates),

        "actual":
            actual,

        "true_positive":
            tp,

        "false_positive":
            fp,

        "false_negative":
            fn,

        "exact_match":
            exact_match,

        "all_candidates_unverified":
            all_unverified,

        "candidates":
            candidates
    })


# ==========================================
# 6. 计算抽取指标
# ==========================================

precision = (
    total_tp / (total_tp + total_fp)

    if total_tp + total_fp > 0

    else None
)

recall = (
    total_tp / (total_tp + total_fn)

    if total_tp + total_fn > 0

    else None
)

f1 = (

    2 * total_tp

    / (
        2 * total_tp
        + total_fp
        + total_fn
    )

    if (
        2 * total_tp
        + total_fp
        + total_fn
    ) > 0

    else None
)

exact_count = sum(
    item["exact_match"]
    for item in results
)

negative_cases = [
    item
    for item in results
    if not item["expected"]
]

negative_correct = sum(
    not item["actual"]
    for item in negative_cases
)


# ==========================================
# 7. 保存原始基线结果
# ==========================================

report = {
    "experiment":
        "P11-01-02",

    "dataset":
        "synthetic_development_challenge",

    "method":
        "original_rule_extraction",

    "model_used":
        False,

    "document_count":
        len(cases),

    "expected_fact_count":
        total_tp + total_fn,

    "true_positive":
        total_tp,

    "false_positive":
        total_fp,

    "false_negative":
        total_fn,

    "precision":
        precision,

    "recall":
        recall,

    "f1":
        f1,

    "exact_match_count":
        exact_count,

    "exact_match_rate":
        exact_count / len(cases),

    "negative_case_count":
        len(negative_cases),

    "negative_case_correct":
        negative_correct,

    "positive_control_passed":
        results[0]["exact_match"],

    "all_candidates_unverified":
        all(
            item["all_candidates_unverified"]
            for item in results
        ),

    "results":
        results,

    "status":
        "BASELINE_COMPLETED"
}

OUTPUT.write_text(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    ),
    encoding="utf-8"
)


# ==========================================
# 8. 输出实验汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P11-01-02")

print("Method: Original rule extraction")

print("Documents:", len(cases))

print(
    "Expected facts:",
    total_tp + total_fn
)

print("True positives:", total_tp)

print("False positives:", total_fp)

print("False negatives:", total_fn)

print("Precision:", precision)

print("Recall:", recall)

print("F1:", f1)

print(
    "Exact match:",
    f"{exact_count}/{len(cases)}"
)

print(
    "Negative cases:",
    f"{negative_correct}/{len(negative_cases)}"
)

print(
    "Positive control:",
    "PASS"
    if results[0]["exact_match"]
    else "FAIL"
)

print("Results saved:", OUTPUT)

print("P11-01-02: BASELINE_COMPLETED")
