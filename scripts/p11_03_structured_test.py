
import json
import hashlib

from pathlib import Path
from collections import Counter

from src.document_parser import DocumentParser

from src.structured_evidence_extractor import (
    StructuredEvidenceExtractor,
    normalize_state
)


# ==========================================
# 1. 实验配置
# ==========================================

BASELINE = Path(
    "results/p11_01_02_unseen_baseline.json"
)

OUTPUT = Path(
    "results/p11_03_structured_test.json"
)

PROJECT_ID = "PROJECT-P11-DEV-001"


baseline = json.loads(
    BASELINE.read_text(
        encoding="utf-8"
    )
)

if baseline["status"] != "BASELINE_COMPLETED":

    raise RuntimeError(
        "Original baseline not completed"
    )


parser = DocumentParser()

extractor = StructuredEvidenceExtractor()

records = []

tests = []


def check(name, passed):

    tests.append({
        "test": name,
        "passed": bool(passed)
    })

    print(
        name,
        ": PASS" if passed else ": FAIL"
    )

    if not passed:
        raise AssertionError(name)


# ==========================================
# 2. 标准化候选事实评价
# ==========================================

VALID_TYPES = {
    "CONFIG_DECLARATION",
    "INSPECTION_DECLARATION",
    "SCREENSHOT_DECLARATION"
}


def fact_pairs(candidates):

    result = []

    for item in candidates:

        if (
            item["field"]
            == "encryption_enabled"

            and item["semantic_type"]
            in VALID_TYPES

            and type(item["value"])
            is bool
        ):

            result.append((
                item["object_id"],
                item["value"]
            ))

    return result


def calculate(expected, actual):

    expected = Counter(expected)
    actual = Counter(actual)

    tp = sum(
        (expected & actual).values()
    )

    fp = sum(
        (actual - expected).values()
    )

    fn = sum(
        (expected - actual).values()
    )

    return tp, fp, fn


# ==========================================
# 3. 对照原有八份材料
# ==========================================

total_tp = 0
total_fp = 0
total_fn = 0

all_sources_match = True

for case in baseline["results"]:

    case_id = case["case_id"]

    path = Path(case["path"])

    print("\n" + "=" * 60)
    print("Case:", case_id)
    print(case["description"])

    # --------------------------------------
    # A. 确认未重新生成或修改材料
    # --------------------------------------

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if digest != case["file_sha256"]:

        raise RuntimeError(
            "Evidence file changed: "
            + case_id
        )

    # --------------------------------------
    # B. 增强Excel抽取
    # --------------------------------------

    if path.suffix.lower() == ".xlsx":

        parsed = parser.parse(
            path,
            PROJECT_ID,
            case_id
        )

        if parsed["sha256"] != digest:

            raise RuntimeError(
                "Parsed source hash mismatch"
            )

        candidates = extractor.extract(
            parsed
        )

        method = "STRUCTURED_V2"

        block_map = {

            block["block_id"]: block

            for block in parsed["blocks"]
        }

        # 确认所有候选事实都引用真实解析块

        for candidate in candidates:

            for ref in candidate["source_blocks"]:

                original = block_map.get(
                    ref["block_id"]
                )

                matched = (

                    original is not None

                    and original["location"]
                    == ref["location"]

                    and original["content"]
                    == ref["content"]
                )

                all_sources_match &= matched

    else:

        # 本阶段不改进Word语义抽取。
        # 直接复用原基线记录。

        candidates = case["candidates"]

        method = "ORIGINAL_RULE"

    if any(
        item.get("verified") is not False
        for item in candidates
    ):

        raise AssertionError(
            "Unexpected verified candidate"
        )

    expected = [
        tuple(item)
        for item in case["expected"]
    ]

    actual = fact_pairs(candidates)

    tp, fp, fn = calculate(
        expected,
        actual
    )

    total_tp += tp
    total_fp += fp
    total_fn += fn

    exact = (
        Counter(expected)
        == Counter(actual)
    )

    print("Method:", method)
    print("Expected:", expected)
    print("Actual:", actual)

    print(
        "TP:", tp,
        "FP:", fp,
        "FN:", fn
    )

    print("Exact match:", exact)

    records.append({

        "case_id":
            case_id,

        "description":
            case["description"],

        "file_sha256":
            digest,

        "method":
            method,

        "expected":
            expected,

        "actual":
            actual,

        "true_positive":
            tp,

        "false_positive":
            fp,

        "false_negative":
            fn,

        "exact_match":
            exact,

        "candidates":
            candidates
    })


# ==========================================
# 4. 额外的状态值负向测试
# ==========================================

unknown_values = [

    None,

    "",

    "未知",

    "未核查",

    "待确认",

    "计划启用",

    "后续拟建设",

    "不能确认是否开启",

    "=TRUE()"
]

check(
    "T01 Unknown states are not booleans",

    all(
        normalize_state(value) is None
        for value in unknown_values
    )
)


check(
    "T02 Positive state normalization",

    all(
        normalize_state(value) is True

        for value in [
            True,
            "True",
            "已启用",
            "开启",
            "ON",
            "enabled"
        ]
    )
)


check(
    "T03 Negative state normalization",

    all(
        normalize_state(value) is False

        for value in [
            False,
            "False",
            "未启用",
            "关闭",
            "OFF",
            "disabled"
        ]
    )
)


# ==========================================
# 5. 结构化抽取器负向测试
# ==========================================

def make_probe(
    sheet="Database",
    state="已启用",
    state_kind="cell",
    state_header="存储加密状态",
    object_id="DB-01",
    duplicate_header=False
):

    blocks = []

    def add(cell, content, kind="cell"):

        blocks.append({

            "block_id":
                f"B{len(blocks) + 1}",

            "location":
                f"Sheet:{sheet}!{cell}",

            "content":
                content,

            "kind":
                kind
        })

    add("A1", "数据库编号")

    add("B1", state_header)

    add("A2", object_id)

    add(
        "B2",
        state,
        state_kind
    )

    if duplicate_header:

        add(
            "C1",
            "encryption_enabled"
        )

        add(
            "C2",
            "False"
        )

    return {

        "project_id":
            "PROJECT-PROBE",

        "document_id":
            "PROBE",

        "filename":
            "probe.xlsx",

        "sha256":
            "0" * 64,

        "blocks":
            blocks
    }


negative_probes = [

    make_probe(
        state="尚未核查"
    ),

    make_probe(
        state="计划启用"
    ),

    make_probe(
        state="=TRUE()",
        state_kind="formula"
    ),

    make_probe(
        sheet="密码建设计划"
    ),

    make_probe(
        state_header="计划加密状态"
    ),

    make_probe(
        object_id="未知对象"
    ),

    make_probe(
        duplicate_header=True
    )
]


check(
    "T04 Ambiguous or unsafe cells rejected",

    all(
        extractor.extract(probe) == []

        for probe in negative_probes
    )
)


# ==========================================
# 6. 开发集验收
# ==========================================

by_id = {

    item["case_id"]: item

    for item in records
}


excel_ids = [

    "C01",
    "C02",
    "C03",
    "C04",
    "C05"
]


excel_correct = sum(

    by_id[case_id]["exact_match"]

    for case_id in excel_ids
)


check(
    "T05 Five Excel adaptation cases",

    excel_correct == 5
)


check(
    "T06 Original positive control retained",

    by_id["C01"]["exact_match"]
)


check(
    "T07 Negative documents remain safe",

    by_id["C07"]["actual"] == []

    and by_id["C08"]["actual"] == []
)


check(
    "T08 Source block references valid",

    all_sources_match

    and excel_correct == 5
)


check(
    "T09 No automatic evidence approval",

    all(
        candidate.get("verified") is False

        for item in records

        for candidate in item["candidates"]
    )
)


check(
    "T10 No false current-state extraction",

    total_fp == 0
)


# ==========================================
# 7. 计算评价指标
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

    for item in records
)


# ==========================================
# 8. 保存实验结果
# ==========================================

result = {

    "experiment":
        "P11-03",

    "dataset":
        "synthetic_development_challenge",

    "method":
        "enhanced_structured_extraction",

    "model_used":
        False,

    "same_evidence_files":
        True,

    "document_count":
        len(records),

    "excel_correct":
        excel_correct,

    "excel_total":
        len(excel_ids),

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

    "baseline_precision":
        baseline["precision"],

    "baseline_recall":
        baseline["recall"],

    "baseline_f1":
        baseline["f1"],

    "negative_probe_count":
        len(negative_probes),

    "results":
        records,

    "tests":
        tests,

    "total_tests":
        len(tests),

    "passed_tests":
        sum(
            test["passed"]
            for test in tests
        ),

    "status":
        "PASS"
}


OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT.write_text(

    json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)


# ==========================================
# 9. 输出实验汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P11-03")

print(
    "Method: Enhanced structured extraction"
)

print("Model used: NO")

print(
    "Documents:",
    len(records)
)

print(
    "Excel cases:",
    f"{excel_correct}/{len(excel_ids)}"
)

print("True positives:", total_tp)

print("False positives:", total_fp)

print("False negatives:", total_fn)

print("Precision:", precision)

print("Recall:", recall)

print("F1:", f1)

print(
    "Exact match:",
    f"{exact_count}/{len(records)}"
)

print(
    "Baseline recall:",
    baseline["recall"]
)

print(
    "Baseline F1:",
    baseline["f1"]
)

print(
    "Negative probes:",
    len(negative_probes)
)

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("Results saved:", OUTPUT)

print("P11-03 Structured extraction: PASS")
