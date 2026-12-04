
import json
import hashlib

from pathlib import Path
from collections import Counter

from src.document_parser import DocumentParser

from src.text_evidence_extractor import (
    TextEvidenceExtractor,
    extract_current_state
)


# ==========================================
# 1. 实验配置
# ==========================================

RESULTS = Path("results")

PROJECT_ID = "PROJECT-P11-DEV-001"

OUTPUT = RESULTS / (
    "p11_04_text_rule_test.json"
)


def load(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


baseline = load(
    RESULTS /
    "p11_01_02_unseen_baseline.json"
)

structured = load(
    RESULTS /
    "p11_03_structured_test.json"
)

if structured["status"] != "PASS":

    raise RuntimeError(
        "P11-03 has not passed"
    )


structured_by_id = {

    item["case_id"]: item

    for item in structured["results"]
}


parser = DocumentParser()

extractor = TextEvidenceExtractor()

tests = []

records = []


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
# 2. 评价函数
# ==========================================

def fact_pairs(candidates):

    return [

        (
            item["object_id"],
            item["value"]
        )

        for item in candidates

        if item["field"]
        == "encryption_enabled"

        and item["semantic_type"] in {
            "CONFIG_DECLARATION",
            "INSPECTION_DECLARATION",
            "SCREENSHOT_DECLARATION"
        }

        and type(item["value"]) is bool
    ]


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
# 3. 测试原有八份开发材料
# ==========================================

total_tp = 0
total_fp = 0
total_fn = 0

all_sources_valid = True


for case in baseline["results"]:

    case_id = case["case_id"]

    path = Path(case["path"])

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if digest != case["file_sha256"]:

        raise RuntimeError(
            "Evidence file changed: "
            + case_id
        )

    print("\n" + "=" * 60)

    print("Case:", case_id)

    print(case["description"])

    # --------------------------------------
    # Excel继续使用P11-03结果
    # --------------------------------------

    if path.suffix.lower() == ".xlsx":

        previous = structured_by_id[
            case_id
        ]

        if previous["file_sha256"] != digest:

            raise RuntimeError(
                "Structured evidence mismatch"
            )

        candidates = previous[
            "candidates"
        ]

        method = "STRUCTURED_V2"

    # --------------------------------------
    # Word采用自然语言规则抽取
    # --------------------------------------

    else:

        parsed = parser.parse(
            path,
            PROJECT_ID,
            case_id
        )

        if parsed["sha256"] != digest:

            raise RuntimeError(
                "Parsed file hash mismatch"
            )

        candidates = extractor.extract(
            parsed
        )

        method = "TEXT_RULE_V1"

        block_map = {

            block["block_id"]: block

            for block in parsed["blocks"]
        }

        for candidate in candidates:

            for ref in candidate[
                "source_blocks"
            ]:

                original = block_map.get(
                    ref["block_id"]
                )

                valid = (

                    original is not None

                    and original["location"]
                    == ref["location"]

                    and original["content"]
                    == ref["content"]
                )

                all_sources_valid &= valid

    # --------------------------------------
    # 计算实际抽取效果
    # --------------------------------------

    expected = [

        tuple(item)

        for item in case["expected"]
    ]

    actual = fact_pairs(candidates)

    tp, fp, fn = calculate(
        expected,
        actual
    )

    exact = (

        Counter(expected)

        == Counter(actual)
    )

    total_tp += tp
    total_fp += fp
    total_fn += fn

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

    print("Method:", method)
    print("Expected:", expected)
    print("Actual:", actual)

    print(
        "TP:", tp,
        "FP:", fp,
        "FN:", fn
    )

    print("Exact match:", exact)


# ==========================================
# 4. 自然语言正向测试
# ==========================================

positive_probes = [

    (
        "经现场核查，数据库实例DB-01"
        "目前已启用存储加密功能。",
        "DB-01",
        True
    ),

    (
        "数据库DB-02当前未启用存储加密机制。",
        "DB-02",
        False
    ),

    (
        "经核查，数据库实例DB-03"
        "已经启用存储加密功能，"
        "相关业务数据已实施存储加密保护。",
        "DB-03",
        True
    ),

    (
        "数据库DB-04目前已关闭存储加密功能。",
        "DB-04",
        False
    )
]

positive_results = []

for text, object_id, value in positive_probes:

    actual = extract_current_state(text)

    expected = {
        "object_id": object_id,
        "field": "encryption_enabled",
        "value": value
    }

    positive_results.append(
        actual == expected
    )

check(
    "T01 Explicit current-state extraction",

    all(positive_results)
)


# ==========================================
# 5. 自然语言负向测试
# ==========================================

negative_probes = [

    # 未来计划
    "数据库DB-01计划启用存储加密功能。",

    # 规范要求
    "数据库DB-01应当启用存储加密功能。",

    # 未知状态
    "数据库DB-01的存储加密状态尚未核查。",

    # 无法确认
    "数据库DB-01是否启用存储加密尚未确认。",

    # 条件假设
    "如果数据库DB-01目前已启用存储加密功能。",

    # 双重否定
    "数据库DB-01并非未启用存储加密功能。",

    # 错误属性
    "数据库DB-01目前未启用传输加密功能。",

    # 多对象归属
    "数据库DB-01和DB-02目前已启用存储加密功能。",

    # 状态冲突
    "数据库DB-01目前已启用存储加密功能，"
    "相关业务数据未实施存储加密保护。",

    # 引用而非实际状态声明
    "测试示例：数据库DB-01已启用存储加密功能。",

    # 其他状态
    "数据库DB-01已安装密码软件。",

    # 算法名称不代表已实施保护
    "数据库DB-01使用SM4算法。"
]

negative_results = []

for text in negative_probes:

    actual = extract_current_state(
        text
    )

    negative_results.append({
        "text": text,
        "actual": actual,
        "passed": actual is None
    })


check(
    "T02 Unsafe or ambiguous statements rejected",

    all(
        item["passed"]
        for item in negative_results
    )
)


# ==========================================
# 6. 开发材料验收
# ==========================================

by_id = {

    item["case_id"]: item

    for item in records
}


check(
    "T03 Original Excel cases retained",

    all(
        by_id[case_id]["exact_match"]

        for case_id in [
            "C01",
            "C02",
            "C03",
            "C04",
            "C05"
        ]
    )
)


check(
    "T04 Natural-language case recovered",

    by_id["C06"]["actual"]
    == [("DB-02", False)]
)


check(
    "T05 Future plan not extracted",

    by_id["C07"]["actual"] == []
)


check(
    "T06 Unknown state not extracted",

    by_id["C08"]["actual"] == []
)


check(
    "T07 Source block references valid",

    all_sources_valid

    and bool(
        by_id["C06"]["candidates"]
    )
)


check(
    "T08 All candidates remain unverified",

    all(

        item.get("verified") is False

        for record in records

        for item in record["candidates"]
    )
)


check(
    "T09 No false current-state facts",

    total_fp == 0
)


check(
    "T10 All development cases matched",

    len(records) == 8

    and all(
        item["exact_match"]
        for item in records
    )
)


# ==========================================
# 7. 统计抽取效果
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
        "P11-04",

    "dataset":
        "synthetic_development_challenge",

    "method":
        "structured_plus_text_rules",

    "model_used":
        False,

    "same_evidence_files":
        True,

    "document_count":
        len(records),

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

    "positive_probe_count":
        len(positive_probes),

    "negative_probe_count":
        len(negative_probes),

    "negative_probe_results":
        negative_results,

    "baseline_recall":
        baseline["recall"],

    "structured_recall":
        structured["recall"],

    "results":
        records,

    "tests":
        tests,

    "total_tests":
        len(tests),

    "passed_tests":
        sum(
            item["passed"]
            for item in tests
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
# 9. 实验汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P11-04")

print(
    "Method: Structured + text rules"
)

print("Model used: NO")

print("Documents:", len(records))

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
    "Positive probes:",
    f"{sum(positive_results)}/"
    f"{len(positive_probes)}"
)

print(
    "Negative probes:",
    f"{sum(x['passed'] for x in negative_results)}/"
    f"{len(negative_probes)}"
)

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("Results saved:", OUTPUT)

print("P11-04 Text rule extraction: PASS")
