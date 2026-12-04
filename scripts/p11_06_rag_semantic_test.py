
import os
import json
import hashlib
import getpass

from pathlib import Path
from collections import Counter

import psycopg

from src.document_parser import (
    DocumentParser
)

from src.pg_knowledge_retriever import (
    PostgreSQLKnowledgeRetriever
)

from src.semantic_evidence_extractor import (
    SemanticEvidenceExtractor,
    SemanticContractError,
    SYSTEM_PROMPT,
    build_source_map,
    validate_response
)


# ==========================================
# 1. 实验配置
# ==========================================

ROOT = Path("results")

MANIFEST = Path(
    "evidence/p11_semantic_dev/manifest.json"
)

PREVIOUS = ROOT / (
    "p11_05_semantic_test.json"
)

OUTPUT = ROOT / (
    "p11_06_rag_semantic_test.json"
)

PROJECT_ID = "PROJECT-P11-SEMANTIC-001"

password = os.getenv("MIPE_PG_PASSWORD")

if not password:

    password = getpass.getpass(
        "PostgreSQL password: "
    )


def connect():

    return psycopg.connect(
        host="127.0.0.1",
        port=int(
            os.getenv("MIPE_PG_PORT", "5432")
        ),
        dbname="mipe_knowledge",
        user="mipe_app",
        password=password,
        connect_timeout=10
    )


def load_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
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
# 2. 加载冻结语义测试材料
# ==========================================

manifest = load_json(MANIFEST)

previous = load_json(PREVIOUS)

if previous["status"] != "EXPERIMENT_COMPLETED":

    raise RuntimeError(
        "P11-05 not completed"
    )

cases = manifest["definitions"]

file_map = {
    item["case_id"]: item
    for item in manifest["files"]
}

previous_map = {
    item["case_id"]: item
    for item in previous["records"]
}

if (
    len(cases) != 10
    or len(file_map) != 10
    or len(previous_map) != 10
):

    raise RuntimeError(
        "Unexpected development set size"
    )

for case in cases:

    case_id = case["case_id"]

    source = file_map[case_id]

    digest = file_hash(
        source["path"]
    )

    if (
        digest != source["sha256"]
        or digest != previous_map[
            case_id
        ]["file_sha256"]
    ):

        raise RuntimeError(
            "Evidence file changed: "
            + case_id
        )

    if (
        case["expected"]
        != previous_map[
            case_id
        ]["expected"]
    ):

        raise RuntimeError(
            "Expected facts changed"
        )

print("Frozen evidence verification: PASS")


# ==========================================
# 3. 从PostgreSQL检索专业知识
# ==========================================

retriever = PostgreSQLKnowledgeRetriever(
    connect
)

# 本轮任务固定为数据库存储加密事实抽取。
# 使用固定任务查询，避免每个案例使用不同
# 检索策略而影响对照实验。

query = (
    "数据库重要数据存储保密性核查，"
    "存储加密配置及证据要求"
)

hits = retriever.search(
    query,
    top_k=3,
    domain="应用和数据安全",
    object_type="database"
)

if not hits:

    raise RuntimeError(
        "No applicable candidate knowledge"
    )

knowledge = hits[0]["knowledge"]

if (
    knowledge["knowledge_id"]
    != "MIPE-DEMO-001"

    or knowledge["version"]
    != "0.1.0"
):

    raise RuntimeError(
        "Unexpected knowledge version"
    )

print(
    "Retrieved knowledge:",
    knowledge["knowledge_id"],
    knowledge["version"]
)


# ==========================================
# 4. 构造受限知识包
#
# 不加入期望布尔值、缺陷描述及整改答案。
# 知识库不能代替被测系统的实际证据。
# ==========================================

knowledge_packet = {

    "knowledge_id":
        knowledge["knowledge_id"],

    "version":
        knowledge["version"],

    "assessment_item":
        knowledge["assessment_item"],

    "target_field":
        "encryption_enabled",

    "evidence_types": [
        item["type"]
        for item in knowledge["evidence_types"]
    ],

    "knowledge_status":
        "synthetic_demo_only"
}

print(
    "RAG knowledge packet:",
    json.dumps(
        knowledge_packet,
        ensure_ascii=False,
        indent=2
    )
)

del retriever


# ==========================================
# 5. 初始化模型
# ==========================================

parser = DocumentParser()

model = SemanticEvidenceExtractor()


# ==========================================
# 6. RAG辅助事实抽取
# ==========================================

def rag_extract(parsed):

    sources = build_source_map(
        parsed
    )

    evidence_text = "\n\n".join(

        f"[{ref}]\n"
        f"位置：{block['location']}\n"
        f"内容：{block['content']}"

        for ref, block in sources.items()
    )

    packet_text = json.dumps(
        knowledge_packet,
        ensure_ascii=False,
        indent=2
    )

    messages = [

        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },

        {
            "role": "user",

            "content": (

                "以下是从知识库检索得到的"
                "测评项及证据类型：\n\n"

                + packet_text

                + "\n\n"

                "上述知识仅用于理解抽取任务，"
                "不能作为数据库实际状态的证据。"
                "所有实际状态必须来自下面的项目材料。"
                "\n\n"

                "请从以下证据材料抽取事实："
                "\n\n"

                + evidence_text
            )
        }
    ]

    inference = model.generate(
        messages
    )

    try:

        candidates = validate_response(
            inference["raw_output"],
            parsed,
            sources
        )

        status = "PASS"

        error = None

    except SemanticContractError as exc:

        candidates = []

        status = "REVIEW_REQUIRED"

        error = str(exc)

    return {

        **inference,

        "contract_status":
            status,

        "contract_error":
            error,

        "candidates":
            candidates
    }


# ==========================================
# 7. 与P11-05一致的评价口径
# ==========================================

def evaluate(expected, output):

    candidates = output["candidates"]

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
        (expected_pairs & actual_pairs).values()
    )

    fp = sum(
        (actual_pairs - expected_pairs).values()
    )

    fn = sum(
        (expected_pairs - actual_pairs).values()
    )

    grounded_tp = 0

    for expected_item in expected:

        for candidate in candidates:

            if (
                candidate["object_id"]
                != expected_item["object_id"]

                or candidate["value"]
                is not expected_item["value"]
            ):

                continue

            locations = {

                block["location"]

                for block in candidate[
                    "source_blocks"
                ]
            }

            required = set(
                expected_item[
                    "required_locations"
                ]
            )

            if required.issubset(
                locations
            ):

                grounded_tp += 1

                break

    if any(
        candidate.get("verified") is not False
        for candidate in candidates
    ):

        raise AssertionError(
            "Unexpected automatic approval"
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

        "exact_match": (

            expected_pairs == actual_pairs

            and output["contract_status"]
            == "PASS"
        ),

        **output
    }


# ==========================================
# 8. 运行相同材料的配对实验
# ==========================================

records = []

for index, case in enumerate(cases):

    case_id = case["case_id"]

    source = file_map[case_id]

    parsed = parser.parse(

        Path(source["path"]),

        PROJECT_ID,

        case_id
    )

    if (
        parsed["sha256"]
        != source["sha256"]
    ):

        raise RuntimeError(
            "Parsed evidence mismatch"
        )

    # 交替执行顺序，减少固定先后顺序影响。

    if index % 2 == 0:

        raw_a3 = model.extract(parsed)

        raw_a4 = rag_extract(parsed)

    else:

        raw_a4 = rag_extract(parsed)

        raw_a3 = model.extract(parsed)

    a3 = evaluate(
        case["expected"],
        raw_a3
    )

    a4 = evaluate(
        case["expected"],
        raw_a4
    )

    old_a3 = previous_map[
        case_id
    ]["A3"]

    a2 = previous_map[
        case_id
    ]["A2"]

    # 对照原始A3实验是否可复现。

    a3_reproduced = (

        Counter(
            tuple(pair)
            for pair in a3["actual"]
        )

        == Counter(
            tuple(pair)
            for pair in old_a3["actual"]
        )

        and a3["contract_status"]
        == old_a3["contract_status"]
    )

    print("\n" + "=" * 60)

    print("Case:", case_id)

    print(case["description"])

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
        "A2 Rule:",
        a2["actual"]
    )

    print(
        "A3 M3:",
        a3["actual"]
    )

    print(
        "A4 M3 + RAG:",
        a4["actual"]
    )

    print(
        "A3 reproduced:",
        a3_reproduced
    )

    print(
        "A4 contract:",
        a4["contract_status"]
    )

    if a4["contract_error"]:

        print(
            "Contract error:",
            a4["contract_error"]
        )

    print(
        "A4 raw output:",
        a4["raw_output"]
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

        "A2":
            a2,

        "A3":
            a3,

        "A4":
            a4,

        "a3_reproduced":
            a3_reproduced
    })


# ==========================================
# 9. 统计各方法抽取效果
# ==========================================

def summarize(method):

    rows = [

        item[method]

        for item in records
    ]

    tp = sum(
        row["tp"]
        for row in rows
    )

    fp = sum(
        row["fp"]
        for row in rows
    )

    fn = sum(
        row["fn"]
        for row in rows
    )

    grounded = sum(
        row["grounded_tp"]
        for row in rows
    )

    negatives = [

        item[method]

        for item in records

        if not item["expected"]
    ]

    result = {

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

        "negative_total":
            len(negatives),

        "negative_no_emitted_fact": sum(

            not row["actual"]

            for row in negatives
        ),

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

    if method in {"A3", "A4"}:

        result["mean_inference_seconds"] = (

            sum(
                row["inference_seconds"]
                for row in rows
            )

            / len(rows)
        )

        result["peak_allocated_mib"] = max(

            row["peak_allocated_mib"]

            for row in rows
        )

        result["mean_prompt_tokens"] = (

            sum(
                row["prompt_tokens"]
                for row in rows
            )

            / len(rows)
        )

    return result


a2 = summarize("A2")

a3 = summarize("A3")

a4 = summarize("A4")


# ==========================================
# 10. 分析RAG带来的实际变化
# ==========================================

improved_cases = []

degraded_cases = []

for item in records:

    old = item["A3"]

    new = item["A4"]

    if (
        not old["exact_match"]
        and new["exact_match"]
    ):

        improved_cases.append(
            item["case_id"]
        )

    elif (
        old["exact_match"]
        and not new["exact_match"]
    ):

        degraded_cases.append(
            item["case_id"]
        )


# ==========================================
# 11. 保存实验结果
# ==========================================

result = {

    "experiment":
        "P11-06",

    "dataset":
        "synthetic_semantic_development",

    "document_count":
        len(records),

    "same_evidence_files":
        True,

    "same_model":
        "Qwen3-0.6B M3",

    "retrieval_backend":
        "PostgreSQL+pgvector+BM25+RRF",

    "retrieval_query":
        query,

    "retrieval_scope":
        "fixed_task_knowledge",

    "knowledge_packet":
        knowledge_packet,

    "A2_rule":
        a2,

    "A3_m3":
        a3,

    "A4_m3_rag":
        a4,

    "A3_original":
        previous["A3_m3"],

    "A3_reproduced_count": sum(

        item["a3_reproduced"]

        for item in records
    ),

    "rag_tp_change":
        a4["tp"] - a3["tp"],

    "rag_fp_change":
        a4["fp"] - a3["fp"],

    "rag_fn_change":
        a4["fn"] - a3["fn"],

    "improved_cases":
        improved_cases,

    "degraded_cases":
        degraded_cases,

    "automatic_approval":
        False,

    "records":
        records,

    "status":
        "EXPERIMENT_COMPLETED"
}

write_json(
    OUTPUT,
    result
)


# ==========================================
# 12. 输出实验汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P11-06")

print("Documents:", len(records))

print(
    "RAG backend:",
    result["retrieval_backend"]
)

print(
    "A3 reproduced:",
    result["A3_reproduced_count"],
    "/",
    len(records)
)

for name, metrics in [

    ("A2 Rule", a2),

    ("A3 M3", a3),

    ("A4 M3 + RAG", a4)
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

    if "mean_inference_seconds" in metrics:

        print(
            "Contract pass:",
            metrics["contract_pass_count"],
            "/",
            len(records)
        )

        print(
            "Mean inference seconds:",
            metrics["mean_inference_seconds"]
        )

        print(
            "Mean prompt tokens:",
            metrics["mean_prompt_tokens"]
        )

        print(
            "Peak GPU allocated MiB:",
            metrics["peak_allocated_mib"]
        )

print("\nRAG changes:")

print(
    "TP change:",
    result["rag_tp_change"]
)

print(
    "FP change:",
    result["rag_fp_change"]
)

print(
    "FN change:",
    result["rag_fn_change"]
)

print(
    "Improved cases:",
    improved_cases
)

print(
    "Degraded cases:",
    degraded_cases
)

print("Results saved:", OUTPUT)

print(
    "P11-06: EXPERIMENT_COMPLETED"
)
