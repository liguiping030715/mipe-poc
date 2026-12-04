
import os
import json
import time
import getpass

from pathlib import Path
from unittest.mock import patch

import numpy as np
import psycopg

from src.knowledge_retriever import (
    KnowledgeRetriever
)

from src.pg_knowledge_retriever import (
    PostgreSQLKnowledgeRetriever
)

from src.pg_embedding_store import (
    PostgreSQLEmbeddingStore
)

from src.rule_engine import RuleEngine

from src.assessment_assistant import (
    build_context,
    render_report
)


# ==========================================
# 1. 基础配置
# ==========================================

ROOT = Path("results")

OUTPUT = ROOT / (
    "p10_06_07_retrieval_test.json"
)

password = getpass.getpass(
    "PostgreSQL password: "
)

records = []

comparisons = []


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


def load(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )


def check(name, passed):

    records.append({
        "test": name,
        "passed": bool(passed)
    })

    print(
        name,
        ": PASS" if passed else ": FAIL"
    )

    if not passed:
        raise AssertionError(name)


def keys(hits):

    return [
        (
            hit["knowledge_id"],
            hit["version"]
        )
        for hit in hits
    ]


# ==========================================
# 2. 前置验收结果
# ==========================================

previous = load(
    ROOT / "p10_05_embedding_test.json"
)

check(
    "T01 Previous embedding verification",
    previous["status"] == "PASS"
    and previous["passed_tests"] == 14
)

manifest = load(
    "knowledge_base/demo_units.json"
)


# ==========================================
# 3. 加载原始检索器
# ==========================================

print("\nLoading original retriever...")

baseline = KnowledgeRetriever(
    manifest
)


# ==========================================
# 4. 加载PostgreSQL检索器
#
# 禁止初始化时调用encode()，
# 验证没有重新编码知识文档。
# ==========================================

print("\nLoading PostgreSQL retriever...")

with patch.object(
    PostgreSQLKnowledgeRetriever,
    "encode",
    side_effect=AssertionError(
        "Unexpected document encoding"
    )
):

    database = (
        PostgreSQLKnowledgeRetriever(
            connect
        )
    )

check(
    "T02 Startup without document encoding",
    database.embedding_shape == (6, 512)
    and not hasattr(database, "vectors")
)

check(
    "T03 Knowledge source consistency",
    database.units == manifest
    and database.texts == baseline.texts
    and database.identity["encoder_sha256"]
        == previous["encoder_sha256"]
)


# ==========================================
# 5. 六类知识检索测试
# ==========================================

queries = [
    (
        "重要数据存储保密性核查",
        "MIPE-DEMO-001"
    ),
    (
        "通信数据传输保密性核查",
        "MIPE-DEMO-002"
    ),
    (
        "设备用户身份鉴别核查",
        "MIPE-DEMO-003"
    ),
    (
        "重要数据完整性保护核查",
        "MIPE-DEMO-004"
    ),
    (
        "门禁系统身份鉴别核查",
        "MIPE-DEMO-005"
    ),
    (
        "密码密钥管理制度核查",
        "MIPE-DEMO-006"
    )
]

# 另外增加六条改写后的业务查询
# 用于迁移一致性检查

paraphrased = [
    "数据库中的重要信息如何进行加密保护？",

    "如何检查网络链路的数据传输加密措施？",

    "服务器登录用户的身份鉴别需要什么证据？",

    "如何验证应用系统的重要数据未被篡改？",

    "物理门禁是否具备身份认证能力？",

    "如何核查密钥生命周期相关的管理制度？"
]

all_queries = [
    question
    for question, expected in queries
] + paraphrased

hit1_count = 0

dense_errors = []
sparse_errors = []
rrf_errors = []

ranking_results = []
rank_detail_results = []


# ==========================================
# 6. 对照全部12条查询
# ==========================================

print("\nRetrieval comparison:")

for index, query in enumerate(all_queries):

    start = time.perf_counter()

    old_hits = baseline.search(
        query,
        top_k=6
    )

    old_seconds = (
        time.perf_counter() - start
    )

    start = time.perf_counter()

    new_hits = database.search(
        query,
        top_k=6
    )

    new_seconds = (
        time.perf_counter() - start
    )

    old_keys = keys(old_hits)
    new_keys = keys(new_hits)

    same_ranking = old_keys == new_keys

    ranking_results.append(
        same_ranking
    )

    old_map = {
        (
            row["knowledge_id"],
            row["version"]
        ): row
        for row in old_hits
    }

    new_map = {
        (
            row["knowledge_id"],
            row["version"]
        ): row
        for row in new_hits
    }

    if set(old_map) != set(new_map):

        raise AssertionError(
            "Candidate sets differ"
        )

    for key in old_map:

        old = old_map[key]
        new = new_map[key]

        dense_errors.append(
            abs(
                old["dense_score"]
                - new["dense_score"]
            )
        )

        sparse_errors.append(
            abs(
                old["bm25_score"]
                - new["bm25_score"]
            )
        )

        rrf_errors.append(
            abs(
                old["rrf_score"]
                - new["rrf_score"]
            )
        )

        rank_detail_results.append(
            old["dense_rank"]
            == new["dense_rank"]

            and old["bm25_rank"]
            == new["bm25_rank"]
        )

    expected = None

    if index < len(queries):

        expected = queries[index][1]

        hit1_count += int(
            new_hits[0]["knowledge_id"]
            == expected
        )

    print(
        query,
        "\n  Original:",
        old_hits[0]["knowledge_id"],
        "\n  PostgreSQL:",
        new_hits[0]["knowledge_id"],
        "\n  Same ranking:",
        same_ranking
    )

    comparisons.append({
        "query": query,
        "expected_top1": expected,
        "original_ranking": old_keys,
        "postgresql_ranking": new_keys,
        "same_ranking": same_ranking,
        "original_seconds": old_seconds,
        "postgresql_seconds": new_seconds
    })


# ==========================================
# 7. 检索正确性及迁移一致性
# ==========================================

check(
    "T04 Six knowledge target queries",
    hit1_count == 6
)

check(
    "T05 Full retrieval ranking consistency",
    len(ranking_results) == 12
    and all(ranking_results)
)

dense_max_error = max(dense_errors)
sparse_max_error = max(sparse_errors)
rrf_max_error = max(rrf_errors)

check(
    "T06 Dense similarity tolerance",
    dense_max_error <= 1e-5
)

check(
    "T07 BM25 RRF and ranking consistency",
    sparse_max_error <= 1e-12
    and rrf_max_error <= 1e-12
    and all(rank_detail_results)
)


# ==========================================
# 8. 结构化过滤测试
# ==========================================

filter_cases = [
    {
        "domain": "应用和数据安全"
    },
    {
        "object_type": "database"
    },
    {
        "domain": "应用和数据安全",
        "object_type": "database"
    },
    {
        "domain": "不存在的测评层面"
    },
    {
        "object_type": "NONEXISTENT"
    },
    {
        "domain": "物理和环境安全",
        "object_type": "database"
    }
]

filter_results = []

query = "数据库存储保密性核查"

for filters in filter_cases:

    old_hits = baseline.search(
        query,
        top_k=6,
        **filters
    )

    new_hits = database.search(
        query,
        top_k=6,
        **filters
    )

    filter_results.append(
        keys(old_hits)
        == keys(new_hits)
    )

check(
    "T08 Structured filtering consistency",
    all(filter_results)
)


# ==========================================
# 9. Top-K检查
# ==========================================

topk_results = []

for k in [1, 2, 3, 6, 10]:

    old_hits = baseline.search(
        query,
        top_k=k
    )

    new_hits = database.search(
        query,
        top_k=k
    )

    topk_results.append(
        keys(old_hits)
        == keys(new_hits)
    )

check(
    "T09 Top-K consistency",
    all(topk_results)
)


# ==========================================
# 10. 非法输入拒绝
# ==========================================

invalid_cases = [
    {"query": ""},
    {"query": "   "},
    {"query": "密码技术", "top_k": 0}
]

rejections = []

for arguments in invalid_cases:

    rejected = False

    try:

        database.search(
            **arguments
        )

    except ValueError:

        rejected = True

    rejections.append(rejected)

check(
    "T10 Invalid query rejection",
    all(rejections)
)


# ==========================================
# 11. 验证真实数据库检索路径
# ==========================================

original_search = (
    PostgreSQLEmbeddingStore.cosine_search
)

with patch.object(
    PostgreSQLEmbeddingStore,
    "cosine_search",
    autospec=True,
    side_effect=original_search
) as spy:

    result = database.search(
        query,
        top_k=3
    )

    check(
        "T11 Actual pgvector search execution",
        spy.call_count == 1
        and len(result) == 3
    )


# ==========================================
# 12. 验证只编码用户查询
# ==========================================

with patch.object(
    database,
    "encode",
    wraps=database.encode
) as spy:

    database.search(
        query,
        top_k=3
    )

    check(
        "T12 Query-only BGE encoding",
        spy.call_count == 1
        and len(
            spy.call_args.args[0]
        ) == 1
    )


# ==========================================
# 13. 密评规则回归
# ==========================================

PROJECT_ID = "PROJECT-DEMO-001"

OBJECTS = [
    "DB-01",
    "DB-02",
    "DB-03",
    "DB-04"
]

evidence = (
    load(
        ROOT / "p8_08_scope_evidence.json"
    )
    + load(
        ROOT / "p8_08_verified_facts.json"
    )
)

expected_result = load(
    ROOT / "p8_08_assessment_result.json"
)

old_knowledge = next(
    item for item in baseline.units

    if item["knowledge_id"] == "MIPE-DEMO-001"
    and item["version"] == "0.1.0"
)

new_knowledge = next(
    item for item in database.units

    if item["knowledge_id"] == "MIPE-DEMO-001"
    and item["version"] == "0.1.0"
)

# 继续使用固定、已绑定的规则版本，
# 不允许检索器自行选择执行规则。

old_engine = RuleEngine(
    old_knowledge
)

new_engine = RuleEngine(
    new_knowledge
)

old_result = old_engine.evaluate(
    PROJECT_ID,
    OBJECTS,
    evidence,
    inventory_complete=True
)

new_result = new_engine.evaluate(
    PROJECT_ID,
    OBJECTS,
    evidence,
    inventory_complete=True
)

check(
    "T13 Rule assessment regression",
    old_result == new_result
    and new_result == expected_result
    and new_result["status"] == "UNKNOWN"
    and len(
        new_result["confirmed_defects"]
    ) == 1
)


# ==========================================
# 14. 报告回归
# ==========================================

question = (
    "请分析数据库存储保密性核查结果。"
)

old_context = build_context(
    question,
    old_knowledge,
    old_result,
    evidence
)

new_context = build_context(
    question,
    new_knowledge,
    new_result,
    evidence
)

old_report = render_report(
    old_context
)

new_report = render_report(
    new_context
)

check(
    "T14 Deterministic report regression",
    old_context == new_context
    and old_report == new_report
)

(ROOT / "p10_07_assessment_report.md").write_text(
    new_report,
    encoding="utf-8"
)


# ==========================================
# 15. 保存实验结果
# ==========================================

result = {
    "experiment": "P10-06-07",

    "original_backend":
        "In-memory BGE",

    "new_backend":
        "PostgreSQL+pgvector",

    "embedding_model":
        database.identity["embedding_model"],

    "encoder_sha256":
        database.identity["encoder_sha256"],

    "knowledge_count":
        len(database.units),

    "embedding_shape":
        list(database.embedding_shape),

    "document_reencoding":
        False,

    "query_encoding":
        True,

    "query_count":
        len(all_queries),

    "target_query_count":
        len(queries),

    "target_hit1_count":
        hit1_count,

    "target_hit1":
        hit1_count / len(queries),

    "ranking_consistency_count":
        sum(ranking_results),

    "dense_max_absolute_error":
        dense_max_error,

    "bm25_max_absolute_error":
        sparse_max_error,

    "rrf_max_absolute_error":
        rrf_max_error,

    "filter_cases":
        len(filter_cases),

    "assessment_status":
        new_result["status"],

    "confirmed_defects":
        len(new_result["confirmed_defects"]),

    "rule_regression":
        "PASS",

    "report_regression":
        "PASS",

    "comparisons":
        comparisons,

    "total_tests":
        len(records),

    "passed_tests":
        sum(
            row["passed"]
            for row in records
        ),

    "tests":
        records,

    "status":
        "PASS"
}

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
# 16. 输出汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P10-06-07")

print(
    "Knowledge backend:",
    "PostgreSQL"
)

print(
    "Dense backend:",
    "pgvector"
)

print("Sparse backend: BM25")
print("Fusion: RRF")

print(
    "Knowledge units:",
    len(database.units)
)

print(
    "Persisted embedding shape:",
    database.embedding_shape
)

print("Document re-encoding: NO")

print(
    "Target Hit@1:",
    f"{hit1_count}/{len(queries)}"
)

print(
    "Ranking consistency:",
    f"{sum(ranking_results)}/{len(all_queries)}"
)

print(
    "Dense maximum error:",
    dense_max_error
)

print(
    "BM25 maximum error:",
    sparse_max_error
)

print(
    "RRF maximum error:",
    rrf_max_error
)

print(
    "Filter cases:",
    sum(filter_results),
    "/",
    len(filter_cases)
)

print(
    "Assessment status:",
    new_result["status"]
)

print(
    "Confirmed defects:",
    len(new_result["confirmed_defects"])
)

print("Rule regression: PASS")
print("Report regression: PASS")

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("Results saved:", OUTPUT)

print("P10-06-07 Retrieval migration: PASS")
