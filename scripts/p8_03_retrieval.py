
import json
import sqlite3
import hashlib

from pathlib import Path
from contextlib import closing

from src.knowledge_store import KnowledgeStore
from src.knowledge_retriever import KnowledgeRetriever

corpus_path = Path(
    "knowledge_base/demo_units.json"
)

manifest = json.loads(
    corpus_path.read_text(encoding="utf-8")
)

# 固定知识版本，防止检索时混入历史版本
with closing(
    sqlite3.connect(
        "knowledge_base/mipe_knowledge.db"
    )
) as conn:

    store = KnowledgeStore(conn)

    units = [
        store.get(
            item["knowledge_id"],
            item["version"]
        )
        for item in manifest
    ]

assert units == manifest

retriever = KnowledgeRetriever(units)

# 预先固定人工设计的测试问题及预期知识编号
cases = [
    (
        "数据库的重要数据存储保密性如何核查？",
        "MIPE-DEMO-001"
    ),
    (
        "怎样防止网络通信中的业务信息被明文读取？",
        "MIPE-DEMO-002"
    ),
    (
        "如何验证登录服务器的用户身份？",
        "MIPE-DEMO-003"
    ),
    (
        "怎样发现重要业务数据被非法篡改？",
        "MIPE-DEMO-004"
    ),
    (
        "机房出入口如何核查人员身份认证？",
        "MIPE-DEMO-005"
    ),
    (
        "如何检查密钥生成、更新和销毁的管理制度？",
        "MIPE-DEMO-006"
    )
]

records = []

for query, expected in cases:

    print("\n" + "=" * 60)
    print("Query:", query)
    print("Expected:", expected)

    hits = retriever.search(
        query,
        top_k=3
    )

    ids = [
        item["knowledge_id"]
        for item in hits
    ]

    assert len(ids) == 3
    assert len(set(ids)) == len(ids)

    rankings = []

    for rank, item in enumerate(hits, 1):

        print(
            f"Rank {rank}:",
            item["knowledge_id"],
            item["knowledge"]["assessment_item"]["name"]
        )

        print(
            "BM25 rank:", item["bm25_rank"],
            "| Dense rank:", item["dense_rank"],
            "| RRF:", round(item["rrf_score"], 6)
        )

        rankings.append({
            "knowledge_id": item["knowledge_id"],
            "version": item["version"],
            "bm25_score": item["bm25_score"],
            "bm25_rank": item["bm25_rank"],
            "dense_score": item["dense_score"],
            "dense_rank": item["dense_rank"],
            "rrf_score": item["rrf_score"]
        })

    records.append({
        "query": query,
        "expected": expected,
        "top1_hit": ids[0] == expected,
        "top3_hit": expected in ids,
        "rankings": rankings
    })

# 结构化过滤测试
filtered = retriever.search(
    "身份鉴别",
    top_k=3,
    domain="物理和环境安全"
)

assert filtered

assert all(
    item["knowledge"]["assessment_item"]["domain"]
    == "物理和环境安全"
    for item in filtered
)

assert filtered[0]["knowledge_id"] == (
    "MIPE-DEMO-005"
)

print("\nDomain filter: PASS")

filtered = retriever.search(
    "密码保护",
    object_type="database"
)

assert len(filtered) == 1

assert filtered[0]["knowledge_id"] == (
    "MIPE-DEMO-001"
)

print("Object type filter: PASS")

assert retriever.search(
    "密码技术",
    domain="不存在的测评层面"
) == []

print("Empty candidate handling: PASS")

# 记录Embedding模型权重文件的指纹
weight_path = Path(
    "models/base/bge-small-zh-v1.5/model.safetensors"
)

with weight_path.open("rb") as f:
    model_hash = hashlib.file_digest(
        f, "sha256"
    ).hexdigest()

total = len(records)

top1 = sum(
    item["top1_hit"]
    for item in records
)

top3 = sum(
    item["top3_hit"]
    for item in records
)

result = {
    "experiment": "P8-03",
    "embedding_model": "BAAI/bge-small-zh-v1.5",
    "embedding_model_sha256": model_hash,
    "embedding_dimension": 512,
    "corpus_size": len(units),
    "corpus_sha256": hashlib.sha256(
        corpus_path.read_bytes()
    ).hexdigest(),
    "retrieval_method": "BM25+BGE+RRF",
    "rrf_k": 60,
    "total_queries": total,
    "hit_at_1": top1 / total,
    "hit_at_3": top3 / total,
    "domain_filter": "PASS",
    "object_filter": "PASS",
    "empty_candidate_handling": "PASS",
    "records": records,
    "status": (
        "PASS"
        if top3 == total
        else "REVIEW_REQUIRED"
    )
}

Path("results/p8_03_retrieval.json").write_text(
    json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("Knowledge units:", len(units))
print("Queries:", total)
print(f"Hit@1: {top1}/{total}")
print(f"Hit@3: {top3}/{total}")
print("P8-03 Hybrid retrieval:", result["status"])
