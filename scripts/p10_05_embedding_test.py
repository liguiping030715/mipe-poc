
import os
import re
import json
import getpass

from pathlib import Path

import numpy as np
import psycopg

from pgvector.psycopg import register_vector
from psycopg.errors import ForeignKeyViolation

from src.pg_knowledge_store import (
    PostgreSQLKnowledgeStore,
    content_hash
)

from src.knowledge_retriever import (
    KnowledgeRetriever
)

from src.pg_embedding_store import (
    PostgreSQLEmbeddingStore,
    EmbeddingIntegrityError,
    build_identity,
    vector_hash,
    MODEL_PATH
)


# ==========================================
# 1. 实验配置
# ==========================================

ROOT = Path("results")

OUTPUT = ROOT / "p10_05_embedding_test.json"

IDENTITY_OUTPUT = ROOT / (
    "p10_05_encoder_identity.json"
)

EXPECTED_COUNT = 6

DIMENSION = 512

password = getpass.getpass(
    "PostgreSQL password: "
)

records = []


def connect():

    conn = psycopg.connect(
        host="127.0.0.1",
        port=int(
            os.getenv("MIPE_PG_PORT", "5432")
        ),
        dbname="mipe_knowledge",
        user="mipe_app",
        password=password,
        connect_timeout=10
    )

    try:

        register_vector(conn)

    except Exception:

        conn.close()
        raise

    return conn


def load_json(path):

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


class RollbackProbe(Exception):
    pass


# ==========================================
# 2. 检查迁移结果及读取知识库
# ==========================================

previous = load_json(
    ROOT / "p10_03_04_migration.json"
)

if previous["status"] != "PASS":

    raise RuntimeError(
        "Knowledge migration not verified"
    )

manifest = load_json(
    "knowledge_base/demo_units.json"
)

with connect() as conn:

    knowledge_store = PostgreSQLKnowledgeStore(
        conn
    )

    units = [
        knowledge_store.get(
            item["knowledge_id"],
            item["version"]
        )
        for item in manifest
    ]

    count = knowledge_store.count()

check(
    "T01 PostgreSQL knowledge retrieval",
    count == EXPECTED_COUNT
    and units == manifest
)


# ==========================================
# 3. 加载真实BGE模型并编码
# ==========================================

print("\nLoading original BGE retriever...")

retriever = KnowledgeRetriever(
    units,
    model_path=str(MODEL_PATH)
)

check(
    "T02 Local BGE model loaded",
    retriever.model.training is False
    and next(
        retriever.model.parameters()
    ).device.type == "cpu"
)

vectors = (
    retriever.vectors
    .detach()
    .cpu()
    .numpy()
    .astype(np.float32)
)

check(
    "T03 Real embedding matrix",
    vectors.shape == (
        EXPECTED_COUNT,
        DIMENSION
    )
)

norms = np.linalg.norm(
    vectors,
    axis=1
)

check(
    "T04 Finite nonzero embeddings",
    np.isfinite(vectors).all()
    and np.all(norms > 0)
)

check(
    "T05 L2 normalization",
    np.allclose(
        norms,
        1.0,
        rtol=0.0,
        atol=1e-6
    )
)

print("Vector norms:", norms.tolist())


# ==========================================
# 4. 生成模型及编码指纹
# ==========================================

identity = build_identity()

check(
    "T06 Model and encoder fingerprints",
    bool(identity["model_files"])
    and all(
        re.fullmatch(
            r"[0-9a-f]{64}",
            identity[field]
        )
        for field in [
            "model_sha256",
            "encoder_sha256"
        ]
    )
)

print(
    "Model fingerprint:",
    identity["model_sha256"]
)

print(
    "Encoder fingerprint:",
    identity["encoder_sha256"]
)


# ==========================================
# 5. 真实向量持久化
# ==========================================

insert_records = []

with connect() as conn:

    store = PostgreSQLEmbeddingStore(
        conn,
        identity
    )

    store.initialize()

    print("\nPersisting BGE embeddings...")

    for item, vector in zip(
        units,
        vectors
    ):

        status = store.insert(
            item,
            vector
        )

        insert_records.append({
            "knowledge_id":
                item["knowledge_id"],

            "version":
                item["version"],

            "status":
                status,

            "content_sha256":
                content_hash(item),

            "embedding_sha256":
                vector_hash(vector)
        })

        print(
            item["knowledge_id"],
            "|",
            status
        )

    check(
        "T07 Persistent embedding insertion",
        store.count() == EXPECTED_COUNT
    )

    # ======================================
    # 6. 向量严格无损恢复
    # ======================================

    restored = store.load_all(units)

    maximum_error = float(
        np.max(
            np.abs(restored - vectors)
        )
    )

    check(
        "T08 Exact float32 round-trip",
        restored.shape == vectors.shape
        and np.array_equal(
            restored,
            vectors
        )
        and maximum_error == 0.0
    )

    print(
        "Maximum absolute error:",
        maximum_error
    )

    # ======================================
    # 7. 知识及向量关联检查
    # ======================================

    with conn.cursor() as cur:

        cur.execute("""
            SELECT
                e.knowledge_id,
                e.version,
                e.content_sha256,
                k.content_sha256,
                e.model_sha256,
                e.embedding_sha256

            FROM mipe.knowledge_embeddings e

            JOIN mipe.knowledge_units k

            ON e.knowledge_id = k.knowledge_id
            AND e.version = k.version

            WHERE e.encoder_sha256 = %s

            ORDER BY e.knowledge_id, e.version
        """, (
            identity["encoder_sha256"],
        ))

        linked_rows = cur.fetchall()

    expected = {
        (
            item["knowledge_id"],
            item["version"]
        ): (
            content_hash(item),
            vector_hash(vector)
        )
        for item, vector in zip(
            units,
            vectors
        )
    }

    linkage_ok = (
        len(linked_rows) == EXPECTED_COUNT
        and all(
            (kid, ver) in expected

            and embedding_content_sha
                == knowledge_content_sha

            and knowledge_content_sha
                == expected[(kid, ver)][0]

            and model_sha
                == identity["model_sha256"]

            and embedding_sha
                == expected[(kid, ver)][1]

            for (
                kid,
                ver,
                embedding_content_sha,
                knowledge_content_sha,
                model_sha,
                embedding_sha
            ) in linked_rows
        )
    )

    check(
        "T09 Knowledge embedding linkage",
        linkage_ok
    )

    # ======================================
    # 8. 重复入库
    # ======================================

    duplicate_results = [
        store.insert(item, vector)
        for item, vector in zip(
            units,
            vectors
        )
    ]

    check(
        "T10 Idempotent embedding insertion",
        all(
            status == "ALREADY_EXISTS"
            for status in duplicate_results
        )
        and store.count() == EXPECTED_COUNT
    )

    # ======================================
    # 9. 外键负向测试
    # ======================================

    first = units[0]

    fk_rejected = False

    try:

        with conn.transaction():

            with conn.cursor() as cur:

                cur.execute("""
                    INSERT INTO
                    mipe.knowledge_embeddings (
                        knowledge_id,
                        version,
                        embedding_model,
                        model_sha256,
                        encoder_sha256,
                        content_sha256,
                        embedding,
                        embedding_sha256
                    )

                    SELECT
                        'MIPE-NONEXISTENT-FK-TEST',
                        version,
                        embedding_model,
                        model_sha256,
                        encoder_sha256,
                        content_sha256,
                        embedding,
                        embedding_sha256

                    FROM mipe.knowledge_embeddings

                    WHERE knowledge_id = %s
                    AND version = %s
                    AND encoder_sha256 = %s
                """, (
                    first["knowledge_id"],
                    first["version"],
                    identity["encoder_sha256"]
                ))

    except ForeignKeyViolation:

        fk_rejected = True

    check(
        "T11 Invalid knowledge foreign key rejected",
        fk_rejected
        and store.count() == EXPECTED_COUNT
    )

    # ======================================
    # 10. 指纹篡改负向测试
    # ======================================

    tamper_detected = False

    try:

        with conn.transaction():

            with conn.cursor() as cur:

                cur.execute("""
                    UPDATE mipe.knowledge_embeddings

                    SET embedding_sha256 = %s

                    WHERE knowledge_id = %s
                    AND version = %s
                    AND encoder_sha256 = %s
                """, (
                    "0" * 64,
                    first["knowledge_id"],
                    first["version"],
                    identity["encoder_sha256"]
                ))

            try:

                store.get(first)

            except EmbeddingIntegrityError:

                tamper_detected = True

            # 强制回滚测试修改
            raise RollbackProbe()

    except RollbackProbe:

        pass

    check(
        "T12 Embedding hash tampering detected",
        tamper_detected

        and np.array_equal(
            store.get(first),
            vectors[0]
        )
    )

    # 正常退出后提交事务


# ==========================================
# 11. 重新连接验证持久化
# ==========================================

# 释放BGE模型对象
# 重新读取向量不需要再次运行编码器

del retriever

with connect() as conn:

    store = PostgreSQLEmbeddingStore(
        conn,
        identity
    )

    persisted = store.load_all(units)

    check(
        "T13 Persistent reload without encoding",
        store.count() == EXPECTED_COUNT

        and np.array_equal(
            persisted,
            vectors
        )
    )

    # ======================================
    # 12. 独立计算全部36组余弦距离
    # ======================================

    original64 = vectors.astype(
        np.float64
    )

    normalized = (
        original64
        / np.linalg.norm(
            original64,
            axis=1,
            keepdims=True
        )
    )

    expected_similarity = (
        normalized @ normalized.T
    )

    expected_distance = (
        1.0 - expected_similarity
    )

    keys = {
        (
            item["knowledge_id"],
            item["version"]
        ): i

        for i, item in enumerate(units)
    }

    actual_distance = np.full(
        (EXPECTED_COUNT, EXPECTED_COUNT),
        np.nan,
        dtype=np.float64
    )

    for i, query_vector in enumerate(
        vectors
    ):

        hits = store.cosine_search(
            query_vector
        )

        if len(hits) != EXPECTED_COUNT:

            raise RuntimeError(
                "Unexpected retrieval count"
            )

        for hit in hits:

            j = keys[
                (
                    hit["knowledge_id"],
                    hit["version"]
                )
            ]

            actual_distance[i, j] = (
                hit["distance"]
            )

    cosine_max_error = float(
        np.max(
            np.abs(
                actual_distance
                - expected_distance
            )
        )
    )

    check(
        "T14 PostgreSQL cosine correctness",
        np.isfinite(actual_distance).all()

        and np.allclose(
            actual_distance,
            expected_distance,
            rtol=0.0,
            atol=1e-5
        )
    )

    print(
        "Cosine maximum absolute error:",
        cosine_max_error
    )


# ==========================================
# 13. 保存实验结果
# ==========================================

ROOT.mkdir(
    parents=True,
    exist_ok=True
)

IDENTITY_OUTPUT.write_text(
    json.dumps(
        identity,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    ),
    encoding="utf-8"
)

inserted_count = sum(
    item["status"] == "INSERTED"
    for item in insert_records
)

existing_count = sum(
    item["status"] == "ALREADY_EXISTS"
    for item in insert_records
)

result = {
    "experiment": "P10-05",

    "database_backend":
        "PostgreSQL+pgvector",

    "target_table":
        "mipe.knowledge_embeddings",

    "embedding_model":
        identity["embedding_model"],

    "model_sha256":
        identity["model_sha256"],

    "encoder_sha256":
        identity["encoder_sha256"],

    "knowledge_count":
        EXPECTED_COUNT,

    "embedding_count":
        len(persisted),

    "embedding_shape":
        list(persisted.shape),

    "embedding_dimension":
        DIMENSION,

    "embedding_dtype":
        "float32",

    "embedding_elements":
        int(persisted.size),

    "vector_norms":
        norms.tolist(),

    "inserted_count":
        inserted_count,

    "already_exists_count":
        existing_count,

    "roundtrip_max_absolute_error":
        maximum_error,

    "cosine_pairs":
        EXPECTED_COUNT ** 2,

    "cosine_max_absolute_error":
        cosine_max_error,

    "cosine_absolute_tolerance":
        1e-5,

    "expected_cosine_distance":
        expected_distance.tolist(),

    "database_cosine_distance":
        actual_distance.tolist(),

    "insert_records":
        insert_records,

    "persistent_reload":
        True,

    "total_tests":
        len(records),

    "passed_tests":
        sum(
            item["passed"]
            for item in records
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
# 14. 输出实验汇总
# ==========================================

print("\n" + "=" * 60)

print("Experiment: P10-05")

print(
    "Embedding model:",
    identity["embedding_model"]
)

print("Database: PostgreSQL+pgvector")

print(
    "Knowledge units:",
    EXPECTED_COUNT
)

print(
    "Embedding shape:",
    persisted.shape
)

print(
    "Embedding elements:",
    persisted.size
)

print("Inserted:", inserted_count)

print("Already exists:", existing_count)

print(
    "Round-trip maximum error:",
    maximum_error
)

print(
    "Cosine pairs:",
    EXPECTED_COUNT ** 2
)

print(
    "Cosine maximum error:",
    cosine_max_error
)

print(
    "Persistent reload without encoding: PASS"
)

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("Results saved:", OUTPUT)

print("P10-05 Embedding persistence: PASS")
