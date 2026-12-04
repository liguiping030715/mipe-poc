
import json
import math
import getpass
import os

from pathlib import Path
from importlib.metadata import version

import numpy as np
import psycopg

from psycopg.types.json import Jsonb
from pgvector.psycopg import register_vector


# ==================================================
# 1. 数据库配置
# ==================================================

HOST = "127.0.0.1"
PORT = int(os.getenv("MIPE_PG_PORT", "5432"))
DATABASE = "mipe_knowledge"
USER = "mipe_app"

DIMENSION = 512

OUTPUT = Path(
    "results/p10_01_02_postgres_test.json"
)

password = getpass.getpass(
    "PostgreSQL password: "
)

records = []


# ==================================================
# 2. 公共工具函数
# ==================================================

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


def connect():

    return psycopg.connect(
        host=HOST,
        port=PORT,
        dbname=DATABASE,
        user=USER,
        password=password,
        connect_timeout=10
    )


def vector_to_numpy(value):
    """
    兼容不同版本pgvector-python返回的向量类型。

    支持：
    1. pgvector.Vector
    2. numpy.ndarray
    3. list / tuple
    4. PostgreSQL文本形式的向量
    """

    if hasattr(value, "to_numpy"):

        value = value.to_numpy()

    elif hasattr(value, "to_list"):

        value = value.to_list()

    elif isinstance(value, str):

        value = json.loads(value)

    return np.asarray(
        value,
        dtype=np.float32
    )


# ==================================================
# 3. 实际连接PostgreSQL
# ==================================================

with connect() as conn:

    register_vector(conn)

    with conn.cursor() as cur:

        # ------------------------------------------
        # T01: 数据库连接
        # ------------------------------------------

        cur.execute("""
            SELECT
                current_database(),
                current_user,
                current_setting('server_version')
        """)

        database, username, pg_version = (
            cur.fetchone()
        )

        print("\nDatabase:", database)
        print("User:", username)
        print("PostgreSQL:", pg_version)

        check(
            "T01 PostgreSQL connection",
            database == DATABASE
            and username == USER
        )

        # ------------------------------------------
        # T02: 应用账户权限
        # ------------------------------------------

        cur.execute("""
            SELECT
                rolsuper,
                rolcreatedb,
                rolcreaterole
            FROM pg_roles
            WHERE rolname = current_user
        """)

        permissions = cur.fetchone()

        check(
            "T02 Restricted application account",
            permissions == (False, False, False)
        )

        # ------------------------------------------
        # T03: pgvector扩展
        # ------------------------------------------

        cur.execute("""
            SELECT extversion
            FROM pg_extension
            WHERE extname = 'vector'
        """)

        extension = cur.fetchone()

        check(
            "T03 pgvector extension",
            extension is not None
        )

        vector_version = extension[0]

        print("pgvector:", vector_version)

        print(
            "pgvector Python:",
            version("pgvector")
        )

        print(
            "Psycopg:",
            version("psycopg")
        )

        # ------------------------------------------
        # T04: JSONB及512维向量表
        # ------------------------------------------

        cur.execute("""
            CREATE TEMP TABLE mipe_vector_test (

                knowledge_id TEXT PRIMARY KEY,

                content JSONB NOT NULL,

                embedding vector(512) NOT NULL

            ) ON COMMIT DROP
        """)

        check(
            "T04 JSONB and vector table creation",
            True
        )

        # ==========================================
        # 4. 构造已知512维向量
        # ==========================================

        v1 = np.zeros(
            DIMENSION,
            dtype=np.float32
        )

        v2 = np.zeros(
            DIMENSION,
            dtype=np.float32
        )

        v3 = np.zeros(
            DIMENSION,
            dtype=np.float32
        )

        v1[0] = 1.0
        v2[1] = 1.0
        v3[0] = -1.0

        items = [
            (
                "TEST-001",
                {"name": "存储保密性"},
                v1
            ),
            (
                "TEST-002",
                {"name": "身份鉴别"},
                v2
            ),
            (
                "TEST-003",
                {"name": "数据完整性"},
                v3
            )
        ]

        original_vectors = {
            kid: embedding
            for kid, content, embedding in items
        }

        original_contents = {
            kid: content
            for kid, content, embedding in items
        }

        # ------------------------------------------
        # T05: 向量实际写入
        # ------------------------------------------

        for kid, content, embedding in items:

            cur.execute("""
                INSERT INTO mipe_vector_test (
                    knowledge_id,
                    content,
                    embedding
                )
                VALUES (%s, %s, %s)
            """, (
                kid,
                Jsonb(content),
                embedding
            ))

        cur.execute("""
            SELECT COUNT(*)
            FROM mipe_vector_test
        """)

        count = cur.fetchone()[0]

        check(
            "T05 Vector insertion",
            count == len(items)
        )

        # ------------------------------------------
        # T06: JSONB无损读取
        # ------------------------------------------

        cur.execute("""
            SELECT
                knowledge_id,
                content
            FROM mipe_vector_test
            ORDER BY knowledge_id
        """)

        content_rows = cur.fetchall()

        restored_contents = {
            kid: content
            for kid, content in content_rows
        }

        check(
            "T06 JSONB retrieval",
            restored_contents == original_contents
        )

        # ==========================================
        # 5. 向量读取及新版接口兼容
        # ==========================================

        cur.execute("""
            SELECT
                knowledge_id,
                vector_dims(embedding),
                embedding
            FROM mipe_vector_test
            ORDER BY knowledge_id
        """)

        vector_rows = cur.fetchall()

        restored_vectors = {}
        dimension_results = []
        roundtrip_results = []

        print("\nVector round-trip diagnostics:")

        for kid, dimensions, raw_vector in vector_rows:

            print("\nKnowledge ID:", kid)

            print(
                "Returned vector type:",
                type(raw_vector)
            )

            # 核心修复：
            # 将新版pgvector.Vector统一转换为NumPy数组
            restored = vector_to_numpy(
                raw_vector
            )

            original = original_vectors[kid]

            restored_vectors[kid] = restored

            print(
                "Original shape:",
                original.shape
            )

            print(
                "Restored shape:",
                restored.shape
            )

            print(
                "Restored dtype:",
                restored.dtype
            )

            dimension_ok = (
                dimensions == DIMENSION
                and restored.shape == (DIMENSION,)
            )

            dimension_results.append(
                dimension_ok
            )

            if restored.shape == original.shape:

                max_error = float(
                    np.max(
                        np.abs(
                            restored - original
                        )
                    )
                )

                exact_equal = np.array_equal(
                    restored,
                    original
                )

            else:

                max_error = None
                exact_equal = False

            print(
                "Maximum absolute error:",
                max_error
            )

            print(
                "Exact equality:",
                exact_equal
            )

            roundtrip_results.append({
                "knowledge_id": kid,
                "returned_type": str(
                    type(raw_vector)
                ),
                "dimension": int(dimensions),
                "restored_shape": list(
                    restored.shape
                ),
                "dtype": str(
                    restored.dtype
                ),
                "maximum_absolute_error":
                    max_error,
                "exact_equal":
                    bool(exact_equal)
            })

        # ------------------------------------------
        # T07: 512维向量检查
        # ------------------------------------------

        check(
            "T07 Vector dimension",
            len(vector_rows) == len(items)
            and all(dimension_results)
        )

        # ------------------------------------------
        # T08: 向量无损读取检查
        # ------------------------------------------

        check(
            "T08 Vector round-trip",
            set(restored_vectors)
            == set(original_vectors)

            and all(
                row["exact_equal"]
                and row["maximum_absolute_error"] == 0.0
                for row in roundtrip_results
            )
        )

        # ==========================================
        # 6. 实际数据库向量检索
        # ==========================================

        cur.execute("""
            SELECT
                knowledge_id,
                embedding <=> %s AS distance
            FROM mipe_vector_test
            ORDER BY distance, knowledge_id
        """, (v1,))

        rows = cur.fetchall()

        print("\nVector retrieval results:")

        for kid, distance in rows:

            print(
                kid,
                "| Cosine distance:",
                distance
            )

        expected_ids = [
            "TEST-001",
            "TEST-002",
            "TEST-003"
        ]

        expected_distances = [
            0.0,
            1.0,
            2.0
        ]

        actual_ids = [
            row[0]
            for row in rows
        ]

        # ------------------------------------------
        # T09: 精确向量排序
        # ------------------------------------------

        check(
            "T09 Exact vector ranking",
            actual_ids == expected_ids
        )

        # ------------------------------------------
        # T10: 余弦距离正确性
        # ------------------------------------------

        check(
            "T10 Cosine distance correctness",
            len(rows) == len(expected_distances)
            and all(
                math.isclose(
                    float(row[1]),
                    expected,
                    rel_tol=0.0,
                    abs_tol=1e-6
                )
                for row, expected in zip(
                    rows,
                    expected_distances
                )
            )
        )

    # ==============================================
    # 7. 临时表事务清理
    # ==============================================

    conn.commit()

    with conn.cursor() as cur:

        cur.execute("""
            SELECT to_regclass(
                'pg_temp.mipe_vector_test'
            )
        """)

        # ------------------------------------------
        # T11: 验证事务提交后临时表被删除
        # ------------------------------------------

        check(
            "T11 Temporary table cleanup",
            cur.fetchone()[0] is None
        )


# ==================================================
# 8. 保存实验结果
# ==================================================

result = {
    "experiment": "P10-01-02",

    "database_backend": "PostgreSQL",

    "postgresql_version": pg_version,

    "pgvector_extension_version":
        vector_version,

    "psycopg_version":
        version("psycopg"),

    "pgvector_python_version":
        version("pgvector"),

    "database": DATABASE,

    "application_user": USER,

    "host": HOST,

    "port": PORT,

    "vector_dimension": DIMENSION,

    "storage_type": "JSONB+vector(512)",

    "distance_metric": "cosine",

    "test_data_type": "synthetic_vectors",

    "vector_count": len(items),

    "roundtrip_results": roundtrip_results,

    "maximum_absolute_error": max(
        row["maximum_absolute_error"]
        for row in roundtrip_results
    ),

    "retrieval_results": [
        {
            "knowledge_id": kid,
            "distance": float(distance)
        }
        for kid, distance in rows
    ],

    "tests": records,

    "total_tests": len(records),

    "passed_tests": sum(
        record["passed"]
        for record in records
    ),

    "status": "PASS"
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


# ==================================================
# 9. 实验汇总
# ==================================================

print("\n" + "=" * 60)

print("Experiment: P10-01-02")

print("Database:", DATABASE)

print("PostgreSQL:", pg_version)

print("pgvector:", vector_version)

print(
    "pgvector Python:",
    version("pgvector")
)

print("Vector dimension:", DIMENSION)

print("Vector count:", len(items))

print(
    "Maximum absolute error:",
    result["maximum_absolute_error"]
)

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("Results saved:", OUTPUT)

print("P10-01-02 PostgreSQL environment: PASS")
