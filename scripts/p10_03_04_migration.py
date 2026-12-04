
import os
import json
import sqlite3
import getpass

from copy import deepcopy
from pathlib import Path
from contextlib import closing

import psycopg

from psycopg.errors import CheckViolation

from src.knowledge_store import KnowledgeStore

from src.pg_knowledge_store import (
    PostgreSQLKnowledgeStore,
    KnowledgeConflictError,
    KnowledgeIntegrityError,
    content_hash
)


# ==================================================
# 1. 实验配置
# ==================================================

HOST = "127.0.0.1"

PORT = int(
    os.getenv("MIPE_PG_PORT", "5432")
)

DATABASE = "mipe_knowledge"
USER = "mipe_app"

SOURCE_DB = Path(
    "knowledge_base/mipe_knowledge.db"
)

MANIFEST = Path(
    "knowledge_base/demo_units.json"
)

RESULTS = Path("results")

OUTPUT = RESULTS / (
    "p10_03_04_migration.json"
)

EXPECTED_COUNT = 6

records = []

password = getpass.getpass(
    "PostgreSQL password: "
)


# ==================================================
# 2. 公共函数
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


def load_json(path):

    return Path(path).read_text(
        encoding="utf-8"
    )


def expect_rejection(
    name,
    action,
    exception_type
):

    rejected = False

    try:

        action()

    except exception_type:

        rejected = True

    check(name, rejected)


class RollbackProbe(Exception):
    pass


# ==================================================
# 3. 检查前置数据库验收结果
# ==================================================

previous = json.loads(
    load_json(
        RESULTS /
        "p10_01_02_postgres_test.json"
    )
)

check(
    "T01 Previous PostgreSQL verification",
    previous["status"] == "PASS"
    and previous["passed_tests"] == 11
    and previous["vector_dimension"] == 512
)


# ==================================================
# 4. 读取原SQLite知识库
# ==================================================

if not SOURCE_DB.is_file():

    raise FileNotFoundError(SOURCE_DB)

manifest = json.loads(
    load_json(MANIFEST)
)

# 原SQLite数据库以只读方式打开

sqlite_uri = (
    SOURCE_DB.resolve().as_uri()
    + "?mode=ro"
)

with closing(
    sqlite3.connect(
        sqlite_uri,
        uri=True
    )
) as sqlite_conn:

    sqlite_store = KnowledgeStore(
        sqlite_conn
    )

    units = [
        sqlite_store.get(
            item["knowledge_id"],
            item["version"]
        )
        for item in manifest
    ]

    source_count = sqlite_store.count()


expected_keys = {
    (
        item["knowledge_id"],
        item["version"]
    )
    for item in units
}

check(
    "T02 SQLite source count",
    source_count == EXPECTED_COUNT
    and len(units) == EXPECTED_COUNT
    and len(expected_keys) == EXPECTED_COUNT
)

check(
    "T03 SQLite knowledge integrity",
    units == manifest
)

source_hashes = {
    (
        item["knowledge_id"],
        item["version"]
    ): content_hash(item)
    for item in units
}

print("\nSource knowledge units:")

for item in units:

    print(
        item["knowledge_id"],
        item["version"],
        item["assessment_item"]["name"]
    )


# ==================================================
# 5. 创建PostgreSQL知识表及事务迁移
# ==================================================

migration_records = []

with connect() as conn:

    store = PostgreSQLKnowledgeStore(
        conn
    )

    store.initialize()

    with conn.cursor() as cur:

        cur.execute("""
            SELECT to_regclass(
                'mipe.knowledge_units'
            )
        """)

        table = cur.fetchone()[0]

    check(
        "T04 PostgreSQL knowledge table",
        table is not None
    )

    print(
        "\nMigrating knowledge units..."
    )

    for knowledge in units:

        status = store.insert(
            knowledge
        )

        row = {
            "knowledge_id":
                knowledge["knowledge_id"],
            "version":
                knowledge["version"],
            "status":
                status,
            "content_sha256":
                content_hash(knowledge)
        }

        migration_records.append(row)

        print(
            row["knowledge_id"],
            "|",
            status
        )

    # ==============================================
    # 6. 检查迁移后知识数量和版本
    # ==============================================

    check(
        "T05 Migrated knowledge count and keys",
        store.count() == EXPECTED_COUNT
        and set(store.list_keys()) == expected_keys
    )

    # ==============================================
    # 7. 检查JSONB内容无损迁移
    # ==============================================

    restored = [
        store.get(
            item["knowledge_id"],
            item["version"]
        )
        for item in units
    ]

    restored_hashes = {
        (
            item["knowledge_id"],
            item["version"]
        ): content_hash(item)
        for item in restored
    }

    check(
        "T06 Lossless knowledge migration",
        restored == units
        and restored_hashes == source_hashes
    )

    # ==============================================
    # 8. 分类检索验证
    # ==============================================

    domain_results = []

    domains = sorted({
        item["assessment_item"]["domain"]
        for item in units
    })

    for domain in domains:

        expected = sorted([
            item["knowledge_id"]
            for item in units
            if item["assessment_item"]["domain"]
            == domain
        ])

        actual = sorted([
            item["knowledge_id"]
            for item in store.query_by_domain(domain)
        ])

        domain_results.append(
            actual == expected
        )

    object_results = []

    object_types = sorted({
        item["assessment_item"]["object_type"]
        for item in units
    })

    for object_type in object_types:

        expected = sorted([
            item["knowledge_id"]
            for item in units

            if item["assessment_item"]["object_type"]
            == object_type
        ])

        actual = sorted([
            item["knowledge_id"]
            for item in store.query_by_object_type(
                object_type
            )
        ])

        object_results.append(
            actual == expected
        )

    check(
        "T07 Domain and object filtering",
        all(domain_results)
        and all(object_results)
        and store.query_by_domain(
            "NONEXISTENT-DOMAIN"
        ) == []
    )

    # ==============================================
    # 9. 重复入库幂等性
    # ==============================================

    duplicate_results = [
        store.insert(item)
        for item in units
    ]

    check(
        "T08 Idempotent insertion",
        all(
            status == "ALREADY_EXISTS"
            for status in duplicate_results
        )
        and store.count() == EXPECTED_COUNT
    )

    # ==============================================
    # 10. 相同版本内容冲突检查
    # ==============================================

    conflict = deepcopy(units[0])

    conflict["remediation"].append(
        "仅用于数据库版本冲突负向测试。"
    )

    expect_rejection(
        "T09 Version conflict rejected",
        lambda: store.insert(conflict),
        KnowledgeConflictError
    )

    # ==============================================
    # 11. 数据库级生产状态约束
    # ==============================================

    first = units[0]

    production_rejected = False

    try:

        # 当前事务中的独立保存点
        with conn.transaction():

            with conn.cursor() as cur:

                cur.execute("""
                    UPDATE mipe.knowledge_units

                    SET production_enabled = TRUE

                    WHERE knowledge_id = %s
                    AND version = %s

                """, (
                    first["knowledge_id"],
                    first["version"]
                ))

    except CheckViolation:

        production_rejected = True

    check(
        "T10 Production flag constraint",
        production_rejected
    )

    # ==============================================
    # 12. JSONB身份约束验证
    # ==============================================

    identity_rejected = False

    try:

        with conn.transaction():

            with conn.cursor() as cur:

                cur.execute("""
                    UPDATE mipe.knowledge_units

                    SET content =
                        content - 'knowledge_id'

                    WHERE knowledge_id = %s
                    AND version = %s

                """, (
                    first["knowledge_id"],
                    first["version"]
                ))

    except CheckViolation:

        identity_rejected = True

    check(
        "T11 JSONB identity constraint",
        identity_rejected
    )

    # ==============================================
    # 13. 内容指纹篡改检查
    #
    # 在保存点中人为修改指纹，
    # 测试完成后回滚。
    # ==============================================

    tamper_detected = False

    try:

        with conn.transaction():

            with conn.cursor() as cur:

                cur.execute("""
                    UPDATE mipe.knowledge_units

                    SET content_sha256 = %s

                    WHERE knowledge_id = %s
                    AND version = %s

                """, (
                    "0" * 64,
                    first["knowledge_id"],
                    first["version"]
                ))

            try:

                store.get(
                    first["knowledge_id"],
                    first["version"]
                )

            except KnowledgeIntegrityError:

                tamper_detected = True

            # 强制回滚负向测试中的修改

            raise RollbackProbe()

    except RollbackProbe:

        pass

    check(
        "T12 Hash tampering detected",
        tamper_detected
        and store.get(
            first["knowledge_id"],
            first["version"]
        ) == first
    )

    # 退出连接上下文后提交整个迁移事务


# ==================================================
# 14. 新建连接验证持久化
# ==================================================

with connect() as conn:

    store = PostgreSQLKnowledgeStore(
        conn
    )

    persisted = [
        store.get(
            item["knowledge_id"],
            item["version"]
        )
        for item in units
    ]

    persisted_count = store.count()

    check(
        "T13 Persistent database retrieval",
        persisted_count == EXPECTED_COUNT
        and persisted == units
    )


# ==================================================
# 15. 保存实验结果
# ==================================================

inserted_count = sum(
    item["status"] == "INSERTED"
    for item in migration_records
)

existing_count = sum(
    item["status"] == "ALREADY_EXISTS"
    for item in migration_records
)

result = {
    "experiment": "P10-03-04",

    "source_backend": "SQLite",

    "target_backend": "PostgreSQL",

    "source_database": str(SOURCE_DB),

    "target_database": DATABASE,

    "target_table":
        "mipe.knowledge_units",

    "storage_type": "JSONB",

    "source_count": source_count,

    "target_count": persisted_count,

    "inserted_count": inserted_count,

    "already_exists_count": existing_count,

    "lossless_migration": True,

    "domain_count": len(domains),

    "object_type_count": len(object_types),

    "migration_records":
        migration_records,

    "source_preserved": True,

    "production_enabled": False,

    "embedding_migrated": False,

    "tests": records,

    "total_tests": len(records),

    "passed_tests": sum(
        item["passed"]
        for item in records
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
# 16. 输出实验汇总
# ==================================================

print("\n" + "=" * 60)

print("Experiment: P10-03-04")

print("Source backend: SQLite")
print("Target backend: PostgreSQL")

print("Source knowledge units:", source_count)

print("Target knowledge units:", persisted_count)

print("Inserted:", inserted_count)

print("Already exists:", existing_count)

print("Assessment domains:", len(domains))

print("Object types:", len(object_types))

print("JSONB lossless migration: PASS")

print("SQLite source preserved: YES")

print("Embeddings migrated: NO")

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("Results saved:", OUTPUT)

print("P10-03-04 Knowledge migration: PASS")
