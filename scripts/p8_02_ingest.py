
import json
import sqlite3

from copy import deepcopy
from pathlib import Path
from contextlib import closing

from jsonschema import ValidationError

from src.knowledge_store import (
    KnowledgeStore,
    KnowledgeConflictError,
    KnowledgeIntegrityError
)

DATA_PATH = Path(
    "knowledge_base/demo_knowledge.json"
)

DB_PATH = Path(
    "knowledge_base/mipe_knowledge.db"
)

OUTPUT = Path(
    "results/p8_02_ingest.json"
)

previous = json.loads(
    Path("results/p8_01_validate.json").read_text(
        encoding="utf-8"
    )
)

assert previous["status"] == "PASS"

knowledge = json.loads(
    DATA_PATH.read_text(encoding="utf-8")
)

knowledge_id = knowledge["knowledge_id"]
version = knowledge["version"]

records = []


def report(name, passed):

    records.append({
        "test": name,
        "passed": bool(passed)
    })

    print(
        name,
        ": PASS" if passed else ": FAIL"
    )

    assert passed, name


# ==================================================
# 1. 实际数据库入库
# ==================================================

with closing(sqlite3.connect(DB_PATH)) as conn:

    store = KnowledgeStore(conn)

    print("Database:", DB_PATH)

    status = store.insert(knowledge)

    print("Import status:", status)

    report(
        "Knowledge ingestion",
        status in ["INSERTED", "ALREADY_EXISTS"]
    )

    count_before = store.count()

    # 重复入库不应增加记录
    duplicate_status = store.insert(knowledge)

    report(
        "Duplicate ingestion",
        duplicate_status == "ALREADY_EXISTS"
        and store.count() == count_before
    )

    # 查询并比较全部内容
    retrieved = store.get(
        knowledge_id,
        version
    )

    report(
        "Lossless knowledge retrieval",
        retrieved == knowledge
    )

    domain_results = store.query_by_domain(
        "应用和数据安全"
    )

    report(
        "Domain query",
        any(
            row["knowledge_id"] == knowledge_id
            and row["version"] == version
            for row in domain_results
        )
    )

    object_results = store.query_by_object_type(
        "database"
    )

    report(
        "Object type query",
        any(
            row["knowledge_id"] == knowledge_id
            and row["version"] == version
            for row in object_results
        )
    )

    total_knowledge = store.count()


# ==================================================
# 2. 重新打开数据库验证持久化
# ==================================================

with closing(sqlite3.connect(DB_PATH)) as conn:

    store = KnowledgeStore(conn)

    report(
        "Database persistence",
        store.get(knowledge_id, version)
        == knowledge
    )


# ==================================================
# 3. 使用内存数据库进行负向测试
# 不污染实际知识数据库
# ==================================================

with closing(sqlite3.connect(":memory:")) as conn:

    store = KnowledgeStore(conn)

    store.insert(knowledge)

    # 3.1 相同版本不同内容
    bad = deepcopy(knowledge)

    bad["defect_description"] = (
        "未经审核的修改内容"
    )

    rejected = False

    try:
        store.insert(bad)

    except KnowledgeConflictError:
        rejected = True

    report(
        "Version conflict rejection",
        rejected
    )

    report(
        "Original knowledge preserved",
        store.get(knowledge_id, version)
        == knowledge
    )

    # 3.2 新版本允许独立保存
    newer = deepcopy(knowledge)

    newer["version"] = version + "-test"

    status = store.insert(newer)

    report(
        "New version insertion",
        status == "INSERTED"
        and store.count() == 2
    )

    report(
        "Historical version preserved",
        store.get(knowledge_id, version)
        == knowledge
    )

    # 3.3 缺失必要字段
    bad = deepcopy(knowledge)

    del bad["normative_basis"]

    rejected = False

    try:
        store.insert(bad)

    except ValidationError:
        rejected = True

    report(
        "Invalid schema rejection",
        rejected
    )

    # 3.4 禁止模拟数据进入生产
    bad = deepcopy(knowledge)

    bad["provenance"]["production_enabled"] = True

    rejected = False

    try:
        store.insert(bad)

    except ValueError:
        rejected = True

    report(
        "Production isolation",
        rejected
    )

    # 3.5 模拟数据库内容损坏
    with conn:

        conn.execute(
            """
            UPDATE knowledge_units
            SET content_json = ?
            WHERE knowledge_id = ?
              AND version = ?
            """,
            ("{}", knowledge_id, version)
        )

    rejected = False

    try:
        store.get(knowledge_id, version)

    except KnowledgeIntegrityError:
        rejected = True

    report(
        "Content tampering detection",
        rejected
    )


# ==================================================
# 4. 保存实验结果
# ==================================================

_, content_hash = KnowledgeStore.serialize(
    knowledge
)

result = {
    "experiment": "P8-02",
    "database_backend": "SQLite",
    "database_path": str(DB_PATH),
    "database_mode": "synthetic_demo_only",
    "knowledge_count": total_knowledge,
    "knowledge_id": knowledge_id,
    "version": version,
    "content_sha256": content_hash,
    "tests": records,
    "total_tests": len(records),
    "passed_tests": sum(
        row["passed"] for row in records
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
        indent=2
    ),
    encoding="utf-8"
)

print("\n" + "=" * 60)
print("Knowledge units:", total_knowledge)
print("Knowledge ID:", knowledge_id)
print("Version:", version)
print("Content SHA256:", content_hash)

print(
    "Tests:",
    result["passed_tests"],
    "/",
    result["total_tests"]
)

print("Results saved:", OUTPUT)
print("P8-02 Knowledge ingestion: PASS")
