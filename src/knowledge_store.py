
import json
import sqlite3
import hashlib

from pathlib import Path
from jsonschema import Draft202012Validator


class KnowledgeConflictError(ValueError):
    pass


class KnowledgeIntegrityError(ValueError):
    pass


class KnowledgeStore:

    def __init__(
        self,
        connection,
        schema_path="knowledge_base/knowledge_schema.json"
    ):

        self.conn = connection
        self.conn.row_factory = sqlite3.Row

        schema = json.loads(
            Path(schema_path).read_text(
                encoding="utf-8"
            )
        )

        Draft202012Validator.check_schema(schema)

        self.validator = Draft202012Validator(schema)

        self.init_database()

    # 1. 初始化数据库
    def init_database(self):

        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS knowledge_units (

                knowledge_id TEXT NOT NULL,

                version TEXT NOT NULL,

                domain TEXT NOT NULL,

                item_name TEXT NOT NULL,

                object_type TEXT NOT NULL,

                review_status TEXT NOT NULL,

                production_enabled INTEGER NOT NULL
                    CHECK (production_enabled = 0),

                content_json TEXT NOT NULL,

                content_sha256 TEXT NOT NULL,

                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,

                PRIMARY KEY (
                    knowledge_id,
                    version
                )
            );

            CREATE INDEX IF NOT EXISTS idx_domain
            ON knowledge_units(domain);

            CREATE INDEX IF NOT EXISTS idx_object_type
            ON knowledge_units(object_type);

            CREATE INDEX IF NOT EXISTS idx_item_name
            ON knowledge_units(item_name);
        """)

    # 2. 知识业务约束检查
    def validate(self, item):

        self.validator.validate(item)

        assert item["knowledge_id"].strip()
        assert item["version"].strip()

        provenance = item["provenance"]

        # 当前数据库仅用于模拟实验
        if provenance["production_enabled"]:
            raise ValueError(
                "Production use is forbidden in PoC"
            )

        if provenance["source_type"] != "synthetic_demo":
            raise ValueError(
                "Only synthetic demo knowledge is allowed"
            )

        severity = item["severity"]

        if severity["level"] is not None:

            if (
                not severity["verified"]
                or not severity["basis"]
            ):
                raise ValueError(
                    "Severity requires verified basis"
                )

        evidence_ids = [
            evidence["evidence_id"]
            for evidence in item["evidence_types"]
        ]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError(
                "Duplicate evidence IDs"
            )

    # 3. 生成确定性JSON及内容哈希
    @staticmethod
    def serialize(item):

        content = json.dumps(
            item,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False
        )

        digest = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        return content, digest

    # 4. 知识入库
    def insert(self, item):

        self.validate(item)

        content, digest = self.serialize(item)

        assessment = item["assessment_item"]
        provenance = item["provenance"]

        with self.conn:

            cursor = self.conn.execute(
                """
                INSERT INTO knowledge_units (
                    knowledge_id,
                    version,
                    domain,
                    item_name,
                    object_type,
                    review_status,
                    production_enabled,
                    content_json,
                    content_sha256
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (
                    knowledge_id,
                    version
                )
                DO NOTHING
                """,
                (
                    item["knowledge_id"],
                    item["version"],
                    assessment["domain"],
                    assessment["name"],
                    assessment["object_type"],
                    provenance["review_status"],
                    0,
                    content,
                    digest
                )
            )

            if cursor.rowcount == 1:
                return "INSERTED"

            existing = self.get(
                item["knowledge_id"],
                item["version"]
            )

            _, existing_digest = self.serialize(
                existing
            )

            if existing_digest != digest:

                raise KnowledgeConflictError(
                    "Same ID and version with different content"
                )

            return "ALREADY_EXISTS"

    # 5. 根据ID和版本读取知识
    def get(self, knowledge_id, version):

        row = self.conn.execute(
            """
            SELECT *
            FROM knowledge_units
            WHERE knowledge_id = ?
              AND version = ?
            """,
            (knowledge_id, version)
        ).fetchone()

        if row is None:
            raise KeyError(
                (knowledge_id, version)
            )

        return self.decode_row(row)

    # 6. 读取时重新检查完整性
    def decode_row(self, row):

        content = row["content_json"]

        digest = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        if digest != row["content_sha256"]:

            raise KnowledgeIntegrityError(
                "Knowledge content hash mismatch"
            )

        item = json.loads(content)

        self.validate(item)

        assessment = item["assessment_item"]
        provenance = item["provenance"]

        expected = {
            "knowledge_id": item["knowledge_id"],
            "version": item["version"],
            "domain": assessment["domain"],
            "item_name": assessment["name"],
            "object_type": assessment["object_type"],
            "review_status": provenance["review_status"],
            "production_enabled": 0
        }

        for key, value in expected.items():

            if row[key] != value:

                raise KnowledgeIntegrityError(
                    f"Index field mismatch: {key}"
                )

        return item

    # 7. 根据测评层面查询
    def query_by_domain(self, domain):

        rows = self.conn.execute(
            """
            SELECT *
            FROM knowledge_units
            WHERE domain = ?
            ORDER BY knowledge_id, version
            """,
            (domain,)
        ).fetchall()

        return [
            self.decode_row(row)
            for row in rows
        ]

    # 8. 根据测评对象类型查询
    def query_by_object_type(self, object_type):

        rows = self.conn.execute(
            """
            SELECT *
            FROM knowledge_units
            WHERE object_type = ?
            ORDER BY knowledge_id, version
            """,
            (object_type,)
        ).fetchall()

        return [
            self.decode_row(row)
            for row in rows
        ]

    # 9. 统计知识数量
    def count(self):

        row = self.conn.execute(
            """
            SELECT COUNT(*) AS total
            FROM knowledge_units
            """
        ).fetchone()

        return row["total"]
