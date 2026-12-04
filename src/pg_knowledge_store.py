
import json
import hashlib

from pathlib import Path

from jsonschema.validators import validator_for
from psycopg.types.json import Jsonb


class KnowledgeConflictError(ValueError):
    pass


class KnowledgeIntegrityError(ValueError):
    pass


def content_hash(content):

    raw = json.dumps(
        content,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    ).encode("utf-8")

    return hashlib.sha256(raw).hexdigest()


class PostgreSQLKnowledgeStore:

    def __init__(
        self,
        conn,
        schema_path="knowledge_base/knowledge_schema.json"
    ):

        self.conn = conn

        schema = json.loads(
            Path(schema_path).read_text(
                encoding="utf-8"
            )
        )

        validator_class = validator_for(schema)

        validator_class.check_schema(schema)

        self.validator = validator_class(schema)

    # ==============================================
    # 1. 初始化数据库结构
    # ==============================================

    def initialize(self):

        with self.conn.cursor() as cur:

            cur.execute("""
                CREATE SCHEMA IF NOT EXISTS mipe
            """)

            cur.execute("""
                CREATE TABLE IF NOT EXISTS
                mipe.knowledge_units (

                    knowledge_id TEXT NOT NULL,

                    version TEXT NOT NULL,

                    domain TEXT NOT NULL,

                    object_type TEXT NOT NULL,

                    content JSONB NOT NULL,

                    content_sha256 TEXT NOT NULL,

                    production_enabled BOOLEAN
                        NOT NULL DEFAULT FALSE,

                    created_at TIMESTAMPTZ
                        NOT NULL DEFAULT CURRENT_TIMESTAMP,

                    PRIMARY KEY (
                        knowledge_id,
                        version
                    ),

                    CHECK (
                        knowledge_id <> ''
                        AND version <> ''
                        AND domain <> ''
                        AND object_type <> ''
                    ),

                    CHECK (
                        content_sha256
                        ~ '^[0-9a-f]{64}$'
                    ),

                    CHECK (
                        production_enabled = FALSE
                    ),

                    CHECK (
                        (
                            jsonb_typeof(content)
                            = 'object'
                        ) IS TRUE
                    ),

                    CHECK (
                        (
                            content->>'knowledge_id'
                            = knowledge_id
                        ) IS TRUE
                    ),

                    CHECK (
                        (
                            content->>'version'
                            = version
                        ) IS TRUE
                    ),

                    CHECK (
                        (
                            content->'assessment_item'
                            ->>'domain' = domain
                        ) IS TRUE
                    ),

                    CHECK (
                        (
                            content->'assessment_item'
                            ->>'object_type' = object_type
                        ) IS TRUE
                    ),

                    CHECK (
                        (
                            content->'provenance'
                            ->'production_enabled'
                            = 'false'::jsonb
                        ) IS TRUE
                    )
                )
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_knowledge_domain
                ON mipe.knowledge_units (domain)
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_knowledge_object_type
                ON mipe.knowledge_units (object_type)
            """)

    # ==============================================
    # 2. 知识结构验证
    # ==============================================

    def validate(self, knowledge):

        self.validator.validate(knowledge)

        if (
            knowledge["provenance"]["production_enabled"]
            is not False
        ):

            raise KnowledgeIntegrityError(
                "Production knowledge is not allowed "
                "in this PoC database"
            )

        return True

    # ==============================================
    # 3. 新知识入库
    # ==============================================

    def insert(self, knowledge):

        self.validate(knowledge)

        digest = content_hash(knowledge)

        assessment = knowledge["assessment_item"]

        with self.conn.cursor() as cur:

            cur.execute("""
                INSERT INTO mipe.knowledge_units (

                    knowledge_id,
                    version,
                    domain,
                    object_type,
                    content,
                    content_sha256,
                    production_enabled

                )
                VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s
                )

                ON CONFLICT (
                    knowledge_id,
                    version
                )
                DO NOTHING

                RETURNING knowledge_id
            """, (
                knowledge["knowledge_id"],
                knowledge["version"],
                assessment["domain"],
                assessment["object_type"],
                Jsonb(knowledge),
                digest,
                False
            ))

            inserted = cur.fetchone()

        if inserted is not None:

            return "INSERTED"

        # 相同编号与版本已存在时，
        # 不能静默覆盖原有知识内容。

        existing = self.get(
            knowledge["knowledge_id"],
            knowledge["version"]
        )

        if (
            existing == knowledge
            and content_hash(existing) == digest
        ):

            return "ALREADY_EXISTS"

        raise KnowledgeConflictError(
            "Same knowledge ID and version "
            "have different content"
        )

    # ==============================================
    # 4. 知识读取与完整性检查
    # ==============================================

    def decode_row(self, row):

        (
            knowledge_id,
            version,
            domain,
            object_type,
            content,
            digest,
            production_enabled
        ) = row

        if content_hash(content) != digest:

            raise KnowledgeIntegrityError(
                "Knowledge content hash mismatch"
            )

        if content["knowledge_id"] != knowledge_id:

            raise KnowledgeIntegrityError(
                "Knowledge ID mismatch"
            )

        if content["version"] != version:

            raise KnowledgeIntegrityError(
                "Knowledge version mismatch"
            )

        assessment = content["assessment_item"]

        if assessment["domain"] != domain:

            raise KnowledgeIntegrityError(
                "Knowledge domain mismatch"
            )

        if assessment["object_type"] != object_type:

            raise KnowledgeIntegrityError(
                "Object type mismatch"
            )

        if production_enabled is not False:

            raise KnowledgeIntegrityError(
                "Invalid production flag"
            )

        self.validate(content)

        return content

    # ==============================================
    # 5. 按编号与版本查询
    # ==============================================

    def get(self, knowledge_id, version):

        with self.conn.cursor() as cur:

            cur.execute("""
                SELECT
                    knowledge_id,
                    version,
                    domain,
                    object_type,
                    content,
                    content_sha256,
                    production_enabled

                FROM mipe.knowledge_units

                WHERE knowledge_id = %s
                AND version = %s

            """, (
                knowledge_id,
                version
            ))

            row = cur.fetchone()

        if row is None:

            raise KeyError(
                f"Knowledge not found: "
                f"{knowledge_id}/{version}"
            )

        return self.decode_row(row)

    # ==============================================
    # 6. 按测评层面查询
    # ==============================================

    def query_by_domain(self, domain):

        with self.conn.cursor() as cur:

            cur.execute("""
                SELECT
                    knowledge_id,
                    version,
                    domain,
                    object_type,
                    content,
                    content_sha256,
                    production_enabled

                FROM mipe.knowledge_units

                WHERE domain = %s

                ORDER BY knowledge_id, version

            """, (domain,))

            rows = cur.fetchall()

        return [
            self.decode_row(row)
            for row in rows
        ]

    # ==============================================
    # 7. 按测评对象类型查询
    # ==============================================

    def query_by_object_type(self, object_type):

        with self.conn.cursor() as cur:

            cur.execute("""
                SELECT
                    knowledge_id,
                    version,
                    domain,
                    object_type,
                    content,
                    content_sha256,
                    production_enabled

                FROM mipe.knowledge_units

                WHERE object_type = %s

                ORDER BY knowledge_id, version

            """, (object_type,))

            rows = cur.fetchall()

        return [
            self.decode_row(row)
            for row in rows
        ]

    # ==============================================
    # 8. 查询知识数量
    # ==============================================

    def count(self):

        with self.conn.cursor() as cur:

            cur.execute("""
                SELECT COUNT(*)
                FROM mipe.knowledge_units
            """)

            return cur.fetchone()[0]

    # ==============================================
    # 9. 查询全部知识编号与版本
    # ==============================================

    def list_keys(self):

        with self.conn.cursor() as cur:

            cur.execute("""
                SELECT knowledge_id, version
                FROM mipe.knowledge_units
                ORDER BY knowledge_id, version
            """)

            return cur.fetchall()

    # ==============================================
    # 10. 加载全部知识单元
    # ==============================================

    def load_all(self):

        return [
            self.get(knowledge_id, version)
            for knowledge_id, version
            in self.list_keys()
        ]
