
import json
import hashlib

from pathlib import Path
from importlib.metadata import version

import numpy as np

from src.pg_knowledge_store import content_hash


MODEL_PATH = Path("models/base/bge-small-zh-v1.5")
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
DIMENSION = 512


class EmbeddingIntegrityError(ValueError):
    pass


# ==========================================
# 1. 文件指纹
# ==========================================

def file_hash(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as f:

        while True:

            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


# ==========================================
# 2. 模型及编码实现指纹
# ==========================================

def build_identity(model_path=MODEL_PATH):

    model_path = Path(model_path)

    required = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt"
    ]

    for name in required:

        if not (model_path / name).is_file():
            raise FileNotFoundError(name)

    files = {}

    for path in sorted(model_path.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix not in {
            ".json", ".txt", ".safetensors"
        }:
            continue

        relative = path.relative_to(
            model_path
        ).as_posix()

        files[relative] = file_hash(path)

    model_sha256 = content_hash(files)

    libraries = {
        name: version(name)
        for name in [
            "torch",
            "transformers",
            "tokenizers",
            "numpy"
        ]
    }

    encoder_metadata = {
        "embedding_model": MODEL_NAME,
        "model_sha256": model_sha256,
        "retriever_source_sha256": file_hash(
            "src/knowledge_retriever.py"
        ),
        "libraries": libraries,
        "dimension": DIMENSION,
        "device": "cpu",
        "pooling": "CLS",
        "normalization": "L2",
        "max_tokens": 512,
        "truncation": False
    }

    return {
        **encoder_metadata,
        "model_files": files,
        "encoder_sha256": content_hash(
            encoder_metadata
        )
    }


# ==========================================
# 3. 统一向量类型
# ==========================================

def vector_to_numpy(value):

    if hasattr(value, "to_numpy"):
        value = value.to_numpy()

    elif hasattr(value, "to_list"):
        value = value.to_list()

    elif isinstance(value, str):
        value = json.loads(value)

    result = np.asarray(
        value,
        dtype=np.float32
    )

    if result.shape != (DIMENSION,):
        raise EmbeddingIntegrityError(
            "Invalid vector dimension"
        )

    if not np.isfinite(result).all():
        raise EmbeddingIntegrityError(
            "Non-finite vector"
        )

    if np.linalg.norm(result) == 0:
        raise EmbeddingIntegrityError(
            "Zero vector"
        )

    return result


def vector_hash(value):

    array = vector_to_numpy(value)

    # 固定为小端Float32字节序
    array = np.ascontiguousarray(
        array,
        dtype="<f4"
    )

    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


# ==========================================
# 4. PostgreSQL向量存储
# ==========================================

class PostgreSQLEmbeddingStore:

    def __init__(self, conn, identity):

        self.conn = conn
        self.identity = identity

    def initialize(self):

        with self.conn.cursor() as cur:

            cur.execute("""
                CREATE TABLE IF NOT EXISTS
                mipe.knowledge_embeddings (

                    knowledge_id TEXT NOT NULL,

                    version TEXT NOT NULL,

                    embedding_model TEXT NOT NULL,

                    model_sha256 TEXT NOT NULL,

                    encoder_sha256 TEXT NOT NULL,

                    content_sha256 TEXT NOT NULL,

                    embedding vector(512) NOT NULL,

                    embedding_sha256 TEXT NOT NULL,

                    created_at TIMESTAMPTZ
                        NOT NULL DEFAULT CURRENT_TIMESTAMP,

                    PRIMARY KEY (
                        knowledge_id,
                        version,
                        encoder_sha256
                    ),

                    FOREIGN KEY (
                        knowledge_id,
                        version
                    )
                    REFERENCES mipe.knowledge_units (
                        knowledge_id,
                        version
                    )
                    ON DELETE RESTRICT,

                    CHECK (embedding_model <> ''),

                    CHECK (
                        model_sha256 ~ '^[0-9a-f]{64}$'
                    ),

                    CHECK (
                        encoder_sha256 ~ '^[0-9a-f]{64}$'
                    ),

                    CHECK (
                        content_sha256 ~ '^[0-9a-f]{64}$'
                    ),

                    CHECK (
                        embedding_sha256 ~ '^[0-9a-f]{64}$'
                    )
                )
            """)

            cur.execute("""
                CREATE INDEX IF NOT EXISTS
                idx_embedding_encoder
                ON mipe.knowledge_embeddings (
                    encoder_sha256
                )
            """)

    # ======================================
    # 5. 写入向量
    # ======================================

    def insert(self, knowledge, vector):

        vector = vector_to_numpy(vector)

        kid = knowledge["knowledge_id"]
        ver = knowledge["version"]

        digest = vector_hash(vector)

        with self.conn.cursor() as cur:

            cur.execute("""
                INSERT INTO mipe.knowledge_embeddings (
                    knowledge_id,
                    version,
                    embedding_model,
                    model_sha256,
                    encoder_sha256,
                    content_sha256,
                    embedding,
                    embedding_sha256
                )
                VALUES (
                    %s, %s, %s, %s,
                    %s, %s, %s, %s
                )
                ON CONFLICT (
                    knowledge_id,
                    version,
                    encoder_sha256
                )
                DO NOTHING
                RETURNING knowledge_id
            """, (
                kid,
                ver,
                self.identity["embedding_model"],
                self.identity["model_sha256"],
                self.identity["encoder_sha256"],
                content_hash(knowledge),
                vector,
                digest
            ))

            inserted = cur.fetchone()

        if inserted is not None:

            return "INSERTED"

        # 禁止静默覆盖同一编码版本的已有向量
        existing = self.get(knowledge)

        if not np.array_equal(
            existing,
            vector
        ):

            raise EmbeddingIntegrityError(
                "Existing embedding differs"
            )

        return "ALREADY_EXISTS"

    # ======================================
    # 6. 读取并验证单条向量
    # ======================================

    def get(self, knowledge):

        with self.conn.cursor() as cur:

            cur.execute("""
                SELECT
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
                knowledge["knowledge_id"],
                knowledge["version"],
                self.identity["encoder_sha256"]
            ))

            row = cur.fetchone()

        if row is None:

            raise KeyError(
                "Embedding not found"
            )

        (
            model_name,
            model_sha,
            encoder_sha,
            knowledge_sha,
            raw_vector,
            embedding_sha
        ) = row

        if (
            model_name
            != self.identity["embedding_model"]
        ):

            raise EmbeddingIntegrityError(
                "Model name mismatch"
            )

        if (
            model_sha
            != self.identity["model_sha256"]
        ):

            raise EmbeddingIntegrityError(
                "Model fingerprint mismatch"
            )

        if (
            encoder_sha
            != self.identity["encoder_sha256"]
        ):

            raise EmbeddingIntegrityError(
                "Encoder fingerprint mismatch"
            )

        if knowledge_sha != content_hash(knowledge):

            raise EmbeddingIntegrityError(
                "Knowledge fingerprint mismatch"
            )

        vector = vector_to_numpy(raw_vector)

        if vector_hash(vector) != embedding_sha:

            raise EmbeddingIntegrityError(
                "Embedding fingerprint mismatch"
            )

        return vector

    # ======================================
    # 7. 读取当前编码器的全部知识向量
    # ======================================

    def load_all(self, units):

        expected_keys = {
            (item["knowledge_id"], item["version"])
            for item in units
        }

        with self.conn.cursor() as cur:

            cur.execute("""
                SELECT knowledge_id, version
                FROM mipe.knowledge_embeddings
                WHERE encoder_sha256 = %s
            """, (
                self.identity["encoder_sha256"],
            ))

            actual_keys = set(cur.fetchall())

        if actual_keys != expected_keys:

            raise EmbeddingIntegrityError(
                "Knowledge and embedding keys differ"
            )

        return np.stack([
            self.get(item)
            for item in units
        ])

    # ======================================
    # 8. 向量数量
    # ======================================

    def count(self):

        with self.conn.cursor() as cur:

            cur.execute("""
                SELECT COUNT(*)
                FROM mipe.knowledge_embeddings
                WHERE encoder_sha256 = %s
            """, (
                self.identity["encoder_sha256"],
            ))

            return cur.fetchone()[0]

    # ======================================
    # 9. 数据库精确余弦检索
    # ======================================

    def cosine_search(
        self,
        query_vector,
        domain=None,
        object_type=None
    ):

        query_vector = vector_to_numpy(
            query_vector
        )

        conditions = [
            "e.encoder_sha256 = %s"
        ]

        params = [
            query_vector,
            self.identity["encoder_sha256"]
        ]

        if domain is not None:

            conditions.append(
                "k.domain = %s"
            )

            params.append(domain)

        if object_type is not None:

            conditions.append(
                "k.object_type = %s"
            )

            params.append(object_type)

        where_clause = " AND ".join(
            conditions
        )

        sql = """
            SELECT
                e.knowledge_id,
                e.version,
                e.embedding <=> %s AS distance

            FROM mipe.knowledge_embeddings e

            JOIN mipe.knowledge_units k

            ON e.knowledge_id = k.knowledge_id
            AND e.version = k.version

            WHERE
        """ + where_clause + """
            ORDER BY
                distance,
                e.knowledge_id,
                e.version
        """

        with self.conn.cursor() as cur:

            cur.execute(sql, params)

            rows = cur.fetchall()

        return [
            {
                "knowledge_id": kid,
                "version": ver,
                "distance": float(distance),
                "similarity": 1.0 - float(distance)
            }
            for kid, ver, distance in rows
        ]
