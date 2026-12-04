
import math

from contextlib import contextmanager

from transformers import AutoTokenizer, AutoModel
from rank_bm25 import BM25Okapi
from pgvector.psycopg import register_vector

from src.knowledge_retriever import (
    KnowledgeRetriever,
    knowledge_to_text,
    tokenize_cn
)

from src.pg_knowledge_store import (
    PostgreSQLKnowledgeStore,
    content_hash
)

from src.pg_embedding_store import (
    PostgreSQLEmbeddingStore,
    EmbeddingIntegrityError,
    build_identity,
    MODEL_PATH
)


QUERY_INSTRUCTION = (
    "为这个句子生成表示以用于检索相关文章："
)


class PostgreSQLKnowledgeRetriever(
    KnowledgeRetriever
):

    def __init__(
        self,
        connect,
        model_path=MODEL_PATH
    ):

        self.connect = connect

        self.identity = build_identity(
            model_path
        )

        # ======================================
        # 1. 从PostgreSQL读取已有知识
        # ======================================

        with self.read_connection() as conn:

            knowledge_store = (
                PostgreSQLKnowledgeStore(conn)
            )

            self.units = (
                knowledge_store.load_all()
            )

            if not self.units:
                raise ValueError(
                    "Empty knowledge database"
                )

            embedding_store = (
                PostgreSQLEmbeddingStore(
                    conn,
                    self.identity
                )
            )

            # 启动时验证持久化向量的完整性，
            # 验证后不保留内存向量矩阵。
            stored = embedding_store.load_all(
                self.units
            )

            self.embedding_shape = tuple(
                stored.shape
            )

            del stored

        self.texts = [
            knowledge_to_text(item)
            for item in self.units
        ]

        self.key_to_index = {
            (
                item["knowledge_id"],
                item["version"]
            ): i

            for i, item in enumerate(
                self.units
            )
        }

        self.knowledge_hashes = {
            (
                item["knowledge_id"],
                item["version"]
            ): content_hash(item)

            for item in self.units
        }

        # ======================================
        # 2. 只加载查询编码模型
        # 不调用原检索器的__init__
        # ======================================

        self.tokenizer = (
            AutoTokenizer.from_pretrained(
                str(model_path),
                local_files_only=True
            )
        )

        self.model = (
            AutoModel.from_pretrained(
                str(model_path),
                local_files_only=True
            ).to("cpu")
        )

        self.model.eval()

        print(
            "Knowledge backend: PostgreSQL"
        )

        print(
            "Dense backend: pgvector"
        )

        print(
            "Persisted embedding shape:",
            self.embedding_shape
        )

        print(
            "Document re-encoding: NO"
        )

    # ==========================================
    # 3. 数据库只读连接
    # ==========================================

    @contextmanager
    def read_connection(self):

        with self.connect() as conn:

            conn.execute("""
                SET TRANSACTION
                ISOLATION LEVEL REPEATABLE READ
                READ ONLY
            """)

            register_vector(conn)

            yield conn

    # ==========================================
    # 4. 检查知识及向量版本是否发生变化
    # ==========================================

    def check_snapshot(self, conn):

        knowledge_store = (
            PostgreSQLKnowledgeStore(conn)
        )

        current = knowledge_store.load_all()

        current_hashes = {
            (
                item["knowledge_id"],
                item["version"]
            ): content_hash(item)

            for item in current
        }

        if current_hashes != self.knowledge_hashes:

            raise EmbeddingIntegrityError(
                "Knowledge database changed; "
                "reload retriever"
            )

        with conn.cursor() as cur:

            cur.execute("""
                SELECT
                    knowledge_id,
                    version,
                    content_sha256,
                    model_sha256,
                    embedding_model

                FROM mipe.knowledge_embeddings

                WHERE encoder_sha256 = %s
            """, (
                self.identity[
                    "encoder_sha256"
                ],
            ))

            rows = cur.fetchall()

        embedding_hashes = {
            (kid, ver): digest

            for (
                kid,
                ver,
                digest,
                model_sha,
                model_name
            ) in rows
        }

        if (
            embedding_hashes
            != self.knowledge_hashes
        ):

            raise EmbeddingIntegrityError(
                "Knowledge embedding mismatch"
            )

        for row in rows:

            if (
                row[3]
                != self.identity["model_sha256"]

                or row[4]
                != self.identity["embedding_model"]
            ):

                raise EmbeddingIntegrityError(
                    "Embedding model changed"
                )

    # ==========================================
    # 5. PostgreSQL混合检索
    # ==========================================

    def search(
        self,
        query,
        top_k=3,
        domain=None,
        object_type=None
    ):

        if not query.strip():
            raise ValueError("Empty query")

        if top_k < 1:
            raise ValueError("Invalid top_k")

        # --------------------------------------
        # A. 结构化候选过滤
        # --------------------------------------

        candidates = []

        for i, unit in enumerate(
            self.units
        ):

            assessment = unit[
                "assessment_item"
            ]

            if domain is not None:

                if assessment["domain"] != domain:
                    continue

            if object_type is not None:

                if (
                    assessment["object_type"]
                    != object_type
                ):
                    continue

            candidates.append(i)

        with self.read_connection() as conn:

            self.check_snapshot(conn)

            if not candidates:
                return []

            # ----------------------------------
            # B. BM25关键词检索
            # 完全保持原有算法
            # ----------------------------------

            corpus = [
                tokenize_cn(self.texts[i])
                for i in candidates
            ]

            bm25 = BM25Okapi(corpus)

            query_tokens = tokenize_cn(query)

            scores = bm25.get_scores(
                query_tokens
            )

            sparse_scores = {
                i: float(score)

                for i, score in zip(
                    candidates,
                    scores
                )
            }

            matched = [
                i

                for i, tokens in zip(
                    candidates,
                    corpus
                )

                if set(query_tokens)
                & set(tokens)
            ]

            sparse_rank = sorted(
                matched,
                key=lambda i: (
                    -sparse_scores[i],
                    i
                )
            )

            # ----------------------------------
            # C. 只编码用户查询
            # 复用原KnowledgeRetriever.encode
            # ----------------------------------

            query_vector = self.encode([
                QUERY_INSTRUCTION + query
            ])[0]

            query_vector = (
                query_vector
                .detach()
                .cpu()
                .numpy()
            )

            # ----------------------------------
            # D. 真正执行数据库向量检索
            # ----------------------------------

            embedding_store = (
                PostgreSQLEmbeddingStore(
                    conn,
                    self.identity
                )
            )

            hits = embedding_store.cosine_search(
                query_vector,
                domain=domain,
                object_type=object_type
            )

        dense_scores = {}

        for hit in hits:

            key = (
                hit["knowledge_id"],
                hit["version"]
            )

            if key not in self.key_to_index:

                raise EmbeddingIntegrityError(
                    "Unknown retrieval key"
                )

            i = self.key_to_index[key]

            if i in dense_scores:

                raise EmbeddingIntegrityError(
                    "Duplicate retrieval key"
                )

            score = float(hit["similarity"])

            if not math.isfinite(score):

                raise EmbeddingIntegrityError(
                    "Invalid similarity"
                )

            dense_scores[i] = score

        if set(dense_scores) != set(candidates):

            raise EmbeddingIntegrityError(
                "Database candidate mismatch"
            )

        # 保持原有平分时的排序策略

        dense_rank = sorted(
            candidates,
            key=lambda i: (
                -dense_scores[i],
                i
            )
        )

        # --------------------------------------
        # E. RRF融合
        # --------------------------------------

        rrf = {
            i: 0.0
            for i in candidates
        }

        k = 60

        for ranking in [
            sparse_rank,
            dense_rank
        ]:

            for rank, i in enumerate(
                ranking, 1
            ):

                rrf[i] += 1.0 / (k + rank)

        final_rank = sorted(
            candidates,
            key=lambda i: (
                -rrf[i],
                -dense_scores[i],
                i
            )
        )

        # --------------------------------------
        # F. 返回与原检索器一致的接口
        # --------------------------------------

        return [
            {
                "knowledge_id":
                    self.units[i]["knowledge_id"],

                "version":
                    self.units[i]["version"],

                "bm25_score":
                    sparse_scores[i],

                "bm25_rank": (
                    sparse_rank.index(i) + 1
                    if i in sparse_rank
                    else None
                ),

                "dense_score":
                    dense_scores[i],

                "dense_rank":
                    dense_rank.index(i) + 1,

                "rrf_score":
                    rrf[i],

                "knowledge":
                    self.units[i]
            }

            for i in final_rank[:top_k]
        ]
