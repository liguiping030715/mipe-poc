
import re

import torch
import torch.nn.functional as F

from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModel


def tokenize_cn(text):

    parts = re.findall(
        r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+",
        text.lower()
    )

    tokens = []

    for part in parts:

        if re.fullmatch(
            r"[\u4e00-\u9fff]+", part
        ):

            tokens.extend(list(part))

            tokens.extend(
                part[i:i + 2]
                for i in range(len(part) - 1)
            )

        else:
            tokens.append(part)

    return tokens


def knowledge_to_text(item):

    assessment = item["assessment_item"]

    parts = [
        assessment["domain"],
        assessment["name"],
        assessment["object_type"],
        item["defect_description"]
    ]

    parts.extend(
        e["type"]
        for e in item["evidence_types"]
    )

    parts.extend(item["remediation"])

    parts.extend(
        basis["source"]
        + " "
        + (basis["clause"] or "")
        for basis in item["normative_basis"]
        if basis["verified"]
    )

    return "\n".join(parts)


class KnowledgeRetriever:

    def __init__(
        self,
        units,
        model_path="models/base/bge-small-zh-v1.5"
    ):

        assert units

        self.units = units

        self.texts = [
            knowledge_to_text(item)
            for item in units
        ]

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True
        )

        self.model = AutoModel.from_pretrained(
            model_path,
            local_files_only=True
        ).to("cpu")

        self.model.eval()

        self.vectors = self.encode(self.texts)

        assert self.vectors.shape == (
            len(units), 512
        )

        print(
            "Knowledge vectors:",
            tuple(self.vectors.shape)
        )

    @torch.inference_mode()
    def encode(self, texts):

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=False,
            return_tensors="pt"
        )

        if inputs["input_ids"].shape[1] > 512:
            raise ValueError(
                "Embedding input exceeds 512 tokens"
            )

        outputs = self.model(**inputs)

        vectors = F.normalize(
            outputs.last_hidden_state[:, 0],
            p=2,
            dim=1
        )

        assert torch.isfinite(vectors).all()

        return vectors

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

        # 1. 先执行结构化过滤
        candidates = []

        for i, unit in enumerate(self.units):

            assessment = unit["assessment_item"]

            if domain is not None:
                if assessment["domain"] != domain:
                    continue

            if object_type is not None:
                if assessment["object_type"] != object_type:
                    continue

            candidates.append(i)

        if not candidates:
            return []

        # 2. BM25关键词检索
        corpus = [
            tokenize_cn(self.texts[i])
            for i in candidates
        ]

        bm25 = BM25Okapi(corpus)

        query_tokens = tokenize_cn(query)

        scores = bm25.get_scores(query_tokens)

        sparse_scores = {
            i: float(score)
            for i, score in zip(candidates, scores)
        }

        # 无关键词重合的文档不进入BM25排序
        matched = [
            i for i, tokens in zip(candidates, corpus)
            if set(query_tokens) & set(tokens)
        ]

        sparse_rank = sorted(
            matched,
            key=lambda i: (-sparse_scores[i], i)
        )

        # 3. BGE向量检索
        instruction = (
            "为这个句子生成表示以用于检索相关文章："
        )

        query_vector = self.encode([
            instruction + query
        ])[0]

        similarity = (
            self.vectors[candidates] @ query_vector
        )

        dense_scores = {
            i: float(score)
            for i, score in zip(
                candidates, similarity.tolist()
            )
        }

        dense_rank = sorted(
            candidates,
            key=lambda i: (-dense_scores[i], i)
        )

        # 4. RRF排序融合
        rrf = {
            i: 0.0
            for i in candidates
        }

        k = 60

        for ranking in [sparse_rank, dense_rank]:

            for rank, i in enumerate(ranking, 1):

                rrf[i] += 1.0 / (k + rank)

        final_rank = sorted(
            candidates,
            key=lambda i: (
                -rrf[i],
                -dense_scores[i],
                i
            )
        )

        # 5. 返回完整知识单元及检索分数
        return [
            {
                "knowledge_id": self.units[i][
                    "knowledge_id"
                ],
                "version": self.units[i]["version"],
                "bm25_score": sparse_scores[i],
                "bm25_rank": (
                    sparse_rank.index(i) + 1
                    if i in sparse_rank
                    else None
                ),
                "dense_score": dense_scores[i],
                "dense_rank": dense_rank.index(i) + 1,
                "rrf_score": rrf[i],
                "knowledge": self.units[i]
            }
            for i in final_rank[:top_k]
        ]
