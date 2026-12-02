"""app/services/reranker.py — Second-stage reranking of retrieved documents.

RERANKER:
  none           keep first-stage order
  cross_encoder  local sentence-transformers cross-encoder (ms-marco-MiniLM-L-6-v2)
  bedrock        Bedrock Rerank API (amazon.rerank-v1:0 or cohere.rerank-v3-5:0)

A reranker reads query and document together, so it is more accurate than
bi-encoder similarity, but too slow to run over the whole catalog: it runs on the
top RERANK_TOP_N candidates only.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import List

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class Reranker:
    name = "none"

    def score(self, query: str, documents: List[str]) -> List[float]:
        """Relevance in [0, 1] for each document, same order as input."""
        raise NotImplementedError


class CrossEncoderReranker(Reranker):
    name = "cross_encoder"

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None

    def score(self, query, documents):
        if not documents:
            return []
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)
        logits = self._model.predict([(query, d) for d in documents], show_progress_bar=False)
        return [1 / (1 + math.exp(-float(x))) for x in logits]


class BedrockReranker(Reranker):
    name = "bedrock"

    def __init__(self, model_id: str, region: str):
        self.model_arn = model_id if model_id.startswith("arn:") else \
            f"arn:aws:bedrock:{region}::foundation-model/{model_id}"

    def score(self, query, documents):
        if not documents:
            return []
        from app.services.aws import get_client
        resp = get_client("bedrock-agent-runtime").rerank(
            queries=[{"type": "TEXT", "textQuery": {"text": query}}],
            sources=[{"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": d[:8000]}}}
                     for d in documents],
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "numberOfResults": len(documents),
                    "modelConfiguration": {"modelArn": self.model_arn},
                },
            },
        )
        scores = [0.0] * len(documents)
        for r in resp["results"]:
            scores[r["index"]] = float(r["relevanceScore"])
        return scores


@lru_cache()
def get_reranker() -> Reranker | None:
    s = get_settings()
    if s.reranker == "cross_encoder":
        return CrossEncoderReranker(s.cross_encoder_model)
    if s.reranker == "bedrock":
        return BedrockReranker(s.bedrock_rerank_model_id, s.aws_region)
    return None
