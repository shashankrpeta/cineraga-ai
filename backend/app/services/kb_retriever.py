"""app/services/kb_retriever.py — Amazon Bedrock Knowledge Base retriever.

RETRIEVER=bedrock_kb sends the query to a managed Knowledge Base (Retrieve API)
instead of our own embedding + vector store. The KB is filled by
scripts/export_kb_documents.py, which writes each movie document to S3 with a
`.metadata.json` sidecar (movie_id, language, year, genres). That sidecar is what
lets us map KB hits back to movie rows and filter by language.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _kb_filter(languages: Optional[List[str]]) -> Optional[Dict]:
    if not languages:
        return None
    clauses = [{"equals": {"key": "language", "value": lang}} for lang in languages]
    return clauses[0] if len(clauses) == 1 else {"orAll": clauses}


def _movie_id_from_result(r: Dict) -> Optional[str]:
    meta = r.get("metadata") or {}
    if meta.get("movie_id"):
        return str(meta["movie_id"])
    uri = ((r.get("location") or {}).get("s3Location") or {}).get("uri", "")
    if uri:
        return os.path.splitext(os.path.basename(uri))[0]
    return None


def kb_retrieve(query: str, n_results: int = 20, languages: Optional[List[str]] = None,
                hybrid: bool = True) -> List[Dict]:
    """Return [{id, document, similarity, metadata}] like VectorStore.search."""
    s = get_settings()
    if not s.bedrock_kb_id:
        raise ValueError("RETRIEVER=bedrock_kb requires BEDROCK_KB_ID")
    from app.services.aws import get_client

    vcfg: Dict = {"numberOfResults": min(int(n_results), 100)}
    flt = _kb_filter(languages)
    if flt:
        vcfg["filter"] = flt
    if hybrid:
        vcfg["overrideSearchType"] = "HYBRID"

    client = get_client("bedrock-agent-runtime")
    try:
        resp = client.retrieve(
            knowledgeBaseId=s.bedrock_kb_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={"vectorSearchConfiguration": vcfg},
        )
    except client.exceptions.ValidationException as e:
        # HYBRID is only supported by some vector stores (e.g. OpenSearch Serverless)
        if "overrideSearchType" not in vcfg:
            raise
        logger.info(f"[KB] Hybrid search not supported by this KB ({e}); retrying semantic-only.")
        vcfg.pop("overrideSearchType")
        resp = client.retrieve(
            knowledgeBaseId=s.bedrock_kb_id,
            retrievalQuery={"text": query},
            retrievalConfiguration={"vectorSearchConfiguration": vcfg},
        )

    out, seen = [], set()
    for r in resp.get("retrievalResults", []):
        mid = _movie_id_from_result(r)
        if not mid or mid in seen:  # chunked documents can return several hits per movie
            continue
        seen.add(mid)
        out.append({
            "id": mid,
            "document": (r.get("content") or {}).get("text", ""),
            "similarity": float(r.get("score") or 0.0),
            "metadata": r.get("metadata") or {},
        })
    return out
