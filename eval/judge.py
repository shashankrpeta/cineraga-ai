"""eval/judge.py — LLM-as-judge for answer faithfulness and relevance.

Retrieval metrics say whether the right movies were found. They can't tell whether the
generated explanation is true to the retrieved data. The judge reads the retrieved
context, the query and the answer, and scores:

  faithfulness 1–5   every claim in the answer is supported by the context
  relevance    1–5   the answer addresses what the user asked

Use a model at least as capable as the generator, and ideally a different one, so the
generator isn't grading its own style (BEDROCK_JUDGE_MODEL_ID). Spot-check a sample of
judge scores by hand before trusting them.
"""
from __future__ import annotations

import json
import re
from typing import Dict, Optional

JUDGE_SYSTEM = """You are a strict evaluator for a retrieval-augmented movie recommender.
You will get the RETRIEVED CONTEXT (the only facts the assistant was allowed to use),
the USER QUERY, and the ASSISTANT ANSWER.

Score two things on a 1-5 scale:
- faithfulness: 5 = every factual claim (titles, years, actors, plot, platforms, ratings) is
  supported by the context; 3 = minor unsupported embellishment; 1 = recommends movies or
  states facts that are not in the context.
- relevance: 5 = directly answers the query with fitting picks; 1 = ignores the query.

List each unsupported claim verbatim (short). Respond with JSON only:
{"faithfulness": <1-5>, "relevance": <1-5>, "unsupported_claims": ["..."]}"""

JUDGE_TEMPLATE = """RETRIEVED CONTEXT:
{context}

USER QUERY:
{query}

ASSISTANT ANSWER:
{answer}"""


def parse_judgement(text: str) -> Optional[Dict]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        f, r = int(data["faithfulness"]), int(data["relevance"])
    except (ValueError, KeyError, TypeError):
        return None
    if not (1 <= f <= 5 and 1 <= r <= 5):
        return None
    return {"faithfulness": f, "relevance": r,
            "unsupported_claims": list(data.get("unsupported_claims") or [])}


def judge_answer(llm, query: str, context: str, answer: str, model: Optional[str] = None) -> Optional[Dict]:
    """Returns {"faithfulness", "relevance", "unsupported_claims"} or None if judging failed."""
    raw = llm.generate(
        JUDGE_TEMPLATE.format(context=context[:12000], query=query, answer=answer),
        system=JUDGE_SYSTEM, max_tokens=400, model=model,
    )
    return parse_judgement(raw)
