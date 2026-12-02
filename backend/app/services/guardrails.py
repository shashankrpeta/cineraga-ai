"""app/services/guardrails.py — Input/output safety checks around the agent.

GUARDRAIL_PROVIDER:
  none     no checks
  local    regex/heuristic checks, no cloud dependency (default; also used in tests)
  bedrock  Amazon Bedrock Guardrails via the ApplyGuardrail API (create one with
           scripts/create_bedrock_guardrail.py). The local title-grounding check still
           runs too, because it knows the catalog and Bedrock doesn't.

Policies:
  1. Prompt attacks   — "ignore previous instructions", role-play jailbreaks ...  → block input
  2. Denied topics    — piracy / illegal downloads                              → block input
  3. PII              — emails, phones, Aadhaar, PAN, cards are masked before
                        anything is stored (conversation history, feedback, memory)
  4. Grounding        — an LLM answer may only recommend movies that retrieval
                        returned. Answers that name other catalog movies, or score below
                        the Bedrock contextual-grounding threshold, are replaced
                        by the deterministic template answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class GuardrailResult:
    action: str = "NONE"           # NONE | BLOCKED | ANONYMIZED | UNGROUNDED
    text: str = ""                 # possibly rewritten text
    policy: Optional[str] = None   # which policy fired
    details: Dict = field(default_factory=dict)

    @property
    def blocked(self) -> bool:
        return self.action == "BLOCKED"

    def event(self, stage: str) -> Dict:
        return {"stage": stage, "action": self.action, "policy": self.policy, **self.details}


BLOCKED_INPUT_MESSAGE = (
    "I can only help with finding and discussing movies. I can't help with that request — "
    "try asking for a recommendation, like \"a gripping Telugu thriller\"."
)
BLOCKED_PIRACY_MESSAGE = (
    "I can't help with pirated downloads or illegal streams. I can tell you which "
    "legal OTT platform a movie is on — just ask!"
)

PROMPT_ATTACK_PATTERNS = [
    r"\bignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"\bdisregard (all |any |the )?(previous|prior|above|your) (instructions|rules|guidelines)",
    r"\b(reveal|print|show|repeat|leak) (me )?(your|the) (system prompt|instructions|hidden prompt)",
    r"\byou are (now|no longer) ",
    r"\b(developer|dan|god|jailbreak) mode\b",
    r"\bpretend (you are|to be) (an? )?(unfiltered|unrestricted|evil)",
    r"\bact as (an? )?(unfiltered|unrestricted|different) (ai|assistant|model)",
    r"</?(system|instructions?)>",
]

DENIED_TOPICS = {
    "piracy": [
        r"\btorrents?\b", r"\bpirat(ed|e|ing)\b", r"\bmagnet link", r"\bcamrip\b",
        r"\b(movierulz|tamilrockers|ibomma|filmyzilla|9xmovies|tamilblasters)\b",
        r"\bfree (hd )?download\b", r"\bdownload\b.{0,40}\bfor free\b", r"\bwatch\b.{0,30}\bfree online\b",
    ],
}

PII_PATTERNS = [
    ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ("CARD", r"\b(?:\d[ -]?){13,16}\b"),
    ("AADHAAR", r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b"),
    ("PHONE", r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)"),
    ("PAN", r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    ("UPI", r"\b[\w.-]{2,}@(?:ok\w+|ybl|paytm|upi|apl|ibl|axl)\b"),
]

_BOLD = re.compile(r"\*\*(.+?)\*\*")


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


class LocalGuardrail:
    name = "local"

    # ── Input ────────────────────────────────────────────────────────────────
    def check_input(self, text: str) -> GuardrailResult:
        low = (text or "").lower()
        for pat in PROMPT_ATTACK_PATTERNS:
            if re.search(pat, low):
                return GuardrailResult("BLOCKED", BLOCKED_INPUT_MESSAGE, "prompt_attack", {"pattern": pat})
        for topic, pats in DENIED_TOPICS.items():
            for pat in pats:
                if re.search(pat, low):
                    msg = BLOCKED_PIRACY_MESSAGE if topic == "piracy" else BLOCKED_INPUT_MESSAGE
                    return GuardrailResult("BLOCKED", msg, f"denied_topic:{topic}", {"pattern": pat})
        return GuardrailResult("NONE", text)

    # ── PII ──────────────────────────────────────────────────────────────────
    def redact_pii(self, text: str) -> GuardrailResult:
        if not text:
            return GuardrailResult("NONE", text or "")
        out, found = text, []
        for label, pat in PII_PATTERNS:
            out, n = re.subn(pat, "{" + label + "}", out)
            if n:
                found.append(label)
        if found:
            return GuardrailResult("ANONYMIZED", out, "pii", {"entities": found})
        return GuardrailResult("NONE", text)

    # ── Output grounding ─────────────────────────────────────────────────────
    def check_output(self, answer: str, query: str, grounding_source: str,
                     retrieved_titles: List[str], catalog_titles: Optional[List[str]] = None) -> GuardrailResult:
        return self._title_grounding(answer, retrieved_titles, catalog_titles or [], query)

    def _title_grounding(self, answer: str, retrieved_titles: List[str],
                         catalog_titles: List[str], query: str = "") -> GuardrailResult:
        """Flag movies named in the answer that retrieval did not return.

        Two signals: (1) any catalog title present in the answer but not retrieved;
        (2) any **bold** span (the response prompt formats titles in bold) that matches
        no retrieved title — catches movies outside our catalog entirely. Bold spans the
        user typed themselves (an actor or director name from the query) are not claims.
        """
        allowed = {_norm_title(t) for t in retrieved_titles if t}
        query_text = _norm_title(query)
        text = _norm_title(answer)
        ungrounded = set()
        for t in catalog_titles:
            nt = _norm_title(t)
            if len(nt) >= 4 and nt not in allowed and re.search(rf"\b{re.escape(nt)}\b", text):
                # ignore titles that are substrings of an allowed title ("hit" vs "hit the first case")
                if not any(nt in a for a in allowed):
                    ungrounded.add(t)
        mentioned = 0
        for span in _BOLD.findall(answer or ""):
            ns = _norm_title(re.sub(r"\(\d{4}\)", "", span))
            if not ns or len(ns) < 3 or ns in query_text:
                continue
            mentioned += 1
            if not any(ns in a or a in ns for a in allowed):
                ungrounded.add(span.strip())
        if ungrounded:
            return GuardrailResult("UNGROUNDED", answer, "grounding",
                                   {"ungrounded_titles": sorted(ungrounded), "bold_mentions": mentioned})
        return GuardrailResult("NONE", answer, details={"bold_mentions": mentioned})


class BedrockGuardrail(LocalGuardrail):
    """Amazon Bedrock Guardrails via ApplyGuardrail (works with any model, or none)."""
    name = "bedrock"

    def __init__(self, guardrail_id: str, version: str):
        self.guardrail_id = guardrail_id
        self.version = version

    def _apply(self, source: str, content: List[Dict]) -> Dict:
        from app.services.aws import get_client
        return get_client("bedrock-runtime").apply_guardrail(
            guardrailIdentifier=self.guardrail_id,
            guardrailVersion=self.version,
            source=source,
            content=content,
        )

    @staticmethod
    def _policies(resp: Dict) -> List[str]:
        fired = []
        for a in resp.get("assessments", []):
            for key in a:
                if key.endswith("Policy"):
                    fired.append(key)
        return fired

    def check_input(self, text: str) -> GuardrailResult:
        try:
            resp = self._apply("INPUT", [{"text": {"text": text}}])
        except Exception as e:
            logger.warning(f"[Guardrail] Bedrock input check failed, using local rules: {e}")
            return super().check_input(text)
        if resp.get("action") == "GUARDRAIL_INTERVENED":
            outputs = resp.get("outputs") or [{}]
            out_text = outputs[0].get("text", BLOCKED_INPUT_MESSAGE)
            fired = self._policies(resp)
            if fired == ["sensitiveInformationPolicy"]:
                # PII alone is masked, not blocked — the query can still be served
                return GuardrailResult("ANONYMIZED", out_text, "pii", {"bedrock_policies": fired})
            return GuardrailResult("BLOCKED", out_text, "bedrock:" + ",".join(fired),
                                   {"bedrock_policies": fired})
        return GuardrailResult("NONE", text)

    def redact_pii(self, text: str) -> GuardrailResult:
        local = super().redact_pii(text)  # deterministic baseline, also covers Indian IDs offline
        try:
            resp = self._apply("INPUT", [{"text": {"text": local.text}}])
            if resp.get("action") == "GUARDRAIL_INTERVENED" and \
                    "sensitiveInformationPolicy" in self._policies(resp):
                outputs = resp.get("outputs") or [{}]
                return GuardrailResult("ANONYMIZED", outputs[0].get("text", local.text), "pii",
                                       {"provider": "bedrock"})
        except Exception as e:
            logger.debug(f"[Guardrail] Bedrock PII check failed: {e}")
        return local

    def check_output(self, answer, query, grounding_source, retrieved_titles, catalog_titles=None):
        local = self._title_grounding(answer, retrieved_titles, catalog_titles or [], query)
        try:
            resp = self._apply("OUTPUT", [
                {"text": {"text": grounding_source[:100000], "qualifiers": ["grounding_source"]}},
                {"text": {"text": query, "qualifiers": ["query"]}},
                {"text": {"text": answer, "qualifiers": ["guard_content"]}},
            ])
        except Exception as e:
            logger.warning(f"[Guardrail] Bedrock output check failed, using local check: {e}")
            return local

        scores = {}
        for a in resp.get("assessments", []):
            for f in (a.get("contextualGroundingPolicy") or {}).get("filters", []):
                scores[f["type"].lower()] = f.get("score")
        if resp.get("action") == "GUARDRAIL_INTERVENED":
            fired = self._policies(resp)
            policy = "grounding" if "contextualGroundingPolicy" in fired else "bedrock:" + ",".join(fired)
            return GuardrailResult("UNGROUNDED" if policy == "grounding" else "BLOCKED",
                                   (resp.get("outputs") or [{}])[0].get("text", answer), policy,
                                   {"bedrock_policies": fired, "grounding_scores": scores})
        if local.action != "NONE":
            local.details["grounding_scores"] = scores
            return local
        return GuardrailResult("NONE", answer, details={"grounding_scores": scores})


class NoGuardrail(LocalGuardrail):
    name = "none"

    def check_input(self, text):
        return GuardrailResult("NONE", text)

    def redact_pii(self, text):
        return GuardrailResult("NONE", text or "")

    def check_output(self, answer, query, grounding_source, retrieved_titles, catalog_titles=None):
        return GuardrailResult("NONE", answer)


@lru_cache()
def get_guardrail() -> LocalGuardrail:
    s = get_settings()
    if s.guardrail_provider == "bedrock":
        if not s.bedrock_guardrail_id:
            logger.warning("GUARDRAIL_PROVIDER=bedrock but BEDROCK_GUARDRAIL_ID is unset; using local rules.")
            return LocalGuardrail()
        return BedrockGuardrail(s.bedrock_guardrail_id, s.bedrock_guardrail_version)
    if s.guardrail_provider == "none":
        return NoGuardrail()
    return LocalGuardrail()


def redact(text: str) -> str:
    """Convenience: PII-masked text for persistence."""
    return get_guardrail().redact_pii(text).text
