"""app/services/llm_service.py — LLM abstraction: Amazon Bedrock (Converse API), Anthropic, OpenAI, or none.

`LLM_PROVIDER=bedrock` calls the Bedrock Converse API, which has one request/response shape
for every Bedrock text model (Claude, Amazon Nova, Llama, Mistral ...), so switching models
is a config change (`BEDROCK_LLM_MODEL_ID`), not a code change.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Optional

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LLMUsage:
    """Cumulative token usage — reported by the eval harness."""
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    by_model: Dict[str, int] = field(default_factory=dict)

    def add(self, model: str, inp: int, out: int) -> None:
        self.calls += 1
        self.input_tokens += inp or 0
        self.output_tokens += out or 0
        self.by_model[model] = self.by_model.get(model, 0) + 1


class LLMService:
    def __init__(self, provider: str, enabled: bool, model: str, api_key: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key
        self.model = model
        self.enabled = enabled
        self.usage = LLMUsage()
        if self.enabled:
            logger.info(f"LLM provider: {provider} ({model})")
        else:
            logger.info("LLM disabled — using template responses.")

    def generate(self, prompt: str, system: str = "", max_tokens: int = 512,
                 model: Optional[str] = None) -> str:
        """Return the model's text, or "" on failure so callers fall back to templates."""
        if not self.enabled:
            return ""
        try:
            if self.provider == "bedrock":
                return self._call_bedrock(prompt, system, max_tokens, model or self.model)
            if self.provider == "anthropic":
                return self._call_anthropic(prompt, system, max_tokens, model or self.model)
            if self.provider == "openai":
                return self._call_openai(prompt, system, max_tokens, model or self.model)
        except Exception as e:
            logger.warning(f"LLM call failed ({e}), falling back to template.")
        return ""

    # ── Amazon Bedrock ────────────────────────────────────────────────────────

    def _call_bedrock(self, prompt: str, system: str, max_tokens: int, model: str) -> str:
        from app.services.aws import get_client

        kwargs = {
            "modelId": model,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": max_tokens},
        }
        if system:
            kwargs["system"] = [{"text": system}]
        resp = get_client("bedrock-runtime").converse(**kwargs)

        usage = resp.get("usage") or {}
        self.usage.add(model, usage.get("inputTokens", 0), usage.get("outputTokens", 0))

        stop = resp.get("stopReason")
        if stop == "guardrail_intervened":
            logger.warning("[Bedrock] Guardrail intervened on model output.")
        blocks = resp["output"]["message"]["content"]
        return "".join(b.get("text", "") for b in blocks).strip()

    # ── Anthropic API ─────────────────────────────────────────────────────────

    def _call_anthropic(self, prompt: str, system: str, max_tokens: int, model: str) -> str:
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key)
        kwargs = {"model": model, "max_tokens": max_tokens,
                  "messages": [{"role": "user", "content": prompt}]}
        if system:
            kwargs["system"] = system
        response = client.messages.create(**kwargs)
        self.usage.add(model, response.usage.input_tokens, response.usage.output_tokens)
        return "".join(b.text for b in response.content if getattr(b, "type", "") == "text")

    # ── OpenAI ────────────────────────────────────────────────────────────────

    def _call_openai(self, prompt: str, system: str, max_tokens: int, model: str) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(model=model, messages=msgs, max_tokens=max_tokens)
        if resp.usage:
            self.usage.add(model, resp.usage.prompt_tokens, resp.usage.completion_tokens)
        return resp.choices[0].message.content


@lru_cache()
def get_llm_service() -> LLMService:
    s = get_settings()
    model = {
        "bedrock": s.bedrock_llm_model_id,
        "anthropic": s.anthropic_model,
        "openai": s.openai_model,
    }.get(s.llm_provider, "")
    key = {"anthropic": s.anthropic_api_key, "openai": s.openai_api_key}.get(s.llm_provider)
    return LLMService(provider=s.llm_provider, enabled=s.is_llm_enabled, model=model, api_key=key)
