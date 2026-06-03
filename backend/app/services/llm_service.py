"""app/services/llm_service.py — LLM abstraction (Claude / none fallback)."""
from __future__ import annotations
from functools import lru_cache
from typing import List, Optional

from app.config import get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


class LLMService:
    def __init__(self, provider: str, api_key: Optional[str] = None):
        self.provider = provider
        self.api_key = api_key
        self.enabled = provider != "none" and bool(api_key)
        if self.enabled:
            logger.info(f"LLM provider: {provider}")
        else:
            logger.info("LLM disabled — using template responses.")

    def generate(self, prompt: str, system: str = "", max_tokens: int = 512) -> str:
        if not self.enabled:
            return ""
        try:
            if self.provider == "anthropic":
                return self._call_anthropic(prompt, system, max_tokens)
            if self.provider == "openai":
                return self._call_openai(prompt, system, max_tokens)
        except Exception as e:
            logger.warning(f"LLM call failed ({e}), falling back to template.")
        return ""

    def _call_anthropic(self, prompt: str, system: str, max_tokens: int) -> str:
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key)
        msgs = [{"role": "user", "content": prompt}]
        kwargs = {"model": "claude-haiku-4-5-20251001", "max_tokens": max_tokens, "messages": msgs}
        if system:
            kwargs["system"] = system
        response = client.messages.create(**kwargs)
        return response.content[0].text

    def _call_openai(self, prompt: str, system: str, max_tokens: int) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(
            model="gpt-4o-mini", messages=msgs, max_tokens=max_tokens
        )
        return resp.choices[0].message.content


@lru_cache()
def get_llm_service() -> LLMService:
    s = get_settings()
    key = s.anthropic_api_key if s.llm_provider == "anthropic" else s.openai_api_key
    return LLMService(provider=s.llm_provider, api_key=key)
