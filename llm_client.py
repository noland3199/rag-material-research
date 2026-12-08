"""
llm_client.py — Unified LLM interface supporting multiple providers.

Supported providers
-------------------
  openai      → GPT-4o, GPT-4o-mini, o1, o3, o4-mini
  anthropic   → Claude Sonnet (strong CoT, 200 k ctx)
  google      → Gemini Pro / Flash  (long context window)
  deepseek    → DeepSeek-R1  (price-performance leader for scientific reasoning)
  ollama      → Any locally-hosted model (Llama-3, Mistral, etc.)

Set via LLMConfig.provider + LLMConfig.model.
API keys are read from environment variables (see LLMConfig).
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("graphrag.llm")


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class LLMConfig:
    provider: str = "openai"          # openai | anthropic | google | deepseek | ollama
    model: str = "gpt-4o"
    temperature: float = 0.0          # 0 for deterministic extraction
    max_tokens: int = 8192
    timeout: int = 120                # seconds
    # Keys resolved from env if not supplied directly
    api_key: Optional[str] = None
    base_url: Optional[str] = None    # for ollama or custom endpoints

    # Recommended presets (provider, model) by use-case
    PRESETS: dict = field(default_factory=lambda: {
        "extraction":  ("openai",    "gpt-4o"),                      # structured extraction
        "reasoning":   ("deepseek",  "deepseek-reasoner"),           # R1 CoT
        "long_ctx":    ("google",    "gemini-2.5-pro"),              # long context window
        "local":       ("ollama",    "llama3.1:8b"),                 # no API cost
        "anthropic":   ("anthropic", "claude-sonnet-4-5"),           # 200k, strong CoT
    })

    def resolve_key(self) -> str:
        if self.api_key:
            return self.api_key
        env_map = {
            "openai":    "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "google":    "GOOGLE_API_KEY",
            "deepseek":  "DEEPSEEK_API_KEY",
            "ollama":    "",  # no key needed
        }
        env_var = env_map.get(self.provider, "")
        key = os.environ.get(env_var, "") if env_var else ""
        if not key and self.provider != "ollama":
            log.warning(
                f"API key not found. Set the {env_var} environment variable "
                f"or pass api_key= to LLMConfig."
            )
        return key


# ── Base client ───────────────────────────────────────────────────────────────

class LLMClient:
    """
    Thin wrapper that provides a uniform .complete() and .extract_json() API
    across providers.
    """

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._client = None
        log.info(f"LLM provider: {config.provider} / model: {config.model}")

    # ── Public API ────────────────────────────────────────────────────────────

    def complete(self, system: str, user: str) -> str:
        """Return the assistant text for a single system+user turn."""
        provider = self.config.provider
        if provider == "openai":
            return self._openai(system, user)
        elif provider == "anthropic":
            return self._anthropic(system, user)
        elif provider == "google":
            return self._google(system, user)
        elif provider == "deepseek":
            return self._deepseek(system, user)
        elif provider == "ollama":
            return self._ollama(system, user)
        else:
            raise ValueError(f"Unknown provider: {provider!r}")

    def extract_json(self, system: str, user: str) -> dict | list:
        """
        Like complete(), but post-processes the response to extract valid JSON.
        Strips markdown fences, retries once on parse failure.
        """
        raw = self.complete(system, user)
        try:
            return _parse_json(raw)
        except ValueError:
            retry_user = (
                user
                + "\n\nYour previous response was not valid JSON. "
                "Return only the JSON object."
            )
            raw = self.complete(system, retry_user)
            return _parse_json(raw)

    # ── Provider implementations ──────────────────────────────────────────────

    def _openai(self, system: str, user: str) -> str:
        try:
            import openai
        except ImportError:
            raise ImportError("pip install openai")
        if self._client is None:
            self._client = openai.OpenAI(
                api_key=self.config.resolve_key(),
                timeout=self.config.timeout,
            )
        kwargs: dict = {}
        is_reasoning_model = self.config.model.startswith(("o1", "o3", "o4"))
        if is_reasoning_model:
            # o1/o3/o4-mini-style reasoning models reject temperature and max_tokens.
            kwargs["max_completion_tokens"] = self.config.max_tokens
        else:
            kwargs["temperature"] = self.config.temperature
            kwargs["max_tokens"] = self.config.max_tokens
        resp = self._client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            **kwargs,
        )
        return resp.choices[0].message.content or ""

    def _anthropic(self, system: str, user: str) -> str:
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install anthropic")
        if self._client is None:
            self._client = anthropic.Anthropic(
                api_key=self.config.resolve_key(),
                timeout=self.config.timeout,
            )
        resp = self._client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        if getattr(resp, "stop_reason", None) == "max_tokens":
            log.warning("Anthropic response hit max_tokens; the JSON may be cut off.")
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")

    def _google(self, system: str, user: str) -> str:
        """
        Google Gemini via the google-genai SDK (the google-generativeai
        package is deprecated).
        """
        try:
            from google import genai
        except ImportError:
            raise ImportError("pip install google-genai")
        if self._client is None:
            self._client = genai.Client(api_key=self.config.resolve_key())
        resp = self._client.models.generate_content(
            model=self.config.model,
            contents=user,
            config=genai.types.GenerateContentConfig(
                system_instruction=system,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_tokens,
            ),
        )
        return resp.text or ""

    def _deepseek(self, system: str, user: str) -> str:
        """
        DeepSeek-R1 via the DeepSeek API (OpenAI-compatible endpoint).
        https://platform.deepseek.com/
        """
        try:
            import openai
        except ImportError:
            raise ImportError("pip install openai  # DeepSeek uses OpenAI client")
        if self._client is None:
            self._client = openai.OpenAI(
                api_key=self.config.resolve_key(),
                base_url="https://api.deepseek.com/v1",
                timeout=self.config.timeout,
            )
        kwargs: dict = {"max_tokens": self.config.max_tokens}
        if self.config.model != "deepseek-reasoner":
            # deepseek-reasoner (R1) doesn't accept temperature.
            kwargs["temperature"] = self.config.temperature
        resp = self._client.chat.completions.create(
            model=self.config.model,         # "deepseek-reasoner" for R1
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            **kwargs,
        )
        return resp.choices[0].message.content or ""

    def _ollama(self, system: str, user: str) -> str:
        """
        Local Ollama server (default: http://localhost:11434).
        No API key required.
        """
        import urllib.request
        base = self.config.base_url or "http://localhost:11434"
        url = f"{base}/api/chat"
        payload = json.dumps({
            "model": self.config.model,
            "stream": False,
            "options": {"temperature": self.config.temperature},
            "messages": [
                {"role": "system",    "content": system},
                {"role": "user",      "content": user},
            ],
        }).encode()
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
            data = json.loads(resp.read())
        return data.get("message", {}).get("content", "")


# ── JSON parsing helper ───────────────────────────────────────────────────────

def _parse_json(text: str) -> dict | list:
    """
    Strip markdown fences and parse JSON robustly. Starts from whichever of
    `{`/`[` appears first and uses raw_decode so trailing text after the
    JSON object (common with reasoning models) doesn't break parsing.
    """
    import re
    # Remove ```json ... ``` or ``` ... ```
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = text.replace("```", "").strip()

    candidates = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if candidates:
        idx = min(candidates)
        try:
            obj, _ = json.JSONDecoder().raw_decode(text, idx)
            return obj
        except json.JSONDecodeError:
            pass
    raise ValueError(f"No valid JSON found in LLM response:\n{text[:500]}")
