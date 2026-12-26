import json
import re
from collections.abc import AsyncIterator
from typing import Protocol

import httpx
from pydantic_core import from_json

from app.config import Settings
from app.progress import token

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


class StreamFailure(Exception):
    """The provider stopped before a complete generation could be verified."""


def emit_answer(raw: str, sent: int = 0) -> int:
    """Project only the partial JSON answer string, never the citation metadata."""
    try:
        draft = from_json(raw, allow_partial="trailing-strings")
    except ValueError:
        return sent
    answer = draft.get("answer") if isinstance(draft, dict) else None
    if isinstance(answer, str) and len(answer) > sent:
        token(answer[sent:])
        return len(answer)
    return sent


class LLM(Protocol):
    async def complete(self, system: str, prompt: str) -> str: ...


class ProviderClient:
    """Only the configured provider receives the selected passages."""

    def __init__(self, config: Settings) -> None:
        self.config = config

    def _openai_request(
        self, system: str, prompt: str,
    ) -> tuple[str, dict[str, str], dict[str, object]]:
        cfg = self.config
        if not cfg.openai_api_key or not cfg.openai_model:
            raise RuntimeError("Missing OpenAI configuration")
        base_url = (cfg.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        payload: dict[str, object] = {
            "model": cfg.openai_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
        }
        if effort := (cfg.openai_reasoning_effort or "").strip():
            payload["reasoning_effort"] = effort
        headers = {"Authorization": f"Bearer {cfg.openai_api_key.get_secret_value()}"}
        return f"{base_url}/chat/completions", headers, payload

    async def _deltas(self, system: str, prompt: str) -> AsyncIterator[str]:
        url, headers, payload = self._openai_request(system, prompt)
        payload["stream"] = True
        async with httpx.AsyncClient(timeout=45) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        packet = json.loads(data)
                        if "error" in packet:
                            raise StreamFailure()
                        choices = packet["choices"]
                        if choices and (text := choices[0]["delta"].get("content")):
                            if not isinstance(text, str):
                                raise StreamFailure()
                            yield text
                    except (ValueError, KeyError, TypeError, AttributeError) as exc:
                        raise StreamFailure() from exc
        raise StreamFailure()

    async def stream_answer(self, system: str, prompt: str) -> str:
        if self.config.llm_provider != "openai":
            raw = await self.complete(system, prompt)
            emit_answer(raw)
            return raw
        raw = ""
        sent = 0
        async for delta in self._deltas(system, prompt):
            raw += delta
            # Thinking tags and JSON escape sequences may straddle provider packets.
            clean = _THINK_BLOCK.sub("", raw).lstrip()
            if "<think>" not in clean.lower() and not re.search(r"<[^>]*$", clean):
                sent = emit_answer(clean, sent)
        return _THINK_BLOCK.sub("", raw).strip()

    async def complete(self, system: str, prompt: str) -> str:
        cfg = self.config
        user = {"role": "user", "content": prompt}
        async with httpx.AsyncClient(timeout=45) as client:
            if cfg.llm_provider == "openai":
                url, headers, payload = self._openai_request(system, prompt)
                response = await client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
            else:
                if not cfg.anthropic_api_key or not cfg.anthropic_model:
                    raise RuntimeError("Missing Anthropic configuration")
                response = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": cfg.anthropic_api_key.get_secret_value(),
                        "anthropic-version": "2023-06-01",
                    },
                    json={"model": cfg.anthropic_model, "max_tokens": 1500,
                          "system": system, "messages": [user]},
                )
                response.raise_for_status()
                content = "".join(
                    block["text"] for block in response.json()["content"] if block["type"] == "text"
                )
        if not isinstance(content, str):
            raise ValueError("Expected text output")
        if cfg.llm_provider == "openai":
            return _THINK_BLOCK.sub("", content).strip()
        return content

