import re
from typing import Protocol

import httpx

from app.config import Settings

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


class LLM(Protocol):
    async def complete(self, system: str, prompt: str) -> str: ...


class ProviderClient:
    """Only the configured provider receives the selected passages."""

    def __init__(self, config: Settings) -> None:
        self.config = config

    async def complete(self, system: str, prompt: str) -> str:
        cfg = self.config
        user = {"role": "user", "content": prompt}
        async with httpx.AsyncClient(timeout=45) as client:
            if cfg.llm_provider == "openai":
                if not cfg.openai_api_key or not cfg.openai_model:
                    raise RuntimeError("Missing OpenAI configuration")
                base_url = (cfg.openai_base_url or "https://api.openai.com/v1").rstrip("/")
                payload: dict[str, object] = {
                    "model": cfg.openai_model,
                    "messages": [{"role": "system", "content": system}, user],
                    "response_format": {"type": "json_object"},
                }
                if effort := (cfg.openai_reasoning_effort or "").strip():
                    payload["reasoning_effort"] = effort
                response = await client.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {cfg.openai_api_key.get_secret_value()}"},
                    json=payload,
                )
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

