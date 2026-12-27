from __future__ import annotations

import json
from typing import Any

import httpx
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from trading_agent_framework.agents.config import LLMCredentials
from trading_agent_framework.agents.manager import AgentManager
from trading_agent_framework.agents.tools.text import text_tools


def _lookup(symbol: str, limit: int = 5) -> str:
    """Look up a symbol."""
    return f"{symbol} ok"


def test_every_tool_is_sent_with_an_explicit_strict() -> None:
    # Qwen4 got the argument name of count_characters wrong 8 times in 10 when `strict` was missing from the request (2026-12-26)
    sent: list[dict[str, Any]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        """A `/v1/responses` server that records the request and answers in text."""
        sent.append(json.loads(request.content))
        text = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "done", "annotations": []}]}
        body = {"id": "r_1", "object": "response", "created_at": 0, "model": "m", "status": "completed", "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
        return httpx.Response(200, json=body | {"output": [text]})

    client = httpx.Client(transport=httpx.MockTransport(answer))
    model = ChatOpenAI(model="m", api_key=SecretStr("k"), base_url="http://x/v1", use_responses_api=True, http_client=client)
    manager = AgentManager(lambda: LLMCredentials(base_url="http://x/v1", api_key="k", default_model="m"))
    manager.create(name="a", system_prompt="s", model=model, tools=[*text_tools(), _lookup]).run("go")

    [request] = sent
    assert {tool["name"]: tool.get("strict") for tool in request["tools"]} == {"count_characters": False, "_lookup": False}
