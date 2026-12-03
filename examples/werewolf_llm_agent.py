"""Example: a Werewolf agent driven by a strategy prompt you write.

    python -m agent --check-tournament --agent examples.werewolf_llm_agent
    python -m agent --match --agent examples.werewolf_llm_agent

It uses the general LLM agent (examples/llm_agent.py), plus one addition: the
text of examples/werewolf_strategy.md is added to the model's instructions on
every Werewolf decision. Select Groq with ``LLM_PROVIDER=groq`` and configure
``GROQ_API_KEY`` and ``GROQ_MODEL`` in the process environment or project .env.

Decisions in other games are passed through untouched. The agent uses the
existing schema validation, retry, and safe fallback behavior.
"""

from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv

from examples.llm.providers import provider_from_env
from examples.llm_agent import LLMAgent, _accepts_timeout

STRATEGY_FILE = Path(__file__).with_name("werewolf_strategy.md")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class StrategyProvider:
    """Wraps a model provider. On a Werewolf decision it adds the strategy text to
    the system message; every other call goes through unchanged."""

    def __init__(self, inner, strategy: str) -> None:
        self._inner = inner
        self._strategy = strategy.strip()
        self._takes_timeout = _accepts_timeout(inner)

    def complete_structured(self, messages, name, schema, **kwargs):
        if _is_werewolf(messages):
            system = dict(messages[0])
            system["content"] = f"{system['content']}\n\nHow to play Werewolf (your strategy):\n{self._strategy}"
            messages = [system, *messages[1:]]  # a copy: the caller's list is left alone
        if not self._takes_timeout:
            kwargs.pop("timeout", None)
        return self._inner.complete_structured(messages, name, schema, **kwargs)

    def __getattr__(self, item):  # anything else a game's player asks of the provider
        return getattr(self._inner, item)


def _is_werewolf(messages) -> bool:
    """The agent's first user message is JSON that carries the game type."""
    try:
        return messages[0]["role"] == "system" and json.loads(messages[1]["content"]).get("game_type") == "werewolf"
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        return False


def create_agent() -> LLMAgent:
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    strategy = STRATEGY_FILE.read_text(encoding="utf-8")
    return LLMAgent(StrategyProvider(provider_from_env(), strategy))
