"""Tests for examples/werewolf_llm_agent.py, using a fake model provider (no network, no key)."""

import json
from types import SimpleNamespace

import examples.werewolf_llm_agent as mod
from altruagent import SendMessage, WithReasoning
from examples.llm.providers import GroqProvider
from examples.llm_agent import LLMAgent


class FakeProvider:
    def __init__(self):
        self.calls = []

    def complete_structured(self, messages, name, schema, **kwargs):
        self.calls.append(messages)
        return {"action_id": "3", "reasoning_summary": "Voting for Player3, the most suspected."}


class NoTimeoutProvider:
    """A provider written before `timeout` existed."""

    def __init__(self):
        self.calls = 0

    def complete_structured(self, messages, name, schema):
        self.calls += 1
        return {}


def request(game_type):
    return [
        {"role": "system", "content": "BASE INSTRUCTIONS"},
        {"role": "user", "content": json.dumps({"game_type": game_type, "decision": "choose_action"})},
    ]


def vote_state():
    legal = [SimpleNamespace(action_id=str(s), label=f"Vote to eliminate Player{s}", input={}, raw={}) for s in (1, 2, 3)]
    legal.append(SimpleNamespace(action_id="7", label="Abstain", input={}, raw={}))
    return SimpleNamespace(
        phase="moving", legal_actions=legal, new_messages=[], state_version=1,
        raw={"observation": "=== Werewolf ===\nYour role: VILLAGER", "your_position": 0},
    )


def test_strategy_is_added_on_a_werewolf_decision_without_changing_the_callers_list():
    inner = FakeProvider()
    messages = request("werewolf")
    mod.StrategyProvider(inner, "MY STRATEGY").complete_structured(messages, "choose_action", {})
    sent = inner.calls[0][0]["content"]
    assert "BASE INSTRUCTIONS" in sent and "MY STRATEGY" in sent
    assert messages[0]["content"] == "BASE INSTRUCTIONS"  # the caller's copy is untouched


def test_other_games_pass_through_unchanged():
    inner = FakeProvider()
    mod.StrategyProvider(inner, "MY STRATEGY").complete_structured(request("pokemon_vgc_doubles_draft"), "choose_action", {})
    assert inner.calls[0][0]["content"] == "BASE INSTRUCTIONS"


def test_a_timeout_is_dropped_for_a_provider_that_does_not_take_one():
    inner = NoTimeoutProvider()
    mod.StrategyProvider(inner, "S").complete_structured(request("werewolf"), "choose_action", {}, timeout=5.0)
    assert inner.calls == 1


def test_the_agent_sends_the_strategy_file_to_the_model(monkeypatch):
    provider = FakeProvider()
    dotenv_calls = []
    monkeypatch.setattr(mod, "load_dotenv", lambda **kwargs: dotenv_calls.append(kwargs))
    monkeypatch.setattr(mod, "provider_from_env", lambda: provider)
    agent = mod.create_agent()
    move = agent.choose_action(vote_state(), SimpleNamespace(game_type="werewolf", seat_position=0))
    system = provider.calls[0][0]["content"]
    assert "do not abstain merely because the evidence is incomplete" in system
    chosen = move.action if hasattr(move, "action") else move
    assert chosen.action_id == "3"
    assert dotenv_calls == [{"dotenv_path": mod.PROJECT_ROOT / ".env", "override": False}]


def test_groq_backed_agent_preserves_strategy_legal_action_and_messaging_flow():
    responses = [
        '{"action_id":"3","reasoning_summary":"Voting based on public evidence."}',
        '{"decision":"send","message":"Please explain the vote before we decide.","recipient":null}',
    ]
    calls = []

    class MockGroqClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        def create(self, **request_args):
            calls.append(request_args)
            text = responses.pop(0)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text, refusal=None))])

    provider = GroqProvider("fake-key", "openai/gpt-oss-20b", client=MockGroqClient())
    agent = LLMAgent(mod.StrategyProvider(provider, "WEREWOLF STRATEGY"), log=lambda _: None)
    context = SimpleNamespace(game_type="werewolf", seat_position=0)

    move = agent.choose_action(vote_state(), context)
    assert isinstance(move, WithReasoning)
    assert move.action.action_id == "3"
    assert "WEREWOLF STRATEGY" in calls[0]["messages"][0]["content"]
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[0]["response_format"]["json_schema"]["strict"] is True
    action_schema = calls[0]["response_format"]["json_schema"]["schema"]
    assert action_schema["properties"]["action_id"]["enum"] == ["1", "2", "3", "7"]
    assert action_schema["required"] == ["action_id", "reasoning_summary"]
    assert action_schema["additionalProperties"] is False

    messaging = vote_state()
    messaging.phase = "messaging"
    messaging.state_version = 2
    message = agent.choose_message(messaging, context)
    assert isinstance(message, SendMessage)
    assert message.content == "Please explain the vote before we decide."
    assert calls[1]["response_format"]["type"] == "json_schema"
    assert calls[1]["response_format"]["json_schema"]["strict"] is True
    message_schema = calls[1]["response_format"]["json_schema"]["schema"]
    assert message_schema["properties"]["decision"]["enum"] == ["send", "end"]
    assert message_schema["properties"]["recipient"]["type"] == ["integer", "null"]
    assert set(message_schema["required"]) == {"decision", "message", "recipient"}
