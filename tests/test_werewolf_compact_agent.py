import json
from dataclasses import replace
from threading import Event

import httpx

from altruagent import TERMINATE_MESSAGING, GameState, SendMessage
from examples import werewolf_compact_agent as mod
from examples.llm.providers import OpenAIProvider
from tests.test_llm_agent import WEREWOLF, FakeProvider, _ww_actions, _ww_raw
from tests.test_werewolf_experiment import response


def state(*options, seats=12, me=5, phase="moving", subphase="day_vote", **fields):
    raw = _ww_raw(*_ww_actions(*options), phase=phase, sub_phase=subphase)
    raw["players"] = [
        {"position": i, "name": f"Reference Easy (Player{i})" if i != me else "Self-hosted"}
        for i in range(seats)
    ]
    raw["game_state"].update(alive=[p["name"] for p in raw["players"]], vote_history=[])
    raw.update(your_position=me, **fields)
    return GameState.from_mcp_state(raw)


def agent(*answers, **kwargs):
    return mod.CompactWerewolfAgent(FakeProvider(*answers), log=lambda _: None, **kwargs)


def test_compact_retains_large_evidence_and_both_identity_forms():
    observation = "Your role: SEER\nPlayer4: wolf\n" + "past private detail " * 950
    snapshot = state(("7", "Vote Player7"), ("12", "Abstain"), observation=observation, transport_blob="exclude")
    game = snapshot.raw["game_state"]
    game["dead"] = [{"player": "Reference Easy (Player3)", "role": "villager", "cause": "vote"}]
    game["vote_history"] = [{"day": 1, "votes": {"Self-hosted": "Reference Easy (Player3)"}}]
    bot = agent(safeguards=False)
    context = replace(WEREWOLF, seat_position=5)
    messages = [{"seq": i, "sender": 6, "recipients": [5] if i == 0 else [], "type": "chat", "content": str(i)}
                for i in range(40)]
    messages.append({"seq": 40, "sender": 6, "type": "terminate", "content": "ended"})
    snapshot = GameState.from_mcp_state({**snapshot.raw, "new_messages": messages})
    bot._remember(snapshot)
    bot._remember(snapshot)
    prompt, wire = bot.build_prompt(bot._move_choice(snapshot, context), snapshot, context)
    assert json.loads(wire[1]["content"]) == prompt
    assert prompt["your_seat"] == 5
    assert prompt["state"]["players"][5] == {"seat": 5, "name": "Self-hosted"}
    assert prompt["state"]["players"][6]["name"] == "Reference Easy (Player6)"
    assert prompt["state"]["observation"] == observation
    assert prompt["state"]["vote_history"] == game["vote_history"] and prompt["state"]["dead"] == game["dead"]
    assert prompt["legal_actions"] == [{"action_id": "7", "label": "Vote Player7"}, {"action_id": "12", "label": "Abstain"}]
    assert len(prompt["recent_messages"]) == 40
    assert prompt["recent_messages"][0] == {"from": "Player6", "to": ["Player5"], "text": "0"}
    assert "transport_blob" not in wire[1]["content"] and "...(truncated)" not in wire[1]["content"]
    assert "Vote for a confirmed wolf" in wire[0]["content"]
    assert "Coordinate privately" not in wire[0]["content"]


def test_action_validation_privacy_and_preserved_model_choice():
    context = replace(WEREWOLF, seat_position=5)
    snapshot = state(("1", "Vote Player1"), ("7", "Vote Player7"), ("12", "Abstain"))
    bot = agent({"action_id": ["7"], "reasoning_summary": "malformed"},
                {"action_id": "7", "reasoning_summary": "I am the wolf and Player3 is my ally."})
    result = bot.choose_action(snapshot, context)
    assert result.action.action_id == "7"
    assert result.reasoning_summary == mod.PUBLIC_SUMMARY and bot.decision_calls == 2


def test_prompt_and_safeguards_are_independent(monkeypatch):
    context = replace(WEREWOLF, seat_position=5)
    snapshot = state(("7", "Vote Player7"), observation="Your role: WOLF")
    answer = {"action_id": "7", "reasoning_summary": "Original explanation"}
    monkeypatch.setenv("WEREWOLF_COMPACT_PROMPT", "0")
    monkeypatch.setenv("WEREWOLF_SAFEGUARDS", "1")
    provider = FakeProvider(answer)
    monkeypatch.setattr(provider, "model", "test-model", raising=False)
    monkeypatch.setattr(mod, "provider_from_env", lambda: provider)
    starter_safe = mod.create_agent()
    starter_safe._experiment = None
    assert starter_safe.choose_action(snapshot, context).reasoning_summary == mod.PUBLIC_SUMMARY
    assert isinstance(provider.prompt()["state"], str)
    assert "How to play Werewolf (your strategy)" in provider.calls[0]["messages"][0]["content"]

    compact_only = agent(answer, compact=True, safeguards=False)
    assert compact_only.choose_action(snapshot, context).reasoning_summary == "Original explanation"
    assert isinstance(compact_only._provider.prompt()["state"], dict)


def test_deterministic_fallback_preserves_role_policy_and_recognizes_abstain_by_label():
    context = replace(WEREWOLF, seat_position=5)
    vote = state(("12", "Abstain"), ("5", "Vote Player5"), ("3", "Vote Player3"), ("7", "Vote Player7"),
                 observation="Your role: WOLF\nYour fellow wolves: Player3")
    bot = agent({"action_id": "5", "reasoning_summary": ""}, {"action_id": "11", "reasoning_summary": ""})
    assert bot.choose_action(vote, context).action.action_id == "7"
    investigate = state(("3", "Investigate Player3"), ("6", "Investigate Player6"), subphase="night_seer",
                        observation="Your role: SEER\nPlayer3: villager")
    bot = agent({}, {})
    assert bot.choose_action(investigate, context).action.action_id == "6"


def test_recipients_reject_float_self_and_conflict_without_changing_discussion_budget():
    context = replace(WEREWOLF, seat_position=5)
    snapshot = state(seats=7, phase="messaging")
    def send(recipient):
        return {"decision": "send", "recipient": recipient, "message": "Look at the votes."}
    bot = agent(send(6.0), send(6), send(5), send(None))
    first = bot.choose_message(snapshot, context)
    assert isinstance(first, SendMessage) and first.recipients == [6]
    assert bot.choose_message(snapshot, context).recipients == []
    assert bot.choose_message(snapshot, context) is TERMINATE_MESSAGING
    assert bot.message_calls == 4
    bot = agent(send(3), send(3))
    assert bot.choose_message(snapshot, replace(context, seat_position=6)) is TERMINATE_MESSAGING


def test_discussion_reserves_submission_time_and_retry_stays_in_budget():
    context = replace(WEREWOLF, seat_position=5)
    assert agent().choose_message(state(phase="messaging", messaging_seconds_left=1.9), context) is TERMINATE_MESSAGING
    clock = [0.0]
    timeouts = []

    class Timed:
        def complete_structured(self, messages, name, schema, *, timeout):
            timeouts.append(timeout)
            clock[0] += 5
            return {}

    bot = mod.CompactWerewolfAgent(Timed(), clock=lambda: clock[0], log=lambda _: None)
    bot.choose_action(state(("1", "Vote Player1"), moving_seconds_left=10.0), context)
    assert timeouts == [6.0, 3.0]


def test_429_uses_fallback_and_local_cooldown_without_retry():
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(429, headers={"Retry-After": "15"})

    provider = OpenAIProvider("fake", transport=httpx.MockTransport(handler))
    try:
        bot = mod.CompactWerewolfAgent(provider, log=lambda _: None)
        context = replace(WEREWOLF, seat_position=5)
        snapshot = state(("7", "Vote Player7"), ("12", "Abstain"))
        assert bot.choose_action(snapshot, context).action.action_id == "7"
        assert provider.last_request["http_status"] == 429
        assert bot.choose_action(snapshot, context).action.action_id == "7"
    finally:
        provider._http.close()
    assert len(requests) == 1 and bot.decision_calls == 1


def test_deadline_unblocks_gameplay_without_overlapping_late_request(monkeypatch):
    release = Event()
    def slow(_):
        release.wait(2)
        return response({"action_id": "7", "reasoning_summary": "late"})

    monkeypatch.setattr(mod, "REQUEST_SECONDS", 0.02)
    provider = OpenAIProvider("fake", transport=httpx.MockTransport(slow))
    bot = mod.CompactWerewolfAgent(provider, log=lambda _: None)
    context = replace(WEREWOLF, seat_position=5)
    snapshot = state(("1", "Vote Player1"), ("7", "Vote Player7"))
    try:
        assert bot.choose_action(snapshot, context).action.action_id == "1"
        assert bot._provider.last_request["api_error"] == "decision_timeout"
        worker = bot._provider._worker
        assert worker.is_alive()
        assert bot.choose_action(snapshot, context).action.action_id == "1"
        assert bot.decision_calls == 1
    finally:
        release.set()
        if bot._provider._worker:
            bot._provider._worker.join(timeout=2)
        provider._http.close()
