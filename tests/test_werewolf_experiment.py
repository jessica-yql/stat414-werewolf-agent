import json
import stat

import httpx

from altruagent import TERMINATE_MESSAGING
from altruagent.runner import run_game
from examples import werewolf_llm_agent
from examples.llm.providers import OpenAIProvider
from examples.llm.werewolf_experiment import WerewolfExperiment
from scripts.replay_werewolf_prompts import replay
from scripts.summarize_werewolf_experiments import summarize
from tests.test_llm_agent import WEREWOLF, ScriptedGame, _ww, _ww_actions, _ww_raw


def response(answer, *, usage=True):
    payload = {"choices": [{"message": {"content": json.dumps(answer)}}]}
    if usage:
        payload["usage"] = {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}
    return httpx.Response(200, json=payload)


def make_agent(handler, directory, monkeypatch, *, log=lambda _: None):
    key = "mock-private-credential"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setenv("WEREWOLF_AGENT_VERSION", "baseline-test")
    provider = OpenAIProvider(key, model="test-model", transport=httpx.MockTransport(handler))
    experiment = WerewolfExperiment(provider.model, directory=directory, log=log)
    return werewolf_llm_agent.WerewolfAgent(
        werewolf_llm_agent.StrategyProvider(provider, "starter strategy"), experiment=experiment, log=log
    )


def read_log(directory):
    path, = directory.glob("*.jsonl")
    return path, [json.loads(line) for line in path.read_text().splitlines()]


def test_match_links_vote_evidence_and_separates_terminal_roles(tmp_path, monkeypatch):
    replies = iter([
        response({"decision": "send", "message": "Let's check the vote record.", "recipient": None}, usage=False),
        response({"action_id": "4", "reasoning_summary": "Player4 voted for Player5 the whole game.",
                  "authorization": "mock-private-credential"}),
    ])
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return next(replies)

    agent = make_agent(handler, tmp_path, monkeypatch)
    discuss = _ww_raw(phase="messaging", my_turn=False, messages=[(1, 5, "Player4 looks suspicious.")])
    vote = _ww_raw(*_ww_actions(("0", "Vote Player0"), ("4", "Vote Player4")), version=5)
    votes = [{"day": 1, "Player4": "Player5"}, {"day": 2, "Player4": "Player3"}]
    for state in (discuss, vote):
        state["game_state"].update(day=3, vote_history=votes)
        state["observation"] = "Your role: SEER. Player4 investigated as wolf. mock-private-credential"
    terminal = _ww_raw(my_turn=False, terminal=True)
    result = {"status": "completed", "your_return": -1, "result": {"seats": {
        WEREWOLF.agent_id: {"outcome": "loss"}, "other": {"role": "TERMINAL_ONLY"},
    }}}
    game = ScriptedGame([discuss, vote, terminal], result, send_results=[{"phase": "moving"}])
    run_game(game, WEREWOLF, agent, now=iter((10.0, 22.0)).__next__)

    path, events = read_log(tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [e["event"] for e in events] == [
        "decision_input", "inference_request", "decision_output",
        "decision_input", "inference_request", "decision_output", "match_end",
    ]
    inputs = [e for e in events if e["event"] == "decision_input"]
    assert inputs[1]["game_state"]["vote_history"] == votes
    assert inputs[1]["recent_messages"] == [{"from": "Player5", "to": "everyone", "text": "Player4 looks suspicious."}]
    assert "Player4 investigated as wolf." in inputs[1]["observation"]
    assert requests[1]["response_format"]["json_schema"]["strict"] is True
    assert requests[1]["messages"][0]["content"].endswith("starter strategy")
    assert events[4]["model_response"]["reasoning_summary"] == "Player4 voted for Player5 the whole game."
    assert game.play_calls[0]["action_id"] == events[5]["selected"]["action_id"] == "4"
    assert events[1]["request_type"] == "discussion" and events[1]["total_tokens"] is None
    assert events[4]["request_type"] == "voting" and events[4]["http_status"] == 200
    assert events[4]["latency_ms"] >= 0 and events[4]["role"] == "seer" and events[4]["day"] == 3
    assert all(e["agent_version"] == "baseline-test" and e["match_id"] == "w" for e in events)
    final = events[-1]
    assert final["visibility"] == "post_game" and final["outcome"] == "lost"
    assert final["duration_seconds"] == 12 and final["total_tokens"] == 10
    assert final["requests"] == 2 and final["requests_with_total_tokens"] == 1
    assert "TERMINAL_ONLY" not in json.dumps(events[:-1])
    assert "TERMINAL_ONLY" in json.dumps(final)
    assert "mock-private-credential" not in path.read_text()
    assert "authorization" not in path.read_text()
    report, = summarize([path])
    assert report["outcomes"] == {"lost": 1}
    assert report["total_tokens"] == 10
    comparison = replay(path)
    assert comparison["verified_decisions"] == 2
    counts = comparison["estimated_input_tokens_bytes_divided_by_four"]
    assert counts["compact"] < counts["starter"]


def test_retry_and_fallback_log_status_and_omit_provider_error_body(tmp_path, monkeypatch):
    replies = iter([
        httpx.Response(429, text="do not record even arbitrary raw provider errors"),
        response({"action_id": "99"}),
    ])
    agent = make_agent(lambda _: next(replies), tmp_path, monkeypatch)
    state = _ww(*_ww_actions(("1", "Kill Player1"), ("4", "Kill Player4")), sub_phase="night_wolf")
    assert agent.choose_action(state, WEREWOLF).action.action_id == "1"
    path, (_, initial, retry, output) = read_log(tmp_path)
    assert initial["request_type"] == "night_target"
    assert initial["http_status"] == 429 and initial["api_error"] == "http_error"
    assert initial["retry"] is False and retry["retry"] is True
    assert retry["attempt"] == 2 and retry["decision_error"] == "InvalidChoice"
    assert output["fallback"] is True and output["selected"]["action_id"] == "1"
    assert "arbitrary raw provider errors" not in path.read_text()
    report, = summarize([path])
    match, = report["matches"]
    assert match["outcome"] == "incomplete"
    assert (match["requests"], match["retries"], match["fallbacks"]) == (2, 1, 1)


def test_unwritable_log_does_not_change_decision(tmp_path, monkeypatch):
    destination = tmp_path / "file"
    destination.touch()
    warnings = []
    agent = make_agent(lambda _: response({"decision": "end", "message": "", "recipient": None}),
                       destination, monkeypatch, log=warnings.append)
    state = _ww(phase="messaging", my_turn=False)
    assert agent.choose_message(state, WEREWOLF) is TERMINATE_MESSAGING
    assert sum("Could not write" in warning for warning in warnings) == 1


def test_timeout_then_success_keeps_request_metadata_separate(tmp_path, monkeypatch):
    def handler(request):
        messages = json.loads(request.content)["messages"]
        if len(messages) == 2:
            raise httpx.ReadTimeout("private transport detail")
        return response({"action_id": "4", "reasoning_summary": "I checked Player4."})

    agent = make_agent(handler, tmp_path, monkeypatch)
    state = _ww(*_ww_actions(("1", "Investigate Player1"), ("4", "Investigate Player4")), sub_phase="night_seer")
    assert agent.choose_action(state, WEREWOLF).action.action_id == "4"
    path, (_, first, retry, output) = read_log(tmp_path)
    assert first["request_type"] == "investigation"
    assert first["http_status"] is None and first["api_error"] == "ReadTimeout"
    assert first["total_tokens"] is None
    assert retry["http_status"] == 200 and retry["api_error"] is None and retry["total_tokens"] == 10
    assert output["fallback"] is False
    assert "private transport detail" not in path.read_text()
