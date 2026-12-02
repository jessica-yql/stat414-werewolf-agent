"""Tournament containment regressions. All game, provider and process calls are local fakes."""

from dataclasses import replace
import json

import pytest

from altruagent.errors import PlatformError
from altruagent.mcp_game import MCPGameSession
from altruagent.runner import DecisionError, run_game
from examples.werewolf_strategic_agent import StrategicExperiment, StrategicWerewolfAgent
from tests.test_llm_agent import FakeProvider, ScriptedGame, WEREWOLF
from tests.test_werewolf_compact_agent import state
from test_official import Backend, assignment, official
from test_tournament import Harness, a

CONTEXT = replace(WEREWOLF, seat_position=5)


def test_bad_optional_evidence_preserves_prior_facts_and_normal_play(tmp_path):
    logs = []
    agent = StrategicWerewolfAgent(
        FakeProvider({"action_id": "7", "reasoning_summary": "Legal choice."}),
        safeguards=False, log=logs.append, experiment=StrategicExperiment("fake", directory=tmp_path),
    )
    earlier = state(("7", "Vote Player7"))
    earlier.raw["game_state"].update(
        vote_history=[{"day": 1, "votes": {"Player5": "Player4"}}],
        dead=[{"player": "Player3", "role": "villager", "day": 1}],
    )
    agent.on_game_observation(earlier, CONTEXT)
    bad = state(("7", "Vote Player7")).raw
    bad["game_state"].update(vote_history=42, dead=[False, {"player": []}])
    end = {**bad, "is_terminal": True}
    game = ScriptedGame([bad, end], {})
    run_game(game, CONTEXT, agent)
    assert game.play_calls[0]["action_id"] == "7"
    assert agent.memory.ballots[1]["votes"] == {5: 4}
    assert agent.memory.deaths[3]["role"] == "villager"
    assert len([line for line in logs if "Ignoring malformed" in line]) == 2
    (logfile,) = tmp_path.glob("*.jsonl")
    outcomes = [row for line in logfile.read_text().splitlines()
                if (row := json.loads(line))["event"] == "observed_match_outcome"]
    assert len(outcomes) == 2


class RecoveryGame(ScriptedGame, MCPGameSession):
    def __init__(self, states, legal):
        ScriptedGame.__init__(self, states, {})
        self.legal = legal
        self.refreshes = []
        self.rereads = []

    def get_legal_actions(self, *, timeout_seconds=None):
        self.refreshes.append(timeout_seconds)
        return self.legal

    def get_state(self, *, timeout_seconds=None):
        self.rereads.append(timeout_seconds)
        return super().get_state()


def empty_turn(**fields):
    raw = state(("7", "Vote Player7"), **fields).raw
    raw["legal_actions"] = {"actions": [], "state_version": 4}
    return raw


def test_empty_actions_refresh_once_and_submit_matching_version():
    raw = empty_turn()
    game = RecoveryGame([raw, {**raw, "is_terminal": True}], {
        "state_version": 4, "actions": [{"action_id": "7", "label": "Vote Player7"}],
    })
    run_game(game, CONTEXT, lambda snapshot, _: snapshot.legal_actions[0])
    assert game.refreshes == [1.0]
    assert game.rereads == [None]
    assert [(call["action_id"], call["state_version"]) for call in game.play_calls] == [("7", 4)]


def test_empty_actions_reread_and_submit_only_fresh_choice():
    raw = empty_turn()
    fresh = state(("7", "Vote Player7")).raw
    game = RecoveryGame([raw, fresh, {**fresh, "is_terminal": True}], {
        "state_version": 5, "actions": [{"action_id": "1"}],
    })
    sleeps = []
    run_game(game, CONTEXT, lambda snapshot, _: snapshot.legal_actions[0], sleep=sleeps.append)
    assert game.refreshes == [1.0]
    assert game.rereads == [None, 1.0]
    assert sleeps == [0.25]
    assert game.play_calls[0]["action_id"] == "7"


def test_persistently_empty_actions_exit_with_bounded_reads():
    raw = empty_turn()
    game = RecoveryGame([raw] * 4, {"state_version": 4, "actions": []})
    sleeps = []
    with pytest.raises(DecisionError, match="bounded recovery"):
        run_game(game, CONTEXT, lambda *_: pytest.fail("No legal options"), sleep=sleeps.append)
    assert sleeps == [0.25, 0.5, 1.0]
    assert len(game.refreshes) == 1 and not game.play_calls


def test_empty_actions_skip_refresh_inside_submission_reserve():
    game = RecoveryGame([empty_turn(moving_seconds_left=1.5)], {})
    with pytest.raises(DecisionError, match="ran out of time"):
        run_game(game, CONTEXT, lambda *_: pytest.fail("Expired"))
    assert not game.refreshes and not game.play_calls


@pytest.mark.parametrize("rows", [True, {}, [None], [{"seat_id": "seat-1"}]])
def test_malformed_assignment_payload_is_a_recoverable_platform_error(rows):
    client = official(Backend(assignments=rows))
    with pytest.raises(PlatformError, match="Malformed tournament assignment"):
        client.assignments()


def test_malformed_discovery_does_not_count_as_missing_seats():
    h = Harness([a("seat-1")], PlatformError("Malformed tournament assignment response", status_code=None),
                PlatformError("Malformed tournament assignment response", status_code=None),
                [a("seat-1"), a("seat-2")])
    for _ in range(4):
        h.tick()
    assert list(h.state.registry.pids()) == ["seat-1", "seat-2"]
    assert sum("will keep retrying" in line for line in h.log) == 1


def test_process_start_failure_does_not_stop_other_assignments(monkeypatch):
    h = Harness([a("seat-1"), a("seat-2")])
    factory_type = type(h.factory)
    original = factory_type.__call__
    failed = False

    def factory(self, *args, **kwargs):
        nonlocal failed
        process = original(self, *args, **kwargs)
        if kwargs["args"][0].seat_id == "seat-1" and not failed:
            failed = True

            def fail_to_start():
                raise OSError("simulated process limit")

            monkeypatch.setattr(process, "start", fail_to_start)
        return process

    monkeypatch.setattr(factory_type, "__call__", factory)
    h.tick()
    assert list(h.state.registry.pids()) == ["seat-2"]
    first_pid = h.state.registry.pids()["seat-2"]
    h.tick(advance=1.0)
    assert list(h.state.registry.pids()) == ["seat-2"]
    h.tick(advance=2.0)
    assert set(h.state.registry.pids()) == {"seat-1", "seat-2"}
    assert h.state.registry.pids()["seat-2"] == first_pid
    assert any("Could not start the match worker" in line for line in h.log)
