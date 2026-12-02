import json
from dataclasses import replace

import pytest

from altruagent import GameState, SendMessage
from altruagent.runner import run_game
from examples.llm.werewolf_memory import WerewolfMemory
from examples.werewolf_memory_agent import MemoryWerewolfAgent
from scripts.replay_werewolf_memory import audit_text, replay
from tests.test_llm_agent import FakeProvider, ScriptedGame, WEREWOLF, _ww_actions, _ww_raw
from tests.test_werewolf_compact_agent import state


CONTEXT = replace(WEREWOLF, seat_position=5)


@pytest.mark.parametrize("seats", [7, 12])
def test_canonical_evidence_and_features_persist_over_partial_snapshots(seats):
    memory = WerewolfMemory()
    snapshot = state(seats=seats, observation="Your role: SEER\nPlayer4: werewolf\nA private detail.")
    raw = snapshot.raw
    raw["game_state"]["vote_history"] = [
        {"day": 1, "votes": {"Player0": "Player1", "Player1": "Player0", "Player3": "Self-hosted", "Player2": "Abstain"}},
        {"day": 2, "votes": {"Player0": "Player2", "Player1": "Player2", "Player3": "Self-hosted"}},
        {"day": 4, "votes": {"Player0": "Player1", "Player3": None}},
    ]
    raw["game_state"]["dead"] = [
        {"day": 2, "player": "Reference Easy (Player1)", "role": "wolf", "cause": "night_kill"},
    ]
    raw["new_messages"] = [
        {"seq": 3, "sender": 4, "type": "chat", "content": "I am a villager."},
        {"seq": 4, "sender": 4, "recipients": [5], "type": "chat", "content": "Private to us."},
        {"seq": 5, "sender": 4, "recipients": [6], "type": "chat", "content": "Not ours."},
    ]
    snapshot = GameState.from_mcp_state(raw)
    memory.observe(snapshot, CONTEXT)
    memory.observe(snapshot, CONTEXT)
    memory.observe(GameState.from_mcp_state({"observation": "Your role: SEER", "game_state": {"day": 5}}), CONTEXT)
    assert memory.me == memory.seat("Self-hosted") == memory.seat("Player5") == 5
    assert memory.seat("Reference Easy (Player6)") == 6
    assert len(memory.players) == seats and sorted(memory.ballots) == [1, 2, 4]
    assert memory.ballots[1]["votes"][2] == "abstain" and memory.ballots[4]["votes"][3] is None
    assert memory.deaths[1]["cause"] == "night_kill" and 4 not in memory.deaths
    assert memory.investigations == {4: "wolf"}
    assert list(memory.private_details) == ["A private detail."]
    assert len(memory.messages) == 2 and memory.messages[0]["text"] == "I am a villager."
    features = memory.features()
    players = features["players"]
    assert players[0]["target_changes"] == 1 and players[0]["distinct_targets"] == 2
    assert players[0]["repeated_targets"] == {1: 2}
    assert players[0]["votes_by_now_revealed_target_role"] == {"wolf": 2}
    assert players[3]["votes_against_you"] == players[5]["votes_received"] == 2
    assert players[4]["observed_public_messages"] == players[4]["observed_private_messages"] == 1
    pair = next(row for row in features["pairs"] if row["seats"] == [0, 1])
    assert pair == {"seats": [0, 1], "same_target_days": 1, "comparable_days": 2,
                    "shared_targets": [2], "reciprocal": True}


def test_late_roster_canonicalizes_old_entries_and_terminal_never_adds_roles():
    memory = WerewolfMemory()
    memory.observe(GameState.from_mcp_state({"game_state": {
        "vote_history": [{"day": 1, "votes": {"Reference Easy (Player2)": "Self-hosted"}}],
    }}), CONTEXT)
    memory.observe(state(), CONTEXT)
    assert memory.ballots[1]["votes"] == {2: 5}
    terminal = GameState.from_mcp_state({"is_terminal": True, "observation": "Your role: WOLF",
                                        "game_state": {"dead": [{"player": "Player4", "role": "wolf"}]}})
    memory.observe(terminal, CONTEXT)
    assert memory.deaths == {} and memory.role == "villager"
    fresh = WerewolfMemory()
    assert fresh.ballots == {} and fresh.messages == [] and fresh.role is None


def test_own_chat_and_action_use_server_ack_and_public_summary_stays_safe():
    provider = FakeProvider(
        {"decision": "send", "recipient": None, "message": "Check the ballots."},
        {"action_id": "4", "reasoning_summary": "My fellow wolf is Player3."},
    )
    agent = MemoryWerewolfAgent(provider, log=lambda _: None)
    discussion = state(seats=7, phase="messaging", observation="Your role: WOLF\nYour fellow wolves: Player3").raw
    voting = state(("4", "Vote Player4"), seats=7, observation=discussion["observation"]).raw
    voting["new_messages"] = [{"seq": 8, "type": "chat", "sender": 5, "content": "Check the ballots."}]
    terminal = _ww_raw(*_ww_actions(("4", "Vote Player4")), terminal=True)
    game = ScriptedGame([discussion, voting, terminal], {"status": "completed"}, [{"phase": "moving"}])
    run_game(game, CONTEXT, agent)
    assert len(agent.memory.messages) == 1
    assert agent.memory.actions == [{"day": 1, "phase": "day_vote", "action_id": "4", "source": "server_acknowledged"}]
    prompt = provider.prompt(1)
    assert prompt["recent_messages"] == [{"from": "Player5", "to": "everyone", "text": "Check the ballots."}]
    assert prompt["state"]["private"] == {"role": "wolf", "allies": [3]}
    assert "fellow wolf" not in game.play_calls[0]["reasoning_summary"]
    assert game.play_calls[0]["reasoning_summary"] == "I chose a legal action."


def test_private_ack_with_partial_echo_keeps_recipients():
    agent = MemoryWerewolfAgent(FakeProvider(), log=lambda _: None)
    agent.memory.observe(state(), CONTEXT)
    agent.on_message_result(SendMessage("Coordinate privately", [3]), {"message": {"seq": 1, "content": "ok"}}, CONTEXT)
    assert agent.memory.messages == [{"author": 5, "to": [3], "text": "Coordinate privately"}]


def test_missing_chat_does_not_establish_silence_and_window_is_deduplicated():
    memory = WerewolfMemory()
    memory.observe(state(), CONTEXT)
    line = {"from": "Player4", "to": "everyone", "text": "Look at the votes."}
    ending = {"from": "Player6", "to": "everyone", "text": "I agree."}
    assert audit_text("Player4 hasn't spoken at all.", memory)[0]["assessment"] == "unverified"
    memory.replay_messages([line, line])
    memory.replay_messages([line, line, ending])
    memory.replay_messages([line, ending])
    assert len(memory.messages) == 3
    assert audit_text("Player4 hasn't spoken at all.", memory)[0]["assessment"] == "contradicted"


def test_replay_never_reads_future_ballots_or_terminal_roles(tmp_path):
    entries = [
        {"event": "decision_input", "decision_id": n, "agent_version": "test", "match_id": "m", "seat": 5,
         "state_version": n, "phase": "messaging", "game_phase": "day_vote", "day": n,
         "players": [{"position": i, "name": f"Player{i}"} for i in range(7)], "observation": "Your role: villager",
         "recent_messages": [], "legal_actions": [], "request_type": "discussion",
         "game_state": {"alive": [f"Player{i}" for i in range(7)], "dead": [],
                        "vote_history": [] if n == 1 else [{"day": 1, "votes": {"Player1": "Player2"}}]}}
        for n in (1, 2)
    ]
    output = {"event": "decision_output", "decision_id": 1,
              "selected": {"decision": "send", "message": "Player1 voted for Player2.", "recipients": []}}
    terminal = {"event": "match_end", "final_result": {"revealed_role": "SEER"}}
    path = tmp_path / "fake.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in (entries[0], output, entries[1], terminal)))
    rows = replay(path)["decisions"]
    assert rows[0]["observed_ballot_days"] == []
    assert rows[0]["claims"][0]["assessment"] == "not_observed"
    assert rows[1]["observed_ballot_days"] == [1]
