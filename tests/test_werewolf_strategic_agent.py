import json
from dataclasses import replace

import pytest

from altruagent import GameState
from altruagent.runner import run_game
from examples.llm.werewolf_strategy_evidence import availability
from examples.werewolf_strategic_agent import StrategicExperiment, StrategicWerewolfAgent
from tests.test_llm_agent import FakeProvider, ScriptedGame, WEREWOLF
from tests.test_werewolf_compact_agent import state


CONTEXT = replace(WEREWOLF, seat_position=5)


@pytest.mark.parametrize("seats", [7, 12])
def test_repeated_claims_and_commitments_do_not_become_ballots(seats):
    bot = StrategicWerewolfAgent(FakeProvider(), safeguards=False)
    snapshot = state(seats=seats, phase="messaging", observation="Your role: WOLF\nYour fellow wolves: Player4")
    texts = [
        (0, "I suspect Player3 because they haven't voted yet."),
        (0, "I suspect Player3 because they haven't voted yet."),
        (3, "I suspect Player3 because they haven't voted yet."),
        (4, "I suspect Player3 because they haven't voted yet."),
        (5, "Seat 3 has not voted yet, making them suspect."),
        (2, "Player3 asked a question."),
        (2, "I'll vote for Player3."),
        (2, "I will vote for Player1."),
        (6, "I suspect Player5 is the wolf based on my investigation."),
        (6, "I'm the Seer."),
    ]
    snapshot = GameState.from_mcp_state({**snapshot.raw, "new_messages": [
        {"seq": i, "sender": sender, "content": text, "type": "chat"} for i, (sender, text) in enumerate(texts)
    ]})
    choice = bot._discussion_choice(snapshot, CONTEXT, 0)
    prompt, _ = bot.build_prompt(choice, snapshot, CONTEXT)
    assert prompt["evidence_availability"]["stage"] == "discussion_before_voting"
    assert prompt["evidence_availability"]["current_day_ballots"] is None
    assert prompt["state"]["verified"]["ballots"] == []
    support = prompt["public_support"][3]
    assert support["mention_messages"] == 7
    assert support["accusation_messages"] == 5 and support["other_accusers"] == [0]
    assert support["self_accusation"] and support["ally_accusers"] == [4] and support["our_accusation"]
    assert prompt["public_support"][1]["other_committers"] == [2]
    assert not support["other_committers"]
    assert {"speaker": 2, "kind": "vote_commitment", "from": 3, "to": 1, "chat_index": 7} in prompt["public_position_changes"]
    claims = prompt["consequential_unverified_claims"]
    investigation, = [claim for claim in claims if claim["kind"] == "investigation"]
    assert investigation["speaker"] == 6 and investigation["target"] == 5
    assert investigation["matches_private_alignment"] is True
    assert investigation["matches_revealed_alignment"] is None
    assert prompt["state"]["verified"]["confirmed_deaths"] == []
    assert availability("moving", "day_vote", 2, {1: {}})["stage"] == "voting_current_ballots_hidden"
    assert availability("moving", "night_wolf", 2, {1: {}})["completed_ballot_days_observed"] == [1]


def test_invalid_opening_accusation_retries_but_model_controls_message():
    bot = StrategicWerewolfAgent(FakeProvider(
        {"decision": "send", "recipient": None, "message": "Seat 3 has not voted yet, making them suspect."},
        {"decision": "send", "recipient": None, "message": "Who would you consider voting for, and why?"},
    ), log=lambda _: None)
    decision = bot.choose_message(state(phase="messaging"), CONTEXT)
    assert decision.content.startswith("Who would you")
    assert bot.message_calls == 2


def test_public_claim_is_checked_only_against_currently_revealed_roles():
    bot = StrategicWerewolfAgent(FakeProvider(), safeguards=False)
    snapshot = state(phase="messaging")
    raw = {**snapshot.raw, "new_messages": [
        {"seq": 1, "sender": 2, "type": "chat", "content": "I'm the Seer. I checked Player3 and found a wolf."},
    ]}
    snapshot = GameState.from_mcp_state(raw)
    choice = bot._discussion_choice(snapshot, CONTEXT, 1)
    earlier, _ = bot.build_prompt(choice, snapshot, CONTEXT)
    before = earlier["consequential_unverified_claims"]
    assert before[0]["contradicts_revealed_role"] is None
    assert before[1]["matches_revealed_alignment"] is None
    raw = {**raw, "game_state": {**raw["game_state"], "day": 2, "dead": [
        {"player": "Player2", "role": "villager"}, {"player": "Player3", "role": "villager"},
    ]}}
    after, _ = bot.build_prompt(choice, GameState.from_mcp_state(raw), CONTEXT)
    claims = after["consequential_unverified_claims"]
    assert claims[0]["contradicts_revealed_role"] is True
    assert claims[1]["matches_revealed_alignment"] is False
    assert before[0]["contradicts_revealed_role"] is None


def test_runner_logs_later_eliminations_separately_without_ingesting_them(tmp_path):
    experiment = StrategicExperiment("test-model", directory=tmp_path)
    bot = StrategicWerewolfAgent(FakeProvider({"action_id": "3", "reasoning_summary": "My ally is Player4."}),
                                experiment=experiment, log=lambda _: None)
    first = state(("3", "Vote Player3"), seats=7).raw
    eliminated = {**first, "eliminated": True, "state_version": 2, "game_state": {
        **first["game_state"], "vote_history": [{"day": 1, "votes": {"Player3": "Player5"}}],
        "dead": [{"player": "Player5", "day": 1, "role": "wolf", "cause": "vote"}],
    }}
    terminal = {**eliminated, "is_terminal": True, "state_version": 3, "game_state": {
        **eliminated["game_state"], "dead": [*eliminated["game_state"]["dead"],
            {"player": "Player4", "day": 2, "role": "wolf", "cause": "vote"}],
    }}
    game = ScriptedGame([first, eliminated, terminal], {"status": "completed", "your_return": -1})
    run_game(game, CONTEXT, bot)
    path, = tmp_path.glob("*.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    outcome = [record for record in records if record["event"] == "observed_match_outcome"]
    assert len(outcome) == 3 and all(record["after_our_elimination"] for record in outcome)
    assert outcome[-1]["terminal_snapshot"] and outcome[-1]["evidence"]["player"] == "Player4"
    assert records[-1]["event"] == "match_end"
    assert bot.memory.deaths == {} and bot.memory.ballots == {}
    assert bot.decision_calls == 1
    assert game.play_calls[0]["reasoning_summary"] == "I chose a legal action."
