"""Offline tests for the deterministic Werewolf baseline."""

from __future__ import annotations

import pytest

from altruagent import DecisionContext, SendMessage, TERMINATE_MESSAGING
from altruagent.models import GameState
from examples.werewolf_rule_agent import (
    WerewolfAgent,
    create_agent,
    diagnostic_snapshot,
    extract_phase_day,
    extract_player_status,
    extract_public_deaths,
    extract_public_messages,
    extract_role,
    extract_seer_observation,
    extract_public_roles,
    extract_public_vote_records,
    extract_vote_history,
    parse_seer_investigations,
)


CONTEXT = DecisionContext(session_id="ww", tournament_id=None, game_type="werewolf", agent_id="me", seat_position=2)


def _action(position: int, label: str | None = None) -> dict:
    return {"action_id": str(position), "label": label or f"Vote to eliminate Player{position}", "input": {}}


def _state(*actions: dict, role: str = "villager", subphase: str = "day_vote",
           phase: str = "moving", messages: list[dict] | None = None,
           raw_overrides: dict | None = None, observation: str | None = None,
           player_count: int = 9) -> GameState:
    raw = {
        "game_type": "werewolf",
        "your_position": 2,
        "players": [{"position": i, "name": f"Player{i}", "agent_id": f"a{i}"} for i in range(player_count)],
        "eliminated": False,
        "messaging_enabled": phase == "messaging",
        "game_state": {"phase": subphase, "day": 1, "alive": [f"Player{i}" for i in range(player_count)], "dead": []},
        "new_messages": messages or [],
    }
    if raw_overrides:
        raw.update(raw_overrides)
    return GameState.from_mcp_state({
        "session_id": "ww", "game_type": "werewolf", "phase": phase,
        "status": "in_progress", "is_current_actor": True, "state_version": 1,
        "observation": observation if observation is not None else f"You are Player2. Your role: {role}.",
        "legal_actions": {"actions": list(actions)}, **raw,
    })


def _assert_legal(decision, state: GameState) -> None:
    assert decision in state.legal_actions


def test_factory_creates_a_fresh_class_based_agent():
    assert isinstance(create_agent(), WerewolfAgent)
    assert create_agent() is not create_agent()


def test_wolf_night_selects_lowest_legal_living_target():
    state = _state(_action(8, "Kill Player8"), _action(3, "Kill Player3"), role="wolf", subphase="night_wolf")
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "3"


def test_seer_chooses_uninvestigated_target_then_another_legal_target():
    agent = create_agent()
    state = _state(_action(8, "Investigate Player8"), _action(3, "Investigate Player3"),
                   role="seer", subphase="night_seer")
    first = agent.choose_action(state, CONTEXT)
    _assert_legal(first, state)
    assert first.action_id == "3"
    second = agent.choose_action(state, CONTEXT)
    _assert_legal(second, state)
    assert second.action_id == "8"


def test_villager_votes_for_direct_reasoned_accusation():
    state = _state(_action(4), _action(1), _action(8),
                   messages=[
                       {"seq": 1, "sender": 0, "content": "I suspect Player8 because their claim contradicts their vote."},
                       {"seq": 2, "sender": 1, "content": "I agree about Player8."},
                   ])
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "8"


def test_villager_tie_break_and_abstain_use_legal_action_labels():
    state = _state(_action(8), _action(3), {"action_id": "9", "label": "Abstain", "input": {}},
                   messages=[{"seq": 1, "sender": 0, "content": "Player8 and Player3."}])
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "3"


def test_message_is_valid_broadcast_once_then_terminates():
    state = _state(phase="messaging", subphase="day_vote")
    agent = create_agent()
    first = agent.choose_message(state, CONTEXT)
    assert isinstance(first, SendMessage)
    assert first.recipients == []
    assert len(first.content.split()) <= 50
    assert agent.choose_message(state, CONTEXT) is TERMINATE_MESSAGING


def test_unexpected_role_and_missing_game_record_fall_back_to_legal_action():
    state = _state(_action(8), _action(3), observation="role data unavailable",
                   raw_overrides={"game_state": None})
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)


def test_missing_legal_actions_fails_clearly():
    state = _state()
    state.legal_actions = []
    with pytest.raises(ValueError, match="without legal actions"):
        create_agent().choose_action(state, CONTEXT)


def test_non_messaging_platform_phase_terminates_message_window():
    state = _state(phase="moving")
    assert create_agent().choose_message(state, CONTEXT) is TERMINATE_MESSAGING


def test_extracts_role_phase_day_and_public_player_records():
    state = _state(
        _action(4),
        role="seer",
        subphase="night_seer",
        raw_overrides={
            "game_state": {
                "phase": "night_seer",
                "day": 3,
                "alive": ["Player2", "Player4"],
                # Kept opaque because no dead-entry schema is defined in SDK.
                "dead": [{"unmodeled_public_death_record": ["revealed role", "cause"]}],
                "vote_history": [],
            }
        },
    )
    assert extract_role(state) == "seer"
    assert extract_phase_day(state) == ("night_seer", 3)
    status = extract_player_status(state)
    assert status["alive"] == ["Player2", "Player4"]
    assert status["dead"] == [{"unmodeled_public_death_record": ["revealed role", "cause"]}]
    assert extract_public_deaths(state) == status["dead"]


def test_extracts_new_messages_and_resolves_sender_names_from_players():
    state = _state(
        phase="messaging",
        messages=[
            {"seq": 12, "sender": 4, "recipients": [], "content": "I investigated Player7: wolf.", "type": "chat"},
            {"seq": 13, "sender": 1, "recipients": [2], "content": "Check vote history.", "type": "chat"},
        ],
    )
    messages = extract_public_messages(state)
    assert messages == [
        {"index": 12, "sender": 4, "sender_name": "Player4", "recipients": [],
         "content": "I investigated Player7: wolf.", "type": "chat"},
    ]


def test_returns_public_vote_history_without_assuming_its_inner_schema():
    history = [{"public_record_shape": "untyped"}]
    state = _state(raw_overrides={
        "game_state": {"phase": "day_vote", "day": 2, "alive": [], "dead": [], "vote_history": history}
    })
    assert extract_vote_history(state) == history


def test_seer_observation_is_available_verbatim_only_to_seer():
    seer_text = "You are Player2. Your role: seer. Investigation result: Player7 is a wolf."
    seer = _state(role="seer", subphase="night_seer", observation=seer_text)
    villager = _state(role="villager", observation="You are Player2. Your role: villager.")
    assert extract_seer_observation(seer) == seer_text
    assert extract_seer_observation(villager) is None


def test_extractors_and_diagnostics_tolerate_missing_unexpected_payloads():
    state = _state(observation="unrecognized", raw_overrides={
        "game_state": {"phase": 9, "day": {"unexpected": True}, "alive": "not-a-list", "dead": None,
                       "vote_history": "not-a-history"},
        "players": [{"position": [], "name": {"unexpected": True}}],
        "new_messages": None,
    })
    assert extract_role(state) is None
    assert extract_phase_day(state) == (None, {"unexpected": True})
    assert extract_player_status(state) == {"alive": None, "dead": None}
    assert extract_public_messages(state) == []
    assert extract_vote_history(state) is None
    snapshot = diagnostic_snapshot(state)
    assert snapshot["role"] is None
    assert "seer_observation_verbatim" not in snapshot


def test_repeated_reasoned_accusations_accumulate_once_per_unique_message():
    agent = create_agent()
    first = _state(
        _action(8), _action(4),
        messages=[{"seq": 21, "sender": 1, "content": "I suspect Player8 because their story contradicts yesterday."}],
    )
    duplicate = _state(
        _action(8), _action(4),
        messages=[{"seq": 21, "sender": 1, "content": "I suspect Player8 because their story contradicts yesterday."}],
    )
    repeated = _state(
        _action(8), _action(4),
        messages=[{"seq": 22, "sender": 1, "content": "I accuse Player8 because they changed their vote."}],
        raw_overrides={"game_state": {"phase": "day_vote", "day": 2, "alive": [], "dead": []}},
    )
    agent.choose_action(first, CONTEXT)
    once = agent.suspicion_scores[8]
    agent.choose_action(duplicate, CONTEXT)
    assert agent.suspicion_scores[8] == once
    agent.choose_action(repeated, CONTEXT)
    assert agent.suspicion_scores[8] > once
    assert len(agent.message_history) == 2


def test_defenses_and_accusation_reversals_are_tracked_by_speaker():
    agent = create_agent()
    state1 = _state(_action(8), _action(4), messages=[
        {"seq": 31, "sender": 1, "content": "I accuse Player8."},
    ])
    state2 = _state(_action(8), _action(4), messages=[
        {"seq": 32, "sender": 1, "content": "Don't accuse Player8."},
    ])
    agent.choose_action(state1, CONTEXT)
    before = agent.suspicion_scores[1]
    agent.choose_action(state2, CONTEXT)
    assert agent.player_history[1]["accused"][0]["target"] == 8
    assert agent.player_history[1]["defended"][0]["target"] == 8
    assert agent.suspicion_scores[1] > before


def test_messages_without_direct_accusations_do_not_create_suspicion():
    agent = create_agent()
    state = _state(_action(8), _action(4), messages=[
        {"seq": 41, "sender": 1, "content": "Player8 spoke after the vote."},
        {"seq": 42, "sender": 2, "content": "Let's wait for everyone."},
    ])
    agent.choose_action(state, CONTEXT)
    assert not agent.suspicion_scores


def test_negated_accusations_are_not_scored_as_accusations():
    agent = create_agent()
    state = _state(_action(8), _action(4), messages=[
        {"seq": 43, "sender": 1, "content": "Don't accuse Player8 without evidence."},
        {"seq": 44, "sender": 2, "content": "I do not suspect Player4."},
    ])
    agent.choose_action(state, CONTEXT)
    assert not agent.suspicion_scores


def test_vote_history_is_retained_but_not_scored_without_a_documented_schema():
    history1 = {"opaque_public_vote_data": [{"x": 1}]}
    history2 = {"opaque_public_vote_data": [{"x": 2}]}
    agent = create_agent()
    agent.choose_action(_state(_action(8), _action(4), raw_overrides={
        "game_state": {"phase": "day_vote", "day": 2, "alive": [], "dead": [], "vote_history": history1}
    }), CONTEXT)
    agent.choose_action(_state(_action(8), _action(4), raw_overrides={
        "game_state": {"phase": "day_vote", "day": 3, "alive": [], "dead": [], "vote_history": history2}
    }), CONTEXT)
    assert agent.vote_history_snapshots == [history1, history2]
    assert not agent.suspicion_scores


@pytest.mark.parametrize("player_count", [7, 12])
def test_scored_vote_supports_variable_player_counts_and_returns_legal_action(player_count):
    target = player_count - 1
    state = _state(
        _action(target), _action(1),
        messages=[{"seq": 51, "sender": 0, "content": f"I suspect Player{target} because their claim changed."}],
        player_count=player_count,
    )
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == str(target)


def test_equal_scores_break_toward_lowest_legal_seat_deterministically():
    state = _state(
        _action(8), _action(3),
        messages=[
            {"seq": 61, "sender": 0, "content": "I suspect Player8 because of the claim."},
            {"seq": 62, "sender": 1, "content": "I suspect Player3 because of the vote."},
        ],
    )
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "3"


def test_malformed_vote_history_is_ignored_and_legal_fallback_is_used():
    state = _state(_action(8), _action(3), raw_overrides={
        "game_state": {"phase": "day_vote", "day": 2, "alive": [], "dead": [], "vote_history": "bad"}
    })
    agent = create_agent()
    decision = agent.choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "3"
    assert agent.vote_history_snapshots == []


def test_wolf_night_prefers_a_high_threat_legal_target():
    state = _state(
        _action(8, "Kill Player8"), _action(4, "Kill Player4"),
        role="wolf", subphase="night_wolf",
        messages=[{"seq": 71, "sender": 1,
                   "content": "I suspect Player3 because their vote contradicts the claim."}],
    )
    # Player1 is the reasoned accuser and is a valid night target.
    state.legal_actions = [
        type(state.legal_actions[0])(action_id="8", label="Kill Player8", input={}),
        type(state.legal_actions[0])(action_id="1", label="Kill Player1", input={}),
    ]
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "1"


@pytest.mark.parametrize("player_count", [7, 12])
def test_wolf_night_is_legal_at_multiple_table_sizes(player_count):
    state = _state(
        _action(player_count - 1, f"Kill Player{player_count - 1}"),
        _action(1, "Kill Player1"),
        role="wolf", subphase="night_wolf", player_count=player_count,
    )
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)


def test_wolf_night_ignores_mentions_without_threat_signals_and_falls_back():
    state = _state(
        _action(8, "Kill Player8"), _action(4, "Kill Player4"),
        role="wolf", subphase="night_wolf",
        messages=[{"seq": 72, "sender": 1, "content": "Player8 spoke after Player4."}],
    )
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "4"


def test_wolf_night_never_selects_a_nonlegal_high_threat_player():
    state = _state(_action(4, "Kill Player4"), _action(1, "Kill Player1"),
                   role="wolf", subphase="night_wolf")
    agent = create_agent()
    agent.wolf_threat_scores[9] = 100.0
    agent.wolf_threat_scores[4] = 1.5
    decision = agent.choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "4"


def test_wolf_vote_uses_distinct_current_accusers_not_villager_score_ranking():
    history_states = [
        _state(_action(4), _action(8), messages=[
            {"seq": 81, "sender": 0, "content": "I suspect Player4 because the vote changed."},
        ], raw_overrides={"game_state": {"phase": "day_vote", "day": 1, "alive": [], "dead": []}}),
        _state(_action(4), _action(8), messages=[
            {"seq": 82, "sender": 0, "content": "I suspect Player4 because the claim shifted."},
        ], raw_overrides={"game_state": {"phase": "day_vote", "day": 2, "alive": [], "dead": []}}),
        _state(_action(4), _action(8), messages=[
            {"seq": 83, "sender": 1, "content": "I accuse Player8."},
            {"seq": 84, "sender": 3, "content": "I accuse Player8."},
        ], raw_overrides={"game_state": {"phase": "day_vote", "day": 3, "alive": [], "dead": []}}),
    ]
    villager, wolf = create_agent(), create_agent()
    for state in history_states[:2]:
        villager.choose_action(state, CONTEXT)
        wolf.choose_action(state, CONTEXT)
    villager_state = history_states[2]
    wolf_state = _state(
        _action(4), _action(8), role="wolf", subphase="day_vote",
        messages=[
            {"seq": 83, "sender": 1, "content": "I accuse Player8."},
            {"seq": 84, "sender": 3, "content": "I accuse Player8."},
        ], raw_overrides={"game_state": {"phase": "day_vote", "day": 3, "alive": [], "dead": []}},
    )
    villager_choice = villager.choose_action(villager_state, CONTEXT)
    wolf_choice = wolf.choose_action(wolf_state, CONTEXT)
    _assert_legal(villager_choice, villager_state)
    _assert_legal(wolf_choice, wolf_state)
    assert villager_choice.action_id == "4"
    assert wolf_choice.action_id == "8"


def test_wolf_does_not_parse_unverified_teammate_format_or_exclude_legal_votes():
    state = _state(_action(8), _action(4), role="wolf", subphase="day_vote",
                   observation="Your role: wolf. Player8 Player4")
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)


def test_wolf_message_references_public_accusation_without_claiming_private_info():
    state = _state(
        phase="messaging", role="wolf",
        messages=[{"seq": 91, "sender": 4, "content": "I suspect Player8 because their vote changed."}],
    )
    agent = create_agent()
    result = agent.choose_message(state, CONTEXT)
    assert isinstance(result, SendMessage)
    assert "Player8" in result.content
    assert "because their vote changed" not in result.content  # does not endorse/copy the claim
    assert "wolf" not in result.content.lower()
    assert len(result.content.split()) <= 50


def test_wolf_public_message_never_uses_private_teammate_chat():
    state = _state(phase="messaging", role="wolf", messages=[
        {"seq": 92, "sender": 4, "recipients": [2],
         "content": "Privately, Player8 is the Seer; kill them."},
    ])
    agent = create_agent()
    result = agent.choose_message(state, CONTEXT)
    assert isinstance(result, SendMessage)
    assert "Player8" not in result.content
    assert "Seer" not in result.content


def test_wolf_messages_vary_by_public_context_and_remain_within_limit():
    agent = create_agent()
    first = _state(phase="messaging", role="wolf", messages=[
        {"seq": 101, "sender": 4, "content": "I suspect Player8 because their vote changed."},
    ])
    message1 = agent.choose_message(first, CONTEXT)
    second = _state(phase="messaging", role="wolf", messages=[
        {"seq": 102, "sender": 1, "content": "I suspect Player3 because the claim shifted."},
    ], raw_overrides={"game_state": {"phase": "day_vote", "day": 2,
                                      "alive": [f"Player{i}" for i in range(9)], "dead": []}})
    message2 = agent.choose_message(second, CONTEXT)
    assert isinstance(message1, SendMessage) and isinstance(message2, SendMessage)
    assert message1.content != message2.content
    assert len(message1.content.split()) <= 50
    assert len(message2.content.split()) <= 50


def test_malformed_observation_keeps_wolf_choice_legal():
    state = _state(_action(8), _action(4), role="wolf", subphase="night_wolf",
                   observation="not a recognized role observation")
    # With no parsed wolf role, behavior remains the generic deterministic path.
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)


SEER_OBSERVATION = """Your role: SEER
Your investigations: Player0 is villager, Player1 is villager

Day 2 | phase day_vote | alive 5/7
Living: Player2, Player3, Player4, Player5, Player6
Dead:
  day 1: Player0 was villager (eliminated by vote)
  day 2: Player1 was villager (killed at night)
Day 1 vote: Player0 -> Player1, Player1 -> Player2, Player2 -> Player3
"""


def _seer_state(*actions: dict, observation: str = SEER_OBSERVATION,
                phase: str = "moving", subphase: str = "night_seer", day: int = 2,
                alive: list[str] | None = None, dead: list[dict] | None = None,
                vote_history: list[dict] | None = None, messages: list[dict] | None = None,
                player_count: int = 7) -> GameState:
    return _state(
        *actions,
        role="seer",
        subphase=subphase,
        phase=phase,
        messages=messages,
        observation=observation,
        player_count=player_count,
        raw_overrides={
            "game_state": {
                "phase": subphase,
                "day": day,
                "alive": alive if alive is not None else [f"Player{i}" for i in range(player_count)],
                "dead": dead or [],
                "vote_history": vote_history or [],
            }
        },
    )


def test_parse_one_and_multiple_seer_investigation_results_exact_observed_form():
    assert parse_seer_investigations("Your role: SEER\nYour investigations: Player4 is villager") == {
        4: "villager"
    }
    assert parse_seer_investigations(
        "Your role: SEER\nYour investigations: Player0 is villager,  Player11 is WEREWOLF"
    ) == {0: "villager", 11: "werewolf"}


@pytest.mark.parametrize("text", [None, "", "Your role: SEER", "Your investigations: Player2 was wolf",
                                   "Your investigations: Player2 is wolf", "Your investigations: Player is villager"])
def test_seer_investigation_parser_safely_ignores_missing_or_malformed_results(text):
    assert parse_seer_investigations(text) == {}


def test_seer_investigation_parser_rejects_a_malformed_result_list_as_a_whole():
    assert parse_seer_investigations(
        "Your role: SEER\nYour investigations: Player2 is villager, Player3 was wolf"
    ) == {}


def test_seer_investigation_memory_merges_new_results_and_ignores_duplicates():
    agent = create_agent()
    first = _seer_state(_action(3, "Investigate Player3"),
                        observation="Your role: SEER\nYour investigations: Player0 is villager")
    added = _seer_state(_action(3, "Investigate Player3"),
                        observation="Your role: SEER\nYour investigations: Player0 is villager, Player1 is werewolf")
    agent._remember_public_state(first)
    agent._remember_public_state(first)
    agent._remember_public_state(added)
    assert agent.seer_investigations == {0: "villager", 1: "werewolf"}


def test_actual_vote_history_and_death_fields_map_display_names_to_seats():
    display_names = [f"Reference Easy (Player{i}, AWS)" for i in range(7)]
    state = _seer_state(
        _action(3),
        observation="Your role: SEER\nYour investigations:",
        alive=[display_names[i] for i in range(2, 7)],
        dead=[
            {"day": 1, "player": display_names[0], "role": "Villager", "cause": "vote"},
            {"day": 2, "player": display_names[1], "role": "Werewolf", "cause": "night_kill"},
        ],
        vote_history=[{
            "day": 1,
            "votes": {display_names[0]: display_names[1], display_names[2]: display_names[0]},
            "eliminated": display_names[0],
        }],
    )
    assert extract_public_roles(state) == {0: "villager", 1: "werewolf"}
    assert extract_public_vote_records(state) == [{
        "day": 1, "votes": {0: 1, 2: 0}, "eliminated": 0,
    }]


def test_seer_investigation_skips_self_dead_confirmed_and_prior_targets():
    state = _seer_state(
        *[_action(i, f"Investigate Player{i}") for i in range(7)],
        observation="Your role: SEER\nYour investigations: Player0 is villager, Player1 is werewolf",
        alive=["Player2", "Player4", "Player5", "Player6"],
        dead=[{"day": 1, "player": "Player3", "role": "Villager", "cause": "vote"}],
    )
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id in {"4", "5", "6"}


def test_seer_investigation_prioritizes_suspicious_living_legal_target():
    state = _seer_state(
        _action(4, "Investigate Player4"), _action(5, "Investigate Player5"),
        observation="Your role: SEER\nYour investigations:",
        alive=["Player2", "Player4", "Player5"],
        messages=[{"seq": 111, "sender": 1,
                   "content": "I suspect Player5 because their vote contradicts yesterday's claim."}],
    )
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "5"


@pytest.mark.parametrize("player_count", [7, 12])
def test_seer_investigation_uses_deterministic_legal_fallback_without_evidence(player_count):
    high_seat = player_count - 1
    state = _seer_state(
        _action(high_seat), _action(4),
        observation="Your role: SEER\nYour investigations:",
        alive=[f"Player{i}" for i in range(player_count)],
        player_count=player_count,
    )
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "4"


def test_seer_investigation_raises_when_every_target_is_confirmed_or_previously_checked():
    state = _seer_state(
        _action(0), _action(1), _action(2),
        observation="Your role: SEER\nYour investigations: Player0 is villager, Player1 is werewolf",
    )
    with pytest.raises(ValueError, match="no legal, living, uninvestigated target"):
        create_agent().choose_action(state, CONTEXT)


def test_seer_votes_for_confirmed_werewolf_and_never_for_confirmed_villager():
    state = _seer_state(
        _action(0), _action(1), _action(4),
        subphase="day_vote",
        observation="Your role: SEER\nYour investigations: Player0 is villager, Player1 is werewolf",
    )
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "1"


def test_seer_voting_falls_back_to_suspicion_when_confirmed_wolf_is_not_legal():
    state = _seer_state(
        _action(0), _action(3), _action(4),
        subphase="day_vote",
        observation="Your role: SEER\nYour investigations: Player0 is villager, Player1 is werewolf",
        messages=[{"seq": 121, "sender": 5,
                   "content": "I suspect Player4 because their account changed."}],
    )
    decision = create_agent().choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    assert decision.action_id == "4"


def test_seer_vote_uses_vote_history_against_revealed_roles_conservatively():
    votes = [
        {"day": 1, "votes": {"Player3": "Player0", "Player4": "Player1"}, "eliminated": "Player0"},
        {"day": 2, "votes": {"Player3": "Player0", "Player4": "Player1"}, "eliminated": "Player1"},
    ]
    deaths = [
        {"day": 1, "player": "Player0", "role": "Villager", "cause": "vote"},
        {"day": 2, "player": "Player1", "role": "Werewolf", "cause": "night_kill"},
    ]
    state = _seer_state(
        _action(3), _action(4),
        observation="Your role: SEER\nYour investigations:",
        alive=["Player2", "Player3", "Player4", "Player5", "Player6"],
        dead=deaths, vote_history=votes,
    )
    agent = create_agent()
    decision = agent.choose_action(state, CONTEXT)
    _assert_legal(decision, state)
    # Player3 repeatedly voted against the confirmed Villager. Player4 voted
    # against the confirmed Wolf and receives only modest negative weight.
    assert decision.action_id == "3"
    assert agent._seer_scores()[3] > agent._seer_scores()[4]


def test_seer_discussion_reveals_confirmed_wolf_finding_accurately():
    state = _seer_state(
        phase="messaging", subphase="day_vote",
        observation="Your role: SEER\nYour investigations: Player4 is werewolf",
    )
    message = create_agent().choose_message(state, CONTEXT)
    assert isinstance(message, SendMessage)
    assert "I am the Seer" in message.content
    assert "Player4" in message.content and "Werewolf" in message.content
    assert "vote for Player4" in message.content
    assert len(message.content.split()) <= 50


def test_seer_does_not_reveal_identity_for_only_villager_results_on_day_one():
    state = _seer_state(
        phase="messaging", subphase="day_vote", day=1,
        observation="Your role: SEER\nYour investigations: Player0 is villager",
    )
    message = create_agent().choose_message(state, CONTEXT)
    assert message is TERMINATE_MESSAGING


def test_seer_discussion_asks_about_a_vote_against_publicly_revealed_villager():
    state = _seer_state(
        phase="messaging", subphase="day_vote",
        observation="Your role: SEER\nYour investigations:",
        dead=[{"day": 1, "player": "Player0", "role": "Villager", "cause": "vote"}],
        vote_history=[{"day": 1, "votes": {"Player3": "Player0"}, "eliminated": "Player0"}],
    )
    message = create_agent().choose_message(state, CONTEXT)
    assert isinstance(message, SendMessage)
    assert "Player3" in message.content and "Player0" in message.content
    assert "Villager" in message.content
    assert "Seer" not in message.content


def test_seer_discussion_asks_quiet_voter_to_explain_without_accusing_them():
    state = _seer_state(
        phase="messaging", subphase="day_vote",
        observation="Your role: SEER\nYour investigations:",
        vote_history=[{"day": 1, "votes": {"Player3": "Player4"}, "eliminated": None}],
    )
    agent = create_agent()
    message = agent.choose_message(state, CONTEXT)
    assert isinstance(message, SendMessage)
    assert "Player3" in message.content and "explain" in message.content
    assert "wolf" not in message.content.lower()
    assert agent.suspicion_scores.get(3, 0) == 0


def test_seer_discussion_points_out_accusation_vote_mismatch_from_actual_records():
    agent = create_agent()
    statement_state = _seer_state(
        phase="messaging", subphase="day_vote", day=1,
        observation="Your role: SEER\nYour investigations:",
        messages=[{"seq": 131, "sender": 3, "content": "I accuse Player5."}],
    )
    agent._remember_public_state(statement_state)
    vote_state = _seer_state(
        phase="messaging", subphase="day_vote",
        observation="Your role: SEER\nYour investigations:",
        vote_history=[{"day": 1, "votes": {"Player3": "Player4"}, "eliminated": None}],
    )
    message = agent.choose_message(vote_state, CONTEXT)
    assert isinstance(message, SendMessage)
    assert "Player3" in message.content and "Player5" in message.content and "Player4" in message.content


def test_seer_message_does_not_invent_claims_when_no_public_evidence_exists():
    state = _seer_state(
        phase="messaging", subphase="day_vote",
        observation="Your role: SEER\nYour investigations: Player0 is villager",
    )
    assert create_agent().choose_message(state, CONTEXT) is TERMINATE_MESSAGING
