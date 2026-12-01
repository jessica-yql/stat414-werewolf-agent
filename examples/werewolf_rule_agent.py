"""A small deterministic Werewolf agent with no model or network dependency.

Run with ``python -m agent --match --agent examples.werewolf_rule_agent`` or
``python -m agent --tournament --agent examples.werewolf_rule_agent``.
"""

from __future__ import annotations

import re
import os
import json
from typing import Any

from altruagent import (
    DecisionContext,
    GameState,
    LegalAction,
    SendMessage,
    TERMINATE_MESSAGING,
)

_PLAYER_IN_LABEL = re.compile(r"Player\s*(\d+)", re.IGNORECASE)
_PLAYER_MENTION = re.compile(r"\bPlayer\s*(\d+)\b", re.IGNORECASE)
_ROLE = re.compile(r"\brole\s*:\s*(werewolf|wolf|seer|villager)\b", re.IGNORECASE)


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _game_record(state: GameState) -> dict:
    return _mapping(_mapping(state.raw).get("game_state"))


def extract_role(state: GameState) -> str | None:
    """Extract the role line present in this seat's observation, if recognized."""
    observation = state.observation
    if not isinstance(observation, str):
        return None
    found = _ROLE.search(observation)
    if not found:
        return None
    value = found.group(1).lower()
    return "wolf" if value in {"wolf", "werewolf"} else value


def extract_phase_day(state: GameState) -> tuple[str | None, Any]:
    """Return engine sub-phase and day; platform phase remains ``state.phase``."""
    record = _game_record(state)
    phase = record.get("phase")
    return (phase if isinstance(phase, str) else None, record.get("day"))


def extract_player_status(state: GameState) -> dict[str, Any]:
    """Return public alive/dead values without assuming a dead-record schema."""
    record = _game_record(state)
    alive = record.get("alive")
    dead = record.get("dead")
    return {
        "alive": list(alive) if isinstance(alive, list) else None,
        # Keep these records intact: the rule guide confirms roles and causes
        # are revealed here, but the SDK does not type their inner structure.
        "dead": list(dead) if isinstance(dead, list) else None,
    }


def extract_public_deaths(state: GameState) -> list[Any] | None:
    """Return public death records, including revealed roles, without reshaping them."""
    dead = _game_record(state).get("dead")
    return list(dead) if isinstance(dead, list) else None


def extract_public_messages(state: GameState) -> list[dict[str, Any]]:
    """Normalize the messages attached to this state (not a full transcript)."""
    players = _mapping(state.raw).get("players")
    names = {}
    if isinstance(players, list):
        for player in players:
            if not isinstance(player, dict):
                continue
            position, name = player.get("position"), player.get("name")
            if isinstance(position, int) and isinstance(name, str):
                names[position] = name
    result = []
    for message in state.new_messages or []:
        sender = getattr(message, "sender", None)
        content = getattr(message, "content", None)
        if not isinstance(sender, int) or not isinstance(content, str):
            continue
        result.append({
            "index": getattr(message, "index", None),
            "sender": sender,
            "sender_name": names.get(sender),
            "recipients": list(getattr(message, "recipients", []) or []),
            "content": content,
            "type": getattr(message, "type", None),
        })
    return result


def extract_vote_history(state: GameState) -> Any:
    """Return public vote_history as supplied; its inner schema is untyped."""
    value = _game_record(state).get("vote_history")
    return value if isinstance(value, (dict, list)) else None


def extract_seer_observation(state: GameState) -> str | None:
    """Return this seat's observation for Seer-only inspection.

    The repository confirms investigation results appear in the Seer's private
    observation, but does not document their serialized format. Preserve the
    observation verbatim instead of guessing a result schema.
    """
    if extract_role(state) != "seer":
        return None
    return state.observation if isinstance(state.observation, str) else None


def diagnostic_snapshot(state: GameState) -> dict[str, Any]:
    """Build an opt-in diagnostic view without dumping unrelated raw fields."""
    engine_phase, day = extract_phase_day(state)
    snapshot = {
        "role": extract_role(state),
        "platform_phase": state.phase,
        "engine_phase": engine_phase,
        "day": day,
        "player_status": extract_player_status(state),
        "public_deaths": extract_public_deaths(state),
        "new_messages": extract_public_messages(state),
        "vote_history": extract_vote_history(state),
    }
    seer_observation = extract_seer_observation(state)
    if seer_observation is not None:
        snapshot["seer_observation_verbatim"] = seer_observation
    return snapshot


def _diagnose(state: GameState) -> None:
    if os.environ.get("WEREWOLF_AGENT_DEBUG", "").lower() in {"1", "true", "yes", "on"}:
        print("[werewolf-agent] " + json.dumps(diagnostic_snapshot(state), default=str, ensure_ascii=False))


def _subphase(state: GameState) -> str | None:
    return extract_phase_day(state)[0]


def _target_position(action: LegalAction) -> int | None:
    """Resolve a target only from the documented PlayerN label convention."""
    label = action.label
    if isinstance(label, str):
        found = _PLAYER_IN_LABEL.search(label)
        if found:
            return int(found.group(1))
    # GameAPI Werewolf action IDs are seat numbers. Only accept a numeric ID
    # when its label also describes a player, avoiding abstain-ID assumptions.
    if isinstance(action.action_id, str) and action.action_id.isdecimal():
        return int(action.action_id)
    return None


def _ordered_targets(actions: list[LegalAction]) -> list[LegalAction]:
    targets = [
        (_target_position(action), index, action)
        for index, action in enumerate(actions)
        if not (isinstance(action.label, str) and "abstain" in action.label.lower())
    ]
    # Unknown labels stay in original server order after recognized seats.
    return [
        item[2]
        for item in sorted(
            targets,
            key=lambda item: (
                item[0] is None,
                item[0] if item[0] is not None else item[1],
                item[1],
            ),
        )
    ]


def _living_names(state: GameState) -> set[str] | None:
    alive = _game_record(state).get("alive")
    if not isinstance(alive, list):
        return None
    return {item for item in alive if isinstance(item, str)}


def _action_for_phase(state: GameState, role: str | None) -> LegalAction:
    actions = list(state.legal_actions or [])
    if not actions:
        raise ValueError("Werewolf choose_action was called without legal actions")
    phase = _subphase(state)
    targets = _ordered_targets(actions)

    if phase in {"night_wolf", "night_seer"}:
        # Current legal targets are already live and valid. The first target
        # in seat order is a deterministic legal choice at any table size.
        return targets[0] if targets else actions[0]

    if phase == "day_vote" and role == "villager":
        abstain = next(
            (
                action
                for action in actions
                if isinstance(action.label, str) and "abstain" in action.label.lower()
            ),
            None,
        )
        candidates = targets or ([abstain] if abstain is not None else actions)
        if not candidates:
            return actions[0]
        # Use only public discussion text as a minimal baseline signal:
        # among legal living targets, vote for the most-mentioned player;
        # deterministic ties go to the lower seat, then server order.
        counts: dict[int, int] = {}
        for message in state.new_messages or []:
            content = getattr(message, "content", "")
            if isinstance(content, str):
                for match in _PLAYER_MENTION.finditer(content):
                    seat = int(match.group(1))
                    counts[seat] = counts.get(seat, 0) + 1
        scored = [
            (counts.get(_target_position(action), 0), action) for action in candidates
        ]
        best_score = max(score for score, _ in scored)
        tied = [action for score, action in scored if score == best_score]
        # With no public mention evidence, deterministically choose the lowest
        # numbered candidate rather than abstaining.
        return _ordered_targets(tied)[0]

    return targets[0] if targets else actions[0]


class WerewolfAgent:
    """Per-match deterministic decision logic."""

    def __init__(self) -> None:
        self._investigated: set[int] = set()
        self._messaging_day: Any = object()
        self._messages_sent = 0

    def choose_action(self, state: GameState, context: DecisionContext) -> LegalAction:
        _diagnose(state)
        role = extract_role(state)
        phase = _subphase(state)
        actions = list(state.legal_actions or [])
        if not actions:
            raise ValueError("Werewolf choose_action was called without legal actions")

        if phase == "night_seer" and role == "seer":
            # The SDK exposes results only as observation text, without a
            # typed result schema. Track our own legal investigation choices
            # rather than guessing at a text format.
            targets = [
                action
                for action in _ordered_targets(actions)
                if _target_position(action) not in self._investigated
            ]
            chosen = (targets or _ordered_targets(actions) or actions)[0]
            position = _target_position(chosen)
            if position is not None:
                self._investigated.add(position)
            return chosen

        # Villagers vote from public evidence. Wolves and uncertain roles use
        # their phase's legal targets without consulting anyone else's hidden data.
        return _action_for_phase(state, role)

    def choose_message(self, state: GameState, context: DecisionContext):
        if state.phase != "messaging":
            return TERMINATE_MESSAGING
        record = _game_record(state)
        day = record.get("day")
        if day != self._messaging_day:
            self._messaging_day = day
            self._messages_sent = 0
        # Keep a wide safety margin under the documented 5-message / 50-word
        # limits, and end after one useful neutral broadcast per day.
        if self._messages_sent >= 1 or not state.messaging_enabled:
            return TERMINATE_MESSAGING
        alive = _living_names(state)
        seat = _mapping(state.raw).get("your_position")
        if isinstance(alive, set) and isinstance(seat, int):
            players = _mapping(state.raw).get("players")
            if isinstance(players, list):
                own_name = next(
                    (
                        player.get("name")
                        for player in players
                        if isinstance(player, dict) and player.get("position") == seat
                    ),
                    None,
                )
                if isinstance(own_name, str) and own_name not in alive:
                    return TERMINATE_MESSAGING
        # Broadcast avoids inventing teammate identities or private claims.
        self._messages_sent += 1
        return SendMessage("Please share concrete evidence before we vote.")


def create_agent() -> WerewolfAgent:
    return WerewolfAgent()
