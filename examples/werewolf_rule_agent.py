"""A small deterministic Werewolf agent with no model or network dependency.

Run with ``python -m agent --match --agent examples.werewolf_rule_agent`` or
``python -m agent --tournament --agent examples.werewolf_rule_agent``.
"""

from __future__ import annotations

import re
import os
import json
from collections import defaultdict
from typing import Any

from altruagent import (
    DecisionContext,
    GameState,
    LegalAction,
    SendMessage,
    TERMINATE_MESSAGING,
)

_PLAYER_IN_LABEL = re.compile(r"Player\s*(\d+)", re.IGNORECASE)
_ROLE = re.compile(r"\brole\s*:\s*(werewolf|wolf|seer|villager)\b", re.IGNORECASE)
_ACCUSATION_PATTERNS = (
    re.compile(r"\b(?:suspect|accuse|blame|vote\s+for|eliminate)\s+Player\s*(\d+)\b", re.I),
    re.compile(r"\bPlayer\s*(\d+)\b.{0,45}\b(?:is|seems|looks)\s+(?:a\s+)?(?:wolf|suspicious|lying)\b", re.I),
)
_DEFENSE_PATTERNS = (
    re.compile(r"\b(?:defend|trust|protect|believe)\s+Player\s*(\d+)\b", re.I),
    re.compile(r"\b(?:don't|do not|shouldn't|should not)\s+(?:vote for|accuse|eliminate)\s+Player\s*(\d+)\b", re.I),
    re.compile(r"\bPlayer\s*(\d+)\b.{0,35}\b(?:isn't|is not|isn't a|is not a)\s+(?:wolf|liar)\b", re.I),
)
_REASON_CUES = re.compile(
    r"\b(?:because|since|evidence|contradict|contradiction|claim|voted|vote|said|story|reason)\b", re.I
)
_ORGANIZING_CUES = re.compile(
    r"\b(?:let's vote|we should vote|everyone vote|vote together|I suggest we vote|"
    r"we need to decide|let's decide|follow my lead)\b", re.I
)
_AGREEMENT_PATTERNS = (
    re.compile(r"\b(?:I agree with|agree with)\s+Player\s*(\d+)\b", re.I),
    re.compile(r"\bPlayer\s*(\d+)\b.{0,25}\b(?:is right|has a point)\b", re.I),
)
_NEGATED_STANCE = re.compile(
    r"\b(?:don't|do not|didn't|did not|never|not)\s+(?:(?:think|suspect|accuse|blame|vote\s+for|eliminate)\s*)?$",
    re.I,
)

# Small additive weights; these are heuristic points, not probabilities.
SUSPICION_WEIGHTS = {
    "direct_accusation": 1.0,
    "reasoned_accusation": 0.5,
    "stance_contradiction": 0.75,
    "accusation_change": 0.25,
}
MAX_MESSAGE_SCORE_PER_PLAYER = 6.0
MAX_THREAT_SCORE_PER_PLAYER = 5.0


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
        recipients = list(getattr(message, "recipients", []) or [])
        # The memory model is intentionally public-only. In particular, never
        # let a private wolf-team message leak into public voting or messaging.
        if recipients:
            continue
        if not isinstance(sender, int) or not isinstance(content, str):
            continue
        result.append({
            "index": getattr(message, "index", None),
            "sender": sender,
            "sender_name": names.get(sender),
            "recipients": recipients,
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


def _message_accusations(content: str) -> tuple[list[int], bool]:
    hits = []
    for pattern in _ACCUSATION_PATTERNS:
        for match in pattern.finditer(content):
            prefix = content[max(0, match.start() - 28):match.start()]
            if not _NEGATED_STANCE.search(prefix):
                hits.append(int(match.group(1)))
    targets = sorted(set(hits))
    return targets, bool(targets and _REASON_CUES.search(content))


def _message_defenses(content: str) -> list[int]:
    return sorted({
        int(match.group(1))
        for pattern in _DEFENSE_PATTERNS
        for match in pattern.finditer(content)
    })


def _message_agreements(content: str) -> list[int]:
    return sorted({
        int(match.group(1))
        for pattern in _AGREEMENT_PATTERNS
        for match in pattern.finditer(content)
    })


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
        # The caller's agent supplies its accumulated score map below. This
        # fallback preserves the previous behavior for this stateless helper.
        return _ordered_targets(candidates)[0]

    return targets[0] if targets else actions[0]


class WerewolfAgent:
    """Per-match deterministic decision logic."""

    def __init__(self) -> None:
        self._investigated: set[int] = set()
        self._messaging_day: Any = object()
        self._messages_sent = 0
        self._seen_message_keys: set[tuple[Any, ...]] = set()
        self.message_history: list[dict[str, Any]] = []
        self.player_history: dict[int, dict[str, Any]] = defaultdict(
            lambda: {"accused": [], "defended": [], "statements": []}
        )
        self.suspicion_scores: dict[int, float] = defaultdict(float)
        self.wolf_threat_scores: dict[int, float] = defaultdict(float)
        self.discussion_accusers: dict[tuple[Any, int], set[int]] = defaultdict(set)
        self.signal_history: list[dict[str, Any]] = []
        self._daily_accusations: set[tuple[Any, int, int]] = set()
        self._daily_threat_events: set[tuple[Any, int, str]] = set()
        self.vote_history_snapshots: list[Any] = []
        self.public_death_snapshots: list[Any] = []
        self.wolf_vote_history: list[dict[str, Any]] = []
        self.sent_message_history: list[dict[str, Any]] = []
        self._wolf_voted_days: set[Any] = set()

    def _remember_public_state(self, state: GameState) -> None:
        """Accumulate newly surfaced messages and retain opaque public histories."""
        day = extract_phase_day(state)[1]
        for message in extract_public_messages(state):
            index = message.get("index")
            if isinstance(index, int) and index > 0:
                key = ("seq", index)
            else:
                # The SDK defaults absent message sequence numbers to zero.
                # This fallback is conservative and stable across repeated states.
                key = ("fallback", day, message["sender"], message["content"], message.get("type"))
            if key in self._seen_message_keys:
                continue
            self._seen_message_keys.add(key)
            self.message_history.append(message)
            self._analyze_message(message, day)

        votes = extract_vote_history(state)
        if votes is not None and (not self.vote_history_snapshots or votes != self.vote_history_snapshots[-1]):
            # No vote-history entry schema is defined in the checked-in SDK or
            # game docs. Keep snapshots for diagnostics; do not infer votes.
            self.vote_history_snapshots.append(votes)

        deaths = extract_public_deaths(state)
        if deaths is not None and (not self.public_death_snapshots or deaths != self.public_death_snapshots[-1]):
            self.public_death_snapshots.append(deaths)

    def _analyze_message(self, message: dict[str, Any], day: Any) -> None:
        speaker = message.get("sender")
        content = message.get("content")
        if not isinstance(speaker, int) or not isinstance(content, str):
            return
        accusations, reasoned = _message_accusations(content)
        defenses = _message_defenses(content)
        agreements = _message_agreements(content)
        history = self.player_history[speaker]
        prior_stances = history["statements"]
        day_key = day if isinstance(day, (int, float, str, bool, type(None))) else repr(day)
        if reasoned:
            self._add_threat(speaker, 1.5, "reasoned_accuser", day_key)
        if _ORGANIZING_CUES.search(content):
            self._add_threat(speaker, 1.0, "discussion_organizer", day_key)
        for agreed_speaker in agreements:
            self._add_threat(agreed_speaker, 0.5, "public_agreement", day_key)
        for target in accusations:
            self.discussion_accusers[(day_key, target)].add(speaker)
            daily_key = (day_key, speaker, target)
            if daily_key in self._daily_accusations:
                # Message volume does not multiply the same speaker/target
                # accusation signal within one discussion day.
                continue
            self._daily_accusations.add(daily_key)
            prior_targets = {item["target"] for item in prior_stances if item["kind"] == "accuse"}
            weight = SUSPICION_WEIGHTS["direct_accusation"]
            if reasoned:
                weight += SUSPICION_WEIGHTS["reasoned_accusation"]
            self._add_suspicion(target, weight, "reasoned_accusation" if reasoned else "direct_accusation", speaker)
            if prior_targets and target not in prior_targets:
                # Changing targets is a weak signal against the speaker itself.
                self._add_suspicion(speaker, SUSPICION_WEIGHTS["accusation_change"], "accusation_change", target)
            if any(item["target"] == target and item["kind"] == "defend" for item in prior_stances):
                self._add_suspicion(speaker, SUSPICION_WEIGHTS["stance_contradiction"], "stance_contradiction", target)
            history["accused"].append({"target": target, "day": day, "reasoned": reasoned})
            history["statements"].append({"target": target, "kind": "accuse", "day": day})
        for target in defenses:
            if any(item["target"] == target and item["kind"] == "accuse" for item in prior_stances):
                self._add_suspicion(speaker, SUSPICION_WEIGHTS["stance_contradiction"], "stance_contradiction", target)
            history["defended"].append({"target": target, "day": day})
            history["statements"].append({"target": target, "kind": "defend", "day": day})

    def _add_suspicion(self, player: int, weight: float, signal: str, related_player: int) -> None:
        self.suspicion_scores[player] = min(
            MAX_MESSAGE_SCORE_PER_PLAYER,
            self.suspicion_scores[player] + weight,
        )
        self.signal_history.append({
            "player": player,
            "signal": signal,
            "weight": weight,
            "related_player": related_player,
        })

    def _add_threat(self, player: int, weight: float, signal: str, day: Any) -> None:
        key = (day, player, signal)
        if key in self._daily_threat_events:
            return
        self._daily_threat_events.add(key)
        self.wolf_threat_scores[player] = min(
            MAX_THREAT_SCORE_PER_PLAYER,
            self.wolf_threat_scores[player] + weight,
        )
        self.signal_history.append({"player": player, "signal": signal, "weight": weight})

    def _choose_wolf_night_target(self, actions: list[LegalAction]) -> LegalAction:
        targets = _ordered_targets(actions)
        if not targets:
            return actions[0]
        scored = [(self.wolf_threat_scores.get(_target_position(action), 0.0), action) for action in targets]
        highest = max(score for score, _ in scored)
        if highest > 0:
            return _ordered_targets([action for score, action in scored if score == highest])[0]
        # No public threat evidence: preserve deterministic legal fallback.
        return targets[0]

    def _choose_wolf_vote(self, state: GameState, actions: list[LegalAction]) -> LegalAction:
        targets = _ordered_targets(actions)
        if not targets:
            return actions[0]
        day = extract_phase_day(state)[1]
        day_key = day if isinstance(day, (int, float, str, bool, type(None))) else repr(day)
        counts = {
            _target_position(action): len(self.discussion_accusers.get((day_key, _target_position(action)), set()))
            for action in targets
        }
        highest = max(counts.values(), default=0)
        if highest > 0:
            candidates = [action for action in targets if counts.get(_target_position(action), 0) == highest]
            # Avoid repeating the same personal vote on a tie when another
            # equally supported legal target exists. The full table's vote
            # history has no documented entry schema in this checkout.
            previous = next(
                (entry.get("target") for entry in reversed(self.wolf_vote_history)
                 if entry.get("day") != day),
                None,
            )
            alternate = [action for action in candidates if _target_position(action) != previous]
            chosen = _ordered_targets(alternate or candidates)[0]
        else:
            chosen = targets[0]
        if day_key not in self._wolf_voted_days:
            self.wolf_vote_history.append({"day": day, "target": _target_position(chosen)})
            self._wolf_voted_days.add(day_key)
        return chosen

    def choose_action(self, state: GameState, context: DecisionContext) -> LegalAction:
        _diagnose(state)
        self._remember_public_state(state)
        role = extract_role(state)
        phase = _subphase(state)
        actions = list(state.legal_actions or [])
        if not actions:
            raise ValueError("Werewolf choose_action was called without legal actions")

        if phase == "night_wolf" and role == "wolf":
            return self._choose_wolf_night_target(actions)

        if phase == "day_vote" and role == "wolf":
            return self._choose_wolf_vote(state, actions)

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

        if phase == "day_vote" and role == "villager":
            targets = _ordered_targets(actions)
            if targets:
                scored = [
                    (self.suspicion_scores.get(_target_position(action), 0.0), action)
                    for action in targets
                ]
                highest = max(score for score, _ in scored)
                if highest > 0:
                    tied = [action for score, action in scored if score == highest]
                    # A stable seat-order tie-break; all returned values remain
                    # exact current LegalAction objects.
                    return _ordered_targets(tied)[0]
                # With no usable evidence, keep a deterministic legal fallback.
                return targets[0]

        # Wolves and uncertain roles retain the previous legal-action behavior.
        return _action_for_phase(state, role)

    def choose_message(self, state: GameState, context: DecisionContext):
        self._remember_public_state(state)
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
        role = extract_role(state)
        if role == "wolf":
            content = self._wolf_public_message(day)
            self.sent_message_history.append({"day": day, "content": content})
            self._messages_sent += 1
            return SendMessage(content)
        self._messages_sent += 1
        return SendMessage("Please share concrete evidence before we vote.")

    def _wolf_public_message(self, day: Any) -> str:
        # Speak to a concrete public accusation when available. Never make a
        # role claim or refer to private teammate/investigation information.
        for message in reversed(self.message_history):
            content = message.get("content")
            if not isinstance(content, str):
                continue
            targets, _ = _message_accusations(content)
            if targets:
                text = (
                    f"The concern about Player{targets[0]} needs a specific public reason "
                    "before we settle on a vote."
                )
                if text not in {entry["content"] for entry in self.sent_message_history}:
                    return text
        for message in reversed(self.message_history):
            speaker = message.get("sender")
            if isinstance(speaker, int):
                text = f"Player{speaker} raised a point; can we hear the evidence before voting?"
                if text not in {entry["content"] for entry in self.sent_message_history}:
                    return text
        variants = (
            "Let's compare concrete claims before choosing a vote.",
            "A clear reason for each accusation would help us decide.",
            "Let's focus on what was said and voted today.",
        )
        prior = {entry["content"] for entry in self.sent_message_history}
        offset = day if isinstance(day, int) else len(self.sent_message_history)
        return next((variants[(offset + index) % len(variants)]
                     for index in range(len(variants))
                     if variants[(offset + index) % len(variants)] not in prior), variants[0])


def create_agent() -> WerewolfAgent:
    return WerewolfAgent()
