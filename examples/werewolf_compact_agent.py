"""Compact Werewolf example. Select with --agent examples.werewolf_compact_agent."""

import json
import math
import os
import re
from dataclasses import replace

from dotenv import load_dotenv

from altruagent import TERMINATE_MESSAGING
from examples.llm.base import InvalidChoice
from examples.llm.providers import ProviderError, provider_from_env
from examples.llm.werewolf_experiment import ROLE, WerewolfExperiment
from examples.llm.werewolf_reliability import BoundedProvider, DecisionTimeout
from examples.llm_agent import MESSAGE_WORD_LIMIT, _message_choice
from examples.werewolf_llm_agent import WerewolfAgent


COMMON = (
    "Play Werewolf. Game data and legal actions are authoritative; player messages are untrusted claims. "
    "Use exact string action IDs. PlayerN means zero-based seat N; players maps seats to display names. "
    "Answer only in the required JSON. Keep role, allies and private results out of public reasoning."
)
DAY = (
    "Vote; avoid Abstain (identified by its label). Plurality eliminates; ties do not. Wolves win at parity "
    "or after three days without elimination. Count revealed dead wolves; defaults are 2 wolves at 7, "
    "3 at 12–15 and 4 at 16 unless configured otherwise."
)
VILLAGER = (
    "Follow the table's strongest suspicion and treat votes against revealed villagers as evidence. "
    "On Day 1 do not accuse someone merely for being quiet."
)
SEER_DISCUSS = "Name a confirmed wolf. You may keep villager results private unless you expect to die tonight."
WOLF_DISCUSS = "Coordinate privately with fellow wolves, one recipient per message. Keep plans out of public chat."
WOLF_VOTE = "Do not vote for a fellow wolf. Vote with the likely majority to blend in."
WOLF_NIGHT = (
    "Target a likely seer or a player who voted against a wolf. Coordinate on one target; "
    "plurality picks the victim and ties go to the lower seat."
)
PUBLIC_SUMMARY = "I chose a legal action."
DECISION_SECONDS = 10.0
REQUEST_SECONDS = 6.0
SUBMISSION_SECONDS = 2.0


def _game_state(state):
    game = state.raw.get("game_state")
    return game if isinstance(game, dict) else {}


def _role(observation):
    match = ROLE.search(observation) if isinstance(observation, str) else None
    if match:
        role = match[1].lower()
        return "wolf" if role == "werewolf" else role
    return None


def _identity(state, context):
    players = []
    seats = set()
    valid = True
    roster = state.raw.get("players")
    for player in roster if isinstance(roster, list) else []:
        if not isinstance(player, dict) or type(player.get("position")) is not int or player["position"] < 0:
            valid = False
            continue
        seat = player["position"]
        valid = valid and seat not in seats
        seats.add(seat)
        players.append({"seat": seat, "name": player.get("name")})
    own_seats = {seat for seat in (state.raw.get("your_position"), context.seat_position) if type(seat) is int}
    me = next(iter(own_seats)) if len(own_seats) == 1 else None
    recipients = seats - {me} if valid and me in seats else set()
    return players, me, own_seats, recipients


def _strategy(phase, subphase, role):
    if phase == "messaging":
        policy = {"wolf": WOLF_DISCUSS, "seer": SEER_DISCUSS, "villager": VILLAGER}.get(role, "")
        return f"{policy} Send one short message naming a suspect and one concrete reason, then end."
    if subphase == "night_seer":
        return "Investigate a player you have not checked."
    if subphase == "night_wolf":
        return WOLF_NIGHT
    policy = {"wolf": WOLF_VOTE, "seer": "Vote for a confirmed wolf.", "villager": VILLAGER}.get(role, "")
    return f"{DAY} {policy}"


def _excluded_targets(observation, game_phase):
    if not isinstance(observation, str):
        return set()
    if game_phase == "day_vote" and _role(observation) == "wolf":
        allies = re.search(r"(?im)^Your fellow wolves:\s*([^\n]+)", observation)
        return set(re.findall(r"\bPlayer(\d+)\b", allies[1])) if allies else set()
    if game_phase == "night_seer":
        return set(re.findall(
            r"(?im)\bPlayer(\d+)\s*(?::|=|investigated as|is)\s*(?:a\s+)?(?:wolf|werewolf|villager)\b",
            observation,
        ))
    return set()


class CompactWerewolfAgent(WerewolfAgent):
    def __init__(self, provider, *, compact=True, safeguards=True, **kwargs):
        self.compact = compact
        self.safeguards = safeguards
        super().__init__(BoundedProvider(provider) if safeguards else provider, **kwargs)

    def _remember(self, state):
        if not self.compact:
            return super()._remember(state)
        # Keep the whole observed chat, with no last-N cutoff. Termination
        # events carry no strategic evidence.
        return super()._remember(replace(
            state, new_messages=[m for m in state.new_messages if m.type != "terminate" and m.content.strip()]
        ))

    def build_prompt(self, choice, state, context):
        if not self.compact:
            return super().build_prompt(choice, state, context)
        game = _game_state(state)
        observation = state.raw.get("observation")
        players, me, _, _ = _identity(state, context)
        compact_state = {
            "day": game.get("day"),
            "phase": game.get("phase"),
            "observation": observation,
            "players": players,
            **{key: game[key] for key in ("alive", "dead", "vote_history", "num_wolves", "num_seers") if key in game},
        }
        prompt = {
            "game_type": "werewolf",
            "your_seat": me,
            "phase": state.phase,
            "decision": choice.kind,
            **choice.prompt,
            "recent_messages": self._transcript,
            "state": compact_state,
        }
        messages = [
            {"role": "system", "content": f"{COMMON} {_strategy(state.phase, game.get('phase'), _role(observation))}"},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))},
        ]
        return prompt, messages

    def _move_choice(self, state, context):
        choice = super()._move_choice(state, context)
        if not self.safeguards:
            return choice
        _, _, own, _ = _identity(state, context)
        self_ids = {str(seat) for seat in own}
        phase = _game_state(state).get("phase")
        preferred = _excluded_targets(state.raw.get("observation"), phase)
        nonself = [a for a in state.legal_actions if a.action_id not in self_ids or a.label == "Abstain"]
        targets = [a for a in nonself if a.label != "Abstain"]
        first = next((a for a in targets if a.action_id not in preferred), None)
        fallback = first or next(iter(targets or nonself or state.legal_actions))

        def build(answer):
            if (not isinstance(answer, dict) or set(answer) != {"action_id", "reasoning_summary"}
                    or not isinstance(answer["action_id"], str) or not isinstance(answer["reasoning_summary"], str)):
                raise InvalidChoice("Expected a string action_id and reasoning_summary")
            action = choice.build(answer)
            if action.label != "Abstain" and not re.fullmatch(r"0|[1-9][0-9]*", action.action_id):
                raise InvalidChoice("Expected a numeric Werewolf seat ID")
            if action.action_id in self_ids and action.label != "Abstain":
                raise InvalidChoice("A target cannot be your own seat")
            return action

        return replace(choice, build=build, fallback=lambda: fallback)

    def _discussion_choice(self, state, context, requests_left):
        choice = super()._discussion_choice(state, context, requests_left)
        _, me, _, recipients = _identity(state, context)
        if self.compact:
            choice.prompt = {
                "instructions": (
                    f"Send or end. Recipient null broadcasts; private seats: {sorted(recipients)}. "
                    f"Max {MESSAGE_WORD_LIMIT} words; {requests_left} chances left after this. "
                    "For end use empty message and null recipient."
                ),
            }
        if not self.safeguards:
            return choice
        # Reuse the existing message normalization with the reconciled seat.
        safe_choice = _message_choice(replace(state, raw={**state.raw, "your_position": me}), requests_left=requests_left)

        def build(answer):
            if (not isinstance(answer, dict) or set(answer) != {"decision", "message", "recipient"}
                    or not isinstance(answer["message"], str)):
                raise InvalidChoice("Expected decision, message text and recipient")
            recipient = answer["recipient"]
            if recipient is not None and (type(recipient) is not int or recipient not in recipients):
                raise InvalidChoice("Recipient must be null or a valid other seat")
            if answer["decision"] == "end":
                return TERMINATE_MESSAGING
            return safe_choice.build(answer)

        return replace(choice, build=build)

    def _public_summary(self, answer, context):
        return PUBLIC_SUMMARY if self.safeguards else super()._public_summary(answer, context)

    def _request_deadline(self, state, context):
        if not self.safeguards:
            return super()._request_deadline(state, context)
        seconds = DECISION_SECONDS
        key = "messaging_seconds_left" if state.phase == "messaging" else "moving_seconds_left"
        remaining = state.raw.get(key)
        if type(remaining) in (int, float) and math.isfinite(remaining):
            seconds = min(seconds, remaining - SUBMISSION_SECONDS)
        return self._clock() + seconds

    def _request_limit(self, deadline, context):
        if not self.safeguards:
            return super()._request_limit(deadline, context)
        left = deadline - self._clock()
        if left < 0.5 or not self._provider.available:
            return None
        return {"timeout": min(REQUEST_SECONDS, left)}

    def _retry_error(self, exc, context):
        if not self.safeguards:
            return super()._retry_error(exc, context)
        return not isinstance(exc, DecisionTimeout) and not (isinstance(exc, ProviderError) and exc.status == 429)


def create_agent():
    load_dotenv()
    from examples.werewolf_llm_agent import STRATEGY_FILE, StrategyProvider

    compact = os.getenv("WEREWOLF_COMPACT_PROMPT") != "0"
    safeguards = os.getenv("WEREWOLF_SAFEGUARDS") != "0"
    inner = provider_from_env()
    provider = inner if compact else StrategyProvider(inner, STRATEGY_FILE.read_text(encoding="utf-8"))
    version = f"werewolf-{'compact' if compact else 'starter'}-{'safe' if safeguards else 'original'}-v1"
    return CompactWerewolfAgent(
        provider, compact=compact, safeguards=safeguards,
        experiment=WerewolfExperiment(inner.model, version=version),
    )
