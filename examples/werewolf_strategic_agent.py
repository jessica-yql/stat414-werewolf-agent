"""Phase-aware evidence agent. Select with --agent examples.werewolf_strategic_agent."""

import json
from dataclasses import replace

from dotenv import load_dotenv

from altruagent import SendMessage
from examples.llm.base import InvalidChoice
from examples.llm.providers import provider_from_env
from examples.llm.werewolf_experiment import WerewolfExperiment
from examples.llm.werewolf_strategy_evidence import ACCUSE, NO_VOTE, availability, public_evidence
from examples.werewolf_compact_agent import _game_state
from examples.werewolf_memory_agent import MemoryWerewolfAgent


EVIDENCE_RULES = (
    "Use evidence_availability before making factual claims. During discussion voting has not opened. During voting "
    "current ballots are hidden. Never infer individual inactivity from a missing tally or missing chat. "
    "Public claims and commitments are unverified; only the historical ballot ledger records votes. Count unique "
    "other speakers, not repetitions, our statements, allies, or a target's self-accusations. Position changes "
    "are in observed chat order; old commitments may be stale. A correct investigation claim does not prove Seer identity."
)
VOTE_RULES = (
    "Before voting compare evidence quality, immediate pressure on our seat or allies, distinct current supporters "
    "and explicit commitments, and plausible alternative targets. Consider whether a switch would split the vote. "
    "Respect private and confirmed role knowledge. For wolves weigh claim credibility and survival; do not automatically "
    "vote against a claimant. For villagers and Seers separate verified facts from other players' claims. Choose the legal vote yourself."
)
CHAT_RULES = (
    "Give each message a purpose: ask for a provisional target, share supported evidence, respond to a claim, "
    "coordinate, or revise a position. Do not repeat an unsupported accusation. Reinforce only when useful. "
    "Wolves may redirect suspicion or bluff intentionally, but distinguish the bluff from your evidence and do not "
    "fabricate factual voting or chat history. Ending forfeits remaining opportunities this window."
)


class StrategicExperiment(WerewolfExperiment):
    """Record server-observed results separately from decision-time evidence."""

    def __init__(self, model, **kwargs):
        super().__init__(model, version="werewolf-strategic-evidence-v1", **kwargs)
        self._outcome_events = set()

    def observe_outcomes(self, state, context, *, terminal=False):
        game = _game_state(state)
        for key, event in (("vote_history", "completed_vote_tally"), ("dead", "elimination")):
            for entry in game.get(key) or []:
                if not isinstance(entry, dict):
                    continue
                signature = (event, json.dumps(entry, sort_keys=True))
                if signature in self._outcome_events:
                    continue
                self._outcome_events.add(signature)
                self._write(
                    "observed_match_outcome", context, visibility="analysis_only",
                    outcome_event=event, evidence=entry, state_version=state.state_version,
                    after_our_elimination=state.raw.get("eliminated"), terminal_snapshot=terminal,
                )


class StrategicWerewolfAgent(MemoryWerewolfAgent):
    def __init__(self, provider, **kwargs):
        super().__init__(provider, **kwargs)
        self._malformed_evidence_warnings = set()

    def _safe_evidence_state(self, state):
        game = _game_state(state)
        updated = {}
        for key in ("vote_history", "dead"):
            if key not in game or game[key] is None:
                continue
            rows = game[key]
            valid = []
            if isinstance(rows, list):
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    if key == "vote_history":
                        if type(row.get("day")) is not int or not isinstance(row.get("votes"), dict):
                            continue
                    elif not isinstance(row.get("player"), str) and type(row.get("player")) is not int:
                        continue
                    valid.append(row)
                if len(valid) == len(rows):
                    continue
            updated[key] = valid
            if key not in self._malformed_evidence_warnings:
                self._malformed_evidence_warnings.add(key)
                self._log(f"[werewolf] Ignoring malformed {key}; previously observed evidence retained.")
        if not updated:
            return state
        return replace(state, raw={**state.raw, "game_state": {**game, **updated}})

    def on_game_observation(self, state, context):
        state = self._safe_evidence_state(state)
        experiment = self._experiment_for(context)
        if experiment is not None:
            experiment.observe_outcomes(state, context)
        if not state.raw.get("eliminated"):
            super().on_game_observation(state, context)

    def on_match_end(self, state, context, duration_seconds):
        experiment = self._experiment_for(context)
        if experiment is not None:
            experiment.observe_outcomes(self._safe_evidence_state(state), context, terminal=True)
        super().on_match_end(state, context, duration_seconds)

    def _discussion_choice(self, state, context, requests_left):
        choice = super()._discussion_choice(state, context, requests_left)
        objective = (
            "Early opportunity: when evidence is sparse, ask for information or coordinate privately."
            if requests_left else
            "Final opportunity: respond to new evidence or threats, clarify a vote, or end if you have nothing to add."
        )
        choice.prompt["instructions"] += " " + objective

        def build(answer):
            message = choice.build(answer)
            if isinstance(message, SendMessage) and NO_VOTE.search(message.content) and ACCUSE.search(message.content):
                raise InvalidChoice("Current voting has not opened; choose an objective without accusing someone of not voting yet.")
            return message

        return replace(choice, build=build)

    def build_prompt(self, choice, state, context):
        prompt, messages = super().build_prompt(choice, state, context)
        game = _game_state(state)
        day, phase = game.get("day"), game.get("phase")
        evidence = public_evidence(self.memory)
        # Put derived threats before the chat transcript and keep both separate from verified state.
        prompt = {
            "evidence_availability": availability(state.phase, phase, day, self.memory.ballots),
            "consequential_unverified_claims": evidence["consequential_unverified_claims"],
            "public_support": evidence["public_support"],
            "public_position_changes": evidence["public_position_changes"],
            **prompt,
        }
        policy = CHAT_RULES if state.phase == "messaging" else VOTE_RULES if phase == "day_vote" else (
            "Use role knowledge and consequential claims to choose the legal night target. Treat public claims as unverified."
        )
        messages[0]["content"] += f" {EVIDENCE_RULES} {policy}"
        messages[1]["content"] = json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))
        return prompt, messages


def create_agent():
    load_dotenv()
    provider = provider_from_env()
    if provider.model != "openai/gpt-oss-20b":
        raise RuntimeError("The strategic evidence experiment requires OPENAI_MODEL=openai/gpt-oss-20b.")
    return StrategicWerewolfAgent(provider, experiment=StrategicExperiment(provider.model))
