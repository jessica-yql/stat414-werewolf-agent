"""Select with --agent examples.werewolf_memory_agent."""

import json

from dotenv import load_dotenv

from altruagent import WithReasoning
from altruagent.models import Message
from examples.llm.providers import provider_from_env
from examples.llm.werewolf_experiment import WerewolfExperiment
from examples.llm.werewolf_memory import WerewolfMemory
from examples.werewolf_compact_agent import COMMON, CompactWerewolfAgent, _game_state, _strategy


POLICY = {
    "villager": "Compare recorded ballots and public claims before coordinating a vote. Cite a concrete day or message.",
    "seer": "Use past investigations to avoid repeat checks. Prefer a check that would change a vote or clarify conflicting claims. Weigh strategic disclosure.",
    "wolf": "Protect known allies, coordinate privately, and choose credible public claims consistent with the record.",
}
EVIDENCE = (
    "Verified facts, private observations, and attributed chat are separate. Treat role claims as unverified. "
    "Check voting claims against the dated ballots. Features are counts from observed evidence, not suspicion scores. "
    "Missing chat does not imply silence."
)
DISCUSSION = (
    "Review your prior public statements in chat (author matching your seat, broadcast to everyone). "
    "Add evidence, coordinate a vote, answer a player, or advance a role objective. Reinforce a point only if useful."
)


class MemoryWerewolfAgent(CompactWerewolfAgent):
    def __init__(self, provider, **kwargs):
        super().__init__(provider, **kwargs)
        self.memory = WerewolfMemory()
        self._pending_action = None

    def _remember(self, state):
        # The evidence log owns the transcript for this variant.
        return None

    def on_game_observation(self, state, context):
        self.memory.observe(state, context)

    def build_prompt(self, choice, state, context):
        self.on_game_observation(state, context)
        prompt, _ = super().build_prompt(choice, state, context)
        game = _game_state(state)
        discussion = state.phase == "messaging"
        role = self.memory.role
        prompt["your_seat"] = self.memory.me
        prompt["state"] = {
            "day": game.get("day"),
            "phase": game.get("phase"),
            "players": self.memory.players,
            **self.memory.context(),
        }
        prompt["recent_messages"] = [
            {"from": f"Player{row['author']}",
             "to": [f"Player{seat}" for seat in row["to"]] or "everyone", "text": row["text"]}
            for row in self.memory.messages
        ]
        system = " ".join(filter(None, (
            COMMON, _strategy(state.phase, game.get("phase"), role), EVIDENCE,
            POLICY.get(role), DISCUSSION if discussion else None,
        )))
        return prompt, [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False, separators=(",", ":"))},
        ]

    def choose_action(self, state, context):
        self._pending_action = None
        selected = super().choose_action(state, context)
        if isinstance(selected, WithReasoning) and hasattr(selected.action, "action_id"):
            game = _game_state(state)
            self._pending_action = (game.get("day"), game.get("phase"), selected.action.action_id)
        return selected

    def on_action_result(self, result, context):
        super().on_action_result(result, context)
        if self._pending_action and not result.get("error") and result.get("accepted") is not False:
            self.memory.own_action(*self._pending_action, source="server_acknowledged")
        self._pending_action = None

    def on_message_result(self, decision, result, context):
        if result.get("error") or result.get("accepted") is False:
            return
        echo = result.get("message")
        if isinstance(echo, dict) and ("seq" in echo or "index" in echo) and "content" in echo:
            self.memory.observe_message(Message.from_dict({
                **echo, "sender": self.memory.me, "type": "chat",
                "content": decision.content, "recipients": decision.recipients,
            }))
        else:
            self.memory.own_message_sent(decision.content, decision.recipients)


def create_agent():
    load_dotenv()
    provider = provider_from_env()
    return MemoryWerewolfAgent(
        provider, experiment=WerewolfExperiment(provider.model, version="werewolf-memory-safe-v1")
    )
