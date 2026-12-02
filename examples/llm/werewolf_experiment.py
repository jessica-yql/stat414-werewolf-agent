"""Local, per-run Werewolf telemetry. Decision records contain seat-visible data."""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from altruagent import SendMessage, WithReasoning


LOG_DIR = Path(__file__).resolve().parents[2] / ".werewolf-experiments"
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
REQUEST_TYPES = {"day_vote": "voting", "night_seer": "investigation", "night_wolf": "night_target"}
ROLE = re.compile(r"\byour role\s*:\s*(wolf|werewolf|seer|villager)\b", re.I)
SECRET_NAME = re.compile(r"key|token|secret|password|credential|authorization", re.I)
SECRET_FIELD = re.compile(
    r"api[_-]?key|(?:access|refresh|session|auth)[_-]?token|secret|password|credential|authorization|"
    r"^headers$|^cookies?$|^token$|seat[_-]?grant", re.I
)
SECRET_TEXT = re.compile(
    r"(?i)\b(?:(?:Bearer|Basic)\s+[^\s,;]+|(?:gsk_|sk-)[\w-]+|"
    r"(?:authorization|api[_-]?key|password|secret)\s*[:=]\s*[^\s,;]+)"
)


class WerewolfExperiment:
    def __init__(self, model=None, *, directory=LOG_DIR, log=print, version="starter-baseline-v1"):
        self._path = directory / f"{uuid4().hex}.jsonl"
        self._log = log
        self._secrets = sorted(
            {value for name, value in os.environ.items() if SECRET_NAME.search(name) and value},
            key=len, reverse=True,
        )
        self._version = os.getenv("WEREWOLF_AGENT_VERSION") or version
        self._model = model
        self._created = False
        self._disabled = False
        self._decision_id = 0
        self._role = None
        self._requests = 0
        self._retries = 0
        self._fallbacks = 0
        self._latency_ms = 0.0
        self._tokens = dict.fromkeys(TOKEN_FIELDS, 0)
        self._requests_with_total_tokens = 0

    def _redact(self, value):
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, "[redacted]")
            return SECRET_TEXT.sub("[redacted]", value)
        if isinstance(value, dict):
            return {
                self._redact(key): self._redact(item)
                for key, item in value.items() if not SECRET_FIELD.search(str(key))
            }
        if isinstance(value, (list, tuple)):
            return [self._redact(item) for item in value]
        return value

    def _write(self, event, context, **fields):
        if self._disabled:
            return
        record = {
            "schema_version": 1,
            "event": event,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "match_id": context.session_id,
            "agent_version": self._version,
            "model": self._model,
            "role": self._role,
            **fields,
        }
        try:
            self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            flags = os.O_WRONLY | (os.O_APPEND if self._created else os.O_CREAT | os.O_EXCL)
            with os.fdopen(os.open(self._path, flags, 0o600), "a", encoding="utf-8") as stream:
                stream.write(json.dumps(self._redact(record), ensure_ascii=False) + "\n")
            self._created = True
        except (OSError, ValueError, TypeError, RecursionError):
            self._disabled = True
            self._log("[experiment] Could not write local Werewolf telemetry. Gameplay continues.")

    def begin(self, state, context, choice, prompt):
        self._decision_id += 1
        observation = state.raw.get("observation")
        role = ROLE.search(observation) if isinstance(observation, str) else None
        if role:
            self._role = role[1].lower()
        game_state = state.raw.get("game_state")
        if not isinstance(game_state, dict):
            game_state = {}
        players = state.raw.get("players")
        if not isinstance(players, list):
            players = []
        subphase = game_state.get("phase")
        self._decision = {
            "decision_id": self._decision_id,
            "day": game_state.get("day"),
            "phase": state.phase,
            "game_phase": subphase,
            "request_type": "discussion" if choice.kind == "message" else REQUEST_TYPES.get(subphase, "action"),
        }
        self._write(
            "decision_input", context, **self._decision,
            state_version=state.state_version,
            seat=context.seat_position,
            observation=observation,
            game_state={key: game_state[key] for key in ("alive", "dead", "vote_history") if key in game_state},
            players=[{key: p[key] for key in ("position", "name") if key in p}
                     for p in players if isinstance(p, dict)],
            legal_actions=[{"action_id": a.action_id, "label": a.label} for a in state.legal_actions],
            recent_messages=prompt["recent_messages"],
            new_messages=[
                {"index": m.index, "sender": m.sender, "recipients": m.recipients, "content": m.content, "type": m.type}
                for m in state.new_messages
            ],
            prompt_state_truncated=isinstance(prompt["state"], str) and prompt["state"].endswith("...(truncated)"),
        )

    def request(self, context, attempt, latency_ms, metadata, answer, error):
        usage = {key: metadata.get(key) for key in TOKEN_FIELDS}
        self._requests += 1
        self._retries += attempt > 1
        self._latency_ms += latency_ms
        self._requests_with_total_tokens += usage["total_tokens"] is not None
        for key, value in usage.items():
            if value is not None:
                self._tokens[key] += value
        self._write(
            "inference_request", context, **self._decision, attempt=attempt, retry=attempt > 1,
            latency_ms=round(latency_ms, 3), **usage,
            http_status=metadata.get("http_status"), api_error=metadata.get("api_error"),
            decision_error=error, model_response=answer,
        )

    def selection(self, context, selected, *, fallback):
        self._fallbacks += fallback
        if isinstance(selected, WithReasoning):
            selection = {"action_id": selected.action.action_id, "reasoning_summary": selected.reasoning_summary}
        elif isinstance(selected, SendMessage):
            selection = {"decision": "send", "message": selected.content, "recipients": selected.recipients}
        else:
            selection = {"decision": "end"}
        self._write("decision_output", context, **self._decision, fallback=fallback, selected=selection)

    def finish(self, state, context, duration_seconds):
        from altruagent.worker import game_outcome

        final = state.final_result or {}
        self._write(
            "match_end", context, visibility="post_game", duration_seconds=round(duration_seconds, 3),
            outcome=game_outcome(state, context.agent_id),
            final_result={key: final[key] for key in ("status", "your_return", "termination_reason", "result")
                          if key in final},
            requests=self._requests, retries=self._retries, fallbacks=self._fallbacks,
            **self._tokens, requests_with_total_tokens=self._requests_with_total_tokens,
            average_latency_ms=round(self._latency_ms / self._requests, 3) if self._requests else None,
        )
