"""Estimate starter and compact prompt sizes from local decision logs; no inference."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from altruagent import DecisionContext, GameState
from examples.llm_agent import LLMAgent, MESSAGE_REQUESTS_PER_ROUND, _SYSTEM_PROMPT
from examples.werewolf_compact_agent import COMMON, CompactWerewolfAgent
from examples.werewolf_llm_agent import STRATEGY_FILE, StrategyProvider


def _bytes(value):
    return len(value.encode("utf-8"))


def _components(prompt, messages, choice, *, compact):
    def encoded(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":") if compact else None)

    state = _bytes(encoded(prompt["state"]))
    history = _bytes(encoded(prompt["recent_messages"]))
    legal = _bytes(encoded(prompt["legal_actions"])) if "legal_actions" in prompt else 0
    user = _bytes(messages[1]["content"])
    system = _bytes(COMMON if compact else _SYSTEM_PROMPT)
    schema = {"type": "json_schema", "json_schema": {"name": choice.kind, "strict": True, "schema": choice.schema}}
    return {
        "system_instructions": system,
        "strategy_and_separator": _bytes(messages[0]["content"]) - system,
        "state": state, "history": history, "legal_action_list": legal,
        "user_framing_and_instructions": user - state - history - legal,
        "response_format_json": _bytes(json.dumps(schema, ensure_ascii=False, separators=(",", ":"))),
    }


def _state(record):
    return GameState.from_mcp_state({
        "session_id": record["match_id"], "game_type": "werewolf", "phase": record["phase"],
        "state_version": record["state_version"], "your_position": record["seat"],
        "players": record["players"], "observation": record["observation"],
        "game_state": {**record["game_state"], "phase": record["game_phase"], "day": record["day"]},
        "is_current_actor": record["phase"] == "moving",
        "legal_actions": {"actions": record["legal_actions"]},
    })


def replay(path):
    baseline = LLMAgent(None)
    compact = CompactWerewolfAgent(None, safeguards=False)
    strategy = StrategyProvider(None, STRATEGY_FILE.read_text(encoding="utf-8"))
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    rounds = Counter()
    observed = defaultdict(Counter)
    rows = []
    for record in records:
        if record["event"] == "inference_request":
            for key in (
                f"type/{record['request_type']}", f"day/{record['day']}",
                f"phase/{record['phase']}/{record['game_phase']}",
            ):
                for metric in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    observed[key][metric] += record.get(metric) or 0
                observed[key]["requests"] += 1
        if record["event"] != "decision_input":
            continue
        state = _state(record)
        context = DecisionContext(record["match_id"], None, "werewolf", "replay", record["seat"])
        history = record["recent_messages"]
        baseline._transcript = history
        # Earlier JSONL captures only the starter's last 30 messages, so use
        # the same available substantive history and drop blank protocol entries.
        compact._transcript = [message for message in history if message["text"].strip()]
        if record["request_type"] == "discussion":
            window = (record["day"], record["state_version"])
            rounds[window] += 1
            left = MESSAGE_REQUESTS_PER_ROUND - rounds[window]
            old_choice = baseline._discussion_choice(state, context, left)
            new_choice = compact._discussion_choice(state, context, left)
        else:
            old_choice = baseline._move_choice(state, context)
            new_choice = compact._move_choice(state, context)
        old_prompt, old_messages = baseline.build_prompt(old_choice, state, context)
        new_prompt, new_messages = compact.build_prompt(new_choice, state, context)
        new_state = new_prompt["state"]
        verified = (
            new_state["observation"] == record["observation"]
            and new_prompt["your_seat"] == record["seat"]
            and new_prompt["phase"] == record["phase"]
            and new_state["day"] == record["day"]
            and new_state["phase"] == record["game_phase"]
            and new_state["players"] == [{"seat": p["position"], "name": p["name"]} for p in record["players"]]
            and all(new_state.get(key) == value for key, value in record["game_state"].items())
            and new_prompt.get("legal_actions", []) == record["legal_actions"]
            and old_choice.schema == new_choice.schema
            and new_prompt["recent_messages"] == [m for m in history if m["text"].strip()]
        )
        if not verified:
            raise ValueError(f"Evidence mismatch on decision {record['decision_id']}")
        rows.append({
            "decision": record["decision_id"], "day": record["day"], "type": record["request_type"],
            "starter": _components(old_prompt, strategy.prepare_messages(old_messages), old_choice, compact=False),
            "compact": _components(new_prompt, new_messages, new_choice, compact=True),
        })
    totals = {version: Counter() for version in ("starter", "compact")}
    for row in rows:
        for version in totals:
            totals[version].update(row[version])
    return {
        "provider_reported": observed,
        "reconstructed_utf8_bytes": totals,
        "estimated_input_tokens_bytes_divided_by_four": {
            version: round(sum(parts.values()) / 4) for version, parts in totals.items()
        },
        "verified_decisions": len(rows), "decisions": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.log), indent=2))


if __name__ == "__main__":
    main()
