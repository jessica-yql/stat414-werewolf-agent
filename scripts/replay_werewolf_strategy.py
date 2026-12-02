"""Replay decision prefixes through both evidence agents without inference."""

import argparse
import json
from collections import Counter
from pathlib import Path

from altruagent import DecisionContext
from examples.llm_agent import MESSAGE_REQUESTS_PER_ROUND
from examples.werewolf_memory_agent import MemoryWerewolfAgent
from examples.werewolf_strategic_agent import StrategicWerewolfAgent
from scripts.replay_werewolf_prompts import _components, _state


def replay(path):
    memory_agent = MemoryWerewolfAgent(None, safeguards=False)
    strategic_agent = StrategicWerewolfAgent(None, safeguards=False)
    strategic_agent.memory = memory_agent.memory
    rounds = Counter()
    sizes = Counter()
    decisions = []
    active = None
    with path.open(encoding="utf-8") as stream:
        for record in map(json.loads, stream):
            if record["event"] == "decision_input":
                active = record
                state = _state(record)
                context = DecisionContext(record["match_id"], None, "werewolf", "replay", record["seat"])
                memory = memory_agent.memory
                memory.observe(state, context)
                memory.replay_messages(record["recent_messages"])
                if state.phase == "messaging":
                    window = (record["day"], state.state_version)
                    rounds[window] += 1
                    left = MESSAGE_REQUESTS_PER_ROUND - rounds[window]
                    choices = [bot._discussion_choice(state, context, left) for bot in (memory_agent, strategic_agent)]
                else:
                    choices = [bot._move_choice(state, context) for bot in (memory_agent, strategic_agent)]
                baseline, baseline_wire = memory_agent.build_prompt(choices[0], state, context)
                prompt, wire = strategic_agent.build_prompt(choices[1], state, context)
                assert baseline["state"] == prompt["state"] and baseline["recent_messages"] == prompt["recent_messages"]
                assert choices[0].schema == choices[1].schema
                assert baseline.get("legal_actions") == prompt.get("legal_actions") == (record["legal_actions"] or None)
                assert prompt["your_seat"] == record["seat"]
                assert prompt["evidence_availability"]["current_day_ballots"] is None
                sizes["memory"] += sum(_components(baseline, baseline_wire, choices[0], compact=True).values())
                sizes["strategic"] += sum(_components(prompt, wire, choices[1], compact=True).values())
                decisions.append({
                    "decision": record["decision_id"], **prompt["evidence_availability"],
                    "public_support": prompt["public_support"],
                    "claims": prompt["consequential_unverified_claims"],
                })
            elif record["event"] == "decision_output" and active and record["decision_id"] == active["decision_id"]:
                action_id = record["selected"].get("action_id")
                if action_id is not None:
                    memory_agent.memory.own_action(active["day"], active["game_phase"], action_id, source="selected_in_log")
    return {
        "match_id": active["match_id"] if active else None,
        "recorded_agent": active["agent_version"] if active else None,
        "estimated_input_tokens": {variant: round(size / 4) for variant, size in sizes.items()},
        "decisions": decisions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--details", action="store_true", help="Include per-decision annotations")
    args = parser.parse_args()
    reports = [replay(path) for path in args.logs]
    if not args.details:
        for report in reports:
            report["decisions"] = len(report["decisions"])
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
