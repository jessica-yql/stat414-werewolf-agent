"""Audit historical Werewolf decisions and compare prompts without inference."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from altruagent import DecisionContext
from examples.llm_agent import MESSAGE_REQUESTS_PER_ROUND
from examples.werewolf_compact_agent import CompactWerewolfAgent
from examples.werewolf_memory_agent import MemoryWerewolfAgent
from scripts.replay_werewolf_prompts import _components, _state


TARGET = r"Player(\d+)"
DIRECT_VOTE = re.compile(rf"{TARGET} voted for {TARGET}", re.I)
PASSIVE_VOTE = re.compile(rf"{TARGET} was voted for by {TARGET}", re.I)
RECIPROCAL = re.compile(rf"{TARGET}[^.!?]*?reciprocated votes with {TARGET}", re.I)
SILENCE = re.compile(rf"{TARGET}[^.!?]*?(?:hasn.t spoken(?: much| at all)?|remained silent|(?:have|has) been quiet|seems quiet)", re.I)
ABSOLUTE_SILENCE = re.compile(r"at all|remained silent", re.I)
ACCUSATION = re.compile(rf"{TARGET}[^.!?]*?(?:suspic|werewolf|voted for the killed player|voted for Player\d+, the victim)", re.I)


def audit_text(text, memory):
    votes = {(author, target) for ballot in memory.ballots.values() for author, target in ballot["votes"].items()}
    findings = []
    for pattern, invert in ((DIRECT_VOTE, False), (PASSIVE_VOTE, True), (RECIPROCAL, False)):
        for match in pattern.finditer(text):
            a, b = map(int, match.groups())
            if invert:
                a, b = b, a
            reciprocal = pattern is RECIPROCAL
            observed = (a, b) in votes and (not reciprocal or (b, a) in votes)
            findings.append({"claim": "reciprocal_vote" if reciprocal else "vote", "seats": [a, b],
                             "assessment": "supported" if observed else "not_observed"})
    for match in SILENCE.finditer(text):
        seat = int(match[1])
        count = sum(row["author"] == seat and not row["to"] for row in memory.messages)
        if ABSOLUTE_SILENCE.search(match[0]):
            assessment = "contradicted" if count else "unverified"
        else:
            assessment = "subjective"
        findings.append({"claim": "silence", "seat": seat, "public_messages_seen": count, "assessment": assessment})
    return findings


def replay(path):
    compact = CompactWerewolfAgent(None, safeguards=False)
    memory_agent = MemoryWerewolfAgent(None, safeguards=False)
    memory = memory_agent.memory
    windows = Counter()
    accusations = Counter()
    rows = []
    active = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["event"] == "decision_input":
                active = record
                state = _state(record)
                context = DecisionContext(record["match_id"], None, "werewolf", "replay", record["seat"])
                compact._transcript = [m for m in record["recent_messages"] if m["text"].strip()]
                memory.observe(state, context)
                memory.replay_messages(record["recent_messages"])
                if state.phase == "messaging":
                    window = (record["day"], state.state_version)
                    windows[window] += 1
                    left = MESSAGE_REQUESTS_PER_ROUND - windows[window]
                    choice = compact._discussion_choice(state, context, left)
                else:
                    choice = compact._move_choice(state, context)
                old_prompt, old_wire = compact.build_prompt(choice, state, context)
                new_prompt, new_wire = memory_agent.build_prompt(choice, state, context)
                assert old_prompt.get("legal_actions") == new_prompt.get("legal_actions")
                assert memory.me == record["seat"]
                for ballot in record["game_state"].get("vote_history") or []:
                    for author, target in ballot.get("votes", {}).items():
                        assert memory.ballots[ballot["day"]]["votes"][memory._identity(author)] == memory.target(target)
                assert {memory._identity(d["player"]) for d in record["game_state"].get("dead", [])} <= set(memory.deaths)
                rows.append({
                    "decision": record["decision_id"],
                    "compact_bytes": sum(_components(old_prompt, old_wire, choice, compact=True).values()),
                    "memory_bytes": sum(_components(new_prompt, new_wire, choice, compact=True).values()),
                    "observed_ballot_days": sorted(memory.ballots),
                })
            elif record["event"] == "decision_output" and active and record["decision_id"] == active["decision_id"]:
                choice = record["selected"]
                text = choice.get("message") or choice.get("reasoning_summary") or ""
                rows[-1]["claims"] = audit_text(text, memory)
                accusation = ACCUSATION.search(text) if choice.get("decision") == "send" and not choice.get("recipients") else None
                if accusation:
                    target = int(accusation[1])
                    accusations[target] += 1
                    if accusations[target] > 1:
                        rows[-1]["repeated_public_accusation_target"] = target
                if "action_id" in choice:
                    memory.own_action(active["day"], active["game_phase"], choice["action_id"], source="selected_in_log")
    return {
        "agent_version": active["agent_version"] if active else None,
        "decisions": rows,
        "estimated_input_tokens": {name: round(sum(row[f"{name}_bytes"] for row in rows) / 4)
                                   for name in ("compact", "memory")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    print(json.dumps([replay(path) for path in parser.parse_args().logs], indent=2))


if __name__ == "__main__":
    main()
