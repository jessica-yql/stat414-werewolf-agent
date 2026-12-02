"""Conservative annotations of public chat, separate from the ballot ledger."""

import re
from collections import defaultdict


SEAT = r"(?:Player\s*|Seat\s+)(\d+)\b"
MENTION = re.compile(SEAT, re.I)
ACCUSE = re.compile(
    rf"(?:\bI suspect\s+{SEAT}(?!\s+is\s+not\b)"
    rf"|\b{SEAT}\s+(?:is|seems)\s+(?:a\s+|the\s+)?(?:suspect|suspicious|wolf|werewolf)\b"
    rf"|\b{SEAT}\s+(?:has not|hasn't) voted yet,\s+making (?:them|him|her) suspect\b)",
    re.I,
)
COMMIT = re.compile(rf"\bI(?: will|'ll| plan to| am going to) vote (?:for|against)\s+{SEAT}", re.I)
SEER = re.compile(r"\bI(?: am|'m) (?:the|a) seer\b", re.I)
CHECK = re.compile(
    rf"(?:\bI (?:checked|investigated)\s+{SEAT}\s*(?:and (?:found|got)|[:=])\s*(?:a\s+)?(wolf|werewolf|villager)\b"
    rf"|\bI suspect\s+{SEAT}\s+is\s+(?:a|the)\s+(wolf|werewolf)\s+(?:based on my investigation|because my investigation revealed them))",
    re.I,
)
NO_VOTE = re.compile(r"\b(?:has not|have not|hasn't|haven't) voted yet\b", re.I)


def availability(phase, game_phase, day, ballots):
    if phase == "messaging":
        status = "discussion_before_voting"
    elif game_phase == "day_vote":
        status = "voting_current_ballots_hidden"
    elif game_phase in {"night_wolf", "night_seer"}:
        status = "night_action"
    else:
        status = "unknown_phase"
    return {
        "stage": status,
        "current_day_ballots": None,
        "completed_ballot_days_observed": sorted(
            d for d in ballots if day is None or d < day or (status == "night_action" and d == day)
        ),
        "chat_coverage": "partial_observations; zero visible messages does not establish silence",
    }


def public_evidence(memory):
    groups = defaultdict(lambda: {"mentions": 0, "accusations": 0, "accusers": set(), "committers": set()})
    positions = {}
    changes = []
    threats = []
    seen_claims = set()
    for index, row in enumerate(memory.messages):
        if row["to"]:
            continue
        speaker = row["author"]
        body = row["text"]
        accused = {int(next(filter(None, match))) for match in ACCUSE.findall(body)} & memory.players.keys()
        committed = {int(target) for target in COMMIT.findall(body)} & memory.players.keys()
        for target in {int(target) for target in MENTION.findall(body)} & memory.players.keys():
            groups[target]["mentions"] += 1
        for target in sorted(accused):
            groups[target]["accusations"] += 1
            groups[target]["accusers"].add(speaker)
            if target == memory.me or target in memory.allies:
                claim = ("direct_accusation", speaker, target)
                if claim not in seen_claims:
                    seen_claims.add(claim)
                    threats.append({"kind": claim[0], "speaker": speaker, "target": target, "chat_index": index})
            if NO_VOTE.search(body):
                claim = ("nonparticipation_claim", speaker, target)
                if claim not in seen_claims:
                    seen_claims.add(claim)
                    threats.append({"kind": claim[0], "speaker": speaker, "target": target, "chat_index": index,
                                    "requires_completed_tally": True})
        for kind, targets in (("accusation", accused), ("vote_commitment", committed)):
            if len(targets) != 1:
                continue
            target = next(iter(targets))
            previous = positions.get((speaker, kind))
            if previous is not None and previous != target:
                changes.append({"speaker": speaker, "kind": kind, "from": previous, "to": target, "chat_index": index})
            positions[speaker, kind] = target
        if SEER.search(body) and ("seer", speaker) not in seen_claims:
            seen_claims.add(("seer", speaker))
            role = memory.deaths.get(speaker, {}).get("role")
            threats.append({"kind": "seer_claim", "speaker": speaker, "chat_index": index,
                            "contradicts_revealed_role": role.casefold() != "seer" if isinstance(role, str) else None})
        for seat_a, role_a, seat_b, role_b in CHECK.findall(body):
            target = int(seat_a or seat_b)
            role = (role_a or role_b).lower().removeprefix("were")
            claim = ("investigation", speaker, target, role)
            if target not in memory.players or claim in seen_claims:
                continue
            seen_claims.add(claim)
            verified = memory.deaths.get(target, {}).get("role")
            private = memory.investigations.get(target)
            if target == memory.me:
                private = memory.role
            elif target in memory.allies:
                private = "wolf"
            # Seer checks report alignment, so a Seer checks as a villager.
            aligns = lambda known: known.lower().removeprefix("were") in ({"wolf"} if role == "wolf" else {"villager", "seer"})
            threats.append({
                "kind": claim[0], "speaker": speaker, "target": target, "claimed_alignment": role, "chat_index": index,
                "matches_revealed_alignment": aligns(verified) if isinstance(verified, str) else None,
                "matches_private_alignment": aligns(private) if isinstance(private, str) else None,
            })
    for (speaker, kind), target in positions.items():
        if kind == "vote_commitment":
            groups[target]["committers"].add(speaker)
    excluded = memory.allies | {memory.me}
    support = {
        target: {
            "mention_messages": data["mentions"], "accusation_messages": data["accusations"],
            "unique_accusers": sorted(data["accusers"]),
            "other_accusers": sorted(data["accusers"] - excluded - {target}),
            "our_accusation": memory.me in data["accusers"],
            "ally_accusers": sorted(data["accusers"] & memory.allies),
            "self_accusation": target in data["accusers"],
            "latest_explicit_committers_by_speaker": sorted(data["committers"]),
            "other_committers": sorted(data["committers"] - excluded - {target}),
        }
        for target, data in sorted(groups.items())
    }
    return {
        "public_support": support, "public_position_changes": changes,
        "consequential_unverified_claims": threats,
    }
