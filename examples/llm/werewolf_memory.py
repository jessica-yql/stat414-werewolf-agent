"""Match-local, seat-visible evidence and deterministic Werewolf features."""

import re
from collections import Counter, defaultdict
from itertools import combinations

from examples.llm.werewolf_experiment import ROLE


PLAYER = re.compile(r"Player(0|[1-9][0-9]*)", re.I)
ALLIES = re.compile(r"^Your fellow wolves:[ \t]*(.*)$", re.I | re.M)
INVESTIGATION = re.compile(
    r"(?im)\bPlayer(\d+)\s*(?::|=|investigated as|is)\s*(?:a\s+)?(wolf|werewolf|villager)\b"
)
ABSTAIN = "abstain"


class WerewolfMemory:
    def __init__(self):
        self.players = {}
        self._aliases = defaultdict(set)
        self.me = None
        self.role = None
        self.alive = None
        self.deaths = {}
        self.ballots = {}
        self.allies = set()
        self.investigations = {}
        self.private_details = {}
        self.messages = []
        self.actions = []
        self._seen_messages = set()
        self._unmatched_sends = []
        self._replay_window = []

    def seat(self, value):
        """Resolve roster names and PlayerN aliases only when unambiguous."""
        if type(value) is int:
            return value if value in self.players else None
        if not isinstance(value, str):
            return None
        matches = set(self._aliases.get(value, ()))
        alias = PLAYER.fullmatch(value)
        if alias and int(alias[1]) in self.players:
            matches.add(int(alias[1]))
        if re.fullmatch(r"0|[1-9][0-9]*", value) and int(value) in self.players:
            matches.add(int(value))
        return next(iter(matches)) if len(matches) == 1 else None

    def _identity(self, value):
        seat = self.seat(value)
        return value if seat is None else seat

    def target(self, value):
        if isinstance(value, str) and value.casefold() == ABSTAIN:
            return ABSTAIN
        if value is None:
            return None
        return self._identity(value)

    def observe(self, state, context):
        if state.is_terminal:
            return
        raw = state.raw
        roster = raw.get("players")
        roster_changed = False
        for player in roster if isinstance(roster, list) else []:
            if (isinstance(player, dict) and type(player.get("position")) is int
                    and player["position"] >= 0 and isinstance(player.get("name"), str)):
                seat = player["position"]
                name = player["name"]
                roster_changed |= self.players.get(seat) != name
                self.players[seat] = name
                self._aliases[name].add(seat)
        if roster_changed:
            if self.alive is not None:
                self.alive = list(dict.fromkeys(map(self._identity, self.alive)))
            deaths = {}
            for player, death in self.deaths.items():
                seat = self._identity(player)
                deaths[seat] = {**death, "player": seat}
            self.deaths = deaths
            for ballot in self.ballots.values():
                ballot["votes"] = {self._identity(author): self.target(target)
                                   for author, target in ballot["votes"].items()}
                if "eliminated" in ballot:
                    ballot["eliminated"] = self._identity(ballot["eliminated"])
        own = {seat for seat in (raw.get("your_position"), context.seat_position)
               if type(seat) is int and seat >= 0}
        if own:
            self.me = next(iter(own)) if len(own) == 1 else None

        game = raw.get("game_state")
        if isinstance(game, dict):
            if isinstance(game.get("alive"), list):
                self.alive = list(dict.fromkeys(self._identity(name) for name in game["alive"]
                                                if isinstance(name, str) or type(name) is int))
            for death in game.get("dead") or []:
                if isinstance(death, dict) and isinstance(death.get("player"), (str, int)):
                    seat = self._identity(death["player"])
                    self.deaths[seat] = {"player": seat, **{k: death[k] for k in ("day", "role", "cause") if k in death}}
            for entry in game.get("vote_history") or []:
                if not isinstance(entry, dict) or type(entry.get("day")) is not int:
                    continue
                day = entry["day"]
                ballot = self.ballots.setdefault(day, {"day": day, "votes": {}})
                if isinstance(entry.get("votes"), dict):
                    ballot["votes"].update({self._identity(voter): self.target(target)
                                            for voter, target in entry["votes"].items()
                                            if target is None or isinstance(target, (str, int))})
                if "eliminated" in entry and (entry["eliminated"] is None or isinstance(entry["eliminated"], (str, int))):
                    ballot["eliminated"] = self._identity(entry["eliminated"])
        if self.alive is not None:
            self.alive = [seat for seat in self.alive if seat not in self.deaths]

        observation = raw.get("observation")
        if isinstance(observation, str) and observation.strip():
            role = ROLE.search(observation)
            if role:
                self.role = role[1].lower().removeprefix("were")
            allies = ALLIES.search(observation) if self.role == "wolf" else None
            parsed_allies = {int(match[1]) for match in PLAYER.finditer(allies[1])} if allies else set()
            self.allies.update(parsed_allies)
            if self.role == "seer":
                self.investigations.update({int(seat): found_role.lower().removeprefix("were")
                                            for seat, found_role in INVESTIGATION.findall(observation)})
            for line in observation.splitlines():
                text = line.strip()
                if (text and text != "=== Werewolf ===" and not ROLE.fullmatch(text)
                        and not re.fullmatch(r"Day \d+ \| phase \w+ \| alive \d+/\d+", text)
                        and not (self.alive is not None and text.startswith("Living:"))
                        and not (parsed_allies and ALLIES.fullmatch(text))
                        and not (self.role == "seer" and INVESTIGATION.fullmatch(text))):
                    self.private_details[text] = None

        for message in state.new_messages:
            self.observe_message(message)

    def observe_message(self, message):
        if message.type == "terminate" or not isinstance(message.content, str) or not message.content.strip():
            return
        if message.recipients and self.me != message.sender and self.me not in message.recipients:
            return
        if message.index in self._seen_messages:
            return
        self._seen_messages.add(message.index)
        recipients = list(message.recipients)
        row = {"author": message.sender, "to": recipients, "text": message.content}
        for sent in self._unmatched_sends:
            if sent == row:
                self._unmatched_sends.remove(sent)
                return
        self.messages.append(row)

    def own_message_sent(self, message, recipients):
        if self.me is None or not isinstance(message, str) or not message.strip():
            return
        row = {"author": self.me, "to": list(recipients), "text": message}
        self.messages.append(row)
        self._unmatched_sends.append(row)

    def replay_messages(self, window):
        """Historical logs contain sliding windows without message indices."""
        window = [row for row in window if row["text"].strip()]
        previous = self._replay_window
        overlap = next((n for n in range(min(len(previous), len(window)), 0, -1)
                        if previous[-n:] == window[:n]), 0)
        for row in window[overlap:]:
            author = self.seat(row["from"])
            recipients = [self.seat(value) for value in row["to"]] if isinstance(row["to"], list) else []
            if author is not None and (not recipients or author == self.me or self.me in recipients):
                self.messages.append({"author": author, "to": recipients, "text": row["text"]})
        if window:
            self._replay_window = window

    def own_action(self, day, phase, action_id, *, source):
        action = {"day": day, "phase": phase, "action_id": action_id, "source": source}
        if action not in self.actions:
            self.actions.append(action)

    def features(self):
        histories = defaultdict(dict)
        for day, ballot in self.ballots.items():
            for author, target in ballot["votes"].items():
                if type(author) is int and type(target) is int and author in self.players and target in self.players:
                    histories[author][day] = target
        received = Counter(target for entries in histories.values() for target in entries.values())
        counts = Counter((row["author"], bool(row["to"])) for row in self.messages)
        players = {}
        for seat in sorted(self.players):
            history = histories[seat]
            targets = Counter(history.values())
            revealed_targets = Counter(self.deaths[target]["role"] for target in history.values()
                                       if target in self.deaths and isinstance(self.deaths[target].get("role"), str))
            players[seat] = {
                "distinct_targets": len(targets),
                "target_changes": sum(day - 1 in history and history[day - 1] != target for day, target in history.items()),
                "votes_received": received[seat],
                "votes_against_you": targets[self.me] if self.me is not None else None,
                "repeated_targets": {target: count for target, count in targets.items() if count > 1},
                "votes_by_now_revealed_target_role": dict(revealed_targets),
                "observed_public_messages": counts[seat, False],
                "observed_private_messages": counts[seat, True],
            }
        pairs = []
        for a, b in combinations(sorted(self.players), 2):
            left, right = histories[a], histories[b]
            jointly_voted = left.keys() & right.keys()
            shared_targets = set(left.values()) & set(right.values())
            reciprocal = b in left.values() and a in right.values()
            if jointly_voted or shared_targets or reciprocal:
                pairs.append({
                    "seats": [a, b],
                    "same_target_days": sum(left[day] == right[day] for day in jointly_voted),
                    "comparable_days": len(jointly_voted),
                    "shared_targets": sorted(shared_targets),
                    "reciprocal": reciprocal,
                })
        return {"players": players, "pairs": pairs}

    def context(self):
        private = {"role": self.role}
        if self.role == "wolf":
            private["allies"] = sorted(self.allies)
        elif self.role == "seer":
            private["investigations"] = self.investigations
        if self.private_details:
            private["additional_observation_lines"] = list(self.private_details)
        features = self.features()
        player_rows = features["players"]
        pair_rows = features["pairs"]
        return {
            "verified": {
                "alive": self.alive, "confirmed_deaths": list(self.deaths.values()),
                "ballots": [self.ballots[day] for day in sorted(self.ballots)],
                "own_actions": self.actions,
            },
            "private": private,
            "features": {
                "player_columns": ["seat", *next(iter(player_rows.values()), {})],
                "players": [[seat, *values.values()] for seat, values in player_rows.items()],
                "pair_columns": ["seats", "same_target_days", "comparable_days", "shared_targets", "reciprocal"],
                "pairs": [list(values.values()) for values in pair_rows],
            },
        }
