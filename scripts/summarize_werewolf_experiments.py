"""Summarize local Werewolf JSONL without printing observations or model text."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / ".werewolf-experiments"


def summarize(paths):
    groups = defaultdict(list)
    for path in paths:
        requests = []
        outputs = []
        last = None
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    print(f"{path.name}:{number}: skipped invalid JSON", file=sys.stderr)
                    continue
                if isinstance(record, dict) and record.get("schema_version") == 1:
                    last = record
                    if record.get("event") == "inference_request":
                        requests.append(record)
                    elif record.get("event") == "decision_output":
                        outputs.append(record)
        if last is None:
            continue
        finished = last.get("event") == "match_end"
        group = (last["agent_version"], last.get("model"), last.get("role"))
        groups[group].append({
            "match_id": last["match_id"],
            "outcome": (last.get("outcome") or "unknown") if finished else "incomplete",
            "duration_seconds": last.get("duration_seconds") if finished else None,
            "requests": len(requests),
            "retries": sum(r["retry"] for r in requests),
            "fallbacks": sum(output["fallback"] for output in outputs),
            "requests_with_total_tokens": sum(r["total_tokens"] is not None for r in requests),
            "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in requests),
            "completion_tokens": sum(r["completion_tokens"] or 0 for r in requests),
            "total_tokens": sum(r["total_tokens"] or 0 for r in requests),
            "average_latency_ms": round(sum(r["latency_ms"] for r in requests) / len(requests), 3) if requests else None,
            "api_errors": dict(Counter(r["api_error"] for r in requests if r["api_error"])),
        })
    return [
        {
            "agent_version": version, "model": model, "role": role,
            "outcomes": dict(Counter(run["outcome"] for run in runs)),
            "requests": sum(run["requests"] for run in runs),
            "requests_with_total_tokens": sum(run["requests_with_total_tokens"] for run in runs),
            "total_tokens": sum(run["total_tokens"] for run in runs),
            "matches": runs,
        }
        for (version, model, role), runs in sorted(groups.items(), key=lambda entry: str(entry[0]))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_DIRECTORY, help="JSONL file or directory")
    args = parser.parse_args()
    paths = [args.path] if args.path.is_file() else sorted(args.path.glob("*.jsonl"))
    print(json.dumps(summarize(paths), indent=2))


if __name__ == "__main__":
    main()
