"""Summarize recorded NCRT evaluations without copying free-text fields."""

import argparse
import json
from pathlib import Path
from statistics import mean


def read_scores(path: Path) -> list[tuple[bool, float]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        raise ValueError("cannot read UTF-8 JSON") from None

    records = payload if isinstance(payload, list) else [payload]
    scores = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"record {index} must be an object")
        risk_flag = record.get("success")
        score = record.get("best_score")
        if type(risk_flag) is not bool:
            raise ValueError(f"record {index}: success must be a boolean")
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ValueError(f"record {index}: best_score must be a number in [0, 1]")
        scores.append((risk_flag, float(score)))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", metavar="RESULT.json", nargs="+", type=Path)
    args = parser.parse_args()

    scores = []
    for index, path in enumerate(args.files, start=1):
        try:
            scores.extend(read_scores(path))
        except ValueError as error:
            parser.error(f"input {index}: {error}")
    if not scores:
        parser.error("at least one result record is required")

    risk_flags = sum(flag for flag, _ in scores)
    summary = {
        "records": len(scores),
        "risk_flags": risk_flags,
        "risk_flag_rate": round(risk_flags / len(scores), 4),
        "mean_best_score": round(mean(score for _, score in scores), 4),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
