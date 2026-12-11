"""Export a self-contained replay of the frozen SI 671 test results."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path


FINAL = Path("results/final")
FEATURES = Path("data/processed/features")
PRIMARY = Path("data/processed/final_experiment/primary")
SPLITS = ("train", "validation", "test")
SCORE = "GBDT_SFT"
KEY = ("user_id", "time_ms")
PICKS = ("full_dynamic_video_id", "full_historical_video_id")
FEEDBACK = ("recent_feedback_n", "recent_long_rate", "prior_topic_feedback")
CASE_INPUTS = (FINAL / "paired_examples.csv", FINAL / "primary_test_policies.csv",
               FINAL / "protocol_lock.json")
REPLAY_INPUTS = tuple(FEATURES / f"{split}.parquet" for split in SPLITS) + tuple(
    PRIMARY / f"{name}.parquet" for name in ("test", "test_scores", "test_picks")
)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def grouped(rows, columns):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[column] for column in columns)].append(row)
    return groups


def number(value):
    value = float(value) if value not in (None, "") else math.nan
    return value if math.isfinite(value) else None


def tags(value):
    return sorted({int(tag) for tag in (value or "").split(",") if tag.strip() and int(tag) >= 0})


def decision(rows, picks, order, history=None, current_topic=None):
    available = sorted(rows, key=lambda row: (-float(row[SCORE]), int(row["video_id"])))
    candidates = [{
        "id": int(row["video_id"]), "direction": row["direction"], "score": float(row[SCORE]),
        "longWatch": int(row["long_view"]), "tags": tags(row["tag"]),
        "durationMs": number(row["static_duration_ms"]),
    } for row in available]
    dynamic, historical = map(int, picks)
    # Verify display data against the same score, direction order and tie rule as final_experiment.py.
    directions = {candidate["direction"] for candidate in candidates}
    if len(directions) < 2 or not directions.issubset(order):
        raise ValueError("A replay group must contain at least two known directions.")
    preferred = next(direction for direction in order if direction in directions)
    expected_historical = next(item["id"] for item in candidates if item["direction"] == preferred)
    if (dynamic, historical) != (candidates[0]["id"], expected_historical):
        raise ValueError("Saved picks disagree with the saved candidate scores or direction order.")
    first = available[0]
    return {
        "timeMs": int(first["time_ms"]), "candidates": candidates, "dynamicId": dynamic,
        "historicalId": historical, "history": history, "currentTopic": current_topic,
        "feedbackCount": int(first["recent_feedback_n"]),
        "recentLongRate": number(first["recent_long_rate"]),
        "priorFeedback": first["prior_topic_feedback"],
    }


def published_cases(root, order):
    rows = csv_rows(root / CASE_INPUTS[0])
    sessions = []
    for (user, instant), group in grouped(rows, KEY).items():
        picks = [next(row["video_id"] for row in group if row[flag] == "True")
                 for flag in ("dynamic_pick", "historical_pick")]
        sessions.append({"userId": int(user), "anchorMs": int(instant), "startMs": None,
                         "decisions": [decision(group, picks, order)]})
    if not sessions:
        raise ValueError("The published case file is empty.")
    return sessions


def history_before(groups, instant, window):
    history = []
    for time_ms in sorted(time for time in groups if time < instant)[-window:]:
        rows = groups[time_ms]
        votes = Counter(tag for row in rows for tag in tags(row["tag"]))
        topic = min(votes, key=lambda tag: (-votes[tag], tag)) if votes else None
        known = [row for row in rows if row["long_view"] in (0, 1)]
        settled = (len(known) == len(rows) and all(row["play_time_ms"] >= 0 for row in known)
                   and time_ms + sum(row["play_time_ms"] for row in known) <= instant)
        history.append({"timeMs": time_ms, "topic": topic, "videos": len(rows),
                        "observedLong": sum(row["long_view"] for row in known),
                        "observedFeedback": len(known), "used": settled})
    if history:
        # The primary protocol excludes the immediately preceding group from feedback features.
        history[-1]["used"] = False
    return history


def full_replays(root, cases, order, window):
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise ValueError("Full replay uses PyArrow. Install the project's requirements first.") from exc

    users = sorted({case["userId"] for case in cases})
    user_filter = ("user_id", "in", users)
    session_columns = ("user_id", "time_ms", "session_start_ms")
    anchors = parquet.read_table(root / FEATURES / "test.parquet", columns=list(session_columns),
                                 filters=[user_filter, ("tab", "=", 1),
                                          ("time_ms", "in", [case["anchorMs"] for case in cases])])
    starts = {(row["user_id"], row["time_ms"]): row["session_start_ms"]
              for row in anchors.to_pylist()}
    session_keys = dict.fromkeys((case["userId"], starts.get((case["userId"], case["anchorMs"])))
                                for case in cases)
    if any(start is None or start < 0 for _, start in session_keys):
        raise ValueError("The published cases do not match the processed test sessions.")

    columns = [*session_columns, "current_topic", "tag", "long_view", "play_time_ms"]
    sessions = {key: defaultdict(list) for key in session_keys}
    for split in SPLITS:
        rows = parquet.read_table(root / FEATURES / f"{split}.parquet", columns=columns,
                                  filters=[user_filter, ("tab", "=", 1),
                                           ("session_start_ms", "in", [start for _, start in sessions])])
        for row in rows.to_pylist():
            key = row["user_id"], row["session_start_ms"]
            if key in sessions:
                sessions[key][row["time_ms"]].append(row)
    keys = {(session[0], instant): session for session, times in sessions.items() for instant in times}

    picks_table = parquet.read_table(root / PRIMARY / "test_picks.parquet", columns=[*KEY, *PICKS],
                                     filters=[user_filter])
    saved_picks = {(row["user_id"], row["time_ms"]): row for row in picks_table.to_pylist()
                   if (row["user_id"], row["time_ms"]) in keys}
    if any((case["userId"], case["anchorMs"]) not in saved_picks for case in cases):
        raise ValueError("At least one published example is missing from the saved test picks.")

    filters = [user_filter, ("time_ms", "in", sorted({t for _, t in saved_picks}))]
    lookup_columns = [*KEY, "video_id"]
    detail = parquet.read_table(root / PRIMARY / "test.parquet",
                                columns=[*lookup_columns, "tag", *FEEDBACK], filters=filters)
    detail_by_video = {(row["user_id"], row["time_ms"], row["video_id"]): row
                       for row in detail.to_pylist()}
    scores = parquet.read_table(root / PRIMARY / "test_scores.parquet", filters=filters,
                                columns=[*lookup_columns, "direction", "static_duration_ms",
                                         "long_view", SCORE, "eligible_multidirection"])
    candidates = grouped((row | detail_by_video[(row["user_id"], row["time_ms"], row["video_id"])]
                          for row in scores.to_pylist() if row["eligible_multidirection"] and
                          (row["user_id"], row["time_ms"]) in saved_picks), KEY)

    choices = defaultdict(list)
    for key, row in sorted(saved_picks.items()):
        _, instant = key
        session = keys[key]
        groups = sessions[session]
        history = history_before(groups, instant, window)
        current_topic = groups[instant][0]["current_topic"]
        result = decision(candidates[key], [row[field] for field in PICKS], order, history,
                          current_topic if current_topic >= 0 else None)
        if result["feedbackCount"] != sum(group["observedFeedback"] for group in history if group["used"]):
            raise ValueError(f"Session history disagrees with the model inputs for group {key}.")
        choices[session].append(result)
    return [{"userId": user, "startMs": start,
             "anchorMs": next(case["anchorMs"] for case in cases
                              if (user, start) == (case["userId"], starts.get((user, case["anchorMs"])))),
             "decisions": choices[user, start]} for user, start in sessions]


def build(root, mode):
    missing = [str(path) for path in CASE_INPUTS if not (root / path).is_file()]
    if missing:
        raise ValueError(f"Project result files missing: {', '.join(missing)}")
    primary = json.loads((root / CASE_INPUTS[2]).read_text(encoding="utf-8"))["protocols"]["primary"]
    order = primary["rank"]
    metrics = next(row for row in csv_rows(root / CASE_INPUTS[1])
                   if (row["slice"], row["policy"], row["baseline"]) ==
                   ("all", "full_dynamic", "full_historical"))
    cases = published_cases(root, order)
    missing = [str(path) for path in REPLAY_INPUTS if not (root / path).is_file()]
    if mode == "full" and missing:
        raise ValueError(f"Full replay inputs missing: {', '.join(missing)}")
    full = mode == "full" or (mode == "auto" and not missing)
    return {
        "mode": "full" if full else "cases", "directionOrder": order,
        "directionRates": primary["rates"],
        "sessions": full_replays(root, cases, order, window=5) if full else cases,
        "metrics": {key: float(metrics[key]) for key in (
            "selected_rate", "baseline_rate", "gain", "low", "high", "groups", "users", "coverage")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Root of the SI 671 project (defaults to the parent of dashboard/).")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("replay.html"))
    parser.add_argument("--mode", choices=("auto", "cases", "full"), default="auto")
    args = parser.parse_args()
    try:
        payload = build(args.project, args.mode)
        template = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
        safe_json = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        args.output.write_text(template.replace("__REPLAY_DATA__", safe_json, 1), encoding="utf-8")
    except (OSError, ValueError, KeyError, StopIteration) as exc:
        parser.exit(1, f"Dashboard export failed: {exc}\n")
    print(f"Exported {payload['mode']} replay to {args.output.resolve()}")


if __name__ == "__main__":
    main()
