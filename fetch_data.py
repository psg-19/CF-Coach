import argparse
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://codeforces.com/api"


def call_api(method, **params):
    url = f"{API}/{method}"

    for attempt in range(1, 4):
        response = requests.get(url, params=params, timeout=60)

        if response.status_code == 200:
            payload = response.json()
            if payload["status"] == "OK":
                return payload["result"]
            raise RuntimeError(f"{method} failed: {payload.get('comment')}")

        print(f"  attempt {attempt}: HTTP {response.status_code}, retrying...")
        time.sleep(2 * attempt)

    raise RuntimeError(f"{method} failed after 3 attempts")


def contest_division(name):
    lowered = name.lower()

    for label in [
        "div. 1 + div. 2",
        "div. 1",
        "div. 2",
        "div. 3",
        "div. 4"
    ]:
        if label in lowered:
            return label

    if "educational" in lowered:
        return "educational"

    if "global" in lowered:
        return "global"

    return "other"


def index_to_number(index):
    first_letter = index[0].upper()

    if not first_letter.isalpha():
        return None

    return ord(first_letter) - ord("A") + 1


def fetch_problems():
    print("Fetching problemset...")
    result = call_api("problemset.problems")
    problems = result["problems"]
    statistics = result["problemStatistics"]

    solved_lookup = {
        (s["contestId"], s["index"]): s["solvedCount"]
        for s in statistics
    }

    print("Fetching contest list...")
    contests = call_api("contest.list")
    contest_lookup = {c["id"]: c for c in contests}

    rows = []

    for problem in problems:
        contest_id = problem.get("contestId")

        if contest_id is None:
            continue

        contest = contest_lookup.get(contest_id, {})
        start_seconds = contest.get("startTimeSeconds")

        rows.append(
            {
                "contest_id": contest_id,
                "index": problem["index"],
                "index_num": index_to_number(problem["index"]),
                "name": problem["name"],
                "rating": problem.get("rating"),
                "points": problem.get("points"),
                "tags": "|".join(problem.get("tags", [])),
                "n_tags": len(problem.get("tags", [])),
                "solved_count": solved_lookup.get(
                    (contest_id, problem["index"])
                ),
                "contest_name": contest.get("name", ""),
                "division": contest_division(contest.get("name", "")),
                "year": (
                    time.gmtime(start_seconds).tm_year
                    if start_seconds
                    else None
                ),
            }
        )

    return pd.DataFrame(rows)

