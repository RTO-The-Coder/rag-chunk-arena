"""
compare_reports.py — put every strategy's report side by side.
Prints a table and writes reports/comparison.csv (opens in Excel).
Reads only the report files, so LM Studio is not needed.
Run: python compare_reports.py   (or --dry for the dry-run reports)
"""

import csv
import json
import os

import config
from common import load_test_questions, strategy_name
from strategies import STRATEGIES

# Where each report keeps its chunk stats (None = top level) and what they measure.
STATS = {
    "semantic": ("after_fix", "chunks"),
    "sentence_window": ("sentence_stats", "sentences (searched)"),
    "hierarchical": ("parent_stats", "parents (returned)"),
    "contextual": (None, "context + chunk"),
    "proposition": (None, "propositions"),
    "summary": (None, "original chunks"),
}
STAT_KEYS = [
    "chunk_count",
    "avg_tokens",
    "min_tokens",
    "max_tokens",
    "pct_200_399",
    "empty_chunk_count",
]


def load_report(name: str):
    path = os.path.join(config.REPORTS_DIR, f"{name}.json")
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def expected_rank(results: list, expected: str):
    """Rank (1-based) of the expected file in a result list, or "not found"."""
    sources = [os.path.basename(r.get("source", "unknown")) for r in results]
    return sources.index(expected) + 1 if expected in sources else "not found"


def question_ranks(strategy, questions: list) -> dict:
    """Rank columns q1_rank.. and first_count, read from query_all.py's results."""
    report = load_report(f"{strategy.store_name()}_query")
    by_question = {
        q.get("question"): q.get("results", [])
        for q in (report or {}).get("queries", [])
    }
    columns, first = {}, 0
    for i, entry in enumerate(questions, start=1):
        results = by_question.get(entry["question"])
        rank = (
            "no result"
            if results is None
            else expected_rank(results, entry["expected_source"])
        )
        columns[f"q{i}_rank"] = rank
        first += rank == 1
    columns["first_count"] = (
        "no result" if not by_question else f"{first}/{len(questions)}"
    )
    return columns


def build_row(strategy, questions: list) -> dict:
    report = load_report(strategy.store_name())
    if report is None:
        return {
            "strategy": strategy.name,
            "status": "no report",
            **question_ranks(strategy, questions),
        }

    section, unit = STATS.get(strategy.name, (None, "chunks"))
    stats = report.get(section, {}) if section else report
    row = {"strategy": strategy.name, "status": "ok", "measured_unit": unit}
    row.update({key: stats.get(key) for key in STAT_KEYS})
    row["embed_model"] = report.get("embed_model")

    # Build reports hold the first test question only (the one every build ran first).
    tests = report.get("retrieval_tests") or []
    legacy = report.get("retrieval_test")  # reports built before test_questions.json
    if not tests and legacy and legacy.get("query") == questions[0]["question"]:
        tests = [{**questions[0], "results": legacy.get("results", [])}]
    results = tests[0].get("results", []) if tests else []
    sources = [os.path.basename(r.get("source", "unknown")) for r in results]
    expected = tests[0].get("expected_source") if tests else None
    row["expected_rank"] = expected_rank(results, expected) if tests else "no result"
    row["expected_first"] = (
        "yes" if sources[:1] == [expected] else "no" if tests else "no result"
    )
    for i, (source, result) in enumerate(zip(sources, results), start=1):
        row[f"top{i}_source"] = source
        row[f"top{i}_score"] = result.get("score")
    row.update(question_ranks(strategy, questions))
    return row


def print_table(rows, questions):
    print(
        f"{'strategy':<16}{'count':>7}{'avg':>8}{'min':>6}{'max':>6}"
        f"{'%200-399':>10}{'empty':>7}  measured unit"
    )
    for row in rows:
        if row["status"] != "ok":
            print(f"{row['strategy']:<16}{row['status']}")
            continue
        v = [str(row.get(key, "-")) for key in STAT_KEYS]
        print(
            f"{row['strategy']:<16}{v[0]:>7}{v[1]:>8}{v[2]:>6}{v[3]:>6}"
            f"{v[4]:>10}{v[5]:>7}  {row['measured_unit']}"
        )

    print("\n--- Rank of the expected file for each test question (1 = best) ---")
    for i, entry in enumerate(questions, start=1):
        print(f"  q{i}: {entry['question']}  [{entry['expected_source']}]")
    header = "".join(f"{'q' + str(i):>10}" for i in range(1, len(questions) + 1))
    print(f"\n{'strategy':<16}{header}{'first':>10}")
    for row in rows:
        ranks = "".join(
            f"{row.get(f'q{i}_rank', '-')!s:>10}" for i in range(1, len(questions) + 1)
        )
        print(f"{row['strategy']:<16}{ranks}{row.get('first_count', '-')!s:>10}")
    print("(no result = run query_all.py first; the build report alone has q1 only)")


def write_csv(rows, questions):
    columns = ["strategy", "status", "measured_unit", *STAT_KEYS]
    columns += ["embed_model", "expected_first", "expected_rank"]
    columns += [f"q{i}_rank" for i in range(1, len(questions) + 1)]
    columns += ["first_count"]
    for i in range(1, config.TOP_K + 1):
        columns += [f"top{i}_source", f"top{i}_score"]

    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    path = os.path.join(config.REPORTS_DIR, f"{strategy_name('comparison')}.csv")
    try:
        # utf-8-sig so Excel detects the encoding
        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError:
        raise SystemExit(f"Cannot write {path}. Close it in Excel and run again.")
    print(f"\nSpreadsheet written to {path}")


def main():
    questions = load_test_questions()
    rows = [build_row(strategy, questions) for strategy in STRATEGIES]
    print_table(rows, questions)
    print(
        "\nScores from 'late' use a different embedding model, so do not compare "
        "them with the others."
        "\nManual check: read the samples in the contextual, proposition and summary "
        "reports against their source text."
    )
    write_csv(rows, questions)


if __name__ == "__main__":
    main()
