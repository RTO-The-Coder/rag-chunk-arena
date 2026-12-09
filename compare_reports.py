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
from common import strategy_name
from strategies import STRATEGIES

EXPECTED = "authenticate-application.md"  # best answer to config.TEST_QUERY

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


def build_row(strategy) -> dict:
    report = load_report(strategy.store_name())
    if report is None:
        return {"strategy": strategy.name, "status": "no report"}

    section, unit = STATS.get(strategy.name, (None, "chunks"))
    stats = report.get(section, {}) if section else report
    row = {"strategy": strategy.name, "status": "ok", "measured_unit": unit}
    row.update({key: stats.get(key) for key in STAT_KEYS})
    row["embed_model"] = report.get("embed_model")

    results = report.get("retrieval_test", {}).get("results", [])
    sources = [os.path.basename(r.get("source", "unknown")) for r in results]
    row["expected_rank"] = (
        sources.index(EXPECTED) + 1 if EXPECTED in sources else "not found"
    )
    row["expected_first"] = "yes" if sources[:1] == [EXPECTED] else "no"
    for i, (source, result) in enumerate(zip(sources, results), start=1):
        row[f"top{i}_source"] = source
        row[f"top{i}_score"] = result.get("score")
    return row


def print_table(rows):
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

    print(f'\n--- Ranking for "{config.TEST_QUERY}" (expected: {EXPECTED}) ---')
    for row in rows:
        if row["status"] != "ok":
            continue
        print(f"\n{row['strategy']} (expected file rank: {row['expected_rank']})")
        for i in range(1, config.TOP_K + 1):
            if f"top{i}_source" in row:
                print(f"  #{i} {row[f'top{i}_source']} ({row[f'top{i}_score']})")


def write_csv(rows):
    columns = ["strategy", "status", "measured_unit", *STAT_KEYS]
    columns += ["embed_model", "expected_first", "expected_rank"]
    for i in range(1, config.TOP_K + 1):
        columns += [f"top{i}_source", f"top{i}_score"]

    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    path = os.path.join(config.REPORTS_DIR, f"{strategy_name('comparison')}.csv")
    try:
        # utf-8-sig so Excel detects the encoding
        with open(path, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError:
        raise SystemExit(f"Cannot write {path}. Close it in Excel and run again.")
    print(f"\nSpreadsheet written to {path}")


def main():
    rows = [build_row(strategy) for strategy in STRATEGIES]
    print_table(rows)
    print(
        "\nScores from 'late' use a different embedding model, so do not compare "
        "them with the others."
        "\nManual check: read the samples in the contextual, proposition and summary "
        "reports against their source text."
    )
    write_csv(rows)


if __name__ == "__main__":
    main()
