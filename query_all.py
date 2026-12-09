"""
query_all.py — run every test question against every built strategy, without re-chunking.
Questions come from test_questions.json. Writes reports/<strategy>_query.json:
"queries" holds one entry per question; "query" and "results" repeat the first one.
Run: python query_all.py   (or --dry to query the dry-run stores)
"""

import os

import config
from common import load_test_questions, write_report
from strategies import STRATEGIES


def main():
    questions = load_test_questions()
    print(f"{len(questions)} test questions from {config.TEST_QUESTIONS_FILE}")
    for strategy in STRATEGIES:
        name = strategy.store_name()
        print(f"\n=== {name} ===", flush=True)
        queries = []
        try:
            for entry in questions:
                print(f'\nQuery: "{entry["question"]}"', flush=True)
                outcome = strategy.search(entry["question"])
                if not outcome["built"]:
                    print(f"  not built. Build it with: {strategy.command}")
                    break
                if not outcome["results"]:
                    print("  no results (is the store empty? rebuild it)")
                for r in outcome["results"]:
                    print(
                        f"  #{r['rank']} {os.path.basename(r['source'])} "
                        f"(score={r['score']}, {r['tokens']} tokens)",
                        flush=True,
                    )
                queries.append({**entry, "results": outcome["results"]})
        except Exception as error:  # one broken store should not stop the rest
            print(f"  ERROR: {type(error).__name__}: {error}", flush=True)
            continue

        if not queries:
            continue
        data = {
            "strategy": name,
            "query": queries[0]["question"],
            "results": queries[0]["results"],
            "queries": queries,
        }
        if strategy.name == "late":
            data["embed_model"] = config.LATE_MODEL
        write_report(f"{name}_query", data)


if __name__ == "__main__":
    main()
