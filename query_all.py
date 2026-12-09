"""
query_all.py — run the test query against every built strategy, without re-chunking.
Writes reports/<strategy>_query.json.
Run: python query_all.py   (or --dry to query the dry-run stores)
"""

import os

import config
from common import write_report
from strategies import STRATEGIES


def main():
    print(f'Query: "{config.TEST_QUERY}"')
    for strategy in STRATEGIES:
        name = strategy.store_name()
        print(f"\n=== {name} ===", flush=True)
        try:
            outcome = strategy.search(config.TEST_QUERY)
        except Exception as error:  # one broken store should not stop the rest
            print(f"  ERROR: {type(error).__name__}: {error}", flush=True)
            continue

        if not outcome["built"]:
            print(f"  not built. Build it with: {strategy.command}")
            continue
        if not outcome["results"]:
            print("  no results (is the store empty? rebuild it)")

        for r in outcome["results"]:
            print(
                f"  #{r['rank']} {os.path.basename(r['source'])} "
                f"(score={r['score']}, {r['tokens']} tokens)",
                flush=True,
            )

        data = {
            "strategy": name,
            "query": config.TEST_QUERY,
            "results": outcome["results"],
        }
        if strategy.name == "late":
            data["embed_model"] = config.LATE_MODEL
        write_report(f"{name}_query", data)


if __name__ == "__main__":
    main()
