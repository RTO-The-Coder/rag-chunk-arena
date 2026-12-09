"""
run_all.py — build every strategy, one after another.
Each runs in its own process, so one failure or one changed setting does not
affect the others.
Run: python run_all.py   (or --dry for a quick test of every script)
"""

import subprocess
import sys
import time
from pathlib import Path

from strategies import STRATEGIES

ROOT = Path(__file__).resolve().parent


def main():
    outcomes = []
    for strategy in STRATEGIES:
        print(f"\n{'#' * 70}")
        print(f"# RUNNING STRATEGY: {strategy.name}")
        print(f"{'#' * 70}", flush=True)

        start = time.time()
        done = subprocess.run(
            [sys.executable, f"{strategy.module_name}.py", *sys.argv[1:]],
            cwd=ROOT,
            check=False,  # a failure is recorded below; the others still run
        )
        outcomes.append((strategy.name, done.returncode, time.time() - start))

    print("\n--- Summary ---")
    for name, code, seconds in outcomes:
        status = "ok" if code == 0 else f"FAILED (exit code {code})"
        print(f"{name:<16} {seconds / 60:7.1f} min  {status}")

    if any(code for _, code, _ in outcomes):
        sys.exit(1)


if __name__ == "__main__":
    main()
