"""
Downloads the Azure Service Bus docs used by this project into
data/service-bus-messaging, using a shallow sparse clone of the public
MicrosoftDocs/azure-docs repo. Only the .md files of that one folder are
fetched (no images or other assets).

The docs are always fetched at their latest version, so results can differ
from earlier runs when Microsoft updates the articles.

Run from the project root:  python scripts/fetch_docs.py
Requires git on your PATH. Safe to re-run: it skips if the docs already exist.
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_URL = "https://github.com/MicrosoftDocs/azure-docs.git"
SUBFOLDER = "articles/service-bus-messaging"
TARGET = Path(__file__).resolve().parent.parent / "data" / "service-bus-messaging"


def run(args, cwd=None):
    subprocess.run(args, cwd=cwd, check=True)


def main():
    if TARGET.exists() and any(TARGET.glob("**/*.md")):
        print(f"Docs already present at {TARGET}, nothing to do.")
        return

    if shutil.which("git") is None:
        sys.exit("git was not found on PATH; install git and try again.")

    # ignore_cleanup_errors: on Windows, git leaves read-only files that can block deletion
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        clone = Path(tmp) / "azure-docs"
        print(f"Cloning the .md files of {SUBFOLDER} from {REPO_URL} (shallow, sparse) ...")
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO_URL, str(clone)])
        # non-cone pattern: check out only markdown files, so image blobs are never downloaded
        run(["git", "sparse-checkout", "set", "--no-cone", f"/{SUBFOLDER}/**/*.md"], cwd=clone)

        source = clone / SUBFOLDER
        for md in source.rglob("*.md"):
            dest = TARGET / md.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(md, dest)

    count = len(list(TARGET.glob("**/*.md")))
    print(f"Done: {count} markdown files in {TARGET}")


if __name__ == "__main__":
    main()
