"""
chunking_sentence_window.py — Sentence-window retrieval: embed single sentences
for precise matching, but return each hit with the sentences around it.

Splitting (regex, no embeddings): frontmatter is stripped; a fenced code block is
a unit, a markdown table is a unit, a heading is a unit (code/tables over
MAX_UNIT_TOKENS are split by lines); prose is split at sentence ends (. ! ? followed
by a capital/quote/bracket) and at list items. Fragments shorter than
MIN_SENTENCE_CHARS and link-only lines are dropped. Windows are trimmed to
MAX_WINDOW_TOKENS from the far ends (the matched sentence is always kept).

Persists sentences in chroma_db/sentence_window and writes
reports/sentence_window.json.
Exports search(store, query, k) for the runners and the UI.
Run: python chunking_sentence_window.py   (or --dry)
"""

import re
import time

from langchain_core.documents import Document

import config
from common import (
    add_chunks,
    load_docs,
    open_store,
    run_retrieval_tests,
    stats,
    strategy_name,
    token_len,
    write_report,
)

WINDOW_SIZE = config.SENTENCE_WINDOW_SIZE
MIN_SENTENCE_CHARS = 25
MAX_UNIT_TOKENS = 150  # code blocks / tables bigger than this are split by lines
MAX_WINDOW_TOKENS = 400  # windows are trimmed from the far ends to fit
OVERFETCH = 5  # fetch k * OVERFETCH sentences so de-duplication still leaves k windows

CODE_FENCE = re.compile(r"(```.*?```)", re.DOTALL)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[`*])")
LIST_ITEM = re.compile(r"\n(?=\s*(?:[-*+]|\d+\.)\s)")
LINK_ONLY = re.compile(r"^[-*+\d.\s]*\[[^\]]*\]\([^)]*\)[\s.]*$")  # "- [text](url)"


def split_prose(block: str) -> list[str]:
    """Split one blank-line-separated block into sentences."""
    lines = block.split("\n")
    if all(line.lstrip().startswith("|") for line in lines if line.strip()):
        return [block]  # table: keep whole
    units, prose = [], []

    def flush():
        if prose:
            text = "\n".join(prose)
            for item in LIST_ITEM.split(text):
                units.extend(SENTENCE_END.split(item))
            prose.clear()

    for line in lines:
        if line.lstrip().startswith("#"):  # heading is its own unit
            flush()
            units.append(line)
        else:
            prose.append(line)
    flush()
    return units


def split_oversized(unit: str) -> list[str]:
    """Split a big multi-line unit (code block / table) into pieces <= MAX_UNIT_TOKENS."""
    if token_len(unit) <= MAX_UNIT_TOKENS or "\n" not in unit:
        return [unit]
    pieces, current = [], []
    for line in unit.split("\n"):
        if current and token_len("\n".join(current + [line])) > MAX_UNIT_TOKENS:
            pieces.append("\n".join(current))
            current = []
        current.append(line)
    if current:
        pieces.append("\n".join(current))
    return pieces


def split_sentences(text: str) -> list[str]:
    units = []
    for i, part in enumerate(CODE_FENCE.split(text)):
        if i % 2 == 1:  # fenced code block
            units.append(part)
            continue
        for block in re.split(r"\n\s*\n", part):
            if block.strip():
                units.extend(split_prose(block))
    result = []
    for u in units:
        keep_lines = u.startswith("```") or u.lstrip().startswith("|")
        u = u.strip() if keep_lines else " ".join(u.split())
        if len(u) < MIN_SENTENCE_CHARS or LINK_ONLY.match(u):
            continue
        result.extend(split_oversized(u) if keep_lines else [u])
    return result


def build_sentence_docs(documents) -> list[Document]:
    out = []
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        sentences = split_sentences(doc.page_content)
        lens = [token_len(s) for s in sentences]
        for i, sentence in enumerate(sentences):
            start = max(0, i - WINDOW_SIZE)
            end = min(len(sentences) - 1, i + WINDOW_SIZE)
            total = sum(lens[start : end + 1])
            while total > MAX_WINDOW_TOKENS and (start < i or end > i):
                if i - start >= end - i:  # trim the longer side first
                    total -= lens[start]
                    start += 1
                else:
                    total -= lens[end]
                    end -= 1
            out.append(
                Document(
                    page_content=sentence,
                    metadata={
                        "source": source,
                        "sentence_index": i,
                        "window_start": start,
                        "window_end": end,
                        "window": "\n".join(sentences[start : end + 1]),
                    },
                )
            )
    return out


def search(store, query: str, k: int = config.TOP_K) -> list[dict]:
    """Similarity-search sentences, return up to k de-duplicated windows.

    Each result: rank, source, score, sentence (matched), window (full text).
    A hit is skipped if its window overlaps an already-kept window of the same source.
    """
    found = store.similarity_search_with_relevance_scores(query, k=k * OVERFETCH)
    kept, ranges = [], {}
    for doc, score in found:
        m = doc.metadata
        span = (m["window_start"], m["window_end"])
        taken = ranges.setdefault(m["source"], [])
        if any(span[0] <= b and a <= span[1] for a, b in taken):
            continue
        taken.append(span)
        kept.append(
            {
                "rank": len(kept) + 1,
                "source": m["source"],
                "score": round(score, 4),
                "sentence": doc.page_content,
                "window": m["window"],
            }
        )
        if len(kept) == k:
            break
    return kept


def main():
    print("=== SENTENCE-WINDOW CHUNKING ===")
    start = time.time()
    strategy = strategy_name("sentence_window")

    documents = load_docs(strip=True)
    sentence_docs = build_sentence_docs(documents)
    s = stats(sentence_docs, "sentences")
    window_tokens = [token_len(d.metadata["window"]) for d in sentence_docs]
    avg_window = (
        round(sum(window_tokens) / len(window_tokens), 1) if window_tokens else 0
    )
    print(f"window size: +/-{WINDOW_SIZE} sentences, avg window tokens: {avg_window}")

    store = open_store(strategy, fresh=True)
    print("\nEmbedding sentences ...", flush=True)
    add_chunks(store, sentence_docs, batch_size=50)


    def show(r):
        print(f"Rank {r['rank']} {r['source']} (score {r['score']})")
        print("  matched: " + r["sentence"][:150].replace("\n", " "))
        print("  window:  " + r["window"][:200].replace("\n", " "))

    found = run_retrieval_tests(lambda q: search(store, q, k=config.TOP_K), show)
    result_tokens = [
        token_len(r["window"]) for test in found for r in test["results"]
    ]
    avg_returned = (
        round(sum(result_tokens) / len(result_tokens), 1) if result_tokens else 0
    )
    tests = [
        {
            **test,
            "results": [{**r, "preview": r["window"][:200]} for r in test["results"]],
        }
        for test in found
    ]
    print(f"avg tokens of returned windows: {avg_returned}")

    elapsed = round(time.time() - start, 1)
    print(f"Elapsed: {elapsed}s")

    write_report(
        strategy,
        {
            "strategy": strategy,
            "sentence_count": s["chunk_count"],
            "window_size": WINDOW_SIZE,
            "sentence_stats": s,
            "avg_window_tokens": avg_window,
            "avg_returned_window_tokens": avg_returned,
            "elapsed_seconds": elapsed,
            "retrieval_tests": tests,
        },
    )
    print("\nDONE.")


if __name__ == "__main__":
    main()
