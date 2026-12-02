"""
chunking_fixed.py — Fixed-size baseline: cut every N tokens, with overlap,
ignoring sentence and paragraph boundaries.
Indexes into chroma_db/fixed and writes reports/fixed.json.
Run: python chunking_fixed.py   (add --dry for a 10-doc test run)
"""

from langchain_text_splitters import TokenTextSplitter

import config
from common import (
    add_chunks,
    chunk_stats,
    load_docs,
    open_store,
    retrieval_test,
    stats,
    strategy_name,
    write_report,
)

SENTENCE_ENDINGS = (".", "?", "!", ":")


def ends_clearly(text: str) -> bool:
    """True if the chunk ends with sentence punctuation or a newline."""
    return text.endswith("\n") or text.rstrip().endswith(SENTENCE_ENDINGS)


def mid_sentence_pct(chunks) -> float:
    if not chunks:
        return 0.0
    bad = sum(1 for c in chunks if not ends_clearly(c.page_content))
    return round(100 * bad / len(chunks), 1)


def sample_boundaries(chunks, n: int = 3) -> list:
    """Pick n evenly spaced chunk pairs from the same document and show the seam."""
    pairs = [
        i
        for i in range(len(chunks) - 1)
        if chunks[i].metadata.get("source") == chunks[i + 1].metadata.get("source")
    ]
    if not pairs:
        return []
    step = max(1, len(pairs) // n)
    samples = []
    for i in pairs[::step][:n]:
        samples.append(
            {
                "source": chunks[i].metadata.get("source", "unknown"),
                "chunk_end": chunks[i].page_content[-80:],
                "next_chunk_start": chunks[i + 1].page_content[:80],
            }
        )
    return samples


def main():
    print("=== FIXED-SIZE SPLITTING ===")
    strategy = strategy_name("fixed")

    documents = load_docs(strip=True)
    splitter = TokenTextSplitter(
        encoding_name="cl100k_base",
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.FIXED_CHUNK_OVERLAP,
    )

    print("\nSplitting ...")
    chunks = splitter.split_documents(documents)
    s = stats(chunks, "Fixed-size")

    pct_mid = mid_sentence_pct(chunks)
    print(f"% chunks ending mid-sentence: {pct_mid}%", flush=True)

    samples = sample_boundaries(chunks)
    for smp in samples:
        print(f"\n[{smp['source']}]")
        print(f"  ...{smp['chunk_end']!r}")
        print(f"  |  {smp['next_chunk_start']!r}...")

    print("\nEmbedding and storing chunks ...")
    store = open_store(strategy, fresh=True)
    add_chunks(store, chunks)

    results = retrieval_test(store)
    for r in results:
        print(f"  #{r['rank']} {r['source']} (score={r['score']})")

    write_report(
        strategy,
        {
            "strategy": strategy,
            **s,
            "chunk_overlap": config.FIXED_CHUNK_OVERLAP,
            "pct_mid_sentence": pct_mid,
            "sample_boundaries": samples,
            "retrieval_test": {"query": config.TEST_QUERY, "results": results},
        },
    )
    print("\nDONE.")


if __name__ == "__main__":
    main()
