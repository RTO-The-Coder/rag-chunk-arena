"""
chunking_recursive.py — Recursive splitting, with the frontmatter bug and fix.
Indexes the fixed chunks into chroma_db/recursive and writes reports/recursive.json.
Run: python chunking_recursive.py
"""

import config
from common import (
    add_chunks,
    get_recursive_splitter,
    load_docs,
    open_store,
    retrieval_test,
    stats,
    strategy_name,
    strip_frontmatter,
    write_report,
)


def main():
    print("=== RECURSIVE SPLITTING ===")
    strategy = strategy_name("recursive")

    documents = load_docs()
    splitter = get_recursive_splitter()

    print("\nSplitting (before frontmatter fix) ...")
    before_chunks = splitter.split_documents(documents)
    before = stats(before_chunks, "Recursive — before frontmatter fix")

    print("\nFirst chunk (raw):")
    print(before_chunks[0].page_content[:300])

    print("\nApplying frontmatter fix and re-splitting ...")
    for doc in documents:
        doc.page_content = strip_frontmatter(doc.page_content)
    fixed_chunks = splitter.split_documents(documents)
    after = stats(fixed_chunks, "Recursive — after frontmatter fix")
    print(
        f"\nchunk count before: {before['chunk_count']}  after: {after['chunk_count']}"
    )

    print("\nEmbedding and storing fixed chunks ...")
    store = open_store(strategy, fresh=True)
    add_chunks(store, fixed_chunks)

    results = retrieval_test(store)
    for r in results:
        print(f"  #{r['rank']} {r['source']} (score={r['score']})")

    write_report(
        strategy,
        {
            "strategy": strategy,
            **after,
            "before_fix": before,
            "retrieval_test": {"query": config.TEST_QUERY, "results": results},
        },
    )
    print("\nDONE.")


if __name__ == "__main__":
    main()
