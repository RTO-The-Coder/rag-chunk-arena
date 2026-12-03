"""
chunking_semantic.py — Semantic chunking, with the empty-chunk / oversized-chunk bug and fix.
Frontmatter is stripped first, like every other strategy, so the comparison is fair.
This is the slowest strategy: it calls the embedding model once per sentence
boundary across every document, so expect it to take a while.
SemanticChunker can emit empty chunks and chunks far larger than the embedding
model handles well; the fix filters the empty ones and re-splits oversized ones
(> MAX_CHUNK_SIZE tokens) with the recursive splitter.
Indexes the fixed chunks into chroma_db/semantic and writes reports/semantic.json.
Run: python chunking_semantic.py   (or --dry)
"""

from langchain_experimental.text_splitter import SemanticChunker

import config
from common import (
    add_chunks,
    get_embeddings,
    get_recursive_splitter,
    load_docs,
    open_store,
    retrieval_test,
    stats,
    strategy_name,
    token_len,
    write_report,
)

MAX_CHUNK_SIZE = 1000  # tokens; semantic chunks larger than this get re-split


def main():
    print("=== SEMANTIC CHUNKING ===")
    strategy = strategy_name("semantic")

    documents = load_docs(strip=True)
    print(f"\nAbout to run SemanticChunker on {len(documents)} documents.")
    print("This calls the local embedding model many times — it can take a while.")
    print("Progress is printed per document; if it stalls for 10+ minutes, LM Studio")
    print("is likely the bottleneck (check its own logs/console for request activity).")

    semantic_splitter = SemanticChunker(get_embeddings())

    print("\nSplitting (this is the slow step) ...", flush=True)
    semantic_chunks = []
    for i, doc in enumerate(documents, 1):
        doc_chunks = semantic_splitter.split_documents([doc])
        semantic_chunks.extend(doc_chunks)
        print(
            f"[{i}/{len(documents)}] {doc.metadata.get('source', 'unknown')}: "
            f"{len(doc_chunks)} chunks ({len(semantic_chunks)} total)",
            flush=True,
        )
    print("Splitting done.")
    before = stats(
        semantic_chunks, "Semantic — before fix (raw SemanticChunker output)"
    )

    print("\nApplying fix: filtering empty chunks, re-splitting oversized ones ...")
    fallback_splitter = get_recursive_splitter()
    non_empty = [c for c in semantic_chunks if c.page_content.strip()]
    fixed_chunks = []
    for chunk in non_empty:
        if token_len(chunk.page_content) > MAX_CHUNK_SIZE:
            fixed_chunks.extend(fallback_splitter.split_documents([chunk]))
        else:
            fixed_chunks.append(chunk)

    after = stats(
        fixed_chunks, "Semantic — after fix (empty filtered, oversized re-split)"
    )
    print(f"\nempty chunks removed: {before['empty_chunk_count']}")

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
            "before_fix": before,
            "after_fix": after,
            "retrieval_test": {"query": config.TEST_QUERY, "results": results},
        },
    )
    print("\nDONE.")


if __name__ == "__main__":
    main()
