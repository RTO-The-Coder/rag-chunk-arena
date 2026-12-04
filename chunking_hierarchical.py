"""
chunking_hierarchical.py — Parent-child (hierarchical) retrieval, showing the
completeness-vs-ranking gap: small child chunks are searched, the larger parent
chunk is returned.
Persists children in chroma_db/hierarchical and parents in chroma_db/hierarchical_parents,
and writes reports/hierarchical.json.
Run: python chunking_hierarchical.py
"""
from langchain_classic.retrievers import ParentDocumentRetriever
from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from common import (
    load_docs, open_store, reset_dir, stats, strategy_name, token_len, write_report,
)

# Metadata key ParentDocumentRetriever writes on each child to point at its parent.
ID_KEY = "doc_id"

# Chunks below this many tokens (stray closing braces, lone code fences) are merged
# into a neighbouring chunk instead of being stored on their own.
MIN_CHUNK_TOKENS = 30


class MergeSmallSplitter(RecursiveCharacterTextSplitter):
    """Recursive splitter that merges tiny fragments into the previous (or next) chunk."""

    def split_documents(self, documents):
        out: list[Document] = []
        for doc in documents:
            merged: list[Document] = []
            carry = ""  # a small leading fragment waiting to join the next chunk
            for chunk in super().split_documents([doc]):
                if carry:
                    chunk.page_content = carry + "\n" + chunk.page_content
                    carry = ""
                if token_len(chunk.page_content) < MIN_CHUNK_TOKENS:
                    if merged:
                        merged[-1].page_content += "\n" + chunk.page_content
                    else:
                        carry = chunk.page_content
                else:
                    merged.append(chunk)
            if carry:  # whole document was tiny; keep it rather than lose it
                merged.append(Document(page_content=carry, metadata=dict(doc.metadata)))
            out.extend(merged)
        return out


def get_splitter(chunk_size: int) -> MergeSmallSplitter:
    return MergeSmallSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size, chunk_overlap=config.CHUNK_OVERLAP,
    )


def open_docstore(strategy: str):
    """Open the parent docstore (without wiping it)."""
    return create_kv_docstore(LocalFileStore(f"{config.CHROMA_ROOT}/{strategy}_parents"))


def search(vectorstore, docstore, query: str, k: int = config.TOP_K) -> list[dict]:
    """
    Return up to k distinct parents for the query, best first.
    Searches the child store with a larger fan-out (k * 5), keeps the best child
    score per parent, then fetches the full parent text from the docstore.
    Each result: {"rank", "source", "score", "char_length", "text"}.
    """
    hits = vectorstore.similarity_search_with_relevance_scores(query, k=k * 5)

    best: dict[str, float] = {}
    for child, score in hits:
        parent_id = child.metadata.get(ID_KEY)
        if parent_id is None:
            continue
        if parent_id not in best or score > best[parent_id]:
            best[parent_id] = score

    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:k]
    parents = docstore.mget([pid for pid, _ in ranked])

    results = []
    for (_, score), parent in zip(ranked, parents):
        if parent is None:  # child points at a missing parent; skip it
            continue
        results.append({
            "rank": len(results) + 1,
            "source": parent.metadata.get("source", "unknown"),
            "score": round(score, 4),
            "char_length": len(parent.page_content),
            "text": parent.page_content,
        })
    return results


def main():
    print("=== HIERARCHICAL (PARENT-CHILD) CHUNKING ===")
    strategy = strategy_name("hierarchical")
    parent_dir = f"{config.CHROMA_ROOT}/{strategy}_parents"

    documents = load_docs(strip=True)

    vectorstore = open_store(strategy, fresh=True)
    reset_dir(parent_dir)
    docstore = create_kv_docstore(LocalFileStore(parent_dir))

    retriever = ParentDocumentRetriever(
        vectorstore=vectorstore,
        docstore=docstore,
        parent_splitter=get_splitter(config.PARENT_CHUNK_SIZE),
        child_splitter=get_splitter(config.CHILD_CHUNK_SIZE),
        id_key=ID_KEY,
    )

    print("\nIndexing documents (embedding child chunks) ...", flush=True)
    for i, doc in enumerate(documents, start=1):
        retriever.add_documents([doc])
        print(f"  [{i}/{len(documents)}] indexed {doc.metadata.get('source')}", flush=True)
    print("Indexing done.")

    # Parents come from the docstore, children from the Chroma collection.
    parent_docs = [d for d in docstore.mget(list(docstore.yield_keys())) if d is not None]
    child_raw = vectorstore.get(include=["documents", "metadatas"])
    child_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(child_raw["documents"], child_raw["metadatas"])
    ]
    print(f"\n{len(parent_docs)} parent chunks, {len(child_docs)} child chunks")

    parent_stats = stats(parent_docs, "PARENT CHUNKS")
    child_stats = stats(child_docs, "CHILD CHUNKS")

    found = search(vectorstore, docstore, config.TEST_QUERY, k=config.TOP_K)
    retrieval = [
        {
            "rank": r["rank"],
            "source": r["source"],
            "score": r["score"],
            "char_length": r["char_length"],
            "preview": r["text"][:200],
        }
        for r in found
    ]
    print(f"\n--- Query: \"{config.TEST_QUERY}\" ---")
    for r in retrieval:
        print(f"Rank {r['rank']} {r['source']} score={r['score']} ({r['char_length']} chars)")
        print("  " + r["preview"].replace("\n", " "))

    write_report(strategy, {
        "strategy": strategy,
        "parent_chunk_size": config.PARENT_CHUNK_SIZE,
        "child_chunk_size": config.CHILD_CHUNK_SIZE,
        "parent_chunk_count": len(parent_docs),
        "child_chunk_count": len(child_docs),
        "parent_stats": parent_stats,
        "child_stats": child_stats,
        "retrieval_test": {"query": config.TEST_QUERY, "results": retrieval},
    })
    print("\nDONE.")


if __name__ == "__main__":
    main()
