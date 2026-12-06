"""
chunking_summary.py — Summary multi-vector retrieval.
Each 450-token chunk gets a 1-2 sentence LLM summary. The summary is embedded and
searched; the original chunk is kept untouched in a docstore and is what gets returned.
Summaries are cached in chroma_db/summary_cache.jsonl, so a crash or a re-run does not
repeat the LLM calls. The chat model comes from config.CHAT_MODEL.
Frontmatter is stripped first.
Summaries go in chroma_db/summary, originals in chroma_db/summary_originals,
and the report in reports/summary.json.
Run: python chunking_summary.py   (or --dry for 10 docs)
"""

import os
import sys

from langchain_classic.storage import LocalFileStore
from langchain_classic.storage._lc_store import create_kv_docstore
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

import config
from common import (
    add_chunks,
    append_cache,
    cache_key,
    chunk_stats,
    get_chat_model,
    get_recursive_splitter,
    load_cache,
    load_docs,
    open_store,
    reset_dir,
    strategy_name,
    token_len,
    write_report,
)

ID_KEY = "doc_id"  # metadata key on each summary pointing at its original chunk
NUM_SAMPLES = 5
CACHE_PATH = os.path.join(config.CHROMA_ROOT, "summary_cache.jsonl")
ALWAYS_IN_DRY = ("authenticate-application.md", "disable-local-authentication.md")
SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    "Here is a chunk from the Azure Service Bus documentation (it may be prose, a "
    "table, a list or code):\n<chunk>\n{chunk}\n</chunk>\n\n"
    "Write a 1-2 sentence summary of what this content covers, naming its key terms "
    "exactly as written (features, roles, properties, commands, class names). "
    "Start with the subject itself, for example \"Azure RBAC roles for Service Bus ...\" "
    "or \"Enabling sessions with the Azure CLI ...\". Never use the words \"chunk\", "
    "\"text\" or \"passage\", and do not say \"explains\" or \"discusses\". "
    "Use only what is in the content. Reply with the summary only."
)


def open_docstore(strategy: str):
    """Open the originals docstore (without wiping it)."""
    return create_kv_docstore(
        LocalFileStore(f"{config.CHROMA_ROOT}/{strategy}_originals")
    )


def search(vectorstore, docstore, query: str, k: int = config.TOP_K) -> list[dict]:
    """
    Return up to k original chunks for the query, best first.
    Matches the query against the summary vectors, then fetches the full original
    chunk from the docstore. The score is the summary's score.
    Each result: {"rank", "source", "score", "summary", "text"}.
    """
    hits = vectorstore.similarity_search_with_relevance_scores(query, k=k)
    originals = docstore.mget([s.metadata.get(ID_KEY) for s, _ in hits])

    results = []
    for (summary, score), original in zip(hits, originals):
        if original is None:  # summary points at a missing original; skip it
            continue
        results.append(
            {
                "rank": len(results) + 1,
                "source": original.metadata.get("source", "unknown"),
                "score": round(score, 4),
                "summary": summary.page_content,
                "text": original.page_content,
            }
        )
    return results


def main():
    print("=== SUMMARY MULTI-VECTOR ===")
    strategy = strategy_name("summary")
    originals_dir = f"{config.CHROMA_ROOT}/{strategy}_originals"
    print(f"Chat model: {config.CHAT_MODEL}")

    dry = "--dry" in sys.argv
    documents = load_docs(strip=True, spread=dry, always=ALWAYS_IN_DRY if dry else ())
    splitter = get_recursive_splitter()
    chat_model = get_chat_model()

    os.makedirs(config.CHROMA_ROOT, exist_ok=True)
    cache = load_cache(CACHE_PATH, "summary")
    print(f"Cache: {len(cache)} entries in {CACHE_PATH}", flush=True)

    reset_dir(originals_dir)
    docstore = create_kv_docstore(LocalFileStore(originals_dir))

    originals = []  # the chunks that get returned
    summaries = []  # the documents that get embedded
    cache_hits = 0
    empty_summaries = 0

    with open(CACHE_PATH, "a", encoding="utf-8") as cache_file:
        for d, doc in enumerate(documents, start=1):
            source = doc.metadata.get("source")
            chunks = splitter.split_documents([doc])
            for c, chunk in enumerate(chunks):
                key = cache_key(source, chunk.page_content, config.CHAT_MODEL)
                if key in cache:
                    summary = cache[key]
                    cache_hits += 1
                else:
                    prompt = SUMMARY_PROMPT.invoke({"chunk": chunk.page_content})
                    summary = (chat_model.invoke(prompt).content or "").strip()
                    if summary:  # never cache empty output, so a re-run retries it
                        cache[key] = summary
                        append_cache(cache_file, key, "summary", summary)

                if not summary:
                    empty_summaries += 1
                    print(
                        f"  WARNING: empty summary for {source} chunk {c}; "
                        "embedding the chunk text instead",
                        flush=True,
                    )
                    summary = chunk.page_content

                chunk_id = cache_key(source, str(c), chunk.page_content)[:32]
                docstore.mset([(chunk_id, chunk)])
                originals.append(chunk)
                summaries.append(
                    Document(
                        page_content=summary,
                        metadata={"source": source, ID_KEY: chunk_id},
                    )
                )
            print(
                f"  [{d}/{len(documents)}] {source}: {len(chunks)} chunks summarized "
                f"(total {len(summaries)}, cache hits {cache_hits}, empty {empty_summaries})",
                flush=True,
            )

    print(f"\nCache hits: {cache_hits}/{len(summaries)}; empty: {empty_summaries}")
    print(f"Embedding and storing {len(summaries)} summaries ...", flush=True)
    store = open_store(strategy, fresh=True)
    add_chunks(store, summaries)

    chunk_tokens = [token_len(c.page_content) for c in originals]
    summary_tokens = [token_len(s.page_content) for s in summaries]
    avg_chunk = round(sum(chunk_tokens) / len(chunk_tokens), 1)
    avg_summary = round(sum(summary_tokens) / len(summary_tokens), 1)
    print(f"avg chunk tokens: {avg_chunk}; avg summary tokens: {avg_summary}")

    step = max(1, len(originals) // NUM_SAMPLES)
    samples = [
        {
            "source": summaries[i].metadata["source"],
            "chunk_text": originals[i].page_content,
            "summary": summaries[i].page_content,
        }
        for i in range(0, len(originals), step)[:NUM_SAMPLES]
    ]

    found = search(store, docstore, config.TEST_QUERY, k=config.TOP_K)
    retrieval = [
        {
            "rank": r["rank"],
            "source": r["source"],
            "score": r["score"],
            "summary": r["summary"],
            "preview": r["text"][:200],
        }
        for r in found
    ]
    print(f"\n--- Query: \"{config.TEST_QUERY}\" ---")
    for r in retrieval:
        print(f"Rank {r['rank']} {r['source']} score={r['score']}")
        print("  summary: " + r["summary"].replace("\n", " "))
        print("  original: " + r["preview"].replace("\n", " "))

    write_report(
        strategy,
        {
            "strategy": strategy,
            "chat_model": config.CHAT_MODEL,
            "cache_hits": cache_hits,
            "empty_summary_count": empty_summaries,
            "avg_chunk_tokens": avg_chunk,
            "avg_summary_tokens": avg_summary,
            "original_chunk_stats": chunk_stats(originals),
            "summary_stats": chunk_stats(summaries),
            **chunk_stats(originals),
            "retrieval_test": {"query": config.TEST_QUERY, "results": retrieval},
            "samples": samples,
        },
    )
    print("\nDONE. Read the samples: does each summary say only what its chunk says?")


if __name__ == "__main__":
    main()
