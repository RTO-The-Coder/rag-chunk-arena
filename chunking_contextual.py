"""
chunking_contextual.py — LLM-generated chunk context, checked for topic leaks.
Every chunk gets a short LLM-written description of its topics prepended before
embedding. The first chunks of the first few documents are saved as samples so
you can check whether the generated topics really belong to that chunk.
Generated contexts are cached in chroma_db/contextual_cache.jsonl, so a crash or
a re-run does not repeat the LLM calls.
The chat model comes from config.CHAT_MODEL (override with the CHAT_MODEL env var).
Frontmatter is stripped first, so this tests the context-leak behaviour, not the frontmatter bug.
Indexes into chroma_db/contextual and writes reports/contextual.json.
Run: python chunking_contextual.py   (or --dry for 10 docs)
"""

import hashlib
import json
import os

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

import config
from common import (
    add_chunks,
    chunk_stats,
    encoding,
    get_chat_model,
    get_recursive_splitter,
    load_docs,
    open_store,
    retrieval_test,
    strategy_name,
    write_report,
)

NUM_SAMPLE_DOCS = 3  # how many docs contribute leak-check samples
CACHE_PATH = os.path.join(config.CHROMA_ROOT, "contextual_cache.jsonl")
CONTEXT_PROMPT = ChatPromptTemplate.from_template(
    "Here is the full document:\n<document>\n{document}\n</document>\n\n"
    "Here is a chunk from that document:\n<chunk>\n{chunk}\n</chunk>\n\n"
    "Give a short list of the topics this specific chunk covers. "
    "Only describe content that appears in this chunk, not elsewhere in the document."
)


def document_window(text: str, chunk: str) -> str:
    """The whole document if it fits the prompt budget, else a window of it centred on the chunk."""
    budget = config.CONTEXT_DOC_MAX_TOKENS
    tokens = encoding.encode(text)
    if len(tokens) <= budget:
        return text
    pos = text.find(chunk[:200])
    centre = len(encoding.encode(text[:pos])) if pos >= 0 else len(tokens) // 2
    start = max(0, min(centre - budget // 2, len(tokens) - budget))
    return encoding.decode(tokens[start : start + budget])


def cache_key(source: str, chunk: str) -> str:
    raw = f"{source}\x00{chunk}\x00{config.CHAT_MODEL}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cache() -> dict:
    cache = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                    cache[row["key"]] = row["context"]
                except (json.JSONDecodeError, KeyError):
                    continue  # ignore a half-written last line after a crash
    return cache


def main():
    print("=== CONTEXTUAL RETRIEVAL ===")
    strategy = strategy_name("contextual")
    print(f"Chat model: {config.CHAT_MODEL}")

    documents = load_docs(strip=True)
    splitter = get_recursive_splitter()
    chat_model = get_chat_model()

    os.makedirs(config.CHROMA_ROOT, exist_ok=True)
    cache = load_cache()
    print(f"Cache: {len(cache)} entries in {CACHE_PATH}", flush=True)

    originals = []
    contextualized = []
    samples = []
    cache_hits = 0
    empty_contexts = 0

    with open(CACHE_PATH, "a", encoding="utf-8") as cache_file:
        for d, doc in enumerate(documents, start=1):
            source = doc.metadata.get("source")
            chunks = splitter.split_documents([doc])
            for c, chunk in enumerate(chunks):
                key = cache_key(source, chunk.page_content)
                if key in cache:
                    context = cache[key]
                    cache_hits += 1
                else:
                    prompt = CONTEXT_PROMPT.invoke(
                        {
                            "document": document_window(
                                doc.page_content, chunk.page_content
                            ),
                            "chunk": chunk.page_content,
                        }
                    )
                    context = (chat_model.invoke(prompt).content or "").strip()
                    if context:  # never cache empty output, so a re-run retries it
                        cache[key] = context
                        cache_file.write(
                            json.dumps({"key": key, "context": context}) + "\n"
                        )
                        cache_file.flush()

                if not context:
                    empty_contexts += 1
                    print(
                        f"  WARNING: empty context for {source} chunk {c}; using chunk text only",
                        flush=True,
                    )
                    text = chunk.page_content
                else:
                    text = f"{context}\n\n{chunk.page_content}"

                originals.append(Document(page_content=chunk.page_content))
                contextualized.append(
                    Document(
                        page_content=text,
                        metadata={**chunk.metadata, "chunk_text": chunk.page_content},
                    )
                )
                if d <= NUM_SAMPLE_DOCS and c < 3:
                    samples.append(
                        {
                            "source": source,
                            "chunk_index": c,
                            "chunk_text": chunk.page_content,
                            "generated_context": context,
                            "next_chunk_text": (
                                chunks[c + 1].page_content
                                if c + 1 < len(chunks)
                                else None
                            ),
                        }
                    )
            print(
                f"  [{d}/{len(documents)}] {source}: {len(chunks)} chunks contextualized "
                f"(total {len(contextualized)}, cache hits {cache_hits}, empty {empty_contexts})",
                flush=True,
            )

    print(
        f"\nCache hits: {cache_hits}/{len(contextualized)}; empty contexts: {empty_contexts}"
    )
    print(f"Embedding and storing {len(contextualized)} chunks ...", flush=True)
    store = open_store(strategy, fresh=True)
    add_chunks(store, contextualized)

    results = retrieval_test(store)
    for r in results:
        print(f"  #{r['rank']} {r['source']} (score={r['score']})")

    write_report(
        strategy,
        {
            "strategy": strategy,
            "chat_model": config.CHAT_MODEL,
            "cache_hits": cache_hits,
            "empty_context_count": empty_contexts,
            "original_chunk_stats": chunk_stats(originals),
            "contextualized_chunk_stats": chunk_stats(contextualized),
            **chunk_stats(contextualized),
            "retrieval_test": {"query": config.TEST_QUERY, "results": results},
            "context_leak_samples": samples,
        },
    )
    print(
        "\nDONE. Check each generated_context in the report against its chunk_text (and next_chunk_text) for leaks."
    )


if __name__ == "__main__":
    main()
