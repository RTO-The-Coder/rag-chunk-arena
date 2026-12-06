"""
common.py — shared loaders, stores, stats and report helpers for the chunking scripts.
Import this from each strategy file; don't run it directly.
All settings come from config.py.

LM Studio must be running locally (OpenAI-compatible endpoint) with the
embedding model from config.py loaded.
"""

import glob
import json
import os
import re
import shutil

import tiktoken
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config

encoding = tiktoken.get_encoding("cl100k_base")

FRONTMATTER_PATTERN = re.compile(r"^---\r?\n.*?\r?\n---\r?\n", re.DOTALL)


def strategy_name(name: str) -> str:
    """Strategy name with the optional config.RUN_TAG suffix."""
    return name + (f"_{config.RUN_TAG}" if config.RUN_TAG else "")


def token_len(text: str) -> int:
    return len(encoding.encode(text))


def strip_frontmatter(text: str) -> str:
    return FRONTMATTER_PATTERN.sub("", text, count=1)


def load_docs(folder: str = config.DOCS_DIR, strip: bool = False):
    """Load .md files (sorted, limited to config.LIMIT_DOCS). strip=True removes YAML frontmatter."""
    paths = sorted(glob.glob(f"{folder}/**/*.md", recursive=True))
    if not paths:
        raise SystemExit(
            f"No .md files found in {folder}. Run: python scripts/fetch_docs.py"
        )
    if config.LIMIT_DOCS:
        paths = paths[: config.LIMIT_DOCS]
    docs = []
    for p in paths:
        docs.extend(TextLoader(p, encoding="utf-8").load())
    if strip:
        for doc in docs:
            doc.page_content = strip_frontmatter(doc.page_content)
    print(
        f"Loaded {len(docs)} documents from {folder}"
        + (" [frontmatter stripped]" if strip else ""),
        flush=True,
    )
    return docs


def chunk_stats(chunks) -> dict:
    lengths = [token_len(c.page_content) for c in chunks]
    if not lengths:
        return {
            "chunk_count": 0,
            "avg_tokens": 0,
            "min_tokens": 0,
            "max_tokens": 0,
            "pct_200_399": 0,
            "empty_chunk_count": 0,
        }
    healthy = sum(1 for n in lengths if 200 <= n <= 399)
    return {
        "chunk_count": len(chunks),
        "avg_tokens": round(sum(lengths) / len(lengths), 1),
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
        "pct_200_399": round(100 * healthy / len(lengths), 1),
        "empty_chunk_count": sum(1 for c in chunks if not c.page_content.strip()),
    }


def stats(chunks, label) -> dict:
    s = chunk_stats(chunks)
    print(f"\n--- {label} ---")
    print(f"chunks: {s['chunk_count']}")
    print(f"avg tokens: {s['avg_tokens']}")
    print(f"min / max tokens: {s['min_tokens']} / {s['max_tokens']}")
    print(f"% in 200-399 range: {s['pct_200_399']}%", flush=True)
    return s


def get_embeddings():
    return OpenAIEmbeddings(
        model=config.EMBED_MODEL,
        base_url=config.LM_STUDIO_URL,
        api_key="not-needed",
        check_embedding_ctx_length=False,
    )


def get_recursive_splitter(chunk_size: int = config.CHUNK_SIZE):
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=config.CHUNK_OVERLAP,
    )


def open_store(strategy: str, fresh: bool = False) -> Chroma:
    """Open (or recreate, if fresh=True) the persisted Chroma collection for a strategy."""
    store = Chroma(
        collection_name=f"rag_{strategy}",
        embedding_function=get_embeddings(),
        persist_directory=f"{config.CHROMA_ROOT}/{strategy}",
        collection_metadata={
            "hnsw:space": "cosine"
        },  # cosine, so relevance scores are in 0..1
    )
    if fresh:
        store.delete_collection()
        store = Chroma(
            collection_name=f"rag_{strategy}",
            embedding_function=get_embeddings(),
            persist_directory=f"{config.CHROMA_ROOT}/{strategy}",
            collection_metadata={"hnsw:space": "cosine"},
        )
    return store


def reset_dir(path: str):
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path, exist_ok=True)


def add_chunks(store: Chroma, chunks, batch_size: int = 20):
    """Embed and store chunks in batches, printing progress."""
    for i in range(0, len(chunks), batch_size):
        store.add_documents(chunks[i : i + batch_size])
        print(
            f"  stored {min(i + batch_size, len(chunks))}/{len(chunks)} chunks",
            flush=True,
        )


def retrieval_test(store: Chroma, query: str = config.TEST_QUERY) -> list:
    """Run the test query against a plain similarity-search store."""
    found = store.similarity_search_with_relevance_scores(query, k=config.TOP_K)
    return [
        {
            "rank": i + 1,
            "source": doc.metadata.get("source", "unknown"),
            "score": round(score, 4),
            "preview": doc.metadata.get("chunk_text", doc.page_content)[:200],
        }
        for i, (doc, score) in enumerate(found)
    ]


def write_report(name: str, data: dict):
    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    path = os.path.join(config.REPORTS_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {"embed_model": config.EMBED_MODEL, **data}, f, indent=2, ensure_ascii=False
        )
    print(f"Report written to {path}", flush=True)


def get_chat_model(temperature: float = 0):
    return ChatOpenAI(
        model=config.CHAT_MODEL,
        base_url=config.LM_STUDIO_URL,
        api_key="not-needed",
        temperature=temperature,
    )
