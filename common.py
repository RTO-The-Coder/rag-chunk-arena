"""
common.py — shared loaders, stores, stats and report helpers for the chunking scripts.
Import this from each strategy file; don't run it directly.
All settings come from config.py.

LM Studio must be running locally (OpenAI-compatible endpoint) with the
embedding model from config.py loaded.
"""

import glob
import hashlib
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


def load_docs(
    folder: str = config.DOCS_DIR,
    strip: bool = False,
    spread: bool = False,
    always: tuple = (),
):
    """Load .md files (sorted, limited to config.LIMIT_DOCS). strip=True removes YAML frontmatter.

    spread=True picks the limited docs at even intervals through the sorted list
    instead of the first N, so a dry run covers the whole corpus. `always` lists
    file names (e.g. "message-sessions.md") that are included in addition when
    they exist.
    """
    paths = sorted(glob.glob(f"{folder}/**/*.md", recursive=True))
    if not paths:
        raise SystemExit(
            f"No .md files found in {folder}. Run: python scripts/fetch_docs.py"
        )
    if config.LIMIT_DOCS and config.LIMIT_DOCS < len(paths):
        if spread:
            n = config.LIMIT_DOCS
            chosen = {paths[i * len(paths) // n] for i in range(n)}
            chosen |= {p for p in paths if os.path.basename(p) in always}
            paths = [p for p in paths if p in chosen]
        else:
            paths = paths[: config.LIMIT_DOCS]
    docs = []
    for p in paths:
        docs.extend(TextLoader(p, encoding="utf-8").load())
    if strip:
        for doc in docs:
            doc.page_content = strip_frontmatter(doc.page_content)
    print(
        f"Loaded {len(docs)} documents from {folder}"
        + (" [frontmatter stripped]" if strip else "")
        + (" [spread sample]" if spread and config.LIMIT_DOCS else ""),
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


def load_test_questions(path: str = config.TEST_QUESTIONS_FILE) -> list[dict]:
    """Read and check the test questions: [{"question", "expected_source"}, ...]."""
    try:
        with open(path, encoding="utf-8") as file:
            questions = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        raise SystemExit(f"Cannot read test questions from {path}: {error}")
    if not isinstance(questions, list) or not questions:
        raise SystemExit(f"{path} must hold a non-empty list of questions.")
    for i, entry in enumerate(questions, start=1):
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str) and entry[key].strip()
            for key in ("question", "expected_source")
        ):
            raise SystemExit(
                f'{path}: entry {i} needs "question" and "expected_source" (text).'
            )
        if not os.path.isfile(os.path.join(config.DOCS_DIR, entry["expected_source"])):
            raise SystemExit(
                f"{path}: entry {i} expects {entry['expected_source']}, "
                f"which is not in {config.DOCS_DIR}."
            )
    return questions


def run_retrieval_tests(search_fn, show=None) -> list[dict]:
    """Ask every test question, one at a time, through search_fn(question).

    search_fn returns that strategy's list of result dicts. `show(result)` prints
    one result (default: rank, source, score). Returns the report entries:
    [{"question", "expected_source", "results"}, ...].
    """
    tests = []
    for entry in load_test_questions():
        question, expected = entry["question"], entry["expected_source"]
        print(f'\n--- Query: "{question}" (expected: {expected}) ---', flush=True)
        results = search_fn(question)
        for r in results:
            if show:
                show(r)
            else:
                print(f"  #{r['rank']} {r['source']} (score={r['score']})", flush=True)
        tests.append({**entry, "results": results})
    return tests


def retrieval_test(store: Chroma, query: str) -> list:
    """Run one test question against a plain similarity-search store."""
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


# --- JSONL checkpoint cache (shared by the LLM strategies) -------------------
# One row per LLM result: {"key": <sha256>, <field>: <value>}. Rows are appended
# and flushed one at a time, so a crash loses at most the call in flight.


def cache_key(*parts: str) -> str:
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def load_cache(path: str, field: str) -> dict:
    cache = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                    cache[row["key"]] = row[field]
                except (json.JSONDecodeError, KeyError):
                    continue  # ignore a half-written last line after a crash
    return cache


def append_cache(file, key: str, field: str, value):
    """Write one cache row to an open append-mode file and flush it."""
    file.write(json.dumps({"key": key, field: value}, ensure_ascii=False) + "\n")
    file.flush()
