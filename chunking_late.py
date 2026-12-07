"""
chunking_late.py — Late chunking: embed the whole document first, then cut the vectors.
A long-context model (config.LATE_MODEL, run locally with transformers/torch, NOT through
LM Studio) embeds each whole document so every token vector has attended to the entire
document. The chunk boundaries are the same as in chunking_recursive.py; each chunk's
embedding is the mean of the token vectors inside its boundaries, so only the embedding
method differs from recursive. Documents longer than config.LATE_MAX_TOKENS are processed
in overlapping windows, stitched so each token comes from the window where it is most central.
Frontmatter is stripped first. Query embeddings come from the same model.
Needs torch and transformers (in requirements.txt).
Indexes into chroma_db/late and writes reports/late.json.
Run: python chunking_late.py   (or --dry for 10 docs)
"""

import time
from bisect import bisect_left, bisect_right

import torch
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from transformers import AutoModel, AutoTokenizer

import config
from common import (
    chunk_stats,
    get_recursive_splitter,
    load_docs,
    retrieval_test,
    strategy_name,
    write_report,
)

SPECIAL_TOKENS = 2  # [CLS] and [SEP] added around every window
WINDOW_TOKENS = config.LATE_MAX_TOKENS - SPECIAL_TOKENS  # document tokens per window


class LateModel:
    """Local long-context encoder that exposes per-token vectors."""

    def __init__(self, name: str = config.LATE_MODEL):
        print(f"Loading {name} (first run downloads it) ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(
            name, trust_remote_code=True, code_revision=config.LATE_CODE_REVISION
        ).eval()
        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def token_vectors(self, ids: list[int]) -> torch.Tensor:
        """Per-token vectors for ids (given without special tokens), shape (len(ids), dim)."""
        tok = self.tokenizer
        full = [tok.cls_token_id] + ids + [tok.sep_token_id]
        out = self.model(input_ids=torch.tensor([full])).last_hidden_state[0]
        return out[1:-1]

    def embed_text(self, text: str) -> list[float]:
        """One pooled, normalised vector for a short text (used for queries)."""
        ids = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=WINDOW_TOKENS,
        )["input_ids"]
        return pool(self.token_vectors(ids))


class LateEmbeddings(Embeddings):
    """Chroma embedding function for queries; documents are stored pre-embedded."""

    def __init__(self, model: LateModel):
        self.model = model

    def embed_documents(self, texts):
        return [self.model.embed_text(t) for t in texts]

    def embed_query(self, text):
        return self.model.embed_text(text)


def pool(token_vectors: torch.Tensor) -> list[float]:
    """Mean-pool token vectors into one normalised vector."""
    return torch.nn.functional.normalize(token_vectors.mean(dim=0), dim=0).tolist()


def window_starts(n_tokens: int) -> list[int]:
    """Start offsets of the (overlapping) windows covering n_tokens tokens."""
    if n_tokens <= WINDOW_TOKENS:
        return [0]
    step = WINDOW_TOKENS - config.LATE_WINDOW_OVERLAP
    return [*range(0, n_tokens - WINDOW_TOKENS, step), n_tokens - WINDOW_TOKENS]


def document_vectors(model: LateModel, ids: list[int]):
    """Token vectors for a whole document of any length. Returns (vectors, n_windows)."""
    starts = window_starts(len(ids))
    parts, done = [], 0
    for i, s in enumerate(starts):
        window = model.token_vectors(ids[s : s + WINDOW_TOKENS])
        # hand over to the next window in the middle of the overlap
        last = i == len(starts) - 1
        end = len(ids) if last else (starts[i + 1] + s + WINDOW_TOKENS) // 2
        parts.append(window[done - s : end - s])
        done = end
    return torch.cat(parts), len(starts)


def late_chunk(model: LateModel, splitter, text: str):
    """Late-chunk one document. Returns (chunk_texts, chunk_vectors, n_windows)."""
    texts = splitter.split_text(text)
    if not texts:
        return [], [], 0
    enc = model.tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )
    token_starts = [start for start, _ in enc["offset_mapping"]]
    token_ends = [end for _, end in enc["offset_mapping"]]
    token_vecs, n_windows = document_vectors(model, enc["input_ids"])

    vectors, pos = [], 0
    for chunk in texts:
        start = text.index(chunk, pos)  # fails loudly if a chunk is not in the text
        pos = start + len(chunk)
        # tokens that overlap the chunk's characters
        a = bisect_right(token_ends, start)
        b = bisect_left(token_starts, pos)
        vectors.append(pool(token_vecs[a:b]))
    return texts, vectors, n_windows


def open_late_store(strategy: str, model: LateModel) -> Chroma:
    """Recreate the strategy's collection, with the local model as embedding function."""

    def connect():
        return Chroma(
            collection_name=f"rag_{strategy}",
            embedding_function=LateEmbeddings(model),
            persist_directory=f"{config.CHROMA_ROOT}/{strategy}",
            collection_metadata={"hnsw:space": "cosine"},
        )

    connect().delete_collection()
    return connect()


def main():
    print("=== LATE CHUNKING ===")
    strategy = strategy_name("late")
    documents = load_docs(strip=True)
    splitter = get_recursive_splitter()
    model = LateModel()
    print(f"Model: {config.LATE_MODEL} (dim {model.dim})", flush=True)

    start = time.time()
    chunks, vectors, long_docs = [], [], []
    for d, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source")
        texts, doc_vectors, n_windows = late_chunk(model, splitter, doc.page_content)
        if n_windows > 1:
            long_docs.append({"source": source, "windows": n_windows})
        chunks.extend(
            Document(page_content=t, metadata={"source": source}) for t in texts
        )
        vectors.extend(doc_vectors)
        print(
            f"  [{d}/{len(documents)}] {source}: {len(texts)} chunks, "
            f"{n_windows} window(s)",
            flush=True,
        )
    embed_seconds = round(time.time() - start, 1)
    print(f"\nEmbedded {len(chunks)} chunks in {embed_seconds}s", flush=True)
    print(f"Docs over {config.LATE_MAX_TOKENS} tokens: {len(long_docs)}", flush=True)

    store = open_late_store(strategy, model)
    batch = 100
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        # add() on the raw collection, so Chroma keeps our vectors instead of re-embedding
        store._collection.add(
            ids=[f"{strategy}_{i + j}" for j in range(len(part))],
            embeddings=vectors[i : i + batch],
            documents=[c.page_content for c in part],
            metadatas=[c.metadata for c in part],
        )
    print(f"Stored {len(chunks)} chunks", flush=True)

    results = retrieval_test(store)
    for r in results:
        print(f"  #{r['rank']} {r['source']} (score={r['score']})")

    write_report(
        strategy,
        {
            "strategy": strategy,
            "embed_model": config.LATE_MODEL,  # overrides the LM Studio model name
            "vector_dimension": model.dim,
            "embed_seconds": embed_seconds,
            "docs_over_max_length": long_docs,
            **chunk_stats(chunks),
            "retrieval_test": {"query": config.TEST_QUERY, "results": results},
        },
    )
    print("\nDONE.")


if __name__ == "__main__":
    main()
