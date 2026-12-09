"""
chunking_markdown.py — Markdown header-based splitting.
Splits each doc at #, ##, ### headings so a chunk is one section; the heading
path is kept in metadata (h1/h2/h3 plus a joined "headers" string) and the
heading line stays in the text.

Size guard:
  - sections over CHUNK_SIZE * 2 tokens are re-split with the recursive splitter
    (pieces keep the heading metadata);
  - sections under MIN_SECTION_TOKENS are merged into the NEXT section of the same
    doc (their text is prepended to it). A tiny last section has nothing to merge
    into, so it stays as it is and is counted as a tiny chunk in the report.

Indexes into chroma_db/markdown and writes reports/markdown.json.
Run: python chunking_markdown.py   (or --dry)
"""

import config
from common import (
    add_chunks,
    chunk_stats,
    get_recursive_splitter,
    load_docs,
    open_store,
    run_retrieval_tests,
    stats,
    strategy_name,
    token_len,
    write_report,
)
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

MIN_SECTION_TOKENS = 50
MAX_SECTION_TOKENS = config.CHUNK_SIZE * 2
PREPEND_PATH = True  # True: prefix the heading path to the embedded text

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def header_path(meta: dict) -> str:
    return " > ".join(meta[k] for _, k in HEADERS if meta.get(k))


def split_doc(doc, md_splitter, recursive):
    """Return (chunks, n_sections, n_resplit) for one document."""
    sections = md_splitter.split_text(doc.page_content)
    n_sections = len(sections)

    # merge tiny sections into the next one
    merged, pending = [], ""
    for sec in sections:
        if pending:
            sec = Document(
                page_content=pending + "\n\n" + sec.page_content,
                metadata=sec.metadata,
            )
            pending = ""
        if token_len(sec.page_content) < MIN_SECTION_TOKENS and sec is not sections[-1]:
            pending = sec.page_content
            continue
        merged.append(sec)
    if pending:  # cannot happen (last section is never held back), kept for safety
        merged.append(Document(page_content=pending, metadata={}))

    chunks, n_resplit = [], 0
    for sec in merged:
        sec.metadata = {**sec.metadata, "source": doc.metadata["source"]}
        if token_len(sec.page_content) > MAX_SECTION_TOKENS:
            n_resplit += 1
            pieces = recursive.split_documents([sec])
        else:
            pieces = [sec]
        for p in pieces:
            if not p.page_content.strip():
                continue
            p.metadata["headers"] = header_path(p.metadata)
            if PREPEND_PATH and p.metadata["headers"]:
                p.page_content = p.metadata["headers"] + "\n\n" + p.page_content
            chunks.append(p)
    return chunks, n_sections, n_resplit


def retrieval_with_headers(store, query: str) -> list:
    found = store.similarity_search_with_relevance_scores(query, k=config.TOP_K)
    return [
        {
            "rank": i + 1,
            "source": doc.metadata.get("source", "unknown"),
            "headers": doc.metadata.get("headers", ""),
            "score": round(score, 4),
            "preview": doc.page_content[:200],
        }
        for i, (doc, score) in enumerate(found)
    ]


def main():
    print("=== MARKDOWN HEADER-BASED SPLITTING ===")
    strategy = strategy_name("markdown")

    documents = load_docs(strip=True)
    md_splitter = MarkdownHeaderTextSplitter(HEADERS, strip_headers=False)
    recursive = get_recursive_splitter()

    chunks, n_sections, n_resplit = [], 0, 0
    for doc in documents:
        c, s, r = split_doc(doc, md_splitter, recursive)
        chunks.extend(c)
        n_sections += s
        n_resplit += r

    s = stats(chunks, "Markdown header-based")
    n_tiny = sum(1 for c in chunks if token_len(c.page_content) < MIN_SECTION_TOKENS)
    n_no_source = sum(1 for c in chunks if not c.metadata.get("source"))
    print(f"sections: {n_sections}  re-split: {n_resplit}  tiny chunks: {n_tiny}")
    print(f"chunks missing source: {n_no_source}", flush=True)

    print("\nEmbedding and storing chunks ...")
    store = open_store(strategy, fresh=True)
    add_chunks(store, chunks)

    tests = run_retrieval_tests(
        lambda q: retrieval_with_headers(store, q),
        show=lambda r: print(
            f"  #{r['rank']} {r['source']} [{r['headers']}] (score={r['score']})"
        ),
    )

    write_report(
        strategy,
        {
            "strategy": strategy,
            **chunk_stats(chunks),
            "sections": n_sections,
            "sections_resplit": n_resplit,
            "tiny_chunks": n_tiny,
            "min_section_tokens": MIN_SECTION_TOKENS,
            "max_section_tokens": MAX_SECTION_TOKENS,
            "prepend_path": PREPEND_PATH,
            "retrieval_tests": tests,
        },
    )
    print("\nDONE.")


if __name__ == "__main__":
    main()
