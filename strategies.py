import importlib
import os
from dataclasses import dataclass
from functools import lru_cache
import config
from common import open_store, token_len


@dataclass(frozen=True)
class Strategy:
    name: str
    needs_chat: bool = False
    duration: str = "minutes"

    @property
    def module_name(self) -> str:
        return f"chunking_{self.name}"

    @property
    def command(self) -> str:
        return f"python {self.module_name}.py"

    def store_name(self, tag: str | None = None) -> str:
        tag = config.RUN_TAG if tag is None else tag
        return f"{self.name}_{tag}" if tag else self.name

    def is_built(self, tag: str | None = None) -> bool:
        store = self.store_name(tag)
        dirs = [store]
        if self.name == "hierarchical":
            dirs.append(f"{store}_parents")
        if self.name == "summary":
            dirs.append(f"{store}_originals")
        return all(os.path.isdir(os.path.join(config.CHROMA_ROOT, d)) for d in dirs)

    def search(
        self, question: str, k: int = config.TOP_K, tag: str | None = None
    ) -> dict:
        if not self.is_built(tag):
            return {"built": False, "results": []}
        searcher = SEARCHERS.get(self.name, _plain_search)
        found = searcher(self.store_name(tag), question, k)
        results = [
            {
                "rank": rank,
                "source": source,
                "score": round(score, 4),
                "text": text,
                "tokens": token_len(text),
                "extra": extra,
            }
            for rank, (source, score, text, extra) in enumerate(found, start=1)
        ]
        return {"built": True, "results": results}


def _similarity(store, question: str, k: int) -> list:
    return store.similarity_search_with_relevance_scores(question, k=k)


def _source(doc) -> str:
    return doc.metadata.get("source", "unknown")


def _plain_search(store_name, question, k):
    return [
        (_source(doc), score, doc.page_content, {})
        for doc, score in _similarity(open_store(store_name), question, k)
    ]


def _markdown_search(store_name, question, k):
    return [
        (
            _source(doc),
            score,
            doc.page_content,
            {"headings": doc.metadata.get("headers", "")},
        )
        for doc, score in _similarity(open_store(store_name), question, k)
    ]


def _contextual_search(store_name, question, k):
    found = []
    for doc, score in _similarity(open_store(store_name), question, k):
        chunk = doc.metadata.get("chunk_text", doc.page_content)
        context = doc.page_content.removesuffix(chunk).strip()
        found.append((_source(doc), score, chunk, {"context": context}))
    return found


def _sentence_window_search(store_name, question, k):
    module = importlib.import_module("chunking_sentence_window")
    found = module.search(open_store(store_name), question, k)
    return [
        (r["source"], r["score"], r["window"], {"matched_sentence": r["sentence"]})
        for r in found
    ]


def _hierarchical_search(store_name, question, k):
    module = importlib.import_module("chunking_hierarchical")
    docstore = module.open_docstore(store_name)
    found = module.search(open_store(store_name), docstore, question, k)
    return [(r["source"], r["score"], r["text"], {}) for r in found]


def _proposition_search(store_name, question, k):
    module = importlib.import_module("chunking_proposition")
    found = module.search(open_store(store_name), question, k)
    return [
        (r["source"], r["score"], r["text"], {"passage_text": r["passage_text"]})
        for r in found
    ]


def _summary_search(store_name, question, k):
    module = importlib.import_module("chunking_summary")
    docstore = module.open_docstore(store_name)
    found = module.search(open_store(store_name), docstore, question, k)
    return [
        (r["source"], r["score"], r["text"], {"summary": r["summary"]}) for r in found
    ]


@lru_cache(maxsize=1)
def _late_embeddings():
    module = importlib.import_module("chunking_late")  # imports torch, so only here
    return module.LateEmbeddings(module.LateModel())


def _late_search(store_name, question, k):
    # Opened directly: chunking_late.open_late_store() deletes the collection.
    from langchain_chroma import Chroma

    store = Chroma(
        collection_name=f"rag_{store_name}",
        embedding_function=_late_embeddings(),
        persist_directory=f"{config.CHROMA_ROOT}/{store_name}",
        collection_metadata={"hnsw:space": "cosine"},
    )
    return [
        (_source(doc), score, doc.page_content, {})
        for doc, score in _similarity(store, question, k)
    ]


SEARCHERS = {
    "markdown": _markdown_search,
    "contextual": _contextual_search,
    "sentence_window": _sentence_window_search,
    "hierarchical": _hierarchical_search,
    "proposition": _proposition_search,
    "summary": _summary_search,
    "late": _late_search,
}

STRATEGIES = [
    Strategy("fixed"),
    Strategy("recursive"),
    Strategy("markdown"),
    Strategy("semantic"),
    Strategy("sentence_window"),
    Strategy("hierarchical"),
    Strategy("contextual", needs_chat=True, duration="hours"),
    Strategy("proposition", needs_chat=True, duration="hours"),
    Strategy("summary", needs_chat=True, duration="hours"),
    Strategy("late"),
]
