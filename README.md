# rag-chunk-arena

Comparing RAG chunking strategies on the same set of documents, fully local (LM Studio + Chroma).

RAG (Retrieval-Augmented Generation) in one line: chunk the documents, embed the chunks, store them, retrieve the ones closest to a question, then give them to an LLM to answer. How you cut the documents into chunks decides what can be found, so this project puts chunking strategies side by side and runs the same query against each.

## Strategies

The strategies are added to this repository one commit at a time, so the commit history follows the build.

| Strategy | How it works | Status |
|---|---|---|
| **Fixed-size** | Cut every N tokens with some overlap, ignoring sentence and paragraph boundaries. The naive baseline. | ✅ |
| **Recursive** | Split by size, but at natural boundaries first (paragraphs, then lines, then words). | ✅ |
| **Markdown / header-based** | Split at the document's headings, so each chunk is one section and keeps its heading path as metadata. | ✅ |
| **Semantic** | Split where the meaning changes, by comparing embeddings of neighbouring sentences. | ✅ |
| **Sentence-window** | Search single sentences for precise matches, but return each match with the sentences around it. | ✅ |
| **Hierarchical (parent-child)** | Search small child chunks, return the larger parent chunk they belong to. | ✅ |
| **Contextual** | An LLM writes a short description of each chunk, which is added to the chunk before embedding. | ✅ |
| **Proposition (agentic)** | An LLM rewrites the text into small standalone facts, and those facts are embedded. | ✅ |
| **Summary / multi-vector** | Search an LLM-written summary of each chunk, but return the original chunk text. | ✅ |
| **Late chunking** | Embed the whole document first with a long-context model, then cut the token vectors into chunks, so each chunk keeps the document's context. | ✅ (runs a local Hugging Face model, see below) |

## The documents

The corpus is the Microsoft Learn documentation for **Azure Service Bus** (about 145 markdown articles), taken from the public [MicrosoftDocs/azure-docs](https://github.com/MicrosoftDocs/azure-docs) repository. The docs are not included in this repository. Download them with:

```
python scripts/fetch_docs.py
```

This needs `git` on your PATH. It does a shallow, sparse clone and copies only the `.md` files of `articles/service-bus-messaging` into `data/service-bus-messaging/`. Re-running it does nothing if the docs are already there. To download a fresh copy, delete `data/service-bus-messaging/` first.

> **Note:** the docs are always fetched at their latest version. Microsoft updates these articles regularly, so the number of files, the chunks and the retrieval results can differ from the ones shown in this repository or in related posts.

## Quick test run

Each strategy script takes a `--dry` flag that runs on only the first 10 documents and keeps its results separate (`chroma_db/<strategy>_dry`, `reports/<strategy>_dry.json`):

```
python chunking_recursive.py --dry
```

Without the flag, the script runs on the full corpus.

## Late chunking runs its own model

Late chunking needs the embedding model's per-token vectors, and LM Studio's `/v1/embeddings` endpoint only returns one pooled vector per input. So `chunking_late.py` runs a long-context model (`jinaai/jina-embeddings-v2-base-en`, 8192 tokens) locally with `transformers` and `torch`, and it has its own Chroma collection and its own query embeddings. The packages are in `requirements.txt`; the model (a few hundred MB) is downloaded on first run:

```
pip install -r requirements.txt
python chunking_late.py --dry
```

Documents longer than the model's limit are processed in overlapping windows, and the report lists them. Because this strategy uses a different embedding model than the others, its scores are not directly comparable with theirs.

## License

[MIT](LICENSE)
