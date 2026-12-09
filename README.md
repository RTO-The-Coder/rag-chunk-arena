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

## Setup

You need Python, `git`, and [LM Studio](https://lmstudio.ai) running its local server (default `http://localhost:1234/v1`).

In LM Studio, download and load:

- `text-embedding-nomic-embed-text-v1.5@q8_0`, the embedding model for every strategy except late chunking.
- `mistralai/mistral-7b-instruct-v0.3`, the chat model for the three strategies that call an LLM (contextual, proposition, summary).

Then install the packages and fetch the documents (see above):

```
pip install -r requirements.txt
python scripts/fetch_docs.py
```

## Running

Each command runs from the project root.

| What | Command |
|---|---|
| Build one strategy | `python chunking_recursive.py` |
| Build all ten, one after another | `python run_all.py` |
| Ask every test question of every built strategy | `python query_all.py` |
| Compare all strategies (table, plus `reports/comparison.csv`) | `python compare_reports.py` |

Add `--dry` to any of them for a quick test on a few documents (details below). Build times on the full corpus vary a lot: most strategies take minutes, semantic about half an hour, and the three LLM-based ones (contextual, proposition, summary) can take hours. Their LLM answers are cached in `chroma_db/`, so an interrupted build resumes instead of starting over.

To change settings without editing code, set environment variables (PowerShell):

```
$env:CHAT_MODEL = "your-model"; python chunking_summary.py
```

Supported: `LM_STUDIO_URL`, `EMBED_MODEL`, `CHAT_MODEL`, `LATE_MODEL`, `LIMIT_DOCS`, `RUN_TAG`.

## Test questions

The questions live in `test_questions.json`, a list of `{"question": ..., "expected_source": ...}`. `expected_source` is the file in `data/service-bus-messaging/` that should answer the question. To add one, append an entry (check the file name exists), then run `python query_all.py` and `python compare_reports.py`. The compare table and CSV get one rank column per question. Each strategy build also runs the questions and stores them in its own report, so a build only knows the questions that existed when it ran; `query_all.py` always uses the current list.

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

## Results

Every strategy answers the same test question, *"how do I authenticate to Azure Service Bus?"*, over the same documents. The best document is `authenticate-application.md`; `disable-local-authentication.md` is the plausible look-alike.

| Strategy | Units stored | Avg tokens | Expected file ranked | Top result |
|---|---|---|---|---|
| Fixed-size | 957 | 421 | 1st | authenticate-application |
| Recursive | 1,346 | 268 | 1st | authenticate-application |
| Markdown | 1,563 | 246 | 2nd | service-bus-managed-service-identity |
| Semantic | 1,257 | 287 | 1st | authenticate-application |
| Sentence-window | 11,552 sentences | 30 | 3rd | disable-local-authentication |
| Hierarchical | 602 parents | 601 | 1st | authenticate-application |
| Contextual | 1,346 | 365 | 1st | authenticate-application |
| Proposition | 9,920 facts | 18 | 3rd | service-bus-migrate-azure-credentials |
| Summary | 1,346 | 268 | 1st | authenticate-application |
| Late chunking | 1,346 | 268 | 3rd | service-bus-authentication-and-authorization |

What to take from it:

- **It is one question.** This shows how each strategy handled this one query, not which is best overall.
- **Scores are not comparable between strategies**, and late chunking uses a different embedding model, so its scores are on another scale.
- **Strategies return different amounts of text.** Hierarchical returns parents of about 800 tokens, proposition returns single facts of 10-25 tokens, and the rest return 220-450 tokens. That changes what an LLM can answer from.
- **Sentence-window ranked the look-alike document first**, a reminder that a very specific match can land on the wrong topic.

Results depend on the version of the docs you fetch and on your local models, so expect your numbers to differ.

## License

[MIT](LICENSE)

Copyright (c) 2026 RTO-The-Coder
