# rag-chunk-arena

Comparing RAG chunking strategies on the same set of documents, fully local (LM Studio + Chroma).

RAG (Retrieval-Augmented Generation) in one line: chunk the documents, embed the chunks, store them, retrieve the ones closest to a question, then give them to an LLM to answer. How you cut the documents into chunks decides what can be found, so this project puts several chunking strategies side by side and runs the same query against each:

- **recursive**: split by size using natural boundaries (paragraphs, lines, words)
- **semantic**: split where the meaning changes, using embeddings
- **hierarchical**: small child chunks are searched, larger parent chunks are returned
- **contextual**: an LLM describes each chunk before it is embedded

The strategies are added to this repository one commit at a time. The commit history follows the build.

## The documents

The corpus is the Microsoft Learn documentation for **Azure Service Bus** (about 145 markdown articles), taken from the public [MicrosoftDocs/azure-docs](https://github.com/MicrosoftDocs/azure-docs) repository. The docs are not included in this repository. Download them with:

```
python scripts/fetch_docs.py
```

This needs `git` on your PATH. It does a shallow, sparse clone and copies only the `.md` files of `articles/service-bus-messaging` into `data/service-bus-messaging/`. Re-running it does nothing if the docs are already there. To download a fresh copy, delete `data/service-bus-messaging/` first.

> **Note:** the docs are always fetched at their latest version. Microsoft updates these articles regularly, so the number of files, the chunks and the retrieval results can differ from the ones shown in this repository or in related posts.

## License

[MIT](LICENSE)
