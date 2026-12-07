"""
Shared configuration for all chunking strategy scripts.

LM Studio settings and run scope can be overridden with environment variables,
so you can change them without editing this file, e.g. (PowerShell):
    $env:LIMIT_DOCS = "10"; $env:RUN_TAG = "dry"; python chunking_recursive.py
"""

import os
import sys

LM_STUDIO_URL = os.environ.get("LM_STUDIO_URL", "http://localhost:1234/v1")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5@q8_0")

DOCS_DIR = (
    "./data/service-bus-messaging"  # .md files live here (see scripts/fetch_docs.py)
)
CHROMA_ROOT = "./chroma_db"  # each strategy gets its own subfolder/collection
REPORTS_DIR = "./reports"  # each strategy writes a JSON report here

LIMIT_DOCS = (
    int(os.environ.get("LIMIT_DOCS", "0")) or None
)  # 0/unset = full corpus; e.g. 10 for a dry run
RUN_TAG = os.environ.get(
    "RUN_TAG", ""
)  # "" = real run; e.g. "dry" keeps a dry run separate

# `python chunking_<name>.py --dry` = quick test run: 10 docs, separate "dry" store and report.
# Explicit LIMIT_DOCS / RUN_TAG environment variables still take priority.
if "--dry" in sys.argv:
    LIMIT_DOCS = LIMIT_DOCS or 10
    RUN_TAG = RUN_TAG or "dry"

CHUNK_SIZE = 450  # tokens, tiktoken cl100k_base
CHUNK_OVERLAP = 0
FIXED_CHUNK_OVERLAP = 50  # tokens, used only by chunking_fixed.py
SENTENCE_WINDOW_SIZE = 3  # sentences on each side of a hit (sentence-window strategy)
PARENT_CHUNK_SIZE = 1000  # tokens, hierarchical strategy (parents are returned)
CHILD_CHUNK_SIZE = 200  # tokens, hierarchical strategy (children are searched)

TOP_K = 4

# Late chunking (chunking_late.py) embeds with a local Hugging Face model, not LM Studio.
LATE_MODEL = os.environ.get("LATE_MODEL", "jinaai/jina-embeddings-v2-base-en")
# commit of the model's remote code (jinaai/jina-bert-implementation) that gets executed
LATE_CODE_REVISION = "f3ec4cf7de7e561007f27c9efc7148b0bd713f81"
LATE_MAX_TOKENS = 8192  # model context length; longer docs are processed in windows
LATE_WINDOW_OVERLAP = 512  # tokens shared by neighbouring windows of a long document

# Chat model for strategies that call an LLM. Use a non-reasoning model: reasoning
# models burn their token budget on <think> and return empty content.
CHAT_MODEL = os.environ.get("CHAT_MODEL", "mistralai/mistral-7b-instruct-v0.3")
CONTEXT_DOC_MAX_TOKENS = 6000  # max document tokens sent with each chunk (contextual)


TEST_QUERY = "how do I authenticate to Azure Service Bus?"
# expected best match within the corpus: authenticate-application.md
# plausible confusable (similar wording, different mechanism): disable-local-authentication.md
