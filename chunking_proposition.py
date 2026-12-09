"""
chunking_proposition.py — Proposition (agentic) chunking.
An LLM rewrites each 450-token passage into small, self-contained facts
("propositions": pronouns resolved, understandable on their own). Those facts are
embedded and retrieved; each one keeps its source passage in metadata so the
report and the UI can show both.

Frontmatter is stripped, then each doc is split with the recursive splitter. The
prompt gets the document title and nearest heading as context (not stored), so
"this role" can be resolved. The reply is parsed defensively (code fences, prose
around the JSON); a failed parse is retried once, then the passage itself is
stored instead and counted as a fallback. A valid empty list for a passage with no
real prose (image directives, INCLUDE stubs, link lists) is skipped, not a failure.

Results are cached in chroma_db/proposition_cache.jsonl (shared helpers in
common.py), so a crash or a re-run does not repeat LLM calls. The run aborts early
if the fallback rate is clearly too high, so a bad prompt does not burn a whole night.

The --dry run uses DRY_DOCS docs spread across the corpus plus a few hard cases
(code, tables, stubs, the largest file, the test-query target).

Indexes into chroma_db/proposition and writes reports/proposition.json.
Exports search(store, query, k) for the runners and the UI.
Run: python chunking_proposition.py   (or --dry)
"""

import json
import os
import re
import sys
import time

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

import config
from common import (
    add_chunks,
    append_cache,
    cache_key,
    chunk_stats,
    get_chat_model,
    get_recursive_splitter,
    load_cache,
    load_docs,
    open_store,
    run_retrieval_tests,
    stats,
    strategy_name,
    write_report,
)

DRY_DOCS = 30  # docs in a --dry run (spread through the corpus)
ALWAYS_IN_DRY = (  # hard cases that must be in every dry run
    "service-bus-amqp-protocol-guide.md",  # largest file
    "service-bus-filter-examples.md",  # code heavy
    "message-sessions.md",  # tables + callouts
    "service-bus-federation-configuration.md",  # INCLUDE-only stub
    "common-limits.md",  # from includes/
    "authenticate-application.md",  # test query target
)
MAX_PER_PASSAGE = 30  # cap on propositions kept from one passage
MAX_OUTPUT_TOKENS = 1500  # generation limit per call
ABORT_AFTER = 30  # LLM-called passages before the fallback rate is checked
ABORT_FALLBACK_RATE = 0.20  # abort the run above this fallback rate
NUM_SAMPLES = 5
MIN_WORDS = 5  # propositions shorter than this are dropped
PROMPT_VERSION = "v2"  # bump to invalidate the cache when the prompt changes
CACHE_PATH = os.path.join(config.CHROMA_ROOT, "proposition_cache.jsonl")

PROMPT = ChatPromptTemplate.from_template(
    "Break the passage below into propositions: short, self-contained factual "
    "statements.\n\n"
    "Rules:\n"
    "- Each proposition states ONE fact and must be understandable on its own, "
    "by someone who has not seen the passage.\n"
    '- A proposition must NEVER contain unresolved references such as "it", "this", '
    '"they", "these", "the above" or "the following". Replace each with the full '
    'name it refers to (e.g. write "Azure Service Bus", not "it"). Use the '
    "document title and section for context.\n"
    "- Use only facts stated in the passage. Do not add anything from outside it.\n"
    "- Keep names, commands, code identifiers, numbers and values exactly as "
    "written, including quote characters.\n"
    "- Never include URLs or markdown links; keep only the link text.\n"
    "- Do not restate code line by line. For a code sample, write at most a few "
    'propositions saying what the code does (e.g. "The C# sample sends orders to a '
    'Service Bus topic using ServiceBusSender"). If a passage is only a code '
    "fragment with no meaning on its own, reply [].\n"
    "- Skip images, link lists and navigation text.\n"
    "- Reply with ONLY a JSON array of strings, no other text. "
    "If the passage has no facts, reply [].\n\n"
    "Document: {title}\n"
    "Section: {section}\n\n"
    "Passage:\n<passage>\n{passage}\n</passage>\n\n"
    "JSON array:"
)

FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
DIRECTIVE = re.compile(r"^:::.*$|\[!INCLUDE[^\]]*\]\([^)]*\)", re.MULTILINE)
CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
DANGLING = re.compile(
    r"^(?:it|its|this|that|these|those|they|their|them|he|she|there"
    r"|the above|the following)\b",
    re.IGNORECASE,
)
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


def parse_propositions(raw: str):
    """Return a list of strings parsed from a model reply, or None if unparseable."""
    text = (raw or "").strip()
    fenced = FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list):
        return None
    return [s.strip() for s in data if isinstance(s, str) and s.strip()]


def keep_proposition(fact: str) -> bool:
    """False for fragments that cannot stand alone: too short or starting with a dangling reference."""
    return len(fact.split()) >= MIN_WORDS and not DANGLING.match(fact)


def has_prose(passage: str) -> bool:
    """True if the passage holds real prose once directives, code and links are removed."""
    text = DIRECTIVE.sub("", CODE_BLOCK.sub("", passage))
    text = LINK.sub(r"\1", text)
    text = re.sub(r"^\s*(?:#+|[-*+]|\d+\.|>|\|).*$", "", text, flags=re.MULTILINE)
    return len(text.split()) >= 15


def title_of(doc) -> str:
    match = HEADING.search(doc.page_content)
    return match.group(2) if match else os.path.basename(doc.metadata.get("source", ""))


def section_of(doc_text: str, passage: str) -> str:
    """Nearest heading above the passage, or '' if it cannot be located."""
    pos = doc_text.find(passage[:200])
    if pos < 0:
        return ""
    headings = [m.group(2) for m in HEADING.finditer(doc_text[:pos])]
    return headings[-1] if headings else ""


def propose(chat_model, doc, passage: str):
    """Ask the model for propositions. Returns (list | None, retries_used)."""
    prompt = PROMPT.invoke(
        {
            "title": title_of(doc),
            "section": section_of(doc.page_content, passage) or "(start of document)",
            "passage": LINK.sub(r"\1", passage),  # model sees link text, not URLs
        }
    )
    for attempt in range(2):  # first try + one retry
        reply = chat_model.invoke(prompt).content
        parsed = parse_propositions(reply)
        if parsed is not None:
            return parsed, attempt, reply
    return None, 1, reply


def search(store, query: str, k: int = config.TOP_K) -> list:
    """Propositions closest to the query, each with its full source passage."""
    found = store.similarity_search_with_relevance_scores(query, k=k)
    return [
        {
            "rank": i + 1,
            "source": doc.metadata.get("source", "unknown"),
            "score": round(score, 4),
            "text": doc.page_content,
            "passage_text": doc.metadata.get("passage_text", ""),
            "fallback": bool(doc.metadata.get("fallback", False)),
        }
        for i, (doc, score) in enumerate(found)
    ]


def main():
    print("=== PROPOSITION CHUNKING ===")
    strategy = strategy_name("proposition")
    print(f"Chat model: {config.CHAT_MODEL}")

    dry = "--dry" in sys.argv
    if dry and not os.environ.get("LIMIT_DOCS"):
        config.LIMIT_DOCS = DRY_DOCS
    documents = load_docs(strip=True, spread=dry, always=ALWAYS_IN_DRY if dry else ())
    splitter = get_recursive_splitter()
    chat_model = get_chat_model().bind(max_tokens=MAX_OUTPUT_TOKENS)

    os.makedirs(config.CHROMA_ROOT, exist_ok=True)
    cache = load_cache(CACHE_PATH, "propositions")
    print(f"Cache: {len(cache)} entries in {CACHE_PATH}", flush=True)

    props = []  # Documents to embed
    passages = []  # (source, index, text, propositions | None for fallback)
    counts = {
        "passages": 0,
        "cache_hits": 0,
        "llm_calls": 0,
        "retried_ok": 0,
        "fallback": 0,
        "empty_skipped": 0,
        "capped": 0,
        "filtered_propositions": 0,
    }
    fallback_sources = []
    started = time.time()

    with open(CACHE_PATH, "a", encoding="utf-8") as cache_file:
        for d, doc in enumerate(documents, start=1):
            source = doc.metadata.get("source")
            for p, passage in enumerate(splitter.split_documents([doc])):
                text = passage.page_content
                counts["passages"] += 1
                key = cache_key(source, text, config.CHAT_MODEL, PROMPT_VERSION)
                result = None
                if key in cache:
                    result = cache[key]
                    counts["cache_hits"] += 1
                else:
                    counts["llm_calls"] += 1
                    result, retries, reply = propose(chat_model, doc, text)
                    if result is not None:
                        counts["retried_ok"] += retries
                        append_cache(cache_file, key, "propositions", result)
                        cache[key] = result
                    else:
                        print(
                            f"  WARNING: unparseable reply for {source} passage {p}: "
                            f"{(reply or '')[:150]!r}",
                            flush=True,
                        )

                if result:
                    kept = [f for f in result if keep_proposition(f)]
                    counts["filtered_propositions"] += len(result) - len(kept)
                    result = kept
                if result is not None and not result and not has_prose(text):
                    counts["empty_skipped"] += 1  # nothing worth embedding
                    passages.append((source, p, text, []))
                    continue
                if not result:  # unparseable, or empty for a passage that has prose
                    counts["fallback"] += 1
                    fallback_sources.append(f"{source} #{p}")
                    props.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": source,
                                "passage_index": p,
                                "passage_text": text,
                                "fallback": True,
                            },
                        )
                    )
                    passages.append((source, p, text, None))
                else:
                    if len(result) > MAX_PER_PASSAGE:
                        counts["capped"] += 1
                        result = result[:MAX_PER_PASSAGE]
                    for fact in result:
                        props.append(
                            Document(
                                page_content=fact,
                                metadata={
                                    "source": source,
                                    "passage_index": p,
                                    "passage_text": text,
                                },
                            )
                        )
                    passages.append((source, p, text, result))

                called = counts["llm_calls"]
                if (
                    called >= ABORT_AFTER
                    and counts["fallback"] / called > ABORT_FALLBACK_RATE
                ):
                    raise SystemExit(
                        f"ABORT: {counts['fallback']} fallbacks in {called} LLM calls "
                        f"(> {ABORT_FALLBACK_RATE:.0%}). Last offender: {source} passage {p}.\n"
                        f"Passage:\n{text[:600]}\nFix the prompt/parser, bump PROMPT_VERSION, re-run."
                    )
            print(
                f"  [{d}/{len(documents)}] {source}: passages so far {counts['passages']}, "
                f"propositions {len(props)}, fallbacks {counts['fallback']}, "
                f"empty {counts['empty_skipped']}, retried {counts['retried_ok']}, "
                f"cache hits {counts['cache_hits']}, {time.time() - started:.0f}s",
                flush=True,
            )

    llm_seconds = time.time() - started
    print(
        f"\nPassages: {counts['passages']}; propositions: {len(props)}; "
        f"fallbacks: {counts['fallback']}; skipped empty: {counts['empty_skipped']}",
        flush=True,
    )
    print(f"Embedding and storing {len(props)} propositions ...", flush=True)
    store = open_store(strategy, fresh=True)
    add_chunks(store, props, batch_size=50)

    tests = run_retrieval_tests(
        lambda q: search(store, q),
        show=lambda r: print(
            f"  #{r['rank']} {r['source']} (score={r['score']}): {r['text'][:100]}"
        ),
    )

    stat_chunks = [d for d in props if not d.metadata.get("fallback")]
    s = stats(stat_chunks, "propositions")
    step = max(1, len(passages) // NUM_SAMPLES)
    samples = [
        {
            "source": src,
            "passage_index": idx,
            "passage_text": text,
            "propositions": result,
            "fallback": result is None,
        }
        for src, idx, text, result in passages[::step][:NUM_SAMPLES]
    ]
    n_passages_with_props = sum(1 for _, _, _, r in passages if r)
    write_report(
        strategy,
        {
            "strategy": strategy,
            "chat_model": config.CHAT_MODEL,
            "prompt_version": PROMPT_VERSION,
            "docs": len(documents),
            "passage_count": counts["passages"],
            "proposition_count": len(stat_chunks),
            "avg_propositions_per_passage": round(
                len(stat_chunks) / max(1, n_passages_with_props), 2
            ),
            "fallback_count": counts["fallback"],
            "failures": {
                **{k: v for k, v in counts.items() if k != "passages"},
                "fallback_sources": fallback_sources[:50],
            },
            "llm_seconds": round(llm_seconds, 1),
            "proposition_stats": s,
            **s,
            "retrieval_tests": tests,
            "samples": samples,
        },
    )
    print("\nDONE. Read the samples in the report: are the propositions standalone and faithful?")


if __name__ == "__main__":
    main()
