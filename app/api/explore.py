"""Turn the index build's metrics into the ml-demo-kit/v1 `/explore` payload. Captions pull their
numbers from the report, so they can never disagree with the charts."""

from __future__ import annotations

from typing import Any


def build_explore(metrics: dict[str, Any]) -> dict[str, Any]:
    results = metrics["retrieval"]
    chosen = results[metrics["chosen"]]
    k = metrics["k"]
    size = metrics["chunk_size"]
    bm25 = results[f"Keywords (BM25), {size}-char chunks"]
    n = metrics["eval_questions"]
    misses = metrics["misses"]
    hit = f"hit@{k}"

    rows = [
        {
            "method": name,
            "hit1": row["hit@1"],
            "hitk": row[hit],
            "mrr": row["mrr"],
            "chunks": row["chunks"],
        }
        for name, row in results.items()
    ]
    return {
        "contract": "ml-demo-kit/v1",
        "headline": [
            {
                "label": f"Right topic in the top {k}",
                "value": chosen[hit],
                "format": "percent",
                "hint": f"{n} hand-written questions",
            },
            {
                "label": "Right topic ranked first",
                "value": chosen["hit@1"],
                "format": "percent",
                "hint": f"keywords alone: {bm25['hit@1']:.0%}",
            },
            {
                "label": "Health topics",
                "value": metrics["corpus"]["topics"],
                "format": "integer",
                "hint": "MedlinePlus summaries (public domain)",
            },
            {
                "label": "Passages indexed",
                "value": metrics["corpus"]["chunks"],
                "format": "integer",
                "hint": f"about {size} characters each",
            },
        ],
        "charts": [
            {
                "id": "retrieval",
                "kind": "table",
                "title": "Finding the right passage: embeddings vs keywords",
                "caption": (
                    f"Each of {n} questions, written in everyday words, is paired with the "
                    "MedlinePlus topics that answer it. Embeddings match meaning, not words: for "
                    "'Why does it burn when I pee?' they find Urinary Tract Infections, while "
                    "keyword search returns Gout and Eye Care. With "
                    f"{size}-character passages, embeddings put a right topic in the top {k} for "
                    f"{chosen[hit]:.0%} of questions vs {bm25[hit]:.0%} for keywords."
                ),
                "columns": [
                    {"key": "method", "label": "Retrieval"},
                    {"key": "hit1", "label": "Top 1", "format": "percent"},
                    {"key": "hitk", "label": f"Top {k}", "format": "percent"},
                    {"key": "mrr", "label": "MRR", "format": "number"},
                    {"key": "chunks", "label": "Passages", "format": "integer"},
                ],
                "rows": rows,
                "highlight": {"key": "method", "value": metrics["chosen"]},
            },
            {
                "id": "k",
                "kind": "bar",
                "title": "How many passages to give the model",
                "caption": (
                    "More passages raise the chance the answer is in there, but each one adds "
                    "text for the model to read and more room for an off-topic detour. "
                    f"The assistant uses {k}."
                ),
                "format": "percent",
                "items": [
                    {"label": f"Top {kk}", "value": chosen[f"hit@{kk}"]}
                    for kk in (1, 2, 4, 8)
                    if f"hit@{kk}" in chosen
                ],
            },
            {
                "id": "misses",
                "kind": "table",
                "title": f"Questions the chosen index misses in its top {k}",
                "caption": (
                    "Listed honestly. When retrieval misses, the assistant is told to say it "
                    "doesn't have the information rather than guess."
                    if misses
                    else f"Every evaluation question found a right topic in the top {k}."
                ),
                "columns": [
                    {"key": "question", "label": "Question"},
                    {"key": "expected", "label": "Expected topic"},
                    {"key": "retrieved", "label": "Retrieved instead"},
                ],
                "rows": [
                    {
                        "question": m["question"],
                        "expected": " / ".join(m["expected"]),
                        "retrieved": ", ".join(dict.fromkeys(m["retrieved"])),
                    }
                    for m in misses
                ],
            },
        ],
    }
