"""Build the retrieval index and measure it.

    uv run python training/build_index.py                     # newest MedlinePlus file
    uv run python training/build_index.py --xml path/to.xml   # a file you already have

1. Download MedlinePlus's health topics XML (published daily by NLM; topic summaries are public
   domain) and keep a snapshot of the parsed topics in data/topics.jsonl, so the index can be
   rebuilt from the repo alone after NLM rotates the file away.
2. Chunk the summaries at several sizes and embed them with bge-small-en-v1.5 (ONNX).
3. Score retrieval on eval/questions.json: 50 questions written by hand, in everyday words, each
   with the MedlinePlus topics that answer it. Compare against a BM25 keyword baseline.
4. Write the chosen index to app/model_artifacts/ and every number to reports/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.corpus import Topic, chunk_topic, parse_topics  # noqa: E402
from app.retrieval import Embedder, Index  # noqa: E402

DATA = ROOT / ".data"
SNAPSHOT = ROOT / "data" / "topics.jsonl"
QUESTIONS = ROOT / "eval" / "questions.json"
ARTIFACTS = ROOT / "app" / "model_artifacts"
REPORTS = ROOT / "reports"
CHUNK_SIZES = (400, 900, 2000)
KS = (1, 2, 4, 8)
CHOSEN_K = 4
INDEX_VERSION = "medlineplus-bge-small-v1"


def log(msg: str) -> None:
    print(msg, flush=True)


def download_latest() -> Path:
    DATA.mkdir(exist_ok=True)
    for back in range(7):
        day = date.today() - timedelta(days=back)
        path = DATA / f"mplus_topics_{day.isoformat()}.xml"
        if path.exists():
            return path
        url = f"https://medlineplus.gov/xml/mplus_topics_{day.isoformat()}.xml"
        try:
            with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 # nosec B310
                path.write_bytes(response.read())
            log(f"downloaded {url}")
            return path
        except OSError:
            continue
    raise SystemExit("no MedlinePlus topics file in the last week; pass --xml")


def write_snapshot(topics: list[Topic], source: str) -> None:
    SNAPSHOT.parent.mkdir(exist_ok=True)
    with SNAPSHOT.open("w") as out:
        out.write(
            json.dumps(
                {
                    "_source": source,
                    "_license": "Public domain (MedlinePlus "
                    "health topic summaries, U.S. National Library of Medicine)",
                }
            )
            + "\n"
        )
        for topic in topics:
            out.write(json.dumps(asdict(topic), ensure_ascii=False) + "\n")


def read_snapshot() -> list[Topic]:
    lines = SNAPSHOT.read_text().splitlines()[1:]
    return [Topic(**json.loads(line)) for line in lines]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def score_ranking(ranked: list[list[str]], expected: list[set[str]]) -> dict[str, float]:
    """hit@k: an answering topic is among the first k passages. MRR: 1/rank of the first one."""
    out = {}
    for k in KS:
        out[f"hit@{k}"] = float(
            np.mean([bool(set(r[:k]) & e) for r, e in zip(ranked, expected, strict=True)])
        )
    ranks = [
        next((i + 1 for i, t in enumerate(r) if t in e), None)
        for r, e in zip(ranked, expected, strict=True)
    ]
    out["mrr"] = float(np.mean([1 / r if r else 0.0 for r in ranks]))
    return {k: round(v, 4) for k, v in out.items()}


def dense_rankings(index: Index, query_vectors: np.ndarray, depth: int) -> list[list[str]]:
    return [[h.chunk["title"] for h in index.search(q, depth)] for q in query_vectors]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", type=Path, help="a MedlinePlus mplus_topics_*.xml file")
    parser.add_argument("--from-snapshot", action="store_true", help="rebuild from data/ only")
    args = parser.parse_args()

    if args.from_snapshot:
        topics = read_snapshot()
    else:
        xml = args.xml or download_latest()
        topics = parse_topics(xml)
        digest = hashlib.sha256(xml.read_bytes()).hexdigest()
        write_snapshot(topics, f"{xml.name} sha256={digest}")
    titles = {t.title for t in topics}
    log(f"{len(topics):,} English topics, {sum(len(t.text) for t in topics):,} characters")

    questions = json.loads(QUESTIONS.read_text())
    unknown = {t for q in questions for t in q["topics"]} - titles
    if unknown:
        raise SystemExit(f"eval questions name topics that don't exist: {sorted(unknown)}")
    expected = [set(q["topics"]) for q in questions]

    embedder = Embedder()
    query_vectors = np.stack([embedder.embed_query(q["q"]) for q in questions])

    results: dict[str, dict] = {}
    indexes: dict[int, Index] = {}
    for size in CHUNK_SIZES:
        chunks = [c.to_dict() for t in topics for c in chunk_topic(t, size)]
        log(f"chunk size {size}: {len(chunks):,} chunks; embedding…")
        vectors = np.concatenate(
            [
                embedder.embed([c["text"] for c in chunks[i : i + 32]])
                for i in range(0, len(chunks), 32)
            ]
        )
        index = Index(vectors, chunks)
        indexes[size] = index
        ranked = dense_rankings(index, query_vectors, max(KS))
        results[f"Embeddings, {size}-char chunks"] = {
            "method": "embeddings",
            "chunk_size": size,
            "chunks": len(chunks),
            **score_ranking(ranked, expected),
        }

        # Keyword baseline on the same chunks.
        bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        bm_ranked = []
        for q in questions:
            scores = bm25.get_scores(tokenize(q["q"]))
            order, seen, titles_ranked = np.argsort(-scores), {}, []
            for i in order:
                title = chunks[i]["title"]
                if seen.get(title, 0) >= 2:
                    continue
                seen[title] = seen.get(title, 0) + 1
                titles_ranked.append(title)
                if len(titles_ranked) == max(KS):
                    break
            bm_ranked.append(titles_ranked)
        results[f"Keywords (BM25), {size}-char chunks"] = {
            "method": "bm25",
            "chunk_size": size,
            "chunks": len(chunks),
            **score_ranking(bm_ranked, expected),
        }
        dense_hit = results[f"Embeddings, {size}-char chunks"][f"hit@{CHOSEN_K}"]
        bm25_hit = results[f"Keywords (BM25), {size}-char chunks"][f"hit@{CHOSEN_K}"]
        log(f"    embeddings hit@{CHOSEN_K} {dense_hit:.2f} · BM25 hit@{CHOSEN_K} {bm25_hit:.2f}")

    dense = {k: v for k, v in results.items() if v["method"] == "embeddings"}
    chosen_name = max(dense, key=lambda k: (dense[k][f"hit@{CHOSEN_K}"], dense[k]["mrr"]))
    chosen_size = dense[chosen_name]["chunk_size"]
    index = indexes[chosen_size]
    log(f"chosen: {chosen_name}")

    # Per-question detail for the chosen index: which questions it misses, honestly listed.
    ranked = dense_rankings(index, query_vectors, CHOSEN_K)
    misses = [
        {"question": q["q"], "expected": q["topics"], "retrieved": r}
        for q, r, e in zip(questions, ranked, expected, strict=True)
        if not set(r) & e
    ]

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    np.save(ARTIFACTS / "index.npy", index.vectors.astype(np.float32))
    (ARTIFACTS / "chunks.json").write_text(json.dumps(index.chunks, ensure_ascii=False))
    metrics = {
        "index_version": INDEX_VERSION,
        "corpus": {
            "source": SNAPSHOT.read_text().splitlines()[0],
            "topics": len(topics),
            "characters": sum(len(t.text) for t in topics),
            "chunks": len(index.chunks),
        },
        "eval_questions": len(questions),
        "chosen": chosen_name,
        "chunk_size": chosen_size,
        "k": CHOSEN_K,
        "retrieval": results,
        "misses": misses,
        "embedder": "BAAI/bge-small-en-v1.5 (ONNX, MIT licence)",
    }
    manifest = {
        "index_version": INDEX_VERSION,
        "chunks": len(index.chunks),
        "dimensions": int(index.vectors.shape[1]),
        "index_sha256": hashlib.sha256((ARTIFACTS / "index.npy").read_bytes()).hexdigest(),
    }
    for path in (REPORTS / "metrics.json", ARTIFACTS / "metrics.json"):
        path.write_text(json.dumps(metrics, indent=2) + "\n")
    (ARTIFACTS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(
        json.dumps(
            {k: {m: v[m] for m in ("hit@1", "hit@4", "mrr")} for k, v in results.items()}, indent=1
        )
    )
    log(f"misses at k={CHOSEN_K}: {len(misses)}")


if __name__ == "__main__":
    main()
