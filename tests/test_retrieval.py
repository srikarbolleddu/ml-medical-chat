"""Retrieval quality guards: if a rebuild breaks these, the index got worse."""

import json
from pathlib import Path

import numpy as np
import pytest

from app.retrieval import get_embedder, get_index

ROOT = Path(__file__).resolve().parents[1]


def test_embeddings_are_unit_length():
    vectors = get_embedder().embed(["gout", "a much longer sentence about blood sugar tests"])

    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)


def test_index_matches_its_manifest():
    manifest = json.loads((ROOT / "app" / "model_artifacts" / "manifest.json").read_text())

    assert len(get_index().chunks) == manifest["chunks"] == len(get_index().vectors)


def test_search_limits_passages_per_topic():
    hits = get_index().search(get_embedder().embed_query("gout"), k=6, per_topic=1)

    assert len({h.chunk["topic_id"] for h in hits}) == 6


@pytest.mark.parametrize(
    ("question", "topic"),
    [
        ("What does an A1C test measure?", "A1C"),
        ("Why does it burn when I pee?", "Urinary Tract Infections"),
        ("What causes a constant ringing in the ears?", "Tinnitus"),
    ],
)
def test_everyday_questions_find_the_right_topic(question, topic):
    hits = get_index().search(get_embedder().embed_query(question), k=4)

    assert topic in {h.chunk["title"] for h in hits}
