"""Embed questions with bge-small (ONNX) and find the closest MedlinePlus passages.

The index is a plain matrix of unit vectors, so search is one matrix-vector product: no vector
database to run or pay for, and it fits in the Lambda image."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ARTIFACTS = Path(__file__).parent / "model_artifacts"
EMBEDDER_DIR = ARTIFACTS / "embedder"
# bge v1.5's recommended instruction for short queries searching longer passages.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_TOKENS = 512


class Embedder:
    def __init__(self, directory: Path = EMBEDDER_DIR) -> None:
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 0
        self.session = ort.InferenceSession(
            str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def embed(self, texts: list[str]) -> np.ndarray:
        """Unit-length CLS embeddings, float32, shape (len(texts), 384)."""
        encodings = self.tokenizer.encode_batch(texts)
        feed = {
            "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
        }
        outputs = self.session.run(None, {k: v for k, v in feed.items() if k in self.input_names})
        hidden = np.asarray(outputs[0])
        cls = hidden[:, 0, :]
        return (cls / np.linalg.norm(cls, axis=1, keepdims=True)).astype(np.float32)

    def embed_query(self, question: str) -> np.ndarray:
        return self.embed([QUERY_PREFIX + question])[0]


@dataclass(frozen=True)
class Hit:
    chunk: dict[str, Any]
    score: float


class Index:
    def __init__(self, vectors: np.ndarray, chunks: list[dict[str, Any]]) -> None:
        if len(vectors) != len(chunks):
            raise ValueError("index vectors and chunks are out of step")
        self.vectors = vectors.astype(np.float32)
        self.chunks = chunks

    @classmethod
    def load(cls, directory: Path = ARTIFACTS) -> Index:
        vectors = np.load(directory / "index.npy")
        chunks = json.loads((directory / "chunks.json").read_text())
        return cls(vectors, chunks)

    def search(self, query_vector: np.ndarray, k: int, per_topic: int = 2) -> list[Hit]:
        """Top-k passages, at most `per_topic` from one topic so answers can draw on several."""
        scores = self.vectors @ query_vector
        hits: list[Hit] = []
        taken: dict[str, int] = {}
        for i in np.argsort(-scores):
            topic = self.chunks[i]["topic_id"]
            if taken.get(topic, 0) >= per_topic:
                continue
            taken[topic] = taken.get(topic, 0) + 1
            hits.append(Hit(self.chunks[i], float(scores[i])))
            if len(hits) == k:
                break
        return hits


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()


@lru_cache(maxsize=1)
def get_index() -> Index:
    return Index.load()
