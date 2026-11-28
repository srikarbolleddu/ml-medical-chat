"""Question in, grounded answer out: safety check -> retrieve -> LLM (or sources only)."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Any

from app.core.config import settings
from app.llm import LLMUnavailableError, build_messages, complete
from app.retrieval import get_embedder, get_index
from app.safety import crisis_message

INDEX_VERSION = "medlineplus-bge-small-v1"
SNIPPET_CHARS = 280


class DailyCap:
    """Answers per UTC day in this instance. Best effort: the hard limits are API Gateway's
    throttle and Groq's own free-tier quota, which simply refuses (never bills) past its limit."""

    def __init__(self) -> None:
        self._day = ""
        self._count = 0
        self._lock = threading.Lock()

    def take(self, limit: int) -> bool:
        today = datetime.now(UTC).date().isoformat()
        with self._lock:
            if today != self._day:
                self._day, self._count = today, 0
            if self._count >= limit:
                return False
            self._count += 1
            return True


daily_cap = DailyCap()


def _snippet(text: str) -> str:
    """The passage without its title line, as one readable line: list items joined with "; "."""
    body = text.split("\n\n", 1)[-1]
    lines = [line.strip().removeprefix("- ").rstrip(".:;") for line in body.splitlines()]
    body = "; ".join(line for line in lines if line)
    return body if len(body) <= SNIPPET_CHARS else body[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"


def model_version() -> str:
    return f"{INDEX_VERSION} + {settings.GROQ_MODEL}"


def ask(question: str, history: list[dict[str, str]]) -> dict[str, Any]:
    if message := crisis_message(question):
        return {
            "mode": "safety",
            "answer": message,
            "notice": None,
            "sources": [],
            "model_version": model_version(),
        }

    hits = get_index().search(get_embedder().embed_query(question), settings.TOP_K)
    passages = [h.chunk for h in hits]
    sources = [
        {
            "n": i,
            "title": h.chunk["title"],
            "url": h.chunk["url"],
            "snippet": _snippet(h.chunk["text"]),
            "score": round(h.score, 3),
        }
        for i, h in enumerate(hits, 1)
    ]
    result = {"sources": sources, "model_version": model_version()}

    if not daily_cap.take(settings.DAILY_ANSWER_CAP):
        notice = "The demo's daily answer limit is used up. Here are the passages it would use."
        return {**result, "mode": "sources_only", "answer": None, "notice": notice}
    try:
        answer = complete(build_messages(question, passages, history))
    except LLMUnavailableError:
        notice = (
            "The language model isn't available right now, so here are the MedlinePlus passages "
            "it would answer from."
        )
        return {**result, "mode": "sources_only", "answer": None, "notice": notice}
    return {**result, "mode": "answer", "answer": answer, "notice": None}
