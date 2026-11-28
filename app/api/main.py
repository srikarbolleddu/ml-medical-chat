import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from app.api.explore import build_explore
from app.assistant import ask, model_version
from app.core.config import settings
from app.schemas import ChatInput, ChatOutput, Sample, SchemaResponse

ARTIFACTS = Path(__file__).resolve().parents[1] / "model_artifacts"

DISCLAIMER = (
    "General health information from MedlinePlus, not medical advice. It can be wrong or "
    "incomplete. For your own situation, talk to a doctor or pharmacist. In an emergency, call 911."
)

SUGGESTED = [
    "What does an A1C test measure?",
    "How can I tell a cold from the flu?",
    "What are early signs of dehydration?",
    "Who should get a shingles vaccine?",
    "What helps with lower back pain?",
    "What is the difference between hepatitis A and B?",
]

api_router = APIRouter()


@lru_cache(maxsize=1)
def _metrics() -> dict[str, Any]:
    return json.loads((ARTIFACTS / "metrics.json").read_text())


@api_router.get("/schema", response_model=SchemaResponse, tags=["demo"])
def schema() -> dict[str, Any]:
    """What the chat demo accepts, plus its disclaimer."""
    return {
        "contract": "ml-demo-kit/v1",
        "title": "Ask a health question",
        "description": (
            "Answers come only from MedlinePlus, the U.S. National Library of Medicine's "
            "consumer health encyclopedia, with numbered links to every passage used."
        ),
        "task": "chat",
        "target": "answer",
        "groups": [],
        "fields": [],
        "model_version": model_version(),
        "chat": {
            "disclaimer": DISCLAIMER,
            "max_question_chars": settings.MAX_QUESTION_CHARS,
            "max_history_messages": settings.MAX_HISTORY_MESSAGES,
            "placeholder": "e.g. What are the symptoms of iron deficiency?",
        },
    }


@api_router.get("/samples", response_model=list[Sample], tags=["demo"])
def samples() -> list[dict[str, Any]]:
    """Suggested questions for one-click demo inputs."""
    return [{"title": q, "inputs": {"question": q}, "actual": ""} for q in SUGGESTED]


@api_router.get("/explore", tags=["demo"])
def explore() -> dict[str, Any]:
    """Precomputed chart specs for the interactive Explore panel (ml-demo-kit/v1)."""
    return build_explore(_metrics())


@api_router.post("/chat", response_model=ChatOutput, tags=["demo"])
def chat(payload: ChatInput) -> dict[str, Any]:
    """A cited answer from MedlinePlus passages (or the passages alone if no LLM is available)."""
    history = [t.model_dump() for t in payload.history]
    return ask(payload.question, history)
