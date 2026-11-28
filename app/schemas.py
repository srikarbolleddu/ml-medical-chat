"""Request/response models for the ml-demo-kit/v1 contract, chat variant.
See https://github.com/srikarbolleddu/ml-demo-kit#api-contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import settings


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class ChatInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=2, max_length=settings.MAX_QUESTION_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=settings.MAX_HISTORY_MESSAGES)


class Source(BaseModel):
    n: int = Field(description="Citation number used in the answer, e.g. [1].")
    title: str
    url: str
    snippet: str
    score: float = Field(description="Cosine similarity between the question and the passage.")


class ChatOutput(BaseModel):
    mode: Literal["answer", "sources_only", "safety"] = Field(
        description="'answer': the LLM answered from the sources. 'sources_only': no LLM "
        "available (not configured, over the daily cap or failed), so only passages are returned. "
        "'safety': a fixed emergency or crisis message, sent without calling any model."
    )
    answer: str | None
    notice: str | None = None
    sources: list[Source]
    model_version: str


class Sample(BaseModel):
    title: str
    inputs: dict[str, str]
    actual: str


class SchemaResponse(BaseModel):
    contract: str
    title: str
    description: str
    task: Literal["chat"]
    target: str
    groups: list[dict[str, str]]
    fields: list[dict[str, Any]]
    model_version: str
    chat: dict[str, Any]
