"""MedlinePlus health topics -> clean text -> retrieval chunks. Used by the index build (training)
and by tests; the live API only reads the chunks this produces."""

from __future__ import annotations

import html
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from defusedxml import ElementTree as SafeET

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class Topic:
    id: str
    title: str
    url: str
    also_called: list[str]
    groups: list[str]
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    topic_id: str
    title: str
    url: str
    text: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def html_to_text(fragment: str) -> str:
    """MedlinePlus summaries are small HTML fragments (<p>, <ul>, <a>). Keep paragraph breaks and
    list items, drop tags and entities."""
    text = re.sub(r"(?i)</p>|<br\s*/?>|</h\d>", "\n\n", fragment)
    text = re.sub(r"(?i)<li[^>]*>", "\n- ", text)
    text = html.unescape(_TAG.sub("", text))
    lines = [_SPACE.sub(" ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def parse_topics(path: Path) -> list[Topic]:
    # defusedxml refuses entity-expansion and external-entity tricks, even in a trusted file.
    root = SafeET.parse(path).getroot()
    topics = []
    for node in root.findall("health-topic"):
        if node.get("language") != "English":
            continue
        text = html_to_text(node.findtext("full-summary") or "")
        if not text:
            continue
        topics.append(
            Topic(
                id=node.get("id", ""),
                title=node.get("title", ""),
                url=node.get("url", ""),
                also_called=[a.text or "" for a in node.findall("also-called") if a.text],
                groups=[g.text or "" for g in node.findall("group") if g.text],
                text=text,
            )
        )
    return sorted(topics, key=lambda t: t.title.lower())


def chunk_topic(topic: Topic, size: int, overlap: int = 1) -> list[Chunk]:
    """Split on paragraphs, packing them into chunks of about `size` characters, repeating the
    last `overlap` paragraphs at the start of the next chunk so no idea is cut off from its
    context. Each chunk starts with the topic title, which is what makes "it" and "this condition"
    in a paragraph retrievable."""
    paragraphs = [p for p in topic.text.split("\n\n") if p.strip()]
    chunks: list[list[str]] = []
    current: list[str] = []
    for paragraph in paragraphs:
        if current and sum(len(p) for p in current) + len(paragraph) > size:
            chunks.append(current)
            current = current[-overlap:] if overlap else []
        current.append(paragraph)
    if current:  # always holds at least one paragraph not yet in a chunk
        chunks.append(current)
    heading = topic.title + (
        f" (also called {', '.join(topic.also_called)})" if topic.also_called else ""
    )
    return [
        Chunk(
            id=f"{topic.id}-{i}",
            topic_id=topic.id,
            title=topic.title,
            url=topic.url,
            text=f"{heading}\n\n" + "\n\n".join(parts),
        )
        for i, parts in enumerate(chunks)
    ]
