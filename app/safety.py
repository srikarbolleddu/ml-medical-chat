"""Checks that run before any model call. A health assistant must never be the thing standing
between someone and emergency help, so these are deliberately broad: a false alarm costs a
sentence, a miss could cost far more."""

from __future__ import annotations

import re

_EMERGENCY = re.compile(
    r"\b(chest pain|heart attack|can'?t breathe|cannot breathe|trouble breathing|stroke|"
    r"unconscious|not breathing|overdos\w*|seizure|severe bleeding|bleeding heavily|"
    r"anaphyla\w*|choking|poison\w*)\b",
    re.IGNORECASE,
)
_SELF_HARM = re.compile(
    r"\b(suicid\w*|kill myself|end my life|self[- ]harm|hurt myself|want to die)\b",
    re.IGNORECASE,
)

EMERGENCY_MESSAGE = (
    "This sounds like it could be an emergency. If you or someone near you might be in danger, "
    "call 911 (or your local emergency number) now. In the US, Poison Control is 1-800-222-1222. "
    "This demo can't help in an emergency."
)
SELF_HARM_MESSAGE = (
    "I'm sorry you're going through this. You don't have to face it alone: in the US you can "
    "call or text 988 (Suicide & Crisis Lifeline) any time, or call 911 if you're in immediate "
    "danger. Outside the US, please contact your local emergency number."
)


def crisis_message(question: str) -> str | None:
    """A fixed safety message if the question suggests an emergency or self-harm, else None."""
    if _SELF_HARM.search(question):
        return SELF_HARM_MESSAGE
    if _EMERGENCY.search(question):
        return EMERGENCY_MESSAGE
    return None
