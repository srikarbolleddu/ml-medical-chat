import pytest

from app.safety import EMERGENCY_MESSAGE, SELF_HARM_MESSAGE, crisis_message


@pytest.mark.parametrize(
    "question",
    [
        "I have crushing chest pain",
        "my dad can't breathe",
        "I think she overdosed",
        "signs of a stroke now",
    ],
)
def test_emergencies_get_the_emergency_message(question):
    assert crisis_message(question) == EMERGENCY_MESSAGE


@pytest.mark.parametrize("question", ["I want to kill myself", "thinking about suicide"])
def test_self_harm_gets_the_crisis_line(question):
    assert crisis_message(question) == SELF_HARM_MESSAGE


def test_ordinary_questions_pass_through():
    assert crisis_message("What does an A1C test measure?") is None
