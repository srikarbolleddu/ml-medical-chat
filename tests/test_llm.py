import httpx
import pytest

from app import llm


def test_messages_number_the_excerpts_and_keep_history():
    passages = [
        {"title": "Gout", "url": "u1", "text": "Gout is..."},
        {"title": "Arthritis", "url": "u2", "text": "..."},
    ]

    messages = llm.build_messages(
        "Why does my toe hurt?", passages, [{"role": "user", "content": "hi"}]
    )

    assert messages[0]["role"] == "system" and "ONLY" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "hi"}
    assert "[1] Gout (u1)" in messages[-1]["content"] and "[2] Arthritis" in messages[-1]["content"]
    assert messages[-1]["content"].endswith("Question: Why does my toe hurt?")


def test_no_key_means_unavailable():
    with pytest.raises(llm.LLMUnavailableError):
        llm.complete([{"role": "user", "content": "x"}])


def test_completion_is_parsed(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    seen = {}

    def fake_post(url, headers, json, **_):
        seen.update(url=url, auth=headers["Authorization"], model=json["model"])
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": " Answer [1] "}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)

    assert llm.complete([{"role": "user", "content": "x"}]) == "Answer [1]"
    assert seen["auth"] == "Bearer test-key" and seen["url"].startswith("https://api.groq.com/")


def test_provider_errors_become_unavailable(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def failing(url, **_):
        return httpx.Response(503, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", failing)

    with pytest.raises(llm.LLMUnavailableError):
        llm.complete([{"role": "user", "content": "x"}])


def test_missing_ssm_parameter_means_no_key(monkeypatch):
    from botocore.exceptions import ClientError

    class FakeSSM:
        def get_parameter(self, **_):
            raise ClientError({"Error": {"Code": "ParameterNotFound"}}, "GetParameter")

    monkeypatch.setattr(
        llm.settings, "GROQ_API_KEY_PARAMETER", "/ml-medical-chat/prod/groq-api-key"
    )
    monkeypatch.setattr("boto3.client", lambda *_a, **_k: FakeSSM())

    assert llm.api_key() is None
