import pytest

from app.common.config import Settings
from app.query import llm as llm_module
from app.query.llm import GeminiLLM, LLMError, OpenRouterLLM, make_llm
from tests.fakes import FakeResponse, FakeSession

GEMINI_OK = {"candidates": [{"content": {"parts": [{"text": "Relay faulty [WO-0071]."}]},
                             "finishReason": "STOP"}]}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)


def test_gemini_request_shape_and_parsing():
    session = FakeSession([FakeResponse(200, GEMINI_OK)])
    llm = GeminiLLM("KEY", "some-flash-model", session=session)
    assert llm.generate("SYSTEM", "USER") == "Relay faulty [WO-0071]."
    call = session.calls[0]
    assert call["url"].endswith("/models/some-flash-model:generateContent")
    assert call["headers"]["x-goog-api-key"] == "KEY"
    assert "KEY" not in call["url"]                     # key never in the URL (it gets logged)
    assert call["json"]["systemInstruction"]["parts"][0]["text"] == "SYSTEM"
    assert call["json"]["contents"][0]["parts"][0]["text"] == "USER"
    assert call["json"]["generationConfig"]["temperature"] == 0


def test_gemini_skips_thought_parts():
    payload = {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True},
                                                     {"text": "Answer."}]}}]}
    llm = GeminiLLM("KEY", "m", session=FakeSession([FakeResponse(200, payload)]))
    assert llm.generate("s", "u") == "Answer."


def test_gemini_blocked_prompt_raises():
    payload = {"promptFeedback": {"blockReason": "SAFETY"}}
    llm = GeminiLLM("KEY", "m", session=FakeSession([FakeResponse(200, payload)]))
    with pytest.raises(LLMError, match="SAFETY"):
        llm.generate("s", "u")


def test_retries_on_rate_limit_then_succeeds():
    session = FakeSession([FakeResponse(429, headers={"Retry-After": "1"}),
                           FakeResponse(503), FakeResponse(200, GEMINI_OK)])
    llm = GeminiLLM("KEY", "m", session=session)
    assert llm.generate("s", "u").startswith("Relay")
    assert len(session.calls) == 3


def test_gives_up_after_max_attempts():
    session = FakeSession([FakeResponse(429)] * 4)
    llm = GeminiLLM("KEY", "m", session=session, max_attempts=4)
    with pytest.raises(LLMError, match="429"):
        llm.generate("s", "u")


def test_client_error_is_not_retried():
    session = FakeSession([FakeResponse(400, {"error": "bad model"})])
    with pytest.raises(LLMError, match="400"):
        GeminiLLM("KEY", "m", session=session).generate("s", "u")
    assert len(session.calls) == 1


def test_openrouter_request_shape_and_parsing():
    payload = {"choices": [{"message": {"content": " Answer [MAN-COMP]. "}}]}
    session = FakeSession([FakeResponse(200, payload)])
    llm = OpenRouterLLM("ORKEY", "vendor/model:free", session=session)
    assert llm.generate("SYSTEM", "USER") == "Answer [MAN-COMP]."
    call = session.calls[0]
    assert call["headers"]["Authorization"] == "Bearer ORKEY"
    assert call["json"]["model"] == "vendor/model:free"
    assert call["json"]["messages"][0] == {"role": "system", "content": "SYSTEM"}


def test_missing_key_or_model_fails_fast():
    with pytest.raises(LLMError):
        GeminiLLM("", "m")
    with pytest.raises(LLMError):
        OpenRouterLLM("k", "")


def test_make_llm_picks_provider():
    s = Settings(database_url="x", llm_provider="openrouter",
                 openrouter_api_key="k", openrouter_model="m")
    assert isinstance(make_llm(s), OpenRouterLLM)
    with pytest.raises(LLMError, match="Unknown"):
        make_llm(Settings(database_url="x", llm_provider="other"))
