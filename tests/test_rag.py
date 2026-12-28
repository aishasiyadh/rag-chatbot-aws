from app.common.config import Settings
from app.query.prompt import IDK_ANSWER, SYSTEM_PROMPT, build_user_prompt
from app.query.rag import MAX_QUESTION_CHARS, answer_question, extract_citations, is_refusal
from app.query.retriever import RetrievedChunk
from tests.fakes import FakeLLM

CHUNKS = [
    RetrievedChunk("WO-0071", 0, "[WO-0071] relay replaced", 0.82),
    RetrievedChunk("MAN-COMP", 1, "[MAN-COMP] overload trips", 0.74),
]
SETTINGS = Settings(database_url="unused", top_k=5)


def fixed_retriever(chunks):
    calls = []

    def retriever(question, k):
        calls.append((question, k))
        return chunks
    retriever.calls = calls
    return retriever


def test_answer_with_valid_citations():
    llm = FakeLLM("The overload relay was faulty [WO-0071]; see [MAN-COMP].")
    retriever = fixed_retriever(CHUNKS)
    ans = answer_question("Why did COMP-40 trip?", retriever, llm, SETTINGS)
    assert not ans.refused
    assert ans.citations == ["WO-0071", "MAN-COMP"]
    assert ans.unsupported_citations == []
    assert retriever.calls == [("Why did COMP-40 trip?", 5)]
    system, user = llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert '<document id="WO-0071">' in user and user.endswith("Question: Why did COMP-40 trip?")


def test_citation_not_in_retrieved_chunks_is_flagged():
    llm = FakeLLM("Relay faulty [WO-0071], also [WO-0005].")
    ans = answer_question("q", fixed_retriever(CHUNKS), llm, SETTINGS)
    assert ans.citations == ["WO-0071"]
    assert ans.unsupported_citations == ["WO-0005"]


def test_llm_decline_becomes_refusal():
    ans = answer_question("warranty?", fixed_retriever(CHUNKS), FakeLLM(IDK_ANSWER), SETTINGS)
    assert ans.refused and ans.refusal_reason == "llm_declined"
    assert ans.text == IDK_ANSWER and ans.citations == []


def test_low_similarity_refuses_without_calling_llm():
    llm = FakeLLM("should not be called")
    settings = Settings(database_url="unused", min_similarity=0.9)
    ans = answer_question("q", fixed_retriever(CHUNKS), llm, settings)
    assert ans.refused and ans.refusal_reason == "low_similarity"
    assert llm.calls == []


def test_no_chunks_refuses():
    ans = answer_question("q", fixed_retriever([]), FakeLLM("x"), SETTINGS)
    assert ans.refused and ans.refusal_reason == "low_similarity"


def test_empty_and_too_long_questions_refused_before_retrieval():
    retriever = fixed_retriever(CHUNKS)
    assert answer_question("   ", retriever, FakeLLM("x"), SETTINGS).refusal_reason == "empty_question"
    long_q = "a" * (MAX_QUESTION_CHARS + 1)
    assert answer_question(long_q, retriever, FakeLLM("x"), SETTINGS).refusal_reason == "question_too_long"
    assert retriever.calls == []


def test_extract_citations_handles_all_id_formats():
    text = "See [WO-0071, LOG-2026-10-14] and [MAN-EXT-1]; again [WO-0071] and [MAN-COMP]."
    valid, invalid = extract_citations(text, {"WO-0071", "MAN-EXT-1", "MAN-COMP"})
    assert valid == ["WO-0071", "MAN-EXT-1", "MAN-COMP"]
    assert invalid == ["LOG-2026-10-14"]


def test_is_refusal():
    assert is_refusal(IDK_ANSWER)
    assert is_refusal("I do not know.")
    assert not is_refusal("The relay was replaced [WO-0071].")


def test_prompt_wraps_each_chunk():
    user = build_user_prompt("q?", CHUNKS)
    assert user.count("<document id=") == 2 and user.count("</document>") == 2
