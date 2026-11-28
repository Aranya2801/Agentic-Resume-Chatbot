"""Agent tests. No network: either the extractive mode or a scripted fake LLM."""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from src.agent import ResumeAgent


@pytest.fixture
def agent(resume, settings):
    return ResumeAgent(resume, settings, llm=None)


@pytest.mark.parametrize("q,expect", [
    ("Where did you study?", "Jadavpur University"),
    ("How did you reduce latency?", "420ms"),
    ("What is Bangla-NER?", "Bengali news"),
    ("any awards?", "Smart India Hackathon"),
    ("How did you reduce hallucinations?", "41%"),
])
def test_extractive_answers(agent, q, expect):
    r = agent.ask(q)
    assert expect in r["answer"]
    assert r["citations"], "every answer should cite something"
    assert r["grounding"]["score"] == 1.0


def test_routes(agent):
    assert agent.ask("How many years of PyTorch experience do you have?")["route"] == "experience"
    assert agent.ask("write a cover letter for Stripe")["route"] == "cover_letter"
    jd = "Job description: We are looking for an ML engineer. Requirements: Python, PyTorch, AWS, " * 3
    assert agent.ask(jd)["route"] == "jd_match"
    assert agent.ask("what is PaperTrail")["route"] == "qa"


def test_experience_tool_answer(agent):
    r = agent.ask("How many years of PyTorch experience do you have?")
    assert "[tool]" in r["answer"] and "PyTorch" in r["answer"]
    assert "tool" in r["citations"]


def test_unknown_skill_says_so(agent):
    assert "doesn't" in agent.ask("Do you know Rust?")["answer"]


def test_follow_up_uses_history(agent):
    r = agent.ask("what tech did it use?", history=[("user", "What is Bangla-NER?"), ("assistant", "...")])
    assert "spaCy" in r["answer"]


def test_cover_letter_needs_llm(agent):
    assert "LLM" in agent.ask("Write a cover letter for Google")["answer"]


def test_retry_loop_recovers_from_hallucination(resume, settings):
    llm = FakeListChatModel(responses=[
        # first draft: one invented claim, one real one
        "I spent 7 years at Google working on search [c1]. I cut p95 latency from 1.8s to 420ms by "
        "moving embedding inference to a batched GPU worker [c1].",
        "embedding inference GPU latency",  # query rewrite
        "I moved embedding inference to a batched GPU worker, bringing p95 latency from 1.8s to 420ms [c1].",
    ])
    r = ResumeAgent(resume, settings, llm=llm).ask("How did you make the QA service faster?")
    assert "Google" not in r["answer"]
    assert r["grounding"]["score"] == 1.0
    assert any(t.startswith("rewrite") for t in r["trace"])


def test_unsupported_sentence_dropped_after_retries(resume, settings):
    settings.agent["max_retries"] = 0
    llm = FakeListChatModel(responses=[
        "I moved embedding inference to a batched GPU worker [c1]. I was also the CTO of Lumen Health."])
    r = ResumeAgent(resume, settings, llm=llm).ask("What did you do at Lumen?")
    assert "CTO" not in r["answer"]
    assert "Left out 1 sentence" in r["answer"]


def test_stream_yields_steps_then_result(agent):
    events = list(agent.stream("Where did you study?"))
    nodes = [e["node"] for e in events if "node" in e]
    assert nodes[:2] == ["route", "retrieve"] and nodes[-1] == "finalize"
    assert "Jadavpur" in events[-1]["result"]["answer"]
