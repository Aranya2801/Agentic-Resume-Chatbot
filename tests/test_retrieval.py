import pytest

from src.retrieval import BM25Retriever, HybridRetriever, TfidfRetriever, build_retriever, section_chunks
from src.retrieval.routing import detect_sections
from src.retrieval.text import numbers, tokenize


@pytest.fixture(scope="module")
def chunks(resume):
    return section_chunks(resume)


def test_tokenize_keeps_tech_names():
    toks = tokenize("Experience with C++, scikit-learn and Node.js")
    assert "c++" in toks and "scikit-learn" in toks and "node.js" in toks


def test_stemming_is_consistent():
    assert tokenize("hallucinations") == tokenize("hallucinated")
    assert tokenize("projects") == tokenize("project")


def test_numbers():
    assert numbers("cut by 41% and 1.8s to 420ms in 2023") >= {"41%", "2023"}


@pytest.mark.parametrize("cls", [BM25Retriever, TfidfRetriever])
def test_basic_retrievers_find_exact_project(chunks, cls):
    hits = cls(chunks).search("PaperTrail GitHub stars", 3)
    assert hits[0].chunk.title == "Project: PaperTrail"


def test_bm25_zero_for_no_overlap(chunks):
    assert max(BM25Retriever(chunks).scores("zzzz qqqq")) == 0


def test_hybrid_fuses(chunks):
    h = HybridRetriever([BM25Retriever(chunks), TfidfRetriever(chunks)])
    hits = h.search("churn model telecom", 2)
    assert "Quillpad" in hits[0].chunk.title
    assert hits[0].score >= hits[1].score


@pytest.mark.parametrize("q,sec", [
    ("where did you study?", "education"),
    ("any awards?", "achievements"),
    ("how can I reach you", "contact"),
    ("what's your tech stack", "skills"),
])
def test_detect_sections(q, sec):
    assert sec in detect_sections(q)


def test_routing_fixes_vocabulary_gap(chunks):
    """The motivating example: no word overlap between question and chunk."""
    q = "Where did you study?"
    plain = build_retriever(chunks, "hybrid", route=False).search(q, 1)
    routed = build_retriever(chunks, "hybrid", route=True).search(q, 1)
    assert routed[0].chunk.section == "education"
    assert plain[0].chunk.section != "education"  # if this starts passing, routing matters less


def test_build_retriever_rejects_unknown(chunks):
    with pytest.raises(ValueError):
        build_retriever(chunks, "faiss")
