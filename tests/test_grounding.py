from src.agent.grounding import check_answer, check_sentence, name_tokens, split_sentences

EV = {
    "c1": "Experience: ML Engineer at Lumen Health\n- Cut hallucinated medication names by 41% by adding "
          "a citation check\n- Moved embedding inference to a batched GPU worker, p95 latency from 1.8s to 420ms\n"
          "Tech used: Python, PyTorch, Docker, Kubernetes, AWS",
}


def test_supported_paraphrase():
    s = check_sentence("I cut hallucinated medication names by 41% with a citation check [c1].", EV)
    assert s.supported and s.best_chunk == "c1"


def test_number_swap_is_caught():
    s = check_sentence("I cut hallucinated medication names by 14% with a citation check.", EV)
    assert not s.supported and s.missing_numbers == ["14%"]


def test_entity_swap_is_caught():
    s = check_sentence("I deployed it with Docker and Kubernetes on Azure.", EV)
    assert not s.supported and s.missing_entities == ["Azure"]


def test_entity_check_can_be_disabled():
    s = check_sentence("I deployed models with Docker and Kubernetes on Azure.", EV, check_entities=False)
    assert s.missing_entities == []


def test_fabrication_has_low_support():
    s = check_sentence("I led a team of twelve people across three countries.", EV)
    assert not s.supported and s.support < 0.3


def test_meta_sentences_are_skipped():
    r = check_answer("The resume doesn't mention salary expectations.", EV)
    assert r.score == 1.0 and r.checked == []


def test_answer_score_and_report():
    r = check_answer("I moved embedding inference to a batched GPU worker [c1]. "
                     "I also won a Kaggle grandmaster title in 2019.", EV)
    assert r.score == 0.5
    d = r.to_dict()
    assert len(d["unsupported"]) == 1 and "Kaggle" in d["unsupported"][0]["text"]


def test_split_sentences_handles_bullets_and_citations():
    parts = split_sentences("First thing here [c1]. Second thing here.\n- third bullet point here")
    assert len(parts) == 3


def test_name_tokens_skip_sentence_start():
    assert name_tokens("Python is what I use with PyTorch at Lumen") == {"PyTorch", "Lumen"}
