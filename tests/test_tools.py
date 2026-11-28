from datetime import date

import pytest

from src.resume import Resume
from src.resume.schema import Experience
from src.tools import canonical, experience_summary, match_job_description, parse_month

TODAY = date(2026, 11, 1)


@pytest.mark.parametrize("s,expected", [
    ("2022-03", date(2022, 3, 1)),
    ("03/2022", date(2022, 3, 1)),
    ("Mar 2022", date(2022, 3, 1)),
    ("March 2022", date(2022, 3, 1)),
    ("Sept. 2021", date(2021, 9, 1)),
    ("Present", date(2026, 11, 1)),
])
def test_parse_month(s, expected):
    assert parse_month(s, TODAY) == expected


def test_bare_year_end_is_december():
    assert parse_month("2021", TODAY, is_end=True) == date(2021, 12, 1)


def test_parse_month_rejects_garbage():
    with pytest.raises(ValueError):
        parse_month("last summer")


def _r(*spans):
    return Resume(name="x", experience=[Experience(company=f"C{i}", role=role, start=a, end=b, tech=tech)
                                        for i, (role, a, b, tech) in enumerate(spans)])


def test_overlapping_roles_counted_once():
    r = _r(("Engineer", "2020-01", "2020-12", ["Python"]), ("Intern", "2020-06", "2021-06", ["Python"]))
    s = experience_summary(r, today=TODAY)
    assert s.total_months == 18          # Jan 2020 .. Jun 2021
    assert s.overlap_months_removed == 7  # Jun..Dec 2020


def test_gap_is_not_counted():
    r = _r(("A", "2019-01", "2019-12", []), ("B", "2021-01", "2021-12", []))
    assert experience_summary(r, today=TODAY).total_months == 24


def test_keyword_filter_and_internships(resume):
    s = experience_summary(resume, "pytorch", today=TODAY)
    assert len(s.roles) == 2 and "Quillpad" not in " ".join(s.roles)
    no_intern = experience_summary(resume, "pytorch", include_internships=False, today=TODAY)
    assert len(no_intern.roles) == 1
    assert experience_summary(resume, "cobol", today=TODAY).total_months == 0


def test_end_before_start_is_an_error():
    with pytest.raises(ValueError):
        experience_summary(_r(("A", "2022-05", "2021-01", [])), today=TODAY)


def test_canonical_aliases():
    assert canonical("k8s") == "kubernetes"
    assert canonical("sklearn") == "scikit-learn"
    assert canonical("Rust") == "rust"


JD = """Senior ML Engineer

Requirements:
- 3+ years of Python and PyTorch
- Experience shipping LLM / RAG systems
- Go or Java

Nice to have:
- GCP, Terraform, k8s
"""


def test_jd_match(resume):
    m = match_job_description(resume, JD)
    assert {"python", "pytorch", "kubernetes"} <= set(m.matched)
    # these only appear in bullet points, not in the skills list
    assert "retrieval augmented generation" in m.matched
    assert {"go", "java", "terraform", "google cloud"} <= set(m.missing)
    assert set(m.required_missing) == {"go", "java"}
    assert 0 < m.score < 100


def test_jd_match_is_deterministic(resume):
    assert match_job_description(resume, JD) == match_job_description(resume, JD)


def test_jd_without_known_skills(resume):
    assert match_job_description(resume, "We need a friendly barista.").score == 0
