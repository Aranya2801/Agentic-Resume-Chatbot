import json

import pytest

from src.resume import Resume, load_resume
from src.retrieval import heading_chunks, render_text, section_chunks, window_chunks


def test_sample_resume_loads(resume):
    assert resume.name == "Riya Sen"
    assert len(resume.experience) == 3
    assert resume.is_structured
    assert "PyTorch" in resume.all_skills()


def test_all_skills_is_deduplicated(resume):
    skills = [s.lower() for s in resume.all_skills()]
    assert len(skills) == len(set(skills))


def test_from_dict_needs_name():
    with pytest.raises(ValueError):
        Resume.from_dict({"summary": "no name here"})


def test_from_dict_reports_bad_entry():
    with pytest.raises(ValueError, match="experience"):
        Resume.from_dict({"name": "x", "experience": [{"company": "A"}]})


def test_personal_block_is_supported():
    r = Resume.from_dict({"personal": {"name": "A B", "email": "a@b.c"}})
    assert r.name == "A B" and r.contact["email"] == "a@b.c"


def test_txt_resume_is_unstructured(tmp_path):
    p = tmp_path / "cv.txt"
    p.write_text("Jane Doe\n\nEXPERIENCE\nEngineer at Foo\n\nSKILLS\nPython, Go\n")
    r = load_resume(p)
    assert r.name == "Jane Doe" and not r.is_structured
    secs = {c.section for c in section_chunks(r)}  # falls back to heading chunks
    assert {"experience", "skills"} <= secs


def test_unsupported_format(tmp_path):
    p = tmp_path / "cv.odt"
    p.write_text("x")
    with pytest.raises(ValueError):
        load_resume(p)


def test_section_chunks_one_per_entry(resume):
    chunks = section_chunks(resume)
    by_sec = {}
    for c in chunks:
        by_sec.setdefault(c.section, []).append(c)
    assert len(by_sec["experience"]) == 3
    assert len(by_sec["project"]) == 3
    assert len(by_sec["skills"]) == 1
    # every chunk must be understandable on its own
    lumen = by_sec["experience"][0]
    assert lumen.title.startswith("Experience: Machine Learning Engineer at Lumen Health")
    assert "Kubernetes" in lumen.text
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunk_roundtrip(resume):
    c = section_chunks(resume)[1]
    assert type(c).from_dict(json.loads(json.dumps(c.to_dict()))) == c


def test_window_chunks_overlap():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = window_chunks(text, size=40, overlap=10)
    assert chunks[0].text.split()[-10:] == chunks[1].text.split()[:10]
    assert chunks[-1].text.split()[-1] == "w99"
    with pytest.raises(ValueError):
        window_chunks(text, 10, 10)


def test_render_text_has_headings(resume):
    t = render_text(resume)
    for h in ("EXPERIENCE", "PROJECTS", "EDUCATION", "SKILLS"):
        assert h in t
    secs = [c.section for c in heading_chunks(t)]
    assert "experience" in secs and "project" in secs
