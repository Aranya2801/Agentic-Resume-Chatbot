"""Two ways of cutting a resume into chunks.

`section_chunks` — one chunk per logical unit (a job, a project, a degree,
a skill group). Each chunk carries a short header so it still makes sense on
its own, e.g. "Experience: ML Engineer at Lumen Health (2023-02 to Present)".

`window_chunks` — the usual fixed-size sliding window over the rendered text.
Kept around as the baseline for the chunking ablation in eval/.

The motivation: a resume is tiny (~600-900 words) but very dense, and a
256-token window happily glues the tail of one job onto the head of the next.
Then "what did you do at X" retrieves a chunk that's half about Y.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.resume.schema import Resume


@dataclass
class Chunk:
    id: str
    text: str
    section: str  # summary | experience | education | project | skills | achievements | contact | text
    title: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "section": self.section,
                "title": self.title, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> Chunk:
        return cls(**d)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items)


def section_chunks(resume: Resume) -> list[Chunk]:
    if not resume.is_structured:
        return heading_chunks(resume.raw_text)

    chunks: list[Chunk] = []

    def add(section, title, body, **meta):
        chunks.append(Chunk(id=f"c{len(chunks)}", text=f"{title}\n{body}".strip(),
                            section=section, title=title, meta=meta))

    if resume.summary or resume.headline:
        add("summary", f"Summary: {resume.name}", f"{resume.headline}\n{resume.summary}".strip())

    for e in resume.experience:
        title = f"Experience: {e.role} at {e.company} ({e.start} to {e.end})"
        body = _bullets(e.highlights)
        if e.tech:
            body += f"\nTech used: {', '.join(e.tech)}"
        if e.location:
            body += f"\nLocation: {e.location}"
        add("experience", title, body, company=e.company, role=e.role, start=e.start, end=e.end)

    for p in resume.projects:
        title = f"Project: {p.name}"
        body = p.description
        if p.highlights:
            body += "\n" + _bullets(p.highlights)
        if p.tech:
            body += f"\nTech used: {', '.join(p.tech)}"
        if p.link:
            body += f"\nLink: {p.link}"
        add("project", title, body, name=p.name)

    for ed in resume.education:
        when = f" ({ed.start} to {ed.end})" if ed.start or ed.end else ""
        title = f"Education: {ed.degree}, {ed.institution}{when}"
        body = f"Grade: {ed.grade}" if ed.grade else ""
        if ed.notes:
            body += "\n" + _bullets(ed.notes)
        add("education", title, body, institution=ed.institution)

    if resume.skills:
        # one chunk for all skills: with one chunk per group, a question like
        # "what languages and frameworks do you know" needs 2-3 chunks and eats
        # most of the top-k budget.
        lines = [f"{grp.replace('_', ' ').title()}: {', '.join(vals)}"
                 for grp, vals in resume.skills.items()]
        add("skills", "Skills", "\n".join(lines))

    if resume.achievements:
        add("achievements", "Achievements and awards", _bullets(resume.achievements))

    if resume.contact:
        add("contact", f"Contact details for {resume.name}",
            "\n".join(f"{k}: {v}" for k, v in resume.contact.items()))
    return chunks


def render_text(resume: Resume) -> str:
    """Flatten a structured resume into plain text laid out like a normal
    one-page resume (headings, bullets). This is roughly what you get back from
    a PDF, and it's what the window / heading chunkers see in the eval."""
    if not resume.is_structured:
        return resume.raw_text
    out = [resume.name]
    if resume.headline:
        out.append(resume.headline)
    out.append(" | ".join(f"{k}: {v}" for k, v in resume.contact.items()))
    if resume.summary:
        out += ["", "SUMMARY", resume.summary]
    if resume.experience:
        out += ["", "EXPERIENCE"]
        for e in resume.experience:
            out.append(f"{e.role} at {e.company} ({e.start} to {e.end})" + (f", {e.location}" if e.location else ""))
            out += [f"- {h}" for h in e.highlights]
            if e.tech:
                out.append(f"Tech used: {', '.join(e.tech)}")
    if resume.projects:
        out += ["", "PROJECTS"]
        for p in resume.projects:
            out.append(f"{p.name}: {p.description}")
            out += [f"- {h}" for h in p.highlights]
            if p.tech:
                out.append(f"Tech used: {', '.join(p.tech)}")
    if resume.education:
        out += ["", "EDUCATION"]
        for ed in resume.education:
            when = f" ({ed.start} to {ed.end})" if ed.start or ed.end else ""
            out.append(f"{ed.degree}, {ed.institution}{when}" + (f", Grade: {ed.grade}" if ed.grade else ""))
            out += [f"- {n}" for n in ed.notes]
    if resume.skills:
        out += ["", "SKILLS"]
        out += [f"{g.replace('_', ' ').title()}: {', '.join(v)}" for g, v in resume.skills.items()]
    if resume.achievements:
        out += ["", "ACHIEVEMENTS"] + [f"- {a}" for a in resume.achievements]
    return "\n".join(out)


def window_chunks(text: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Sliding window over words. size/overlap are in words, not tokens."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    chunks, step, i = [], size - overlap, 0
    while i < len(words):
        piece = " ".join(words[i:i + size])
        chunks.append(Chunk(id=f"w{len(chunks)}", text=piece, section="text"))
        if i + size >= len(words):
            break
        i += step
    return chunks


_HEADING = re.compile(
    r"^\s*(summary|profile|objective|experience|work experience|employment|education|"
    r"projects?|skills|technical skills|achievements|awards|certifications|publications|"
    r"contact)\s*:?\s*$",
    re.IGNORECASE,
)


_SECTION_ALIASES = {
    "profile": "summary", "objective": "summary", "work experience": "experience",
    "employment": "experience", "projects": "project", "technical skills": "skills",
    "awards": "achievements", "certifications": "achievements", "publications": "achievements",
    "header": "contact",
}


def heading_chunks(text: str, max_words: int = 180) -> list[Chunk]:
    """Best effort for PDF/DOCX: split on common resume headings, then on blank lines
    if a section is still too long."""
    sections: list[tuple[str, list[str]]] = [("header", [])]
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            sections.append((m.group(1).lower(), []))
        else:
            sections[-1][1].append(line)

    chunks: list[Chunk] = []
    for raw_name, lines in sections:
        name = _SECTION_ALIASES.get(raw_name, raw_name)
        body = "\n".join(lines).strip()
        if not body:
            continue
        parts = [body] if len(body.split()) <= max_words else [p for p in body.split("\n\n") if p.strip()]
        for p in parts:
            chunks.append(Chunk(id=f"h{len(chunks)}", text=f"{name.title()}\n{p.strip()}",
                                section=name, title=name.title()))
    return chunks
