"""Section routing.

The single most common retrieval failure on resumes is a vocabulary gap
between how people *ask* and how resumes are *written*: "where did you study"
shares no content word with "Education: B.E. in Computer Science, Jadavpur
University". Lexical retrievers miss it, and small embedding models are only
somewhat better.

Fix: a handful of cue words per section. If the query hits a cue, the chunks
of that section are added as an extra ranked list into the RRF fusion. It's a
prior, not a filter — if the cue is wrong the other retrievers still vote.
"""

from __future__ import annotations

import re

from .chunking import Chunk
from .retrievers import Hit

SECTION_CUES: dict[str, list[str]] = {
    "education": ["study", "studied", "college", "university", "degree", "graduate", "graduated",
                  "school", "cgpa", "gpa", "grade", "academic", "thesis", "major", "b.e", "btech", "masters"],
    "experience": ["work", "worked", "job", "jobs", "company", "companies", "employer", "role", "roles",
                   "position", "career", "industry", "currently", "intern", "internship"],
    "project": ["project", "projects", "built", "side project", "open source", "open-source", "portfolio"],
    "skills": ["skill", "skills", "know", "familiar", "languages", "frameworks", "tools", "stack",
               "proficient", "comfortable"],
    "achievements": ["award", "awards", "achievement", "achievements", "won", "hackathon", "certified",
                     "certification", "paper", "publication", "published", "recognition"],
    "contact": ["contact", "email", "reach", "github", "linkedin", "phone", "located", "based", "live"],
    "summary": ["yourself", "about you", "introduce", "background", "who are you", "summary", "overview"],
}

_CUE_RE = {sec: re.compile(r"\b(" + "|".join(re.escape(c) for c in cues) + r")\b", re.I)
           for sec, cues in SECTION_CUES.items()}


def detect_sections(query: str) -> list[str]:
    return [sec for sec, rx in _CUE_RE.items() if rx.search(query)]


class SectionRoutedRetriever:
    """Wraps a HybridRetriever (or anything with .search) and adds the section
    prior as another vote in reciprocal rank fusion."""

    def __init__(self, base, chunks: list[Chunk], rrf_k: int = 60, weight: float = 1.0):
        self.base, self.chunks = base, chunks
        self.rrf_k, self.weight = rrf_k, weight
        self.name = f"{base.name}+route"

    def search(self, query: str, k: int = 4) -> list[Hit]:
        sections = detect_sections(query)
        base_hits = self.base.search(query, max(k * 3, 10))
        if not sections:
            return base_hits[:k]

        fused = {h.chunk.id: 1.0 / (self.rrf_k + r + 1) for r, h in enumerate(base_hits)}
        by_id = {h.chunk.id: h.chunk for h in base_hits}
        # keep the base order *within* the routed section, unseen ones go last
        base_rank = {h.chunk.id: r for r, h in enumerate(base_hits)}
        routed = sorted((c for c in self.chunks if c.section in sections),
                        key=lambda c: base_rank.get(c.id, 10_000))
        for r, c in enumerate(routed):
            fused[c.id] = fused.get(c.id, 0.0) + self.weight / (self.rrf_k + r + 1)
            by_id[c.id] = c
        in_route = {c.id for c in routed}
        # ties go to the routed section
        ranked = sorted(fused.items(), key=lambda kv: (kv[1], kv[0] in in_route), reverse=True)[:k]
        return [Hit(by_id[cid], s) for cid, s in ranked]
