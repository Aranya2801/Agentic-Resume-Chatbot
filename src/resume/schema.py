"""Plain dataclasses for a resume.

Dataclasses rather than pydantic: the JSON format is small and the only
validation that matters is "does every entry have the fields the chunker
needs", which `from_dict` handles with a readable error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Experience:
    company: str
    role: str
    start: str  # "2022-01" or "Jan 2022"
    end: str  # same format, or "Present"
    location: str = ""
    highlights: list[str] = field(default_factory=list)
    tech: list[str] = field(default_factory=list)


@dataclass
class Education:
    institution: str
    degree: str
    start: str = ""
    end: str = ""
    grade: str = ""
    notes: list[str] = field(default_factory=list)


@dataclass
class Project:
    name: str
    description: str
    tech: list[str] = field(default_factory=list)
    link: str = ""
    highlights: list[str] = field(default_factory=list)


@dataclass
class Resume:
    name: str
    headline: str = ""
    summary: str = ""
    contact: dict[str, str] = field(default_factory=dict)
    experience: list[Experience] = field(default_factory=list)
    education: list[Education] = field(default_factory=list)
    projects: list[Project] = field(default_factory=list)
    skills: dict[str, list[str]] = field(default_factory=dict)
    achievements: list[str] = field(default_factory=list)
    # used when the source was a PDF/DOCX and we couldn't structure it
    raw_text: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Resume:
        personal = d.get("personal", {})
        name = d.get("name") or personal.get("name")
        if not name:
            raise ValueError("resume JSON needs a 'name' (or personal.name)")

        def _list(key, klass):
            out = []
            for i, item in enumerate(d.get(key, [])):
                try:
                    out.append(klass(**item))
                except TypeError as e:  # unknown / missing keys
                    raise ValueError(f"bad entry in '{key}' at index {i}: {e}") from None
            return out

        contact = {k: v for k, v in personal.items() if k != "name"}
        contact.update(d.get("contact", {}))
        return cls(
            name=name,
            headline=d.get("headline", ""),
            summary=d.get("summary", ""),
            contact=contact,
            experience=_list("experience", Experience),
            education=_list("education", Education),
            projects=_list("projects", Project),
            skills=d.get("skills", {}),
            achievements=d.get("achievements", []),
        )

    def all_skills(self) -> list[str]:
        seen, out = set(), []
        groups = list(self.skills.values())
        groups += [e.tech for e in self.experience] + [p.tech for p in self.projects]
        for group in groups:
            for s in group:
                if s.lower() not in seen:
                    seen.add(s.lower())
                    out.append(s)
        return out

    @property
    def is_structured(self) -> bool:
        return bool(self.experience or self.education or self.projects or self.skills)
