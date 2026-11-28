"""Years-of-experience calculation.

LLMs are bad at this one — asked "how many years of Python" they add up job
lengths and double count overlapping roles (an internship during a degree, a
part-time gig next to a full-time job). So the agent calls this instead and
gets an exact number back.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from src.resume.schema import Experience, Resume

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_PRESENT = {"present", "current", "now", "ongoing", "till date", "today"}


def parse_month(s: str, today: date | None = None, is_end: bool = False) -> date:
    """'2022-03' | '03/2022' | 'Mar 2022' | 'March 2022' | '2022' | 'Present'."""
    today = today or date.today()
    t = s.strip().lower()
    if t in _PRESENT:
        return date(today.year, today.month, 1)
    if m := re.fullmatch(r"(\d{4})[-/](\d{1,2})", t):
        return date(int(m[1]), int(m[2]), 1)
    if m := re.fullmatch(r"(\d{1,2})[-/](\d{4})", t):
        return date(int(m[2]), int(m[1]), 1)
    if m := re.fullmatch(r"([a-z]{3})[a-z]*\.?\s+(\d{4})", t):
        if m[1] in _MONTHS:
            return date(int(m[2]), _MONTHS[m[1]], 1)
    if m := re.fullmatch(r"(\d{4})", t):
        # a bare year: treat start as Jan and end as Dec, which is what people mean
        return date(int(m[1]), 12 if is_end else 1, 1)
    raise ValueError(f"can't parse date {s!r}")


def _months(a: date, b: date) -> int:
    # inclusive of both end months: Jan-2022 to Jan-2022 is one month of work
    return (b.year - a.year) * 12 + (b.month - a.month) + 1


@dataclass
class ExperienceSummary:
    keyword: str | None
    total_months: int
    roles: list[str]
    overlap_months_removed: int

    @property
    def years(self) -> float:
        return round(self.total_months / 12, 1)

    def as_text(self) -> str:
        what = f"involving '{self.keyword}'" if self.keyword else "in total"
        if not self.roles:
            return f"No roles {what} were found in the resume."
        s = (f"{self.years} years ({self.total_months} months) of experience {what}, "
             f"across: {'; '.join(self.roles)}.")
        if self.overlap_months_removed:
            s += f" {self.overlap_months_removed} overlapping months were counted once."
        return s


def _matches(e: Experience, keyword: str) -> bool:
    kw = keyword.lower()
    hay = " ".join([e.role, e.company, *e.highlights, *e.tech]).lower()
    return re.search(rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", hay) is not None


def experience_summary(resume: Resume, keyword: str | None = None,
                       include_internships: bool = True, today: date | None = None) -> ExperienceSummary:
    spans, roles = [], []
    for e in resume.experience:
        if keyword and not _matches(e, keyword):
            continue
        if not include_internships and "intern" in e.role.lower():
            continue
        start = parse_month(e.start, today)
        end = parse_month(e.end, today, is_end=True)
        if end < start:
            raise ValueError(f"{e.company}: end date {e.end} is before start {e.start}")
        spans.append((start, end))
        roles.append(f"{e.role} at {e.company} ({e.start} to {e.end})")

    naive = sum(_months(a, b) for a, b in spans)
    merged: list[list[date]] = []
    for a, b in sorted(spans):
        # adjacent months count as continuous (Dec->Jan isn't a gap)
        if merged and _months(merged[-1][1], a) <= 2:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    total = sum(_months(a, b) for a, b in merged)
    return ExperienceSummary(keyword, total, roles, naive - total)
