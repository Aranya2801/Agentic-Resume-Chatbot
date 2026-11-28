"""Match a job description against the resume's skills.

Deterministic on purpose: the score should be the same every time the same JD
is pasted in, otherwise nobody trusts it. The LLM only gets to *explain* the
result, not produce it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.resume.schema import Resume

# canonical name -> aliases. Not exhaustive - the common abbreviations that
# show up in ML / backend job posts.
ALIASES: dict[str, list[str]] = {
    "python": ["python3", "py"],
    "pytorch": ["torch"],
    "tensorflow": ["tf", "keras"],
    "scikit-learn": ["sklearn", "scikit learn"],
    "kubernetes": ["k8s"],
    "javascript": ["js"],
    "typescript": ["ts"],
    "postgresql": ["postgres", "psql"],
    "machine learning": ["ml"],
    "deep learning": ["dl"],
    "natural language processing": ["nlp"],
    "computer vision": ["cv"],
    "large language models": ["llm", "llms", "large language model"],
    "retrieval augmented generation": ["rag", "retrieval-augmented generation", "retrieval-augmented"],
    "amazon web services": ["aws"],
    "google cloud": ["gcp", "google cloud platform"],
    "hugging face": ["huggingface", "transformers"],
    "ci/cd": ["cicd", "ci cd", "github actions"],
    "mlops": ["ml ops"],
    "fastapi": ["fast api"],
    "sql": ["mysql"],
}

# skills we look for in a JD even if the resume doesn't mention them, so we can
# report them as *missing*. Again, a practical list rather than a taxonomy.
COMMON_SKILLS = [
    "python", "java", "c++", "go", "rust", "scala", "r", "sql", "javascript", "typescript",
    "pytorch", "tensorflow", "jax", "scikit-learn", "xgboost", "lightgbm", "pandas", "numpy", "spark",
    "hadoop", "airflow", "kafka", "dbt", "snowflake", "databricks",
    "docker", "kubernetes", "terraform", "ci/cd", "linux", "git",
    "amazon web services", "google cloud", "azure",
    "machine learning", "deep learning", "natural language processing", "computer vision",
    "large language models", "retrieval augmented generation", "langchain", "langgraph",
    "hugging face", "mlops", "mlflow", "fastapi", "flask", "django", "react",
    "postgresql", "mongodb", "redis", "elasticsearch", "vector databases",
    "statistics", "a/b testing", "reinforcement learning", "time series", "recommender systems",
]

_ALIAS_TO_CANON = {a: c for c, al in ALIASES.items() for a in al} | {c: c for c in ALIASES}


def canonical(skill: str) -> str:
    s = skill.strip().lower()
    return _ALIAS_TO_CANON.get(s, s)


def _find(term: str, text: str) -> bool:
    return re.search(rf"(?<![a-z0-9+#]){re.escape(term)}(?![a-z0-9+#])", text) is not None


def extract_skills(text: str, vocabulary: list[str]) -> set[str]:
    t = text.lower()
    found = set()
    for skill in vocabulary:
        c = canonical(skill)
        forms = {c, skill.lower(), *ALIASES.get(c, [])}
        # single letters like "r" or "go" are too noisy as aliases; require the
        # canonical form to appear with a word around it that makes sense
        if c in {"r", "go"}:
            if re.search(rf"\b{c}\b(?=\s*(?:,|/|and|or|programming|language|lang))", t):
                found.add(c)
            continue
        if any(len(f) > 1 and _find(f, t) for f in forms):
            found.add(c)
    return found


@dataclass
class MatchResult:
    score: int  # 0-100
    matched: list[str]
    missing: list[str]
    required_missing: list[str] = field(default_factory=list)

    def as_text(self) -> str:
        lines = [f"Skill match: {self.score}/100",
                 f"Matched ({len(self.matched)}): {', '.join(self.matched) or '-'}",
                 f"Missing ({len(self.missing)}): {', '.join(self.missing) or '-'}"]
        if self.required_missing:
            lines.append(f"Missing from the *required* section: {', '.join(self.required_missing)}")
        return "\n".join(lines)


_REQ = re.compile(r"(requirements?|required|must have|what you.ll need|qualifications)\b", re.I)
_PREF = re.compile(r"(nice to have|preferred|bonus|good to have|plus)\b", re.I)


def _split_required(jd: str) -> tuple[str, str]:
    """Very rough split of a JD into required / preferred parts, by heading."""
    req, pref, mode = [], [], "req"
    for line in jd.splitlines():
        if _PREF.search(line) and len(line) < 80:
            mode = "pref"
        elif _REQ.search(line) and len(line) < 80:
            mode = "req"
        (req if mode == "req" else pref).append(line)
    return "\n".join(req), "\n".join(pref)


def match_job_description(resume: Resume, jd: str) -> MatchResult:
    listed = {canonical(s) for s in resume.all_skills()}
    vocab = sorted(set(COMMON_SKILLS) | listed)
    # also count skills that only show up in bullet points ("built a RAG
    # service...") - people rarely list everything in the skills section
    from src.retrieval.chunking import render_text
    have = listed | extract_skills(render_text(resume), vocab)
    wanted = extract_skills(jd, vocab)
    if not wanted:
        return MatchResult(0, [], [])

    req_text, pref_text = _split_required(jd)
    required = extract_skills(req_text, vocab)
    preferred = wanted - required

    matched = sorted(wanted & have)
    missing = sorted(wanted - have)
    # required skills weigh 2x preferred ones
    total = 2 * len(required) + len(preferred)
    got = 2 * len(required & have) + len(preferred & have)
    score = round(100 * got / total) if total else 0
    return MatchResult(score, matched, missing, sorted(required - have))
