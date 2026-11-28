"""Cheap, deterministic groundedness check for generated answers.

For every sentence in the answer we ask two questions:

1. lexical support — what fraction of the sentence's content words appear in
   the single best-matching evidence chunk? (Taking the best *single* chunk,
   not the union, stops an answer from stitching together words from three
   unrelated places.)
2. numeric consistency — does every number in the sentence appear somewhere
   in the evidence? On resumes this matters more than anything else: the
   classic hallucination is "5 years" instead of "3 years", or "92%" instead
   of "41%", and a lexical score barely moves for those.

3. entity consistency — every "name-like" token (capitalised mid-sentence,
   e.g. Tableau, Google, ACL, Karnataka) must appear in the evidence. This
   is what catches entity swaps, which (1) misses because swapping one word
   out of ten barely moves the overlap.

A sentence is supported if (1) >= threshold and (2) and (3) hold. Meta sentences
("The resume doesn't mention that.") are skipped.

This is obviously weaker than an NLI model, but it's fast, has no
dependencies and — on the labelled claims in eval/ — catches most of the
fabrications that matter. Numbers are in eval/README.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.retrieval.text import numbers, tokenize

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\-*])|\n+")
_CITE = re.compile(r"\[(c|w|h)\d+\]")
_META = re.compile(
    r"(resume (does not|doesn't|did not)|not (mentioned|listed|stated)|no information|"
    r"i (don't|do not) (know|have)|i couldn't find|isn't (mentioned|listed)|happy to help|"
    r"feel free to ask|let me know)", re.I)


@dataclass
class SentenceCheck:
    text: str
    support: float
    best_chunk: str | None
    missing_numbers: list[str] = field(default_factory=list)
    missing_entities: list[str] = field(default_factory=list)
    supported: bool = True
    skipped: bool = False
    raw: str = ""  # sentence as written, citations included


@dataclass
class GroundingReport:
    sentences: list[SentenceCheck]
    threshold: float

    @property
    def checked(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if not s.skipped]

    @property
    def score(self) -> float:
        c = self.checked
        return 1.0 if not c else sum(s.supported for s in c) / len(c)

    @property
    def unsupported(self) -> list[SentenceCheck]:
        return [s for s in self.checked if not s.supported]

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 3),
            "threshold": self.threshold,
            "unsupported": [{"text": s.text, "support": round(s.support, 2),
                             "missing_numbers": s.missing_numbers,
                             "missing_entities": s.missing_entities} for s in self.unsupported],
            "n_checked": len(self.checked),
        }


def split_sentences(text: str) -> list[str]:
    parts = [p.strip(" -*\t") for p in _SENT.split(text)]
    return [p for p in parts if len(p.split()) >= 3]


_WORD = re.compile(r"[A-Za-z][A-Za-z0-9+#.\-]*[A-Za-z0-9+#]|[A-Za-z]")
# capitalised words that are just english, not names
_COMMON_CAPS = {"I", "I'm", "I've", "My", "The", "A", "An", "At", "In", "On", "As", "Before", "After",
                "During", "Lately", "Also", "And", "But", "Then", "There", "This", "That", "It", "We"}


def name_tokens(text: str) -> set[str]:
    """Capitalised / acronym tokens that are not the first word of the sentence."""
    words = _WORD.findall(text)
    return {w for w in words[1:] if (w[0].isupper() or w.isupper()) and w not in _COMMON_CAPS}


def _in_evidence(tok: str, ev_lower: str, ev_tokens: set[str]) -> bool:
    t = tok.lower()
    return t in ev_tokens or (tokenize(t) and tokenize(t)[0] in ev_tokens) or t in ev_lower


def check_sentence(sentence: str, evidence: dict[str, str], threshold: float = 0.4,
                   check_entities: bool = True) -> SentenceCheck:
    clean = _CITE.sub("", sentence).strip()
    if _META.search(clean):
        return SentenceCheck(clean, 1.0, None, skipped=True, raw=sentence)

    toks = set(tokenize(clean))
    if not toks:
        return SentenceCheck(clean, 1.0, None, skipped=True, raw=sentence)

    best_id, best = None, 0.0
    for cid, text in evidence.items():
        overlap = len(toks & set(tokenize(text))) / len(toks)
        if overlap > best:
            best_id, best = cid, overlap

    all_ev = " ".join(evidence.values())
    ev_nums = numbers(all_ev)
    missing = sorted(n for n in numbers(clean) if n not in ev_nums and n.rstrip("%") not in ev_nums)

    missing_ents: list[str] = []
    if check_entities:
        ev_lower = all_ev.lower()
        ev_tokens = set(tokenize(all_ev, drop_stop=False)) | set(tokenize(all_ev, stem=False, drop_stop=False))
        missing_ents = sorted(e for e in name_tokens(clean) if not _in_evidence(e, ev_lower, ev_tokens))

    ok = best >= threshold and not missing and not missing_ents
    return SentenceCheck(clean, best, best_id, missing, missing_ents, ok, raw=sentence)


def check_answer(answer: str, evidence: dict[str, str], threshold: float = 0.4) -> GroundingReport:
    """evidence: id -> text. Include tool outputs as evidence too (e.g. 'tool')."""
    return GroundingReport([check_sentence(s, evidence, threshold) for s in split_sentences(answer)], threshold)
