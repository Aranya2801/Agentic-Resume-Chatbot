"""Tokenisation shared by BM25, the grounding check and the JD matcher."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.\-]*[a-z0-9+#]|[a-z0-9]")

STOPWORDS = frozenset("""
a an and are as at be been but by can could did do does for from had has have he her his
how i if in into is it its me my of on or our she so than that the their them then there
these they this to was we were what when where which who whom why will with would you your
yours about also any all just more most other some such only own same very s t
tell give list show describe
""".split())


def _stem(tok: str) -> str:
    # deliberately crude. Porter merged too much on this kind of text
    # ("university" and "universe" -> "univers", "organization" -> "organ"), so
    # only strip a few regular suffixes from longer alphabetic words. The
    # -ation/-ated pair is there for "hallucinations" vs "hallucinated".
    if not tok.isalpha() or len(tok) <= 4:
        return tok
    for suf in ("ations", "ation", "ated", "ates", "ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 4:
            return tok[: -len(suf)]
    return tok


def tokenize(text: str, stem: bool = True, drop_stop: bool = True) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    if stem:
        toks = [_stem(t) for t in toks]
    return toks


_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%?")


def numbers(text: str) -> set[str]:
    """Numbers as they appear ('92%', '3.5', '2023'). Used for the numeric check."""
    return set(_NUM.findall(text))
