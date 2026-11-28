"""Load a resume from JSON / PDF / DOCX / plain text.

JSON is the recommended format. PDF and DOCX work, but they come back as an
unstructured `Resume` (only `raw_text` filled in) and the chunker falls back to
heading-based splitting, which is noticeably worse — see eval/README.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from .schema import Resume

SUPPORTED = {".json", ".pdf", ".docx", ".txt", ".md"}


def load_resume(path: str | Path) -> Resume:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"unsupported resume format {ext!r}, use one of {sorted(SUPPORTED)}")

    if ext == ".json":
        return Resume.from_dict(json.loads(path.read_text(encoding="utf-8")))

    if ext == ".pdf":
        text = _read_pdf(path)
    elif ext == ".docx":
        text = _read_docx(path)
    else:
        text = path.read_text(encoding="utf-8")

    text = _clean(text)
    # first non-empty line of a resume is the name ~always
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), path.stem)
    return Resume(name=first[:80], raw_text=text)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader  # lazy, optional dependency

    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(path: Path) -> str:
    import docx  # python-docx

    d = docx.Document(str(path))
    return "\n".join(p.text for p in d.paragraphs)


def _clean(text: str) -> str:
    # pypdf likes to emit bullet glyphs and non-breaking spaces
    for bad, good in (("•", "-"), ("●", "-"), ("\xa0", " "), ("", "-")):
        text = text.replace(bad, good)
    lines = [ln.rstrip() for ln in text.splitlines()]
    # collapse runs of blank lines
    out, blank = [], False
    for ln in lines:
        if not ln.strip():
            if not blank:
                out.append("")
            blank = True
        else:
            out.append(ln)
            blank = False
    return "\n".join(out).strip()
