"""Parse a resume, show how it gets chunked, and write the chunks to disk.

    python scripts/ingest_resume.py --file data/resume/my_resume.pdf

The agent re-chunks on startup (it takes milliseconds), so the output file is
for inspection: if answers look off, the first thing to check is whether the
chunks make sense.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_settings  # noqa: E402
from src.resume import load_resume  # noqa: E402
from src.retrieval import section_chunks  # noqa: E402


def main(argv=None):
    s = load_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=s.resume_path)
    ap.add_argument("--out", default=s.index_path)
    args = ap.parse_args(argv)

    resume = load_resume(s.path(args.file))
    chunks = section_chunks(resume)
    out = s.path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"resume": resume.name, "source": str(args.file),
                               "chunks": [c.to_dict() for c in chunks]}, indent=2))

    print(f"{resume.name}: {len(chunks)} chunks "
          f"({'structured' if resume.is_structured else 'unstructured - consider the JSON format'})")
    for c in chunks:
        print(f"  {c.id:>4}  {c.section:<12} {len(c.text.split()):>4}w  {c.title[:70]}")
    print(f"wrote {out}")
    if not resume.is_structured:
        print("\nnote: PDF/DOCX are split on headings only. For the best answers convert to JSON,"
              " see data/resume/sample_resume.json")


if __name__ == "__main__":
    main()
