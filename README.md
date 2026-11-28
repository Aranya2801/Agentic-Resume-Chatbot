<div align="center">

<img src="banner.svg" alt="Agentic Resume Chatbot" width="100%"/>

# Agentic Resume Chatbot

A LangGraph agent that answers questions about a resume, cites the line every
claim comes from, and checks its own answers for made-up facts before showing them.

[![CI](https://img.shields.io/github/actions/workflow/status/Aranya2801/Agentic-Resume-Chatbot/ci.yml?branch=main&label=CI)](https://github.com/Aranya2801/Agentic-Resume-Chatbot/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2%2B-6E40C9)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

</div>

---

## Why

"Chat with my resume" bots are a common portfolio project, and most of them
have the same two problems:

1. **They make things up.** Ask about years of experience or a metric and
   the LLM confidently says "5 years" or "improved accuracy by 30%" when the
   resume says something else. For a bot that speaks *as you* to a recruiter,
   that's the worst possible failure.
2. **Retrieval quietly fails on ordinary questions.** "Where did you study?"
   shares no words with "Education: B.E., Jadavpur University", so BM25 and
   small embedding models both miss it.

This project is my attempt at fixing both, and at measuring whether the fixes
actually work instead of just claiming they do.

## What it does

```
            ┌──────────┐
 question ─►│  route   │── experience / jd_match ──► tool (exact date math, skill matching)
            └────┬─────┘                                   │
                 │ qa / cover_letter                       │
                 ▼                                         ▼
            ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
            │ retrieve │──►│ generate │──►│  verify  │──►│ finalize │──► answer + citations
            └──────────┘   └──────────┘   └────┬─────┘   └──────────┘
                 ▲                              │ unsupported claims,
                 └────────── rewrite ◄──────────┘ retries left
```

- **Structure-aware chunks.** One chunk per job / project / degree / skill
  list, each with a header so it stands on its own
  (`src/retrieval/chunking.py`).
- **Hybrid retrieval + section routing.** BM25 and TF-IDF fused with
  reciprocal rank fusion, plus a small "section prior": cue words like
  *study, college, degree* add the education chunks as an extra vote
  (`src/retrieval/routing.py`). This is the single change that helped most.
- **Deterministic tools for what LLMs get wrong.** Years of experience
  (merges overlapping roles, so an internship during a job isn't counted
  twice) and job-description matching (alias-aware: `k8s` = Kubernetes,
  required skills weigh 2x). The LLM explains the result; it doesn't compute it.
- **Grounding check.** Each answer sentence is checked against the retrieved
  chunks on three signals: word overlap with the best single chunk, every
  number appears in the evidence, every name-like word appears in the
  evidence (`src/agent/grounding.py`). If something fails, the agent rewrites
  the query, retrieves more and regenerates once. Whatever still fails is
  dropped, with a note saying so.
- **Works without an API key.** With `LLM_PROVIDER=none` the generate step
  is extractive (it quotes the best matching resume lines). Tests and CI run
  in that mode. With a key it uses OpenAI, Anthropic, Groq or a local Ollama
  model.
- FastAPI backend with SSE streaming of agent steps, a Streamlit UI, a CLI.

## Results

All numbers come from `python eval/run_eval.py` on a hand-labelled set
(48 questions, 52 claims, fixed dev/test split, tuned on dev only).
Methodology and caveats: [`eval/README.md`](eval/README.md).

**Retrieval** (test, hybrid retriever):

| setup | Hit@1 | MRR@10 | words in top-3 |
|---|---|---|---|
| sliding window, 120 words | 54.2 | 0.709 | 334 |
| section chunks | 58.3 | 0.701 | 148 |
| section chunks + routing | **83.3** | **0.886** | 153 |

Routing lifts paraphrased questions from 22% to 67% Hit@1. Heading-based
chunks (what a PDF gives you) reach a similar hit rate with routing, but need
about 80% more context to do it; details in the eval write-up.

**Detecting unsupported answer sentences** (test):

| signals | precision | recall | F1 |
|---|---|---|---|
| word overlap only | 83.3 | 27.8 | 0.42 |
| + numbers | 92.9 | 72.2 | 0.81 |
| + entities | 100.0 | 94.4 | 0.97 |

Word overlap alone barely catches anything, because swapping "41%" for "14%"
changes one token out of fifteen. With ~26 claims per split, treat the last
row as encouraging rather than conclusive. On dev, the entity signal didn't help.

## Quick start

```bash
git clone https://github.com/Aranya2801/Agentic-Resume-Chatbot.git
cd Agentic-Resume-Chatbot
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python scripts/chat_cli.py --trace          # chat in the terminal, shows graph steps
streamlit run src/ui/streamlit_app.py       # web UI on :8501
uvicorn src.api.main:app --reload           # API on :8000, docs at /docs
```

That runs on the bundled sample resume with no LLM. To use a model, copy
`.env.example` to `.env` and set e.g. `LLM_PROVIDER=openai` and
`OPENAI_API_KEY`, or `LLM_PROVIDER=ollama` for a local model.

Docker: `docker compose up --build` (API on 8000, UI on 8501).

### Using your own resume

JSON works best; copy `data/resume/sample_resume.json` and edit it. PDF,
DOCX and plain text also load, but they're split on headings only, which is
less precise.

```bash
python scripts/ingest_resume.py --file data/resume/me.json   # shows how it gets chunked
RESUME_PATH=data/resume/me.json streamlit run src/ui/streamlit_app.py
```

Everything in `data/resume/` except the sample is git-ignored.

## API

| method | path | |
|---|---|---|
| GET | `/health` | resume name, chunk count, active LLM / retriever |
| POST | `/chat` | `{"message", "session_id?"}` → answer, citations, sources, grounding, trace |
| POST | `/chat/stream` | same, as SSE: `session`, one `step` per graph node, then `result` |
| POST | `/match` | `{"job_description"}` → score, matched, missing |
| GET | `/resume/chunks` | the chunks being searched |
| DELETE | `/chat/{session_id}` | forget a conversation |

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "How did you reduce latency?"}' | jq .answer
# "Moved embedding inference from CPU to a batched GPU worker, bringing p95 latency from 1.8s to 420ms. [c1]"
```

## Layout

```
src/
  resume/      schema + loaders (json / pdf / docx / txt)
  retrieval/   chunking, BM25, TF-IDF, optional dense, RRF hybrid, section routing
  tools/       experience calculator, job-description matcher
  agent/       LangGraph graph, prompts, grounding check, LLM factory
  api/         FastAPI app
  ui/          Streamlit app
scripts/       ingest_resume.py, chat_cli.py
eval/          labelled data, run_eval.py, results/
tests/         pytest, ~70 tests, no network needed
configs/       config.yaml
```

## Design notes

Some choices that might look odd:

- **No vector database.** A resume is 10–40 chunks. Exact search over that
  takes microseconds, and FAISS or Chroma would only add a dependency and an
  index file to keep in sync.
- **Rule-based router, not an LLM.** There are four routes with clear surface
  cues ("cover letter", "how many years", a pasted JD). An LLM call per turn
  would add latency and cost for little gain, and regexes are unit-testable.
- **Lexical grounding check, not an NLI model.** No extra dependencies, a few
  ms per answer, and the failure cases are easy to explain. It misses
  semantic overclaims ("first place" vs "second place"); an NLI cross-encoder
  is the obvious upgrade.
- **Crude stemmer.** Porter stemming merges unrelated words (*university* and
  *universe* both become *univers*). A small suffix stripper is enough here
  and keeps tech names like *pandas* intact.

## Limitations / next steps

- The eval set is small and written by me against one made-up resume.
- The LLM path isn't in the offline eval (it isn't deterministic and needs a
  key). The retry loop is tested with a scripted fake model.
- Things I'd do next: an NLI-based verifier, token streaming from the LLM
  (right now only graph steps stream), and an LLM-in-the-loop eval on a few
  real resumes.

## License

MIT
