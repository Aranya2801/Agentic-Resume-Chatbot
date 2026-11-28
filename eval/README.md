# Evaluation

```bash
python eval/run_eval.py          # ~5 s, no API key, writes results/results.{md,json}
python eval/run_eval.py --dense  # also runs sentence-transformers (downloads a model)
```

Full tables: [`results/results.md`](results/results.md). CI re-runs this and fails
if the numbers change, so the tables can't silently go stale.

## Data

Both sets are written by hand against `data/resume/sample_resume.json` (a
made-up person, so it can be public).

**`data/retrieval_qa.jsonl`** — 48 questions. Each has one or more *gold spans*:
short strings copied from the resume that answer the question. A retrieved
chunk is relevant if it contains a gold span. Judging by spans rather than
chunk ids is what makes different chunkers comparable.

Questions are tagged `lexical` (shares obvious words with the answer, e.g.
"What was your CGPA?") or `paraphrase` (doesn't, e.g. "Where did you go to
college?" → *Jadavpur University*). I wrote the paraphrase ones the way people
actually ask recruiters' questions, and they turned out to be the interesting
half.

**`data/grounding_claims.jsonl`** — 52 answer sentences, each paired with the
resume chunk it's supposedly based on, labelled supported / unsupported.
Unsupported ones are split by how they're wrong:

| kind | example |
|---|---|
| number_swap | "...reduced hallucinated medication names by **14%**" (resume: 41%) |
| entity_swap | "...A/B testing dashboard in **Tableau**" (resume: Streamlit) |
| fabricated | "Shift Planner is now used by five hospitals across Karnataka." |
| overclaim | "I won **first place** at Smart India Hackathon" (resume: second) |

Supported ones are `verbatim`, `close_paraphrase`, or `loose_paraphrase` (same
meaning, mostly different words — the hard case for any lexical check).

**Splits.** Odd ids = dev, even ids = test. The two things I tuned (route
weight, grounding threshold) were picked on dev only.

## What came out

### Retrieval

Test set, Hit@1 / MRR@10, hybrid retriever:

| setup | Hit@1 | MRR | words in top-3 |
|---|---|---|---|
| window 120/30 | 54.2 | 0.709 | 334 |
| heading chunks (what a PDF gives you) | 62.5 | 0.747 | 280 |
| section chunks | 58.3 | 0.701 | 148 |
| section chunks + routing | **83.3** | **0.886** | 153 |
| heading chunks + routing | **87.5** | **0.913** | 277 |

1. **Section routing is the main win** (+25 points Hit@1 on section chunks).
   It's almost entirely on paraphrased questions: 22% → 67% Hit@1, while
   lexical ones go 80% → 93%.
2. **Section chunks vs heading chunks — honest result: a tie on hit rate.**
   Heading chunks with routing are actually slightly ahead (87.5 vs 83.3,
   that's one question out of 24). The reason is a bit of a cheat though: in
   the PDF-style layout all three jobs end up in *one* 195-word "Experience"
   chunk, so retrieving it hits every experience question. You pay for that in
   context — section chunks need ~45% fewer words in the top-3 for the same
   recall, which matters once an LLM is reading them (cost, and less
   irrelevant text to get distracted by).
3. **Hybrid RRF barely helps here.** BM25 and TF-IDF agree on most queries
   on a document this small. I left hybrid as the default because it never
   hurt, but I wouldn't claim it as a contribution.
4. Small sliding windows (60 words) are clearly worst — they cut bullet
   points in half.
5. Route weight: dev results were flat from 0.25 to 3.0, so I kept 1.0.

### Grounding check

Test set, detecting *unsupported* claims (threshold tuned on dev):

| signals | precision | recall | F1 |
|---|---|---|---|
| lexical overlap only | 83.3 | 27.8 | 0.417 |
| numbers only | 100.0 | 44.4 | 0.615 |
| lexical + numbers | 92.9 | 72.2 | 0.813 |
| lexical + numbers + entities | **100.0** | **94.4** | **0.971** |

- Lexical overlap alone is nearly useless for the cases that matter — a
  number swap changes one token, so overlap stays ~0.9.
- The numeric check catches every number swap (8/8) with no false alarms.
- The entity check (every capitalised mid-sentence word must appear in the
  evidence) is what catches *Tableau*, *Google Cloud*, *ACL*, *Karnataka*.
- **Caveat:** on dev, adding the entity check went from F1 0.86 → 0.80 (one
  extra false positive on a loose paraphrase). With 26 claims per split, the
  big test-set jump is suggestive, not proof.

Still missed (see the misclassified list in `results.md`):
- "deep neural churn model for a **banking** client" — wrong, but lowercase
  and the rest overlaps heavily.
- "I won **first place**" vs "Second place" — needs actual semantics.
- loose paraphrases like "getting embeddings onto GPUs" get flagged as
  unsupported (false positives). In the agent that means a correct sentence
  can get dropped, which is the safe direction to fail in.

An NLI model (e.g. a DeBERTa MNLI cross-encoder) would probably fix the
first two. I kept the check dependency-free on purpose and it's the obvious
next step.

### End to end (offline, no LLM)

The extractive agent's answer contains the gold span for 79% of dev and 75%
of test questions. Failures are mostly vocabulary gaps between question and
the *line* inside the right chunk ("what **database**..." when the line says
*PostgreSQL*) — retrieval found the chunk, the line picker didn't. That's the
job an LLM does well, and it's why the LLM mode exists.

## Limitations

- One resume, ~50 questions, written by me. These numbers say the components
  work and roughly how they compare; they are not a benchmark.
- The LLM path (OpenAI / Ollama / ...) is not in this eval since it needs a
  key and isn't deterministic. The retry loop is covered by tests with a
  scripted fake model (`tests/test_agent.py`).
- Dense retrieval isn't in the committed table because it needs a model
  download; run with `--dense` to add it.
