"""Offline experiments. No API key needed, runs in ~10s.

    python eval/run_eval.py            # writes eval/results/results.{md,json}
    python eval/run_eval.py --dense    # also try sentence-transformers (downloads a model)

Three experiments:

  1. Retrieval: chunking strategy x retriever x section routing, on 48
     hand-written questions. A retrieved chunk counts as relevant if it
     contains one of the gold answer spans, so different chunkers are judged
     by the same rule.
  2. Grounding check: can the verifier tell supported answer sentences from
     fabricated ones? 52 hand-labelled claims. The threshold is picked on the
     dev half and reported on the test half.
  3. End to end: does the offline (extractive) agent's answer contain the gold
     span?

Odd ids are dev, even ids are test. Everything tuned (route weight, grounding
threshold) is tuned on dev only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agent import ResumeAgent  # noqa: E402
from src.agent.grounding import check_sentence  # noqa: E402
from src.config import Settings  # noqa: E402
from src.resume import load_resume  # noqa: E402
from src.retrieval import (  # noqa: E402
    build_retriever,
    heading_chunks,
    render_text,
    section_chunks,
    window_chunks,
)

DATA = ROOT / "eval" / "data"
OUT = ROOT / "eval" / "results"
RESUME = ROOT / "data" / "resume" / "sample_resume.json"


def load_jsonl(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def split(rows, name):
    return [r for r in rows if (r["id"] % 2 == 1) == (name == "dev")] if name != "all" else rows


# --------------------------------------------------------------- retrieval
def rank_of_first_relevant(hits, spans):
    norm = lambda s: " ".join(s.split())  # noqa: E731
    for i, h in enumerate(hits):
        t = norm(h.chunk.text)
        if any(norm(s) in t for s in spans):
            return i + 1
    return None


def retrieval_metrics(retriever, qs, k=10):
    ranks, ctx = [], []
    for q in qs:
        hits = retriever.search(q["q"], k)
        ranks.append(rank_of_first_relevant(hits, q["spans"]))
        ctx.append(sum(len(h.chunk.text.split()) for h in hits[:3]))
    n = len(qs)
    return {
        "hit@1": sum(r == 1 for r in ranks if r) / n,
        "hit@3": sum(r <= 3 for r in ranks if r) / n,
        "mrr@10": sum(1 / r for r in ranks if r) / n,
        "ctx_words@3": mean(ctx),
        "n": n,
    }


def chunkers(resume):
    text = render_text(resume)
    return {
        "section (ours)": section_chunks(resume),
        "heading (pdf-like)": heading_chunks(text),
        "window 60/15": window_chunks(text, 60, 15),
        "window 120/30": window_chunks(text, 120, 30),
    }


def run_retrieval(resume, qs, dense_model=None):
    rows = []
    kinds = ["bm25", "tfidf", "hybrid"] + (["dense"] if dense_model else [])
    for cname, chunks in chunkers(resume).items():
        has_sections = cname.startswith(("section", "heading"))
        for kind in kinds:
            for route in ([False, True] if has_sections else [False]):
                r = build_retriever(chunks, kind, dense_model if kind in {"dense"} else None, route=route)
                row = {"chunking": cname, "retriever": kind, "route": route}
                for sp in ("dev", "test"):
                    row[sp] = retrieval_metrics(r, split(qs, sp))
                for typ in ("lexical", "paraphrase"):
                    row[typ] = retrieval_metrics(r, [q for q in split(qs, "test") if q["type"] == typ])
                rows.append(row)
    return rows


def sweep_route_weight(resume, qs):
    chunks = section_chunks(resume)
    out = []
    for w in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        r = build_retriever(chunks, "hybrid", route=True, route_weight=w)
        out.append({"weight": w, **{sp: retrieval_metrics(r, split(qs, sp)) for sp in ("dev", "test")}})
    return out


# --------------------------------------------------------------- grounding
def evidence_for(claim, chunks):
    ev = {c.id: c.text for c in chunks if any(e in c.text for e in claim["evidence"])}
    assert ev, f"no evidence chunk for claim {claim['id']}"
    return ev


def predict(claim, ev, threshold, mode):
    s = check_sentence(claim["claim"], ev, threshold)
    lex_ok = s.support >= threshold
    num_ok = not s.missing_numbers
    ent_ok = not s.missing_entities
    ok = {"lexical": lex_ok, "numeric": num_ok, "lexical+numeric": lex_ok and num_ok,
          "lexical+numeric+entity": lex_ok and num_ok and ent_ok}[mode]
    return 1 if ok else 0


MODES = ("lexical", "numeric", "lexical+numeric", "lexical+numeric+entity")


def prf(claims, preds):
    # positive class = UNSUPPORTED (that's what we want to catch)
    tp = sum(1 for c, p in zip(claims, preds, strict=True) if c["label"] == 0 and p == 0)
    fp = sum(1 for c, p in zip(claims, preds, strict=True) if c["label"] == 1 and p == 0)
    fn = sum(1 for c, p in zip(claims, preds, strict=True) if c["label"] == 0 and p == 1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = sum(1 for c, p in zip(claims, preds, strict=True) if c["label"] == p) / len(claims)
    return {"precision": prec, "recall": rec, "f1": f1, "accuracy": acc, "n": len(claims)}


def run_grounding(resume, claims):
    chunks = section_chunks(resume)
    evs = {c["id"]: evidence_for(c, chunks) for c in claims}
    dev, test = split(claims, "dev"), split(claims, "test")
    thresholds = [round(0.3 + 0.05 * i, 2) for i in range(12)]  # 0.30 .. 0.85

    results, sweep = {}, []
    for mode in MODES:
        best_t, best_f1 = 0.6, -1
        for t in thresholds:
            f1 = prf(dev, [predict(c, evs[c["id"]], t, mode) for c in dev])["f1"]
            if mode == MODES[-1]:
                sweep.append({"threshold": t, "dev_f1": f1})
            if f1 > best_f1 + 1e-9:
                best_t, best_f1 = t, f1
        test_preds = [predict(c, evs[c["id"]], best_t, mode) for c in test]
        results[mode] = {"threshold": best_t, "dev_f1": best_f1, "test": prf(test, test_preds)}

    # per error type, all 52 claims, best combined threshold
    t = results[MODES[-1]]["threshold"]
    by_kind = {}
    for c in claims:
        p = predict(c, evs[c["id"]], t, MODES[-1])
        k = by_kind.setdefault(c["kind"], {"n": 0, "correct": 0, "label": c["label"]})
        k["n"] += 1
        k["correct"] += int(p == c["label"])
    errors = [{"id": c["id"], "claim": c["claim"], "label": c["label"], "kind": c["kind"],
               "support": round(check_sentence(c["claim"], evs[c["id"]], t).support, 2)}
              for c in claims if predict(c, evs[c["id"]], t, MODES[-1]) != c["label"]]
    return {"modes": results, "sweep": sweep, "by_kind": by_kind, "errors": errors}


# ------------------------------------------------------------- end to end
def run_e2e(qs):
    agent = ResumeAgent(load_resume(RESUME), Settings(), llm=None)
    rows, t0 = [], time.perf_counter()
    for q in qs:
        r = agent.ask(q["q"])
        ok = any(" ".join(s.split()) in " ".join(r["answer"].split()) for s in q["spans"])
        rows.append({"id": q["id"], "q": q["q"], "ok": ok, "answer": r["answer"],
                     "grounding": r["grounding"].get("score")})
    ms = (time.perf_counter() - t0) * 1000 / len(qs)
    acc = {sp: mean(r["ok"] for r in rows if r["id"] in {q["id"] for q in split(qs, sp)})
           for sp in ("dev", "test")}
    return {"accuracy": acc, "ms_per_question": ms, "failures": [r for r in rows if not r["ok"]]}


# ------------------------------------------------------------------ report
def pct(x):
    return f"{100 * x:.1f}"


def write_report(ret, sweep, gr, e2e):
    L = ["# Results", "",
         "Generated by `python eval/run_eval.py`. Sample resume: `data/resume/sample_resume.json`.",
         "Dev = odd ids, test = even ids. Numbers below are on **test** unless marked.", "",
         "## 1. Retrieval (48 questions, 24 test)", "",
         "| chunking | retriever | routing | Hit@1 | Hit@3 | MRR@10 | words in top-3 |",
         "|---|---|---|---|---|---|---|"]
    for r in ret:
        m = r["test"]
        L.append(f"| {r['chunking']} | {r['retriever']} | {'yes' if r['route'] else '-'} | {pct(m['hit@1'])} | "
                 f"{pct(m['hit@3'])} | {m['mrr@10']:.3f} | {m['ctx_words@3']:.0f} |")

    L += ["", "### Lexical vs paraphrased questions (test, Hit@1)", "",
          "| chunking | retriever | routing | lexical | paraphrase |", "|---|---|---|---|---|"]
    for r in ret:
        if r["chunking"].startswith("section") or r["retriever"] == "hybrid":
            L.append(f"| {r['chunking']} | {r['retriever']} | {'yes' if r['route'] else '-'} | "
                     f"{pct(r['lexical']['hit@1'])} (n={r['lexical']['n']}) | "
                     f"{pct(r['paraphrase']['hit@1'])} (n={r['paraphrase']['n']}) |")

    L += ["", "### Route weight sweep (section chunks, hybrid)", "",
          "| weight | dev Hit@1 | dev MRR | test Hit@1 | test MRR |", "|---|---|---|---|---|"]
    for s in sweep:
        L.append(f"| {s['weight']} | {pct(s['dev']['hit@1'])} | {s['dev']['mrr@10']:.3f} | "
                 f"{pct(s['test']['hit@1'])} | {s['test']['mrr@10']:.3f} |")

    L += ["", "## 2. Grounding check (52 claims, 26 test)", "",
          "Positive class = *unsupported* claim. Threshold chosen on dev.", "",
          "| signal | threshold | dev F1 | test precision | test recall | test F1 | test accuracy |",
          "|---|---|---|---|---|---|---|"]
    for mode, v in gr["modes"].items():
        t = v["test"]
        L.append(f"| {mode} | {v['threshold']} | {v['dev_f1']:.3f} | {pct(t['precision'])} | "
                 f"{pct(t['recall'])} | {t['f1']:.3f} | {pct(t['accuracy'])} |")
    L += ["", "Dev-set F1 of the full check by threshold: "
          + ", ".join(f"{x['threshold']}: {x['dev_f1']:.2f}" for x in gr["sweep"]), ""]
    L += ["", "### By error type (all 52 claims, full check)", "",
          "| kind | label | n | correct |", "|---|---|---|---|"]
    for k, v in sorted(gr["by_kind"].items(), key=lambda kv: (kv[1]["label"], kv[0])):
        L.append(f"| {k} | {'supported' if v['label'] else 'unsupported'} | {v['n']} | {v['correct']} |")
    L += ["", "### Misclassified claims", ""]
    for e in gr["errors"]:
        L.append(f"- #{e['id']} ({e['kind']}, {'supported' if e['label'] else 'unsupported'}, "
                 f"support={e['support']}): {e['claim']}")

    L += ["", "## 3. End to end, offline extractive agent", "",
          f"Gold span appears in the answer: dev {pct(e2e['accuracy']['dev'])}%, "
          f"test {pct(e2e['accuracy']['test'])}%. "
          "(Latency is in results.json; it's a few ms per question on a laptop CPU.)", "", "Failures:", ""]
    for f in e2e["failures"]:
        first = f["answer"].splitlines()[0] if f["answer"] else ""
        L.append(f"- #{f['id']} *{f['q']}* -> {first[:110]}")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", nargs="?", const="sentence-transformers/all-MiniLM-L6-v2", default=None)
    args = ap.parse_args()

    resume = load_resume(RESUME)
    qs = load_jsonl(DATA / "retrieval_qa.jsonl")
    claims = load_jsonl(DATA / "grounding_claims.jsonl")

    ret = run_retrieval(resume, qs, args.dense)
    sweep = sweep_route_weight(resume, qs)
    gr = run_grounding(resume, claims)
    e2e = run_e2e(qs)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"retrieval": ret, "route_sweep": sweep,
                                                  "grounding": gr, "e2e": e2e}, indent=2))
    report = write_report(ret, sweep, gr, e2e)
    (OUT / "results.md").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
