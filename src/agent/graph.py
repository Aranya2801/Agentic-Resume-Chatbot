"""The agent, as a LangGraph state machine.

    route ──► tool? ──► retrieve ──► generate ──► verify ──► finalize
                            ▲                        │
                            └──── rewrite ◄──────────┘  (unsupported claims,
                                                          retries left)

- route:    rule-based. Picks qa / experience / jd_match / cover_letter. Four
            routes with clear surface cues don't need an LLM call per turn,
            and regexes are free and unit-testable.
- tool:     deterministic tools (years of experience, JD matching). Their
            output goes into the prompt *and* into the evidence for verify.
- verify:   sentence-level grounding check (grounding.py). If something is
            unsupported, rewrite the query, widen top-k, regenerate once.
- finalize: drop sentences that still aren't supported, attach citations.

With provider "none" there's no LLM: generate becomes extractive (picks the
best matching lines from retrieved chunks). Handy for demos without a key and
it's what the tests and CI run against.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import Settings, load_settings
from src.resume import Resume, load_resume
from src.retrieval import build_retriever, section_chunks
from src.retrieval.routing import detect_sections
from src.retrieval.text import tokenize
from src.tools import canonical, experience_summary, match_job_description

from . import prompts
from .grounding import check_answer, split_sentences
from .llm import build_llm


class AgentState(TypedDict, total=False):
    question: str
    history: list[tuple[str, str]]
    route: str
    query: str
    top_k: int
    hits: list[dict]
    tool_output: str
    answer: str
    grounding: dict
    attempts: int
    unsupported: list[str]
    trace: list[str]


_FOLLOW_UP = re.compile(r"\b(it|that|this|there|they|those|them|he|she)\b", re.I)
_YEARS = re.compile(r"how (many|much|long)\b.*\b(years?|months?|experience)|years of|total experience|"
                    r"how long (have|did|were)", re.I)
_JD_WORDS = re.compile(r"(requirements?|responsibilities|qualifications|must have|job description|"
                       r"we are looking|you will|nice to have)", re.I)


class ResumeAgent:
    def __init__(self, resume: Resume, settings: Settings | None = None, llm: Any = "auto"):
        self.resume = resume
        self.settings = settings or load_settings()
        r = self.settings.retrieval
        self.chunks = section_chunks(resume)
        self.retriever = build_retriever(self.chunks, r["kind"], r.get("dense_model"), r.get("route", True))
        self.llm = build_llm(**self.settings.llm) if llm == "auto" else llm
        self.graph = self._build_graph()

    @classmethod
    def from_settings(cls, settings: Settings | None = None, **kw) -> ResumeAgent:
        settings = settings or load_settings()
        return cls(load_resume(settings.path(settings.resume_path)), settings, **kw)

    # ------------------------------------------------------------------ graph
    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("route", self.route)
        g.add_node("tool", self.run_tool)
        g.add_node("retrieve", self.retrieve)
        g.add_node("generate", self.generate)
        g.add_node("verify", self.verify)
        g.add_node("rewrite", self.rewrite)
        g.add_node("finalize", self.finalize)

        g.add_edge(START, "route")
        g.add_conditional_edges("route", lambda s: "tool" if s["route"] in {"experience", "jd_match"} else "retrieve",
                                {"tool": "tool", "retrieve": "retrieve"})
        g.add_edge("tool", "retrieve")
        g.add_edge("retrieve", "generate")
        g.add_edge("generate", "verify")
        g.add_conditional_edges("verify", self._should_retry, {"retry": "rewrite", "done": "finalize"})
        g.add_edge("rewrite", "retrieve")
        g.add_edge("finalize", END)
        return g.compile()

    # ------------------------------------------------------------------ nodes
    def route(self, state: AgentState) -> AgentState:
        q = state["question"]
        if re.search(r"cover letter", q, re.I):
            route = "cover_letter"
        elif len(q) > 200 and len(_JD_WORDS.findall(q)) >= 1:
            route = "jd_match"
        elif _YEARS.search(q):
            route = "experience"
        else:
            route = "qa"

        query = q
        history = state.get("history") or []
        # follow-ups like "what tech did you use there?" need the previous turn
        last_user = next((t for role, t in reversed(history) if role == "user"), None)
        if last_user and len(q.split()) <= 12 and _FOLLOW_UP.search(q):
            query = f"{last_user} {q}"
        if route == "jd_match":
            query = "skills experience " + " ".join(tokenize(q)[:60])

        return {"route": route, "query": query, "attempts": 0, "top_k": self.settings.retrieval["top_k"],
                "trace": [f"route -> {route}"]}

    def run_tool(self, state: AgentState) -> AgentState:
        q = state["question"]
        if state["route"] == "experience":
            kw = self._skill_in(q)
            out = experience_summary(self.resume, kw).as_text()
            name = f"experience_summary(keyword={kw!r})"
        else:
            jd = re.sub(r"^.*?(job description|jd)\s*[:\-]?", "", q, count=1, flags=re.I | re.S)
            out = match_job_description(self.resume, jd).as_text()
            name = "match_job_description"
        return {"tool_output": out, "trace": state["trace"] + [f"tool {name}"]}

    def retrieve(self, state: AgentState) -> AgentState:
        hits = self.retriever.search(state["query"], state["top_k"])
        payload = [{"id": h.chunk.id, "title": h.chunk.title, "section": h.chunk.section,
                    "text": h.chunk.text, "score": round(h.score, 4)} for h in hits]
        return {"hits": payload, "trace": state["trace"] + [f"retrieve k={state['top_k']} -> "
                                                            + ", ".join(h["id"] for h in payload)]}

    def generate(self, state: AgentState) -> AgentState:
        if self.llm is None:
            answer = self._extractive(state)
        else:
            answer = self._llm_answer(state)
        return {"answer": answer, "trace": state["trace"] + ["generate"]}

    def verify(self, state: AgentState) -> AgentState:
        if state["route"] == "cover_letter" and self.llm is None:
            return {"grounding": {}, "unsupported": [], "trace": state["trace"] + ["verify skipped"]}
        report = check_answer(state["answer"], self._evidence(state), self.settings.agent["grounding_threshold"])
        d = report.to_dict()
        return {"grounding": d, "unsupported": [u["text"] for u in d["unsupported"]],
                "attempts": state.get("attempts", 0) + 1,
                "trace": state["trace"] + [f"verify score={d['score']} unsupported={len(d['unsupported'])}"]}

    def _should_retry(self, state: AgentState) -> str:
        if (state["unsupported"] and self.llm is not None and state["route"] != "cover_letter"
                and state["attempts"] <= self.settings.agent["max_retries"]):
            return "retry"
        return "done"

    def rewrite(self, state: AgentState) -> AgentState:
        q = state["question"]
        try:
            msg = self.llm.invoke(prompts.REWRITE.format(question=q, unsupported="; ".join(state["unsupported"])))
            new_q = msg.content.strip().strip('"')[:300] or q
        except Exception:  # rewriting is best-effort, don't kill the turn
            new_q = q
        return {"query": new_q, "top_k": state["top_k"] + 2,
                "trace": state["trace"] + [f"rewrite -> {new_q!r}"]}

    def finalize(self, state: AgentState) -> AgentState:
        answer = state["answer"]
        unsupported = set(state.get("unsupported") or [])
        dropped = 0
        if unsupported and self.settings.agent["drop_unsupported"] and state["route"] != "cover_letter":
            report = check_answer(answer, self._evidence(state), self.settings.agent["grounding_threshold"])
            keep = [s.raw for s in report.sentences if s.supported or s.skipped]
            dropped = len(report.sentences) - len(keep)
            if keep and dropped:
                answer = " ".join(keep) + (f"\n\n_(Left out {dropped} sentence{'s' * (dropped > 1)} "
                                           "I couldn't verify against the resume.)_")
            elif not keep:
                answer = "I couldn't find a reliable answer to that in the resume."
        return {"answer": answer, "trace": state["trace"] + [f"finalize dropped={dropped}"]}

    # ------------------------------------------------------------- helpers
    def _skill_in(self, q: str) -> str | None:
        ql = q.lower()
        for s in sorted(self.resume.all_skills(), key=len, reverse=True):
            for form in {s.lower(), canonical(s)}:
                if re.search(rf"(?<![a-z0-9]){re.escape(form)}(?![a-z0-9])", ql):
                    return s
        return None

    def _evidence(self, state: AgentState) -> dict[str, str]:
        ev = {h["id"]: h["text"] for h in state.get("hits", [])}
        if state.get("tool_output"):
            ev["tool"] = state["tool_output"]
        return ev

    def _history_text(self, state: AgentState) -> str:
        n = self.settings.agent["history_turns"] * 2
        turns = (state.get("history") or [])[-n:]
        return "\n".join(f"{role}: {text}" for role, text in turns) or "(none)"

    def _excerpts(self, state: AgentState) -> str:
        return "\n\n".join(f"[{h['id']}] {h['text']}" for h in state["hits"])

    def _tool_block(self, state: AgentState) -> str:
        return f"Tool result [tool]:\n{state['tool_output']}\n\n" if state.get("tool_output") else ""

    def _llm_answer(self, state: AgentState) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        if state["route"] == "cover_letter":
            user = prompts.COVER_LETTER.format(name=self.resume.name, jd=state["question"],
                                               excerpts=self._excerpts(state), tool_block=self._tool_block(state))
        else:
            user = prompts.CONTEXT.format(excerpts=self._excerpts(state), tool_block=self._tool_block(state),
                                          history=self._history_text(state), question=state["question"])
            if state.get("unsupported"):
                bullets = "\n".join(f"- {u}" for u in state["unsupported"])
                user += "\n\n" + prompts.RETRY_NOTE.format(unsupported=bullets)
        msgs = [SystemMessage(prompts.SYSTEM.format(name=self.resume.name)), HumanMessage(user)]
        return self.llm.invoke(msgs).content.strip()

    def _extractive(self, state: AgentState) -> str:
        if state["route"] == "cover_letter":
            return ("Cover letters need an LLM. Set LLM_PROVIDER (openai, anthropic, groq or ollama) "
                    "in .env and try again.")
        if state.get("tool_output"):
            # the tool output already *is* the answer; padding it with extra
            # retrieved lines just made it harder to read
            return state["tool_output"] + " [tool]"

        hits = state["hits"]
        if not hits:
            return "The resume doesn't seem to cover that."
        q = set(tokenize(state["query"]))
        top = hits[0]
        top_lines = [ln.strip("- ").strip() for ln in top["text"].split("\n")[1:] if ln.strip()]
        title_hit = bool(q & set(tokenize(top.get("title", ""))))
        routed_hit = top["section"] in detect_sections(state["query"])

        # "what is PaperTrail" / "any awards?" - the question is *about* the top
        # chunk as a whole, so summarise that chunk instead of hunting for lines
        if (title_hit or routed_hit) and top["section"] not in {"skills"}:
            # rank the body by what the question asks *beyond* the title words,
            # so "what database did you use at Lumen" lands on the Tech line
            rest = q - set(tokenize(top.get("title", "")))
            order = sorted(range(len(top_lines)),
                           key=lambda i: (-len(rest & set(tokenize(top_lines[i]))), i))
            body = [top_lines[i] for i in order[:3]] or [top["title"]]
            if top["section"] in {"experience", "education"}:
                body = [top["title"].split(": ", 1)[-1]] + body[:2]
            return "\n".join(f"{ln.rstrip('.')}. [{top['id']}]" for ln in body)

        scored = []
        for rank, h in enumerate(hits):
            for ln in (x.strip("- ").strip() for x in h["text"].split("\n")):
                if len(ln.split()) < 2:
                    continue
                overlap = len(q & set(tokenize(ln)))
                if overlap:
                    scored.append((overlap - 0.1 * rank, ln, h["id"]))
        if not scored:
            return "The resume doesn't seem to cover that."
        scored.sort(key=lambda x: x[0], reverse=True)
        best = scored[0][0]
        picked, seen = [], set()
        for sc, ln, cid in scored:
            # keep only lines that are about as good as the best one; stops
            # "Tech used" lines from three different projects piling up
            if sc < best - 1 or ln in seen:
                continue
            seen.add(ln)
            picked.append(f"{ln.rstrip('.')}. [{cid}]")
            if len(picked) == 3:
                break
        return "\n".join(picked)

    # ----------------------------------------------------------------- API
    def ask(self, question: str, history: list[tuple[str, str]] | None = None) -> dict:
        final = self.graph.invoke({"question": question, "history": history or []})
        return self._result(final)

    def stream(self, question: str, history: list[tuple[str, str]] | None = None) -> Iterator[dict]:
        """Yields {"node": name, "trace": last trace line} per step, then {"result": ...}."""
        state: dict = {"question": question, "history": history or []}
        for update in self.graph.stream(state, stream_mode="updates"):
            for node, delta in update.items():
                state.update(delta or {})
                yield {"node": node, "trace": (delta or {}).get("trace", [""])[-1]}
        yield {"result": self._result(state)}

    @staticmethod
    def _result(s: dict) -> dict:
        cited = sorted(set(re.findall(r"\[((?:c|w|h)\d+|tool)\]", s.get("answer", ""))))
        return {
            "answer": s.get("answer", ""),
            "route": s.get("route"),
            "citations": cited,
            "sources": [h for h in s.get("hits", []) if h["id"] in cited],
            "grounding": s.get("grounding", {}),
            "trace": s.get("trace", []),
        }


__all__ = ["ResumeAgent", "AgentState", "split_sentences"]
