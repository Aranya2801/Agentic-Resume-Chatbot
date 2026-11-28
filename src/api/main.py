"""FastAPI backend.

    GET  /health
    POST /chat            {"message": "...", "session_id": "optional"}
    POST /chat/stream     same body, Server-Sent Events: one `step` event per
                          graph node, then a `result` event
    POST /match           {"job_description": "..."}  -> deterministic skill match
    GET  /resume/chunks   what the retriever is searching over (handy for debugging)

Sessions live in memory. Fine for a personal bot; put Redis behind
`SessionStore` if you ever run more than one worker.
"""

from __future__ import annotations

import json
import uuid
from collections import OrderedDict
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src import __version__
from src.agent import ResumeAgent
from src.tools import match_job_description


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    session_id: str | None = None


class MatchRequest(BaseModel):
    job_description: str = Field(min_length=20, max_length=20000)


class SessionStore:
    def __init__(self, max_sessions: int = 500, max_turns: int = 20):
        self.data: OrderedDict[str, list[tuple[str, str]]] = OrderedDict()
        self.max_sessions, self.max_turns = max_sessions, max_turns

    def get(self, sid: str) -> list[tuple[str, str]]:
        if sid in self.data:
            self.data.move_to_end(sid)
        return list(self.data.get(sid, []))

    def add(self, sid: str, user: str, bot: str) -> None:
        hist = self.data.setdefault(sid, [])
        hist += [("user", user), ("assistant", bot)]
        del hist[: max(0, len(hist) - 2 * self.max_turns)]
        self.data.move_to_end(sid)
        while len(self.data) > self.max_sessions:
            self.data.popitem(last=False)


@lru_cache(maxsize=1)
def get_agent() -> ResumeAgent:
    return ResumeAgent.from_settings()


app = FastAPI(title="Resume chatbot", version=__version__)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
sessions = SessionStore()


@app.get("/health")
def health():
    agent = get_agent()
    return {"status": "ok", "version": __version__, "resume": agent.resume.name,
            "chunks": len(agent.chunks), "llm": type(agent.llm).__name__ if agent.llm else "none",
            "retriever": agent.retriever.name}


@app.post("/chat")
def chat(req: ChatRequest):
    sid = req.session_id or uuid.uuid4().hex
    result = get_agent().ask(req.message, sessions.get(sid))
    sessions.add(sid, req.message, result["answer"])
    return {"session_id": sid, **result}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    sid = req.session_id or uuid.uuid4().hex
    agent, history = get_agent(), sessions.get(sid)

    def events():
        yield _sse("session", {"session_id": sid})
        try:
            for ev in agent.stream(req.message, history):
                if "result" in ev:
                    sessions.add(sid, req.message, ev["result"]["answer"])
                    yield _sse("result", ev["result"])
                else:
                    yield _sse("step", ev)
        except Exception as e:  # surface errors to the client instead of a dead stream
            yield _sse("error", {"detail": str(e)})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/match")
def match(req: MatchRequest):
    r = match_job_description(get_agent().resume, req.job_description)
    return {"score": r.score, "matched": r.matched, "missing": r.missing,
            "required_missing": r.required_missing}


@app.get("/resume/chunks")
def chunks():
    return [c.to_dict() for c in get_agent().chunks]


@app.delete("/chat/{session_id}")
def reset(session_id: str):
    if session_id not in sessions.data:
        raise HTTPException(404, "no such session")
    del sessions.data[session_id]
    return {"ok": True}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"
