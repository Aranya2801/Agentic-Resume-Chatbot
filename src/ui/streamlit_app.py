"""Streamlit chat UI.

Runs the agent in-process by default. Set API_URL=http://localhost:8000 to
talk to the FastAPI backend instead (that's what docker-compose does).

    streamlit run src/ui/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # so `src` imports work under streamlit

import streamlit as st  # noqa: E402

API_URL = os.getenv("API_URL", "").rstrip("/")

st.set_page_config(page_title="Resume chatbot", page_icon="💬", layout="centered")


@st.cache_resource
def local_agent():
    from src.agent import ResumeAgent
    return ResumeAgent.from_settings()


def ask(question: str, history: list[tuple[str, str]]) -> dict:
    if API_URL:
        import httpx
        r = httpx.post(f"{API_URL}/chat", json={"message": question,
                                               "session_id": st.session_state.get("sid")}, timeout=120)
        r.raise_for_status()
        data = r.json()
        st.session_state.sid = data["session_id"]
        return data
    return local_agent().ask(question, history)


if "messages" not in st.session_state:
    st.session_state.messages = []  # list of dicts: role, content, meta

with st.sidebar:
    st.subheader("Settings")
    show_trace = st.toggle("Show agent steps", value=True)
    show_sources = st.toggle("Show sources", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.pop("sid", None)
        st.rerun()
    if not API_URL:
        agent = local_agent()
        st.caption(f"Resume: **{agent.resume.name}** · {len(agent.chunks)} chunks · "
                   f"LLM: {type(agent.llm).__name__ if agent.llm else 'none (extractive)'}")
    st.markdown("Try: *Where did you study?* · *How many years of PyTorch?* · "
                "*What's PaperTrail?* · paste a job description")

st.title("Ask me about my resume")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        meta = m.get("meta")
        if meta and show_sources and meta.get("sources"):
            with st.expander(f"Sources ({len(meta['sources'])})"):
                for s in meta["sources"]:
                    st.markdown(f"**[{s['id']}] {s['title']}**")
                    st.text(s["text"])
        if meta and show_trace:
            g = meta.get("grounding") or {}
            label = f"Agent steps · grounding {g['score']:.2f}" if "score" in g else "Agent steps"
            with st.expander(label):
                st.code("\n".join(meta.get("trace", [])), language=None)

if prompt := st.chat_input("Ask about experience, projects, skills..."):
    history = [(m["role"], m["content"]) for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.spinner("Thinking..."):
        try:
            res = ask(prompt, history)
            st.session_state.messages.append({"role": "assistant", "content": res["answer"], "meta": res})
        except Exception as e:
            st.session_state.messages.append({"role": "assistant", "content": f"Something broke: `{e}`"})
    st.rerun()
