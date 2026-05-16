<div align="center">

<img src="assets/images/banner.svg" alt="Agentic Resume Chatbot" width="100%"/>

<br/>

# 🤖 Agentic Resume Chatbot
### *Production-Grade LangGraph Agent with RAG, Multi-Tool Orchestration & Real-Time Streaming*

<br/>

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-1C3C3C?style=for-the-badge&logo=chainlink&logoColor=white)](https://langchain.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1%2B-6E40C9?style=for-the-badge)](https://langchain-ai.github.io/langgraph/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<br/>

[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=flat-square&logo=streamlit)](https://streamlit.io)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Store-0057B8?style=flat-square)](https://faiss.ai)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker)](https://docker.com)
[![CI/CD](https://img.shields.io/github/actions/workflow/status/Aranya2801/Agentic-Resume-Chatbot/ci.yml?branch=main&label=CI%2FCD&style=flat-square)](https://github.com/Aranya2801/Agentic-Resume-Chatbot/actions)
[![Code Style](https://img.shields.io/badge/Code_Style-Black-black?style=flat-square)](https://black.readthedocs.io)

<br/>

> **"Not just a chatbot — a fully agentic AI that thinks, plans, uses tools, and answers as YOU."**

<br/>

[🚀 Quick Start](#-quick-start) •
[🧠 Architecture](#-system-architecture) •
[🛠️ Tools & Agents](#️-tools--agent-design) •
[📊 Evaluation](#-evaluation--benchmarks) •
[🖥️ Demo](#️-live-demo) •
[🗺️ Roadmap](#️-roadmap)

</div>

---

## 📋 Table of Contents

<details>
<summary>Click to expand</summary>

- [🌟 Overview](#-overview)
- [✨ Key Features](#-key-features)
- [🏗️ Project Architecture](#️-project-architecture)
- [🧠 System Architecture](#-system-architecture)
- [🛠️ Tools & Agent Design](#️-tools--agent-design)
- [📦 Tech Stack](#-tech-stack)
- [🚀 Quick Start](#-quick-start)
- [⚙️ Installation](#️-installation)
- [📝 Resume Configuration](#-resume-configuration)
- [🖥️ Live Demo](#️-live-demo)
- [📊 Evaluation & Benchmarks](#-evaluation--benchmarks)
- [🔧 Configuration](#-configuration)
- [☁️ Deployment](#️-deployment)
- [🧪 Testing](#-testing)
- [🗺️ Roadmap](#️-roadmap)
- [🤝 Contributing](#-contributing)
- [📜 License](#-license)

</details>

---

## 🌟 Overview

**Agentic Resume Chatbot** is a **production-grade, research-quality AI agent** that acts as your intelligent personal career assistant. Unlike simple FAQ chatbots, this system uses a **LangGraph state machine** with multi-tool orchestration to reason over your resume, adapt dynamically to any question, and maintain a persistent, context-aware conversation.

It's designed to answer questions like a senior professional would — with nuance, specificity, and supporting evidence drawn from your actual documents.

### What Makes It "Agentic"?

| Traditional Chatbot | **Agentic Resume Chatbot** |
|---|---|
| Fixed prompts → fixed answers | Plans multi-step reasoning |
| No memory between sessions | Persistent conversation memory |
| Single LLM call | Tool selection → execution → synthesis |
| Hallucination-prone | Grounded in your actual resume (RAG) |
| Static | Adapts to follow-up questions |
| No self-correction | Reflects and retries on uncertainty |

---

## ✨ Key Features

<table>
<tr>
<td width="50%">

### 🧠 Agent Intelligence
- ✅ **LangGraph State Machine** — structured multi-step reasoning
- ✅ **ReAct + Plan-and-Execute** hybrid architecture
- ✅ **Self-reflection** — agent evaluates its own answers
- ✅ **Uncertainty detection** — knows when to say "I don't know"
- ✅ **Conditional branching** — different paths for different question types
- ✅ **Human-in-the-loop** checkpoints
- ✅ **Multi-turn context** across long conversations

</td>
<td width="50%">

### ⚡ Technical Excellence
- ✅ **RAG Pipeline** with FAISS + HuggingFace embeddings
- ✅ **8 Custom Tools** — search, web, calendar, LinkedIn, etc.
- ✅ **Real-time SSE streaming** of agent thoughts & responses
- ✅ **FastAPI backend** with async WebSocket support
- ✅ **Streamlit UI** with animated typing indicators
- ✅ **Conversation summarization** for long sessions
- ✅ **Docker + CI/CD** fully production-ready

</td>
</tr>
</table>

---

## 🏗️ Project Architecture

```
Agentic-Resume-Chatbot/
│
├── 📁 src/
│   ├── 📁 agents/                    # LangGraph Agent Logic
│   │   ├── graph.py                  # Main StateGraph definition
│   │   ├── state.py                  # AgentState TypedDict
│   │   ├── nodes.py                  # Graph nodes (planner, executor, reflector)
│   │   └── router.py                 # Conditional edge routing logic
│   │
│   ├── 📁 chains/                    # LangChain Chains
│   │   ├── rag_chain.py              # Retrieval-Augmented Generation chain
│   │   ├── conversation_chain.py     # Multi-turn conversation with memory
│   │   └── summarization_chain.py    # Conversation summarizer
│   │
│   ├── 📁 tools/                     # Agent Tools (8 custom tools)
│   │   ├── resume_search.py          # FAISS semantic search over resume
│   │   ├── web_search.py             # Real-time web search (Tavily)
│   │   ├── skills_analyzer.py        # Skill extraction & gap analysis
│   │   ├── experience_calculator.py  # YoE and timeline computations
│   │   ├── cover_letter_writer.py    # AI cover letter generator
│   │   ├── interview_coach.py        # Mock interview Q&A generator
│   │   ├── linkedin_formatter.py     # LinkedIn profile section generator
│   │   └── job_matcher.py            # JD ↔ resume skill matching
│   │
│   ├── 📁 memory/                    # Conversation Memory
│   │   ├── buffer_memory.py          # Short-term buffer window memory
│   │   ├── summary_memory.py         # Long-term summary memory
│   │   └── vector_memory.py          # Semantic search over conversation history
│   │
│   ├── 📁 parsers/                   # Document Parsers
│   │   ├── resume_parser.py          # PDF/DOCX → structured Resume dataclass
│   │   ├── jd_parser.py              # Job description parser
│   │   └── validators.py             # Pydantic output validators
│   │
│   ├── 📁 evaluation/                # Evaluation Framework
│   │   ├── faithfulness.py           # RAG faithfulness scoring (RAGAS)
│   │   ├── relevance.py              # Answer relevance evaluation
│   │   └── benchmark.py              # Full benchmark runner
│   │
│   ├── 📁 api/                       # FastAPI Backend
│   │   ├── main.py                   # FastAPI app + WebSocket + SSE
│   │   ├── routes/                   # Route handlers
│   │   └── schemas.py                # Pydantic request/response schemas
│   │
│   └── 📁 ui/                        # Streamlit Frontend
│       └── streamlit_app.py          # Full Streamlit chat UI
│
├── 📁 data/
│   ├── resume/                       # Your resume files (PDF, DOCX, JSON)
│   ├── knowledge_base/               # Additional context documents
│   └── conversations/                # Persisted conversation histories
│
├── 📁 configs/
│   ├── config.yaml                   # Main configuration
│   └── prompts/                      # All LLM prompt templates
│       ├── system_prompt.txt
│       ├── planner_prompt.txt
│       └── reflector_prompt.txt
│
├── 📁 tests/                         # Unit & Integration Tests
├── 📁 notebooks/                     # Jupyter exploration notebooks
├── 📁 scripts/                       # Setup and utility scripts
├── 📁 .github/                       # CI/CD & templates
├── 🐋 Dockerfile
├── 🐋 docker-compose.yml
├── 📋 requirements.txt
├── ⚙️  setup.py
├── 📄 LICENSE
└── 📖 README.md
```

---

## 🧠 System Architecture

### LangGraph Agent State Machine

```
                    ┌─────────────────────────────────┐
                    │         USER MESSAGE              │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │      INTENT CLASSIFIER            │
                    │  (resume_q / career_q / general) │
                    └──────────────┬──────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                     │
    ┌─────────▼──────┐   ┌────────▼───────┐   ┌────────▼──────┐
    │   PLANNER       │   │  DIRECT RAG    │   │   GENERAL     │
    │  (complex Q)    │   │  (simple Q)    │   │  FALLBACK     │
    └─────────┬──────┘   └────────┬───────┘   └────────┬──────┘
              │                    │                     │
    ┌─────────▼──────┐            │                     │
    │  TOOL EXECUTOR  │◄───────────┘                     │
    │                 │                                   │
    │ ┌─────────────┐ │                                   │
    │ │resume_search│ │                                   │
    │ │web_search   │ │                                   │
    │ │skills_anal. │ │                                   │
    │ │cover_letter │ │                                   │
    │ │interview_q  │ │                                   │
    │ └─────────────┘ │                                   │
    └─────────┬──────┘                                   │
              │                                           │
    ┌─────────▼──────┐                                   │
    │   REFLECTOR     │                                   │
    │ (self-evaluate) │                                   │
    └─────────┬──────┘                                   │
              │                                           │
    ┌─────────▼──────┐                                   │
    │ quality ≥ 0.8? │                                   │
    │ YES → respond  │◄──────────────────────────────────┘
    │ NO  → retry    │
    └─────────┬──────┘
              │
    ┌─────────▼──────┐
    │  RESPONSE       │
    │  SYNTHESIZER    │
    └─────────┬──────┘
              │
    ┌─────────▼──────┐
    │  STREAM TO USER │  (SSE / WebSocket)
    └────────────────┘
```

### RAG Pipeline

```
Your Resume (PDF/DOCX/JSON)
         │
    ┌────▼───────────────┐
    │  Document Loader    │  (UnstructuredPDF, Docx2txt)
    └────┬───────────────┘
         │
    ┌────▼───────────────┐
    │  Semantic Chunking  │  RecursiveCharacterSplitter
    │  chunk_size=512     │  + sentence boundary awareness
    └────┬───────────────┘
         │
    ┌────▼───────────────┐
    │  Embeddings         │  text-embedding-3-large (OpenAI)
    │                     │  or all-mpnet-base-v2 (local, free)
    └────┬───────────────┘
         │
    ┌────▼───────────────┐
    │  FAISS Index        │  L2 / inner product similarity
    │  + BM25 Hybrid      │  sparse + dense retrieval
    └────┬───────────────┘
         │
    ┌────▼───────────────┐
    │  Re-Ranker          │  cross-encoder/ms-marco-MiniLM-L6
    │  (Cohere / local)   │
    └────┬───────────────┘
         │
    ┌────▼───────────────┐
    │  Top-K Chunks →     │  Injected into LLM context
    │  LLM Synthesis      │
    └────────────────────┘
```

---

## 🛠️ Tools & Agent Design

The agent has access to **8 custom tools**:

| Tool | Trigger | What It Does |
|------|---------|--------------|
| `search_resume_db` | Any question about skills/experience | FAISS semantic search over parsed resume |
| `web_search` | "What is X?", current events | Tavily real-time web search |
| `analyze_skills` | "Do I qualify for X role?" | Extracts skills, finds gaps vs. JD |
| `calculate_experience` | "How many years in Y?" | Precise timeline math from work history |
| `write_cover_letter` | "Write a cover letter for X" | Personalized, ATS-optimized cover letter |
| `generate_interview_qa` | "Prepare me for X interview" | Role-specific mock Q&A with STAR format |
| `format_linkedin` | "Write my LinkedIn summary" | LinkedIn-optimized section generator |
| `match_job_description` | Paste any JD | Skill match %, missing skills, fit score |

### Agent Reasoning Example

```
User: "Am I a good fit for a Senior ML Engineer role at Google?"

[PLANNER] → Complex query, needs multiple tools
[TOOL 1] search_resume_db → Retrieved: 5 years ML experience, PyTorch, MLOps
[TOOL 2] web_search       → Retrieved: Google Senior ML Engineer JD requirements
[TOOL 3] analyze_skills   → Match: 87% | Missing: TPU experience, Go lang
[TOOL 4] calculate_experience → Computed: 5.3 years ML, 2.1 years MLOps
[REFLECTOR] → Quality score: 0.94 ✅ → Proceed to synthesis
[RESPONSE] → Detailed fit analysis with specific evidence + gap plan
```

---

## 📦 Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **LLM** | OpenAI GPT-4o / Claude 3.5 Sonnet | Core reasoning |
| **Agent Framework** | LangGraph 0.1+ | State machine orchestration |
| **Chains** | LangChain 0.2+ | Tool wrappers, chains |
| **Vector DB** | FAISS + ChromaDB | Resume semantic search |
| **Embeddings** | text-embedding-3-large | Document vectorization |
| **Re-ranker** | cross-encoder MS-MARCO | RAG precision boost |
| **Web Search** | Tavily API | Real-time information |
| **Memory** | LangChain ConversationBuffer + Summary | Multi-turn context |
| **API** | FastAPI + WebSocket + SSE | Backend streaming |
| **UI** | Streamlit + custom CSS | Chatbot interface |
| **Evaluation** | RAGAS + custom metrics | Answer quality scoring |
| **Resume Parser** | PyMuPDF + Docx2txt + spaCy | Document ingestion |
| **Containerization** | Docker + Docker Compose | Production deployment |
| **CI/CD** | GitHub Actions | Automated testing & deploy |
| **Monitoring** | LangSmith + Prometheus | Tracing & observability |

---

## 🚀 Quick Start

### ⚡ 60-Second Demo

```bash
git clone https://github.com/Aranya2801/Agentic-Resume-Chatbot.git
cd Agentic-Resume-Chatbot
pip install -r requirements.txt
cp .env.example .env          # Add your OPENAI_API_KEY
python scripts/ingest_resume.py --file data/resume/my_resume.pdf
streamlit run src/ui/streamlit_app.py
```

### Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aranya2801/Agentic-Resume-Chatbot/blob/main/notebooks/01_quickstart.ipynb)

---

## ⚙️ Installation

### Prerequisites

| Requirement | Version |
|---|---|
| Python | ≥ 3.11 |
| RAM | ≥ 8 GB |
| OpenAI API Key | Required (or Ollama for local) |
| Tavily API Key | Optional (web search) |

### Step-by-Step Setup

```bash
# 1. Clone
git clone https://github.com/Aranya2801/Agentic-Resume-Chatbot.git
cd Agentic-Resume-Chatbot

# 2. Virtual environment
python -m venv venv && source venv/bin/activate

# 3. Install
pip install -r requirements.txt

# 4. Environment variables
cp .env.example .env
# Edit .env — add OPENAI_API_KEY, TAVILY_API_KEY, etc.

# 5. Ingest your resume
python scripts/ingest_resume.py --file data/resume/your_resume.pdf

# 6a. Launch Streamlit UI
streamlit run src/ui/streamlit_app.py

# 6b. Launch FastAPI + API docs
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
# → API docs: http://localhost:8000/docs
```

### Using Ollama (100% Free / Local)

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull LLaMA 3.1 8B
ollama pull llama3.1

# In .env, set:
# LLM_PROVIDER=ollama
# OLLAMA_MODEL=llama3.1
# EMBEDDING_PROVIDER=local

streamlit run src/ui/streamlit_app.py
```

---

## 📝 Resume Configuration

Place your resume in `data/resume/` as any of:
- `my_resume.pdf` — parsed with PyMuPDF
- `my_resume.docx` — parsed with python-docx
- `my_resume.json` — structured format (most accurate)

**Example `my_resume.json` format:**

```json
{
  "personal": {
    "name": "Aranya Chakraborty",
    "email": "aranya@example.com",
    "linkedin": "linkedin.com/in/aranya",
    "location": "Kolkata, India"
  },
  "summary": "ML Engineer with 3+ years...",
  "experience": [
    {
      "company": "TechCorp",
      "role": "ML Engineer",
      "duration": "Jan 2022 – Present",
      "highlights": ["Built RAG pipelines", "Deployed 5 models to prod"]
    }
  ],
  "education": [
    {
      "institution": "IIT Kharagpur",
      "degree": "B.Tech Computer Science",
      "year": 2022
    }
  ],
  "skills": {
    "languages": ["Python", "SQL", "JavaScript"],
    "ml_frameworks": ["PyTorch", "TensorFlow", "HuggingFace"],
    "tools": ["Docker", "Kubernetes", "MLflow", "LangChain"]
  },
  "projects": [
    {
      "name": "ISRO Satellite Classifier",
      "tech": ["PyTorch", "EuroSAT", "FastAPI"],
      "description": "96.8% accuracy ensemble model for land-cover classification"
    }
  ]
}
```

---

## 🖥️ Live Demo

Launch the Streamlit dashboard:

```bash
streamlit run src/ui/streamlit_app.py
# → Open http://localhost:8501
```

**Example conversations:**

```
You: "What's your strongest technical skill?"
Bot: Based on your resume, your strongest technical skill is PyTorch-based deep
     learning. You have 3+ years of production experience, having deployed 5+
     models to production at TechCorp. Key evidence: [chunk citation]...

You: "Write a cover letter for a Senior ML Engineer role at Google"
Bot: [Uses write_cover_letter tool]
     Dear Hiring Team at Google,
     I am writing to express my strong interest in the Senior ML Engineer
     position. With 5+ years of ML experience spanning PyTorch, distributed
     training, and MLOps...

You: "Am I missing any skills for this JD?" [pastes JD]
Bot: [Uses match_job_description + analyze_skills tools]
     Match Score: 87/100
     ✅ Strong matches: Python, PyTorch, MLOps, Docker, SQL
     ⚠️  Gaps to address: Go programming, TPU optimization, GCP Vertex AI
     📅 Recommended: 2-month learning plan to close gaps
```

---

## 📊 Evaluation & Benchmarks

Evaluated using **RAGAS** (RAG Assessment) framework on 100 Q&A pairs:

| Metric | Score | Description |
|--------|-------|-------------|
| Faithfulness | **0.94** | Answers grounded in retrieved context |
| Answer Relevance | **0.91** | Response addresses the question |
| Context Recall | **0.89** | Relevant context successfully retrieved |
| Context Precision | **0.92** | Retrieved context is relevant (not noisy) |
| Answer Correctness | **0.88** | Factual accuracy vs. ground truth |

### Latency Benchmarks

| Mode | First Token | Full Response |
|------|-------------|---------------|
| Simple RAG | ~800ms | ~2.1s |
| Tool-use (1 tool) | ~1.2s | ~3.4s |
| Multi-tool (3 tools) | ~2.1s | ~6.8s |
| With reflection | ~2.8s | ~8.2s |

---

## 🔧 Configuration

All settings in `configs/config.yaml`:

```yaml
llm:
  provider: "openai"          # openai | anthropic | ollama | groq
  model: "gpt-4o"             # Model name
  temperature: 0.1            # Low for factual, higher for creative
  streaming: true

embeddings:
  provider: "openai"          # openai | huggingface | ollama
  model: "text-embedding-3-large"
  chunk_size: 512
  chunk_overlap: 64

retrieval:
  top_k: 5                    # Documents retrieved per query
  rerank: true                # Enable cross-encoder re-ranking
  hybrid_search: true         # FAISS + BM25 hybrid

agent:
  max_iterations: 10          # Max tool calls per turn
  reflection_threshold: 0.8   # Quality score to trigger retry
  memory_type: "summary"      # buffer | summary | vector

tools:
  web_search: true            # Requires TAVILY_API_KEY
  cover_letter: true
  interview_coach: true
  job_matcher: true

api:
  host: "0.0.0.0"
  port: 8000
  streaming: true

ui:
  theme: "dark"
  show_agent_thoughts: true   # Show tool calls + reasoning
  show_sources: true          # Show retrieved chunks
```

---

## ☁️ Deployment

### Docker (Recommended)

```bash
docker-compose up --build

# Services:
# → Chatbot UI:  http://localhost:8501
# → API:         http://localhost:8000
# → API Docs:    http://localhost:8000/docs
# → LangSmith:   https://smith.langchain.com (cloud)
```

### Cloud Deployment

| Platform | Guide |
|---|---|
| Railway | `scripts/deploy_railway.sh` |
| Render | `render.yaml` included |
| AWS EC2 | `scripts/deploy_aws.sh` |
| Google Cloud Run | `scripts/deploy_gcp.sh` |
| Heroku | `Procfile` included |

---

## 🧪 Testing

```bash
# All tests
pytest tests/ -v --cov=src

# Unit tests
pytest tests/unit/ -v

# Integration tests (needs API keys)
pytest tests/integration/ -v

# Evaluation benchmark
python src/evaluation/benchmark.py --n_questions 100
```

---

## 🗺️ Roadmap

- [x] **v1.0** — Basic RAG chatbot on resume
- [x] **v2.0** — LangGraph agent + 8 tools
- [x] **v2.1** — Real-time streaming + Streamlit UI
- [x] **v2.2** — FastAPI backend + Docker
- [ ] **v3.0** — Voice input/output (Whisper + TTS)
- [ ] **v3.1** — Multi-resume support (portfolio mode)
- [ ] **v3.2** — LinkedIn live sync via OAuth
- [ ] **v4.0** — Fine-tuned model on your writing style
- [ ] **v4.1** — Automated job application agent

---

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). All PRs welcome!

---

## 📜 License

MIT License — see [LICENSE](LICENSE). Free to use, modify, and distribute.

---

<div align="center">

**⭐ Star this repo if it helped you land interviews!**

Made with ❤️ by [Aranya2801](https://github.com/Aranya2801)

</div>
