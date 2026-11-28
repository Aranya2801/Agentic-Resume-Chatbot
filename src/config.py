from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


@dataclass
class Settings:
    resume_path: str = "data/resume/sample_resume.json"
    index_path: str = "data/index/index.json"
    llm: dict = field(default_factory=lambda: {"provider": "none", "model": None, "temperature": 0.1})
    retrieval: dict = field(default_factory=lambda: {"kind": "hybrid", "route": True, "top_k": 4,
                                                     "dense_model": None})
    agent: dict = field(default_factory=lambda: {"grounding_threshold": 0.4, "max_retries": 1,
                                                 "drop_unsupported": True, "history_turns": 4})
    api: dict = field(default_factory=lambda: {"host": "0.0.0.0", "port": 8000})

    def path(self, p: str) -> Path:
        p = Path(p)
        return p if p.is_absolute() else ROOT / p


def load_settings(path: str | Path | None = None) -> Settings:
    path = Path(path or os.getenv("CONFIG_PATH", DEFAULT_CONFIG))
    raw = yaml.safe_load(path.read_text()) if path.exists() else {}
    s = Settings()
    for key, val in (raw or {}).items():
        if not hasattr(s, key):
            raise KeyError(f"unknown config key {key!r} in {path}")
        cur = getattr(s, key)
        setattr(s, key, {**cur, **val} if isinstance(cur, dict) else val)

    # env wins over the yaml file
    if v := os.getenv("RESUME_PATH"):
        s.resume_path = v
    if v := os.getenv("LLM_PROVIDER"):
        s.llm["provider"] = v
    if v := os.getenv("LLM_MODEL"):
        s.llm["model"] = v
    return s
