"""
Model-Agnostic Frontier Teacher Adapter for NCPN v2.5
=====================================================
Cleanly decouples the NCPN continual compilation loop from any specific teacher
model (Qwen2.5-7B-Instruct, Gemini 4 Neon, etc.).

Supports:
  - CachedTeacherBackend: replays verified teacher traces + exact token/latency
    accounting from `data/gemini4neon_teacher_cache.json`.
  - GeminiRestTeacherBackend: direct Gemini REST API calls when `GEMINI_API_KEY`
    or `GOOGLE_API_KEY` is configured in the environment.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class TeacherResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model_id: str


def approx_token_count(text: str) -> int:
    """Fast, deterministic token estimate (~3.8 chars/token for JSON/English)."""
    return max(1, int(round(len(text) / 3.8)))


class TeacherBackend:
    model_id: str = "unknown"

    def generate(
        self,
        task_id: str,
        prompt: str,
        system_docs: str = "",
        max_output_tokens: int = 256,
    ) -> TeacherResponse:
        raise NotImplementedError


class CachedTeacherBackend(TeacherBackend):
    """Serves pre-generated Gemini 4 Neon teacher traces with exact token & latency metadata."""

    def __init__(self, cache_path: Path, model_id: str = "gemini-4-neon"):
        self.cache_path = Path(cache_path)
        self.model_id = model_id
        self.cache: Dict[str, Dict[str, Any]] = {}
        if self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def has(self, task_id: str) -> bool:
        return task_id in self.cache

    def generate(
        self,
        task_id: str,
        prompt: str,
        system_docs: str = "",
        max_output_tokens: int = 256,
    ) -> TeacherResponse:
        if task_id not in self.cache:
            raise KeyError(f"Task '{task_id}' not found in teacher cache {self.cache_path}")
        entry = self.cache[task_id]
        text = entry["raw_output"]
        p_toks = int(entry.get("prompt_tokens", approx_token_count(system_docs + "\n" + prompt)))
        c_toks = int(entry.get("completion_tokens", approx_token_count(text)))
        lat_ms = float(entry.get("latency_ms", 680.0))
        return TeacherResponse(
            text=text,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            latency_ms=lat_ms,
            model_id=entry.get("model_id", self.model_id),
        )


class GeminiRestTeacherBackend(TeacherBackend):
    """Direct Gemini REST API backend (used when GEMINI_API_KEY / GOOGLE_API_KEY is set)."""

    def __init__(self, model_id: str = "gemini-2.5-pro", api_key: Optional[str] = None):
        self.model_id = model_id
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY or GOOGLE_API_KEY not set")

    def generate(
        self,
        task_id: str,
        prompt: str,
        system_docs: str = "",
        max_output_tokens: int = 256,
    ) -> TeacherResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:generateContent?key={self.api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_docs}]} if system_docs else None,
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": max_output_tokens,
                "responseMimeType": "application/json",
            },
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        lat_ms = (time.perf_counter() - t0) * 1000.0
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        usage = data.get("usageMetadata", {})
        p_toks = int(usage.get("promptTokenCount", approx_token_count(system_docs + "\n" + prompt)))
        c_toks = int(usage.get("candidatesTokenCount", approx_token_count(text)))
        return TeacherResponse(
            text=text,
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            latency_ms=lat_ms,
            model_id=self.model_id,
        )
