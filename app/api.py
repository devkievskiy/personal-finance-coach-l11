"""FastAPI layer: one shared /chat endpoint for both architectures.

POST /chat  {message, arch: "crew"|"baseline", session_id?, model?}
  -> runs the chosen architecture and returns its result (answer, trace,
     tool_sequence, usage, latency_ms, and for the crew: route + per-agent
     breakdown). If session_id is given, prior turns are remembered so
     multi-turn follow-ups ("and for the month?") resolve in context.

Sessions are kept in-process (this is a demo/dev tool, not multi-user prod).
"""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .baseline import run_baseline
from .crew import run_crew

app = FastAPI(title="Personal Finance Coach", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

# session_id -> [{"role": "user"/"assistant", "content": str}, ...]
_SESSIONS: dict[str, list[dict]] = {}
MAX_HISTORY_TURNS = 12  # keep the last N messages to bound prompt size


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    arch: Literal["crew", "baseline"] = "crew"
    session_id: Optional[str] = None
    model: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok", "active_sessions": len(_SESSIONS)}


@app.post("/chat")
def chat(req: ChatRequest):
    history = _SESSIONS.get(req.session_id, []) if req.session_id else []
    runner = run_baseline if req.arch == "baseline" else run_crew
    try:
        result = runner(req.message, history=history, model=req.model)
    except Exception as e:  # surface provider/LLM errors cleanly
        raise HTTPException(status_code=502, detail=f"{type(e).__name__}: {e}")

    if req.session_id:
        history = history + [
            {"role": "user", "content": req.message},
            {"role": "assistant", "content": result["answer"]},
        ]
        _SESSIONS[req.session_id] = history[-MAX_HISTORY_TURNS:]

    result["session_id"] = req.session_id
    return result


@app.delete("/sessions/{session_id}")
def reset_session(session_id: str):
    """Clear a conversation's memory (used by the UI's 'new chat')."""
    _SESSIONS.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}
