"""Streamlit demo UI for the Personal Finance Coach.

Two tabs:
  Chat  — ask questions; pick architecture (crew/baseline) and optional model in
          the sidebar; each answer has an expandable Trace (route, tool/agent
          sequence, latency, tokens, cost). Multi-turn via a per-session id.
  Eval  — load the latest golden-set results and show the crew-vs-baseline
          comparison table, or kick off a fresh local run.

Talks to the FastAPI endpoint (default http://127.0.0.1:8011). Start that first:
  cd homework && python -m uvicorn app.api:app --port 8011
Then:
  cd homework && streamlit run ui/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import httpx
import streamlit as st

# Make `app`/`eval` importable when run via `streamlit run`.
HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME))
RESULTS_PATH = HOME / "eval" / "results.json"

st.set_page_config(page_title="Personal Finance Coach", page_icon="💸", layout="wide")


def render_trace(meta: dict):
    """Show the run's route, tool/agent sequence, and perf under an answer."""
    cols = st.columns(4)
    cols[0].metric("Latency", f"{meta.get('latency_ms', 0)} ms")
    cols[1].metric("Tokens", meta.get("usage", {}).get("total_tokens", 0))
    if meta.get("route"):
        cols[2].metric("Route", meta["route"])
    if meta.get("inter_agent_overhead_pct") is not None:
        cols[3].metric("Orchestration", f"{meta['inter_agent_overhead_pct']}%")
    st.write("**Tool sequence:**",
             " → ".join(meta.get("tool_sequence") or []) or "(none)")
    if meta.get("cost_breakdown_by_agent"):
        st.write("**Tokens by agent:**",
                 {a: b["total_tokens"] for a, b in meta["cost_breakdown_by_agent"].items()})
    with st.expander("Raw trace"):
        st.json(meta.get("trace", []))


# ----------------------------- sidebar ------------------------------------- #
with st.sidebar:
    st.title("💸 Finance Coach")
    arch = st.radio("Architecture", ["crew", "baseline"],
                    help="crew = LangGraph multi-agent · baseline = single agent")
    model = st.text_input("Model override (optional)", value="",
                          placeholder="e.g. anthropic/claude-sonnet-4.6")
    api_url = st.text_input("API URL", value="http://127.0.0.1:8011")
    if st.button("🔄 New chat"):
        try:
            httpx.delete(f"{api_url}/sessions/{st.session_state.get('sid','')}", timeout=10)
        except Exception:
            pass
        st.session_state.messages = []
        st.session_state.sid = uuid.uuid4().hex
        st.rerun()

st.session_state.setdefault("sid", uuid.uuid4().hex)
st.session_state.setdefault("messages", [])  # [{role, content, meta}]

chat_tab, eval_tab = st.tabs(["💬 Chat", "📊 Eval"])

# ------------------------------- chat -------------------------------------- #
with chat_tab:
    st.caption(f"Architecture: **{arch}** · session `{st.session_state.sid[:8]}`")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("meta"):
                render_trace(m["meta"])

    prompt = st.chat_input("Ask about your spending…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner(f"{arch} thinking…"):
                payload = {"message": prompt, "arch": arch,
                           "session_id": st.session_state.sid}
                if model.strip():
                    payload["model"] = model.strip()
                try:
                    r = httpx.post(f"{api_url}/chat", json=payload, timeout=60)
                    r.raise_for_status()
                    data = r.json()
                except Exception as e:
                    st.error(f"Request failed: {e}")
                    st.stop()
            st.markdown(data["answer"])
            render_trace(data)
        st.session_state.messages.append(
            {"role": "assistant", "content": data["answer"], "meta": data})

# ------------------------------- eval -------------------------------------- #
with eval_tab:
    st.subheader("Golden-set comparison: crew vs baseline")
    c1, c2 = st.columns([1, 1])
    if c1.button("📂 Load latest results"):
        st.session_state.pop("_eval_error", None)
    if c2.button("▶️ Run golden set now (slow, ~minutes)"):
        with st.spinner("Running 16 tasks × 2 architectures…"):
            from eval.run_experiment import print_report, run_local
            rows = run_local()
            aggs = print_report(rows)
            RESULTS_PATH.write_text(json.dumps({"rows": rows, "aggregate": aggs}, indent=2))
        st.success("Done — results saved.")

    if RESULTS_PATH.exists():
        data = json.loads(RESULTS_PATH.read_text())
        agg = data["aggregate"]
        st.markdown("**Aggregate metrics**")
        st.dataframe({"metric": list(next(iter(agg.values())).keys()),
                      **{a: list(agg[a].values()) for a in agg}},
                     use_container_width=True)
        st.markdown("**Per-task**")
        st.dataframe(
            [{"task": r["task"], "route": r["route"], "arch": r["arch"],
              "success": r["success"], "tool_acc": r["tool_selection_accuracy"],
              "grounded": r["groundedness"], "latency_ms": r["latency_ms"],
              "tokens": r["tokens"], "cost_usd": r["cost_usd"]}
             for r in data["rows"]],
            use_container_width=True, height=420)
    else:
        st.info("No results yet. Run the golden set (button above) or "
                "`python -m eval.run_experiment`.")
