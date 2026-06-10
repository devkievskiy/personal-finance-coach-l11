# Personal Finance Coach — Multi-Agent vs Single-Agent Report

**Lesson 11 homework.** A "Personal Finance Coach" answering questions over a
user's real transaction data (842 transactions, Dec 2024 – Nov 2025), built two
ways and compared on a 16-task golden set.

- **Crew** — a LangGraph multi-agent team (Coordinator → Data Analyst → Savings
  Advisor, with a Safety/Guard branch).
- **Baseline** — a single agent running a plain tool-use loop, no framework.

Both share the **same tools, same system contract, and the same `/chat`
endpoint** (`arch=crew|baseline`), so the only variable under test is the
architecture. See `architecture.png` for the component diagram.

---

## 1. Architecture

| | Crew (LangGraph) | Baseline (single agent) |
|---|---|---|
| Agents | Coordinator (route), Data Analyst (gather numbers), Savings Advisor (synthesize), Safety/Guard (fraud + out-of-scope) | one agent does everything |
| Models | Haiku-4.5 for routing/querying/safety, Sonnet-4.6 for synthesis | Sonnet-4.6 for everything |
| Tools | 8 shared read-only SQL tools (the only source of numbers) | same 8 tools |
| Routing | Coordinator classifies → stats/advice/multi-step → data path; fraud/out-of-scope → safety path | implicit, model decides |

The shared toolset is the key to grounding: every number an agent states must
come from a tool result.

## 2. Methodology

- **Golden set:** 16 tasks — 6 stats, 3 advice, 3 multi-step, 2 fraud, 2
  out-of-scope — each with ground-truth values computed directly from the data
  (`eval/golden_set.py`).
- **Evaluators** (`eval/evaluators.py`):
  - `success_rate` — judge LLM (Sonnet) given the answer + ground-truth criteria.
  - `tool_selection_accuracy` — deterministic: used an appropriate tool? (and for
    out-of-scope, correctly used *none*).
  - `groundedness` — deterministic: share of `$` figures in the answer that
    trace back to a real tool result.
  - Performance (`latency`, `tokens`, `cost`) captured from each run; also
    visible in **LangSmith** (project `finance-coach-l11`, dataset
    `finance-coach-golden-v1`, experiments `finance-baseline-*` / `finance-crew-*`).
- **Run:** `python -m eval.run_experiment` (local) or `--langsmith`.
- **LangSmith side-by-side comparison:**
  https://smith.langchain.com/o/3330acb6-67f1-45ea-b1a0-b5cdf7198fd0/datasets/55d8db9b-73d9-40db-933b-12bbc1f59da5/compare?selectedSessions=28319b0d-6198-4d3a-827f-d8a7327c77a8&selectedSessions=6c9d3884-a21d-4969-af99-77bfae556b0d

## 3. Results (n = 16)

| Metric | Baseline | Crew | Better |
|---|---|---|---|
| success_rate | **0.938** | **0.938** | tie (15/16 each) |
| tool_selection_accuracy | 0.812 | **1.000** | **crew** |
| groundedness | 0.887 | 0.889 | tie |
| latency_p50 | **6.3 s** | 9.1 s | baseline |
| latency_p95 | 22.7 s | 23.9 s | baseline |
| tokens_per_task | **4,397** | 6,136 | baseline |
| cost_per_task | $0.0162 | **$0.0102** | **crew (−37%)** |
| SLA pass-rate (≤10 s) | **0.69** | 0.56 | baseline |
| inter-agent overhead | — | 4.3% | — |

**Success by scenario:**

| Route | Baseline | Crew |
|---|---|---|
| stats | 1.00 | 1.00 |
| advice | 0.67 | **1.00** |
| multi_step | **1.00** | 0.67 |
| fraud | 1.00 | 1.00 |
| out_of_scope | 1.00 | 1.00 |

## 4. What the numbers mean

**The crew is cheaper, not more expensive (−37% / task).** This is the headline
and it's counterintuitive. Multi-agent normally adds cost, but here the crew
runs a *cheap* model (Haiku) for routing, data-gathering, and safety, and spends
the *expensive* model (Sonnet) only on the final synthesis. The baseline uses
Sonnet for every step — including mechanical tool calls. Model tiering across
specialized agents more than pays for the extra orchestration calls (which are
just 4.3% of tokens).

**The crew has perfect tool discipline (1.00 vs 0.81).** The dedicated Data
Analyst and Safety agents reliably call the right tools. The baseline twice
answered a **fraud** question without calling `recent_transactions` to verify
the charge, and on one advice task it claimed *"I don't have access to your
credit-card data"* instead of simply querying it. A specialized agent with a
narrow instruction is more consistent than one generalist juggling everything.

**The crew gives better open-ended advice (1.00 vs 0.67 on advice).** Splitting
"gather the numbers" from "write the advice" means the Analyst proactively pulls
`list_subscriptions` and `spending_pattern`, so the Advisor reliably surfaces the
forgotten **Sportlife** subscription and late-night delivery pattern. The
baseline sometimes stops at the first relevant number.

**But the baseline wins on multi-step analysis (1.00 vs 0.67).** The crew's one
miss was a yearly delivery projection: the Analyst→Advisor handoff dropped the
correct monthly average, so the Advisor projected from a wrong base. The single
agent keeps the full computation in one context and gets the math right. **Hand-
offs lose information** — a real cost of decomposition.

**The crew is slower and weaker on the 10s SLA (56% vs 69%).** Agents run
sequentially (route → gather → synthesize), adding a model round-trip. Both
architectures blow past 10s on the hardest advice/multi-step queries (p95 ≈ 23s).

## 5. Multi-agent–specific metrics

- **inter_agent_overhead ≈ 4.3%** of tokens — the Coordinator's routing cost.
  Cheap relative to the savings from model tiering.
- **cost_breakdown_by_agent** (in each crew trace / the Streamlit trace view):
  the Sonnet **Savings Advisor** dominates cost; the Haiku Coordinator, Data
  Analyst, and Safety agents are individually cheap. This is exactly why the
  crew's per-task cost lands below the all-Sonnet baseline.

## 6. Limitations

- **Groundedness under-counts derived numbers.** The deterministic check matches
  answer figures against raw tool outputs, so legitimately *computed* values
  ("halve $127 → save ~$64/yr") read as ungrounded. The ~0.89 scores are a floor,
  not evidence of hallucination — spot-checks show the math is sound.
- **n = 16** is enough to see direction, not to be statistically tight; p95
  latency is noisy at this size.
- **Cost is estimated** from per-model token prices; LangSmith's trace-based cost
  is the authoritative figure.

## 7. Conclusion & production recommendation

There is **no universal winner** — the right architecture depends on the query
mix and the business priority:

| Priority | Pick | Why |
|---|---|---|
| Lowest cost at scale | **Crew** | −37%/task via model tiering |
| Answer quality on advice + safety reliability | **Crew** | perfect tool discipline, catches forgotten subs |
| Lowest latency / tight SLA | **Baseline** | ~3s faster p50, simpler |
| Multi-step numeric reasoning | **Baseline** | no lossy hand-offs |

**Recommendation for this fintech use case:** ship a **hybrid** — keep the
crew's Coordinator as the front door, but let it route *simple stats and
multi-step math to a single-agent path* (fast, context-preserving) while sending
*advice and fraud to the specialized crew path* (quality, tool discipline). That
captures the crew's quality and cost wins where they matter and the baseline's
speed where they matter, directly targeting the 10s SLA. The complexity of a
full crew is justified **only** for the advice/safety workloads; for pure
lookups it is slower for no quality gain.

---

### How to run

```bash
cd homework
python -m app.db                              # build the SQLite DB
python -m uvicorn app.api:app --port 8011     # API
streamlit run ui/streamlit_app.py             # demo UI (separate terminal)
python -m eval.run_experiment                 # local eval -> eval/results.json
python -m eval.run_experiment --langsmith     # LangSmith experiments
```
