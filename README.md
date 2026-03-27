# agent-budget

**Complexity-based model routing and budget envelopes for multi-agent AI systems.**

Route LLM calls to the right model *before* the expensive call happens — not after.

```
Simple task  → Haiku   ($0.80/M tokens)
Medium task  → Sonnet  ($3.00/M tokens)
Hard task    → Opus    ($15.00/M tokens)
```

---

## The Problem

Multi-agent systems burn money by default. Every agent step defaults to the same expensive model — even when half the work is simple extraction, classification, or formatting.

Existing tools track cost after the fact (LangSmith, LangFuse) or swap models only after you have already spent 80% of your budget (Shekel). **agent-budget routes before the call.**

---

## Install

```bash
pip install agent-budget

# With LangGraph support:
pip install "agent-budget[langgraph]"
```

---

## Quickstart

```python
import anthropic
from agent_budget import BudgetTracker, ModelRouter, BudgetExhaustedError

client = anthropic.Anthropic()

tracker = BudgetTracker(
    budget_usd=0.05,
    on_warning=lambda t: print(f"Budget at {t.get_state().pct_used:.0f}% — downgrading"),
    on_pause=lambda t: print("Budget exhausted"),
)
router = ModelRouter(tracker=tracker)

def call(prompt: str) -> str:
    try:
        decision = router.route(prompt)
        print(f"→ {decision.complexity.value} → {decision.resolved_model.model_id}")

        response = client.messages.create(
            model=decision.resolved_model.model_id,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        tracker.record_call(
            model=decision.resolved_model,
            routing=decision,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
        return response.content[0].text

    except BudgetExhaustedError:
        return "[Budget exhausted]"

call("What is 2+2?")       # → LOW → claude-haiku-4-5
call("Analyse the trade-offs between SQL and NoSQL for OLAP at 10k TPS")  # → HIGH → claude-opus-4-5

print(tracker.summary())
# $0.0031 / $0.05 (6.2%) — 2 calls [OK]
```

---

## How Routing Works

### 1. Complexity Classifier

Before every call, the classifier analyses the prompt and returns `LOW`, `MEDIUM`, or `HIGH`.

It scores across 7 heuristic signals (zero cost, runs in microseconds):

| Signal | LOW | MEDIUM | HIGH |
|---|---|---|---|
| Token count | < 500 | 500–2000 | > 2000 |
| Keywords | extract, translate, format | (neutral) | analyse, design, compare, trade-off |
| Tools attached | 0 | 1–3 | 4+ |
| Conversation history | 0–3 turns | 4–10 turns | 10+ turns |
| Code blocks | none | — | present |
| Questions | 0–1 | 2–3 | 4+ |

For ambiguous cases, enable the optional Haiku fallback (costs ~$0.0001 per classification):

```python
router = ModelRouter(
    tracker=tracker,
    use_llm_classifier=True,
    anthropic_client=client,
    confidence_threshold=0.6,  # use Haiku if heuristic confidence < 60%
)
```

### 2. Budget Downgrade

When spend crosses **80%**, the tracker enters `WARNING` state. All subsequent calls are automatically downgraded one tier:

```
Opus   → Sonnet
Sonnet → Haiku
Haiku  → Haiku  (floor)
```

When spend crosses **100%**, the tracker enters `PAUSED` state and `router.route()` raises `BudgetExhaustedError`.

---

## LangGraph Integration

```python
from agent_budget.integrations.langgraph import budget_node

@budget_node(router=router, step_label="classify_intent")
def classify_node(state: dict, router: ModelRouter, tracker: BudgetTracker) -> dict:
    decision = router.route(state["input"])
    resp = client.messages.create(
        model=decision.resolved_model.model_id,
        max_tokens=50,
        messages=[{"role": "user", "content": state["input"]}],
    )
    tracker.record_call(
        model=decision.resolved_model,
        routing=decision,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
    )
    return {**state, "result": resp.content[0].text}
```

The `@budget_node` decorator:
- Checks the budget before the node runs
- Injects `router` and `tracker` as keyword arguments
- Raises `BudgetExhaustedError` if the budget is paused

One `BudgetTracker` instance is shared across all parallel branches in the graph. It is thread-safe.

---

## Cost Log

```python
print(tracker.summary())
# $0.0041 / $0.10 (4.1%) — 5 calls [OK]

for step in tracker.step_log():
    print(step)
# {'call_id': 'a1b2c3d4', 'step': 'classify_intent', 'model': 'claude-haiku-4-5-20251001',
#  'tier': 'haiku', 'complexity': 'low', 'downgraded': False,
#  'input_tokens': 87, 'output_tokens': 6, 'cost_usd': 9.4e-05}
```

---

## Supported Models

| Model | Provider | Tier | Input $/M | Output $/M |
|---|---|---|---|---|
| claude-haiku-4-5-20251001 | Anthropic | Haiku | $0.80 | $4.00 |
| claude-sonnet-4-5 | Anthropic | Sonnet | $3.00 | $15.00 |
| claude-opus-4-5 | Anthropic | Opus | $15.00 | $75.00 |
| gpt-4o-mini | OpenAI | Haiku | $0.15 | $0.60 |
| gpt-4o | OpenAI | Sonnet | $2.50 | $10.00 |

Switch providers:
```python
router = ModelRouter(tracker=tracker, provider="openai")
```

---

## Why Not Shekel?

[Shekel](https://github.com/arieradle/shekel) routes based on how much you have already spent. By the time it switches models, 80% of the budget is gone.

**agent-budget routes before the expensive call**, based on task complexity. The routing decision happens before any API call is made.

---

## Origin

Built from experience running a production multi-agent churn detection pipeline. Initial cost: ~€3/run. After manual Haiku/Sonnet routing: ~€0.20/run — a 15x reduction with no quality loss.

This package is the generalised version of that manual routing logic.

GitHub: [github.com/wahabali/agent-budget](https://github.com/wahabali/agent-budget)

---

## License

MIT
