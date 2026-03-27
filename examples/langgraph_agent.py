"""
Example: Using agent-budget with a LangGraph StateGraph.

A simple 3-node pipeline:
  classify_intent → generate_response → summarise

Each node uses router.route() to pick the right model tier.
A shared BudgetTracker enforces a $0.10 budget across the whole graph.

Run:
    cd agent-budget
    pip install -e ".[langgraph]"
    python examples/langgraph_agent.py
"""

import anthropic
from typing import TypedDict

try:
    from langgraph.graph import StateGraph, END
except ImportError:
    print("LangGraph not installed. Run: pip install langgraph")
    exit(1)

from agent_budget import BudgetTracker, ModelRouter, BudgetExhaustedError
from agent_budget.integrations.langgraph import budget_node

client = anthropic.Anthropic()

tracker = BudgetTracker(
    budget_usd=0.10,
    on_warning=lambda t: print(f"  [WARN] Budget at {t.get_state().pct_used:.0f}% — downgrading"),
)
router = ModelRouter(tracker=tracker, provider="anthropic")


class PipelineState(TypedDict):
    user_input: str
    intent: str
    response: str
    summary: str


@budget_node(router=router, step_label="classify_intent")
def classify_intent(state: PipelineState, router: ModelRouter, tracker: BudgetTracker) -> PipelineState:
    prompt = (
        f"Classify this user message as one of: QUESTION, TASK, COMPLAINT, FEEDBACK.\n"
        f"Reply with just the label.\n\nMessage: {state['user_input']}"
    )
    decision = router.route(prompt, step_label="classify_intent")
    print(f"  [classify_intent] {decision.complexity.value} → {decision.resolved_model.model_id}")

    resp = client.messages.create(
        model=decision.resolved_model.model_id,
        max_tokens=10,
        messages=[{"role": "user", "content": prompt}],
    )
    tracker.record_call(
        model=decision.resolved_model,
        routing=decision,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        step_label="classify_intent",
    )
    return {**state, "intent": resp.content[0].text.strip()}


@budget_node(router=router, step_label="generate_response")
def generate_response(state: PipelineState, router: ModelRouter, tracker: BudgetTracker) -> PipelineState:
    prompt = state["user_input"]
    decision = router.route(prompt, step_label="generate_response")
    print(f"  [generate_response] {decision.complexity.value} → {decision.resolved_model.model_id}")

    resp = client.messages.create(
        model=decision.resolved_model.model_id,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}],
    )
    tracker.record_call(
        model=decision.resolved_model,
        routing=decision,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        step_label="generate_response",
    )
    return {**state, "response": resp.content[0].text}


@budget_node(router=router, step_label="summarise")
def summarise(state: PipelineState, router: ModelRouter, tracker: BudgetTracker) -> PipelineState:
    prompt = f"Summarise this response in one sentence:\n\n{state['response']}"
    decision = router.route(prompt, step_label="summarise")
    print(f"  [summarise] {decision.complexity.value} → {decision.resolved_model.model_id}")

    resp = client.messages.create(
        model=decision.resolved_model.model_id,
        max_tokens=80,
        messages=[{"role": "user", "content": prompt}],
    )
    tracker.record_call(
        model=decision.resolved_model,
        routing=decision,
        input_tokens=resp.usage.input_tokens,
        output_tokens=resp.usage.output_tokens,
        step_label="summarise",
    )
    return {**state, "summary": resp.content[0].text}


# Build graph
graph = StateGraph(PipelineState)
graph.add_node("classify_intent", classify_intent)
graph.add_node("generate_response", generate_response)
graph.add_node("summarise", summarise)
graph.set_entry_point("classify_intent")
graph.add_edge("classify_intent", "generate_response")
graph.add_edge("generate_response", "summarise")
graph.add_edge("summarise", END)
app = graph.compile()

TEST_INPUTS = [
    "Why is my invoice showing a different amount than what we agreed?",
    "Explain the difference between a data warehouse and a data lakehouse",
    "What time does the office open?",
]

if __name__ == "__main__":
    print("=" * 60)
    print("agent-budget — LangGraph demo")
    print(f"Budget: $0.10 | 3-node pipeline")
    print("=" * 60)

    for user_input in TEST_INPUTS:
        print(f"\nInput: {user_input}")
        try:
            result = app.invoke({
                "user_input": user_input,
                "intent": "",
                "response": "",
                "summary": "",
            })
            print(f"Intent:   {result['intent']}")
            print(f"Summary:  {result['summary']}")
        except BudgetExhaustedError as e:
            print(f"[Budget exhausted — pipeline stopped] {e}")

    print("\n" + "=" * 60)
    print("Budget summary:", tracker.summary())
    print("\nStep log:")
    for step in tracker.step_log():
        dg = " [DOWNGRADED]" if step["downgraded"] else ""
        print(f"  {step['step']:<22} {step['model']:<32} ${step['cost_usd']:.6f}{dg}")
    print("=" * 60)
