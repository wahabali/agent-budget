"""
Example: Using agent-budget with the raw Anthropic SDK.

Run:
    cd agent-budget
    pip install -e .
    python examples/direct_anthropic.py
"""

import anthropic
from agent_budget import BudgetTracker, ModelRouter, BudgetExhaustedError

client = anthropic.Anthropic()

tracker = BudgetTracker(
    budget_usd=0.05,
    on_warning=lambda t: print(
        f"\n[WARNING] Budget at {t.get_state().pct_used:.0f}% — "
        "downgrading to cheaper models automatically\n"
    ),
    on_pause=lambda t: print(
        f"\n[PAUSED] Budget exhausted after {len(t.get_state().call_log)} calls\n"
    ),
)

router = ModelRouter(tracker=tracker, provider="anthropic")


def call_agent(prompt: str, step_label: str = "unnamed") -> str:
    try:
        decision = router.route(prompt, step_label=step_label)

        tag = f"[{decision.complexity.value.upper()} → {decision.resolved_model.model_id}]"
        if decision.was_downgraded:
            tag += f" [DOWNGRADED from {decision.requested_tier.value}]"
        print(tag)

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
            step_label=step_label,
        )

        return response.content[0].text

    except BudgetExhaustedError as e:
        return f"[Skipped — {e}]"


if __name__ == "__main__":
    test_prompts = [
        ("What is 2 + 2?", "arithmetic"),
        ("Extract the company name from: 'Invoice from Acme GmbH, dated March 2026'", "extraction"),
        ("Analyse the trade-offs between PostgreSQL and MongoDB for a high-write OLTP workload at 10k TPS", "analysis"),
        ("Design a data lakehouse architecture for a retail company with 500 stores, real-time inventory, and ML predictions", "architecture"),
        ("Translate 'Hello world' to German", "translation"),
        ("Compare event-driven vs request-response architecture for microservices — include failure modes, latency, and operational complexity", "comparison"),
    ]

    print("=" * 60)
    print("agent-budget — direct Anthropic SDK demo")
    print(f"Budget: $0.05")
    print("=" * 60 + "\n")

    for prompt, label in test_prompts:
        print(f"Prompt: {prompt[:60]}{'...' if len(prompt) > 60 else ''}")
        result = call_agent(prompt, step_label=label)
        print(f"Response: {result[:80]}{'...' if len(result) > 80 else ''}")
        print()

    print("=" * 60)
    print("Final budget summary:", tracker.summary())
    print("\nStep-by-step cost log:")
    print(f"{'Step':<20} {'Model':<30} {'Complexity':<10} {'Tokens In':<12} {'Tokens Out':<12} {'Cost USD'}")
    print("-" * 100)
    for step in tracker.step_log():
        print(
            f"{step['step']:<20} {step['model']:<30} {step['complexity']:<10} "
            f"{step['input_tokens']:<12} {step['output_tokens']:<12} ${step['cost_usd']:.6f}"
            + (" [DG]" if step["downgraded"] else "")
        )
    print("=" * 60)
