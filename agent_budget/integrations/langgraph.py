import functools
from typing import Callable, Optional

from ..router import ModelRouter, BudgetExhaustedError
from ..tracker import BudgetTracker


def budget_node(
    router: ModelRouter,
    step_label: Optional[str] = None,
) -> Callable:
    """
    Decorator for a LangGraph StateGraph node function.

    Before the node runs: checks the budget and raises BudgetExhaustedError if paused.
    Injects `router` and `tracker` as keyword arguments so the node can call
    router.route() and tracker.record_call() naturally.

    Usage:
        tracker = BudgetTracker(budget_usd=0.10)
        router = ModelRouter(tracker=tracker)

        @budget_node(router=router, step_label="classify_intent")
        def classify_node(state: dict, router: ModelRouter, tracker: BudgetTracker) -> dict:
            decision = router.route(state["messages"][-1]["content"])
            response = client.messages.create(
                model=decision.resolved_model.model_id,
                max_tokens=256,
                messages=[{"role": "user", "content": state["messages"][-1]["content"]}],
            )
            tracker.record_call(
                model=decision.resolved_model,
                routing=decision,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
                step_label=step_label,
            )
            return {**state, "result": response.content[0].text}
    """

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(state, **kwargs):
            if router.tracker.should_pause():
                raise BudgetExhaustedError(router.tracker)
            return fn(state, router=router, tracker=router.tracker, **kwargs)

        wrapper.__budget_node__ = True
        wrapper.__step_label__ = step_label
        return wrapper

    return decorator
