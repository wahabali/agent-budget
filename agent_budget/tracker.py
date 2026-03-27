import threading
import uuid
import time
from typing import Optional, Callable

from .models import BudgetState, BudgetStatus, CostRecord, ModelSpec, RoutingDecision, ModelTier
from .pricing import calculate_cost

# Downgrade chain: if budget is WARNING, step down one tier
_DOWNGRADE_CHAIN: dict[ModelTier, ModelTier] = {
    ModelTier.OPUS:   ModelTier.SONNET,
    ModelTier.SONNET: ModelTier.HAIKU,
    ModelTier.HAIKU:  ModelTier.HAIKU,  # floor
}


class BudgetTracker:
    """
    Thread-safe cost tracker for one agent run.

    One instance per run. Shared across parallel LangGraph branches via closure.
    The internal lock ensures accurate cumulative spend even under concurrent writes.

    Usage:
        tracker = BudgetTracker(budget_usd=0.05)
        # before each call:
        decision = router.route(prompt)
        # after each call:
        tracker.record_call(model, routing, input_tokens, output_tokens)
    """

    def __init__(
        self,
        budget_usd: float,
        on_warning: Optional[Callable[["BudgetTracker"], None]] = None,
        on_pause: Optional[Callable[["BudgetTracker"], None]] = None,
    ):
        self._state = BudgetState(budget_usd=budget_usd)
        self._lock = threading.Lock()
        self._on_warning = on_warning
        self._on_pause = on_pause
        self._warning_fired = False
        self._pause_fired = False

    def record_call(
        self,
        model: ModelSpec,
        routing: RoutingDecision,
        input_tokens: int,
        output_tokens: int,
        step_label: Optional[str] = None,
    ) -> CostRecord:
        cost = calculate_cost(model.model_id, input_tokens, output_tokens)

        record = CostRecord(
            call_id=str(uuid.uuid4())[:8],
            timestamp=time.time(),
            model=model,
            routing=routing,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            step_label=step_label,
        )

        fire_warning = False
        fire_pause = False

        with self._lock:
            self._state.spent_usd += cost
            self._state.call_log.append(record)
            pct = self._state.pct_used

            if pct >= 100 and not self._pause_fired:
                self._state.status = BudgetStatus.PAUSED
                self._pause_fired = True
                fire_pause = True
            elif pct >= 80 and not self._warning_fired:
                self._state.status = BudgetStatus.WARNING
                self._warning_fired = True
                fire_warning = True

        # Fire callbacks outside the lock to avoid deadlocks
        if fire_warning and self._on_warning:
            self._on_warning(self)
        if fire_pause and self._on_pause:
            self._on_pause(self)

        return record

    def should_pause(self) -> bool:
        with self._lock:
            return self._state.status == BudgetStatus.PAUSED

    def get_downgrade_tier(self, requested: ModelTier) -> tuple[ModelTier, bool]:
        """
        If status is WARNING, return the next cheaper tier and True.
        Otherwise return the requested tier unchanged and False.
        """
        with self._lock:
            if self._state.status == BudgetStatus.WARNING:
                downgraded = _DOWNGRADE_CHAIN[requested]
                return downgraded, downgraded != requested
            return requested, False

    def get_state(self) -> BudgetState:
        with self._lock:
            # Return a shallow copy so callers can't mutate internal state
            return BudgetState(
                budget_usd=self._state.budget_usd,
                spent_usd=self._state.spent_usd,
                status=self._state.status,
                call_log=list(self._state.call_log),
            )

    def summary(self) -> str:
        s = self.get_state()
        calls = len(s.call_log)
        return (
            f"${s.spent_usd:.4f} / ${s.budget_usd:.4f} "
            f"({s.pct_used:.1f}%) — {calls} call{'s' if calls != 1 else ''} "
            f"[{s.status.value.upper()}]"
        )

    def step_log(self) -> list[dict]:
        s = self.get_state()
        return [
            {
                "call_id": r.call_id,
                "step": r.step_label or "—",
                "model": r.model.model_id,
                "tier": r.model.tier.value,
                "complexity": r.routing.complexity.value,
                "downgraded": r.routing.was_downgraded,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "cost_usd": round(r.cost_usd, 6),
            }
            for r in s.call_log
        ]
