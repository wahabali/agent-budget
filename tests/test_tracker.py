import pytest
from agent_budget.tracker import BudgetTracker
from agent_budget.models import ModelTier, BudgetStatus, Complexity
from agent_budget.pricing import get_model_spec
from agent_budget.classifier import classify_heuristic
from agent_budget.router import ModelRouter


def _make_routing(complexity=Complexity.LOW, tier=ModelTier.HAIKU):
    from agent_budget.models import RoutingDecision
    model = get_model_spec(tier)
    return RoutingDecision(
        complexity=complexity,
        requested_tier=tier,
        resolved_tier=tier,
        resolved_model=model,
        was_downgraded=False,
        downgrade_reason=None,
        classifier_signals={},
    )


def test_initial_state_is_ok():
    tracker = BudgetTracker(budget_usd=1.0)
    state = tracker.get_state()
    assert state.spent_usd == 0.0
    assert state.status == BudgetStatus.OK
    assert state.pct_used == 0.0


def test_record_call_accumulates_cost():
    tracker = BudgetTracker(budget_usd=1.0)
    model = get_model_spec(ModelTier.HAIKU)
    routing = _make_routing()
    tracker.record_call(model, routing, input_tokens=1000, output_tokens=500)
    state = tracker.get_state()
    # Haiku: $0.80/M input + $4.00/M output
    expected = (1000 * 0.80 + 500 * 4.00) / 1_000_000
    assert abs(state.spent_usd - expected) < 1e-9


def test_warning_fires_at_80_percent():
    warning_fired = []
    tracker = BudgetTracker(
        budget_usd=0.001,
        on_warning=lambda t: warning_fired.append(True),
    )
    model = get_model_spec(ModelTier.SONNET)
    routing = _make_routing(tier=ModelTier.SONNET)
    # Sonnet: $3/M input — 300 tokens = $0.0009 = 90% of $0.001 → WARNING
    tracker.record_call(model, routing, input_tokens=300, output_tokens=0)
    assert len(warning_fired) == 1
    assert tracker.get_state().status == BudgetStatus.WARNING


def test_pause_fires_at_100_percent():
    paused = []
    tracker = BudgetTracker(
        budget_usd=0.0001,
        on_pause=lambda t: paused.append(True),
    )
    model = get_model_spec(ModelTier.SONNET)
    routing = _make_routing(tier=ModelTier.SONNET)
    tracker.record_call(model, routing, input_tokens=1000, output_tokens=0)
    assert len(paused) == 1
    assert tracker.get_state().status == BudgetStatus.PAUSED
    assert tracker.should_pause() is True


def test_warning_only_fires_once():
    count = []
    tracker = BudgetTracker(budget_usd=0.001, on_warning=lambda t: count.append(1))
    model = get_model_spec(ModelTier.SONNET)
    routing = _make_routing(tier=ModelTier.SONNET)
    # Each call triggers a small spend; make multiple calls past 80%
    for _ in range(3):
        tracker.record_call(model, routing, input_tokens=300, output_tokens=0)
    assert len(count) == 1


def test_downgrade_activates_on_warning():
    tracker = BudgetTracker(budget_usd=0.001)
    model = get_model_spec(ModelTier.SONNET)
    routing = _make_routing(tier=ModelTier.SONNET)
    tracker.record_call(model, routing, input_tokens=300, output_tokens=0)  # push to WARNING
    downgraded_tier, was_downgraded = tracker.get_downgrade_tier(ModelTier.SONNET)
    assert was_downgraded is True
    assert downgraded_tier == ModelTier.HAIKU


def test_no_downgrade_when_ok():
    tracker = BudgetTracker(budget_usd=1.0)
    tier, was_downgraded = tracker.get_downgrade_tier(ModelTier.SONNET)
    assert tier == ModelTier.SONNET
    assert was_downgraded is False


def test_opus_downgrades_to_sonnet_on_warning():
    tracker = BudgetTracker(budget_usd=0.001)
    model = get_model_spec(ModelTier.SONNET)
    routing = _make_routing(tier=ModelTier.SONNET)
    tracker.record_call(model, routing, input_tokens=300, output_tokens=0)
    downgraded_tier, _ = tracker.get_downgrade_tier(ModelTier.OPUS)
    assert downgraded_tier == ModelTier.SONNET


def test_haiku_stays_haiku_on_warning():
    tracker = BudgetTracker(budget_usd=0.001)
    model = get_model_spec(ModelTier.SONNET)
    routing = _make_routing(tier=ModelTier.SONNET)
    tracker.record_call(model, routing, input_tokens=250, output_tokens=0)
    downgraded_tier, was_downgraded = tracker.get_downgrade_tier(ModelTier.HAIKU)
    assert downgraded_tier == ModelTier.HAIKU
    assert was_downgraded is False


def test_summary_format():
    tracker = BudgetTracker(budget_usd=0.05)
    summary = tracker.summary()
    assert "$" in summary
    assert "0 calls" in summary
    assert "OK" in summary


def test_step_log_returns_list_of_dicts():
    tracker = BudgetTracker(budget_usd=1.0)
    model = get_model_spec(ModelTier.HAIKU)
    routing = _make_routing()
    tracker.record_call(model, routing, input_tokens=100, output_tokens=50, step_label="test_step")
    log = tracker.step_log()
    assert len(log) == 1
    assert log[0]["step"] == "test_step"
    assert log[0]["model"] == model.model_id
    assert "cost_usd" in log[0]
