import pytest
from agent_budget.tracker import BudgetTracker
from agent_budget.router import ModelRouter, BudgetExhaustedError
from agent_budget.models import ModelTier, Complexity


def _make_router(budget_usd=1.0) -> tuple[ModelRouter, BudgetTracker]:
    tracker = BudgetTracker(budget_usd=budget_usd)
    router = ModelRouter(tracker=tracker, provider="anthropic")
    return router, tracker


def test_simple_prompt_routes_to_haiku():
    router, _ = _make_router()
    decision = router.route("What is 2+2?")
    assert decision.resolved_model.tier == ModelTier.HAIKU
    assert decision.complexity == Complexity.LOW


def test_complex_prompt_routes_to_high_tier():
    router, _ = _make_router()
    decision = router.route(
        "Design a comprehensive microservices architecture and analyse the trade-offs "
        "between event-driven and synchronous communication patterns step by step"
    )
    assert decision.complexity in (Complexity.MEDIUM, Complexity.HIGH)
    assert decision.resolved_model.tier in (ModelTier.SONNET, ModelTier.OPUS)


def test_force_tier_overrides_classifier():
    router, _ = _make_router()
    decision = router.route("What is 2+2?", force_tier=ModelTier.OPUS)
    assert decision.resolved_tier == ModelTier.OPUS
    assert decision.resolved_model.tier == ModelTier.OPUS


def test_routing_decision_fields_populated():
    router, _ = _make_router()
    decision = router.route("Extract the name", step_label="test_step")
    assert decision.resolved_model.model_id is not None
    assert decision.resolved_model.provider == "anthropic"
    assert decision.classifier_signals != {}
    assert isinstance(decision.was_downgraded, bool)


def test_raises_budget_exhausted_when_paused():
    router, tracker = _make_router(budget_usd=0.0)
    # Manually exhaust budget by setting status
    from agent_budget.models import BudgetStatus
    tracker._state.status = BudgetStatus.PAUSED
    with pytest.raises(BudgetExhaustedError):
        router.route("Any prompt")


def test_downgrade_applied_when_warning():
    router, tracker = _make_router(budget_usd=0.001)
    # Push tracker to WARNING state
    from agent_budget.pricing import get_model_spec
    from agent_budget.models import RoutingDecision
    model = get_model_spec(ModelTier.SONNET)
    routing = RoutingDecision(
        complexity=Complexity.MEDIUM,
        requested_tier=ModelTier.SONNET,
        resolved_tier=ModelTier.SONNET,
        resolved_model=model,
        was_downgraded=False,
        downgrade_reason=None,
        classifier_signals={},
    )
    tracker.record_call(model, routing, input_tokens=300, output_tokens=0)
    # Now route with a prompt that would normally go to SONNET
    decision = router.route("Analyse the trade-offs of this system design")
    # Should be downgraded
    if decision.requested_tier == ModelTier.SONNET:
        assert decision.was_downgraded is True
        assert decision.resolved_tier == ModelTier.HAIKU


def test_budget_exhausted_error_contains_tracker():
    _, tracker = _make_router()
    from agent_budget.models import BudgetStatus
    tracker._state.status = BudgetStatus.PAUSED
    try:
        router = ModelRouter(tracker=tracker)
        router.route("test")
        assert False, "Should have raised"
    except BudgetExhaustedError as e:
        assert e.tracker is tracker


def test_requires_client_for_llm_classifier():
    tracker = BudgetTracker(budget_usd=1.0)
    with pytest.raises(ValueError, match="anthropic_client is required"):
        ModelRouter(tracker=tracker, use_llm_classifier=True, anthropic_client=None)
