from typing import Optional

from .models import ModelTier, Complexity, RoutingDecision
from .tracker import BudgetTracker
from .classifier import classify_heuristic, classify_with_llm_fallback
from .pricing import get_model_spec

# Map complexity level to default model tier
_COMPLEXITY_TO_TIER: dict[Complexity, ModelTier] = {
    Complexity.LOW:    ModelTier.HAIKU,
    Complexity.MEDIUM: ModelTier.SONNET,
    Complexity.HIGH:   ModelTier.OPUS,
}


class BudgetExhaustedError(Exception):
    """Raised when the budget envelope is 100% spent."""

    def __init__(self, tracker: BudgetTracker):
        self.tracker = tracker
        super().__init__(f"Budget exhausted: {tracker.summary()}")


class ModelRouter:
    """
    Call route() before every LLM call. Get back a RoutingDecision
    that tells you exactly which model_id to use.

    Raises BudgetExhaustedError if tracker reports the budget is paused.

    Usage:
        router = ModelRouter(tracker=tracker)
        decision = router.route(prompt, step_label="classify_intent")
        response = client.messages.create(model=decision.resolved_model.model_id, ...)
        tracker.record_call(decision.resolved_model, decision, input_tokens, output_tokens)
    """

    def __init__(
        self,
        tracker: BudgetTracker,
        provider: str = "anthropic",
        use_llm_classifier: bool = False,
        anthropic_client=None,
        default_tier: ModelTier = ModelTier.SONNET,
        confidence_threshold: float = 0.6,
    ):
        self.tracker = tracker
        self.provider = provider
        self.use_llm_classifier = use_llm_classifier
        self._client = anthropic_client
        self.default_tier = default_tier
        self.confidence_threshold = confidence_threshold

        if use_llm_classifier and anthropic_client is None:
            raise ValueError(
                "anthropic_client is required when use_llm_classifier=True"
            )

    def route(
        self,
        prompt: str,
        tools: Optional[list] = None,
        history: Optional[list] = None,
        step_label: Optional[str] = None,
        force_tier: Optional[ModelTier] = None,
    ) -> RoutingDecision:
        """
        1. Check budget — raise BudgetExhaustedError if PAUSED.
        2. Classify prompt complexity (heuristic or LLM).
        3. Map complexity → model tier.
        4. Apply downgrade if budget is in WARNING state.
        5. Return RoutingDecision with resolved model.

        Does NOT make the LLM call. Caller makes the call,
        then calls tracker.record_call() with actual token counts.
        """
        if self.tracker.should_pause():
            raise BudgetExhaustedError(self.tracker)

        # Classify complexity
        if force_tier is not None:
            classifier_result = classify_heuristic(prompt, tools, history)
            requested_tier = force_tier
        elif self.use_llm_classifier:
            classifier_result = classify_with_llm_fallback(
                prompt, self._client, tools, history, self.confidence_threshold
            )
            requested_tier = _COMPLEXITY_TO_TIER[classifier_result.complexity]
        else:
            classifier_result = classify_heuristic(prompt, tools, history)
            requested_tier = _COMPLEXITY_TO_TIER[classifier_result.complexity]

        # Apply budget downgrade if WARNING
        resolved_tier, was_downgraded = self.tracker.get_downgrade_tier(requested_tier)
        downgrade_reason = "budget_warning" if was_downgraded else None

        resolved_model = get_model_spec(resolved_tier, self.provider)

        return RoutingDecision(
            complexity=classifier_result.complexity,
            requested_tier=requested_tier,
            resolved_tier=resolved_tier,
            resolved_model=resolved_model,
            was_downgraded=was_downgraded,
            downgrade_reason=downgrade_reason,
            classifier_signals=classifier_result.signals,
        )
