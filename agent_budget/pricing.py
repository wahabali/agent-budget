from .models import ModelTier, ModelSpec

# Cost per million tokens in USD
PRICING: dict[str, dict] = {
    "claude-haiku-4-5-20251001": {
        "input_per_m": 0.80,
        "output_per_m": 4.00,
        "provider": "anthropic",
        "tier": ModelTier.HAIKU,
    },
    "claude-sonnet-4-5": {
        "input_per_m": 3.00,
        "output_per_m": 15.00,
        "provider": "anthropic",
        "tier": ModelTier.SONNET,
    },
    "claude-opus-4-5": {
        "input_per_m": 15.00,
        "output_per_m": 75.00,
        "provider": "anthropic",
        "tier": ModelTier.OPUS,
    },
    "gpt-4o-mini": {
        "input_per_m": 0.15,
        "output_per_m": 0.60,
        "provider": "openai",
        "tier": ModelTier.HAIKU,
    },
    "gpt-4o": {
        "input_per_m": 2.50,
        "output_per_m": 10.00,
        "provider": "openai",
        "tier": ModelTier.SONNET,
    },
}

DEFAULT_MODELS: dict[str, dict[ModelTier, str]] = {
    "anthropic": {
        ModelTier.HAIKU:  "claude-haiku-4-5-20251001",
        ModelTier.SONNET: "claude-sonnet-4-5",
        ModelTier.OPUS:   "claude-opus-4-5",
    },
    "openai": {
        ModelTier.HAIKU:  "gpt-4o-mini",
        ModelTier.SONNET: "gpt-4o",
        ModelTier.OPUS:   "gpt-4o",
    },
}


def calculate_cost(model_id: str, input_tokens: int, output_tokens: int) -> float:
    if model_id not in PRICING:
        raise KeyError(f"Unknown model: '{model_id}'. Available: {list(PRICING.keys())}")
    p = PRICING[model_id]
    return (input_tokens * p["input_per_m"] + output_tokens * p["output_per_m"]) / 1_000_000


def get_model_spec(tier: ModelTier, provider: str = "anthropic") -> ModelSpec:
    if provider not in DEFAULT_MODELS:
        raise KeyError(f"Unknown provider: '{provider}'. Available: {list(DEFAULT_MODELS.keys())}")
    model_id = DEFAULT_MODELS[provider][tier]
    return ModelSpec(provider=provider, model_id=model_id, tier=tier)


def list_models() -> list[dict]:
    return [
        {
            "model_id": model_id,
            "provider": data["provider"],
            "tier": data["tier"].value,
            "input_per_m_usd": data["input_per_m"],
            "output_per_m_usd": data["output_per_m"],
        }
        for model_id, data in PRICING.items()
    ]
