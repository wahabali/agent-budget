from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ModelTier(str, Enum):
    HAIKU = "haiku"
    SONNET = "sonnet"
    OPUS = "opus"


class Complexity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class BudgetStatus(str, Enum):
    OK = "ok"
    WARNING = "warning"
    PAUSED = "paused"


@dataclass
class ModelSpec:
    provider: str
    model_id: str
    tier: ModelTier


@dataclass
class RoutingDecision:
    complexity: Complexity
    requested_tier: ModelTier
    resolved_tier: ModelTier
    resolved_model: ModelSpec
    was_downgraded: bool
    downgrade_reason: Optional[str]
    classifier_signals: dict


@dataclass
class CostRecord:
    call_id: str
    timestamp: float
    model: ModelSpec
    routing: RoutingDecision
    input_tokens: int
    output_tokens: int
    cost_usd: float
    step_label: Optional[str] = None


@dataclass
class BudgetState:
    budget_usd: float
    spent_usd: float = 0.0
    status: BudgetStatus = BudgetStatus.OK
    call_log: list = field(default_factory=list)

    @property
    def remaining_usd(self) -> float:
        return self.budget_usd - self.spent_usd

    @property
    def pct_used(self) -> float:
        if self.budget_usd <= 0:
            return 0.0
        return (self.spent_usd / self.budget_usd) * 100
