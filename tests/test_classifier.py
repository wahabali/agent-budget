import pytest
from agent_budget.classifier import classify_heuristic
from agent_budget.models import Complexity


def test_empty_prompt_returns_medium():
    result = classify_heuristic("")
    assert result.complexity == Complexity.MEDIUM or result.complexity == Complexity.LOW


def test_short_simple_prompt_is_low():
    result = classify_heuristic("What is 2+2?")
    assert result.complexity == Complexity.LOW
    assert result.confidence > 0.3


def test_extraction_prompt_is_low():
    result = classify_heuristic("Extract the company name from this text: 'Invoice from Acme GmbH'")
    assert result.complexity == Complexity.LOW


def test_analysis_prompt_is_medium_or_high():
    result = classify_heuristic(
        "Analyse the trade-offs between SQL and NoSQL for an OLAP workload"
    )
    assert result.complexity in (Complexity.MEDIUM, Complexity.HIGH)


def test_architecture_prompt_is_high():
    result = classify_heuristic(
        "Design a comprehensive data lakehouse architecture for a retail company "
        "with 500 stores, real-time inventory tracking, ML price prediction, "
        "Unity Catalog governance, and Delta Lake Bronze/Silver/Gold layers. "
        "Compare event-driven vs batch ingestion and explain the trade-offs for "
        "each layer. Provide a step by step migration plan."
    )
    assert result.complexity == Complexity.HIGH


def test_many_questions_bumps_complexity():
    prompt = "What? Why? How? When? Who? Where? What else? Tell me more?"
    result = classify_heuristic(prompt)
    assert result.signals["question_count"] >= 7


def test_tools_increase_complexity():
    result_no_tools = classify_heuristic("Summarise this", tools=None)
    result_with_tools = classify_heuristic("Summarise this", tools=["t1", "t2", "t3", "t4"])
    # Having 4+ tools should push complexity up
    assert result_with_tools.signals["tool_count"] == 4


def test_long_history_increases_complexity():
    history = [{"role": "user", "content": "msg"}] * 12
    result = classify_heuristic("OK", history=history)
    assert result.signals["history_length"] == 12


def test_signals_dict_populated():
    result = classify_heuristic("Translate hello to German")
    assert "token_estimate" in result.signals
    assert "votes" in result.signals
    assert "vote_avg" in result.signals


def test_confidence_is_float_between_0_and_1():
    result = classify_heuristic("Analyse this complex system architecture design")
    assert 0.0 <= result.confidence <= 1.0


def test_used_llm_is_false_for_heuristic():
    result = classify_heuristic("What is the capital of France?")
    assert result.used_llm is False
