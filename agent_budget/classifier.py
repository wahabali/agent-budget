import re
import json
from dataclasses import dataclass
from typing import Optional

from .models import Complexity

# Keywords that signal task complexity
HIGH_KEYWORDS = [
    "compare", "analyse", "analyze", "explain why", "step by step",
    "architecture", "evaluate", "critique", "trade-off", "tradeoff",
    "synthesize", "synthesise", "debate", "design", "strategy",
    "what are the implications", "pros and cons", "deep dive",
    "comprehensive", "in-depth", "research", "investigate",
]

LOW_KEYWORDS = [
    "summarize", "summarise", "translate", "extract", "list",
    "what is", "format", "convert", "classify", "label",
    "fix typo", "correct grammar", "reformat", "rename",
    "yes or no", "true or false",
]

# Approximate token count from character count
def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class ClassifierResult:
    complexity: Complexity
    signals: dict
    confidence: float
    used_llm: bool = False


def classify_heuristic(
    prompt: str,
    tools: Optional[list] = None,
    history: Optional[list] = None,
) -> ClassifierResult:
    """
    Fast, zero-cost complexity classification using heuristics.
    Votes from multiple signals are averaged to produce a final score.
    Score < 0.5 → LOW, 0.5–1.2 → MEDIUM, > 1.2 → HIGH.
    """
    prompt_lower = prompt.lower()
    signals = {}
    votes = []

    # Signal 1: token count
    token_count = _estimate_tokens(prompt)
    signals["token_estimate"] = token_count
    if token_count < 500:
        votes.append(0)  # LOW
    elif token_count < 2000:
        votes.append(1)  # MEDIUM
    else:
        votes.append(2)  # HIGH

    # Signal 2: high-complexity keywords — weight by number of hits (capped at 3 votes)
    high_hits = [kw for kw in HIGH_KEYWORDS if kw in prompt_lower]
    signals["high_keyword_hits"] = high_hits
    for _ in range(min(len(high_hits), 3)):
        votes.append(2)

    # Signal 3: low-complexity keywords
    low_hits = [kw for kw in LOW_KEYWORDS if kw in prompt_lower]
    signals["low_keyword_hits"] = low_hits
    if low_hits and not high_hits:
        votes.append(0)

    # Signal 4: number of tools attached
    tool_count = len(tools) if tools else 0
    signals["tool_count"] = tool_count
    if tool_count > 3:
        votes.append(2)
    elif tool_count > 0:
        votes.append(1)

    # Signal 5: conversation history length
    history_len = len(history) if history else 0
    signals["history_length"] = history_len
    if history_len > 10:
        votes.append(2)
    elif history_len > 3:
        votes.append(1)

    # Signal 6: code blocks in prompt
    code_blocks = len(re.findall(r"```", prompt))
    signals["code_blocks"] = code_blocks // 2
    if code_blocks >= 2:
        votes.append(1)

    # Signal 7: multiple questions
    question_count = prompt.count("?")
    signals["question_count"] = question_count
    if question_count > 3:
        votes.append(2)
    elif question_count > 1:
        votes.append(1)

    if not votes:
        votes = [1]  # default to MEDIUM if no signals

    avg = sum(votes) / len(votes)
    signals["vote_avg"] = round(avg, 3)
    signals["votes"] = votes

    # Map average score to complexity
    if avg < 0.5:
        complexity = Complexity.LOW
    elif avg <= 1.2:
        complexity = Complexity.MEDIUM
    else:
        complexity = Complexity.HIGH

    # Confidence: inversely proportional to variance across votes
    if len(votes) > 1:
        variance = sum((v - avg) ** 2 for v in votes) / len(votes)
        confidence = max(0.0, 1.0 - (variance / 2.0))
    else:
        confidence = 0.5

    return ClassifierResult(
        complexity=complexity,
        signals=signals,
        confidence=round(confidence, 3),
    )


def classify_with_llm_fallback(
    prompt: str,
    client,
    tools: Optional[list] = None,
    history: Optional[list] = None,
    confidence_threshold: float = 0.6,
) -> ClassifierResult:
    """
    Run heuristic classifier first. If confidence is below threshold,
    call Claude Haiku to resolve the ambiguity.
    """
    result = classify_heuristic(prompt, tools, history)

    if result.confidence >= confidence_threshold:
        return result

    # Fallback: ask Haiku to classify
    classification_prompt = (
        "Classify this task complexity for LLM routing. "
        'Reply ONLY with valid JSON: {"complexity": "LOW" | "MEDIUM" | "HIGH"}\n\n'
        "LOW = simple lookup, translation, extraction, short formatting\n"
        "MEDIUM = analysis, comparison, multi-step reasoning, code review\n"
        "HIGH = architecture design, synthesis across many sources, original research\n\n"
        f"Task:\n{prompt[:600]}"
    )

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=20,
        messages=[{"role": "user", "content": classification_prompt}],
    )

    try:
        raw = response.content[0].text.strip()
        data = json.loads(raw)
        llm_complexity = Complexity(data["complexity"].lower())
    except Exception:
        # LLM returned something unexpected — keep heuristic result
        return result

    result.complexity = llm_complexity
    result.confidence = 0.95
    result.used_llm = True
    result.signals["llm_override"] = llm_complexity.value

    return result
