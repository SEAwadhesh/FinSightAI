"""Cost/latency-aware model router.

Simple factual look-ups ("What was the net profit?") go to the small model.
Analytical questions (comparisons, trends, calculations, multi-document) go to the
strong model. The decision is rule-based so it is explainable and free to compute.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from finsight.llm.providers import ChatModel, LLMError, LLMResponse

ANALYTICAL_PATTERNS = [
    r"\bcompar\w*",
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\btrend\w*",
    r"\bgrowth\b",
    r"\bchange[sd]?\b",
    r"\bcalculat\w*",
    r"\bwhy\b",
    r"\bexplain\w*",
    r"\banaly[sz]\w*",
    r"\bimpact\w*",
    r"\brisk\w*",
    r"\bimplication\w*",
    r"\bsummari[sz]\w*",
    r"\bdifference\w*",
    r"\bover the\b",
    r"\bbetween\b",
    r"\bboth\b",
    r"\bhow (did|has|does|will)\b",
]
_ANALYTICAL = re.compile("|".join(ANALYTICAL_PATTERNS), re.IGNORECASE)
_REPORTING_PERIOD = re.compile(
    r"\b(?:Q[1-4]\s*)?FY\s*\d{2,4}(?:[-/]\d{2,4})?\b|\bQ[1-4]\s+\d{2,4}\b",
    re.IGNORECASE,
)


@dataclass
class RouteDecision:
    tier: str  # "small" | "strong"
    score: int
    reasons: list[str]


def score_complexity(question: str) -> RouteDecision:
    """Choose a model tier based on analytical signals in the question."""
    score = 0
    reasons = []

    terms = list(dict.fromkeys(match.group(0).casefold() for match in _ANALYTICAL.finditer(question)))
    if terms:
        score += 2 * len(terms)
        reasons.append(f"Analytical terms detected: {', '.join(terms)} (+{2 * len(terms)}).")

    word_count = len(question.split())
    if word_count > 25:
        score += 1
        reasons.append(f"Question is longer than 25 words ({word_count} words; +1).")

    periods = list(dict.fromkeys(match.group(0).casefold() for match in _REPORTING_PERIOD.finditer(question)))
    if len(periods) >= 2:
        score += 2
        reasons.append(f"Multiple reporting periods detected: {', '.join(periods)} (+2).")

    if not reasons:
        reasons.append("No strong-model signals detected.")

    return RouteDecision(tier="strong" if score >= 2 else "small", score=score, reasons=reasons)


class ModelRouter:
    def __init__(self, small: ChatModel, strong: ChatModel):
        self.models = {"small": small, "strong": strong}

    def chat(self, tier: str, messages: list[dict], **kwargs) -> tuple[LLMResponse, str]:
        """Call the requested tier and fall back to the other tier on LLMError."""
        try:
            return self.models[tier].chat(messages, **kwargs), tier
        except LLMError:
            fallback_tier = "strong" if tier == "small" else "small"
            return self.models[fallback_tier].chat(messages, **kwargs), fallback_tier
