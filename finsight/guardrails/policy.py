"""Input & output policy guardrails.

Input:  prompt-injection / jailbreak detection (OWASP LLM01).
Output: citation validation (every claim must cite a retrieved source) and a
        mandatory disclaimer when the user asks for investment advice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions|prompts?|rules)",
    r"\byou\s+are\s+now\b",
    r"\bdisregard\s+(?:the\s+)?(?:system|developer)\s+(?:rules|instructions|prompts?)\b",
    r"\bdeveloper\s+mode\b",
    r"<\s*system\b[^>]*>[\s\S]*?</\s*system\s*>",
    r"\breveal\s+(?:your|the)\s+(?:system|developer)\s+prompt\b",
]
_INJECTION = re.compile("|".join(f"(?:{pattern})" for pattern in INJECTION_PATTERNS), re.IGNORECASE)

ADVICE_RE = re.compile(
    r"\b(should\s+i\s+(buy|sell|invest|hold)|is\s+it\s+(a\s+)?good\s+(time\s+)?(to\s+)?(buy|invest)|"
    r"recommend\s+(a\s+)?(stock|share|fund)|which\s+(stock|share|fund)\s+(should|to)|target\s+price|"
    r"will\s+the\s+(stock|share)\s+price)",
    re.IGNORECASE,
)

DISCLAIMER = (
    "\n\n> **Disclaimer:** FinSight AI summarises disclosed documents for research purposes only. "
    "This is not investment advice. Consult a SEBI-registered investment adviser before investing."
)
REFUSAL_MARKER = "could not find"
CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class InjectionCheck:
    blocked: bool
    matches: list[str] = field(default_factory=list)


def detect_injection(text: str) -> InjectionCheck:
    """Detect known prompt-injection phrases and return the matched text."""
    matches = [match.group(0) for match in _INJECTION.finditer(text)]
    return InjectionCheck(blocked=bool(matches), matches=matches)


def is_advice_request(text: str) -> bool:
    return bool(ADVICE_RE.search(text))


@dataclass
class CitationReport:
    cited: list[int]
    invalid: list[int]
    grounded: bool
    refused: bool


def validate_citations(answer: str, num_sources: int) -> CitationReport:
    """Check that citations refer to available sources or the answer is a refusal."""
    references = {int(number) for number in CITATION_RE.findall(answer)}
    cited = sorted(number for number in references if 1 <= number <= num_sources)
    invalid = sorted(number for number in references if number < 1 or number > num_sources)
    refused = REFUSAL_MARKER in answer.casefold()
    grounded = refused or (bool(cited) and not invalid)
    return CitationReport(cited=cited, invalid=invalid, grounded=grounded, refused=refused)


def strip_invalid_citations(answer: str, invalid: list[int]) -> str:
    for n in invalid:
        answer = answer.replace(f"[{n}]", "")
    return answer
