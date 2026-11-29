"""PII detection & masking tuned for Indian financial data (DPDP Act awareness).

Masking runs on the user question *before* it reaches any LLM and on the answer
before it leaves the API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def _luhn_ok(number: str) -> bool:
    """Return whether a 13-19 digit number passes the Luhn checksum."""
    digits = re.sub(r"\D", "", number)
    if not 13 <= len(digits) <= 19:
        return False

    checksum = 0
    parity = len(digits) % 2
    for i, char in enumerate(digits):
        digit = int(char)
        if i % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


PII_PATTERNS: dict[str, re.Pattern] = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PAN": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "IFSC": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", re.IGNORECASE),
    "ACCOUNT": re.compile(
        r"(?i)(?:account\s*(?:no\.?|number|#)\s*[:#-]?\s*|a/c\s*[:#-]?\s*)([0-9]{9,18})\b"
    ),
    "CARD": re.compile(r"(?<![\w,₹$])[0-9](?:[ -]?[0-9]){12,18}(?![\d,])"),
    "AADHAAR": re.compile(r"(?<![\w,₹$])[2-9][0-9]{3}[ -]?[0-9]{4}[ -]?[0-9]{4}(?![ -]?[0-9])"),
    "PHONE": re.compile(r"(?<![\w,₹$])(?:\+91[ -]?|0)?[6-9](?:[ -]?[0-9]){9}(?![ -]?[0-9])"),
}


@dataclass
class PIIResult:
    text: str
    found: dict[str, int]

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def mask_pii(text: str) -> PIIResult:
    """Mask recognized personal and financial identifiers and count each label."""
    found: dict[str, int] = {}
    for label, pattern in PII_PATTERNS.items():
        def replace(match: re.Match) -> str:
            if label == "CARD" and not _luhn_ok(match.group(0)):
                return match.group(0)

            found[label] = found.get(label, 0) + 1
            if label == "ACCOUNT":
                start, end = match.span(1)
                relative_start = start - match.start()
                relative_end = end - match.start()
                return (
                    match.group(0)[:relative_start]
                    + "[ACCOUNT_REDACTED]"
                    + match.group(0)[relative_end:]
                )
            return f"[{label}_REDACTED]"

        text = pattern.sub(replace, text)
    return PIIResult(text=text, found=found)
