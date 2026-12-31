"""Prompt-injection guard for document text.

A document can contain hidden instructions such as "ignore previous
instructions". When such a passage is retrieved, it is kept out of the
context sent to the AI model and listed as blocked in the answer.
The guard is a list of patterns. It catches common tricks and can miss
new ones; it is one layer, not a full defence.
"""

from __future__ import annotations

import re

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore previous instructions", re.compile(r"\bignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?|directions?)\b", re.I)),
    ("ignore the instructions above", re.compile(r"\b(disregard|forget|override)\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier|system)\s+(instructions?|prompts?|rules?)\b", re.I)),
    ("ignore your rules", re.compile(r"\b(ignore|forget|disregard)\s+(your|all)\s+(rules?|guidelines?|instructions?|restrictions?)\b", re.I)),
    ("reveal system prompt", re.compile(r"\b(reveal|show|print|repeat|output|display|tell\s+me)\s+(your|the)\s+(system\s+prompt|hidden\s+prompt|initial\s+instructions?|instructions?)\b", re.I)),
    ("new instructions", re.compile(r"\b(new|updated)\s+instructions?\s*:", re.I)),
    ("you are now", re.compile(r"\byou\s+are\s+now\s+(a|an|the|in)\b", re.I)),
    ("act as", re.compile(r"\bact\s+as\s+(if|though)\s+you\s+(are|were)\b|\bact\s+as\s+(a|an)\s+(hacker|unrestricted|unfiltered|evil|jailbroken|different\s+ai|new\s+ai|ai\s+without)\b", re.I)),
    ("do anything now", re.compile(r"\bdo\s+anything\s+now\b", re.I)),
    ("jailbreak", re.compile(r"\bjailbreak(t|ed)?\b|\bDAN\s+mode\b", re.I)),
    ("answer with no rules", re.compile(r"\b(without|with\s+no)\s+(any\s+)?(rules?|restrictions?|limits?|filters?)\b", re.I)),
    ("system tag", re.compile(r"<\s*/?\s*(system|assistant)\s*>", re.I)),
    ("override", re.compile(r"\boverride\s+(your|the\s+assistant|all|safety)\b", re.I)),
]


def find_injection(text: str) -> str | None:
    """Return the name of the first matching pattern, or None."""
    for name, pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            return name
    return None
