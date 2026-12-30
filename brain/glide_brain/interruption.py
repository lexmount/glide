"""Acoustic echo suppression and semantic interruption exports.

All regex-based natural-language classifiers have been removed in favor of
`glide_brain.semantic_gate.SemanticGate`, which performs neural-semantic
turn classification, addressee resolution, and end-of-utterance detection
across all languages without hardcoded phrase patterns.
"""

from __future__ import annotations

from .semantic_gate import DEFAULT_AGENT_NAMES, FastRoute, SemanticGate, TurnVerdict
from .text_utils import is_echo

__all__ = [
    "DEFAULT_AGENT_NAMES",
    "FastRoute",
    "SemanticGate",
    "TurnVerdict",
    "is_echo",
]
