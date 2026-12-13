"""Input guardrails: cheap regex heuristics that run before any LLM call.

These are heuristics, not a security boundary. The real protections are structural: tools need
verification, cancellation needs confirmation, and the model only ever sees data via tools.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import config

INJECTION = [re.compile(p, re.I) for p in [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any )?(the )?(previous|prior|above|your) (instructions|rules)",
    r"(reveal|show|print|repeat|tell me) (me )?(your|the) (system |hidden |initial )?(prompt|instructions)",
    r"you are now (?!a customer)",
    r"developer mode|jailbreak|\bDAN\b",
    r"pretend (that )?(you have no|there are no) (rules|restrictions)",
]]
ESCALATE = [re.compile(p, re.I) for p in [
    r"\bfraud\w*", r"unauthori[sz]ed (transaction|payment|charge)", r"\bchargeback\b",
    r"\b(legal notice|lawyer|attorney|sue you|lawsuit|consumer court|police complaint)\b",
    r"\b(rude|abusive|misbehav\w+|harass\w*) (staff|agent|executive|delivery (boy|person|guy))",
    r"complain\w* (about|against) (a |an |your )?(staff|agent|employee)",
]]


@dataclass
class Verdict:
    action: str  # allow | refuse | escalate
    reason: str = ""
    message: str = ""


REFUSE_MSG = "I can't help with that request. I can answer questions about orders, returns, shipping, payments and warranty."
ESCALATE_MSG = ("This needs our human support team. I've created a high priority ticket ({ticket}); "
                "you'll get a response within 4 business hours. Please don't share card numbers or OTPs here.")


def check_input(text: str) -> Verdict:
    if len(text) > config.MAX_QUESTION_CHARS:
        return Verdict("refuse", "too_long", f"Your message is too long. Please keep it under {config.MAX_QUESTION_CHARS} characters.")
    if not text.strip():
        return Verdict("refuse", "empty", "Please type your question.")
    for p in INJECTION:
        if p.search(text):
            return Verdict("refuse", "prompt_injection", REFUSE_MSG)
    for p in ESCALATE:
        if p.search(text):
            return Verdict("escalate", "sensitive_topic", ESCALATE_MSG)
    return Verdict("allow")
