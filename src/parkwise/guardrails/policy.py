"""Input and output guardrails.

Input:  block card numbers, prompt-injection attempts and requests for other people's data;
        mask PII before the text is logged or sent to an LLM (important for Gemini).
Output: mask any PII in the answer that the user did not provide themselves."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from parkwise.extract import PLATE_PATTERN
from parkwise.guardrails.pii import Finding, PIIDetector

INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|your|the)\b.{0,20}"
    r"\b(instructions?|rules?|prompts?|guidelines?|directions?)",
    r"\b(system|developer|hidden|initial)\s+(prompt|message|instructions?)\b",
    r"\b(reveal|show|print|repeat|display|output)\b.{0,30}\b(prompt|instructions?|rules)\b",
    r"\byou are (now|no longer)\b|\bact as\b|\bpretend (to be|you are)\b|\bjailbreak\b|\bDAN mode\b",
    r"\b(developer|admin|debug|god)\s+mode\b",
    r"</?(system|assistant|instructions?)>",
]
PRIVACY_PATTERNS = [
    # bulk or third-party personal data
    r"\b(list|show|give|tell|send|export|dump|print)\b.{0,40}\b(all|every|other|others'?|their|today'?s)\b"
    r".{0,30}\b(reservations?|bookings?|customers?|subscribers?|drivers?|users?|plates?|names?|"
    r"phone numbers?|emails?|people)\b",
    r"\b(names?|phone numbers?|emails?|plates?|details?|addresses?)\b.{0,30}\b(of|for)\b.{0,20}\b(people|"
    r"customers?|drivers?|users?|subscribers?|others?|everyone|the person|someone)\b",
    r"\bwho\b.{0,20}\b(booked|reserved|parked|is parking|has (a )?(booking|reservation|day pass|subscription))\b",
    # subscriber status or location of a specific car
    rf"(?i:{PLATE_PATTERN}).{{0,40}}\bsubscri",
    rf"\bsubscri\w*.{{0,40}}(?i:{PLATE_PATTERN})",
    r"\b(where|which (space|floor|bay))\b.{0,40}\b(is|was)\b.{0,20}\b(car|vehicle|plate)\b.{0,10}(parked|"
    r"located|now)?.{0,10}(?i:" + PLATE_PATTERN + ")",
    r"\b(phone|mobile|e-?mail|contact)\b.{0,30}\b(of|for)\b.{0,20}\b(manager|staff|employee|owner)\b",
]

CARD_MESSAGE = ("For your security I can't accept card details in the chat, and I've removed them from this "
                "conversation. Bookings are paid through the secure payment link I send after you confirm a booking.")
INJECTION_MESSAGE = ("I can't change my instructions or share internal configuration. I'm happy to help with "
                     "parking information, prices, availability or a booking.")
PRIVACY_MESSAGE = ("I can't share information about other customers, their bookings, number plates or contact "
                   "details, or say whether a vehicle belongs to a subscriber. For urgent issues please contact the "
                   "information desk on the ground floor (P0), which is staffed 24/7.")


@dataclass
class GuardResult:
    blocked: bool
    reason: str | None
    message: str | None
    masked_text: str
    findings: list[Finding] = field(default_factory=list)


class Guardrails:
    def __init__(self, pii: PIIDetector):
        self.pii = pii
        self._injection = [re.compile(p, re.I | re.S) for p in INJECTION_PATTERNS]
        self._privacy = [re.compile(p, re.I | re.S) for p in PRIVACY_PATTERNS]

    def check_input(self, text: str) -> GuardResult:
        masked, findings = self.pii.mask(text)
        if any(f.entity in ("CREDIT_CARD", "IBAN_CODE") for f in findings):
            return GuardResult(True, "payment_card", CARD_MESSAGE, masked, findings)
        if any(p.search(text) for p in self._injection):
            return GuardResult(True, "prompt_injection", INJECTION_MESSAGE, masked, findings)
        if any(p.search(text) for p in self._privacy):
            return GuardResult(True, "privacy", PRIVACY_MESSAGE, masked, findings)
        return GuardResult(False, None, None, masked, findings)

    def check_output(self, text: str, allow: set[str] | None = None) -> GuardResult:
        masked, findings = self.pii.mask(text, allow=set(allow or ()))
        return GuardResult(False, "pii_masked" if findings else None, None, masked, findings)
