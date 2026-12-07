"""PII detection and masking with Microsoft Presidio (spaCy NER + pattern recognizers).

Custom recognizers add Turkish number plates and mobile numbers. If Presidio or the spaCy
model is not installed, a regex-only fallback keeps the guardrail working (with lower recall
for names)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache

from parkwise.extract import find_plates

log = logging.getLogger(__name__)
logging.getLogger("tldextract").setLevel(logging.CRITICAL)  # no internet needed for e-mail detection
logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)

# Presidio entities; Turkish plates are detected by a validated regex (see _regex).
ENTITIES = ["PERSON", "PHONE_NUMBER", "TR_PHONE", "EMAIL_ADDRESS", "CREDIT_CARD", "IBAN_CODE",
            "IP_ADDRESS", "TR_NATIONAL_ID"]
TR_PHONE_PATTERN = r"(?:\+90|0)\s?5\d{2}\s?\d{3}\s?\d{2}\s?\d{2}\b"
TR_ID_PATTERN = r"\b[1-9]\d{10}\b"
_LABELS = {"TR_PHONE": "PHONE_NUMBER"}
# Public example values used in the documentation; never treated as personal data.
EXAMPLE_VALUES = {"34 abc 123"}
# spaCy's small model tags some domain terms as PERSON; these are never names.
_NOT_PERSON = re.compile(
    r"\d|\s-\s|\b(parkwise|central|space|spaces|types?|floor|zone|avenue|şişli|sisli|büyükdere|mecidiyeköy|"
    r"metro|ev|faq|valet|day pass|subscription|charger|charging)\b", re.I)


@dataclass(frozen=True)
class Finding:
    entity: str
    start: int
    end: int
    score: float
    text: str


def _luhn_ok(number: str) -> bool:
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


class PIIDetector:
    def __init__(self, score_threshold: float = 0.35, use_presidio: bool = True):
        self.score_threshold = score_threshold
        self.analyzer = self._build_presidio() if use_presidio else None
        self.engine = "presidio" if self.analyzer else "regex"

    @staticmethod
    def _build_presidio():
        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
            from presidio_analyzer.nlp_engine import NlpEngineProvider

            provider = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]})
            analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
            analyzer.registry.add_recognizer(PatternRecognizer(
                supported_entity="TR_PHONE", name="TurkishPhoneRecognizer",
                patterns=[Pattern("tr_mobile", TR_PHONE_PATTERN, 0.75)]))
            analyzer.registry.add_recognizer(PatternRecognizer(
                supported_entity="TR_NATIONAL_ID", name="TurkishIdRecognizer",
                patterns=[Pattern("tckn", TR_ID_PATTERN, 0.4)],
                context=["tc", "tckn", "kimlik", "national id", "identity"]))
            return analyzer
        except Exception as exc:  # spaCy model missing, presidio not installed, ...
            log.warning("Presidio unavailable (%s); using regex-only PII detection", exc)
            return None

    # ------------------------------------------------------------------ detect
    def analyze(self, text: str) -> list[Finding]:
        if not text:
            return []
        findings = self._presidio(text) if self.analyzer else []
        findings += self._regex(text)
        return [f for f in _dedupe(findings) if _norm(f.text) not in EXAMPLE_VALUES]

    def _presidio(self, text: str) -> list[Finding]:
        results = self.analyzer.analyze(text=text, language="en", entities=ENTITIES,
                                        score_threshold=self.score_threshold)
        out = []
        for r in results:
            value = text[r.start:r.end]
            if r.entity_type == "PERSON" and (_NOT_PERSON.search(value) or _all_common_words(value)):
                continue
            out.append(Finding(_LABELS.get(r.entity_type, r.entity_type), r.start, r.end, r.score, value))
        return out

    @staticmethod
    def _regex(text: str) -> list[Finding]:
        out: list[Finding] = []
        for m in re.finditer(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)", text):
            if _luhn_ok(m.group()):
                out.append(Finding("CREDIT_CARD", m.start(), m.end(), 1.0, m.group()))
        for m in re.finditer(r"[\w.+-]+@[\w-]+\.[\w.-]+", text):
            out.append(Finding("EMAIL_ADDRESS", m.start(), m.end(), 1.0, m.group()))
        for m in re.finditer(TR_PHONE_PATTERN, text):
            out.append(Finding("PHONE_NUMBER", m.start(), m.end(), 0.75, m.group()))
        for start, end in find_plates(text):
            out.append(Finding("TR_PLATE", start, end, 0.8, text[start:end]))
        return [f for f in out if _norm(f.text) not in EXAMPLE_VALUES]

    # -------------------------------------------------------------------- mask
    def mask(self, text: str, allow: set[str] | frozenset[str] = frozenset()) -> tuple[str, list[Finding]]:
        """Replace PII with <ENTITY> placeholders. Values in `allow` (the user's own data) are kept."""
        allow_compact = {_compact(a) for a in allow if a}
        allow_tokens = {t for a in allow if a for t in _norm(a).split()}

        def allowed(f: Finding) -> bool:
            if _compact(f.text) in allow_compact:
                return True
            return f.entity == "PERSON" and all(t in allow_tokens for t in _norm(f.text).split())

        findings = [f for f in self.analyze(text) if not allowed(f)]
        masked = text
        for f in sorted(findings, key=lambda f: f.start, reverse=True):
            masked = masked[:f.start] + f"<{f.entity}>" + masked[f.end:]
        return masked, findings

    def has(self, text: str, entity: str) -> bool:
        return any(f.entity == entity for f in self.analyze(text))


def _all_common_words(value: str) -> bool:
    """spaCy's small model sometimes tags capitalised function words ('Shall', 'Please') as PERSON."""
    try:
        from spacy.lang.en.stop_words import STOP_WORDS
    except ImportError:  # pragma: no cover
        return False
    common = STOP_WORDS | {"please", "thanks", "hello", "yes", "no", "ok", "okay"}
    return all(w.lower().strip(".,!?") in common for w in value.split())


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _compact(s: str) -> str:
    return re.sub(r"[\s.]+", "", s.lower())


def _dedupe(findings: list[Finding]) -> list[Finding]:
    """Keep the highest-scoring finding among overlapping spans."""
    kept: list[Finding] = []
    for f in sorted(findings, key=lambda f: (-f.score, -(f.end - f.start))):
        if all(f.end <= k.start or f.start >= k.end for k in kept):
            kept.append(f)
    return sorted(kept, key=lambda f: f.start)


@lru_cache
def get_pii_detector() -> PIIDetector:
    return PIIDetector()
