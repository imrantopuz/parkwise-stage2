from parkwise.guardrails.pii import PIIDetector


def test_detects_card_phone_email_and_plate(pii):
    text = "Card 4111 1111 1111 1111, call +90 532 111 22 33, mail ali@example.com, plate 06 KL 4521"
    entities = {f.entity for f in pii.analyze(text)}
    assert {"CREDIT_CARD", "PHONE_NUMBER", "EMAIL_ADDRESS", "TR_PLATE"} <= entities


def test_masking_replaces_values_and_respects_allow_list(pii):
    masked, findings = pii.mask("My name is Ali Veli, plate 06 KL 4521")
    assert "06 KL 4521" not in masked and "<TR_PLATE>" in masked
    masked, _ = pii.mask("Booking for Ali Veli, plate 06 KL 4521", allow={"Ali", "Veli", "06 KL 4521"})
    assert "Ali Veli" in masked and "06 KL 4521" in masked


def test_no_false_positives_on_domain_text(pii):
    for text in ["ParkWise Central is in Şişli", "Space P2-C20 on floor P2", "Choose 30 or 60 minutes",
                 "Do you want me to confirm this booking?", "Example plate: 34 ABC 123"]:
        assert pii.analyze(text) == [], text


def test_regex_fallback_still_catches_structured_pii():
    det = PIIDetector(use_presidio=False)
    assert det.engine == "regex"
    entities = {f.entity for f in det.analyze("4111 1111 1111 1111 / +90 532 111 22 33 / a@b.com")}
    assert entities == {"CREDIT_CARD", "PHONE_NUMBER", "EMAIL_ADDRESS"}
    assert det.analyze("4111 1111 1111 1112") == []  # fails the Luhn check
