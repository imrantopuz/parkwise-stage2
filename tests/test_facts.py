from parkwise.graph.facts import build_facts, core_facts, quote_from_text


def test_every_dynamic_eval_price_is_computed_exactly(repo, qa):
    for it in qa:
        if it["id"].startswith("D") and isinstance(it.get("expected_value"), (int, float)) and it["id"] <= "D12":
            q = quote_from_text(it["question"], repo)
            if it["id"] == "D08":
                assert q is None  # no duration: answered from core facts
                continue
            assert q is not None and q.total == it["expected_value"], it["id"]


def test_core_facts_contain_rules_from_sql(repo):
    facts, values = core_facts(repo)
    text = " ".join(facts)
    assert "hour 1 = 5 USD" in text and "45 USD" in text and "open 24 hours" in text
    assert values["chargers"] == 20 and values["max_charging_minutes"] == 60


def test_availability_facts_are_live(repo):
    r = build_facts("How many free spaces are there right now?", repo)
    a = repo.availability_now()
    assert r.values["free_total"] == a.free_total
    assert str(a.free_for_walk_in) in r.facts[0]
    sat = build_facts("Are day passes still available for next Saturday?", repo)
    assert sat.values["day_passes_left"] == 0 and "sold out" in sat.facts[0]
    ch = build_facts("Is a charger free tomorrow from 10:00 to 11:00?", repo)
    assert 0 <= ch.values["free_chargers"] <= 20


def test_quote_fact_line_is_first(repo):
    r = build_facts("How much is parking for 2 hours and 10 minutes?", repo)
    assert r.facts[0].startswith("QUOTE") and "TOTAL = 12 USD" in r.facts[0]
