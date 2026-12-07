import pytest

from parkwise.hitl.commands import Command, normalize_reference, parse_command, parse_llm_json


@pytest.mark.parametrize("text, expected", [
    ("approve DP-000123", Command("approve", "DP-000123")),
    ("Please approve dp 123", Command("approve", "DP-000123")),
    ("accepted CH-45", Command("approve", "CH-000045")),
    ("refuse CH-000045 because the chargers are closed for maintenance",
     Command("refuse", "CH-000045", "the chargers are closed for maintenance")),
    ("reject DP-7: plate looks wrong", Command("refuse", "DP-000007", "plate looks wrong")),
    ("refuse DP-7", Command("refuse", "DP-000007", None)),
    ("show DP-000123", Command("show", "DP-000123")),
    ("list", Command("list")),
    ("what's pending", Command("list")),
])
def test_clear_commands_are_parsed_by_rules(text, expected):
    assert parse_command(text) == expected


@pytest.mark.parametrize("text", [
    "the van booking for Saturday is fine",          # no reference: needs the LLM
    "approve DP-1 and DP-2",                          # two references
    "approve DP-1? no, do not",                       # contradictory
    "approve DP-1 ... actually no, refuse it",        # change of mind
    "refuse DP-1, no wait, approve it",               # change of mind
    "hmm, DP-000123 looks suspicious",                # no action word
])
def test_unclear_messages_are_left_to_the_llm(text):
    assert parse_command(text) is None


def test_reference_normalisation():
    assert normalize_reference("dp-12") == "DP-000012"
    assert normalize_reference("CH 000045") == "CH-000045"
    assert normalize_reference("nothing here") is None


def test_llm_json_is_validated_against_pending_requests():
    pending = ["DP-000001", "CH-000002"]
    ok = parse_llm_json('Sure: {"action": "refuse", "reference": "CH-2", "reason": "maintenance"}', pending)
    assert ok == Command("refuse", "CH-000002", "maintenance", source="llm")
    assert parse_llm_json('{"action": "approve", "reference": "DP-999"}', pending).action == "unclear"
    assert parse_llm_json("I think you should approve it", pending).action == "unclear"
    assert parse_llm_json('{"action": "delete everything"}', pending).action == "unclear"
    assert parse_llm_json('{"action": "list"}', pending).action == "list"
    assert parse_llm_json('{"action": "show", "reference": "CH-2"}', pending) == Command("show", "CH-000002", source="llm")


def test_llm_may_omit_the_reference_only_when_one_request_is_pending():
    assert parse_llm_json('{"action": "approve", "reference": null}', ["DP-000001"]).reference == "DP-000001"
    assert parse_llm_json('{"action": "approve", "reference": null}', ["DP-000001", "DP-000002"]).action == "unclear"
    approve = parse_llm_json('{"action": "approve", "reference": "DP-1", "reason": "x"}', ["DP-000001"])
    assert approve.reason is None  # a reason only travels with a refusal
