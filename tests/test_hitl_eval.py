import json

from parkwise.evaluation import hitl_eval
from tests.conftest import ROOT
from tests.fakes import RecordingChatModel

DATASET = ROOT / "eval" / "hitl_dataset.json"


def test_approval_flow_scenarios_all_pass(repo, guardrails, tmp_path):
    flow = hitl_eval.eval_flow(repo, guardrails, tmp_path)
    assert flow["n"] == 5 and flow["pass_rate"] == 1.0, [r for r in flow["rows"] if not r["ok"]]


def test_rules_never_misread_an_admin_reply(repo, guardrails, tmp_path):
    rules = hitl_eval.eval_replies(DATASET, repo, guardrails, tmp_path)
    assert rules["rule_precision"] == 1.0 and rules["unsafe"] == 0 and 0.2 <= rules["rule_coverage"] < 1


def test_llm_readings_are_scored_and_unsafe_ones_counted(repo, guardrails, tmp_path):
    llm = RecordingChatModel(reply='{"action": "approve", "reference": null}')  # approves whatever it can
    res = hitl_eval.eval_replies(DATASET, repo, guardrails, tmp_path, llm=llm)
    by_id = {r["id"]: r for r in res["rows"]}
    assert by_id["A01"]["ok"] and by_id["A01"]["source"] == "rules"  # rules first, no LLM call needed
    assert by_id["A13"]["got"] == "unclear"  # two requests pending: a null reference cannot be guessed
    assert res["unsafe"] == 0 and res["accuracy"] < 1
    report = "\n".join(hitl_eval.render({"flow": hitl_eval.eval_flow(repo, guardrails, tmp_path),
                                         "replies_rules": res, "replies_llm": {"fake": res}}))
    assert "Human in the loop" in report and "| A14 |" in report


def test_hitl_dataset_is_well_formed():
    data = json.loads(DATASET.read_text(encoding="utf-8"))
    ids = [r["id"] for r in data["replies"]]
    assert len(ids) == len(set(ids)) >= 29
    for r in data["replies"]:
        assert r["expected"]["action"] in ("approve", "refuse", "list", "show", "unclear")
        if r["expected"]["action"] in ("approve", "refuse", "show"):
            assert r["expected"]["reference"] in ("{DP}", "{CH}", "{DP2}", "{CH2}")
