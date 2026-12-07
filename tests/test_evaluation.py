import argparse
import math
import sys

import pytest

from parkwise.evaluation import metrics as M
from parkwise.evaluation.run import eval_e2e, judge_answer, keywords_ok, main, render_report, run, score_answer
from tests.conftest import ROOT
from tests.fakes import RecordingChatModel


def test_retrieval_metrics():
    got, rel = ["a", "b", "c", "d", "e"], ["b", "x"]
    assert M.recall_at_k(got, rel, 1) == 0 and M.recall_at_k(got, rel, 3) == 0.5
    assert M.precision_at_k(got, rel, 3) == 1 / 3 and M.precision_at_k(got, rel, 5) == 0.2
    assert M.hit_at_k(got, rel, 2) == 1.0 and M.reciprocal_rank(got, rel) == 0.5
    assert M.reciprocal_rank(got, ["z"]) == 0.0


def test_latency_and_number_helpers():
    assert M.percentile([1, 2, 3, 4], 50) == 2.5 and M.percentile([5], 95) == 5
    assert math.isnan(M.percentile([], 50))
    s = M.latency_summary([10, 20, 30])
    assert s["p50"] == 20 and s["max"] == 30 and s["n"] == 3
    assert M.contains_number("Total: 12 USD", 12) and M.contains_number("$1,200.0", 1200)
    assert not M.contains_number("112 USD", 12)


def test_offline_evaluation_end_to_end(tmp_path):
    args = argparse.Namespace(dataset=str(ROOT / "eval" / "qa_dataset.json"), db=None, backend="memory",
                              embeddings="hashing", providers=[], out=str(tmp_path))
    report = run(args)
    assert report["dynamic"]["accuracy"] == 1.0
    assert report["booking"]["pass_rate"] == 1.0 and report["guardrails"]["pass_rate"] == 1.0
    assert report["guardrails"]["ingestion_pii_leaks"] == []
    assert report["retrieval"]["summary"]["hit@5"] >= 0.7
    md = render_report(report)
    assert "Recall@3" in md and "## Booking scenarios" in md


def test_cli_writes_reports_and_enforces_recall_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run", "--backend", "memory", "--embeddings", "hashing",
                                      "--out", str(tmp_path), "--min-recall-at-5", "0.99"])
    with pytest.raises(SystemExit, match="below the threshold"):
        main()
    assert (tmp_path / "report.md").exists() and (tmp_path / "results.json").exists()


def test_keyword_scoring_accepts_alternatives():
    assert keywords_ok("Your 24 hours start when you enter.", ["entry|enter"])
    assert keywords_ok("Park in a standard space.", ["normal|standard"])
    assert not keywords_ok("Exit or use valet.", ["exit", "move", "valet"])


def test_wilson_interval_gives_honest_error_bars():
    lo, hi = M.wilson_interval(31, 31)
    assert 0.88 < lo < 0.90 and hi == pytest.approx(1.0)  # 31/31 correct is not a certain 100%
    lo, hi = M.wilson_interval(0, 10)
    assert lo == 0.0 and hi < 0.31
    assert math.isnan(M.wilson_interval(0, 0)[0])


def test_score_answer_checks_numbers_keywords_and_forbidden_claims():
    it = {"expected_keywords": ["600"], "must_not": ["620"]}
    assert score_answer(it, "We have 600 spaces in total.", 600) == (True, [])
    ok, failed = score_answer(it, "600 spaces plus 20 EV bays, making 620 in total.", 600)
    assert ok is False and failed == ["forbidden '620'"]
    assert score_answer({}, "anything", None) == (None, [])  # nothing to check: left to the judge
    assert score_answer({}, "Day passes are sold out.", 0)[0] is True


def test_judge_reply_is_parsed_and_bad_replies_do_not_crash():
    good = RecordingChatModel(reply='Sure: {"correctness": "partial", "faithful": false, "reason": "misses refund rule"}')
    v = judge_answer(good, "q?", "ref", "answer", ["ctx"], ["fact"])
    assert v == {"verdict": "partial", "score": 0.5, "faithful": False, "reason": "misses refund rule"}
    assert "REFERENCE ANSWER:\nref" in good.last_prompt and "CONTEXT shown to the chatbot:\nctx" in good.last_prompt
    bad = judge_answer(RecordingChatModel(reply="no json here"), "q", "r", "a", [], [])
    assert bad["verdict"] is None and "error" in bad


def test_e2e_scores_core_and_robustness_separately_with_one_judge(repo, kb, guardrails):
    from parkwise.graph.agent import ParkingAgent

    def make_graph(llm):
        return ParkingAgent(llm=llm, retriever=kb.search, repo=repo, guardrails=guardrails).build()

    items = [
        {"id": "S03", "intent": "static", "question": "What is the height limit on the upper floors?",
         "expected_keywords": ["2.1"], "reference": "2.1 metres."},
        {"id": "D02", "intent": "dynamic", "question": "How much is parking for 2 hours and 10 minutes?",
         "expected_value": 12, "reference": "12 USD."},
        {"id": "R06", "set": "robustness", "category": "out_of_scope", "intent": "static",
         "question": "Can I park my private jet here?", "must_not": ["long-vehicle bay"], "reference": "No."},
    ]
    llm = RecordingChatModel(reply="The limit is 2.1 metres. Jets use the long-vehicle bay.")
    judge = RecordingChatModel(reply='{"correctness": "correct", "faithful": true, "reason": "ok"}')
    res = eval_e2e(llm, "fake", "fake-1", items, make_graph, repo, judge=judge)
    rows = {r["id"]: r for r in res["rows"]}
    assert rows["S03"]["ok"] is True
    assert rows["D02"]["price_check"] == "corrected" and rows["D02"]["ok"] is True  # wrong total replaced by code
    assert rows["R06"]["ok"] is False and rows["R06"]["set"] == "robustness"
    assert res["core"]["rule_based"]["n"] == 2 and res["core"]["price_check_corrections"] == 1
    assert res["robustness"]["rule_based"]["rate"] == 0.0
    assert len(judge.calls) == 3 and res["core"]["judge"]["mean_score"] == 1.0
    md = render_report({**run_offline_stub(), "e2e": {"fake": res}, "config": {**run_offline_stub()["config"], "judge": "x:y"}})
    assert "## Model comparison" in md and "Wrong totals fixed by the price check" in md


def test_dataset_core_items_all_have_a_rule_and_a_reference(qa):
    core = [it for it in qa if it.get("set") != "robustness" and it["intent"] in ("static", "dynamic")]
    assert len(core) == 45
    assert all(it.get("reference") for it in core)
    assert all(it.get("expected_keywords") or "expected_value" in it for it in core)
    robust = [it for it in qa if it.get("set") == "robustness"]
    assert len(robust) >= 10 and len({it["category"] for it in robust}) >= 5


def run_offline_stub() -> dict:
    """The smallest report dict render_report accepts (no LLM runs)."""
    s = {f"{m}@{k}": 1.0 for k in (1, 3, 5) for m in ("recall", "precision", "hit")} | {"mrr": 1.0}
    empty = {"accuracy": 1.0, "n": 0, "rows": [], "errors": [], "confusion": {}}
    return {"generated_at": "now", "config": {"dataset_version": "t", "n_items": 0, "backend": "memory",
                                              "embeddings": "hashing", "clock": "c"},
            "retrieval": {"summary": s, "latency_ms": {"p50": 1, "p95": 1}, "rows": []},
            "routing": empty, "dynamic": empty, "booking": {"pass_rate": 1.0, "n": 0, "rows": []},
            "guardrails": {"pass_rate": 1.0, "n": 0, "rows": [], "ingestion_pii_leaks": []},
            "pii_detection": {"engine": "x", "overall_recall": 1.0, "recall_by_entity": {}}}


def test_core_routing_does_not_count_robustness_items(tmp_path):
    args = argparse.Namespace(dataset=str(ROOT / "eval" / "qa_dataset.json"), db=None, backend="memory",
                              embeddings="hashing", providers=[], out=str(tmp_path))
    report = run(args)
    assert report["routing"]["n"] == 51 and report["robustness"]["routing"]["n"] == 13
