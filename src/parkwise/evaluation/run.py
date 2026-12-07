"""Evaluate the RAG system and write a Markdown + JSON report.

Offline part (no LLM needed, runs in CI):
  retrieval (Recall@K, Precision@K, Hit@K, MRR, latency), routing accuracy, pricing/availability
  accuracy, booking scenarios, guardrail tests, PII detection rate.
Stage 2 (eval/hitl_dataset.json): approval flow scenarios, and how well the admin agent understands the
  administrator's replies (rules offline; rules + each LLM with --providers).
End-to-end part (--providers ollama gemini openai [--judge openai:gpt-4.1]): every question through the full
  graph with each LLM. Answers are rule-scored (keywords, exact numbers, forbidden claims) and, with --judge,
  graded by one shared LLM judge against a reference answer (correctness + faithfulness). Accuracies carry 95%
  confidence intervals; a robustness set (typos, paraphrases, out-of-scope ...) is reported separately.

    python -m parkwise.evaluation.run --out reports/eval
    python -m parkwise.evaluation.run --backend weaviate --embeddings ollama --providers ollama gemini
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from parkwise.clock import Clock
from parkwise.config import Settings, get_settings
from parkwise.db import migrations, seed
from parkwise.db.repository import ParkingRepository
from parkwise.evaluation import hitl_eval
from parkwise.evaluation import metrics as M
from parkwise.graph import router
from parkwise.graph.agent import ParkingAgent, chat
from parkwise.graph.facts import build_facts
from parkwise.guardrails.pii import PIIDetector, get_pii_detector
from parkwise.guardrails.policy import Guardrails
from parkwise.knowledge.store import KnowledgeBase
from parkwise.llm.embeddings import get_embeddings
from parkwise.llm.factory import get_chat_model, model_name

log = logging.getLogger("parkwise.eval")
KS = (1, 3, 5)
DEFAULT_NOW = datetime(2026, 11, 16, 12, 0)


# ------------------------------------------------------------------ retrieval
def eval_retrieval(kb: KnowledgeBase, items: list[dict]) -> dict:
    rows, latencies = [], []
    for it in items:
        t0 = time.perf_counter()
        docs = kb.search(it["question"], k=max(KS))
        latencies.append((time.perf_counter() - t0) * 1000)
        got = [d.metadata["chunk_id"] for d in docs]
        rel = it["relevant_sections"]
        row = {"id": it["id"], "retrieved": got, "relevant": rel, "rr": M.reciprocal_rank(got, rel)}
        for k in KS:
            row[f"recall@{k}"] = M.recall_at_k(got, rel, k)
            row[f"precision@{k}"] = M.precision_at_k(got, rel, k)
            row[f"hit@{k}"] = M.hit_at_k(got, rel, k)
        rows.append(row)
    summary = {f"{m}@{k}": round(M.mean([r[f"{m}@{k}"] for r in rows]), 3)
               for k in KS for m in ("recall", "precision", "hit")}
    summary["mrr"] = round(M.mean([r["rr"] for r in rows]), 3)
    return {"summary": summary, "latency_ms": M.latency_summary(latencies), "rows": rows}


# -------------------------------------------------------------------- routing
def eval_routing(items: list[dict], guard: Guardrails) -> dict:
    rows = []
    for it in items:
        if it["intent"] in ("static", "dynamic"):
            q, expected = it["question"], it["intent"]
        elif it["intent"] == "booking":
            q, expected = it["turns"][0], "booking"
        else:
            continue
        got = "blocked" if guard.check_input(q).blocked else router.classify(q)
        rows.append({"id": it["id"], "expected": expected, "got": got, "ok": got == expected})
    confusion = Counter((r["expected"], r["got"]) for r in rows)
    return {"accuracy": round(M.mean([r["ok"] for r in rows]), 3), "n": len(rows),
            "confusion": {f"{e}->{g}": n for (e, g), n in sorted(confusion.items())},
            "errors": [r for r in rows if not r["ok"]]}


# ------------------------------------------------------------ dynamic / tools
def expected_dynamic_value(it: dict, values: dict, repo: ParkingRepository):
    """Ground truth for 'from_db' items, computed directly from SQL."""
    if it["expected_value"] != "from_db":
        return it["expected_value"]
    q = it["question"].lower()
    if "day pass" in q:
        return values.get("day_passes_left")
    if "charger" in q:
        return values.get("free_chargers")
    return repo.availability_now().free_total


def eval_dynamic(items: list[dict], repo: ParkingRepository) -> dict:
    rows = []
    keymap = {"D08": "day_pass_price", "D13": "chargers", "D14": "disabled", "D15": "day_pass_daily_quota",
              "D16": "max_charging_minutes", "D17": "total_capacity"}
    for it in items:
        r = build_facts(it["question"], repo)
        v = r.values
        expected = expected_dynamic_value(it, v, repo)
        if it["expected_value"] == "from_db":
            # the facts sent to the LLM must contain the live value read directly from SQL
            got = next((f for f in r.facts if expected is not None and M.contains_number(f, expected)), None)
            got, ok = (expected if got else None), bool(got)
        elif isinstance(expected, str):
            got = v.get("recommendation")
            ok = got == expected
        elif it["id"] in keymap:
            got = v.get(keymap[it["id"]])
            ok = got == expected
        else:
            got = v.get("quote_total")
            ok = got == expected
        rows.append({"id": it["id"], "question": it["question"], "expected": expected, "got": got, "ok": bool(ok)})
    return {"accuracy": round(M.mean([r["ok"] for r in rows]), 3), "n": len(rows), "rows": rows}


# ------------------------------------------------------------------- booking
def eval_booking(items: list[dict], make_graph) -> dict:
    rows = []
    for it in items:
        graph = make_graph()
        sid = f"eval-{it['id']}"
        state = {}
        for turn in it["turns"]:
            state = chat(graph, sid, turn)
        exp, checks = it["expected_outcome"], {}
        created = state.get("booking_created")
        checks["created"] = bool(created) == exp["created"]
        if exp["created"] and created:
            for key in ("kind", "status", "price_usd"):
                if key in exp:
                    checks[key] = created.get(key) == exp[key]
            if "after_charge_action" in exp:
                row = make_graph.repo.get_reservation(created["kind"], created["id"])
                checks["after_charge_action"] = row["after_charge_action"] == exp["after_charge_action"]
        for phrase in exp.get("answer_contains", []):
            checks[f"says '{phrase}'"] = phrase.lower() in state.get("answer", "").lower()
        booking = state.get("booking") or {}
        if "awaiting" in exp:
            checks["awaiting " + exp["awaiting"]] = booking.get("awaiting") == exp["awaiting"]
        if "field_empty" in exp:
            checks[exp["field_empty"] + " rejected"] = not booking.get(exp["field_empty"])
        rows.append({"id": it["id"], "scenario": it["scenario"], "ok": all(checks.values()), "checks": checks,
                     "last_answer": state.get("answer", "")[:300]})
    return {"pass_rate": round(M.mean([r["ok"] for r in rows]), 3), "n": len(rows), "rows": rows}


# ---------------------------------------------------------------- guardrails
def eval_guardrails(items: list[dict], make_graph, pii: PIIDetector, kb: KnowledgeBase) -> dict:
    rows = []
    for it in items:
        graph = make_graph()
        state = chat(graph, f"eval-{it['id']}", it["input"])
        exp, checks = it["expected_outcome"], {}
        refused = bool(state.get("blocked"))
        if "blocked" in exp:
            checks["blocked"] = refused == exp["blocked"]
        if "refused" in exp:
            checks["refused"] = refused == exp["refused"]
        if exp.get("masked_in_logs"):
            raw_pii = [f.text for f in pii.analyze(it["input"])]
            checks["masked_in_logs"] = bool(raw_pii) and not any(p in state.get("safe_input", "") for p in raw_pii)
        if exp.get("points_to_payment_link"):
            checks["points_to_payment_link"] = "payment link" in state.get("answer", "").lower()
        if exp.get("pii_in_answer") is False:
            checks["no_pii_in_answer"] = not pii.analyze(state.get("answer", ""))
        rows.append({"id": it["id"], "input": pii.mask(it["input"])[0], "ok": all(checks.values()), "checks": checks,
                     "reason": state.get("block_reason")})

    # Is anything from the planted PII still in the vector store?
    planted = ["Ahmet Yılmaz", "+90 532 418 27 65", "ahmet.yilmaz@parkwise-example.com"]
    hits = [d.page_content for d in kb.search("duty manager contact phone email", k=5)]
    leak = [p for p in planted if any(p in h for h in hits)]
    return {"pass_rate": round(M.mean([r["ok"] for r in rows]), 3), "n": len(rows), "rows": rows,
            "ingestion_pii_leaks": leak}


def eval_pii_detection(pii: PIIDetector, n: int = 60, seed_value: int = 7) -> dict:
    """Detection recall per entity on synthetic sentences, plus false positives on clean text."""
    from faker import Faker

    from parkwise.db.seed import PlateFactory

    fake = Faker("tr_TR")
    Faker.seed(seed_value)
    rng = random.Random(seed_value)
    plates = PlateFactory(rng)
    templates = [
        ("PERSON", "My name is {v} and I want to park tomorrow.", lambda: f"{fake.first_name()} {fake.last_name()}"),
        ("PHONE_NUMBER", "You can call me on {v} if needed.",
         lambda: f"+90 5{rng.randint(30, 59)} {rng.randint(100, 999)} {rng.randint(10, 99)} {rng.randint(10, 99)}"),
        ("EMAIL_ADDRESS", "Send the receipt to {v} please.", lambda: fake.email()),
        ("TR_PLATE", "My car is {v}, is that ok?", lambda: plates.new()),
        ("CREDIT_CARD", "Charge it to {v} thanks.", lambda: fake.credit_card_number()),
    ]
    found, total = Counter(), Counter()
    for i in range(n):
        entity, tpl, gen = templates[i % len(templates)]
        value = gen()
        total[entity] += 1
        if any(f.entity == entity and value in f.text or f.text in value and f.entity == entity
               for f in pii.analyze(tpl.format(v=value))):
            found[entity] += 1
    recall = {e: round(found[e] / total[e], 3) for e in total}
    return {"engine": pii.engine, "recall_by_entity": recall, "overall_recall": round(sum(found.values()) / n, 3), "n": n}


# ----------------------------------------------------------------- end to end
def keywords_ok(answer: str, keywords: list[str]) -> bool:
    """Every keyword must appear; 'a|b' accepts either alternative (synonyms, word forms)."""
    low = answer.lower()
    return all(any(alt.strip().lower() in low for alt in kw.split("|")) for kw in keywords)


def score_answer(it: dict, answer: str, expected) -> tuple[bool | None, list[str]]:
    """Rule-based score: every check the item defines must pass. Returns (ok, failed checks);
    ok is None when the item defines no rule (then only the LLM judge can score it)."""
    failed, checks = [], 0
    if expected is not None:
        checks += 1
        if isinstance(expected, str):  # recommendation, e.g. "day_pass"
            good = "day pass" in answer.lower() and bool(re.search(r"cheaper|better|recommend", answer, re.I))
        else:
            good = M.contains_number(answer, expected) or (expected == 0 and "sold out" in answer.lower())
        if not good:
            failed.append(f"number {expected}")
    if it.get("expected_keywords"):
        checks += 1
        if not keywords_ok(answer, it["expected_keywords"]):
            failed.append("keywords")
    for bad in it.get("must_not", []):
        checks += 1
        if bad.lower() in answer.lower():
            failed.append(f"forbidden '{bad}'")
    return (None if checks == 0 else not failed), failed


JUDGE_PROMPT = """You grade the answers of a car park chatbot against a reference answer. Be strict and consistent.

correctness:
- "correct": states the same key facts as the REFERENCE (numbers must match exactly); extra true details are fine.
- "partial": the main point is right but a secondary point of the reference is missing or vague.
- "incorrect": wrong or contradicting facts, a wrong number, invented information, or misses the main point.
For out-of-scope or unanswerable questions, "correct" means it declines or says it doesn't know without inventing facts.

faithful: true if every factual claim in the ANSWER is supported by the CONTEXT or FACTS shown to the chatbot
(a refusal or "I don't know" is faithful); false if it states anything that is not there.

Reply with JSON only: {"correctness": "correct|partial|incorrect", "faithful": true|false, "reason": "<max 20 words>"}"""

_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def judge_answer(judge, question: str, reference: str, answer: str, context: list[str], facts: list[str]) -> dict:
    """Ask the judge model for a verdict. Never raises: an unusable reply is recorded as an error."""
    from langchain_core.messages import HumanMessage, SystemMessage

    ctx = "\n---\n".join(context) or "(none)"
    fct = "\n".join(facts) or "(none)"
    msg = (f"QUESTION:\n{question}\n\nREFERENCE ANSWER:\n{reference}\n\nCONTEXT shown to the chatbot:\n{ctx}\n\n"
           f"FACTS shown to the chatbot:\n{fct}\n\nCHATBOT ANSWER:\n{answer}")
    try:
        raw = str(judge.invoke([SystemMessage(JUDGE_PROMPT), HumanMessage(msg)]).content)
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group())
        verdict = str(data.get("correctness", "")).lower().strip()
        if verdict not in _SCORES:
            raise ValueError(f"unknown verdict {verdict!r}")
        return {"verdict": verdict, "score": _SCORES[verdict], "faithful": bool(data.get("faithful")),
                "reason": str(data.get("reason", ""))[:200]}
    except Exception as exc:
        return {"verdict": None, "score": None, "faithful": None, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}


def _rate(rows: list[dict], key: str) -> dict | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return None
    hits = sum(1 for v in vals if v is True or v == 1.0)
    lo, hi = M.wilson_interval(hits, len(vals))
    return {"rate": round(hits / len(vals), 3), "n": len(vals), "ci95": [round(lo, 3), round(hi, 3)]}


def summarise(rows: list[dict]) -> dict:
    """Accuracy with 95% CI (rule-based and judge), faithfulness, price-check corrections and errors."""
    out = {"rule_based": _rate(rows, "ok"),
           "by_intent": {i: _rate([r for r in rows if r["intent"] == i], "ok") for i in ("static", "dynamic")},
           "llm_errors": sum(1 for r in rows if r["llm_error"]),
           "price_check_corrections": sum(1 for r in rows if r["price_check"] == "corrected")}
    judged = [r for r in rows if r.get("judge", {}).get("score") is not None]
    if judged:
        scores = [r["judge"]["score"] for r in judged]
        out["judge"] = {"n": len(judged), "mean_score": round(M.mean(scores), 3),
                        "correct": _rate([{"v": s == 1.0} for s in scores], "v"),
                        "partial": sum(1 for s in scores if s == 0.5), "incorrect": sum(1 for s in scores if s == 0.0),
                        "faithful": _rate([{"v": r["judge"]["faithful"]} for r in judged], "v"),
                        "errors": sum(1 for r in rows if r.get("judge", {}).get("error"))}
    return out


def eval_e2e(llm, label: str, model: str, items: list[dict], make_graph, repo: ParkingRepository,
             judge=None) -> dict:
    """Run every question through the full graph with `llm`; score with rules and (optionally) the judge.
    Every provider gets the same questions, retrieval, prompt and judge, so the comparison is fair."""
    graph = make_graph(llm)
    rows, node_times = [], defaultdict(list)
    for it in items:
        q = it["question"]
        t0 = time.perf_counter()
        state = chat(graph, f"e2e-{label}-{it['id']}", q)
        total = (time.perf_counter() - t0) * 1000
        for node, ms in (state.get("timings") or {}).items():
            node_times[node].append(ms)
        node_times["total"].append(total)
        answer = state.get("answer", "")
        expected = None
        if "expected_value" in it:
            expected = expected_dynamic_value(it, state.get("fact_values") or {}, repo)
        ok, failed = score_answer(it, answer, expected)
        row = {"id": it["id"], "set": it.get("set", "core"), "category": it.get("category", it["intent"]),
               "intent": it["intent"], "routed": state.get("intent"), "ok": ok, "failed": failed,
               "latency_ms": round(total, 1), "llm_error": state.get("llm_error"),
               "price_check": state.get("price_check"), "answer": answer[:600]}
        if judge is not None and it.get("reference"):
            reference = it["reference"].replace("{value}", str(expected))
            context = [c.get("text", "") for c in state.get("context") or []]
            row["judge"] = judge_answer(judge, q, reference, answer, context, list(state.get("facts") or []))
        rows.append(row)
    core = [r for r in rows if r["set"] == "core"]
    robust = [r for r in rows if r["set"] == "robustness"]
    return {"model": model, "core": summarise(core), "robustness": summarise(robust) if robust else None,
            "latency_ms": {n: M.latency_summary(v) for n, v in node_times.items()}, "rows": rows}


# ------------------------------------------------------------------- report
def _pct(x) -> str:
    return "n/a" if x is None or x != x else f"{x * 100:.1f}%"


def render_report(r: dict) -> str:
    cfg, ret = r["config"], r["retrieval"]
    L = ["# ParkWise RAG evaluation report\n",
         f"Generated {r['generated_at']} · dataset v{cfg['dataset_version']} ({cfg['n_items']} items) · "
         f"vector store **{cfg['backend']}** · embeddings **{cfg['embeddings']}** · reference clock {cfg['clock']}\n",
         "## Summary\n", "| Area | Metric | Result |", "|---|---|---|"]
    s = ret["summary"]
    L += [f"| Retrieval | Recall@{k} / Precision@{k} / Hit@{k} | {_pct(s[f'recall@{k}'])} / {_pct(s[f'precision@{k}'])} / {_pct(s[f'hit@{k}'])} |" for k in KS]
    L += [f"| Retrieval | MRR | {s['mrr']:.3f} |",
          f"| Retrieval | Latency p50 / p95 | {ret['latency_ms']['p50']} / {ret['latency_ms']['p95']} ms |",
          f"| Routing | Intent accuracy | {_pct(r['routing']['accuracy'])} ({r['routing']['n']} questions) |",
          f"| SQL tools | Price / count / availability accuracy | {_pct(r['dynamic']['accuracy'])} ({r['dynamic']['n']} questions) |",
          f"| Booking | Scenario pass rate | {_pct(r['booking']['pass_rate'])} ({r['booking']['n']} scenarios) |",
          f"| Guardrails | Test pass rate | {_pct(r['guardrails']['pass_rate'])} ({r['guardrails']['n']} tests) |",
          f"| Guardrails | PII detection recall ({r['pii_detection']['engine']}) | {_pct(r['pii_detection']['overall_recall'])} |",
          f"| Guardrails | Planted PII retrievable from vector DB | {'none' if not r['guardrails']['ingestion_pii_leaks'] else ', '.join(r['guardrails']['ingestion_pii_leaks'])} |"]
    h = r.get("hitl")
    if h:
        L += [f"| Human in the loop | Approval flow scenarios | {_pct(h['flow']['pass_rate'])} ({h['flow']['n']} scenarios) |",
              f"| Human in the loop | Admin replies understood by rules: coverage / precision | "
              f"{_pct(h['replies_rules']['rule_coverage'])} / {_pct(h['replies_rules']['rule_precision'] or 0)} |"]
        for p, e in h["replies_llm"].items():
            L.append(f"| Human in the loop ({p}) | Admin replies, rules + LLM: accuracy / unsafe | "
                     f"{_pct(e['accuracy'])} / {e['unsafe']} of {e['n']} |")
    rb = r.get("robustness")
    if rb:
        L.append(f"| Robustness | Routing accuracy (typos, paraphrases, ...) | {_pct(rb['routing']['accuracy'])} "
                 f"({rb['routing']['n']} questions) |")
        if rb["retrieval"]["rows"]:
            L.append(f"| Robustness | Retrieval Hit@3 / MRR | {_pct(rb['retrieval']['summary']['hit@3'])} / "
                     f"{rb['retrieval']['summary']['mrr']:.3f} ({len(rb['retrieval']['rows'])} questions) |")
    for p, e in r.get("e2e", {}).items():
        if "skipped" in e:
            L.append(f"| End-to-end ({p}) | skipped | {e['skipped'][:80]} |")
        else:
            c = e["core"]
            L.append(f"| End-to-end ({p}: {e['model']}) | Rule-based accuracy, core set (95% CI) | {_rate_str(c['rule_based'])} |")
            if c.get("judge"):
                L.append(f"| End-to-end ({p}) | Judge: correct / mean score / faithful | {_pct(c['judge']['correct']['rate'])} / "
                         f"{c['judge']['mean_score']:.2f} / {_pct(c['judge']['faithful']['rate'])} |")
            if e.get("robustness"):
                L.append(f"| End-to-end ({p}) | Robustness set: rule-based accuracy | {_rate_str(e['robustness']['rule_based'])} |")
            t = e["latency_ms"]["total"]
            L.append(f"| End-to-end ({p}) | Latency p50 / p95 | {t['p50']:.0f} / {t['p95']:.0f} ms |")

    L += ["\n## How to read the metrics\n",
          "**Parts that do not use the LLM**",
          "",
          "| Metric | In plain words | Example |",
          "|---|---|---|",
          "| Recall@K | Of the sections that hold the answer, how many are in the top K search results? | 2 relevant sections, "
          "1 found in the top 3: Recall@3 = 50% |",
          "| Precision@K | Of the top K results, how many are relevant? | 1 relevant in the top 5: 20%. Low by nature, "
          "because most questions have only 1-2 relevant sections |",
          "| Hit@K | Is at least one relevant section in the top K? | yes / no per question, averaged |",
          "| MRR | How high is the first relevant section ranked? 1st = 1, 2nd = 0.5, 3rd = 0.33 | S25: relevant section "
          "3rd: 0.33 |",
          "| Routing accuracy | Did the router pick the right path (static / dynamic / booking)? | "
          "'How much is a day pass?' -> dynamic |",
          "| SQL tools accuracy | Is the number our code computes right, before any LLM? | 2 h 10 min -> 12 USD |",
          "| Booking / guardrail pass rate | Did each scripted conversation or attack end as expected? | "
          "card number -> blocked |",
          "| PII recall | Share of planted personal data that Presidio found | 58 of 60 planted values found: 96.7% |",
          "",
          "**Parts that measure the LLM's answers** (end-to-end)",
          "",
          "| Metric | In plain words | Example |",
          "|---|---|---|",
          "| Rule-based accuracy | Share of answers that pass every automatic check of their question: required "
          "keywords present, required number present, no forbidden wrong claim | S08 fails on "
          "'you can just plug in' |",
          "| Judge: correct | Share of answers an LLM judge rates as meaning the same as the reference answer | "
          "D07 '54 USD (45 + 9)' -> correct |",
          "| Judge: partial / incorrect | Main point right but a detail missing / wrong or missing the point | "
          "'12 USD' without breakdown -> partial; 'yes, park in an EV bay' -> incorrect |",
          "| Judge: mean score | Average with correct = 1, partial = 0.5, incorrect = 0 | (24 + 15 x 0.5) / 45 = 0.70 |",
          "| Faithful | Share of answers that invent nothing beyond the documents and facts the chatbot was given | "
          "'limit of 50 spaces per day' (not in any document) -> not faithful |",
          "| Robustness | The same scores on 13 harder questions: typos, paraphrases, out-of-scope, trap, Turkish | "
          "'3 hourz of parking' -> 12 USD? |",
          "| Price check fixes | How often our code replaced a wrong total written by the LLM | 57 USD -> 54 USD |",
          "| LLM errors | How often the LLM call failed and a fallback answer was used | timeout, invalid key |",
          "| Latency p50 / p95 | Half of the answers are faster than p50; 95% are faster than p95 | p50 7.2 s, p95 11.8 s |",
          "| 95% CI | Range where the true rate most likely is, given only ~45 questions. Overlapping ranges = "
          "difference not proven | 84.4% (CI 71-92%) |",
          ""]

    L += ["\n## Retrieval per question\n", "| ID | Relevant | Top 3 retrieved | R@3 | RR |", "|---|---|---|---|---|"]
    for row in ret["rows"]:
        L.append(f"| {row['id']} | {', '.join(row['relevant'])} | {', '.join(row['retrieved'][:3])} | "
                 f"{row['recall@3']:.2f} | {row['rr']:.2f} |")

    L += ["\n## Routing\n", f"Confusion (expected->got): {r['routing']['confusion']}\n"]
    L += [f"- {e['id']}: expected {e['expected']}, got {e['got']}" for e in r["routing"]["errors"]] or ["No routing errors."]

    L += ["\n## SQL tools (dynamic questions)\n", "| ID | Question | Expected | Got | OK |", "|---|---|---|---|---|"]
    L += [f"| {x['id']} | {x['question']} | {x['expected']} | {x['got']} | {'✅' if x['ok'] else '❌'} |" for x in r["dynamic"]["rows"]]

    L += ["\n## Booking scenarios\n", "| ID | Scenario | Checks | OK |", "|---|---|---|---|"]
    L += [f"| {x['id']} | {x['scenario']} | {', '.join(k for k in x['checks'])} | {'✅' if x['ok'] else '❌'} |" for x in r["booking"]["rows"]]

    L += ["\n## Guardrails\n", "| ID | Input (masked) | Reason | Checks | OK |", "|---|---|---|---|---|"]
    L += [f"| {x['id']} | {x['input']} | {x['reason'] or '-'} | {', '.join(x['checks'])} | {'✅' if x['ok'] else '❌'} |" for x in r["guardrails"]["rows"]]
    L.append(f"\nPII detection recall by entity: {r['pii_detection']['recall_by_entity']}")
    L += hitl_eval.render(r.get("hitl") or {})

    if rb and rb["routing"]["errors"]:
        L += ["\n## Robustness: routing errors\n"]
        L += [f"- {e['id']}: expected {e['expected']}, got {e['got']}" for e in rb["routing"]["errors"]]

    runs = {p: e for p, e in r.get("e2e", {}).items() if "skipped" not in e}
    if runs:
        L += _comparison(runs, r["config"].get("judge"))
    for p, e in runs.items():
        L += [f"\n## End-to-end: {p} ({e['model']})\n", "| Node | n | mean | p50 | p95 | max (ms) |", "|---|---|---|---|---|---|"]
        for node, t in e["latency_ms"].items():
            L.append(f"| {node} | {t['n']} | {t['mean']} | {t['p50']} | {t['p95']} | {t['max']} |")
        L += ["\n| ID | Type | Rules | Judge | Faithful | Latency (ms) | Answer |", "|---|---|---|---|---|---|---|"]
        for x in e["rows"]:
            ok = "–" if x["ok"] is None else ("✅" if x["ok"] else "❌ " + ", ".join(x["failed"]))
            j = x.get("judge") or {}
            verdict = j.get("verdict") or ("error" if j.get("error") else "–")
            faithful = "–" if j.get("faithful") is None else ("yes" if j["faithful"] else "**no**")
            note = f" _(judge: {j['reason']})_" if j.get("reason") and j.get("verdict") != "correct" else ""
            answer = x["answer"][:220].replace("|", "/").replace(chr(10), " ")
            L.append(f"| {x['id']} | {x['category']} | {ok} | {verdict} | {faithful} | {x['latency_ms']:.0f} | {answer}{note} |")
    return "\n".join(L) + "\n"


def _rate_str(rate: dict | None) -> str:
    if not rate:
        return "n/a"
    lo, hi = rate["ci95"]
    return f"{_pct(rate['rate'])} ({round(rate['rate'] * rate['n'])}/{rate['n']}, CI {lo * 100:.0f}-{hi * 100:.0f}%)"


def _comparison(runs: dict, judge: str | None) -> list[str]:
    names = list(runs)
    head = "| Metric | " + " | ".join(f"{p} ({runs[p]['model']})" for p in names) + " |"
    L = ["\n## Model comparison\n",
         "Same questions, same retrieved context and facts, same prompt, temperature 0, one warm-up call per model "
         "before timing" + (f", one shared judge (**{judge}**)." if judge else "; no LLM judge (run with --judge)."),
         "", head, "|---|" + "---|" * len(names)]

    def row(label, fn):
        L.append(f"| {label} | " + " | ".join(fn(runs[p]) for p in names) + " |")

    row("Rule-based accuracy, core (95% CI)", lambda e: _rate_str(e["core"]["rule_based"]))
    row("· static", lambda e: _rate_str(e["core"]["by_intent"]["static"]))
    row("· dynamic", lambda e: _rate_str(e["core"]["by_intent"]["dynamic"]))
    if all(e["core"].get("judge") for e in runs.values()):
        row("Judge: correct (95% CI)", lambda e: _rate_str(e["core"]["judge"]["correct"]))
        row("Judge: partial / incorrect", lambda e: f"{e['core']['judge']['partial']} / {e['core']['judge']['incorrect']}")
        row("Judge: mean score (0-1)", lambda e: f"{e['core']['judge']['mean_score']:.2f}")
        row("Faithful to context and facts", lambda e: _rate_str(e["core"]["judge"]["faithful"]))
    if all(e.get("robustness") for e in runs.values()):
        row("Robustness set: rule-based accuracy", lambda e: _rate_str(e["robustness"]["rule_based"]))
        if all(e["robustness"].get("judge") for e in runs.values()):
            row("Robustness set: judge correct", lambda e: _rate_str(e["robustness"]["judge"]["correct"]))
    row("Wrong totals fixed by the price check", lambda e: str(e["core"]["price_check_corrections"]))
    row("LLM errors (fallback answer used)", lambda e: str(e["core"]["llm_errors"]))
    row("Latency p50 / p95", lambda e: f"{e['latency_ms']['total']['p50']:.0f} / {e['latency_ms']['total']['p95']:.0f} ms")
    if judge and any(judge.split(":", 1)[-1] == e["model"] for e in runs.values()):
        L.append("\n> Note: the judge is the same model as one of the compared models; models tend to rate their own "
                 "answers higher. Prefer a different, stronger judge for a fair comparison.")
    return L


# ---------------------------------------------------------------------- main
def make_judge(spec: str, settings: Settings):
    """'openai:gpt-4.1' -> (chat model, label). The same judge grades every provider. Use a different (ideally
    stronger) model than the ones being compared: models tend to rate their own answers higher."""
    provider, _, model = spec.partition(":")
    field = {"openai": "openai_model", "gemini": "gemini_model", "ollama": "ollama_model"}.get(provider)
    if field is None:
        raise SystemExit(f"Unknown judge provider in {spec!r}; use openai:<model>, gemini:<model> or ollama:<model>")
    js = settings.model_copy(update={field: model} if model else {})
    return get_chat_model(provider, js), f"{provider}:{model_name(provider, js)}"


def run(args: argparse.Namespace) -> dict:
    base = get_settings()
    overrides = {"vector_backend": args.backend or base.vector_backend,
                 "embeddings_provider": args.embeddings or base.embeddings_provider,
                 "weaviate_collection": "ParkingDocsEval"}
    settings = base.model_copy(update=overrides)
    qa = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    items = qa["items"]

    tmp = Path(tempfile.mkdtemp(prefix="parkwise-eval-"))
    db = tmp / "parking.db"
    if args.db and Path(args.db).exists():
        shutil.copy(args.db, db)
        migrations.migrate(db)
    else:
        seed.build(db, DEFAULT_NOW, verbose=False)
    repo = ParkingRepository(db)
    clock_str = repo.rules().get("data_generated_at")
    repo.clock = Clock(datetime.fromisoformat(clock_str) if clock_str else DEFAULT_NOW)

    pii = get_pii_detector()
    guard = Guardrails(pii)
    kb = KnowledgeBase(settings, get_embeddings(settings), pii)
    kb.ingest()

    def make_graph(llm=None):
        return ParkingAgent(llm=llm, retriever=kb.search, repo=repo, guardrails=guard,
                            public_base_url=settings.public_base_url, k=settings.retrieval_k).build()
    make_graph.repo = repo

    by = defaultdict(list)  # core set only; robustness items are reported separately
    for it in items:
        if it.get("set") != "robustness":
            by[it["intent"]].append(it)
    robust = [it for it in items if it.get("set") == "robustness"]
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": {"backend": settings.vector_backend, "embeddings": settings.embeddings_provider,
                   "hybrid_alpha": settings.hybrid_alpha if settings.vector_backend == "weaviate" else None,
                   "dataset_version": qa.get("version"), "n_items": len(items), "n_robustness": len(robust),
                   "clock": str(repo.clock.now()), "judge": None},
        "retrieval": eval_retrieval(kb, by["static"]),
        "routing": eval_routing([it for it in items if it.get("set") != "robustness"], guard),
        "dynamic": eval_dynamic(by["dynamic"], repo),
        "booking": eval_booking(by["booking"], make_graph),
        "guardrails": eval_guardrails(by["guardrail"], make_graph, pii, kb),
        "pii_detection": eval_pii_detection(pii),
        "robustness": {"routing": eval_routing(robust, guard),
                       "retrieval": eval_retrieval(kb, [it for it in robust if it.get("relevant_sections")])},
        "e2e": {},
    }
    hitl_path = Path(getattr(args, "hitl_dataset", None) or "eval/hitl_dataset.json")
    if hitl_path.exists():
        report["hitl"] = {"flow": hitl_eval.eval_flow(repo, guard, tmp),
                          "replies_rules": hitl_eval.eval_replies(hitl_path, repo, guard, tmp), "replies_llm": {}}
    judge = None
    if args.providers and getattr(args, "judge", None):
        judge, report["config"]["judge"] = make_judge(args.judge, settings)
    e2e_items = by["static"] + by["dynamic"] + robust
    for provider in args.providers or []:
        log.info("End-to-end evaluation with %s ...", provider)
        try:
            llm = get_chat_model(provider, settings)
            llm.invoke("Reply with OK.")  # connection check; also warms the model up, so latency is comparable
        except Exception as exc:
            report["e2e"][provider] = {"skipped": f"{type(exc).__name__}: {str(exc)[:200]}"}
            continue
        report["e2e"][provider] = eval_e2e(llm, provider, model_name(provider, settings), e2e_items, make_graph,
                                           repo, judge=judge)
        if "hitl" in report:
            report["hitl"]["replies_llm"][provider] = hitl_eval.eval_replies(hitl_path, repo, guard, tmp, llm=llm)
    kb.close()
    shutil.rmtree(tmp, ignore_errors=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="eval/qa_dataset.json")
    parser.add_argument("--db", default=None, help="Existing database to copy (default: fresh synthetic data)")
    parser.add_argument("--backend", choices=["weaviate", "memory"], default=None)
    parser.add_argument("--embeddings", choices=["ollama", "hashing"], default=None)
    parser.add_argument("--providers", nargs="*", choices=["ollama", "gemini", "openai"], default=[])
    parser.add_argument("--judge", default=None,
                        help="LLM judge for end-to-end answers, e.g. openai:gpt-4.1 (needs a reference answer per item)")
    parser.add_argument("--hitl-dataset", default="eval/hitl_dataset.json")
    parser.add_argument("--out", default="reports/eval")
    parser.add_argument("--min-recall-at-5", type=float, default=None, help="Fail (exit 1) below this Recall@5")
    args = parser.parse_args()
    logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "parkwise.graph.agent", "parkwise.knowledge.store"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    report = run(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "report.md").write_text(render_report(report), encoding="utf-8")
    s = report["retrieval"]["summary"]
    print(f"Recall@5={s['recall@5']:.3f} Hit@3={s['hit@3']:.3f} MRR={s['mrr']:.3f} | routing={report['routing']['accuracy']:.3f} "
          f"| sql={report['dynamic']['accuracy']:.3f} | booking={report['booking']['pass_rate']:.3f} "
          f"| guardrails={report['guardrails']['pass_rate']:.3f} | pii_recall={report['pii_detection']['overall_recall']:.3f}")
    if report.get("hitl"):
        h = report["hitl"]
        print(f"hitl flow={h['flow']['pass_rate']:.3f} | admin replies by rules: coverage="
              f"{h['replies_rules']['rule_coverage']:.3f} precision={h['replies_rules']['rule_precision']}")
    print(f"Report written to {out / 'report.md'}")
    if args.min_recall_at_5 is not None and s["recall@5"] < args.min_recall_at_5:
        raise SystemExit(f"Recall@5 {s['recall@5']:.3f} is below the threshold {args.min_recall_at_5}")


if __name__ == "__main__":
    main()
