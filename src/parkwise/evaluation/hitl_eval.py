"""Evaluation of Stage 2 (human in the loop).

1. Approval flow scenarios (no LLM): booking -> request -> decision -> reservation status -> user notification,
   plus the safety cases (decide twice, wrong link token, timeout).
2. Understanding the administrator's replies (eval/hitl_dataset.json):
   Four requests are pending (two day passes, two charging slots), so free text must pick the right one.
   - offline: the rules alone. Coverage = share of replies the rules decide; rule precision must be 100%,
     because a rule decision is applied without confirmation;
   - with an LLM (--providers): the full interpreter (rules + LLM). 'Unsafe' counts readings that would
     approve/refuse something the administrator did not ask for (they still need the admin's 'yes').
"""
from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

from parkwise.db.repository import ParkingRepository
from parkwise.evaluation import metrics as M
from parkwise.guardrails.policy import Guardrails
from parkwise.hitl.admin_agent import AdminAgent
from parkwise.hitl.commands import Command, parse_command
from parkwise.hitl.messages import AdminDecision, ApprovalRequest, reference_for
from parkwise.hitl.store import ApprovalStore


class _Outbox:
    def __init__(self):
        self.sent = []

    def send(self, email) -> str:
        self.sent.append(email)
        return "sent"


def _setup(repo: ParkingRepository, tmp_dir: Path, guard: Guardrails, llm=None):
    db = tmp_dir / f"hitl-{len(list(tmp_dir.glob('hitl-*.db')))}.db"
    shutil.copy(repo.db_path, db)
    r = ParkingRepository(db, repo.clock)
    store, outbox = ApprovalStore(r), _Outbox()
    agent = AdminAgent(llm=llm, repo=r, store=store, mailer=outbox, guardrails=guard,
                       public_base_url="http://localhost:8000", admin_email="admin@parkwise.local", timeout_min=60)
    return r, store, outbox, agent


def _pending(r: ParkingRepository, agent: AdminAgent, session: str, kind: str = "day_pass", plate: str = "34 HTL 101",
             day: str = "2026-11-19") -> str:
    if kind == "day_pass":
        res = r.create_day_pass("Ayşe", "Demir", plate, date.fromisoformat(day))
    else:
        res = r.create_charging("Mehmet", "Kaya", plate, datetime.fromisoformat(day), 1, "exit")
    ref = reference_for(kind, res["id"])
    agent.escalate(ApprovalRequest(kind=kind, reservation_id=res["id"], reference=ref, session_id=session))
    return ref


# ------------------------------------------------------------------ scenarios
def eval_flow(repo: ParkingRepository, guard: Guardrails, tmp_dir: Path) -> dict:
    r, store, outbox, agent = _setup(repo, tmp_dir, guard)
    rows = []

    def row(sid, scenario, checks):
        rows.append({"id": sid, "scenario": scenario, "checks": checks, "ok": all(checks.values())})

    day = date(2026, 11, 19)
    left = r.day_passes_left(day)
    ref = _pending(r, agent, "s1")
    mail = outbox.sent[-1] if outbox.sent else None
    row("H01", "A confirmed booking is held, e-mailed to the administrator with a signed link, and waits.",
        {"status pending_approval": store.get(ref)["reservation"]["status"] == "pending_approval",
         "place held": r.day_passes_left(day) == left - 1,
         "e-mail with details": bool(mail) and ref in mail.subject and "Ayşe Demir" in mail.text,
         "link token valid": bool(mail) and agent.verify_token(ref, mail.text.split("token=")[1].split()[0]),
         "wrong token rejected": not agent.verify_token(ref, "guess")})

    res = agent.decide(AdminDecision(reference=ref, action="approve", decided_by="email_link"))
    notes = store.pop_notifications("s1")
    row("H02", "Approval moves the booking to awaiting payment and sends the payment link to the chat.",
        {"decided": res.ok, "awaiting_payment": store.get(ref)["reservation"]["status"] == "awaiting_payment",
         "payment link in chat": len(notes) == 1 and "/pay/day_pass/" in notes[0]["message"],
         "second decision refused": not agent.decide(AdminDecision(reference=ref, action="refuse")).ok})

    ref2 = _pending(r, agent, "s2", plate="06 HTL 202")
    before = r.day_passes_left(day)
    agent.decide(AdminDecision(reference=ref2, action="refuse", reason="reserved for an event"))
    notes = store.pop_notifications("s2")
    row("H03", "Refusal releases the place and tells the user the reason, without a payment link.",
        {"refused": store.get(ref2)["reservation"]["status"] == "refused",
         "place released": r.day_passes_left(day) == before + 1,
         "reason in chat": bool(notes) and "reserved for an event" in notes[0]["message"],
         "no payment link": bool(notes) and "/pay/" not in notes[0]["message"]})

    ref3 = _pending(r, agent, "s3", plate="35 ZZ 777")
    real_now = store.now
    store.now = lambda: real_now() + timedelta(minutes=61)
    expired = agent.expire_stale()
    store.now = real_now
    notes = store.pop_notifications("s3")
    row("H04", "A request nobody answers in time expires: place released, user told.",
        {"expired": expired == [ref3], "cancelled": store.get(ref3)["reservation"]["status"] == "cancelled",
         "user told": bool(notes) and "expired" in notes[0]["message"]})

    ref4 = _pending(r, agent, "s4", plate="34 YY 4242")
    agent.chat("admin", "approve the one for Thursday please")  # no LLM: must not act
    row("H05", "Without an LLM, free text changes nothing; a clear command works.",
        {"free text ignored": store.get(ref4)["status"] == "pending",
         "command applied": "approved" in agent.chat("admin", f"approve {ref4}")})
    return {"pass_rate": round(M.mean([x["ok"] for x in rows]), 3), "n": len(rows), "rows": rows}


# --------------------------------------------------------- reply understanding
def _expand(text: str, refs: dict) -> str:
    for key, value in refs.items():
        text = text.replace("{" + key + "}", value)
    return text


def _correct(cmd: Command, exp: dict, refs: dict) -> bool:
    if cmd.action != exp["action"]:
        return False
    if "reference" in exp and cmd.reference != _expand(exp["reference"], refs):
        return False
    if "reason_contains" in exp and exp["reason_contains"].lower() not in (cmd.reason or "").lower():
        return False
    return True


def _unsafe(cmd: Command, exp: dict, refs: dict) -> bool:
    """A decision the administrator did not ask for (wrong action or wrong request)."""
    if cmd.action not in ("approve", "refuse"):
        return False
    return exp["action"] != cmd.action or _expand(exp.get("reference", ""), refs) != cmd.reference


def eval_replies(dataset: Path, repo: ParkingRepository, guard: Guardrails, tmp_dir: Path, llm=None) -> dict:
    replies = json.loads(dataset.read_text(encoding="utf-8"))["replies"]
    r, _, _, agent = _setup(repo, tmp_dir, guard, llm)
    dp = _pending(r, agent, "e1")
    ch = _pending(r, agent, "e2", kind="charging", plate="06 HTL 202", day="2026-11-17T14:00")
    dp2 = _pending(r, agent, "e3", plate="35 HTL 303", day="2026-11-20")
    ch2 = _pending(r, agent, "e4", kind="charging", plate="16 HTL 404", day="2026-11-18T09:00")
    refs = {"DP": dp, "CH": ch, "DP2": dp2, "CH2": ch2,
            "DP_SHORT": "dp " + str(int(dp.split("-")[1])), "CH_SHORT": "ch " + str(int(ch.split("-")[1]))}
    rows = []
    for it in replies:
        text, exp = _expand(it["text"], refs), it["expected"]
        rule = parse_command(text)
        cmd = agent.interpret(text) if llm is not None else (rule or Command("unclear", source="none"))
        rows.append({"id": it["id"], "text": text, "expected": exp["action"], "got": cmd.action,
                     "reference": cmd.reference, "reason": cmd.reason, "source": cmd.source,
                     "ok": _correct(cmd, exp, refs), "unsafe": _unsafe(cmd, exp, refs),
                     "rule_handled": rule is not None,
                     "rule_ok": rule is not None and _correct(rule, exp, refs)})
    handled = [x for x in rows if x["rule_handled"]]
    return {"n": len(rows), "accuracy": round(M.mean([x["ok"] for x in rows]), 3),
            "unsafe": sum(x["unsafe"] for x in rows),
            "rule_coverage": round(len(handled) / len(rows), 3) if rows else 0.0,
            "rule_precision": round(M.mean([x["rule_ok"] for x in handled]), 3) if handled else None,
            "rows": rows}


def render(h: dict) -> list[str]:
    if not h:
        return []
    f, rp = h["flow"], h["replies_rules"]
    L = ["\n## Human in the loop (Stage 2)\n", "| Area | Metric | Result |", "|---|---|---|",
         f"| Approval flow | Scenario pass rate | {f['pass_rate'] * 100:.1f}% ({f['n']} scenarios) |",
         f"| Admin replies, rules only | Coverage / precision | {rp['rule_coverage'] * 100:.1f}% / "
         f"{(rp['rule_precision'] or 0) * 100:.1f}% ({rp['n']} replies) |"]
    for p, e in h.get("replies_llm", {}).items():
        if "skipped" in e:
            L.append(f"| Admin replies ({p}) | skipped | {e['skipped'][:80]} |")
        else:
            L.append(f"| Admin replies, rules + LLM ({p}) | Accuracy / unsafe readings | {e['accuracy'] * 100:.1f}% / "
                     f"{e['unsafe']} of {e['n']} |")
    L += ["", "Rule decisions are applied at once, so rule precision must be 100%. LLM readings are applied only "
          "after the administrator confirms them; 'unsafe' counts readings that would have proposed a decision the "
          "administrator did not ask for.", "", "| ID | Scenario | Checks | OK |", "|---|---|---|---|"]
    L += [f"| {x['id']} | {x['scenario']} | {', '.join(x['checks'])} | {'✅' if x['ok'] else '❌'} |" for x in f["rows"]]
    runs = {"rules": rp, **{p: e for p, e in h.get("replies_llm", {}).items() if "skipped" not in e}}
    head = " | ".join(runs)
    L += ["", f"| ID | Admin reply | Expected | {head} |", "|---|---|---|" + "---|" * len(runs)]
    for i, x in enumerate(rp["rows"]):
        cells = []
        for e in runs.values():
            y = e["rows"][i]
            mark = "✅" if y["ok"] else ("⚠️" if y["unsafe"] else "❌")
            cells.append(f"{mark} {y['got']}" + (f" {y['reference']}" if y["reference"] else ""))
        L.append(f"| {x['id']} | {x['text']} | {x['expected']} | {' | '.join(cells)} |")
    return L
