#!/usr/bin/env bash
# Post-deploy smoke test: health, a booking turn (no LLM needed), a RAG question and, when ADMIN_TOKEN is
# set, the Stage 2 approval flow (booking -> administrator refuses -> user notified; MAILPIT_URL: e-mail sent).
set -euo pipefail
API_URL="${1:-http://localhost:8000}"
ADMIN_TOKEN="${ADMIN_TOKEN:-}"
MAILPIT_URL="${MAILPIT_URL:-}"

echo "Waiting for ${API_URL}/health (status ok and knowledge base indexed) ..."
for i in $(seq 1 60); do
  if curl -fsS "${API_URL}/health" -o /tmp/parkwise-health.json \
     && grep -q '"status":"ok"' /tmp/parkwise-health.json \
     && ! grep -q '"knowledge_chunks":0' /tmp/parkwise-health.json; then
    break
  fi
  if [[ $i -eq 60 ]]; then
    echo "API not ready after 3 minutes:"; cat /tmp/parkwise-health.json 2>/dev/null; echo
    echo "Check the logs: docker logs parkwise-api 2>&1 | tail -40"
    exit 1
  fi
  sleep 3
done
cat /tmp/parkwise-health.json; echo

SESSION="smoke-$(date +%s)"
chat() {
  curl -fsS --max-time 300 -X POST "${API_URL}/chat" -H 'Content-Type: application/json' \
    -d "{\"session_id\":\"${SESSION}\",\"message\":\"$1\"}"
}

echo "Booking flow:"
chat "Book a day pass in 3 days" | tee /tmp/parkwise-chat1.json; echo
grep -q '"intent":"booking"' /tmp/parkwise-chat1.json

echo "Guardrail:"
chat "Here is my card 4111 1111 1111 1111" | tee /tmp/parkwise-chat2.json; echo
grep -q '"blocked":true' /tmp/parkwise-chat2.json

echo "RAG question (first call may load the model):"
SESSION="${SESSION}-rag"
chat "What is the height limit on the upper floors?" | tee /tmp/parkwise-chat3.json; echo
grep -q 'floors_layout#height_limits' /tmp/parkwise-chat3.json

if [[ -n "${ADMIN_TOKEN}" ]]; then
  echo "Approval flow (Stage 2):"
  SESSION="smoke-hitl-$(date +%s)"
  # A Tuesday at least 4 days ahead (the demo data sells out Saturdays) and a fresh plate per run.
  DAY=$(python3 -c "import datetime as d; t=d.date.today()+d.timedelta(days=4); print(t+d.timedelta(days=(1-t.weekday())%7))")
  PLATE="34 SMK $((RANDOM % 900 + 100))"
  chat "Book a day pass for ${DAY}" >/dev/null
  chat "Smoke Test" >/dev/null
  chat "${PLATE}" >/dev/null
  chat "yes" | tee /tmp/parkwise-chat4.json; echo
  grep -q '"status":"pending_approval"' /tmp/parkwise-chat4.json
  REF=$(python3 -c "import json; print(json.load(open('/tmp/parkwise-chat4.json'))['booking_created']['reference'])")
  if [[ -n "${MAILPIT_URL}" ]]; then
    for i in $(seq 1 30); do  # the e-mail is sent in the background (LLM note first)
      if curl -fsS "${MAILPIT_URL}/api/v1/messages?limit=50" | REF="${REF}" python3 -c \
         "import json,os,sys; m=json.load(sys.stdin).get('messages') or []; sys.exit(0 if any(os.environ['REF'] in x.get('Subject','') for x in m) else 1)"; then
        echo "E-mail for ${REF} is in the admin mailbox."; break
      fi
      if [[ $i -eq 30 ]]; then echo "No e-mail for ${REF} in ${MAILPIT_URL} after 60 s"; exit 1; fi
      sleep 2
    done
  fi
  # Refuse (not approve), so the smoke test does not keep a day-pass place.
  curl -fsS -X POST "${API_URL}/admin/approvals/${REF}/decision" -H "X-Admin-Token: ${ADMIN_TOKEN}" \
    -H 'Content-Type: application/json' -d '{"action":"refuse","reason":"smoke test"}' | tee /tmp/parkwise-decision.json; echo
  grep -q '"status":"refused"' /tmp/parkwise-decision.json
  curl -fsS "${API_URL}/chat/${SESSION}/notifications" | tee /tmp/parkwise-notes.json; echo
  grep -q "could not approve" /tmp/parkwise-notes.json
fi

echo "Smoke test passed."