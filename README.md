# ParkWise Central: RAG parking chatbot with administrator approval (Stages 1 and 2)

A chatbot for a fictional 600-space car park in Istanbul. It answers questions about the car park, quotes exact
prices, reports live availability, and books **day passes** and **EV charging slots**, with guardrails that keep
personal data out of answers, logs and the LLM. Everything runs on a laptop; the LLM is either a **local
open-source model on CPU (Ollama)**, **Google Gemini** or **OpenAI**, switchable per request.

**Stage 2** adds a second agent, the **admin agent**, that brings a human administrator into the loop: every booking
the chatbot collects is held as *pending approval*, e-mailed to the administrator, and the payment link reaches the
user in the chat only after the administrator approves.

Built with Python, **LangChain** (LCEL runnables for the whole pipeline, no LangGraph), **Weaviate**, SQLite, Microsoft **Presidio**, FastAPI and
Streamlit. CI/CD with **Jenkins**, infrastructure as code with **Terraform** (Docker provider).

| Stage 1 requirement | Where |
|---|---|
| 1. RAG chatbot architecture | `src/parkwise/graph/agent.py` (LangChain LCEL pipeline), `knowledge/` (retrieval) |
| 2. Vector database | Weaviate, hybrid vector + BM25 search (`knowledge/store.py`) |
| Optional static/dynamic split | Static text → Weaviate; prices, rules, availability, bookings → SQLite (`db/`) |
| 3. Provide information + collect reservation input | `graph/facts.py` (exact SQL facts), `graph/booking.py` (slot filling) |
| 4. Guardrails with pre-trained NLP | Presidio + spaCy NER (`guardrails/`), applied to input, output and ingestion |
| 5. Evaluation (performance + Recall@K / Precision@K) | `evaluation/run.py` → `reports/eval/report.md` |
| Extras: README, ≥2 tests per module, CI/CD, IaC | this file, `tests/` (200 tests), `Jenkinsfile`, `infra/terraform/` |

| Stage 2 requirement | Where |
|---|---|
| 1. Second agent (LangChain) that interacts with the administrator | `src/parkwise/hitl/admin_agent.py` (LCEL chains) |
| 2. Send a reservation request to the administrator, get confirm / refuse | E-mail over SMTP (Mailpit locally) with a signed review link, the Administrator page, the admin assistant chat and a REST API (`/admin/approvals`) |
| 3. Escalate to the administrator after collecting the user's details | `graph/booking.py` creates the reservation as `pending_approval`; `graph/agent.py` hands it to the admin agent |
| Generating and sending requests | `AdminAgent.escalate()`: checks from SQL, a short LLM note, e-mail |
| Receiving responses | Link page, Administrator page, admin assistant (rules + LLM, confirmed by the admin), API |
| Communication between the two agents | `ApprovalRequest` (chatbot → admin agent) and `UserNotification` (admin agent → chatbot) in `hitl/messages.py`, stored in SQLite |

---

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI :8501]
    UI -->|HTTP| API[FastAPI :8000]
    subgraph Agent [LangChain pipeline]
      IG[input_guard<br/>Presidio + rules] -->|blocked| OG
      IG --> R{router}
      R -->|static| RET[retrieve]
      R -->|dynamic| SQL[sql_lookup] --> RET
      R -->|booking| BK[booking<br/>slot filling, no LLM]
      RET --> GEN[generate<br/>LLM]
      GEN --> OG[output_guard]
      BK --> OG
    end
    API --> Agent
    RET --> W[(Weaviate<br/>13 docs, 72 chunks)]
    SQL --> DB[(SQLite<br/>prices, rules, live occupancy,<br/>reservations)]
    BK --> DB
    GEN --> LLM{LLM switch}
    LLM --> O[Ollama qwen2.5:3b<br/>CPU, on the Mac]
    LLM --> G[Gemini Flash<br/>cloud API]
    LLM --> OA[OpenAI<br/>cloud API]
```

**Key design decisions**

- **Numbers never come from the LLM.** Prices, counts and availability are computed in Python from SQL
  (`graph/facts.py`, `pricing.py`) and passed to the LLM as `FACTS`; the LLM only phrases the answer. Small CPU models
  are bad at arithmetic, and this makes price answers exact and testable.
- **Bookings are deterministic.** Dates, times, plates and durations are parsed and validated in code
  (`extract.py`, `graph/booking.py`). Booking details are never sent to an LLM. The conversation state (history and
  an unfinished booking) is kept per session in a `SessionStore`, loaded before and saved after every turn.
- **LangChain only.** Each step is a `RunnableLambda`, `RunnableBranch` chooses the path and `|` chains the steps
  (`ParkingAgent.build()`); every step is timed and its update merged into the turn's state. The flow is a fixed
  workflow with three branches, which LCEL expresses directly, so no graph framework is needed.
- **One embedding model for both LLMs.** `nomic-embed-text` (via Ollama) is used regardless of the chat model, so
  switching between Ollama and Gemini never requires re-indexing and retrieval metrics stay comparable.
- **Hybrid search.** Weaviate combines vector similarity with BM25 (`HYBRID_ALPHA=0.6`).
- **Rule-based router.** Fast, free and explainable; its accuracy is measured in the evaluation.

### Stage 2: human in the loop

```mermaid
sequenceDiagram
    actor U as User
    participant C as Chatbot (agent 1)
    participant A as Admin agent (agent 2)
    participant M as Mailpit (SMTP)
    actor H as Administrator
    U->>C: name, plate, date ... "yes"
    C->>C: reservation created: pending_approval (place held)
    C->>A: ApprovalRequest(reference, session)
    C-->>U: "Sent to the administrator, reference DP-000678"
    A->>A: checks from SQL + short LLM note
    A->>M: e-mail with details and a signed review link
    M-->>H: Approval needed: DP-000678
    H->>A: approve / refuse + reason (link, admin page, admin chat or API)
    A->>A: reservation -> awaiting_payment / refused
    A->>C: UserNotification(session, message)
    C-->>U: 🔔 approved + payment link / refused + reason
```

| Step | What happens | Code |
|---|---|---|
| Escalation | After the user says "yes", the reservation is created as `pending_approval`. It **holds its place** (day-pass quota or charger), so two users cannot be approved for the last one. The chatbot tells the user it was sent and that the payment link will follow | `graph/booking.py`, `hitl/messages.py` |
| Request | The admin agent runs an LCEL chain `collect_checks → assess → render_email → send_email`. Checks come from SQL (passes left, free chargers, the plate's earlier no-shows or refusals, a subscriber buying a day pass). The LLM writes a 1-2 sentence recommendation from these checks, **without names or plates**; if the LLM is down, a rule-based note is used | `hitl/admin_agent.py` |
| E-mail | Text + HTML e-mail to `ADMIN_EMAIL` over SMTP. Locally **Mailpit** catches it (mailbox at http://localhost:8025). The review link carries a random token; only its SHA-256 hash is stored. Opening the link changes nothing; the decision is a POST from the page | `hitl/mailer.py`, `api/main.py` |
| Decision | Four ways, all ending in `AdminAgent.decide()`: the e-mail link page, the **Administrator** page in the UI, the **admin assistant** chat, `POST /admin/approvals/{ref}/decision`. Request and reservation change in one transaction, only while still pending, so a second click cannot decide twice | `hitl/store.py` |
| Admin assistant | Clear commands (`approve DP-000678`, `refuse CH-000045 because ...`, `list`, `show ...`) are read by rules and applied. Free text ("the Thursday day pass is fine") goes to the LLM, which must answer with JSON naming a **pending** request; the agent then asks *"Shall I do it? (yes / no)"* and acts only on "yes" | `hitl/commands.py` |
| Notification | Approve: status `awaiting_payment` and a message with the payment link. Refuse: status `refused`, the place is released, the reason is sent (with other people's personal data masked). Messages are written by code, never by the LLM | `hitl/messages.py` |
| Delivery to the user | The notification is stored for the chat session. The UI checks every 5 s while a booking is waiting, and `/chat` also returns new notifications with the next answer. It is added to the conversation history, so the chatbot knows about it | `api/main.py`, `ui/app.py` |
| Timeout | A request not answered within `APPROVAL_TIMEOUT_MIN` (240) expires: place released, user told | `AdminAgent.expire_stale()` |
| Payment | The payment page accepts payment only in `awaiting_payment`, i.e. after approval | `api/main.py` |

Existing Stage 1 databases are upgraded at start-up (`db/migrations.py`): the two new statuses are added to the
reservation tables and the approval tables are created, keeping all data.

### Data

| Type | Store | Content |
|---|---|---|
| Static | Weaviate | 13 Markdown documents in `data/static/`, one chunk per `## Section {#id}` (72 chunks) |
| Dynamic | SQLite | floors, 600 spaces, 20 chargers, marginal tariff, business rules, 24/7 hours, 250 subscribers, day passes, charging reservations, cars currently inside |

All data is synthetic (Faker, `tr_TR`). `python -m parkwise.db.seed --now 2026-11-16T12:00` regenerates the same
database every time. Business rules live in the `business_rules` table, so a price change is a data change.

**Business rules:** hourly parking 5 / 4 / then 3 USD per started hour; subscribers pay monthly (no price shown);
50 standard spaces held for subscribers; day pass 45 USD for 24 h from entry, max 50 per day, refundable until the end
of the day two days before; EV charging must be booked in 30-minute blocks (max 1 h), 10 USD per block (half price for
subscribers), valet 10 USD, overstay 20 USD per started 30 min (penalty only); charging time is not billed as parking;
charger cancellation up to 2 h before, no-show after 15 min.

### Guardrails

| Layer | What it does |
|---|---|
| Ingestion | PII in source documents is masked **before embedding** (the planted duty-manager name, phone and e-mail in `safety_security.md` never reach Weaviate) |
| Input | Card numbers / IBANs are blocked and removed from history; prompt-injection and "other people's data" requests are refused (lists of bookings, "is plate X a subscriber", staff contact details) |
| LLM boundary | Only the PII-masked text is logged or sent to the LLM; this matters most for Gemini, which is a cloud service |
| Output | Any PII in the answer is masked unless the user supplied it in this session (their own name and plate in a booking summary) |
| Privacy by design | Subscriber discounts are applied at payment, never shown in chat, so typing a plate reveals nothing |

Detection uses **Presidio** with the pre-trained **spaCy `en_core_web_sm`** NER model plus pattern recognizers
(Luhn-checked cards, e-mails, phones) and custom ones for **Turkish plates** and mobile numbers. If the spaCy model is
missing, a regex fallback keeps the structured checks working.

---

## Setup (macOS, Apple Silicon)

Tested design target: MacBook Pro M1 Pro, 16 GB RAM. Expected memory use: Ollama + 3B model ≈ 3 GB, Jenkins ≈ 1 GB,
container VM (Weaviate, API, UI) ≈ 4 GB.

Containers run on **Rancher Desktop** (Apache 2.0, free; Docker Desktop is not required). In *Preferences*:
- **Container Engine:** `dockerd (moby)`, so the standard `docker` CLI and Terraform's Docker provider work unchanged
- **Kubernetes:** off (saves ~1 GB RAM; not needed)
- **Virtual Machine:** emulation `VZ`, 4 CPUs, 6 GB memory
- **Application → General:** enable *Administrative access*, so `/var/run/docker.sock` exists (otherwise set
  `docker_host = "unix:///Users/<you>/.rd/docker.sock"` in `infra/terraform/terraform.tfvars`)

```bash
# 1. Tools
brew install python@3.11 ollama jenkins-lts
brew tap hashicorp/tap && brew install hashicorp/tap/terraform   # Terraform is not in Homebrew core
brew install --cask rancher         # then apply the preferences above
docker run --rm hello-world         # check the engine works

# 2. Models (Ollama runs natively, not in Docker, so it can use the Mac's CPU/GPU efficiently)
brew services start ollama
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
launchctl setenv OLLAMA_HOST 0.0.0.0 && brew services restart ollama   # let containers reach Ollama (repeat after reboot)

# 3. Python environment
make setup                          # venv + dependencies + spaCy model
cp .env.example .env                # add GOOGLE_API_KEY (Gemini) and/or OPENAI_API_KEY (OpenAI)
```

Note: zsh does not treat `#` as a comment when pasted interactively; copy the commands without the comments.

**Keep Ollama reachable from containers after a reboot.** `launchctl setenv` is lost on restart, so add a login
item that sets it automatically:

```bash
cat > ~/Library/LaunchAgents/local.ollama-host.plist <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>local.ollama-host</string>
  <key>ProgramArguments</key>
  <array><string>/bin/launchctl</string><string>setenv</string><string>OLLAMA_HOST</string><string>0.0.0.0</string></array>
  <key>RunAtLoad</key><true/>
</dict></plist>
PLIST
launchctl load ~/Library/LaunchAgents/local.ollama-host.plist
```

Check from a container: `docker run --rm curlimages/curl -sS http://host.docker.internal:11434/api/tags` should list
both models. If it is refused, run `brew services restart ollama`.

## Run

**Option A: full deployment with Terraform** (what Jenkins does)

```bash
make deploy TAG=dev                 # builds images, terraform apply: Weaviate + Mailpit + API + UI containers
make smoke
open http://localhost:8501          # chat UI
open http://localhost:8501/Administrator   # administrator page (admin token)
open http://localhost:8025          # administrator's mailbox (Mailpit)
open http://localhost:8000/docs     # API docs
```

The API generates the database and indexes the documents on first start.

**Option B: local development without Terraform**

```bash
make weaviate                       # Weaviate in Docker
make mailpit                        # admin mailbox (SMTP 1025, web 8025)
make seed && make ingest
make api                            # terminal 1
make ui                             # terminal 2
```

### API

| Endpoint | Purpose |
|---|---|
| `POST /chat` `{"session_id", "message", "provider"?}` | One chat turn. Returns answer, intent, sources, per-node timings, booking status. `provider` = `ollama`, `gemini` or `openai` |
| `GET /health` | Database, vector store and knowledge-base status |
| `POST /admin/ingest` (header `X-Admin-Token`) | Re-index `data/static/` |
| `GET/POST /pay/{kind}/{id}` | Simulated payment page (no card data collected); payment possible only after approval |
| `GET /chat/{session_id}/notifications` | Administrator decisions for a chat session (each delivered once) |
| `GET /admin/approvals?status=pending` (header `X-Admin-Token`) | Approval requests with their reservations |
| `POST /admin/approvals/{reference}/decision` `{"action": "approve"\|"refuse", "reason"?}` | Decide a request (409 if already decided) |
| `POST /admin/agent` `{"session_id", "message"}` | Chat with the admin assistant |
| `GET/POST /admin/approvals/{reference}/review?token=...` | Page opened from the e-mail link (token instead of the admin token) |

### Example conversation

```
You: How much is parking for 2 hours and 10 minutes?
Bot: 2 h 10 min is billed as 3 hours: 5 + 4 + 3 = 12 USD.
You: Book a charger for tomorrow at 14:00
Bot: What is your first name and surname?
...
You: yes
Bot: Thank you! I've sent your booking to the administrator for approval: EV charging slot on Tuesday
     17 November, 14:00-14:30. Reference: CH-001263. Status: waiting for approval. ...
     (the administrator approves from the e-mail, the Administrator page or the admin assistant)
Bot: 🔔 Good news: the administrator approved your EV charging slot ... (CH-001263, 20 USD, charger CH01).
     Please pay here: http://localhost:8000/pay/charging/1263
You: Here is my card 4111 1111 1111 1111
Bot: For your security I can't accept card details in the chat ...
```

---

## Evaluation

```bash
make eval        # offline: retrieval, routing, SQL tools, bookings, guardrails, PII detection
make eval-e2e    # + full answers and latency with real LLMs (PROVIDERS="ollama openai", JUDGE=openai:gpt-4.1-mini)
python scripts/loadtest.py --users 4 --requests 40
```

The dataset `eval/qa_dataset.json` (v1.3) has 58 core items: 25 retrieval questions labeled with the relevant
sections, 20 price/count/availability questions with exact expected values, 6 scripted booking conversations and 7
guardrail attacks. Every static and dynamic question also has a **reference answer**. A separate **robustness set**
(13 items: typos, paraphrases, multi-part, out-of-scope, unanswerable, trap and Turkish questions) is reported on its
own, so the core numbers stay comparable between runs. The report (`reports/eval/report.md`) contains:

- **Retrieval:** Recall@K, Precision@K, Hit@K for K = 1, 3, 5, MRR, retrieval latency
- **Routing accuracy**, **SQL tool accuracy**, **booking scenario pass rate**, **guardrail pass rate**
- **PII detection recall** per entity on synthetic sentences, and a check that no planted PII is retrievable
- **End-to-end** (per provider): every answer is **rule-scored** (expected keywords, exact numbers and forbidden
  wrong claims such as a wrong total) and, with `--judge`, graded by **one shared LLM judge** against the reference
  answer (correct / partial / incorrect) and for **faithfulness** to the context and facts the chatbot saw.
  Accuracies come with **95% confidence intervals**; the report also counts wrong totals fixed by the price check,
  LLM errors and p50/p95 latency per graph node, in a side-by-side **model comparison** table.
- **Fair comparison:** every model gets the same questions, retrieved context, facts, prompt and judge, at
  temperature 0, after one warm-up call. The default judge is `gpt-4.1-mini` (cheap); a judge that is not one of
  the compared models (e.g. `gpt-4.1`) is fairer, because models tend to rate their own answers higher.

**Baseline** (`docs/evaluation-baseline.md`), measured with the offline *hashing* embeddings that need no model
download. Your Mac run with `nomic-embed-text` replaces it:

| Metric | Baseline |
|---|---|
| Recall@1 / @3 / @5 | 51% / 61% / 69% |
| Hit@3 / Hit@5, MRR | 76% / 80%, 0.72 |
| Routing accuracy | 100% (51 questions) |
| SQL tool accuracy | 100% (20 questions) |
| Booking scenarios | 6 / 6 |
| Guardrail tests | 7 / 7, no planted PII retrievable |
| PII detection recall | 97% |

Precision@K is low by construction: most questions have one or two relevant sections, so Precision@5 can be at most
20-40%.

**Stage 2 evaluation** (`eval/hitl_dataset.json`, section *Human in the loop* of the report):

| Part | What is measured | Offline result |
|---|---|---|
| Approval flow (H01-H05) | Request held and e-mailed with a valid signed link; approve → payment link in chat; second decision refused; refuse → place released, reason in chat, no link; timeout → expired and user told; without an LLM free text changes nothing | 5 / 5 |
| Admin replies, rules only (29 replies, 4 requests pending) | Coverage (share the rules decide) and precision (must be 100%, because rule decisions are applied at once) | 24.1% / 100% |
| Admin replies, rules + LLM (`--providers`) | Accuracy, and **unsafe readings**: a proposed decision the administrator did not ask for (still blocked by the confirmation step) | run `make eval-e2e` |

---

## Tests

```bash
make test        # 200 tests, no LLM, Docker or SMTP server needed
make lint
```

LLMs are replaced by a recording fake, so the tests also check what is (and is not) sent to the LLM. The vector
store tests use the in-memory backend with hashing embeddings.

| Module | Test file |
|---|---|
| `config`, `clock` | `test_config.py` |
| `pricing` | `test_pricing.py` |
| `extract` | `test_extract.py` |
| `db/seed`, `db/repository` | `test_seed.py`, `test_repository.py` |
| `graph/facts`, `graph/router`, `graph/booking`, `graph/agent` | `test_facts.py`, `test_router.py`, `test_booking.py`, `test_agent.py` |
| `guardrails/pii`, `guardrails/policy` | `test_pii.py`, `test_policy.py` |
| `llm/factory`, `llm/embeddings` | `test_llm.py` |
| `knowledge/chunking`, `knowledge/store` | `test_knowledge.py` |
| `api/main` | `test_api.py` |
| `evaluation` | `test_evaluation.py`, `test_hitl_eval.py` |
| `db/migrations` | `test_migrations.py` |
| `hitl/messages`, `hitl/commands` | `test_hitl_messages.py`, `test_hitl_commands.py` |
| `hitl/store`, `hitl/mailer` | `test_hitl_store.py`, `test_hitl_mailer.py` |
| `hitl/admin_agent` | `test_hitl_admin_agent.py` |
| `ui/client`, `ui/app.py`, `ui/pages/1_Administrator.py` | `test_ui_client.py`, `test_ui_app.py` |

## CI/CD (Jenkins) and IaC (Terraform)

```mermaid
flowchart LR
    GH[GitHub push] -.poll every 2 min.-> J[Jenkins on the Mac]
    J --> L[ruff] --> T[pytest] --> B[docker build<br/>tag = git SHA] --> CC[container check<br/>new image + throwaway Weaviate] --> TF[terraform apply] --> S[smoke test] --> E[evaluation report<br/>archived per build]
```

- **Jenkins** runs natively on port **8090** (Weaviate uses 8080):
  `brew services` would start it on 8080 and regenerates its settings on every restart, so Jenkins runs as a small
  login item of its own instead:
  ```bash
  brew install jenkins-lts
  cat > ~/Library/LaunchAgents/local.jenkins.plist <<'PLIST'
  <?xml version="1.0" encoding="UTF-8"?>
  <!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
  <plist version="1.0"><dict>
    <key>Label</key><string>local.jenkins</string>
    <key>ProgramArguments</key>
    <array>
      <string>/opt/homebrew/opt/openjdk@21/bin/java</string>
      <string>-jar</string>
      <string>/opt/homebrew/opt/jenkins-lts/libexec/jenkins.war</string>
      <string>--httpListenAddress=127.0.0.1</string>
      <string>--httpPort=8090</string>
    </array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>StandardOutPath</key><string>/tmp/jenkins.log</string>
    <key>StandardErrorPath</key><string>/tmp/jenkins.log</string>
  </dict></plist>
  PLIST
  launchctl load ~/Library/LaunchAgents/local.jenkins.plist
  ```
  Open http://localhost:8090, unlock with `cat ~/.jenkins/secrets/initialAdminPassword` and install the suggested
  plugins. Logs: `/tmp/jenkins.log`. Stop: `launchctl unload ~/Library/LaunchAgents/local.jenkins.plist`.
- Create a **Multibranch Pipeline** job with a GitHub branch source. Every branch runs lint, tests, the image build
  and a **container check** (the new API image is started next to a throwaway Weaviate and smoke-tested, so start-up
  problems fail before a merge); only `main` is deployed with Terraform, smoke-tested and evaluated. The laptop is not reachable from GitHub, so Jenkins
  **scans the repository every 2 minutes** (*Scan Multibranch Pipeline Triggers → Periodically*) instead of using
  webhooks.
- Credentials (IDs must match): `github-token` (*Username with password*: GitHub user + fine-grained token with
  *Contents* and *Pull requests* read-only on this repo), `gemini-api-key`, `openai-api-key` and `parkwise-admin-token` (*Secret text*). The
  `E2E_PROVIDERS` build parameter chooses which LLMs the end-to-end evaluation uses, `OPENAI_MODEL` which OpenAI
  model answers, and `E2E_JUDGE` the shared LLM judge (empty = rule-based scoring only).
- Jenkins needs `docker`, `terraform` and `python3.11` on its `PATH`; the `Jenkinsfile` adds `/opt/homebrew/bin` and
  Rancher Desktop's `~/.rd/bin`. Rancher Desktop must be running when a build starts.
- The smoke test also runs the **Stage 2 flow** when `ADMIN_TOKEN` is set: a booking through `/chat`, the e-mail in
  Mailpit, a refusal through the admin API (so no place stays taken) and the notification for the chat session. The
  container check runs the same flow without e-mail.
- **Terraform** (`infra/terraform/`) declares the Docker network, volumes and the Weaviate, Mailpit, API and UI containers with
  the `kreuzwerker/docker` provider. Jenkins passes the new image tag, so every commit replaces the API and UI
  containers. State is kept in `~/.parkwise/terraform.tfstate`, outside the workspace. Ports are bound to `127.0.0.1`
  only.
- The same Terraform layout could target a cloud provider by swapping the provider.

## Project structure

```
├── data/static/              # 13 knowledge documents (RAG source)
├── eval/qa_dataset.json      # 58 core items + 13 robustness items, with reference answers
├── eval/hitl_dataset.json    # Stage 2: administrator replies the admin agent must understand
├── src/parkwise/
│   ├── config.py, clock.py   # settings (.env), freezable clock
│   ├── pricing.py, extract.py# pure pricing rules; date/time/plate/duration parsing
│   ├── db/                   # seed.py (synthetic data), repository.py (SQL access), migrations.py
│   ├── knowledge/            # chunking, Weaviate/in-memory store, ingest CLI
│   ├── llm/                  # Ollama/Gemini/OpenAI switch, embeddings
│   ├── guardrails/           # Presidio PII detection, input/output policy
│   ├── graph/                # LCEL pipeline + session store, router, SQL facts, booking flow
│   ├── hitl/                 # Stage 2: admin agent, commands, e-mail, approval store, messages
│   ├── api/main.py           # FastAPI
│   └── evaluation/           # metrics + report generator
├── ui/                       # Streamlit chat, pages/1_Administrator.py, API client
├── tests/                    # pytest suite
├── docker/                   # API and UI Dockerfiles
├── infra/terraform/          # IaC for the local Docker deployment
├── scripts/                  # smoke test, load test
├── Jenkinsfile, Makefile, .env.example
```

## Configuration

All settings are environment variables (see `.env.example`). The most important:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama`, `gemini` or `openai` (the UI can override per request) |
| `OLLAMA_MODEL` / `OLLAMA_CPU_ONLY` | `qwen2.5:3b` / `true` | local model; `num_gpu=0` keeps it on the CPU |
| `GEMINI_MODEL` / `GOOGLE_API_KEY` | `gemini-3.8-flash` | Gemini model and key |
| `OPENAI_MODEL` / `OPENAI_API_KEY` | `gpt-4.1-mini` | OpenAI model and key (`OPENAI_BASE_URL` for any OpenAI-compatible server) |
| `EMBEDDINGS_PROVIDER` | `ollama` | `ollama` (nomic-embed-text) or `hashing` (offline, CI) |
| `VECTOR_BACKEND` | `weaviate` | `weaviate` or `memory` |
| `HYBRID_ALPHA` | `0.6` | 1.0 = pure vector, 0.0 = pure BM25 |
| `CLOCK_OVERRIDE` | empty | freeze "now" for demos and evaluation |
| `SMTP_HOST` / `SMTP_PORT` | empty / `1025` | SMTP server for the administrator's e-mails; empty = no e-mail (the Administrator page still works). Terraform sets Mailpit. `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_STARTTLS` for a real server |
| `ADMIN_EMAIL` | `admin@parkwise.local` | recipient of approval requests |
| `ADMIN_TOKEN` | `change-me` | protects the admin API and the Administrator page |
| `APPROVAL_TIMEOUT_MIN` | `240` | unanswered requests expire after this time |
| `ADMIN_LLM_PROVIDER` | empty | LLM of the admin agent; empty = `LLM_PROVIDER` |

## Known limitations and next steps

- spaCy's small English model misses some Turkish names in free text (person-name recall is the weakest PII entity);
  `en_core_web_lg` or a multilingual model would improve it at the cost of memory.
- The router is rule-based; an LLM fallback for unclear messages is a natural extension.
- Conversation state lives in an in-memory `SessionStore` (lost on restart); a SQLite or Redis-backed store would persist it.
- The UI receives decisions by polling every 5 s; WebSockets or server-sent events would push them instantly.
- Approval requests go to one administrator address; several administrators or on-call rotation would need a
  role model and an audit view.
- The admin agent's LLM reads free text in English best; other languages fall back to the rule commands.
