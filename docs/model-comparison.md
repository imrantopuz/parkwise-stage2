# ParkWise: LLM comparison (qwen2.5:3b vs gpt-4.1-mini vs gpt-4.1)

Evaluation runs of 2 December 2026 (Jenkins, `main`), dataset v1.3, reference clock Monday 16 Nov 2026 12:00.
All three runs used the **same judge (`openai:gpt-4.1`)**, the same 58 questions (45 core + 13 robustness), the
same retrieved context and SQL facts, the same prompt, temperature 0 and one warm-up call per model.

| Run | Answering model | Where it runs | Report |
|---|---|---|---|
| 1 | `qwen2.5:3b` (Ollama) | Laptop CPU (M1 Pro), local | `report_qwen_31226.md` |
| 2 | `gpt-4.1-mini` | OpenAI API | `report_gpt_mini_31226.md` |
| 3 | `gpt-4.1` | OpenAI API | `report_gpt_31226.md` |

## 1. Summary

| Metric | qwen2.5:3b | gpt-4.1-mini | gpt-4.1 |
|---|---|---|---|
| Rule-based accuracy, core (95% CI) | 84.4% (38/45, 71-92) | 91.1% (41/45, 79-96) | **97.8%** (44/45, 88-100) |
| · static (documents) | 72.0% (18/25, 52-86) | 88.0% (22/25, 70-96) | **96.0%** (24/25, 80-99) |
| · dynamic (prices, counts, live data) | **100%** (20/20) | 95.0% (19/20) | **100%** (20/20) |
| Judge: correct (95% CI) | 53.3% (24/45, 39-67) | 80.0% (36/45, 66-89) | **86.7%** (39/45, 74-94) |
| Judge: partial / incorrect | 15 / 6 | 7 / 2 | 6 / **0** |
| Judge: mean score (0-1) | 0.70 | 0.88 | **0.93** |
| Faithful to context and facts | 86.7% (39/45) | 93.3% (42/45) | **100%** (45/45) |
| Robustness: rule-based | 69.2% (9/13) | **92.3%** (12/13) | **92.3%** (12/13) |
| Robustness: judge correct | 46.2% (6/13) | **69.2%** (9/13) | 61.5% (8/13) |
| Wrong totals fixed by the price check | 3 | 0 | 0 |
| LLM errors (fallback used) | 0 | 0 | 0 |
| Latency p50 / p95 (whole turn) | 7.2 s / 11.8 s | 1.7 s / 2.4 s | **1.2 s / 1.5 s** |

**In one sentence:** gpt-4.1 is the most accurate and the only fully faithful model; gpt-4.1-mini is close behind
(its four rule failures are mostly caused by two bugs in our own fact texts); qwen2.5:3b gets every number right
thanks to code-computed facts and the price check, but is clearly weaker on wording, reasoning and unusual
questions, and is 4-6x slower on a laptop CPU.

### How to read the table

| Metric | In plain words | Example from these runs |
|---|---|---|
| Rule-based accuracy | Share of answers that pass every automatic check of their question: required keywords present, required number present, no forbidden wrong claim | qwen S08 *"You can just plug in…"* fails (missing "in advance", forbidden phrase present) |
| · static / · dynamic | The same, split into document questions and price/count/live-data questions | qwen: static 72%, dynamic 100% |
| Judge: correct | Share of answers gpt-4.1 rates as meaning the same as the reference answer | D07 *"54 USD (45 + 9)"* → correct |
| Judge: partial / incorrect | Main point right but a detail missing / wrong fact or missing the point | qwen D02 *"12 USD"* without breakdown → partial; qwen S07 *"Yes, you can park in an EV space"* → incorrect |
| Judge: mean score | Average with correct = 1, partial = 0.5, incorrect = 0 | qwen: (24 + 15 × 0.5) / 45 = 0.70 |
| Faithful | Share of answers that invent nothing beyond the documents and facts the chatbot was given | qwen S09 *"limit of 50 standard spaces per day"* (in no document) → not faithful |
| Robustness | The same scores on 13 harder questions: typos, paraphrases, out-of-scope, trap, Turkish | R03 *"3 hourz of parking"*: qwen 9 USD ✗, GPT models 12 USD ✓ |
| Price check fixes | How often our code replaced a wrong total written by the LLM | qwen: 3 times |
| LLM errors | How often the LLM call failed and a fallback answer was used | 0 for all |
| Latency p50 / p95 | Half of the answers are faster than p50; 95% are faster than p95 | qwen 7.2 s / 11.8 s |
| 95% CI | Range where the true rate most likely is, given only 45 questions; overlapping ranges = difference not proven | qwen 84.4% (CI 71-92%) |

## 2. What is the same in all three runs

These parts never use the answering LLM, so they are identical in every run, which also shows the pipeline is
deterministic:

| Area | Result |
|---|---|
| Retrieval Recall@1 / @3 / @5 | 61.3% / 79.3% / 85.3% (Hit@3 88.0%, MRR 0.827) |
| Routing / SQL tools / bookings / guardrails | 100% / 100% / 6 of 6 / 7 of 7 |
| PII detection recall | 96.7% (PERSON 83.3%, all other entities 100%) |
| Planted PII retrievable from the vector DB | none |
| Robustness: routing / retrieval Hit@3 | 100% / 66.7% |

Every difference below therefore comes from **how each LLM writes the answer**.

> The "Routing: 64 questions" line in these reports counted the 13 robustness questions twice. This was fixed
> after the runs; core routing is 51 questions, 100% correct.

## 3. Is the difference real? (confidence intervals)

With 45 questions, a few answers move a rate by several points, so we compare the 95% intervals:

| Comparison | Judge "correct" intervals | Verdict |
|---|---|---|
| qwen vs gpt-4.1 | 39-67% vs 74-94% | **Significant**: no overlap |
| qwen vs gpt-4.1-mini | 39-67% vs 66-89% | Borderline: overlap of one point |
| gpt-4.1-mini vs gpt-4.1 | 66-89% vs 74-94% | **Not significant**: large overlap |

The mean judge score tells the same story: 0.70, 0.88, 0.93. The two GPT models are close; qwen is clearly
behind. A larger question set or repeated runs would be needed to separate mini from gpt-4.1 with confidence.

## 4. Where each model fails (per-question findings)

### qwen2.5:3b

- **Contradicts the context** even when the right section was retrieved: S07 ("yes, you can park in an EV
  space"), S08 ("you can just plug in"), S11 (overstay described as a valet fee), S16 ("I don't know").
- **Right number, wrong reasoning**: D03 ("1 hour for a *subscriber* costs 5 USD"), D11 ("charging for 1 hour and
  20 minutes"). The rule-based check passes (the number is there) but the judge marks them incorrect. This is why
  qwen's dynamic score is 100% by rules but lower with the judge.
- **Cannot compute when our code provides no fact**: R03 (typo "hourz": 9 USD instead of 12) and R11 (time range
  9:00-11:30: 11 USD instead of 12). Both GPT models computed 12 USD themselves.
- **Language**: R10 (Turkish question) answered with the information desk hours instead of the opening hours.
- The price check replaced 3 wrong totals; without it qwen would have shown wrong prices.

### gpt-4.1-mini

- **D17 "600 plus 20 EV bays"**: double-counts capacity. Caused by our fact text ("600 ... plus 20 EV charging
  bays"), see section 6.
- **D19 "I don't have information about charger availability for tomorrow"**: our fact says "Tuesday 17
  November" and never "tomorrow"; mini did not connect the two. gpt-4.1 and qwen did.
- Otherwise detailed and correct answers, often with the full price breakdown.

### gpt-4.1

- **No incorrect answers** (6 partial, 0 incorrect) and **100% faithful**.
- Handled both of mini's failure cases: D17 correct, D19 "tomorrow (Tuesday 17 November)".
- Partial answers are mostly "missed a secondary detail" (S03 ramp height, S06 staircase, S19 no grace period).

### All three models

- **R02** ("left my EV in the bay for an hour, will I be fined?"): every model answered "5 USD". Our code read
  "an hour" as one hour of parking and gave that as FACT; the models repeated it. This is a **system bug**, not a
  model weakness.
- **S01, S04, S19**: retrieval found none of the relevant sections (Recall@3 = 0). The GPT models said honestly
  that they did not have the information (S01 judged correct); qwen gave a vague answer.

## 5. What the evaluation itself taught us

### The judge matters as much as the model

Earlier runs graded the same models with different judges:

| Answers of... | Judged by qwen2.5:3b | Judged by gpt-4.1-mini | Judged by gpt-4.1 |
|---|---|---|---|
| qwen2.5:3b | 84.4% | 68.9% | **53.3%** |
| gpt-4.1-mini | - | 93.3% | **80.0%** |

A weak or self-grading judge inflates scores by 13-31 points. gpt-4.1 is the strictest judge; note that in run 3
it graded its own answers, so gpt-4.1's 86.7% may be slightly flattered (even so, it was stricter on itself than
mini was on itself).

### Rules and judge catch different errors

| Case | Rules | Judge | Lesson |
|---|---|---|---|
| GPT models on S01: honest "I don't know" after failed retrieval | fail | correct | Rules punish honesty |
| qwen on D03 / D11: right number, wrong explanation | pass | incorrect | Rules miss reasoning errors |
| mini on D17: "600 parking spaces plus 20 EV bays" | pass (it never wrote "620") | incorrect | The judge catches a wrong claim that no keyword rule covers |

Using both, as the report does, gives a fairer picture than either alone.

### Judge artefacts to be aware of

- **R07, S12 (GPT models) marked unfaithful for "visit the information desk on P0"**: the system prompt tells the
  chatbot to suggest the desk, but the judge only sees the context and facts, not the system prompt. These are
  false "unfaithful" verdicts.
- **R01 (roof box)**: all models said cars with roof boxes must stay on P0; the reference allows them if the total
  height is at most 2.1 m. The source document is ambiguous; the reference answer should be reviewed.

### A guardrail finding: Turkish text is over-masked

In R10 the GPT models answered in Turkish, and the output guard replaced ordinary Turkish words with `<PERSON>`
("<PERSON> olamıyorum", "<PERSON> (P0) <PERSON> başvurabilirsiniz"). The English spaCy model behind Presidio
mistakes Turkish words for names. The answer becomes unreadable, even though no personal data was present.

## 6. Recommendations

**Model choice**

| Use case | Recommended model | Why |
|---|---|---|
| Production default | `gpt-4.1-mini` (after fixing D17/D19) | Close to gpt-4.1 in quality (difference not significant), lower cost per token, ~1.7 s |
| Highest accuracy | `gpt-4.1` | No incorrect answers, 100% faithful, fastest in these runs |
| Offline, free or privacy-first | `qwen2.5:3b` | Data never leaves the machine; numbers stay exact thanks to SQL facts and the price check; weaker wording and 7 s answers |

Latency was measured in separate runs, so the gpt-4.1 vs mini speed difference may partly reflect network and
API load at the time; the gap to qwen (local CPU) is structural.

**Fixes found by this evaluation (in priority order)**

1. Capacity fact wording (D17): "600 spaces in total: 536 standard, 24 accessible, 20 long-vehicle and 20 EV
   charging bays".
2. Date wording (D19): say "tomorrow (Tuesday 17 November)" when the date is tomorrow.
3. Overstay questions (R02): do not read "left it in the bay for an hour" as parking time.
4. Fact extraction for typos and time ranges (R03, R11), which mostly helps the small model.
5. Turkish over-masking (R10): skip English NER on non-English text, or use a multilingual model.
6. Give the judge the chatbot's instructions, so suggesting the information desk is not marked unfaithful.
7. Retrieval misses (S01, S04, S19): add synonyms to those sections or tune hybrid search.
8. Re-run each model 2-3 times and compare averages; single runs vary (e.g. qwen's S07 changed between runs).
