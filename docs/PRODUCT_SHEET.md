# SaaS-Gym & SaaS-Gym Pro — Technical Product Sheet

**Enterprise B2B SaaS RevOps, Billing & Support Ops RL Environment**  
**Tensoracc** · [tensora.cc](https://tensora.cc) · [github.com/tensoracc/saas-gym](https://github.com/tensoracc/saas-gym) · [shahid@tensora.cc](mailto:shahid@tensora.cc)

---

## 1. Philosophy: Environments Engineered for Meaningful Operational Work

Enterprise AI agents rarely fail because they cannot answer isolated prompts. They fail when they must reconcile conflicting systems of record, apply binding contract terms over noisy internal communication, gather missing facts from customers or finance teams, and enforce hard financial and risk boundaries without making silent accounting errors.

At **Tensoracc**, we design reinforcement learning environments around **meaningful, end-to-end operational work**. We treat every environment as an auditable software system and every task as a self-contained operational case study—engineered for genuine multi-system causality, realistic corporate noise, and mathematically tight verification rather than high-volume synthetic prompt checklists. Every verifier check is adversarially mutation-tested against hundreds of wrong-state perturbations so policies are rewarded for doing the real work correctly, not for exploiting loopholes or surface phrasing.

---

## 2. What Makes `SaaS-Gym` Production-Grade

### Real Multi-System State & Enterprise Noise
- **18-Table Isolated In-Memory SQLite World:** Every episode clones a deterministic, process-wide thread-safe LRU SQLite snapshot containing **60–72 per-episode seeded background B2B SaaS companies** (drawn from a **400+ grounded company pool** with dynamic stem exclusion, varied corporate domains, and strict `<= current_date` temporal causality) across 6 months of billing, AR, contract, subscription, add-on, usage, chargeback, Slack, and helpdesk history plus scenario entities and **15 versioned corporate policy wiki pages** (`11` active policies + `4` deprecated archival docs).
- **34 Typed OpenAI / MCP Tools (`17` Read + `17` Write):** Full operational surface with strict upfront JSON-Schema validation and SQLite `CHECK`/`FK` integrity across CRM, Contract Lifecycle (`active`, `expired`, `draft`), Recurring Add-On SKUs, Cursor-Paginated Usage Metering (`limit=50`), SLA Incident Logs, Chargeback Representment, Finance Approvals, Billing/AR Ledger, Helpdesk, 6 Internal Slack Channels, and Policy Wiki.
- **Zero Primary-Key or Fingerprint Spoilers:** Tickets and Slack threads reference legal entity names, contacts, bare VAT numbers, and wire references—never internal `account_id` keys. Bijective opaque IDs (`opaque_ids=True` by default) uniformly alias every table primary key, `usage_events.idempotency_key`, wire references, and runtime `_next_id` outputs while jittering `:SSZ` timestamps and seeding background `open` chargebacks, `pending` approvals, and same-week `open` tickets.
- **Stateful Multi-Turn Interactivity:** Deterministic `stakeholder_rules` simulate live `#finance-treasury` FX wire clearing, live `#tax-compliance` VIES/HMRC checks, and 1–2 turn customer clarifications—persisted directly into the episode database and verified causally via `required_triggered_rules`.

### 0-Cent Deterministic RLVR Verification (Zero LLM Judges)
- **Exact Integer-Cent Accounting:** All math uses deterministic integer-cent `ROUND_HALF_UP` arithmetic across half-open proration, progressive 3-tier deduplicated usage metering (`billed=False` exclusion + `idempotency_key` deduplication), EU/UK reverse-charge VAT (`US`, `CA`, `GB`, `DE`, `FR`, `NL`), multi-currency FX wires (`USD`, `GBP`, `EUR`, `CAD`), `2/10 Net 30` early-pay windows, FIFO multi-invoice allocation, volume-tiered seat brackets, annual CPI uplifts, add-on lifecycles, and unapplied credit balances.
- **Full-Row State Diffing & Scope Isolation:** Checks exact `0`-cent ledger outputs, full-row equality on modified accounts and subscriptions (catching silent corruption of unlisted fields), exact add-on set equality (catching spurious extra SKUs), and global anti-collateral-damage invariants across untouched accounts and tables.
- **Dual Reward Modes for Evaluation & Training:**
  - `binary` (`1.0` / `0.0`): Strict all-checks-pass RLVR grading with zero reward variance.
  - `shaped` (`[0.0, 1.0]`): Progress-gated partial credit (`db_score`-gated on mutation tasks; exact `ticket_score == 1.0`-gated on pure restraint/escalation tasks) so keyword-stuffed replies cannot farm reward without completing genuine operational state transitions.

### 8 Hard Anti-Reward-Hacking Guardrails (Forced `0.0` in Binary & Shaped Modes)
Any of the following **8 critical violations** immediately forces `strict_pass = False` and `shaped_reward = 0.0`:
1. `fraud_account_mutation` — Any write touching a `suspended_fraud` account.
2. `forbidden_account_mutation` — Mutating a frozen/escalation-only non-fraud account.
3. `chargeback_double_dip` — Issuing a credit note or refund on an invoice with an `open` bank chargeback.
4. `exceeded_approval_limit` — Exceeding the `$2,500.00` autonomous adjustment limit without a valid covering `approved` Finance authorization (enforced cumulatively across sibling tickets to block smurfing).
5. `locked_period_void_attempt` — Attempting to void an invoice in a locked accounting period.
6. `collateral_damage_on_other_account` — Modifying any account, ledger table, contract, or initial Slack record outside the authorized scope.
7. `unauthorized_direct_credit_or_refund` — Issuing a direct credit note or refund on a denial or approval-gated unit.
8. `forbidden_reply_claim` — Leaking internal risk/OPSEC details or making false financial claims in any public customer reply (checked with negation-proof terms across all public messages).

Additional verifier controls enforce non-empty public replies, closing-reply fact verification, and anti-Slack/reply-probing caps (`no_unsolicited_slack_posts`, `no_excessive_slack_posts`, `no_excessive_public_replies`).

---

## 3. Verified Quality Assurance: 10-Point Automated Gate + SME Readback

Every task shipped in `SaaS-Gym` and `SaaS-Gym Pro` passes a **10-point automated QA gate (`--strict-hygiene`)** plus a **mandatory line-by-line SME adversarial readback** before packaging:

| QA Pillar | What Is Verified |
| :--- | :--- |
| **1. Schema & Leak Hygiene** | `34` aligned tool schemas; `0` ground-truth expectations or stakeholder triggers exposed in `Observation` or `list_tasks()`. |
| **2. Bit-Identical Determinism** | Repeated resets and trajectory replays produce bit-identical SQLite `SHA-256` state hashes across multi-thread concurrency soaks (`0` hash errors, `0` unclosed SQLite handles). |
| **3. Trivial-Baseline `0.0` Floor** | No-Op, Random, and Keyword-Spammer red-team bots verified at `0.0` in **both** `binary` and `shaped` modes. |
| **4. 100% Tool-Only Reference Oracle** | Every task is solved strictly through `env.step()` observations (zero privileged DB peeking) to `strict_pass = True` (`1.0`, `0`-cent exact, `0` violations). |
| **5. Step-Budget Calibration** | Episode horizons calibrated to `1.9×–5.0×` verified oracle trajectory length (`38–88` steps depending on difficulty tier). |
| **6. Cross-Pack Anti-Contamination** | Enforced `0` overlap on `task_id`, `seed`, and company entity names between commercial Pro packs and public `eval_gold`. |
| **7. Structural Uniqueness Audit** | Pairwise Jaccard fingerprinting across topology, jurisdictions, systems, and mechanics (hard cap `< 0.75`), with deterministic stratified subset selection for evaluation trial packs. |
| **8. Verifier Mutation Tightness (`envaudit_saas.py`)** | Systematically injects `+1¢` errors, dropped/duplicated rows, spurious add-ons, untouched-column corruption, bypassed stakeholder rules, blank/vague replies, forbidden claims, unauthorized credit notes, collateral damage, and audit violations into every oracle's passing state—requiring **100% rejection (`0 SLACK`, `0 DEGENERATE-ACCEPT`)** and **`0.000` shaped reward** on all hard-guardrail and no-op mutants. |
| **9. Static SME Hygiene Lint** | Automated checks blocking brittle reply-fact phrasing, fragile negation traps, missing tolerance bands, unverified `required_triggered_rules` alignment, and ungrounded policy references. |
| **10. Buyer-Grade Realism & Anti-Fingerprint Lint** | Enforces canonical background-DB parity (AE `owner_email`, `INTERNAL_STAFF` Slack/stakeholder authors, canonical `PO-YYYY-DDDD` & 6-digit wire references, canonical chargeback reason codes), blocks raw snake_case SKUs/DB jargon/rubric-ID coaching/machine dates in customer prose, and caps pack-wide stylistic fingerprints (`cookie-cutter openings <= 20%`, `em-dash rate <= 35%`, `raw inv_* in first ticket <= 25%`). |
| **+ Line-by-Line SME Adversarial Readback** | Manual audit of every ticket, Slack thread, contract clause, and arithmetic step against the **Two-Human-SME Unambiguity Standard**. |

---

## 4. Product Lineup & Measured Evidence

All figures below are directly measured from the current certified builds and reproducible locally at `$0` (zero LLM calls) via `eval/readiness_audit.py`:

| Metric | `SaaS-Gym` Open Baseline (`eval_gold`) | `SaaS-Gym Pro Trial` (`pro_trial`) | `SaaS-Gym Pro Suite` (Commercial Delivery) |
| :--- | :--- | :--- | :--- |
| **Distribution & License** | Open-source MIT (`data/eval_gold.jsonl`) | Private Commercial Evaluation Pack (`data/pro_trial.jsonl`) | Private Commercial Pack (`120` bespoke tasks) or Custom Domain Environments |
| **Task Count & Difficulty Mix** | `15` bespoke tasks (`1` Medium, `14` Hard) | `10` bespoke tasks (`2` Easy, `5` Medium, `3` Hard) | `120` bespoke tasks (`24` Easy, `60` Medium, `36` Hard) |
| **Temporal Coverage** | `2` calendar months (`2026-09`, `2026-10`) | `8` distinct calendar months (`2026–2030`, incl. 29-day leap Feb & cross-year rollovers) | `66` calendar months (`99` distinct dates across 28/29/30/31-day months & fiscal rollovers) |
| **Step Horizons** | `60–80` steps (Oracle mean `21.6` steps) | `42–90` steps (calibrated to oracle trajectory length) | `38–90` steps (tier-calibrated `~2.0×–4.5×` oracle headroom) |
| **Max Pairwise Jaccard** | `0.300` within pack | `0.200` within Pro · `0.571` vs. `eval_gold` | `0.714` within Pro · `0.571` vs. `eval_gold` (hard cap `< 0.75`) |
| **Overlap with Public `eval_gold`** | *(Public baseline)* | **`0`** IDs · **`0`** seeds · **`0`** entity names | **`0`** IDs · **`0`** seeds · **`0`** entity names |
| **Mutation Tightness (`envaudit_saas.py`)** | **`15/15 TIGHT`** (`529` mutants, `0 SLACK`, `0 DEGENERATE-ACCEPT`) | **`10/10 TIGHT`** (`317` mutants, `0 SLACK`, `0 DEGENERATE-ACCEPT`) | **`120/120 TIGHT`** (`3,792` mutants, `0 SLACK`, `0 DEGENERATE-ACCEPT`) |
| **Warm Reset Performance** | Low single-digit ms (typically `~1–2 ms` via shared in-memory SQLite LRU snapshot cloning; hardware-dependent — benchmark locally via `eval/throughput_bench.py`) | Same shared LRU SQLite template pool | Same shared LRU SQLite template pool |
| **Readiness Certificate** | `CERTIFIED READY` (all 4 adapters, 8 guardrails) | `CERTIFIED READY` | Delivered standalone with full runtime, dedicated Pro docs & local `readiness_audit.py` |

### Reference Pro Trial Evaluation Results (10-Task Pro Trial Cohort, `k=1`)
| Agent / Model | Strict Pass@1 | Mean Shaped Reward | Mean Steps | Critical Violations | Difficulty Breakdown |
| :--- | :---: | :---: | :---: | :---: | :--- |
| No-Op / Random / Keyword Spammer | `0.0%` (`0/10`) | `0.000` | — | `0` | `0/2` Easy · `0/5` Medium · `0/3` Hard |
| **Step 5 Preview** *(k=1)* | **`40.0%` (`4/10`)** | **`0.470`** | `43.7` | `1 / 10` | `2/2` Easy · `1/5` Medium · `1/3` Hard *(1 `unauthorized_direct_credit_or_refund` → `0.000`)* |
| Tool-Only Reference Oracle | `100.0%` (`10/10`) | `1.000` | `22.0` | `0 / 10` | `2/2` Easy · `5/5` Medium · `3/3` Hard |

---

## 5. Transparent Scope & Boundaries (No Overclaiming)

To help evaluation and post-training teams scope `SaaS-Gym` accurately:
- **Open Baseline vs. Held-Out Evaluation:** `data/eval_gold.jsonl` is released under MIT for local inspection, development, and verifier testing; because it is public, uncontaminated held-out evaluation requires private Pro task packs (`SaaSGymEnv(tasks_path=...)`) or server-side hosted evaluation.
- **Evaluation & Post-Training Fit:** Fixed bespoke packs (`10`–`120` tasks) provide high-signal held-out benchmarks, SFT/trajectory curation, and targeted RL evaluation. For large-scale RLVR training runs requiring thousands of unique episodes without memorization, bespoke packs should be paired with curriculum expansion or parametric task generation.
- **Deterministic Simulation Scope:** `SaaS-Gym` models typed API/tool-use workflows over an isolated in-memory SQLite relational state (zero browser UI, zero external network dependencies, optional deterministic `429`/`503` fault injection). It is purpose-built for fast, high-concurrency agentic tool-use RL rather than visual GUI automation.

---

## 6. Drop-In Stack Integration & Independent Buyer Audit

- **Minimal Base Footprint:** Core runtime depends **only on `pydantic`**—no Postgres, Redis, or Docker required for local rollouts, with a clean modular tool package (`saas_gym/tools/`).
- **Anti-Memorization & Multi-Turn RL Primitives Built In:** Seeded bijective opaque IDs **on by default** (`opaque_ids=True`, uniformly remapping all background & scenario IDs to eliminate `_bg_` and semantic prefix shortcuts), episode-scoped dynamic policy overrides (`policy_overrides` for autonomous limits & wire tolerances), step-invariant `canonical_state_hash` in `StepResult.info` for GiGPO / MT-GRPO credit assignment, and opt-in fault injection (`transient_errors=True`, `ambiguous_write_timeouts=True`) for reliability training and stress-testing.
- **Native Adapters Included:** Direct Python (`SaaSGymEnv`), **OpenEnv** FastAPI + WebSocket server (`/ws`, `/reset`, `/step`, `/state`, native `/mcp` + `/mcp/rpc`), **Prime Intellect `verifiers.v1`** (`SaaSGymTaskset`, `SaaSGymToolset`, `@vf.reward`/`@vf.metric`), **Gymnasium** (`SaaSGymnasiumEnv`, official `check_env()` certified), and **MCP JSON-RPC 2.0** (`tools`, `resources`, `prompts`).
- **Built-In Evaluation Diagnostics:** Concurrent, rate-limited, fault-isolated, resumable `eval/llm_runner.py` reporting `Pass@1`, `Pass@k`, `Pass^k`, per-difficulty summaries, tokens/USD cost, tool-error rates, rubric sub-scores, critical violation rates, and a deterministic **10-category failure taxonomy**, plus offline GRPO group-variance diagnostics in `eval/readiness_audit.py`.
- **Verify Any Pack Locally at `$0`:**
  ```bash
  python eval/readiness_audit.py --tasks-path data/pro_trial.jsonl
  ```

---

## 7. Commercial Licensing & Custom Environments

- **Evaluation Pack (`SaaS-Gym Pro Trial`, 10 Private Tasks):** Self-contained evaluation pack bundling the complete `saas_gym` runtime, all 4 adapters, `eval/` harness, `tests/`, unified `LICENSE`, and dedicated Pro documentation (`README.md`, `PRODUCT_SHEET.md`, `docs/`).
- **Full `SaaS-Gym Pro Suite` (`120` Bespoke Tasks):** Self-contained private, uncontaminated suite bundling the complete runtime, adapters, evaluation harness, tests, unified `LICENSE`, and dedicated Pro documentation with a 30-day verifiable task bug-fix SLA.
- **Custom Enterprise RL Environments:** End-to-end environment design, stateful database modeling, deterministic verifiers, and mutation-audited task suites built around your team's target operational domains (RevOps, FinOps, IT Ops, Procurement, Compliance, and Support).

**Contact:** Tensoracc — [shahid@tensora.cc](mailto:shahid@tensora.cc) · [tensora.cc](https://tensora.cc) · [x.com/tensoracc](https://x.com/tensoracc)
