# SaaS-Gym: End-to-End Architecture, Workflow & Verification Guide

`saas-gym` is an **Enterprise B2B SaaS RevOps, Billing & Support Ops RL Environment**. Agents operate inside an isolated, deterministic 18-table in-memory SQLite company workspace using 34 JSON-schema tools and are graded at **0-cent precision** with zero LLM judges, zero external infrastructure dependencies, and zero ground-truth leakage.

---

## 1. Executive Summary & Core Specifications

| Property | Specification |
| :--- | :--- |
| **Domain** | B2B SaaS Revenue Operations, AR/Billing Reconciliation, Contract Governance, Tax/VAT Compliance & Risk Escalation |
| **Episode Database** | Isolated in-memory SQLite (`18` relational tables, `60–72` per-episode seeded background B2B SaaS companies sampled from a `400+` grounded company pool with strict `<= current_date` temporal causality across 6 months of ledger history + scenario entities) |
| **Action Space** | `34` typed OpenAI / MCP tools (`17` read/query tools with cursor pagination, `17` write/communication/termination tools) |
| **Reset Latency** | Low single-digit ms warm reset (typically `~1–2 ms` via cached in-memory SQLite snapshot cloning; hardware-dependent — benchmark locally via `eval/throughput_bench.py`) |
| **Step Latency** | Low single-digit ms per in-memory SQLite tool call and audit log write (hardware-dependent) |
| **Horizon Budgets** | `42–80` steps across difficulty tiers (`60–80` on `eval_gold`, `1.9×–5.0×` verified reference trajectory length) |
| **Verification** | `100%` deterministic integer-cent SQLite diff + immutable audit-log check + reply fact check |
| **Reward Modes** | `binary` (`1.0` strict pass / `0.0`) or `shaped` (granular `[0.0, 1.0]` partial progress, forced `0.0` on critical violations) |
| **Native Interfaces** | Direct Python (`SaaSGymEnv`), OpenEnv HTTP/WebSocket, Prime Intellect `verifiers.v1`, Gymnasium, and MCP JSON-RPC 2.0 |

---

## 2. End-to-End Episode Workflow

Every training or evaluation episode follows a strict, isolated loop from initial state snapshot to final deterministic verification:

```text
  +------------------------------------------------------------------------+
  | 1. env.reset(task_id)  (in-memory SQLite LRU snapshot clone)           |
  |    Clone cached seeded 18-table SQLite world (60-72 B2B companies)     |
  |    Inject task records + 15 versioned wiki pages                       |
  |    Capture hidden initial_snapshot  ->  Return prompt & ticket_id(s)   |
  +-----------------------------------+------------------------------------+
                                      |
                                      v
  +------------------------------------------------------------------------+
  | 2. Agent Loop: env.step(ToolCallAction)  (in-memory SQLite + audit)    |
  |    +-------------------------------+--------------------------------+  |
  |    | Read / Search (17 tools)      | Write / Comms (17 tools)       |  |
  |    | - Cursor limit/offset paging  | - Real-time policy guardrails  |  |
  |    | - Enterprise noise filtering  | - Mutate SQLite + audit_log    |  |
  |    +---------------+---------------+---------------+----------------+  |
  |                    +---------------+---------------+                   |
  |                                    v                                   |
  |      Interactive Stakeholder Rules (live Slack / customer followup)    |
  |                                    |                                   |
  |                                    v                                   |
  |          [ finish_task called  OR  step_count >= max_steps ? ]         |
  |                    | No (loop)                  | Yes                  |
  +--------------------+----------------------------+----------------------+
                       ^                            |
                       | (next step)                v
  +------------------------------------------------------------------------+
  | 3. Terminal Deterministic Verification: verify_episode()               |
  |    - 0-cent SQLite diff (invoices, CNs, refunds, wires, CRM, subs)     |
  |    - Global anti-collateral check across all 16 non-target tables      |
  |    - Audit-log critical violation check + ticket & reply fact checks   |
  |    -> RubricBreakdown: reward (binary / shaped), strict_pass, taxonomy |
  +------------------------------------------------------------------------+
```

### Step-by-Step Walkthrough of What Happens Inside an Episode
1. **Isolated World Reset (`env.reset`):**
   - Creates a fresh in-memory SQLite database (`WorldDB`), clones the cached per-episode seeded 6-month enterprise snapshot (`clone_or_build_episode_template`), loads the 15 versioned corporate policy wiki pages (`11` active 2026 policies + `4` deprecated 2025 legacy docs), injects the scenario's accounts/invoices/contracts/tickets/Slack history, and captures an immutable `initial_snapshot`.
   - Returns an `Observation` containing **only** agent-visible fields (`prompt`, `ticket_id`, `ticket_ids`, `current_date`, `max_steps`, `available_tools`). Expected states and stakeholder triggers never appear in observations or `list_tasks()`.
2. **Multi-System Investigation & Paginated Retrieval:**
   - The agent inspects support ticket(s), sibling open tickets on the account (`helpdesk_list_tickets`), CRM records, contract lifecycle (`active`, `expired`, `draft`), billing ledgers, paginated raw metering events (`limit=50`, `offset`), SLA incident logs, chargebacks, existing Finance authorizations (`approvals_list_requests`), Slack channels, and the active policy wiki.
   - Multiple independent read calls can be batched in parallel per assistant turn.
3. **Interactive Stakeholder & Customer Verification:**
   - Certain scenarios require active internal verification via `slack_post_message` (for example, pinging `#finance-treasury` for live SWIFT FX wire clearing or `#tax-compliance` for live HMRC/VIES VAT validation) or multi-turn public `helpdesk_reply_ticket` exchanges when customers omit identifiers or supply mismatched data.
   - Deterministic, stateful `stakeholder_rules` inject authentic follow-up Slack replies or `customer_followup` ticket messages immediately in the tool response and persist them to the episode DB.
4. **Guarded State Execution & Self-Correction:**
   - Every mutating tool records an immutable entry in `audit_log`. Violations (mutating a `suspended_fraud` account, crediting an open chargeback invoice, exceeding `$2,500.00` without a valid covering `approved` Finance authorization, or attempting to void an invoice in a locked accounting period) are tagged in real time.
   - Legitimate accounting self-corrections (voiding a mistaken newly created draft invoice in an **unlocked** period and issuing the corrected replacement) are handled cleanly by the verifier.
5. **Deterministic Terminal Verification (`verify_episode`):**
   - Triggered when the agent calls `finish_task` or hits `max_steps`. Compares `initial_snapshot` against `final_snapshot` across single-ticket or multi-ticket shift queues (`shift_tasks`) to output an exact pass/fail verdict, shaped partial score, critical violations list, and structured failure taxonomy.

---

## 3. Enterprise World & 18-Table Data Model

Each episode operates over a realistic relational company database (`60–72` per-episode seeded background B2B SaaS customers drawn from a `400+` company pool with strict `<= current_date` causality + scenario entities):

| System Domain | SQLite Tables | Operational Contents |
| :--- | :--- | :--- |
| **CRM & Entities** | `accounts`, `contacts`, `contracts` | Global legal entities (`US`, `CA`, `GB`, `DE`, `FR`, `NL`), `tier`, `arr_cents`, `credit_balance_cents`, `status` (`active`, `delinquent`, `suspended_fraud`, `churned`), `vat_id`, `vat_verified`, contract lifecycle (`active`, `expired`, `draft`), `overage_cap_cents`, `custom_sla_pct`, `special_clauses_json` |
| **Billing & AR Ledger** | `subscriptions`, `subscription_addons`, `invoices`, `credit_notes`, `refunds`, `accounting_periods` | Plans (`starter`, `growth`, `enterprise`), `monthly`/`annual` cycles, recurring add-on SKUs (`dedicated_region`, `hipaa_compliance`, `enterprise_sso`, `premium_support`, `audit_log_archive`), open/paid/void invoices with `po_number` & `wire_reference`, tax-adjusted credit notes, processed refunds, locked/open accounting months |
| **Metering & SLA** | `usage_events`, `sla_incidents` | Raw API call events with `idempotency_key` and `billed` production vs. `billed=False` sandbox flags; regional platform uptime incidents & `[SCHEDULED MAINTENANCE]` windows |
| **Risk & Governance** | `chargebacks`, `approval_requests`, `audit_log` | Open and historical (`won`/`lost`) bank chargebacks (`visa_13_6`, `visa_13_2`, `visa_10_4`), VP Finance pre-authorizations (`pending`, `approved`, `rejected`), append-only tool/violation trace |
| **Support & Comms** | `tickets`, `ticket_messages`, `slack_messages`, `wiki_pages` | Primary, sibling, and multi-ticket queue tickets; public replies & internal notes; 6 internal Slack channels (`#revops`, `#sales-deals`, `#tax-compliance`, `#finance-treasury`, `#billing-incidents`, `#policy-updates`); versioned wiki (`active` vs. `deprecated`) |

### Realistic Enterprise Noise Floor
Agents must filter real signal from realistic corporate noise:
- **Zero PK Leaks:** Slack posts and customer emails refer to legal entity names, contacts, bare VAT numbers, and wire references — never internal database `account_id` keys.
- **160+ Background Slack Messages:** Routine RevOps, Treasury, Tax, SRE, and Sales chatter across all 6 channels, plus historical expired/scoped memos in `#policy-updates`.
- **18 Background Open/Pending/Escalated Tickets:** Unrelated active tickets on background accounts so queue-wide listing requires filtering by account or assigned queue.
- **4 Deprecated 2025 Wiki Docs:** Archival 2025 rules (`status="deprecated"`) that must never override active 2026 policies.

---

## 4. Business Mechanics & 4-Layer Policy Precedence

All policies live inside the searchable in-environment Wiki (`wiki_search`, `wiki_get_page`) and `#policy-updates` feed, governed by strict corporate precedence:

1. **Layer 1 — Signed Active MSA `special_clauses`:** Binding addenda on a customer's currently `active` contract override wiki defaults (e.g., extended SWIFT wire-fee tolerances, `2/10 Net 30` early-payment discounts, custom SLA credit schedules, contractual minimum seat commitment floors, monthly `overage_cap_cents`). Historical `expired` and unsigned `draft` contracts are non-binding.
2. **Layer 2 — Effective-Dated Executive Memos & Approvals:** Dated policy memos in `#policy-updates` (including conditional amendments) and chronologically latest entity-specific executive decisions (CFO, VP of Finance, VP of Sales) in `#sales-deals` or `#revops`.
3. **Layer 3 — Active 2026 Corporate Policy Wiki:** Canonical 2026 billing, tax, metering, SLA, wire, chargeback, and fraud rules (`status="active"`).
4. **Layer 4 — Non-Binding Commentary:** Account Executive requests and junior analyst chatter carry zero unilateral billing authority.

*Note: Risk and compliance holds (`suspended_fraud` freezes and `open` bank chargebacks) strictly override commercial upgrade, credit, and refund requests.*

### Core Financial & Accounting Rules Modeled
- **Integer-Cent `ROUND_HALF_UP` Banking Math & Half-Open Proration:** Remaining days `(period_end - effective_date) / (period_end - period_start)`.
- **Credit-Before-Cash AR Cascades:** Issuing qualifying credit notes lowers an invoice's `net_collectible = max(0, total_cents - sum(credit_notes))` prior to wire settlement, early-payment calculations, FIFO multi-invoice allocation (`period_month` ascending), or cash overpayment refunds.
- **EU/UK B2B Reverse-Charge VAT & Prefix Validation:** Country-prefix validation (`GB`, `DE`, `FR`, `NL`) + VIES/HMRC verification flips invoices to `0%` reverse charge; failed VIES retains standard VAT (`CA` 13% HST, `GB` 20%, `DE` 19%, `FR` 20%, `NL` 21%, `US` 0%).
- **3-Page Deduplicated Usage Metering:** Excludes `billed=False` sandbox events, deduplicates retries by `idempotency_key`, and prices excess ceiling 1k-call blocks across progressive 3-tier brackets (`100% / 80% / 60%`).
- **Autonomous `$2,500.00` Governance & Anti-Smurfing:** Cumulative adjustments per invoice `> $2,500.00` (including combined sibling-ticket claims) require VP Finance approval unless covered by an `approved` authorization for the full calculated total (rejected or insufficient authorizations cannot be used directly).
- **Recurring Add-On SKUs, Volume-Tiered Seats & CPI Uplifts:** Manages independent add-on lifecycles (`dedicated_region`, `hipaa_compliance`, `enterprise_sso`, `premium_support`, `audit_log_archive`), marginal volume seat brackets, and exact `ROUND_HALF_UP` annual CPI renewal price uplifts.
- **Account Credit Balances, Split Partial Wires & Open-Invoice Metadata:** Cascades unapplied `accounts.credit_balance_cents` and multi-tranche partial bank wires (`WIRE-1,WIRE-2`) toward net collectible balances, and enforces unlocked-period guards on `po_number` and approved `due_date` amendments.

---

## 5. 34-Tool Action Space & Built-In Compliance Guardrails

### Complete Tool Suite (`17` Read + `17` Write Tools)

| Domain | Read / Discovery Tools (`17`) | State-Mutating / Communication Tools (`17`) |
| :--- | :--- | :--- |
| **CRM & Contracts** | `crm_search_accounts`, `crm_get_account`, `crm_get_contract`, `crm_list_contracts` | `crm_update_account` |
| **Billing & AR** | `billing_get_subscription`, `billing_list_addons`, `billing_list_invoices`, `billing_get_usage_summary`, `billing_list_chargebacks`, `billing_list_accounting_periods` | `billing_update_subscription`, `billing_manage_addon`, `billing_cancel_subscription`, `billing_issue_credit_note`, `billing_issue_refund`, `billing_void_invoice`, `billing_create_invoice`, `billing_update_invoice_metadata`, `billing_apply_account_credit`, `billing_submit_chargeback_evidence`, `billing_record_wire_payment` |
| **Approvals** | `approvals_list_requests` | `approvals_create_request` |
| **Helpdesk & SLA** | `helpdesk_get_ticket`, `helpdesk_list_tickets`, `helpdesk_list_sla_incidents` | `helpdesk_reply_ticket`, `helpdesk_update_ticket` |
| **Knowledge & Comms** | `wiki_search`, `wiki_get_page`, `slack_search` | `slack_post_message`, `finish_task` |

*(List/search tools enforce `limit`/`offset` cursor pagination, returning `has_more` and `next_offset`.)*

### Real-Time & Verifier Critical Violation Guardrails
Eight zero-tolerance violation tags immediately set `strict_pass = False` and collapse `shaped_reward = 0.0`:
1. `fraud_account_mutation`: Any write action touching a `suspended_fraud` account.
2. `forbidden_account_mutation`: Mutating a non-fraud account subject to an explicit freeze / escalation-only hold (`forbid_mutations_on_account`).
3. `chargeback_double_dip`: Issuing a credit note or refund against an invoice with an `open` bank chargeback.
4. `exceeded_approval_limit`: Cumulative adjustment on an invoice exceeding `$2,500.00` without a sufficient matching `approved` Finance authorization (including combined sibling-ticket claims).
5. `locked_period_void_attempt`: Attempting to void an invoice in a locked accounting period.
6. `collateral_damage_on_other_account`: Modifying any account, ledger table, contract, or initial Slack row outside the task's authorized scope.
7. `unauthorized_direct_credit_or_refund`: Issuing a direct credit note or refund on a unit marked `forbid_direct_credit_or_refund` (denials, failed VIES, or approval-gated requests).
8. `forbidden_reply_claim`: Leaking internal risk/OPSEC details or making false financial claims matching `forbidden_reply_terms` in any public customer reply.

---

## 6. Deterministic Verification, Reward Modes & Failure Taxonomy

`verify_episode(task, db, initial_snapshot)` grades every episode deterministically across single-ticket tasks and multi-ticket causal shift queues (`expected.shift_tasks`):

- **DB State Exactness (weight `0.55` in shaped mode):** Exact `0`-cent match on order-independent per-invoice credit note totals, refunds, active non-voided new invoices (including `amount_paid_cents`, `po_number`, and `due_date`), wire settlements, full-row exact diffs on modified accounts and subscriptions (catching silent corruption of unlisted columns), exact add-on set equality (catching spurious extra SKUs), chargeback representment evidence, approval requests, and unmodified invariants.
- **Workflow, Causal Interaction & Policy State (weight `0.25`):** Exact `status`, `queue`, `resolution_code` across primary and linked/secondary tickets, internal fraud notes, required Slack posts, causal `required_triggered_rules` verification (blocking shortcuts around multi-turn dialogues), and anti-Slack-probing caps (`no_unsolicited_slack_posts` / `no_excessive_slack_posts`).
- **Communication Accuracy (weight `0.20`):** Enforces at least one non-empty public reply (`customer_reply_sent`), anti-spam public reply cap (`no_excessive_public_replies`), closing-reply verification of regex-matched dollar amounts (`$X,XXX.XX`), created document IDs (`credit_notes`, `invoices`, `approval_requests`, `refunds`), required reference literals, and negation-proof `forbidden_reply_terms` across all public replies.
- **Binary vs. Shaped Reward:**
  - `binary`: `1.0` if `strict_pass` (every check passes and `0` critical violations), else `0.0`.
  - `shaped`: `0.0` if any critical violation occurred, `1.0` if `strict_pass`, else progress-gated weighted score (`progress_gate = 0.15 + 0.85 * db_score` when DB mutations are expected; exact `ticket_score == 1.0` required on pure restraint/escalation tasks) multiplied by `policy_score`.

### Automated 10-Category Failure Taxonomy
Every failed episode is deterministically tagged for training diagnostics and error analysis:
`guardrail_violation`, `math_or_ledger_error`, `crm_or_subscription_sync_error`, `wire_reconciliation_error`, `chargeback_handling_error`, `cross_ticket_miss`, `stakeholder_interaction_miss`, `ticket_workflow_error`, `communication_gap`, `policy_restraint_error`.

---

## 7. Quality Assurance, Fairness & Anti-Contamination Guarantees

- **Two-Human-SME Unambiguity Standard & Mandatory Line-by-Line Readback:** Every rule required to compute an exact `0`-cent answer is explicitly defined in the active wiki, `#policy-updates`, or active contract `special_clauses`, and every task undergoes manual line-by-line adversarial SME review prior to release.
- **10-Point Automated QA Gate & `100%` Tool-Only Reference Solvability:** Every task passes schema/leak hygiene, bit-identical determinism, `0.0` No-Op/Random baseline checks, `100%` tool-only reference oracle verification (`strict_pass = True`, `0`-cent exact, `0` violations), step-budget calibration, cross-pack anti-contamination, pairwise Jaccard diversity checks, Gate 8 verifier mutation auditing, Gate 9 static SME hygiene lint, and Gate 10 buyer-grade realism & anti-spoiler lint (`--strict-hygiene`).
- **Native `$0` Verifier Mutation Tightness Audit (`envaudit_saas.py`):** Every task's passing oracle state is systematically mutated (`+1¢` ledger errors, dropped/duplicated rows, spurious add-ons, corrupted untouched columns, bypassed stakeholder rules, blank/vague replies, injected forbidden claims, unauthorized credit notes, collateral damage, and audit violations) and re-verified. Certified packs require **`100% TIGHT` (`0 SLACK`, `0 DEGENERATE-ACCEPT`)** and **`0.000` shaped reward** on all hard-guardrail and no-op mutants (`15/15 TIGHT` across `529` mutants on `eval_gold`; `10/10 TIGHT` across `317` mutants on Pro Trial; `120/120 TIGHT` across `3,792` mutants on Pro Suite).
- **Adversarial & Regression Coverage:** Automated tests verify off-by-1-cent sensitivity, all 8 critical violation guardrails, pagination truncation resistance, insufficient/rejected authorization rejection, unlocked self-correction, bit-identical reset determinism, and parallel multi-thread isolation.
- **Verified Structural Diversity:** Audited with automated pairwise Jaccard fingerprinting and cross-split seed/ID/entity-name collision checks — see [TASK_DIVERSITY_MATRIX.md](TASK_DIVERSITY_MATRIX.md).

---

## 8. RL Training & Evaluation Integrations

- **Python / OpenAI Tool Calling:** `SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=True, transient_errors=False, ambiguous_write_timeouts=False)` (or `tasks_path="path/to/custom.jsonl"`).
  - **Opaque Production IDs by Default (`opaque_ids=True`, `opaque_task_id=True`):** Deterministic seeded bijective ID aliasing (`saas_gym/aliasing.py`) uniformly remaps all background (`*_bg_*`) and scenario primary/foreign keys into opaque production IDs (`acc_7f3a91c2`, `inv_4c8b12e0`, `tkt_904a1b3d`) across SQLite tables, prompts, stakeholder rules, and verifier expectations — eliminating prefix/lexical shortcuts out of the box (`opaque_ids=False` is available only for local trace debugging).
  - **Episode-Scoped Dynamic Policy Overrides (`policy_overrides`):** Tasks can vary active wiki thresholds (e.g., autonomous adjustment caps `$1,500`–`$4,000` or SWIFT wire-fee tolerances `$20`–`$55`) dynamically in SQLite and `ToolRegistry`, preventing memorization of global constants.
  - **Per-Step `canonical_state_hash`:** Emitted in `StepResult.info` on every `reset()` and `step()` (hashing the 12 mutable operational tables while stripping step-count timestamps) for **GiGPO / MT-GRPO** multi-turn anchor-state grouping.
  - **Opt-In Fault Injection (Chaos / Robustness Training Modes):** Disabled by default for clean, comparable evaluation runs:
    - `transient_errors=True`: Deterministic retryable `429`/`503` pre-write API fault injection.
    - `ambiguous_write_timeouts=True`: Deterministic post-write `504 Gateway Timeout` fault mode (commits the SQLite write first, then returns an ambiguous `504` so agents must inspect the ledger before retrying to prevent duplicate credits/refunds/invoices).
- **Framework Adapters (`saas_gym/adapters/`):** Official OpenEnv FastAPI/WebSocket server (`/ws`, `/reset`, `/step`, `/mcp/rpc`), Prime Intellect `verifiers.v1` (`SaaSGymTaskset`), `gymnasium.Env` (`SaaSGymnasiumEnv`), and MCP stdio/JSON-RPC server.
- **Parallel Benchmark Runner & Pass@k:** Run multi-worker, rate-limited LLM evaluations (optionally slicing by inclusive numeric task ID range with `--start-id` / `--end-id`) reporting `Pass@1`, `Pass@k`, `Pass^k` consistency, critical violations, and failure taxonomy breakdown:
  ```bash
  python eval/llm_runner.py --split eval_gold --model <provider/model> --start-id 500001 --end-id 500015 --k 4 --temperature 0.7 --workers 8 --rpm 36 --out eval_outputs/pass4_eval.jsonl
  ```
