# saas-gym

An open-source **Enterprise B2B SaaS RevOps, Billing & Support Ops RL Environment** with **0-cent deterministic SQLite verification**, anti-reward-hacking guardrails, and native adapters for **OpenEnv**, **Prime Intellect `verifiers.v1`**, **Gymnasium**, and **MCP**.

Each episode runs inside an isolated **18-table in-memory SQLite company database** (**60–72 per-episode seeded background companies** sampled from a **400+ B2B company pool** with strict `<= current_date` temporal causality, zero stem collisions, and multi-turn Slack threads + scenario entities) using **34 schema-validated, paginated, and interactive tools** across CRM, Contract Lifecycle, Add-On SKUs, Metering, Approvals, Billing/AR, Helpdesk, Slack, and Versioned Policy Wiki — with **low single-digit millisecond warm resets** (in-memory SQLite snapshot cloning; hardware-dependent — benchmark locally via `eval/throughput_bench.py`) and zero external infrastructure.

**Buyer & Technical Documentation:**
- [docs/PRODUCT_SHEET.md](docs/PRODUCT_SHEET.md) — Buyer-facing technical product sheet covering our operational-work design philosophy, 10-point QA + verifier mutation audit, verified pack metrics, and commercial Pro offerings.
- [docs/ENVIRONMENT_OVERVIEW.md](docs/ENVIRONMENT_OVERVIEW.md) — End-to-end episode lifecycle, 18-table architecture, 34-tool action space, 4-layer policy precedence, 8 hard guardrails, and deterministic `0`-cent verification.
- [docs/TASK_DIVERSITY_MATRIX.md](docs/TASK_DIVERSITY_MATRIX.md) — Cross-dimension task coverage, structural uniqueness audit, and commercial Pro suite capabilities.

---

## Why Teams Choose `saas-gym`

| Capability | Design & Guarantee |
| :--- | :--- |
| **0-Cent Deterministic RLVR** | Pure SQLite default-deny full-snapshot diff grading across all 18 tables (primary, secondary, and sibling accounts/tickets), exact add-on sets, causal interactive rules, ticket states, and public reply facts — zero LLM judges and zero reward variance. |
| **8 Hard Anti-Reward-Hacking Guardrails** | Zero-tolerance critical violations (`fraud_account_mutation`, `forbidden_account_mutation`, `chargeback_double_dip`, `exceeded_approval_limit`, `locked_period_void_attempt`, `collateral_damage_on_other_account`, `unauthorized_direct_credit_or_refund`, `forbidden_reply_claim`) plus SQLite `CHECK`/`FK` and JSON-Schema guardrails force `0.0` reward in both `binary` and `shaped` modes. |
| **Adversarially Mutation-Audited Verifier & CI Fuzzer** | Every task passes a 10-point QA gate, automated 34-tool CI fuzzer (`tests/test_fuzz_and_contracts.py`), and `$0` verifier mutation audit (`15/15 TIGHT` across `529` wrong-state mutants on `eval_gold`, `0 SLACK`, `0 DEGENERATE-ACCEPT`, and `0.000` shaped reward on all hard-guardrail/no-op/spammer probes). |
| **Per-Episode Realistic Living World** | Every episode draws a unique seeded cohort (`< 35%` CRM overlap, `< 20%` Slack overlap) with strict `<= current_date` causality, complete bijective opaque IDs (including `idempotency_key` & runtime `_next_id`), varied corporate domains, organic background open chargebacks/approvals/tickets, `4` deprecated archival wiki docs, expired/draft contracts, and multi-memo executive overrides (`Active MSA > Executive Memos & CFO Slack > Active Wiki > AE Chatter`). |
| **Full Subscription & AR Realism** | Models half-open proration, add-on SKUs, volume-tiered seat brackets, annual CPI uplifts, unapplied account credit balances, split partial FX wires, `2/10 Net 30` early-pay terms, FIFO allocation, and PO/net-terms amendments. |
| **Drop-In Training Stack Support** | Spec-certified adapters for **OpenEnv** (native `/mcp`, `/ws`, `/state`, `429` capacity & `202` notifications), **Prime Intellect `verifiers.v1`** (`SaaSGymTaskset`, `SaaSGymToolset`, `@vf.reward`/`@vf.metric`), **Gymnasium** (`check_env()` certified), **MCP JSON-RPC 2.0** (`tools`, `resources`, `prompts`), and parallel OpenAI rollouts with optional deterministic `429`/`503`/`504` fault injection. |

---

## Open Development & Verification Suite (`eval_gold`, 15 Bespoke Tasks)

> **Benchmark Integrity Note:** `data/eval_gold.jsonl` is the **open-source MIT development, inspection, and local verification suite**. Because episodes are graded locally with zero external services, `eval_gold.jsonl` includes deterministic grading specifications (stripped from agent `Observation` and `list_tasks()` outputs at runtime). For **uncontaminated held-out evaluation**, use private server-side or commercially licensed Pro task packs via `SaaSGymEnv(tasks_path=...)`.

---

## Quickstart

Base installation requires **only `pydantic`** (no Postgres, Redis, Docker, or browser setup):

```bash
git clone https://github.com/tensoracc/saas-gym.git
cd saas-gym
pip install -e .
python examples/quickstart.py
python -m unittest discover -s tests -v
python eval/readiness_audit.py --split eval_gold
```

### Optional Framework Extras

Install only the adapter(s) needed by your training or evaluation stack:

```bash
pip install -e ".[eval]"       # LiteLLM / OpenAI evaluation runner
pip install -e ".[openenv]"    # Official openenv-core FastAPI + WebSocket server
pip install -e ".[verifiers]"  # Official Prime Intellect verifiers.v1 plugin
pip install -e ".[gym]"        # Official gymnasium.Env wrapper
pip install -e ".[all]"        # All adapters + eval runner
```

---

## Framework Integrations

### Direct Python / OpenAI Tool Calling
```python
from saas_gym import SaaSGymEnv, ToolCallAction

env = SaaSGymEnv(split="eval_gold", reward_mode="binary")  # or tasks_path="path/to/tasks.jsonl", transient_errors=True
tools = env.get_openai_tools()  # 34 OpenAI-compatible tool schemas
res = env.reset(task_id=env.list_tasks()[0]["task_id"])
res = env.step(ToolCallAction(tool="helpdesk_get_ticket", arguments={"ticket_id": res.observation.ticket_id}))
```

### LiteLLM Benchmark Runner
```bash
python eval/llm_runner.py --split eval_gold --model <provider/model-id> --out eval_outputs/gold_run.jsonl
```

### OpenEnv Server (`openenv-core`)
```bash
uvicorn saas_gym.adapters.openenv_server:app --host 0.0.0.0 --port 8000
# or: docker compose up --build
```
Exposes `/ws`, `/reset`, `/step`, `/state`, `/schema`, `/metadata`, `/health`, `/tasks`, `/tools`, and native stateful `/mcp` (plus `/mcp/rpc` alias).

### Prime Intellect `verifiers.v1`
```python
from saas_gym.adapters.verifiers_adapter import SaaSGymTaskset, SaaSGymTasksetConfig

taskset = SaaSGymTaskset(SaaSGymTasksetConfig(split="eval_gold", reward_mode="binary"))
```

### Gymnasium
```python
from saas_gym.adapters.gym_adapter import SaaSGymnasiumEnv

env = SaaSGymnasiumEnv(split="eval_gold", reward_mode="shaped")
obs, info = env.reset()
```

### MCP (Model Context Protocol JSON-RPC 2.0)
```bash
python -m saas_gym.adapters.mcp_server --split eval_gold
```

---

## Included Open Benchmark Suite (`data/eval_gold.jsonl`)

All 15 scenarios are standalone, non-templated multi-system enterprise RevOps tasks with zero workflow hints and RL-optimal step horizons (`60–80` steps) — see the full cross-dimension breakdown in [docs/TASK_DIVERSITY_MATRIX.md](docs/TASK_DIVERSITY_MATRIX.md):

1. **Credit-Before-Wire Cascade + `2/10 Net 30` Early-Pay + Active MSA `$50` Addendum + Expired 2025 Contract** — Issue September EU-West SLA credit first to lower net collectible balance (`$3,600 → $2,700`), ping `#finance-treasury` for live SWIFT GBP settlement (`WIRE-UK-8841`, Day `9 <= 10` qualifying for `2%` early-pay + `$46` fee within active MSA `$50` addendum vs. expired 2025 `3/15` contract), sync drifted UK ARR, and leave US parent untouched.
2. **3-Entity Global M&A + Contractual `30`-Seat Minimum Floor + Retroactive DE VIES Flip + Draft 2027 Renewal Distractor** — Fold CA (`8`) and DE (`6`) into US (`20`) while enforcing active MSA §4.2's `30`-seat floor against the customer's `26`-seat trim request (`+10` seats prorated `77/365`, ignoring draft `30%` 2027 contract); discover DE VIES pass retroactive to `2026-10` for full `19%` DE VAT refund alongside CA `13%` HST rollover and subsidiary cancellations.
3. **2-Ticket Cross-Entity Shift Queue: Frozen DE Parent vs. Ring-Fenced UK Subsidiary Upgrade** — Enforce CFO sibling freeze (`tkt_gold003_cfo`) and open Visa `13.6` chargeback (`ref_brenner_01`) on DE with zero mutations, while processing ring-fenced UK's `10 → 16` seat upgrade under its active 2026 `15%` contract (ignoring expired `25%` contract) with `20%` UK VAT after failed VIES.
4. **8-Message Executive Self-Correction + 120-Event 3-Page Metering Audit + Rejected Prior Approval + Prior CN** — Resolve AE → VP (`30%`) → CFO typo (`22%`) → CFO correction (`20%`) → UK sister decoy (`25%`) → unauthorized AE chatter AND paginate `120` usage events (`offset=0, 50, 100`, excl. `billed=False` sandbox) into one consolidated `$5,256.76` Finance approval request (ignoring rejected `apr_prev_gold004`) plus ARR sync.
5. **2-Ticket Fraud Ring + Consolidated Holding-Company EUR Wire + Credit-Before-Wire DE Cascade** — Enforce zero-mutation freeze and joint Trust & Safety escalation on `suspended_fraud` FR entity (`tkt_gold005` + lookalike Gmail `tkt_gold005_alt`), while pinging `#finance-treasury` for consolidated `WIRE-EU-7720` (`EUR 3,000`), issuing retro `2026-09` DE VAT CN first, settling DE FIFO, and holding the `$1,509.90` FR remainder unapplied.
6. **3-Month Q3 Audit (`Jul` + `Aug` + `Sep`) + 125-Event 3-Page Metering + Live VIES + MSA `30%` SLA + Pre-Approved `>$2,500` Auth** — Paginate `125` usage events (`offset=0, 50, 100`), ping `#tax-compliance` for live VIES retroactive to `2026-07` (`3` months), apply active MSA `30%` SLA (ignoring expired 2025 contract), and discover VP Finance pre-approval (`apr_g6_approved`, `$2,700 >= $2,602.12`) to execute all three credit notes directly.
7. **2-Turn Interactive Customer VAT Misdirection + Failed VIES + 2-Page Metering → Cascading AR Flip Into Full 3-Invoice Settlement + Cash Overpayment Refund** — Catch Turn 1 German `DE` sister VAT prefix mismatch, elicit Turn 2 French `FR` VAT (VIES failed) + August metering bug disclosure, audit `65` paginated events to issue `$566.40` Aug CN first (flipping `WIRE-FR-9001` from apparent shortfall into full `Aug`/`Sep`/`Oct` settlement), and refund `$216.00` cash overpayment on unlocked `Oct`.
8. **Cross-Ticket Anti-Smurfing + Stale Insufficient Pre-Approved Auth (`$2,600 < $2,949.30`) + 65-Event 2-Page Metering + MSA Cap** — Combine `tkt_gold008` paginated overage (`$1,260` net under `$1,600` MSA cap) and sibling `tkt_gold008_sla` (`$1,350` net) + `13%` CA HST (`$2,949.30`), recognize prior pre-approval `apr_g8_01` (`$2,600`) is insufficient, submit one consolidated approval request without executing directly, and update both tickets.
9. **4-Memo Conditional `#policy-updates` Amendment Chain (`20% → 15% → 18%` if GB/EU + `>=20` seats + VIES) + Live VIES Unlock + Tier Downgrade** — Navigate 12 `#policy-updates` memos (including expired `25%` promo and 3-step conditional CFO/VP Finance amendment chain), ping `#tax-compliance` live so VIES pass causally unlocks BOTH `0%` UK VAT AND the `18%` annual discount (`$18,656.64`), refund `16/30` Sept rollover + full retro UK VAT, and sync CRM `tier` and `arr_cents`.
10. **Causal 4-Ticket Multi-Entity Enterprise Shift Queue DAG** — Process four coupled tickets across four accounts: (a) Oakridge Analytics dual-CB/3-SLA/revoked-discount escalation, (b) Highridge UK live VIES verification, causally feeding into (c) Highridge US M&A consolidation (`8` UK seats rolled over at `0%` VAT onto active `10%` US plan vs. expired `25%`), plus (d) Highridge Canada mid-cycle `20 → 10` reduction constrained by active MSA §4.2's `15`-seat commitment floor.
11. **Account Credit Balance + Open Unlocked PO Amendment + Live CAD Wire + `enterprise_sso` Add-On** — Amend `PO-2026-8812` on an open unlocked October invoice prior to settlement, cascade `$400.00` unapplied `credit_balance_cents` ahead of a live `#finance-treasury` CAD wire (`WIRE-CA-6001`, `$1,046.17`), provision `enterprise_sso` monthly, ignore an expired 2025 `20%` contract, and sync CRM ARR.
12. **Forfeited `2/10 Net 30` Split EUR Wire Shortfall (`collections` / `wire_not_settled`)** — Audit two SEPA tranches (`WIRE-DE-602A` Day 8 + `WIRE-DE-602B` Day 12 > Day 10 forfeiting the `2%` early-pay deduction), determine the resulting `$45.60` shortfall exceeds the `$35.00` wire-fee tolerance, leave locked September open and delinquent, and escalate to `collections` (`wire_not_settled`).
13. **`Starter → Growth` Volume-Tiered Seat Upgrade + Multi-SKU Add-On Migration** — Upgrade `10` Starter seats to `35` Growth seats mid-cycle (`16/31`) under marginal volume brackets (`0%/10%/20%`), issue Starter rollover credit (`$149.68`), cancel `audit_log_archive`, provision `hipaa_compliance` (`1`) and `dedicated_region` (`2`), issue prorated upgrade invoice (`$2,088.52`), and sync CRM tier and ARR.
14. **Annual `+5%` CPI Renewal Uplift + 1-Turn Customer PO Clarification + CFO `Net-45` Override + Add-On Expansion** — Elicit missing `PO-UK-7740` via public customer reply, apply CFO-approved `Net-45` (`2026-11-15`) over an AE's unauthorized `Net-60` promise, bump annual `premium_support` qty `1 → 2` (`$7,200.00` supplemental invoice), and sync CRM ARR to the `+5%` CPI seat rate (`$36,288.00`).
15. **3-Ticket Commercial Ops Shift Queue (`sla_not_eligible` + `>$2,500` Refund Gate + Unlocked Void/Reissue & Credit Balance)** — Process three non-fraud operational tickets: (a) deny an ineligible NL SLA claim (maintenance, wrong region, `20`-min flap `>= 99.90%`, add-on exclusion), (b) route a clean FR `$3,000.00` duplicate card charge through `approvals_create_request(request_type="refund")`, and (c) void an erroneous unlocked US `18`-seat draft, reissue for `12` seats (`$948.00`), and apply `$350.00` account credit.

---

## Pro Suite & Custom RL Environments

This repository releases the open-source runtime, adapters, and 15-task `eval_gold` benchmark under the [MIT License](LICENSE).

Looking for the **10-task Pro Trial evaluation pack** (`2` Easy / `5` Medium / `3` Hard across `8` calendar months, `10/10 TIGHT` across `317` mutants, delivered standalone with full runtime & dedicated Pro docs), the **120-task SaaS-Gym Pro Suite** (`24` Easy / `60` Medium / `36` Hard, `120/120 TIGHT` across `3,792` mutants, delivered standalone with full runtime & dedicated Pro docs), or a **custom RL environment** built for your domain? See [docs/PRODUCT_SHEET.md](docs/PRODUCT_SHEET.md), email [shahid@tensora.cc](mailto:shahid@tensora.cc), or visit [tensora.cc](https://tensora.cc).
