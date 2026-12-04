"""Deterministic seeded bijective ID aliasing for anti-memorization & opaque world hygiene.

Remaps ALL background (`*_bg_*`) and scenario primary/foreign keys, `usage_events.idempotency_key`,
and legacy `WIRE-BG-*` references uniformly into realistic opaque production IDs across SQLite
tables, prompts, stakeholder_rules, and expected verification specs under one exact seed-deterministic
bijection — eliminating lexical `_bg_` and task-seed shortcuts.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from saas_gym.db import WorldDB, _insert_data_on_conn
from saas_gym.models import TaskSpec

# (table_name, column_name, opaque_prefix)
ALIAS_TABLE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("accounts", "account_id", "acc"),
    ("contacts", "contact_id", "con"),
    ("contracts", "contract_id", "ctr"),
    ("subscriptions", "subscription_id", "sub"),
    ("subscription_addons", "addon_id", "add"),
    ("invoices", "invoice_id", "inv"),
    ("credit_notes", "credit_note_id", "cn"),
    ("refunds", "refund_id", "ref"),
    ("chargebacks", "chargeback_id", "cb"),
    ("tickets", "ticket_id", "tkt"),
    ("ticket_messages", "message_id", "msg"),
    ("slack_messages", "msg_id", "slk"),
    ("sla_incidents", "incident_id", "inc"),
    ("approval_requests", "approval_id", "apr"),
    ("usage_events", "event_id", "ev"),
    ("usage_events", "idempotency_key", "idk"),
)


def alias_single_id(old_id: str, prefix: str, seed: int, salt: int = 0) -> str:
    """Deterministically hash a single ID into a uniform 8-hex-char production ID (e.g. `acc_7f3a91c2`)."""
    raw = f"{int(seed)}:{prefix}:{old_id}" if salt == 0 else f"{int(seed)}:{prefix}:{old_id}:{salt}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def _alias_bg_wire_ref(old_ref: str, seed: int, salt: int = 0) -> str:
    raw = f"{int(seed)}:wire:{old_ref}:{salt}"
    num = 100000 + (int(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8], 16) % 900000)
    return f"SWIFT-GL-{num}"


def build_id_bijection(
    snapshot: dict[str, list[dict[str, Any]]],
    seed: int,
    priority_ids: set[str] | None = None,
) -> dict[str, str]:
    """Build a deterministic 1-to-1 mapping from every world PK & non-PK fingerprint to opaque IDs."""
    mapping: dict[str, str] = {}
    used_targets: set[str] = set()
    prio = priority_ids or set()

    for table, col, prefix in ALIAS_TABLE_SPECS:
        rows = snapshot.get(table) or []
        raw_ids = {str(r[col]) for r in rows if r.get(col)}
        # Process priority scenario IDs first so list_tasks() salt=0 parity is guaranteed
        ordered_ids = sorted(raw_ids, key=lambda x: (0 if x in prio else 1, x))
        for old_id in ordered_ids:
            if old_id in mapping:
                continue
            salt = 0
            while True:
                cand = alias_single_id(old_id, prefix, seed, salt=salt)
                if cand not in used_targets:
                    used_targets.add(cand)
                    mapping[old_id] = cand
                    break
                salt += 1

    # Defensive alias for any legacy background WIRE-BG-* reference
    bg_wires = sorted(
        {
            tok.strip()
            for r in (snapshot.get("invoices") or [])
            for tok in str(r.get("wire_reference") or "").split(",")
            if tok.strip().upper().startswith("WIRE-BG-")
        }
    )
    for wref in bg_wires:
        if wref in mapping:
            continue
        salt = 0
        while True:
            cand = _alias_bg_wire_ref(wref, seed, salt=salt)
            if cand not in used_targets:
                used_targets.add(cand)
                mapping[wref] = cand
                break
            salt += 1

    return mapping


def _compile_replacer(mapping: dict[str, str]) -> tuple[re.Pattern[str], dict[str, str], bool]:
    """Build a fast prefix-indexed replacer handling underscore, hyphenated, and bare keys."""
    lookup: dict[str, str] = {}
    underscore_prefixes: set[str] = set()
    hyphen_prefixes: set[str] = set()
    bare_keys: list[str] = []

    for k, v in mapping.items():
        lookup[k] = v
        lk = k.lower()
        if lk not in lookup:
            lookup[lk] = v.lower()
        if "_" in k:
            underscore_prefixes.add(k.split("_", 1)[0])
        elif "-" in k:
            hyphen_prefixes.add(k.split("-", 1)[0])
        else:
            bare_keys.append(k)

    branches: list[str] = []
    if underscore_prefixes:
        ordered = sorted(underscore_prefixes, key=len, reverse=True)
        branches.append(r"(?:" + "|".join(re.escape(p) for p in ordered) + r")_[A-Za-z0-9_-]+")
    if hyphen_prefixes:
        ordered_h = sorted(hyphen_prefixes, key=len, reverse=True)
        branches.append(r"(?:" + "|".join(re.escape(p) for p in ordered_h) + r")-[A-Za-z0-9_-]+")
    if bare_keys:
        branches.extend(re.escape(k) for k in sorted(bare_keys, key=len, reverse=True))

    pattern = re.compile(
        r"(?<![A-Za-z0-9_-])(?:" + "|".join(branches) + r")(?![A-Za-z0-9_-])",
        re.IGNORECASE,
    )
    has_non_underscore = bool(hyphen_prefixes or bare_keys)
    return pattern, lookup, has_non_underscore


def _remap_text(text: str, pattern: re.Pattern[str], lookup: dict[str, str], has_non_underscore: bool) -> str:
    if not text:
        return text
    direct = lookup.get(text)
    if direct is not None:
        return direct
    if not has_non_underscore and "_" not in text:
        low = lookup.get(text.lower())
        return low if low is not None else text

    def _sub(match: re.Match[str]) -> str:
        tok = match.group(0)
        return lookup.get(tok) or lookup.get(tok.lower()) or tok

    return pattern.sub(_sub, text)


def _remap_obj(obj: Any, pattern: re.Pattern[str], lookup: dict[str, str], has_non_underscore: bool) -> Any:
    if isinstance(obj, str):
        return _remap_text(obj, pattern, lookup, has_non_underscore)
    if isinstance(obj, list):
        return [_remap_obj(x, pattern, lookup, has_non_underscore) for x in obj]
    if isinstance(obj, dict):
        return {
            (_remap_text(k, pattern, lookup, has_non_underscore) if isinstance(k, str) else k): _remap_obj(
                v, pattern, lookup, has_non_underscore
            )
            for k, v in obj.items()
        }
    return obj


def apply_bijection_to_db_and_task(
    db: WorldDB,
    task: TaskSpec,
    seed: int,
) -> tuple[TaskSpec, dict[str, str]]:
    """Deterministically alias every ID & non-PK fingerprint in `db` and `task` into uniform opaque IDs."""
    snap = db.snapshot(include_audit=False)
    priority_ids = {task.ticket_id, task.target_account_id} | set(task.ticket_ids or [])
    mapping = build_id_bijection(snap, seed=seed, priority_ids=priority_ids)
    if not mapping:
        return task, mapping

    pattern, lookup, has_non_underscore = _compile_replacer(mapping)

    remapped_snap: dict[str, list[dict[str, Any]]] = {}
    for table, rows in snap.items():
        if table in ("wiki_pages", "accounting_periods"):
            remapped_snap[table] = rows
        else:
            remapped_snap[table] = _remap_obj(rows, pattern, lookup, has_non_underscore)

    _insert_data_on_conn(db.conn, remapped_snap, clear=True)

    task_dict = task.model_dump()
    for field in ("prompt", "ticket_id", "ticket_ids", "target_account_id", "initial_data", "stakeholder_rules", "expected"):
        task_dict[field] = _remap_obj(task_dict[field], pattern, lookup, has_non_underscore)
    aliased_task = TaskSpec.model_validate(task_dict)
    return aliased_task, mapping
