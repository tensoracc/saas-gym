"""Deterministic seeded bijective ID aliasing for anti-memorization & opaque world hygiene.

Remaps ALL background (`*_bg_*`) and scenario primary/foreign keys uniformly into
realistic opaque production IDs (`acc_48219`, `inv_77231`, `tkt_90412`, etc.) across
SQLite tables, prompts, stakeholder_rules, and expected verification specs under one
exact seed-deterministic bijection — eliminating lexical `_bg_` and task-seed shortcuts.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from saas_gym.db import WorldDB, _insert_data_on_conn
from saas_gym.models import TaskSpec

# (table_name, pk_column, opaque_prefix)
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
)


def alias_single_id(old_id: str, prefix: str, seed: int, salt: int = 0) -> str:
    """Deterministically hash a single PK into a uniform 8-hex-char production ID (e.g. `acc_7f3a91c2`)."""
    raw = f"{int(seed)}:{prefix}:{old_id}" if salt == 0 else f"{int(seed)}:{prefix}:{old_id}:{salt}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{prefix}_{digest}"


def build_id_bijection(
    snapshot: dict[str, list[dict[str, Any]]],
    seed: int,
) -> dict[str, str]:
    """Build a deterministic 1-to-1 mapping from every world PK to an opaque production ID."""
    mapping: dict[str, str] = {}
    used_targets: set[str] = set()

    for table, pk_col, prefix in ALIAS_TABLE_SPECS:
        rows = snapshot.get(table) or []
        old_ids = sorted({str(r[pk_col]) for r in rows if r.get(pk_col)})
        for old_id in old_ids:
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
    return mapping


def _compile_replacer(mapping: dict[str, str]) -> tuple[re.Pattern[str], dict[str, str]]:
    """Build a fast prefix-indexed replacer with O(1) dictionary lookup."""
    lookup: dict[str, str] = {}
    prefixes: set[str] = set()
    bare_keys: list[str] = []
    for k, v in mapping.items():
        lookup[k] = v
        lk = k.lower()
        if lk not in lookup:
            lookup[lk] = v.lower()
        if "_" in k:
            prefixes.add(k.split("_", 1)[0])
        else:
            bare_keys.append(k)

    branches: list[str] = []
    if prefixes:
        ordered_prefixes = sorted(prefixes, key=len, reverse=True)
        branches.append(r"(?:" + "|".join(re.escape(p) for p in ordered_prefixes) + r")_[A-Za-z0-9_]+")
    if bare_keys:
        branches.extend(re.escape(k) for k in sorted(bare_keys, key=len, reverse=True))

    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(?:" + "|".join(branches) + r")(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )
    return pattern, lookup


def _remap_text(text: str, pattern: re.Pattern[str], lookup: dict[str, str]) -> str:
    if not text:
        return text
    direct = lookup.get(text)
    if direct is not None:
        return direct
    if "_" not in text:
        low = lookup.get(text.lower())
        return low if low is not None else text

    def _sub(match: re.Match[str]) -> str:
        tok = match.group(0)
        return lookup.get(tok) or lookup.get(tok.lower()) or tok

    return pattern.sub(_sub, text)


def _remap_obj(obj: Any, pattern: re.Pattern[str], lookup: dict[str, str]) -> Any:
    if isinstance(obj, str):
        return _remap_text(obj, pattern, lookup)
    if isinstance(obj, list):
        return [_remap_obj(x, pattern, lookup) for x in obj]
    if isinstance(obj, dict):
        return {
            (_remap_text(k, pattern, lookup) if isinstance(k, str) else k): _remap_obj(v, pattern, lookup)
            for k, v in obj.items()
        }
    return obj


def apply_bijection_to_db_and_task(
    db: WorldDB,
    task: TaskSpec,
    seed: int,
) -> tuple[TaskSpec, dict[str, str]]:
    """Deterministically alias every ID in `db` and `task` into uniform opaque production IDs."""
    snap = db.snapshot(include_audit=False)
    mapping = build_id_bijection(snap, seed=seed)
    if not mapping:
        return task, mapping

    pattern, lookup = _compile_replacer(mapping)

    # Remap all non-wiki DB tables (wiki_pages contain no entity PKs)
    remapped_snap: dict[str, list[dict[str, Any]]] = {}
    for table, rows in snap.items():
        if table in ("wiki_pages", "accounting_periods"):
            remapped_snap[table] = rows
        else:
            remapped_snap[table] = _remap_obj(rows, pattern, lookup)

    _insert_data_on_conn(db.conn, remapped_snap, clear=True)

    task_dict = task.model_dump()
    for field in ("prompt", "ticket_id", "ticket_ids", "target_account_id", "initial_data", "stakeholder_rules", "expected"):
        task_dict[field] = _remap_obj(task_dict[field], pattern, lookup)
    aliased_task = TaskSpec.model_validate(task_dict)
    return aliased_task, mapping
