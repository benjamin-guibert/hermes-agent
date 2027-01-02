"""What a stored job record is, apart from its text: exact comparison, and the hash a clearance names."""

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

from hermes_constants import get_hermes_home

# Fields that running, queueing, pausing or resuming a job writes. Closed: a field not named here counts, so a
# new one ends a clearance until somebody decides what it is. ``repeat.completed`` is left out below.
# Pause and resume do not change what a job does, and an agent's resume asks on its own card.
# ``manual_run_prompt`` is the input of one manual fire: ``run`` sets it and that run clears it.
BOOKKEEPING = frozenset({
    "next_run_at", "last_run_at", "last_status", "last_error", "last_failure", "last_fire_error", "last_run_silent",
    "last_dispatch", "last_delivery_error", "last_delivery_unverified", "last_delivery_queued",
    "last_delivery_outcome", "last_delivery_reached_none", "last_delivery_reached_none_execution_id",
    "failure_streak", "fire_claim", "run_claim", "pending_slot", "execution_id", "canonical_completions",
    "manual_run_at", "manual_run_restore_at", "manual_run_prompt", "monitor_state", "preflight_alerted",
    "update_deferred", "quota_hold_until", "quota_hold_cron_expr", "unreachable_retry", "oneshot_retry",
    "wake_refused_at", "enabled", "state", "paused_at", "paused_reason", "skip_missed_on_resume",
    "skip_missed_resumed_at",
})
_MISSING = object()
_MAX_SCRIPT_BYTES = 16 * 1024 * 1024


def _exact(value: Any) -> str:
    return "" if value is _MISSING else json.dumps(value, sort_keys=True, ensure_ascii=False)


def differences(before: dict[str, Any], after: dict[str, Any]) -> set[str]:
    """Every field that is not the same in both records: type, presence and value all count."""
    return {key for key in before.keys() | after.keys()
            if _exact(before.get(key, _MISSING)) != _exact(after.get(key, _MISSING))}


def definition(job: dict[str, Any]) -> dict[str, Any]:
    """*job* without run bookkeeping: what a person decided about it."""
    kept = {key: value for key, value in job.items() if key not in BOOKKEEPING}
    if isinstance(kept.get("repeat"), dict):
        kept["repeat"] = {key: value for key, value in kept["repeat"].items() if key != "completed"}
    return kept


def _content_hash(script: str) -> str:
    """Of a regular file only, and not blocking: this also runs under the jobs lock, where a pipe would hold up
    every other writer for as long as its other end likes."""
    path = Path(script).expanduser()
    path = path if path.is_absolute() else get_hermes_home() / "scripts" / path
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | getattr(os, "O_NONBLOCK", 0))) as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_SCRIPT_BYTES:
            raise ValueError(f"{script} is not a regular file of at most {_MAX_SCRIPT_BYTES} bytes")
        return hashlib.file_digest(handle, "sha256").hexdigest()


def record_hash(job: dict[str, Any]) -> str:
    """Names everything about *job* but its text, and the content of the scripts it runs. Raises ``OSError``
    or ``ValueError`` when a script cannot be read: that job has no hash, so nobody can have cleared it."""
    kept = definition(job)
    kept.pop("prompt", None)
    # The store adds the two skill fields to an older record at its next write; both forms mean the same.
    skills = kept.pop("skills", None) or ([kept["skill"]] if kept.get("skill") else [])
    kept.pop("skill", None)
    scripts = {key: _content_hash(job[key]) for key in ("script", "monitor_script") if job.get(key)}
    return hashlib.sha256(_exact({"record": kept, "skills": skills, "scripts": scripts}).encode()).hexdigest()
