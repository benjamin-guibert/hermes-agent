"""Whether an agent's text-only edit of its own job saves without a question, and that save.

Each check reads the facts itself; nothing the model says counts. A check that fails or cannot be read means the
question. The five limits: ``_own_store`` (1), ``_with_new_text`` (2), ``clearance.is_cleared`` (3), ``review`` (4),
``changes.recorded`` inside the store's save (5).
"""

import copy
import logging
import os
import stat
from dataclasses import dataclass
from typing import Any, Callable, Optional

from agent.subagent_lifecycle import get_active_subagent_parent
from cron import jobs as cron_jobs
from cron.text_edits import changes
from cron.text_edits.clearance import is_cleared
from cron.text_edits.record import definition, differences
from hermes_cli.config import FailedConfigRead, load_config_readonly
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

CHANGED_MEANWHILE = ("That job or its clearance changed while this edit was checked; nothing was saved. Look at the job "
                     "again before you offer the change.")


class TextEditRefused(ValueError):
    """The checked edit no longer holds at its save."""


@dataclass(frozen=True)
class CheckedEdit:
    job_id: str
    before: dict[str, Any]  # the stored record the checks read
    updates: dict[str, Any]


def _switched_on() -> bool:
    config = load_config_readonly()
    return not isinstance(config, FailedConfigRead) and config.get("cron", {}).get("text_self_edits", True) is True


def _own_store() -> bool:
    """The caller is the main agent of a running turn, and the store in use is the one of its own Hermes home."""
    agent = get_active_subagent_parent()
    if agent is None or getattr(agent, "_delegate_depth", 0) != 0 or cron_jobs._cron_store_override.get() is not None:
        return False
    store = cron_jobs._current_cron_store().jobs_file
    if store != get_hermes_home().resolve() / "cron" / "jobs.json" or store.parent.is_symlink():
        return False
    info = os.lstat(store)
    return stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()  # windows-footgun: ok — raises there: the question


def _stored(jobs: list[dict[str, Any]], job_id: str) -> Optional[int]:
    found = [i for i, job in enumerate(jobs) if job.get("id") == job_id]
    return found[0] if len(found) == 1 else None


def _with_new_text(job: dict[str, Any], updates: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The record the edit would store, or None unless its text, and nothing else at all, is different."""
    after = cron_jobs.merge_job_update(copy.deepcopy(job), copy.deepcopy(updates))
    return after if differences(job, after) == {"prompt"} else None


def _permitted(job: dict[str, Any]) -> bool:
    return _switched_on() and _own_store() and not job.get("wake_me") and is_cleared(job)


def check(job_id: str, updates: dict[str, Any], review: Callable[[str, str], bool]) -> Optional[CheckedEdit]:
    """The edit ``save`` may store without a question, or None: ask. *review* gets the old and the new text."""
    try:
        if "prompt" not in updates:
            return None
        jobs = cron_jobs.load_jobs()
        index = _stored(jobs, job_id)
        if index is None:
            return None
        before = jobs[index]
        after = _with_new_text(before, updates)
        if after is None or not _permitted(before):
            return None
        changes.check_writable(cron_jobs._current_cron_store().jobs_file)
        if not review(str(before.get("prompt") or ""), after["prompt"]):
            return None
        return CheckedEdit(job_id, before, updates)
    except (Exception, ConfigBackendUnavailable) as exc:  # health: allow BLE001 -- what cannot be checked is asked
        logger.info("Text edit of job %s asks: %s: %s", job_id, type(exc).__name__, exc)
        return None


def save(edit: CheckedEdit) -> dict[str, Any]:
    """Store *edit* if every fact it was checked on still holds, read again under the lock. Run bookkeeping of a run
    that ended meanwhile stays. Raises with nothing saved otherwise."""
    with cron_jobs._jobs_lock():
        if not cron_jobs._jobs_lock_state.shared:
            raise TextEditRefused("Another process holds the cron job store; nothing was saved. Try again later.")
        jobs = cron_jobs.load_jobs()
        index = _stored(jobs, edit.job_id)
        if index is None or differences(definition(jobs[index]), definition(edit.before)) or not _permitted(jobs[index]):
            raise TextEditRefused(CHANGED_MEANWHILE)
        after = _with_new_text(jobs[index], edit.updates)
        if after is None:
            raise TextEditRefused(CHANGED_MEANWHILE)
        old = str(jobs[index].get("prompt") or "")
        jobs[index] = after
        with changes.written_by("tool"), changes.only_with_row(edit.job_id, old, after["prompt"]):
            cron_jobs.save_jobs(jobs)
    return cron_jobs._normalize_job_record(after)
