"""Handle update refusals before any work started, under the original fire claim."""
from __future__ import annotations

import logging
from typing import Callable, NoReturn

from cron import jobs
from cron.executions import finish_execution, get_execution
from cron.occurrences import scheduled_instant
from cron.scheduler_adoption import WorkerNeverAdoptedError, raise_if_never_adopted
from hermes_cli import update_lock

logger = logging.getLogger("cron.scheduler")
REASON = "update in progress"
WORKER_DIAGNOSTIC = "an update is still running"


class UpdatePaused(RuntimeError):
    """The gateway proved that no turn was admitted."""


def enabled() -> bool:
    return jobs._cron_config_number("defer_during_update", True, lambda raw: raw is not False)


def update_evidence(text: str) -> bool:
    return enabled() and (WORKER_DIAGNOSTIC in text or update_lock.update_in_progress())


def raise_early_exit(execution_id: str, returncode: int, stderr_tail: str) -> NoReturn:
    # Exit before the ack does not prove that the worker lost the adoption race.
    if enabled():
        raise_if_never_adopted(get_execution(execution_id), returncode, stderr_tail)
    raise RuntimeError(
        f"cron external worker exited before ownership acknowledgement (exit {returncode}){stderr_tail}")


def run_or_defer(job: dict, run: Callable[[], tuple | None]) -> tuple[bool, tuple | None]:
    """Keep operator cancellation and normal failure delivery in their original lanes."""
    try:
        return True, run()
    except UpdatePaused as exc:
        error = defer_or_fail(job, "update_paused", str(exc))
        if error is None:
            return False, None
        return True, (False, f"# Cron Job: {job['id']} (FAILED)\n\n{error}\n", "", error)


def dispatch_failure(job: dict, error: Exception, message: str) -> str | None:
    if isinstance(error, WorkerNeverAdoptedError) and update_evidence(str(error)):
        return defer_or_fail(job, "worker not adopted", message)
    return message


def defer_or_fail(job: dict, cause: str, original: str) -> str | None:
    """Return failure text, or None when this attempt gave back its slot."""
    slot = job.get("_scheduled_instant")
    owner = (job.get("fire_claim") or {}).get("by")
    if not slot or not owner:
        return original
    # The ledger canonicalizes to UTC. Preserve the schedule's original offset and spelling.
    stored = (job.get("last_dispatch") or {}).get("scheduled_at") or job.get("next_run_at")
    if scheduled_instant(stored) == slot:
        slot = stored
    now = jobs._hermes_now()
    previous = job.get("update_deferred") or {}
    since = jobs._parse_aware(previous.get("since")) if previous.get("slot") == slot else None
    if since:
        elapsed = jobs._elapsed_seconds(now, since)
        if elapsed > jobs._cron_config_number("update_fence_grace_minutes", 60, int) * 60:
            return f"an update has held this Hermes install for {int(elapsed // 60)} min; check `hermes update`"

    def restore(records, index, current):
        if (current.get("fire_claim") or {}).get("by") != owner:
            return False
        # A concurrent schedule edit owns its new instant.
        if current.get("next_run_at") != job.get("next_run_at"):
            return False
        # Settle the attempt before releasing its claim. A stale owner cannot re-arm a slot.
        if finish_execution(job["execution_id"], success=False, skipped=True, error=REASON) is None:
            return False
        current["update_deferred"] = {"slot": slot, "since": (since or now).isoformat()}
        current["last_fire_error"] = {"at": now.isoformat(), "detail": f"Skipped: {REASON}"}
        current["next_run_at"] = slot
        current["fire_claim"] = None
        current.pop("pending_slot", None)
        current.pop("run_claim", None)
        # Only the canonical path passed claim_dispatch. Restore its pre-claim budget.
        if current["schedule"]["kind"] == "once" and job.get("repeat"):
            current["repeat"]["completed"] = job["repeat"].get("completed", 0)
        jobs.save_jobs(records)
        return True

    if not jobs._under_fire_fence(job["id"], lambda: jobs._with_job(job["id"], restore, False)):
        return original
    if not since:
        logger.info("Cron job '%s' deferred: update in progress (%s)", job["id"], cause)
    return None
