"""Hold scheduled dispatch during updates and defer a refused fire under its original claim."""
from __future__ import annotations

from contextvars import ContextVar
import logging
import time
from typing import Callable, NoReturn

from cron import dispatch_hold, jobs
from cron.executions import finish_execution, get_execution
from cron.occurrences import scheduled_instant
from cron.scheduler_adoption import WorkerNeverAdoptedError, raise_if_never_adopted
from hermes_cli import update_lock
from hermes_cli._early_recovery import _pid_is_running

logger = logging.getLogger("cron.scheduler")
REASON = "update in progress"
WORKER_DIAGNOSTIC = "an update is still running"


# The ticker copies its context into the pool. The claim then travels to a fresh process.
_expired_seconds: ContextVar[float | None] = ContextVar("cron_update_expired_seconds", default=None)


class UpdateHold:
    """Check before a new worker can import the checkout being replaced."""

    def __init__(self):
        self.probe = update_lock.UpdateProbe(update_lock.update_marker_path(), _pid_is_running) if enabled() else None
        self.grace = jobs._cron_config_number("update_fence_grace_minutes", 60, int) * 60 if self.probe else 0
        self.warned = False
        self.since: float | None = None
        self.expired: float | None = None

    def held(self) -> bool:
        if self.probe is None:
            return False
        try:
            active = self.probe.in_progress()
        except Exception as exc:  # health: allow BLE001 -- a broken probe must never stop cron
            if not self.warned:
                logger.warning("Cron update probe failed, dispatching: %s", exc)
                self.warned = True
            return False
        if not active:
            self._log_release(time.time())
            self.warned = False
            self.since = self.expired = None
            return False
        now = time.time()
        if self.since is None:
            logger.info("Cron dispatch held: update in progress")
            self.since = now
        if self.expired is not None or now - self.since > self.grace:
            self._log_release(now)
            self.expired = now - self.since
            return False
        dispatch_hold.note_held(now, update_since=self.since)
        return True

    def _log_release(self, now: float) -> None:
        if self.since is not None and self.expired is None:
            logger.info("Cron dispatch released after %d s", now - self.since)

    def dispatch(self, tick, **kwargs) -> None:
        dispatch_hold.note_dispatching()
        token = _expired_seconds.set(self.expired)
        try:
            tick(**kwargs)
        finally:
            _expired_seconds.reset(token)


def prepare_claim(claimed: dict, job: dict) -> None:
    claimed["_scheduled_instant"] = job.get("_scheduled_instant")
    if (elapsed := _expired_seconds.get()) is not None:
        claimed["_update_hold_seconds"] = elapsed


def deferred_slot(d, grace: float) -> bool:
    if (d.job.get("update_deferred") or {}).get("slot") == d.next_run:
        return enabled()
    if d.job.get("run_claim") or d.job.get("fire_claim"):
        return False
    return dispatch_hold.update_covers(
        jobs._current_cron_store().cron_dir, d.next_run_dt.timestamp(), d.scan.now.timestamp(), grace
    ) and enabled()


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


def _timeout_message(elapsed: float) -> str:
    return f"an update has held this Hermes install for {int(elapsed // 60)} min; check `hermes update`"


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
    if (elapsed := job.get("_update_hold_seconds")) is not None:
        return _timeout_message(elapsed)
    now = jobs._hermes_now()
    previous = job.get("update_deferred") or {}
    since = jobs._parse_aware(previous.get("since")) if previous.get("slot") == slot else None
    if since:
        elapsed = jobs._elapsed_seconds(now, since)
        if elapsed > jobs._cron_config_number("update_fence_grace_minutes", 60, int) * 60:
            return _timeout_message(elapsed)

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
