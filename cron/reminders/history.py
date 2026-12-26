"""Profile-local history independent of the completed job sweep."""

from contextlib import ExitStack
from contextvars import ContextVar
import json
import logging

from cron import jobs
from hermes_time import now
from utils import atomic_write_text


def path():
    return jobs.get_cron_output_dir().parent / "reminders.json"


_saving: ContextVar[ExitStack | bool | None] = ContextVar("saving_reminder", default=None)


def save_new(job, approve):
    # Hold the reservation fence through the write, never through an approval wait.
    with ExitStack() as stack:
        token = _saving.set(stack if _saving.get() is None else False)
        try:
            if approve is not None:
                approve(job)
            with jobs._jobs_lock():
                jobs.save_jobs(jobs.load_jobs() + [job])
        except BaseException:
            if job.get("wake_recorded"):
                try:
                    with jobs._jobs_lock():
                        write(records())
                except Exception:
                    logging.getLogger(__name__).exception("Reminder cleanup deferred")
            raise
        finally:
            _saving.reset(token)


def _read():
    try:
        data = json.loads(path().read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Invalid reminder history")
    return data


def records():
    # A process exit releases the fence. An absent job then proves the save
    # never committed or was rolled back. Finished rows survive job sweeps.
    data = _read()
    live = jobs._peek_jobs_unlocked()
    if live is None:
        raise ValueError("Cannot verify pending reminders")
    ids = {j["id"] for j in live}
    return {key: row for key, row in data.items() if row["result"] != "pending" or key in ids}


def write(data):
    atomic_write_text(path(), json.dumps(data, ensure_ascii=False), tmp_prefix=".reminders_", mode=0o600, fsync_dir=True)


def reserve(job):
    # Count reservations, including concurrent creates not yet in jobs.json.
    stack = _saving.get()
    if not isinstance(stack, ExitStack):
        return False
    with ExitStack() as fence:
        if not fence.enter_context(jobs._fire_job_lock("reminder-history")):
            return False
        return _reserve_locked(job, stack, fence)


def _reserve_locked(job, stack, fence):
    with jobs._jobs_lock():
        data = records()
        row = _row(job)
        if sum(r["result"] == "pending" and r["origin"] == row["origin"] for r in data.values()) >= 3:
            return False
        data[job["id"]] = row
        write(data)
        stack.enter_context(fence.pop_all())
        return True


def finish(job_id, result, reason=None):
    with jobs._jobs_lock():
        data = _read()
        row = data.get(job_id)
        if row and row["result"] == "pending":
            row.update(result=result, result_at=now().isoformat(), reason=reason)
            write(data)


def _row(job):
    origin = {k: job["origin"][k] for k in ("platform", "chat_id", "thread_id")}
    return dict(id=job["id"], name=job["name"], text=job["prompt"], origin=origin,
                created_at=job["created_at"], due_at=job["next_run_at"], result="pending")


def _failure_key(job):
    if job["schedule"]["kind"] == "once":
        return job["id"]
    return job["id"] + ":" + job["next_run_at"]


def failure(job, reason, delivery_error):
    # Approved jobs have no reservation. Keep their failed occurrences too,
    # including when the parent cannot accept a notice.
    with jobs._jobs_lock():
        data = _read()
        row = _row(job)
        row.update(result="failed", result_at=now().isoformat(), reason=reason,
                   delivery_error=delivery_error)
        data[_failure_key(job)] = row
        write(data)


def receipt(job):
    with jobs._jobs_lock():
        row = _read().get(_failure_key(job))
        if row and row["result"] == "failed" and row["due_at"] == job["next_run_at"]:
            return row
        return None
