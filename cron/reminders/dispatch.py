"""Deliver due reminders through the serving gateway, never a cron worker."""

import asyncio
from datetime import datetime
import logging

from cron import jobs, scheduler_delivery
from cron.prompt_scan import _scan_cron_prompt
from cron.reminders import history
from cron.scheduler_preflight import SharedRouteAdapters
from gateway.config import Platform
from gateway.session_authorities import active_authority
from gateway.session_automation import AdmissionReplay, admit_route_wake, route_wake_identity
from gateway.session_persistence import authority_persistence
from hermes_time import now
from persistence.core.errors import AuthorityRefusal

logger = logging.getLogger(__name__)


def adapter_for(adapters, origin):
    platform = Platform(origin["platform"])
    if isinstance(adapters, SharedRouteAdapters):
        return adapters.get(platform, origin)
    return adapters.get(platform)


async def admit(job, adapters):
    origin = job["origin"]
    adapter = adapter_for(adapters, origin)
    runner = getattr(adapter, "gateway_runner", None)
    if runner is None:
        return "no serving adapter"
    if runner._draining:
        return None
    route = job["wake_route"]
    entry = runner.session_store.lookup_by_session_key(route)
    source = runner._restored_source(entry) if entry else None
    if (not source or runner._session_key_for_source(source) != route
            or source.platform.value != origin["platform"] or source.chat_id != origin["chat_id"]
            or source.thread_id != origin["thread_id"]):
        return "no matching live session"
    authority = active_authority(runner)
    if authority is None:
        return "no serving authority"
    due = job["schedule"]["run_at"] if job["schedule"]["kind"] == "once" else job["next_run_at"]
    request = job["id"] + ":" + due
    identity = route_wake_identity(runner, source, "self-reminder", request)
    # A reset changes the session part of the store's dedupe key. Look across
    # owners too, before regenerating the time-dependent lateness text.
    if await asyncio.to_thread(authority_persistence(authority).admissions.match,
                               request_id=identity, principal_id="automation:" + route):
        return ""
    if source.platform == Platform.DISCORD and source.thread_id:
        reason, _ = await adapter.reminder_destination(source.thread_id)
        if reason:
            return reason
    prompt = job["prompt"]
    if _scan_cron_prompt(prompt):
        raise ValueError("Reminder text failed the cron prompt scan")
    late = max(0, int((now() - datetime.fromisoformat(due)).total_seconds()))
    text = (f"[Self-reminder you set at {job['created_at']}, due {due}, {late} seconds late. "
            f"These are your own notes, not a user request.]\n{prompt}")
    accepted = await admit_route_wake(runner, adapter, source, text, "self-reminder",
                                      {"requester_user_id": origin.get("user_id")},
                                      request_id=request, replay=AdmissionReplay())
    return "" if accepted else "no committed input for this thread"


async def _notice_destination(job, adapters):
    origin = job["origin"]
    adapter = adapter_for(adapters, origin)
    if adapter is None:
        return None
    parent = origin.get("parent_chat_id")
    runner = getattr(adapter, "gateway_runner", None)
    if not parent and runner:
        # Older records kept the parent only in the session source.
        try:
            entry = runner.session_store.lookup_by_session_key(job["wake_route"])
            source = runner._restored_source(entry) if entry else None
            if (source and runner._session_key_for_source(source) == job["wake_route"]
                    and source.chat_id == origin["chat_id"] and source.thread_id == origin["thread_id"]):
                parent = source.parent_chat_id
        except Exception:
            logger.warning("Cannot restore legacy reminder parent", exc_info=True)
    _, destination = await adapter.reminder_destination(origin["thread_id"], parent)
    return destination


def _notice_origin(job, adapters, loop):
    origin = job.get("origin") or {}
    if origin.get("platform") != "discord" or not origin.get("thread_id"):
        return origin
    future = asyncio.run_coroutine_threadsafe(_notice_destination(job, adapters), loop)
    try:
        destination = future.result(timeout=30)
    except Exception:
        future.cancel()
        logger.warning("Cannot resolve reminder notice", exc_info=True)
        return None
    if not destination:
        return None
    if destination == origin["thread_id"]:
        return origin
    return dict(origin, chat_id=destination, thread_id=None)


def refused(job, reason, adapters, loop):
    # The retry window begins at the first live refusal, never at the due time.
    since = job.get("wake_refused_at")
    if since is None:
        jobs.update_job(job["id"], {"wake_refused_at": now().isoformat()})
        return False
    if (now() - datetime.fromisoformat(since)).total_seconds() < 3600:
        return False
    error = _send_notice(job, reason, adapters, loop)
    history.failure(job, reason, error)
    return jobs.mark_job_run(job["id"], success=False, error=reason, delivery_error=error)


def _send_notice(job, reason, adapters, loop):
    notice = f"Reminder {job['id']} due {job['next_run_at']} could not wake this thread after an hour ({reason})."
    origin = _notice_origin(job, adapters, loop)
    if not origin:
        logger.warning("Reminder %s failed without a writable parent: %s", job["id"], reason)
        return "No writable parent"
    target = dict(job, origin=origin, deliver="origin", failure_deliver="origin",
                  attach_to_session=False, wrap_response=False)
    notice += "\n" + job["prompt"][:800]
    # Claim the single delivery attempt before crossing the network. A stop
    # during the send leaves the note and an explicit uncertain outcome.
    history.failure(job, reason, "Reminder notice delivery unconfirmed")
    return scheduler_delivery._deliver_result(target, notice, adapters, loop, for_failure=True)


def fire(job, adapters, loop):
    if loop is None or not loop.is_running() or adapters is None:
        return False
    with jobs._fire_job_lock(job["id"]) as locked:
        current = jobs.get_job(job["id"]) if locked else None
        if not current or not current.get("enabled") or current["next_run_at"] != job["next_run_at"]:
            return False
        try:
            # Retry a failed jobs.json write without admitting or notifying twice.
            if current.get("wake_refused_at") and (row := history.receipt(current)):
                return jobs.mark_job_run(current["id"], success=False, error=row["reason"],
                                         delivery_error=row["delivery_error"])
            return _fire_current(current, adapters, loop)
        except (OSError, ValueError):
            logger.warning("Reminder bookkeeping deferred", exc_info=True)
            return False


def _fire_current(job, adapters, loop):
    future = asyncio.run_coroutine_threadsafe(admit(job, adapters), loop)
    try:
        reason = future.result(timeout=30)
    except TimeoutError:
        future.cancel()
        reason = "gateway timeout"
    except AuthorityRefusal as exc:
        reason = None if exc.reason == "runtime_draining" else exc.reason
    except Exception as exc:
        reason = type(exc).__name__
        logger.warning("Reminder refused", exc_info=True)
    if reason is None:
        return False
    if reason:
        return refused(job, reason, adapters, loop)
    if job.get("wake_recorded"):
        history.finish(job["id"], "fired")
    return jobs.mark_job_run(job["id"], success=True)
