"""A wake borrows only the route of the chat turn that requested it."""

import json

from agent.subagent_lifecycle import get_active_subagent_parent
from gateway.session_context import NON_MESSAGING_SESSION_SURFACES, bound_session_key, reminder_context
from hermes_cli.config import FailedConfigRead, load_config_readonly


def inbound(route):
    event, agent = reminder_context()
    if agent is None or agent is not get_active_subagent_parent() or not route or route != bound_session_key():
        return False
    if not getattr(event, "_admission_id", None) or event.internal:
        return False
    source = event.source
    if (source.platform.value in NON_MESSAGING_SESSION_SURFACES or event.inherit_channel_pin
            or event.webhook_delivery_platforms() is not None or not event._starter):
        return False
    principal, request, key = event._starter
    identity = [source.profile, source.platform.value, source.chat_id, source.thread_id, source.user_id]
    return (key == route and bool(request) and principal == "messaging:" + json.dumps(identity, separators=(",", ":")))


_EMPTY = dict(skills=[], skill=None, model=None, provider=None, base_url=None, script=None,
              no_agent=False, monitor_script=None, monitor_url=None, monitor_state=None, context_from=None,
              enabled=True, state="scheduled", paused_at=None, paused_reason=None, last_run_at=None,
              last_status=None, last_error=None, last_delivery_error=None, last_delivery_unverified=None,
              last_failure=None, failure_streak=0, enabled_toolsets=None, workdir=None, wake_me=True)
_TEXT = {"id", "name", "prompt", "created_at", "schedule_display", "next_run_at", "wake_route"}


def eligible(job):
    config = load_config_readonly()
    if isinstance(config, FailedConfigRead) or config.get("cron", {}).get("self_reminders", True) is not True:
        return False
    if not inbound(job["wake_route"]):
        return False
    event, _ = reminder_context()
    source = event.source
    expected = dict(platform=source.platform.value, chat_id=source.chat_id, thread_id=source.thread_id or None,
                    chat_name=source.chat_name or None, user_id=source.user_id or None, scope_id=source.scope_id or None)
    if source.platform.value == "discord" and source.thread_id and source.parent_chat_id:
        expected["parent_chat_id"] = source.parent_chat_id
    if job["origin"] != expected or job["deliver"] != "origin" or job.get("failure_deliver", "origin") != "origin":
        return False
    schedule = job["schedule"]
    if schedule["kind"] != "once" or job["repeat"] != {"times": 1, "completed": 0}:
        return False
    if type(job["repeat"]["times"]) is not int or type(job["repeat"]["completed"]) is not int:
        return False
    if set(schedule) != {"kind", "display", "run_at"} or schedule.get("run_at") != job["next_run_at"]:
        return False
    if set(job) - _TEXT - _EMPTY.keys() - {"schedule", "origin", "repeat", "deliver", "failure_deliver"}:
        return False
    return (all(isinstance(job[k], str) and job[k] for k in _TEXT)
            and all(type(job[k]) is type(v) and job[k] == v for k, v in _EMPTY.items()))
