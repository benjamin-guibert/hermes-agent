"""Model consent for a reminder in an admitted chat turn."""

import json

import pytest

from agent.subagent_lifecycle import bind_subagent_parent
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_context import chat_agent, clear_session_vars, set_session_vars
from tests.tools.cronjob_approval_support import _asking, cron_store_env
from tools.registry import registry


@pytest.fixture
def cron_store(tmp_path, monkeypatch):
    yield from cron_store_env(tmp_path, monkeypatch)


@pytest.fixture
def chat():
    source = SessionSource(platform=Platform.DISCORD, chat_id="room", thread_id="topic", user_id="sender")
    event = MessageEvent(text="Check later", source=source, message_id="message")
    event._admission_id = "receipt"
    event._starter = ("messaging:" + json.dumps([source.profile, "discord", "room", "topic", "sender"],
                                                separators=(",", ":")), "message", "route")
    tokens = set_session_vars(platform="discord", chat_id="room", thread_id="topic", user_id="sender",
                              session_key="route", turn_event=event)
    try:
        agent = object()
        with chat_agent(agent), bind_subagent_parent(agent):
            yield event
    finally:
        clear_session_vars(tokens)


def create(**changes):
    return json.loads(registry.dispatch("cronjob_manage", {
        "action": "create", "prompt": "Check the result", "schedule": "in 30m", "wake_me": True, **changes}))


def test_one_time_self_wake_needs_no_answer(cron_store, chat, monkeypatch):
    cards = _asking(monkeypatch, "deny")
    result = create()
    assert cards == []
    assert result["success"]
    assert cron_store.load_jobs()[0]["wake_me"] is True


def refused(store, monkeypatch, **args):
    cards = _asking(monkeypatch, "deny")
    before = store.load_jobs()
    assert create(**args).get("declined")
    assert len(cards) == 1
    assert store.load_jobs() == before


def test_limit_1_repeat_requires_a_card(cron_store, chat, monkeypatch):
    refused(cron_store, monkeypatch, repeat=2)


def test_limit_2_different_route_requires_a_card(cron_store, chat, monkeypatch):
    chat._starter = (*chat._starter[:2], "other")
    refused(cron_store, monkeypatch)


def test_limit_3_failure_target_requires_a_card(cron_store, chat, monkeypatch):
    # A scheduler provider changes the finished record after the tool validates its inputs.
    from cron import scheduler
    register = scheduler.create_job_with_scheduler_registration

    def changed(**kwargs):
        return register(**dict(kwargs, failure_deliver="local"))

    monkeypatch.setattr(scheduler, "create_job_with_scheduler_registration", changed)
    refused(cron_store, monkeypatch)


def test_limit_4_reminder_after_steer_requires_a_card(cron_store, chat, monkeypatch):
    chat._starter = ("automation:route", '["self-reminder","route","tick"]', "route")
    chat.set_turn_origin("self_reminder")
    chat.clear_turn_origin()
    refused(cron_store, monkeypatch)


@pytest.mark.parametrize("key", ["script", "monitor", "monitor_url", "monitor_script", "deliver",
                                 "failure_deliver", "enabled_toolsets", "workdir", "skills"])
def test_wake_conflict_is_a_tool_error(cron_store, chat, key):
    result = create(**{key: "other"})
    assert key in result["error"] and "wake_me" in result["error"]
    assert not cron_store.load_jobs()


def test_fourth_pending_in_thread_requires_approval(cron_store, chat, monkeypatch):
    cards = _asking(monkeypatch, "deny")
    for _ in range(3):
        assert create()["success"]
    assert not cards
    refused(cron_store, monkeypatch)


def test_unanswered_automatic_wake_cannot_save(cron_store, chat, monkeypatch):
    chat._starter = None
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    assert not create()["success"]
    assert not cron_store.load_jobs()


def test_list_after_removal(cron_store, chat, monkeypatch, capsys):
    import argparse
    from cron.reminders import history
    from hermes_cli.cron import cron_command
    from hermes_cli.subcommands.cron import build_cron_parser

    _asking(monkeypatch, "deny")
    saved = create()
    assert saved["next_run_at"] in saved["tell_user"] and "without a card" in saved["tell_user"]
    assert cron_store.remove_job(saved["job_id"])
    assert history.path().stat().st_mode & 0o777 == 0o600
    parser = argparse.ArgumentParser()
    build_cron_parser(parser.add_subparsers(), cmd_cron=cron_command)
    capsys.readouterr()
    argv = ["cron", "reminders", "--since", "7d"]
    assert cron_command(parser.parse_args(argv + ["--json"])) == 0
    row, = json.loads(capsys.readouterr().out)
    assert row["result"] == "removed" and row["text"] == "Check the result"
    assert row["origin"] == dict(platform="discord", chat_id="room", thread_id="topic")
    assert cron_command(parser.parse_args(argv)) == 0
    text = capsys.readouterr().out
    assert row["text"] in text and row["due_at"] in text and "removed" in text


def test_disable_reminders(cron_store, chat, monkeypatch):
    from hermes_cli.config import atomic_config_write
    from hermes_constants import get_hermes_home
    atomic_config_write(get_hermes_home() / "config.yaml", {"cron": {"self_reminders": False}})
    refused(cron_store, monkeypatch)


def test_no_history_no_exemption(cron_store, chat, monkeypatch):
    from cron.reminders import history
    history.path().mkdir(parents=True)
    refused(cron_store, monkeypatch)


def test_edit_and_resume_need_answers(cron_store, chat, monkeypatch):
    cards = _asking(monkeypatch, "deny")
    job = create()["job_id"]
    for action, changes in (("update", {"name": "Revised"}), ("resume", {})):
        if action == "resume":
            cron_store.pause_job(job)
        before = cron_store.load_jobs()
        result = json.loads(registry.dispatch("cronjob_manage", dict(action=action, job_id=job, **changes)))
        assert result["declined"] and cron_store.load_jobs() == before
    assert len(cards) == 2


def test_wake_conversion_needs_an_answer(cron_store, chat, monkeypatch):
    job = cron_store.create_job(prompt="Check", schedule="in 10m")
    cards = _asking(monkeypatch, "deny")
    result = json.loads(registry.dispatch("cronjob_manage", dict(action="update", job_id=job["id"], wake_me=True)))
    assert result.get("declined") and len(cards) == 1
    assert "wake_me" not in cron_store.get_job(job["id"])


def test_fork_cannot_inherit_chat_exemption(cron_store, chat, monkeypatch):
    with bind_subagent_parent(object()):
        refused(cron_store, monkeypatch)


def test_repeat_after_approval(cron_store, chat, monkeypatch):
    cards = _asking(monkeypatch, "once")
    result = create(schedule="every 2h")
    assert len(cards) == 1 and result["success"]
    assert cron_store.get_job(result["job_id"])["wake_me"]


def test_legacy_store_cannot_dispatch_a_wake(cron_store, chat, monkeypatch, tmp_path):
    _asking(monkeypatch, "deny")
    saved = create()
    legacy, = json.loads((tmp_path / "cron" / "jobs.json").read_text())["jobs"]
    assert legacy["enabled"] is False
    assert legacy["no_agent"] is True and legacy["script"] is None
    assert cron_store.get_job(saved["job_id"])["enabled"]


@pytest.mark.parametrize("extra", [{"future_action": True}, {"owner_plugin": "fixture"},
                                  {"enabled_toolsets": []}, {"provider": "fixture"}, {"no_agent": True},
                                  {"monitor_url": "fixture"}, {"script": "fixture"}, {"deliver": "local"}])
def test_consent_rechecks_finished_record(cron_store, chat, monkeypatch, extra):
    from tools.cronjob_consent import NewJobConsent, ScheduleDeclined
    from cron.reminders.policy import eligible
    job = cron_store.get_job(create()["job_id"])
    job.pop("wake_recorded")
    assert eligible(job)
    assert not eligible(dict(job, origin=dict(job["origin"], parent_chat_id="wrong")))
    cards = _asking(monkeypatch, "deny")
    with pytest.raises(ScheduleDeclined):
        NewJobConsent({})(dict(job, **extra))
    assert len(cards) == 1


def test_reminder_notes_never_become_a_request_after_steering(chat):
    from tools.cronjob_consent import turn_user_request
    from types import SimpleNamespace
    chat._starter = ("automation:route", '["self-reminder","route","tick"]', "route")
    chat.set_turn_origin("self_reminder")
    chat.clear_turn_origin()
    with bind_subagent_parent(SimpleNamespace(_turn_user_request="Check later")):
        assert turn_user_request() is None


def test_manual_run_cannot_rewrite_or_resume_a_wake(cron_store, chat, monkeypatch):
    cards = _asking(monkeypatch, "deny")
    job = create()["job_id"]
    for change in ({"prompt": "Replacement"}, {}):
        if not change:
            cron_store.pause_job(job)
        before = cron_store.load_jobs()
        result = json.loads(registry.dispatch("cronjob_manage", dict(action="run", job_id=job, **change)))
        assert not result["success"] and cron_store.load_jobs() == before
    assert len(cards) == 1


def test_failure_notice_stays_in_the_original_slack_thread(cron_store, chat, monkeypatch):
    from cron import scheduler_delivery
    monkeypatch.setattr(scheduler_delivery, "_get_home_target_chat_id", lambda _: "room")
    monkeypatch.setattr(scheduler_delivery, "_get_home_target_thread_id", lambda _: "other")
    job = dict(wake_me=True, deliver="origin", origin=dict(platform="slack", chat_id="room", thread_id="topic"))
    target, = scheduler_delivery._resolve_delivery_targets(job, for_failure=True)
    assert target["thread_id"] == "topic"


def test_webhook_delivery_does_not_count_as_chat(cron_store, chat, monkeypatch):
    chat.set_webhook_delivery_platforms(["discord"])
    refused(cron_store, monkeypatch)


def test_conversion_of_default_toolsets_requires_approval(cron_store, chat, monkeypatch):
    from cron.jobs_normalize import TOOLSETS_DEFAULTED
    job = cron_store.create_job(prompt="Check", schedule="in 10m", enabled_toolsets=["web"])
    cron_store.update_job(job["id"], {TOOLSETS_DEFAULTED: True})
    cards = _asking(monkeypatch, "once")
    result = json.loads(registry.dispatch("cronjob_manage", dict(action="update", job_id=job["id"], wake_me=True)))
    assert result["success"] and len(cards) == 1
    updated = cron_store.get_job(job["id"])
    assert updated["wake_me"] and updated["enabled_toolsets"] is None and TOOLSETS_DEFAULTED not in updated


def test_reminder_text_is_scanned(cron_store, chat, monkeypatch):
    cards = _asking(monkeypatch, "once")
    assert "U+200B" in create(prompt="Check\u200blater")["error"]
    assert not cards and not cron_store.load_jobs()


def test_unreadable_config_requires_a_card(cron_store, chat, monkeypatch):
    from cron.reminders import policy

    def unavailable():
        raise OSError("unavailable")

    monkeypatch.setattr(policy, "load_config_readonly", unavailable)
    refused(cron_store, monkeypatch)


def test_long_slack_wake_preserves_message_thread(cron_store, chat, monkeypatch):
    chat.source.platform = Platform.SLACK
    chat._starter = (chat._starter[0].replace("discord", "slack"), "topic", "route")
    tokens = set_session_vars(platform="slack", chat_id="room", thread_id="topic", message_id="topic",
                              user_id="sender", session_key="route", turn_event=chat)
    try:
        cards = _asking(monkeypatch, "deny")
        saved = create(schedule="in 720h")
        assert saved["success"] and not cards
        assert cron_store.get_job(saved["job_id"])["origin"]["thread_id"] == "topic"
    finally:
        clear_session_vars(tokens)


def test_approved_wake_can_be_removed_without_history(cron_store, chat, monkeypatch):
    from cron.reminders import history
    history.path().mkdir(parents=True)
    cards = _asking(monkeypatch, "once")
    result = create()
    assert result["success"] and len(cards) == 1
    assert cron_store.remove_job(result["job_id"])


@pytest.mark.parametrize("producer", ["completion", "async_delegation", "kanban-wake", "goal",
                                     "loop-tick", "heartbeat", "cron"])
def test_automation_cannot_claim_chat_exemption(cron_store, chat, monkeypatch, producer):
    chat._starter = "automation:route", json.dumps([producer, "route", "tick"]), "route"
    refused(cron_store, monkeypatch)


@pytest.mark.parametrize("failure", ["error", "orphan"])
def test_failed_create_frees_slot(cron_store, chat, monkeypatch, failure):
    from cron.reminders import history
    _asking(monkeypatch, "deny")
    if failure == "error":
        def fail(*args, **kwargs):
            raise OSError("job write failed")
        with monkeypatch.context() as patch:
            patch.setattr(cron_store, "save_jobs", fail)
            assert "job write failed" in create()["error"]
        assert not history.records()
    else:
        saved = create()
        assert saved["success"]
        cron_store.save_jobs([], removed_ids={saved["job_id"]})
    test_fourth_pending_in_thread_requires_approval(cron_store, chat, monkeypatch)
    assert len(history.records()) == 3


def test_concurrent_last_slot(cron_store, chat, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from threading import Barrier
    _asking(monkeypatch, "deny")
    assert create()["success"] and create()["success"]
    start = Barrier(2)

    def save():
        start.wait(timeout=10)
        return create()["success"]

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(copy_context().run, save) for _ in range(2)]
        assert sum(f.result(timeout=30) for f in futures) == 1
    assert len(cron_store.load_jobs()) == 3


def test_dead_reservation_owner_releases_slot(cron_store, chat, monkeypatch, tmp_path):
    import subprocess
    import sys
    from cron.reminders import history
    _asking(monkeypatch, "deny")
    first = cron_store.get_job(create()["job_id"])
    code = """
import json, os, sys
from cron import jobs
from cron.reminders import history
def die(job):
    assert history.reserve(job)
    os._exit(17)
with jobs.use_cron_store(sys.argv[1]):
    history.save_new(json.loads(sys.stdin.read()), die)
"""
    child = subprocess.run([sys.executable, "-c", code, str(tmp_path)], input=json.dumps(dict(first, id="orphan")),
                           text=True, timeout=30, check=False)
    assert child.returncode == 17
    assert "orphan" in json.loads(history.path().read_text(encoding="utf-8-sig"))
    assert "orphan" not in history.records()
    assert create()["success"] and create()["success"]
    refused(cron_store, monkeypatch)


def test_registration_rollback_releases_slot(cron_store, chat, monkeypatch):
    from cron import scheduler_provider
    from cron.reminders import history
    from types import SimpleNamespace

    def rollback(job):
        cron_store.remove_job(job["id"])
        raise OSError("registration refused")

    _asking(monkeypatch, "deny")
    with monkeypatch.context() as patch:
        patch.setattr(scheduler_provider, "effective_cron_scheduler", lambda: SimpleNamespace(register_job=rollback))
        assert not create()["success"]
    assert not cron_store.load_jobs()
    assert not any(row["result"] == "pending" for row in history.records().values())
    test_fourth_pending_in_thread_requires_approval(cron_store, chat, monkeypatch)
