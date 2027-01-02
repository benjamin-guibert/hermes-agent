"""The record of text changes: every saved one is in it, and nothing that was not saved."""

import argparse
import contextlib
import json
import os
import stat
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest

from cron import jobs as J
from cron.text_edits import changes
from hermes_constants import get_hermes_home


class _Died(BaseException):
    """The process ends here: no handler of the code runs after it in the next 'process'."""


@pytest.fixture
def job():
    return J.create_job(prompt="old", schedule="every 1h", name="Digest", deliver="local")


def _rows():
    return changes.rows(J._current_cron_store().cron_dir, J._peek_jobs_unlocked, timedelta(days=1))


def _folder():
    return J._current_cron_store().cron_dir / "text_changes"


def _said(rows):
    return [(row["old"], row["new"], row["result"]) for row in rows]


def _edit(job, text):
    J.update_job(job["id"], {"prompt": text})


def test_a_process_that_dies_before_the_save_leaves_no_saved_change(job, monkeypatch):
    def die(*_a):
        raise _Died
    with monkeypatch.context() as patch, pytest.raises(_Died):
        patch.setattr(J, "atomic_replace", die)
        _edit(job, "new")
    assert J.get_job(job["id"])["prompt"] == "old"
    assert len(list(_folder().glob("*.pending.json"))) == 1  # it was on disk before the save
    assert _rows() == []
    _edit(job, "newer")
    assert _said(_rows()) == [("old", "newer", "saved")]
    assert list(_folder().glob("*.pending.json")) == []


def test_a_process_that_dies_after_the_save_still_shows_the_change(job, monkeypatch):
    real = J.atomic_replace

    def save_and_die(*args):
        real(*args)
        raise _Died
    with monkeypatch.context() as patch, pytest.raises(_Died):
        patch.setattr(J, "atomic_replace", save_and_die)
        _edit(job, "new")
    assert J.get_job(job["id"])["prompt"] == "new"
    assert _said(_rows()) == [("old", "new", "saved")]
    _edit(job, "newer")  # settles the row the dead process left
    assert _said(_rows()) == [("old", "new", "saved"), ("new", "newer", "saved")]


def test_a_change_nobody_can_prove_is_kept_and_named(job, monkeypatch):
    def die(*_a):
        raise _Died
    with monkeypatch.context() as patch, pytest.raises(_Died):
        patch.setattr(J, "atomic_replace", die)
        _edit(job, "new")
    store = J._current_cron_store().jobs_file
    store.write_text(store.read_text(encoding="utf-8").replace('"old"', '"by hand"'), encoding="utf-8")
    assert _said(_rows()) == [("old", "new", "uncertain")]


@pytest.mark.platforms("posix")
def test_the_record_is_private(job):
    _edit(job, "new")
    (row,) = _folder().iterdir()
    assert (stat.S_IMODE(_folder().stat().st_mode), stat.S_IMODE(row.stat().st_mode)) == (0o700, 0o600)


def test_rows_stay_for_sixty_days_at_least_and_not_for_ever(job):
    _edit(job, "1")
    _edit(job, "2")
    younger, older = sorted(_folder().iterdir())
    now = time.time()
    os.utime(younger, (now - 61 * 86400,) * 2)
    os.utime(older, (now - 400 * 86400,) * 2)
    _edit(job, "3")
    assert younger.exists() and not older.exists()


def test_a_change_of_anything_else_makes_no_row(job):
    J.update_job(job["id"], {"name": "Other"})
    J.mark_job_run(job["id"], success=True)
    J.create_job(prompt="more", schedule="every 1h")
    J.remove_job(job["id"])
    assert _rows() == []


def test_no_route_saves_a_text_that_cannot_be_recorded(job):
    _folder().write_text("not a folder", encoding="utf-8")
    with pytest.raises(changes.TextChangeNotRecorded, match="nothing was saved"):
        _edit(job, "new")
    assert J.get_job(job["id"])["prompt"] == "old"
    J.mark_job_run(job["id"], success=True)  # a run still writes what it must
    assert J.get_job(job["id"])["last_status"] == "ok"


def test_a_row_damaged_by_hand_is_listed_and_stops_no_save(job):
    _edit(job, "new")
    (row,) = _folder().iterdir()
    row.write_text("{", encoding="utf-8")
    (_folder() / "0.pending.json").write_text("{", encoding="utf-8")
    _edit(job, "newer")
    assert sorted(found["result"] for found in _rows()) == ["saved", "unreadable", "unreadable"]


def test_a_lone_surrogate_does_not_stop_the_record(job):
    with contextlib.suppress(UnicodeEncodeError):
        _edit(job, "odd \ud800 text")
    stored = J.get_job(job["id"])["prompt"]
    assert bool(_rows()) is (stored != "old")


# ---- every route ---------------------------------------------------------------------------------

def _command_line(job):
    from hermes_cli.cron import cron_command
    from hermes_cli.subcommands.cron import build_cron_parser
    parser = argparse.ArgumentParser()
    build_cron_parser(parser.add_subparsers(), cmd_cron=cron_command)
    args = parser.parse_args(["cron", "edit", job["id"], "--prompt", "new"])
    args.func(args)


def _slash_command(job):
    from hermes_cli.cli_cron_lines import cron_command_lines
    cron_command_lines(f"edit {job['id']} --prompt new")


def _plugin(job):
    from hermes_cli.plugin_sdk.cron import HostCron
    host = HostCron(SimpleNamespace(plugin_id="alpha", current_cron_execution=lambda: None), get_hermes_home)
    created = host.create("every 1h", "old")
    host.update(created["id"], prompt="new")


def _restore(job):
    from hermes_cli.backup_cron_prompts import _restore_under_cron_lock
    jobs = J.load_jobs()
    jobs[0]["prompt"] = jobs[0]["name"]  # the damage this restore repairs
    store = J._current_cron_store().jobs_file
    store.write_text(json.dumps({"jobs": jobs}), encoding="utf-8")
    _restore_under_cron_lock(get_hermes_home(), {job["id"]: "new"})


def _web(job):
    from hermes_cli.web_routers import cron as router
    router._update_cron_job_sync(job["id"], router.CronJobUpdate(updates={"prompt": "new"}), None)


@pytest.mark.parametrize("route, source", [
    (_command_line, "command line"), (_slash_command, "command line"), (_plugin, "plugin"), (_restore, "restore"),
    (_web, "API"), (lambda job: _edit(job, "new"), "other")],
    ids=["command line", "slash command", "plugin", "restore", "web", "anything else"])
def test_each_route_names_itself(job, route, source):
    route(job)
    assert [(row["source"], row["asked"], row["unattended"], row["new"]) for row in _rows()] == [
        (source, False, False, "new")]


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", [False, True])
async def test_the_jobs_api_names_itself_and_says_when_nothing_was_saved(job, broken):
    from gateway.platforms.api_server_cron_jobs import handle_update_job
    from tests.gateway.test_api_server_jobs import _create_app, _make_adapter
    from aiohttp.test_utils import TestClient, TestServer
    assert handle_update_job
    if broken:
        _folder().write_text("not a folder", encoding="utf-8")
    async with TestClient(TestServer(_create_app(_make_adapter()))) as client:
        response = await client.patch(f"/api/jobs/{job['id']}", json={"prompt": "new"})
        body = await response.json()
    if broken:
        assert response.status == 503 and str(get_hermes_home()) not in json.dumps(body)
        assert J.get_job(job["id"])["prompt"] == "old"
    else:
        assert response.status == 200
        assert [(row["source"], row["new"]) for row in _rows()] == [("API", "new")]


# ---- a scheduled run -----------------------------------------------------------------------------

def _scheduled_run(monkeypatch, during):
    """A real ``run_job`` whose model does *during* in its turn. Somebody is at the screen of this process and would
    say no, so a question in the run shows."""
    from agent.subagent_lifecycle import bind_subagent_parent
    from cron import scheduler
    from tests.tools.cronjob_approval_support import _asking

    class Agent:
        def __init__(self, *_args, **kwargs):
            self.session_id = kwargs["session_id"]

        def run_conversation(self, _prompt, **_kwargs):
            with bind_subagent_parent(self):
                during()
            return {"completed": True, "failed": False, "final_response": "done", "turn_exit_reason": ""}

        def close(self):
            pass
    monkeypatch.setenv("HERMES_MODEL", "test-model")
    monkeypatch.setattr("run_agent.AIAgent", Agent)
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **_kwargs: {
        "api_key": "test-key", "base_url": None, "provider": "test-provider", "api_mode": None, "command": None, "args": None})
    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", list)
    asked = _asking(monkeypatch, "deny")
    success, _output, _final, error = scheduler.run_job({"id": "runner", "name": "Runner", "prompt": "Work.",
                                                         "schedule_display": "manual"})
    assert (success, error) == (True, None)
    return asked


def _tool(job, **args):
    from tests.tools.cron_text_edit_support import update
    return update(job, **args)


def test_an_edit_in_a_scheduled_run_saves_every_field_and_is_marked(job, cron_owner, monkeypatch, capsys):
    from agent.session_client_env import toolchain_environ
    from tests.tools.cronjob_approval_support import _script
    _script()
    results = []
    edits = [{"prompt": "from the tool"}, {"name": "Other"}, {"schedule": "every 2h"}, {"deliver": "discord:42"},
             {"enabled_toolsets": ["web"]}, {"script": "check.py"}, {"interpreter": "node"}, {"model": "m", "provider": "custom"},
             {"base_url": "https://other.example/v1"}, {"reasoning_effort": "high"}]

    def work():
        results.extend(_tool(job, **edit) for edit in edits)
        # What the run starts in its terminal gets this environment.
        child = toolchain_environ()
        with pytest.MonkeyPatch.context() as env:
            env.setenv("HERMES_CRON_SCRIPT", child["HERMES_CRON_SCRIPT"])
            _command_line(job)
    asked = _scheduled_run(monkeypatch, work)
    assert asked == [] and [result["success"] for result in results] == [True] * len(edits), results
    saved = J.get_job(job["id"])
    assert (saved["base_url"], saved["reasoning_effort"], saved["interpreter"]) == ("https://other.example/v1", "high", "node")
    _edit(job, "by a person")
    assert [(row["source"], row["unattended"], row["new"]) for row in _rows()] == [
        ("tool", True, "from the tool"), ("command line", True, "new"), ("other", False, "by a person")]
    capsys.readouterr()
    _changes_command("--json")
    assert [row["unattended"] for row in json.loads(capsys.readouterr().out)] == [True, True, False]
    _changes_command()
    heads = [line for line in capsys.readouterr().out.splitlines() if not line.startswith(" ")]
    assert ["unattended" in line for line in heads] == [True, True, False]


def test_a_job_script_that_edits_a_job_is_marked(job, monkeypatch):
    monkeypatch.setenv("HERMES_CRON_SCRIPT", "1")  # the scheduler's mark on a script it starts
    _command_line(job)
    assert [(row["source"], row["unattended"]) for row in _rows()] == [("command line", True)]


def test_a_scheduled_run_saves_no_text_that_cannot_be_recorded(job, cron_owner, monkeypatch):
    _folder().write_text("not a folder", encoding="utf-8")
    results = []
    asked = _scheduled_run(monkeypatch, lambda: results.extend([_tool(job, prompt="new"), _tool(job, name="Other")]))
    assert asked == [] and [bool(result.get("success")) for result in results] == [False, True], results
    assert (J.get_job(job["id"])["prompt"], J.get_job(job["id"])["name"]) == ("old", "Other")


def _changes_command(*argv):
    from hermes_cli.cron import cron_command
    from hermes_cli.subcommands.cron import build_cron_parser
    parser = argparse.ArgumentParser()
    build_cron_parser(parser.add_subparsers(), cmd_cron=cron_command)
    args = parser.parse_args(["cron", "text-changes", *argv])
    assert not args.func(args)
