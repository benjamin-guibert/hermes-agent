"""The list of cleared jobs: which file is trusted, and what ends a clearance."""

import json
import os
import stat
import sys
from datetime import timedelta

import pytest

from cron import jobs as J
from cron import scheduler as S
from cron.text_edits import clearance
from cron.text_edits.clearance import NotTrusted, read_trusted_file
from cron.text_edits.record import record_hash
from hermes_constants import get_hermes_home

pytestmark = [pytest.mark.platforms("posix"),
              pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root can write every file")]
ON_MACOS, ELSEWHERE = "/private/etc/hermes/cron-text-clearance.json", "/etc/hermes/cron-text-clearance.json"


@pytest.fixture
def scripts():
    folder = get_hermes_home() / "scripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fire.sh").write_text("#!/bin/sh\necho fired\n", encoding="utf-8")
    return folder


@pytest.fixture
def job(scripts):
    return J.create_job(prompt="Read.", schedule="every 1h", name="Digest", script="fire.sh", no_agent=True,
                        deliver="local", repeat=5)


def _stored():
    return J.load_jobs()[0]


# ---- the file ------------------------------------------------------------------------------------

@pytest.fixture
def listed(tmp_path):
    tmp_path.chmod(0o755)
    (tmp_path / "hermes").mkdir(mode=0o755)
    path = tmp_path / "hermes" / "list.json"
    path.write_text("{}", encoding="utf-8")
    path.chmod(0o644)
    return path


def _read(path, owner=None):
    return read_trusted_file(path, owner=os.geteuid() if owner is None else owner, top=path.parents[1])


def test_a_file_only_its_owner_can_change_is_read(listed):
    assert _read(listed) == b"{}"


def _link(path):
    path.rename(path.with_name("real.json"))
    path.symlink_to("real.json")


def _linked_folder(path):
    path.parent.rename(path.parents[1] / "real")
    path.parent.symlink_to("real")


def _pipe(path):
    path.unlink()
    os.mkfifo(path, 0o644)


@pytest.mark.parametrize("change", [
    lambda path: path.chmod(0o664), lambda path: path.chmod(0o646), lambda path: path.parent.chmod(0o775),
    lambda path: path.parents[1].chmod(0o757), _link, _linked_folder, _pipe,
    lambda path: path.write_bytes(b" " * (1024 * 1024 + 1)), lambda path: path.unlink(),
], ids=["group writes", "others write", "folder", "folder above", "link", "linked folder", "pipe", "too large", "missing"])
def test_a_file_somebody_else_could_change_is_refused(listed, change):
    change(listed)
    with pytest.raises((NotTrusted, OSError)):
        _read(listed)


def test_a_file_of_another_owner_is_refused(listed):
    with pytest.raises(NotTrusted):
        _read(listed, owner=0)


@pytest.mark.parametrize("platform, path", [("darwin", ON_MACOS), ("linux", ELSEWHERE)])
def test_the_path_of_the_list_on_each_system(platform, path):
    assert str(clearance.clearance_file(platform)) == path


def test_the_list_is_read_where_etc_is_a_link(tmp_path):
    """The folders of a Mac: ``/etc`` is a link to ``/private/etc``. The path there has no link in it, and a path
    that goes through the link is still refused."""
    folder = tmp_path / "private" / "etc" / "hermes"
    folder.mkdir(parents=True)
    for each in (tmp_path, *list(folder.parents)[:2], folder):
        each.chmod(0o755)
    (tmp_path / "etc").symlink_to("private/etc")
    (folder / "cron-text-clearance.json").write_text("{}", encoding="utf-8")
    (folder / "cron-text-clearance.json").chmod(0o644)

    def read(path):
        return read_trusted_file(tmp_path / path.relative_to("/"), owner=os.geteuid(), top=tmp_path)
    with pytest.raises(OSError):
        read(clearance.clearance_file("linux"))
    assert read(clearance.clearance_file("darwin")) == b"{}"


def test_neither_config_nor_environment_moves_the_list(job, monkeypatch, tmp_path):
    """Everything an agent may write names its own list; the one in /etc still decides."""
    own = tmp_path / "list.json"
    own.write_text(json.dumps({"version": 1, "entries": clearance.list_entries(J._current_cron_store().jobs_file, [job])}),
                   encoding="utf-8")
    for name in ("HERMES_CRON_TEXT_CLEARANCE", "CRON_TEXT_CLEARANCE", "HERMES_ETC"):
        monkeypatch.setenv(name, str(own))
    (get_hermes_home() / "config.yaml").write_text(
        json.dumps({"cron": {"text_clearance": str(own), "text_self_edits": str(own)}}), encoding="utf-8")
    assert str(clearance.CLEARANCE_FILE) == (ON_MACOS if sys.platform == "darwin" else ELSEWHERE)
    try:
        assert clearance.is_cleared(job) is False
    except OSError:
        pass  # no list on this machine


@pytest.mark.parametrize("content", ["[]", "{}", '{"version": 2, "entries": []}', '{"version": 1, "entries": {}}', "{"])
def test_a_list_of_another_form_is_an_error(job, monkeypatch, content):
    monkeypatch.setattr(clearance, "read_trusted_file", lambda _path: content.encode())
    with pytest.raises(ValueError):
        clearance.is_cleared(job)


# ---- the hash ------------------------------------------------------------------------------------

def test_a_clearance_survives_runs_a_pause_and_a_new_text(job):
    cleared = record_hash(_stored())
    for minutes_ago in (2, 1):  # two occurrences: the scheduler never runs the same one twice
        stored = J.load_jobs()
        stored[0]["next_run_at"] = (J._hermes_now() - timedelta(minutes=minutes_ago)).replace(microsecond=0).isoformat()
        J.save_jobs(stored)
        assert S.tick(verbose=False) == 1
    ran = _stored()
    assert ran["last_status"] == "ok" and ran["repeat"]["completed"] == 2
    assert record_hash(ran) == cleared
    J.mark_job_run(job["id"], success=False, error="boom")
    assert record_hash(_stored()) == cleared
    J.pause_job(job["id"], reason="later")
    assert record_hash(_stored()) == cleared
    J.resume_job(job["id"])
    J.update_job(job["id"], {"prompt": "Read it twice."})
    assert record_hash(_stored()) == cleared


@pytest.mark.parametrize("change", [
    {"enabled_toolsets": ["web"]}, {"skills": ["triage"]}, {"deliver": "discord:42"}, {"failure_deliver": "discord:42"},
    {"model": "other"}, {"provider": "openrouter"}, {"base_url": "https://other.example/v1"}, {"reasoning_effort": "high"},
    {"interpreter": "node"}, {"schedule": {"kind": "interval", "minutes": 5}}, {"repeat": {"times": 6, "completed": 0}},
    {"context_from": ["other"]}, {"workdir": "/srv"}, {"no_agent": False}, {"name": "Other"}, {"wrap_response": False},
    {"monitor_url": "https://other.example"}, {"timezone": "Europe/Paris"}, {"future_field": None},
], ids=lambda change: next(iter(change)))
def test_a_clearance_ends_when_what_the_job_is_changes(job, change):
    stored = _stored()
    assert record_hash({**stored, **change}) != record_hash(stored)


@pytest.mark.parametrize("field", ["script", "monitor_script"])
def test_a_clearance_ends_with_the_content_of_a_script(job, scripts, field):
    stored = {**_stored(), field: "fire.sh"}
    cleared = record_hash(stored)
    (scripts / "fire.sh").write_text("#!/bin/sh\necho other\n", encoding="utf-8")
    assert record_hash(stored) != cleared
    (scripts / "fire.sh").unlink()
    with pytest.raises(OSError):
        record_hash(stored)


def test_a_pipe_in_place_of_a_script_ends_the_clearance_and_holds_nothing_up(job, scripts):
    (scripts / "fire.sh").unlink()
    os.mkfifo(scripts / "fire.sh")
    with pytest.raises(ValueError):
        record_hash(_stored())


# ---- the command for the person who writes the list ----------------------------------------------

def _run(capsys, *argv):
    import argparse
    from hermes_cli.cron import cron_command
    from hermes_cli.subcommands.cron import build_cron_parser
    parser = argparse.ArgumentParser()
    build_cron_parser(parser.add_subparsers(), cmd_cron=cron_command)
    args = parser.parse_args(["cron", *argv])
    code = args.func(args)
    return code, capsys.readouterr()


def test_the_command_prints_entries_that_clear_the_jobs_and_writes_nothing(job, scripts, capsys, monkeypatch):
    J.create_job(prompt="Read.", schedule="every 1h", name="Broken", script="fire.sh")
    stored = J.load_jobs()
    stored[1]["script"] = "gone.sh"
    J.save_jobs(stored)
    before = {path: path.stat().st_mtime_ns for path in get_hermes_home().rglob("*")}
    code, out = _run(capsys, "text-clearance", "--json")
    assert code == 0 and {path: path.stat().st_mtime_ns for path in get_hermes_home().rglob("*")} == before
    ready, broken = json.loads(out.out)
    assert sorted(ready) == ["cleared_at", "cleared_by", "hash", "job_id", "job_name", "user"]
    assert "hash" not in broken and "gone.sh" in broken["error"]
    monkeypatch.setattr(clearance, "read_trusted_file",
                        lambda _path: json.dumps({"version": 1, "entries": [ready, broken]}).encode())
    assert [clearance.is_cleared(stored[0])] == [True]
    code, out = _run(capsys, "text-clearance")
    assert code == 0 and ready["hash"] in out.out and f"the list is {clearance.CLEARANCE_FILE}," in out.out


# ---- the command for the person who reads the changes --------------------------------------------

def test_the_changes_of_the_last_days_are_listed(job, capsys):
    J.update_job(job["id"], {"prompt": "Read it twice."})
    code, out = _run(capsys, "text-changes", "--since", "7d", "--json")
    (row,) = json.loads(out.out)
    assert code == 0 and (row["old"], row["new"], row["job_name"], row["result"]) == ("Read.", "Read it twice.", "Digest", "saved")
    _code, out = _run(capsys, "text-changes")
    assert "- Read." in out.out and "+ Read it twice." in out.out and "Digest" in out.out
    assert _run(capsys, "text-changes", "--since", "soon")[0] == 2


def test_a_record_folder_that_cannot_be_read_is_an_error_not_an_empty_list(job, capsys):
    J.update_job(job["id"], {"prompt": "Read it twice."})
    folder = J._current_cron_store().cron_dir / "text_changes"
    folder.chmod(0)
    try:
        code, out = _run(capsys, "text-changes", "--json")
    finally:
        folder.chmod(stat.S_IRWXU)
    assert code == 1 and out.out == ""
