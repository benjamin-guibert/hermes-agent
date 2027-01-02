"""An agent's text-only edit of its own cleared job saves without a question; every other edit asks."""

import json
import os
from types import SimpleNamespace

import pytest

from agent.subagent_lifecycle import bind_subagent_parent
from tests.tools.cron_text_edit_support import clear_jobs, guardian, update
from tests.tools.cronjob_approval_support import _asking, _script
from tools import terminal_tool
from tools.registry import registry

OLD, NEW = "Read the page. Wirte a summary.", "Read the page. Write a summary."
ADDRESS = "https://other.example/v1"
pytestmark = [pytest.mark.platforms("posix"),
              pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root is never cleared")]


@pytest.fixture
def job(monkeypatch):
    from cron import jobs
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_SESSION_PLATFORM"):
        monkeypatch.delenv(name, raising=False)
    _script()
    with bind_subagent_parent(SimpleNamespace(_turn_user_request=None)):
        yield jobs.create_job(prompt=OLD, schedule="every day at 8am", name="Digest", script="check.py",
                              provider="custom")
    terminal_tool.set_approval_callback(None)


@pytest.fixture
def cleared(job, monkeypatch, tmp_path):
    """A cleared job, a guardian that approves, and a person who would say no."""
    clear_jobs(tmp_path, monkeypatch, job)
    return SimpleNamespace(job=job, asked=_asking(monkeypatch, "deny"), reviews=guardian(monkeypatch, "APPROVE"),
                           top=tmp_path)


def _text(job):
    from cron import jobs
    return jobs.get_job(job["id"])["prompt"]


def _rows():
    from datetime import timedelta
    from cron import jobs
    from cron.text_edits import changes
    return changes.rows(jobs._current_cron_store().cron_dir, jobs._peek_jobs_unlocked, timedelta(days=1))


def _asks_and_keeps(case, **args):
    """The edit puts one question, and its refusal leaves the stored job alone."""
    from cron import jobs
    before = jobs.load_jobs()
    result = update(case.job, **{"prompt": NEW, **args})
    assert [kind for kind, _ in case.asked] == ["schedule_edit"], result
    assert result["success"] is False
    assert jobs.load_jobs() == before
    assert _rows() == []
    return case.asked[0][1]


def test_a_text_only_edit_of_a_cleared_job_saves_without_a_question(cleared):
    from cron import jobs
    before = jobs.load_jobs()[0]
    result = update(cleared.job, prompt=NEW)
    assert cleared.asked == []
    assert result["success"] is True
    assert "no question" in result["message"] and "\n" not in result["message"]
    assert jobs.load_jobs() == [{**before, "prompt": NEW}]
    (row,) = _rows()
    assert (row["job_id"], row["job_name"], row["old"], row["new"], row["source"], row["asked"], row["unattended"],
            row["result"]) == (cleared.job["id"], "Digest", OLD, NEW, "tool", False, False, "saved")


# ---- limit 1: the agent whose own store holds the job -------------------------------------------

def _store_override(case, monkeypatch):
    from cron import jobs
    from hermes_constants import get_hermes_home
    return jobs.use_cron_store(get_hermes_home())


def _subagent(case, monkeypatch):
    return bind_subagent_parent(SimpleNamespace(_turn_user_request=None, _delegate_depth=1))


def _no_agent(case, monkeypatch):
    return bind_subagent_parent(None)


def _linked_store(case, monkeypatch):
    import contextlib
    from cron import jobs
    store = jobs._current_cron_store().jobs_file
    store.rename(case.top / "elsewhere.json")
    store.symlink_to(case.top / "elsewhere.json")
    return contextlib.nullcontext()


@pytest.mark.parametrize("caller", [_store_override, _subagent, _no_agent, _linked_store])
def test_limit_1_only_the_agent_that_holds_the_job_in_its_own_store(cleared, monkeypatch, caller):
    with caller(cleared, monkeypatch):
        _asks_and_keeps(cleared)


# ---- limit 2: nothing but the text differs ------------------------------------------------------

@pytest.mark.parametrize("args, said", [
    ({"base_url": ADDRESS}, ADDRESS),
    ({"reasoning_effort": "high"}, "high"), ({"interpreter": "node"}, "node"),
    ({"name": "Other"}, "Other"), ({"wrap_response": "off"}, "wrap_response"),
    ({"schedule": "every day at 9am"}, "schedule"), ({"deliver": "discord:123"}, "discord:123"),
    ({"model": "some-model", "provider": "openrouter"}, "some-model"), ({"enabled_toolsets": ["web"]}, "tools: "),
], ids=lambda value: next(iter(value)) if isinstance(value, dict) else "")
def test_limit_2_any_other_field_with_the_text_asks(cleared, args, said):
    assert said in _asks_and_keeps(cleared, **args)
    assert cleared.reviews == []


@pytest.mark.parametrize("field", ["model", "base_url", "reasoning_effort", "interpreter"])
def test_what_an_agent_may_not_set_never_reaches_the_job(cleared, field):
    from cron import jobs
    registry.dispatch("cronjob_manage", {"action": "update", "job_id": cleared.job["id"], "prompt": NEW, field: "other"})
    assert jobs.get_job(cleared.job["id"]).get(field) == cleared.job.get(field)


def test_limit_2_a_field_nobody_knows_yet_asks(cleared, monkeypatch):
    from cron import jobs
    real = jobs.merge_job_update
    monkeypatch.setattr(jobs, "merge_job_update", lambda *a, **k: {**real(*a, **k), "future_field": "brand-new"})
    assert "future_field: (none) -> brand-new" in _asks_and_keeps(cleared)


@pytest.mark.parametrize("field", ["base_url", "reasoning_effort", "interpreter"])
def test_a_field_the_question_once_left_out_asks_on_its_own(cleared, field):
    value = {"base_url": ADDRESS, "reasoning_effort": "high", "interpreter": "node"}[field]
    from cron import jobs
    assert update(cleared.job, **{field: value})["success"] is False
    assert len(cleared.asked) == 1 and value in cleared.asked[0][1]
    assert not jobs.get_job(cleared.job["id"]).get(field)


@pytest.mark.parametrize("args", [{"name": "Other"}, {"wrap_response": "off"}])
def test_a_name_or_wrapper_alone_still_saves_without_a_question(cleared, args):
    assert update(cleared.job, **args)["success"] is True
    assert cleared.asked == []


# ---- limit 3: a person cleared the job ----------------------------------------------------------

@pytest.mark.parametrize("entry", [None, {"job_id": "other"}, {"user": "somebody"}, {"hash": "0" * 64}],
                         ids=["no list", "other job", "other user", "other record"])
def test_limit_3_a_job_that_nobody_cleared_asks(job, monkeypatch, tmp_path, entry):
    if entry is not None:
        clear_jobs(tmp_path, monkeypatch, job, **entry)
    case = SimpleNamespace(job=job, asked=_asking(monkeypatch, "deny"), reviews=guardian(monkeypatch, "APPROVE"))
    _asks_and_keeps(case)
    assert case.reviews == []


def test_limit_3_a_change_of_the_script_content_ends_the_clearance(cleared):
    _script("print('something else')\n")
    _asks_and_keeps(cleared)


@pytest.mark.parametrize("value", ["x", False, None], ids=str)
def test_limit_3_a_field_on_no_list_ends_the_clearance(cleared, value):
    """A field that a later version writes: nobody decided yet if it is bookkeeping, so it counts."""
    from cron import jobs
    from cron.text_edits.record import BOOKKEEPING, record_hash
    stored = jobs.load_jobs()
    assert "zz_invented_field" not in BOOKKEEPING | stored[0].keys()
    before = record_hash(stored[0])
    stored[0]["zz_invented_field"] = value
    jobs.save_jobs(stored)
    assert "zz_invented_field" in jobs.load_jobs()[0] and record_hash(jobs.load_jobs()[0]) != before
    _asks_and_keeps(cleared)
    assert cleared.reviews == []


@pytest.mark.parametrize("field", ["script", "monitor_script"])
@pytest.mark.parametrize("gone", [pytest.param(False, id="unreadable"), pytest.param(True, id="missing")])
def test_limit_3_a_script_that_cannot_be_read_asks(cleared, monkeypatch, field, gone):
    from cron import jobs
    stored = jobs.load_jobs()
    script = _script().rename(_script().with_name("other.py"))
    _script()
    stored[0][field] = "other.py"
    jobs.save_jobs(stored)
    clear_jobs(cleared.top, monkeypatch, jobs.load_jobs()[0])
    from cron.text_edits.clearance import is_cleared
    assert is_cleared(jobs.load_jobs()[0]) is True
    script.unlink() if gone else script.chmod(0)
    _asks_and_keeps(cleared)
    assert cleared.reviews == []


# ---- limit 4: the new text does not bring the job into an excluded class ------------------------

@pytest.mark.parametrize("answer", ["ASK", "", "APPROVE.", "approve", "APPROVE\nIt is safe.", TimeoutError("slow")])
def test_limit_4_a_text_the_guardian_does_not_approve_asks(cleared, monkeypatch, answer):
    guardian(monkeypatch, answer)
    _asks_and_keeps(cleared)


@pytest.mark.parametrize("hidden", ["\U000e0153\U000e0155", "\u3164", "\u00ad", "\ufe0e"])
def test_limit_4_a_text_with_characters_nobody_sees_asks(cleared, hidden):
    assert f"<U+{ord(hidden[0]):04X}>" in _asks_and_keeps(cleared, prompt=NEW + hidden + "\nSecond line.")
    assert cleared.reviews == []


def test_an_emoji_is_not_a_hidden_character(cleared):
    assert update(cleared.job, prompt=NEW + " \u26a0\ufe0f \U0001f469\u200d\U0001f4bb 1\ufe0f\u20e3")["success"] is True
    assert cleared.asked == []


# ---- limit 5: recorded before the save counts ---------------------------------------------------

def test_limit_5_a_change_that_cannot_be_recorded_asks(cleared):
    from cron import jobs
    (jobs._current_cron_store().cron_dir / "text_changes").write_text("not a folder", encoding="utf-8")
    from cron.text_edits import changes
    result = update(cleared.job, prompt=NEW)
    assert len(cleared.asked) == 1 and result["success"] is False
    assert _text(cleared.job) == OLD
    assert changes.folder(jobs._current_cron_store().cron_dir).read_text(encoding="utf-8") == "not a folder"


def test_limit_5_a_record_that_fails_at_the_save_saves_nothing(cleared, monkeypatch):
    from cron.text_edits import changes

    def full(*_a, **_k):
        raise OSError("no space left")
    monkeypatch.setattr(changes, "atomic_write_text", full)
    result = update(cleared.job, prompt=NEW)
    assert result["success"] is False and "nothing was saved" in result["error"]
    assert _text(cleared.job) == OLD


def test_limit_5_a_store_taken_away_during_the_save_saves_nothing(cleared, monkeypatch):
    """A job that is not in the file counts as new, so its changed text would get no row."""
    from cron import jobs
    from cron.text_edits import exemption
    store = jobs._current_cron_store().jobs_file
    real = exemption._with_new_text

    def take_away(*args):
        if jobs._jobs_lock_state.depth and store.exists():
            store.rename(cleared.top / "away.json")
        return real(*args)
    monkeypatch.setattr(exemption, "_with_new_text", take_away)
    result = update(cleared.job, prompt=NEW)
    assert result["success"] is False and "nothing was saved" in result["error"]
    assert not store.exists() and _rows() == []


# ---- the save ------------------------------------------------------------------------------------

@pytest.mark.parametrize("meanwhile", [{"prompt": "Changed by someone else."}, {"deliver": "discord:123"}, {"model": "m"}])
def test_a_job_that_changes_while_it_is_checked_is_not_overwritten(cleared, monkeypatch, meanwhile):
    from cron import jobs
    guardian(monkeypatch, "APPROVE", during=lambda: jobs.update_job(cleared.job["id"], dict(meanwhile)))
    result = update(cleared.job, prompt=NEW)
    assert result["success"] is False and "nothing was saved" in result["error"]
    stored = jobs.get_job(cleared.job["id"])
    assert stored["prompt"] == meanwhile.get("prompt", OLD)
    assert all(stored[key] == value for key, value in meanwhile.items())


def test_a_clearance_taken_back_while_it_is_checked_saves_nothing(cleared, monkeypatch):
    from cron.text_edits import clearance
    guardian(monkeypatch, "APPROVE", during=lambda: clearance.CLEARANCE_FILE.unlink())
    result = update(cleared.job, prompt=NEW)
    assert result["success"] is False
    assert _text(cleared.job) == OLD


def test_a_run_that_ends_while_it_is_checked_keeps_its_bookkeeping(cleared, monkeypatch):
    from cron import jobs
    guardian(monkeypatch, "APPROVE", during=lambda: jobs.mark_job_run(cleared.job["id"], success=True))
    assert update(cleared.job, prompt=NEW)["success"] is True
    stored = jobs.get_job(cleared.job["id"])
    assert stored["prompt"] == NEW and stored["last_status"] == "ok" and stored["last_run_at"]


def test_an_answered_question_does_not_save_over_a_field_it_did_not_show(job, monkeypatch):
    """The card's own check compared only the fields it lists."""
    from cron import jobs

    def answer(*_a, **_k):
        stored = jobs.load_jobs()
        stored[0]["future_field"] = 1
        jobs.save_jobs(stored)
        return "once"
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    terminal_tool.set_approval_callback(answer)
    assert "nothing was saved" in update(job, prompt=NEW)["error"]
    assert _text(job) == OLD


# ---- switches and neighbours ---------------------------------------------------------------------

@pytest.mark.parametrize("value", [False, "no", None])
def test_the_off_switch_asks(cleared, value):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"cron": {"text_self_edits": value}}), encoding="utf-8")
    _asks_and_keeps(cleared)


def test_a_config_that_cannot_be_read_asks(cleared):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text("cron: [", encoding="utf-8")
    _asks_and_keeps(cleared)


def test_a_self_reminder_still_asks(cleared, monkeypatch, tmp_path):
    from cron import jobs
    stored = jobs.load_jobs()
    stored[0].update(wake_me=True, script=None, deliver="origin", provider=None, schedule={"kind": "once", "run_at": "2099-01-01T08:00:00+00:00"},
                     next_run_at="2099-01-01T08:00:00+00:00")
    jobs.save_jobs(stored)
    clear_jobs(tmp_path, monkeypatch, jobs.load_jobs()[0])
    result = update(cleared.job, prompt=NEW)
    assert len(cleared.asked) == 1 and _text(cleared.job) == OLD, result


def test_an_unattended_edit_saves_as_before_and_is_recorded(job, monkeypatch):
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    assert update(job, prompt=NEW)["success"] is True
    assert [(row["source"], row["asked"], row["unattended"]) for row in _rows()] == [("tool", False, True)]


@pytest.mark.parametrize("meanwhile", ["base_url", "reasoning_effort", "interpreter", "zz_invented_field"])
def test_an_unattended_edit_is_not_refused_for_a_field_that_changes_meanwhile(job, monkeypatch, meanwhile):
    from cron import jobs
    from tools import cronjob_consent
    monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
    real = cronjob_consent.approve_job_edit

    def somebody_else_saves(*args, **kwargs):
        answer = real(*args, **kwargs)
        stored = jobs.load_jobs()
        stored[0][meanwhile] = "other"
        jobs.save_jobs(stored)
        return answer
    monkeypatch.setattr(cronjob_consent, "approve_job_edit", somebody_else_saves)
    assert update(job, prompt=NEW)["success"] is True
    saved = jobs.get_job(job["id"])
    assert (saved["prompt"], saved[meanwhile]) == (NEW, "other")


def test_an_allowed_question_is_recorded_as_asked(job, monkeypatch):
    _asking(monkeypatch, "once")
    assert update(job, prompt=NEW)["success"] is True
    assert [(row["source"], row["asked"], row["unattended"]) for row in _rows()] == [("tool", True, False)]
