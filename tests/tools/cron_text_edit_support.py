"""Shared fixtures of the tests for an agent's text-only edit of its own cleared job."""

import json
import os
from types import SimpleNamespace

from cron.text_edits.clearance import read_trusted_file
from tools.cronjob_tools import cronjob
from tools.registry import registry

_NOT_FORWARDED = {"model", "provider", "base_url", "reasoning_effort", "interpreter"}


def clear_jobs(tmp_path, monkeypatch, *jobs, **changed):
    """Put *jobs* on a clearance list this test user may write. The read is the real one; only the owner it trusts
    and the folder it starts from are the test's."""
    from cron.jobs import _current_cron_store
    from cron.text_edits import clearance
    top = tmp_path / "root"
    (top / "hermes").mkdir(parents=True, exist_ok=True)
    top.chmod(0o755), (top / "hermes").chmod(0o755)
    listed = top / "hermes" / "cron-text-clearance.json"
    entries = [{**entry, **changed} for entry in clearance.list_entries(_current_cron_store().jobs_file, list(jobs))]
    listed.write_text(json.dumps({"version": 1, "entries": entries}), encoding="utf-8")
    listed.chmod(0o644)
    monkeypatch.setattr(clearance, "CLEARANCE_FILE", listed)
    monkeypatch.setattr(clearance, "read_trusted_file", lambda path: read_trusted_file(path, owner=os.geteuid(), top=top))
    return listed


def guardian(monkeypatch, answer, finish="stop", during=None):
    """The model behind the guardian answers *answer* (raised when it is an exception). Returns its requests."""
    asked = []

    def call(**request):
        asked.append(request)
        if during:
            during()
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer), finish_reason=finish)])
    monkeypatch.setattr("agent.auxiliary_client.call_llm", call)
    return asked


def update(job, **args):
    """The agent's ``cronjob_manage`` update. Its handler drops the arguments an agent may not set (``model``,
    ``base_url`` ...), so an edit with one of those goes in right behind it, as if a later version forwarded it."""
    call = {"action": "update", "job_id": job["id"], **args}
    if _NOT_FORWARDED & args.keys():
        return json.loads(cronjob(**call, approve=True, raw_args=call))
    return json.loads(registry.dispatch("cronjob_manage", call))
