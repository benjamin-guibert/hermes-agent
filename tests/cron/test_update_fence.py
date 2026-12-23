"""Update refusals at the cron dispatch and admission boundaries."""
from contextlib import asynccontextmanager
from datetime import timedelta
import builtins
import os
import sys
import threading
import time

import pytest

from cron import delivery_queue, executions, incidents, jobs, scheduler
from cron.scheduler_provider import InProcessCronScheduler
from gateway.systemd_scope import GatewayChildDispatch
from hermes_cli import gateway_client, update_lock


@pytest.fixture
def notices(monkeypatch, tmp_path):
    sent = []
    monkeypatch.setattr(scheduler, "_deliver_result", lambda job, content, **kw: sent.append(content))
    monkeypatch.setattr(scheduler, "_sweep_mcp_orphans", lambda: None)
    monkeypatch.setattr(update_lock, "update_marker_path", lambda: tmp_path / "marker")
    monkeypatch.setattr(update_lock, "_default_install_root", lambda: tmp_path)
    return sent


def due_job(schedule="every 1h"):
    job = jobs.create_job(prompt="test", schedule=schedule, deliver="telegram:123")
    stored = jobs.load_jobs()
    slot = (jobs._hermes_now() - timedelta(seconds=5)).isoformat()
    stored[0]["next_run_at"] = slot
    jobs.save_jobs(stored)
    return job["id"], slot


def refuse_connect(monkeypatch, reason="update_paused", state="draining"):
    @asynccontextmanager
    async def unavailable():
        raise gateway_client.GatewayUnavailableError(f"Gateway {state}: {reason}", state, reason)
        yield

    monkeypatch.setattr(gateway_client, "connect_gateway", unavailable)


def dead_worker(monkeypatch, tmp_path, message="ImportError: cannot import name 'example'"):
    # Keep the simulated error off the command line so the live-system guard sees only a test worker.
    worker = tmp_path / "worker.py"
    worker.write_text(f"raise SystemExit({message!r})", encoding="utf-8")
    monkeypatch.setattr(
        "gateway.systemd_scope.restart_safe_gateway_child_argv",
        lambda *args, **kwargs: GatewayChildDispatch("direct", [sys.executable, str(worker)]),
    )


def assert_deferred(job_id, slot, notices):
    job = jobs.get_job(job_id)
    row = executions.latest_execution(job_id)
    actual = (row["status"], len(incidents.list_incidents()), job.get("failure_streak", 0), len(notices))
    assert actual == ("skipped", 0, 0, 0), (actual, row["error"])
    assert job["next_run_at"] == slot
    assert job["last_status"] is None
    assert delivery_queue.get_status(row["id"]) is None


def test_update_refused_before_submit(monkeypatch, notices):
    job_id, slot = due_job()
    refuse_connect(monkeypatch)
    scheduler.tick()
    assert_deferred(job_id, slot, notices)


def test_update_holds_checkout_before_worker_adoption(monkeypatch, tmp_path, notices):
    job_id, slot = due_job()
    dead_worker(monkeypatch, tmp_path)
    with update_lock.UpdateLock(install_root=tmp_path) as lock:
        assert lock.acquired and update_lock.checkout_lock_held()
        scheduler.tick()
    assert_deferred(job_id, slot, notices)


def test_deferred_history_and_one_log_per_fence(monkeypatch, notices, capsys, caplog):
    from hermes_cli import cron

    job_id, slot = due_job()
    refuse_connect(monkeypatch)
    with caplog.at_level("INFO"):
        assert scheduler.tick() == 0
        assert scheduler.tick() == 0
    assert_deferred(job_id, slot, notices)
    assert caplog.text.count(f"Cron job '{job_id}' deferred: update in progress (update_paused)") == 1
    cron.cron_runs(job_id)
    history = capsys.readouterr().out
    assert history.count("  skipped ") == history.count("    update in progress\n") == 2
    cron.cron_list()
    listing = capsys.readouterr().out
    assert "Skipped: update in progress" in listing
    assert "hermes gateway restart" not in listing


@pytest.mark.parametrize("schedule", ["every 1m", "in 5m"])
def test_deferred_slot_runs_once_even_past_misfire_grace(monkeypatch, notices, schedule, caplog):
    from cron.occurrences import get_catch_up_occurrence_count

    start = jobs._hermes_now()
    job_id, slot = due_job(schedule)
    refuse_connect(monkeypatch)
    scheduler.tick()
    assert_deferred(job_id, slot, notices)
    fired = []

    def run(job, **kwargs):
        fired.append(job["_scheduled_instant"])
        return True, "done", "[SILENT]", None

    monkeypatch.setattr(scheduler, "run_job", run)
    now = start + timedelta(minutes=45)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
    with caplog.at_level("INFO"):
        assert scheduler.tick() == 1
        assert scheduler.tick() == 0
    assert fired == [slot]
    assert get_catch_up_occurrence_count() == 0
    assert "missed its scheduled time" not in caplog.text
    job = jobs.get_job(job_id)
    assert job["repeat"]["completed"] == 1
    assert job["next_run_at"] == (None if schedule == "in 5m" else (now + timedelta(minutes=1)).isoformat())
    assert sorted(row["status"] for row in executions.list_executions(job_id=job_id)) == ["completed", "skipped"]


def configure(settings):
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(f"cron:\n  {settings}\n", encoding="utf-8")


@pytest.mark.parametrize("worker", [False, True])
def test_first_refusal_starts_grace_then_failure_alerts_once(monkeypatch, tmp_path, notices, worker):
    job_id, slot = due_job("every 1m")
    now = jobs._hermes_now()
    monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
    if worker:
        dead_worker(monkeypatch, tmp_path, "an update is still running; wait for it to exit\nImportError: example")
    else:
        refuse_connect(monkeypatch)
    scheduler.tick()
    now += timedelta(minutes=59)
    scheduler.tick()
    assert_deferred(job_id, slot, notices)
    now += timedelta(minutes=2)
    scheduler.tick()
    row = executions.latest_execution(job_id)
    assert row["status"] == "failed"
    message = "an update has held this Hermes install for 61 min; check `hermes update`"
    assert message in row["error"]
    assert jobs.get_job(job_id)["failure_streak"] == len(incidents.list_incidents()) == 1
    if not worker:
        queued = delivery_queue.get_status(row["id"])
        assert queued["for_failure"]
        notices.append(queued["content"])
    assert len(notices) == 1 and message in notices[0]
    assert "hermes gateway restart" not in notices[0]


def test_shorter_configured_grace(monkeypatch, notices):
    configure("update_fence_grace_minutes: 2")
    job_id, slot = due_job()
    refuse_connect(monkeypatch)
    now = jobs._hermes_now()
    monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
    scheduler.tick()
    now += timedelta(minutes=2)
    scheduler.tick()
    assert_deferred(job_id, slot, notices)
    now += timedelta(minutes=1)
    scheduler.tick()
    assert "for 3 min" in executions.latest_execution(job_id)["error"]


@pytest.mark.parametrize("worker", [False, True])
def test_opt_out_preserves_failure(monkeypatch, tmp_path, notices, worker):
    configure("defer_during_update: false")
    job_id, slot = due_job()
    if worker:
        dead_worker(monkeypatch, tmp_path)
    else:
        refuse_connect(monkeypatch)
    with update_lock.UpdateLock():
        scheduler.tick()
    job = jobs.get_job(job_id)
    assert job["next_run_at"] != slot
    assert job["failure_streak"] == len(incidents.list_incidents()) == 1
    row = executions.latest_execution(job_id)
    assert row["status"] == "failed"
    if worker:
        assert row["error"].startswith("Restart-safe cron worker dispatch failed:")
        assert "ImportError" in notices[0]
    else:
        assert row["error"] == "GatewayUnavailableError: Gateway draining: update_paused"
        assert delivery_queue.get_status(row["id"])["for_failure"]


@pytest.mark.parametrize("recovered", ["missing", "queued", "started", "terminal"])
def test_submit_refusal_needs_proof_of_non_admission(monkeypatch, notices, recovered):
    from cron.scheduler_authority import journal_path

    job_id, slot = due_job()
    calls = []

    class Peer:
        async def rpc(self, method, **params):
            calls.append(method)
            if method == "cron.submit":
                raise gateway_client.GatewayUnavailableError("update", "draining", "update_paused")
            if method == "cron.recover":
                return {"status": recovered, "admission_id": "a", "session_id": "s"}
            return {"status": "terminal", "result": [True, "done", "[SILENT]", None]}

    @asynccontextmanager
    async def connected():
        yield Peer()

    monkeypatch.setattr(gateway_client, "connect_gateway", connected)
    scheduler.tick()
    row = executions.latest_execution(job_id)
    assert calls[:2] == ["cron.submit", "cron.recover"]
    assert not journal_path(job_id, row["id"]).exists()
    if recovered == "missing":
        assert_deferred(job_id, slot, notices)
    else:
        assert calls[2:] == ["cron.status"]
        assert row["status"] == "completed"
        assert jobs.get_job(job_id)["next_run_at"] != slot


def test_stderr_evidence_survives_lock_release_and_long_traceback(monkeypatch, tmp_path, notices):
    job_id, slot = due_job()
    dead_worker(monkeypatch, tmp_path, "an update is still running; wait for it to exit\n" + "x" * 2000)
    scheduler.tick()
    assert_deferred(job_id, slot, notices)


def test_import_hint_only_outside_update(monkeypatch, notices):
    monkeypatch.setattr(scheduler, "_detect_gateway_code_skew", lambda: ("old", "new"))
    summarize = scheduler._summarize_cron_failure_for_delivery
    job = {"id": "test"}
    assert "hermes gateway restart" in summarize(job, "ImportError: example")
    with update_lock.UpdateLock():
        assert "hermes gateway restart" not in summarize(job, "ImportError: example")


@pytest.mark.parametrize(("state", "reason"), [
    ("draining", "restart_wait"), ("draining", "idle_exit"), ("absent", None),
])
def test_other_gateway_refusals_still_fail(monkeypatch, notices, state, reason):
    job_id, _ = due_job()
    refuse_connect(monkeypatch, reason, state)
    scheduler.tick()
    assert executions.latest_execution(job_id)["status"] == "failed"
    assert jobs.get_job(job_id)["failure_streak"] == len(incidents.list_incidents()) == 1


@pytest.mark.parametrize("error", ["ImportError: example", "startup error"])
def test_worker_failure_without_update(monkeypatch, tmp_path, notices, error):
    job_id, _ = due_job()
    dead_worker(monkeypatch, tmp_path, error)
    scheduler.tick()
    assert executions.latest_execution(job_id)["status"] == "failed"
    assert error in notices[0]
    assert jobs.get_job(job_id)["failure_streak"] == 1


@pytest.mark.parametrize("ready", [True, False])
def test_headless_gate_precedes_connect(monkeypatch, notices, ready):
    from hermes_cli import gateway_runtime

    job_id, slot = due_job()
    refuse_connect(monkeypatch)
    monkeypatch.setattr(gateway_runtime, "discover_gateway_endpoint",
                        lambda *a, **kw: gateway_runtime.GatewayDiscovery("ready" if ready else "absent"))
    assert scheduler.tick(headless=True) == 0
    if ready:
        assert_deferred(job_id, slot, notices)
    else:
        assert executions.latest_execution(job_id) is None
        job = jobs.get_job(job_id)
        assert job["next_run_at"] == slot
        assert "gateway is not running" in job["last_fire_error"]["detail"]


def test_in_process_owner_bypasses_connect_during_update(monkeypatch, notices):
    import asyncio
    from gateway import session_cron

    job_id, _ = due_job()
    refuse_connect(monkeypatch)
    calls = []

    async def request(owner, op, params):
        calls.append(op)
        if op == "submit":
            return {"session_id": "s", "admission_id": "a"}
        return {"status": "terminal", "result": [True, "done", "[SILENT]", None]}

    async def tick():
        owner = object(), asyncio.get_running_loop()
        monkeypatch.setattr(session_cron, "owner_for_home", lambda home: owner)
        monkeypatch.setattr(session_cron, "operation", request)
        await asyncio.to_thread(scheduler.tick)

    with update_lock.UpdateLock():
        asyncio.run(tick())
    assert calls == ["submit", "status"]
    assert executions.latest_execution(job_id)["status"] == "completed"


def test_adopted_worker_death_never_retries(monkeypatch, notices, tmp_path):
    job_id, slot = due_job()
    code = """
import json, os, sys
from pathlib import Path
from cron import executions
job = json.loads(Path(sys.argv[1]).read_text())['job']
eid = job['execution_id']
assert executions.adopt_claimed_execution(eid)
Path(sys.argv[2]).write_text(json.dumps({'pid': os.getpid(), 'execution_id': eid}))
raise SystemExit('an update is still running')
"""
    worker = tmp_path / "worker.py"
    worker.write_text(code, encoding="utf-8")

    def dispatch(command, **kwargs):
        return GatewayChildDispatch("direct", [sys.executable, str(worker), command[-3], command[-1]])

    monkeypatch.setattr("gateway.systemd_scope.restart_safe_gateway_child_argv", dispatch)
    with update_lock.UpdateLock():
        scheduler.tick()
    assert executions.latest_execution(job_id)["status"] == "unknown"
    assert jobs.get_job(job_id)["next_run_at"] != slot
    assert len(notices) == 1


def test_already_late_slot_does_not_also_count_as_catch_up(monkeypatch, notices, caplog):
    from cron.occurrences import get_catch_up_occurrence_count

    job_id, slot = due_job("every 1m")
    now = jobs._hermes_now() + timedelta(minutes=10)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
    refuse_connect(monkeypatch)
    with caplog.at_level("INFO"):
        scheduler.tick()
    assert_deferred(job_id, slot, notices)
    assert get_catch_up_occurrence_count() == 0
    assert "missed its scheduled time" not in caplog.text
    assert len(executions.list_executions(job_id=job_id)) == 1


def test_external_worker_refused_after_adoption_exits_cleanly(monkeypatch, notices, tmp_path):
    job_id, slot = due_job()
    worker = tmp_path / "worker.py"
    completed = tmp_path / "completed"
    worker.write_text("""
from contextlib import asynccontextmanager
from pathlib import Path
import sys
from cron import scheduler
from hermes_cli import gateway_client

@asynccontextmanager
async def refuse():
    raise gateway_client.GatewayUnavailableError("update", "draining", "update_paused")
    yield

gateway_client.connect_gateway = refuse
payload, ack, done = map(Path, sys.argv[1:])
if scheduler._run_external_worker_payload(payload, ack):
    done.touch()
""", encoding="utf-8")

    def dispatch(command, **kwargs):
        return GatewayChildDispatch("direct", [sys.executable, str(worker), command[-3], command[-1], str(completed)])

    monkeypatch.setattr("gateway.systemd_scope.restart_safe_gateway_child_argv", dispatch)
    count = scheduler.tick()
    assert_deferred(job_id, slot, notices)
    assert count == 0
    assert completed.exists()


def test_defer_preserves_prior_failure_and_incident(monkeypatch, notices):
    job_id, _ = due_job()
    refuse_connect(monkeypatch, "restart_wait")
    scheduler.tick()
    old = jobs.get_job(job_id)
    before = incidents.list_incidents()
    assert len(before) == 1
    now = jobs._hermes_now() + timedelta(hours=1, seconds=5)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
    refuse_connect(monkeypatch)
    scheduler.tick()
    current = jobs.get_job(job_id)
    assert executions.latest_execution(job_id)["status"] == "skipped"
    assert incidents.list_incidents() == before
    for field in ("last_run_at", "last_status", "last_error", "failure_streak", "last_failure"):
        assert current[field] == old[field]


def test_non_fenced_tick_still_reports_one_catch_up(monkeypatch, notices):
    from cron.occurrences import get_catch_up_occurrence_count

    due_job("every 1m")
    now = jobs._hermes_now() + timedelta(minutes=10)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: now)
    monkeypatch.setattr(scheduler, "run_job", lambda *a, **kw: (True, "done", "[SILENT]", None))
    assert scheduler.tick() == 1
    assert get_catch_up_occurrence_count() == 1


def test_ticker_does_not_hand_off_during_update(monkeypatch, tmp_path, notices):
    job_id, slot = due_job()
    launches = []
    tick = scheduler.tick
    stop = threading.Event()

    def ready():
        stop.set()
        return True

    def wait_for_workers(**kwargs):
        return tick(**dict(kwargs, sync=True))

    def launch(job):
        launches.append(job["id"])
        return True

    monkeypatch.setattr(scheduler, "tick", wait_for_workers)
    monkeypatch.setattr(scheduler, "_launch_external_cron_worker", launch)
    with update_lock.UpdateLock(install_root=tmp_path) as lock:
        assert lock.acquired and update_lock.update_in_progress()
        InProcessCronScheduler().start(stop, can_dispatch=ready)
    assert launches == []
    assert jobs.get_job(job_id)["next_run_at"] == slot
    assert executions.latest_execution(job_id) is None
    assert not incidents.list_incidents() and not notices


def ticker_cycles(monkeypatch, times, *, multiplex=False):
    """Run real ticker cycles without sleeping, waiting for each submitted fire."""
    from hermes_constants import get_hermes_home

    tick = scheduler.tick
    stop = threading.Event()
    cycles = iter(times)

    def advance(timeout=None):
        action = next(cycles, None)
        if action is None:
            stop.set()
        else:
            action()

    def wait_for_workers(**kwargs):
        return tick(**dict(kwargs, sync=True))

    monkeypatch.setattr(stop, "wait", advance)
    monkeypatch.setattr(scheduler, "tick", wait_for_workers)
    homes = [("default", get_hermes_home())] if multiplex else None
    InProcessCronScheduler().start(stop, can_dispatch=lambda: True, profile_homes=homes)


@pytest.mark.parametrize("multiplex", [False, True])
@pytest.mark.parametrize("schedule", ["in 5m", "every 1m"])
def test_ticker_preserves_slot_through_long_update(monkeypatch, notices, multiplex, schedule):
    from cron.occurrences import get_catch_up_occurrence_count

    start = jobs._hermes_now()
    job_id, slot = due_job(schedule)
    fired = []
    minute = 0

    def advance(value):
        nonlocal minute
        minute = value

    def run(job, **kwargs):
        fired.append((minute, job["_scheduled_instant"]))
        return True, "done", "[SILENT]", None

    monkeypatch.setattr(update_lock, "update_in_progress", lambda **kw: minute < 45)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: start + timedelta(minutes=minute))
    monkeypatch.setattr(scheduler, "run_job", run)
    monkeypatch.setattr("time.time", lambda: start.timestamp() + minute * 60)
    ticker_cycles(monkeypatch, [lambda: advance(44), lambda: advance(45), lambda: None], multiplex=multiplex)
    assert fired == [(45, slot)]
    assert get_catch_up_occurrence_count() == 0
    assert [r["status"] for r in executions.list_executions(job_id=job_id)] == ["completed"]
    assert not incidents.list_incidents() and not notices


@pytest.mark.parametrize("multiplex", [False, True])
def test_ticker_check_never_imports_from_replaced_tree(monkeypatch, notices, multiplex):
    from hermes_constants import get_hermes_home

    marker = update_lock.update_marker_path()
    marker.write_text(f"{os.getppid()}\n{int(time.time())}\n", encoding="ascii")
    original = builtins.__import__
    attempted = []
    ticks = []
    stop = threading.Event()

    def guarded(name, *args, **kwargs):
        if name.partition(".")[0] in {"cron", "hermes_cli"}:
            attempted.append(name)
            raise ImportError(name)
        return original(name, *args, **kwargs)

    def ready():
        monkeypatch.setattr(builtins, "__import__", guarded)
        return True

    def heartbeat(**kwargs):
        monkeypatch.setattr(builtins, "__import__", original)

    def advance(timeout=None):
        if marker.exists():
            marker.unlink()
        else:
            stop.set()

    monkeypatch.setattr(stop, "wait", advance)
    monkeypatch.setattr(jobs, "record_ticker_heartbeat", heartbeat)
    monkeypatch.setattr(scheduler, "tick", lambda **kw: ticks.append(marker.exists()))
    homes = [("default", get_hermes_home())] if multiplex else None
    InProcessCronScheduler().start(stop, can_dispatch=ready, profile_homes=homes)
    assert attempted == []
    assert ticks == [False]


@pytest.mark.parametrize("grace", [2, 60])
def test_ticker_expiry_does_not_restart_worker_grace(monkeypatch, notices, grace):
    if grace != 60:
        configure(f"update_fence_grace_minutes: {grace}")
    job_id, _ = due_job("every 1m")
    start = jobs._hermes_now()
    minute = 0
    attempts = []

    def advance(value):
        nonlocal minute
        minute = value

    def handoff(job):
        attempts.append(minute)
        return False

    refuse_connect(monkeypatch)
    monkeypatch.setattr(scheduler, "_launch_external_cron_worker", handoff)
    monkeypatch.setattr(update_lock, "update_in_progress", lambda **kw: True)
    monkeypatch.setattr(jobs, "_hermes_now", lambda: start + timedelta(minutes=minute))
    monkeypatch.setattr(time, "time", lambda: start.timestamp() + minute * 60)
    ticker_cycles(monkeypatch, [lambda: advance(grace - 1), lambda: advance(grace),
                                lambda: advance(grace + 1)])
    assert attempts == [grace + 1]
    row = executions.latest_execution(job_id)
    assert row["status"] == "failed"
    assert f"for {grace + 1} min" in row["error"]
    assert len(incidents.list_incidents()) == 1
    assert delivery_queue.get_status(row["id"])["for_failure"]


def test_ticker_refusal_after_dispatch_still_defers(monkeypatch, notices):
    job_id, slot = due_job()
    refuse_connect(monkeypatch)
    ticker_cycles(monkeypatch, [])
    assert_deferred(job_id, slot, notices)


def test_ticker_opt_out_never_probes(monkeypatch, notices):
    configure("defer_during_update: false")
    job_id, _ = due_job()
    probes = []
    monkeypatch.setattr(update_lock, "update_in_progress", lambda **kw: probes.append(True) or True)
    refuse_connect(monkeypatch)
    ticker_cycles(monkeypatch, [])
    assert not probes
    assert executions.latest_execution(job_id)["status"] == "failed"
    assert len(incidents.list_incidents()) == 1


@pytest.mark.parametrize("failure", ["probe", "checkout", "marker"])
def test_ticker_probe_errors_warn_once_and_dispatch(monkeypatch, notices, caplog, failure):
    ticks = []

    def broken(**kwargs):
        raise RuntimeError("unavailable")

    if failure == "probe":
        monkeypatch.setattr(update_lock, "update_in_progress", broken)
    elif failure == "marker":
        update_lock.update_marker_path().mkdir()
    else:
        lock_path = update_lock.checkout_lock_path()
        real_open = os.open

        def denied(path, *args, **kwargs):
            if path == lock_path:
                raise PermissionError("unreadable lock")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(os, "open", denied)
        assert update_lock.checkout_lock_held()  # ordinary launch probes stay conservative
    monkeypatch.setattr(scheduler, "tick", lambda **kw: ticks.append(True))
    with caplog.at_level("WARNING"):
        ticker_cycles(monkeypatch, [lambda: None])
    assert len(ticks) == 2
    assert sum(r.levelname == "WARNING" and "update probe" in r.message for r in caplog.records) == 1


@pytest.mark.parametrize("expire", [False, True])
def test_ticker_logs_each_transition_once(monkeypatch, notices, caplog, expire):
    configure("update_fence_grace_minutes: 2")
    seconds = 0

    def advance():
        nonlocal seconds
        seconds += 60

    monkeypatch.setattr(time, "time", lambda: 10000 + seconds)
    monkeypatch.setattr(update_lock, "update_in_progress", lambda **kw: expire or seconds < 180)
    monkeypatch.setattr(scheduler, "tick", lambda **kw: 0)
    with caplog.at_level("INFO"):
        ticker_cycles(monkeypatch, [advance] * 4)
    assert [r.message for r in caplog.records if r.levelname == "INFO" and r.message.startswith("Cron dispatch")] == [
        "Cron dispatch held: update in progress",
        "Cron dispatch released after 180 s",
    ]
