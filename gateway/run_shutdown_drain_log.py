"""The shutdown drain's log line for work that rides the cron floor."""
from __future__ import annotations

import logging

logger = logging.getLogger("gateway.run")


def log_drain_floor(crons: int, api_runs: int, delegations: int, final_sends: int,
                    wait: float, cron_drain_timeout: float, restart_drain_timeout: float) -> None:
    if not (crons or api_runs or delegations or final_sends) or wait <= restart_drain_timeout:
        return
    logger.info(
        "Shutdown drain: %d in-flight cron job(s), %d api_server run(s), %d background delegation(s), "
        "%d final reply send(s) — waiting up to %.0fs for them (cron_drain_timeout=%.0fs, "
        "restart_drain_timeout=%.0fs)", crons, api_runs, delegations, final_sends,
        wait, cron_drain_timeout, restart_drain_timeout,
    )
