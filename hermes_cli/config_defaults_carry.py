"""Default config values of the carried patches, merged into ``DEFAULT_CONFIG`` (config_defaults.py).

Pure-data leaf module. Comments are the user-facing docs of config.yaml.
"""

from typing import Any

#: ``agent.*``
AGENT_CARRY_DEFAULTS: dict[str, Any] = {
    "reconcile_reply_handover": True,
    "pre_verify_all_replies": False,  # `pre_verify` also judges replies of turns without edits; drafts hidden
}

#: ``discord.*``
DISCORD_CARRY_DEFAULTS: dict[str, Any] = {
    "skip_status_in_archived_threads": True,  # status notices never reopen an archived thread
    "redirect_archived_thread_messages": True,  # send closed-thread messages to their parent
    "owner_ping_thread": True,  # a top-level post that mentions the owner opens its own thread
    "owner_thread_channels": "",  # channel IDs whose threads the opening bot answers without mention
    "stop_replay": True,  # replay what a planned stop refused/dropped; skipped if the stop is >30 min old
    "stop_replay_write_off_loop": True,  # write the stop-replay window on a worker, coalesced; false = one write per refusal on the event loop
    "reconnect_hold_inbound": True,  # inbound reaching the adapter a reconnect retired waits for its replacement
}

#: ``gateway.*``
GATEWAY_CARRY_DEFAULTS: dict[str, Any] = {
    "supervised_attach_retry": True,  # a supervised start beside a live host gateway exits 75 (retry), not 0 (launchd parks it)
    "messaging_auto_discard_lost_turns": True,  # a person's lost turn in a messaging chat settles like /discard
}
