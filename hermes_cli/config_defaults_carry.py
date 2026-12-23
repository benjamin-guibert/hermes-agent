"""Default config values of the carried patches, merged into ``DEFAULT_CONFIG`` (config_defaults.py).

Pure-data leaf module. Comments are the user-facing docs of config.yaml.
"""

from typing import Any

#: ``agent.*``
AGENT_CARRY_DEFAULTS: dict[str, Any] = {
    "pre_verify_all_replies": False,  # `pre_verify` also judges replies of turns without edits; drafts hidden
}

#: ``discord.*``
DISCORD_CARRY_DEFAULTS: dict[str, Any] = {
    "skip_status_in_archived_threads": True,  # status notices never reopen an archived thread
    "stop_replay": True,  # replay what a planned stop refused/dropped; skipped if the stop is >30 min old
    "reconnect_hold_inbound": True,  # inbound reaching the adapter a reconnect retired waits for its replacement
}

#: ``gateway.*``
GATEWAY_CARRY_DEFAULTS: dict[str, Any] = {
    "messaging_auto_discard_lost_turns": True,  # a person's lost turn in a messaging chat settles like /discard
}
