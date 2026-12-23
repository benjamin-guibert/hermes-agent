"""Default config values of the carried patches, merged into ``DEFAULT_CONFIG`` (config_defaults.py).

Pure-data leaf module. Comments are the user-facing docs of config.yaml.
"""

from typing import Any

#: ``discord.*``
DISCORD_CARRY_DEFAULTS: dict[str, Any] = {
    "stop_replay": True,  # replay what a planned stop refused/dropped; skipped if the stop is >30 min old
}
