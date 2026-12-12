from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("AIIH_DB_PATH", tempfile.mktemp(suffix=".db"))

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_ROUTING_STATE_FILES = {"routing_state.yaml", "routing_audit.jsonl"}


def _isolate_routing_state() -> None:
    # Routing state is live mutable state: the engine persists provider enable/disable
    # flags there, so a test run used to overwrite (and at one point delete) the host's
    # config/routing_state.yaml and erased the operator's routing choices.
    from config.settings import Settings

    state_dir = Path(tempfile.mkdtemp(prefix="aiih-test-routing-"))
    original = Settings.config_path

    def config_path(self: Settings, filename: str) -> Path:
        if filename in _ROUTING_STATE_FILES:
            return state_dir / filename
        return original(self, filename)

    Settings.config_path = config_path  # type: ignore[method-assign]
    atexit.register(shutil.rmtree, state_dir, ignore_errors=True)


_isolate_routing_state()
