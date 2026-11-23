"""
core/kill_switch.py — Self-contained Emergency Kill-Switch & Daily Drawdown Circuit Breaker.
"""

import json
import os
import time
from typing import Any, Dict, Optional


class KillSwitch:
    def __init__(self, kill_file: str = "KILL", state_file: str = "hl_kill_state.json"):
        self.kill_file = kill_file
        self.state_file = state_file
        self._tripped = os.path.exists(self.kill_file)
        self._reason: Optional[str] = None
        self._tripped_at: Optional[float] = None
        if os.path.exists(self.state_file):
            try:
                with open(self.state_file, "r") as f:
                    d = json.load(f)
                self._tripped = self._tripped or bool(d.get("tripped", False))
                self._reason = d.get("reason")
                self._tripped_at = d.get("tripped_at")
            except Exception:
                pass

    def is_tripped(self) -> bool:
        return self._tripped or os.path.exists(self.kill_file)

    def trip(self, reason: str = "Manual kill switch"):
        self._tripped = True
        self._reason = reason
        self._tripped_at = time.time()
        with open(self.kill_file, "w") as f:
            f.write(f"{reason} @ {self._tripped_at}\n")
        self._save()

    def reset(self):
        self._tripped = False
        self._reason = None
        self._tripped_at = None
        if os.path.exists(self.kill_file):
            os.remove(self.kill_file)
        self._save()

    def _save(self):
        try:
            with open(self.state_file, "w") as f:
                json.dump({"tripped": self._tripped, "reason": self._reason, "tripped_at": self._tripped_at}, f)
        except Exception:
            pass

    def get_status(self) -> Dict[str, Any]:
        return {
            "tripped": self.is_tripped(),
            "reason": self._reason,
            "tripped_at": self._tripped_at,
        }
