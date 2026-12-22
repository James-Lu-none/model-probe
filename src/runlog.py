"""Resumable step log: status, input hashes, seed and duration per step (Section 8)."""
from __future__ import annotations

import contextlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from experiment import atomic_json


class RunLog:
    def __init__(self, run_dir: Path):
        self.run = Path(run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        self.path = self.run / "status.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"steps": {}}

    def done(self, step):
        return self.state["steps"].get(step, {}).get("status") == "done"

    def _save(self):
        atomic_json(self.path, self.state)

    @contextlib.contextmanager
    def step(self, name, inputs=None, seed=42, **extra):
        t0 = time.time()
        rec = {"status": "running", "started": datetime.now(timezone.utc).isoformat(), "inputs": inputs or {}, "seed": seed, **extra}
        self.state["steps"][name] = rec
        self._save()
        try:
            yield rec
        except BaseException as e:
            rec.update(status="failed", error=repr(e)[:500], seconds=round(time.time() - t0, 1))
            self._save()
            raise
        rec.update(status="done", finished=datetime.now(timezone.utc).isoformat(), seconds=round(time.time() - t0, 1))
        self._save()
