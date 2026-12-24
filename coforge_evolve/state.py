"""One writer per project. Never replay an ambiguous external operation silently."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile

from .domains import require
from .pack import read


class Journal:
    def __init__(self, directory: Path):
        self.directory = directory
        self.path = directory / "team.json"

    @contextmanager
    def locked(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.data = read(self.path) if self.path.exists() else {}
            require(not self.data or self.data.get("schema") == 1, "unknown journal version")
            yield self

    def save(self):
        with tempfile.NamedTemporaryFile(dir=self.directory, mode="w", encoding="utf-8",
                                         delete=False) as f:
            json.dump(self.data, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, self.path)
        directory = os.open(self.directory, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)

    def record(self, event, **fields):
        self.data["log"].append(dict(event=event, ticket=self.data["ticket"], **fields))

    def queue(self, operation, **fields):
        self.data["serial"] += 1
        self.data["outbox"].append(dict(id=self.data["serial"], op=operation,
                                        issued=False, **fields))

    def flush(self, perform):
        """Commit intent before I/O, then persist the receipt and dequeue atomically."""
        q = self.data["outbox"]
        self.save()
        while q:
            item = q[0]
            uncertain = item["issued"]
            item["issued"] = True
            self.save()
            perform(item, uncertain)
            self.record("sent", id=item["id"], op=item["op"])
            q.pop(0)
            self.save()

    def resolve(self, op_id, result):
        q = self.data["outbox"]
        require(q and q[0]["issued"] and q[0]["id"] == op_id, "pending operation mismatch")
        require(result in ("delivered", "absent"), "unknown resolution")
        if result == "delivered":
            require(q[0]["op"] == "message", "tick reconciles task writes from the board")
            q.pop(0)
        else:
            q[0]["issued"] = False
        self.record("resolved", id=op_id, result=result)
        self.save()
