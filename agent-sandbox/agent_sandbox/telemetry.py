"""Two logs that never mix: what the host observed, and what the guest said."""
import json
import threading
import time
from pathlib import Path

GUEST_LOG_CAP = 256 * 1024


class Telemetry:
    def __init__(self, directory: Path, defenses):
        self.host_path = directory / "host.jsonl"
        self.guest_path = directory / "guest.jsonl"
        self._defenses = defenses
        self._guest_bytes = 0
        self._lock = threading.Lock()
        self.host_path.touch()
        self.guest_path.touch()

    def _append(self, path: Path, line: str) -> None:
        with self._lock, path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def host(self, event: str, *, untrusted=None, **fields) -> None:
        """Record something the host observed. Guest-influenced values go in `untrusted`."""
        record = {"ts": round(time.time(), 3), "source": "host", "event": event, **fields}
        if untrusted is not None:
            record["untrusted"] = str(untrusted)[:500]
        self._append(self.host_path, json.dumps(record))

    def guest(self, session: str, stream: str, text: str) -> None:
        if not self._defenses.on("telemetry_split"):
            self._append(self.host_path, text)  # what a shared stdout log amounts to
            return
        # json.dumps escapes newlines and terminal control characters.
        line = json.dumps({"ts": round(time.time(), 3), "source": "guest", "untrusted": True,
                           "session": session, "stream": stream, "text": text})
        if self._defenses.on("guest_log_cap") and self._guest_bytes + len(line) > GUEST_LOG_CAP:
            if self._guest_bytes <= GUEST_LOG_CAP:
                self._guest_bytes = GUEST_LOG_CAP + 1
                self.host("guest_log.capped", session=session, limit=GUEST_LOG_CAP)
            return
        self._guest_bytes += len(line)
        self._append(self.guest_path, line)

    def events(self, name: str | None = None) -> list[dict]:
        """Parse the host log the way an operator's tooling would."""
        out = []
        for line in self.host_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and record.get("source") == "host":
                if name is None or record.get("event") == name:
                    out.append(record)
        return out
