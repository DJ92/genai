"""Control channel: a server that hands steps to one guest and takes results back.

Wire format: 4-byte big-endian length, then UTF-8 JSON
    {"v": 1, "session": str, "seq": int, "method": "next" | "result", "params": {...}}
The first violation closes the channel for good. There is no error detail for the guest.

The transport is a Unix socket per sandbox. A vsock listener would need only another
`listener` argument to `RpcServer.open`; nothing below it knows the address family.
"""
import json
import queue
import socket
import struct
import threading
import time
from dataclasses import dataclass

from . import policy

MAX_FRAME = 64 * 1024
FRAME_TIMEOUT = 2.0  # seconds from a frame's first byte to its last


class Violation(Exception):
    """The guest broke the protocol. `kind` names the rule."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{kind}: {detail}")
        self.kind = kind


class ChannelClosed(Exception):
    pass


class StepTimeout(Exception):
    pass


@dataclass(frozen=True)
class StepResult:
    """A claim by the guest. exit_code == 0 means the guest says the step succeeded."""
    exit_code: int
    stdout: str
    stderr: str


def _unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("duplicate key")
    return out


def _no_constant(name):
    raise ValueError(f"{name} is not JSON")


def parse(raw: bytes) -> dict:
    try:
        msg = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_no_constant)
    except (ValueError, RecursionError) as e:
        raise Violation("schema", type(e).__name__) from None
    if not isinstance(msg, dict) or set(msg) != {"v", "session", "seq", "method", "params"}:
        raise Violation("schema", "envelope keys")
    if (type(msg["v"]) is not int or msg["v"] != 1 or type(msg["seq"]) is not int
            or type(msg["session"]) is not str or type(msg["method"]) is not str
            or type(msg["params"]) is not dict):
        raise Violation("schema", "envelope types")
    return msg


def check_params(method: str, params: dict) -> None:
    if method == "next":
        if params:
            raise Violation("schema", "next takes no params")
        return
    if set(params) != {"step", "exit_code", "stdout", "stderr"}:
        raise Violation("schema", "result keys")
    if (type(params["exit_code"]) is not int or not 0 <= params["exit_code"] <= 255
            or any(type(params[k]) is not str for k in ("step", "stdout", "stderr"))):
        raise Violation("schema", "result types")


class Channel:
    def __init__(self, server, session: str, listener: socket.socket):
        self.server, self.session, self._listener = server, session, listener
        self._steps: queue.Queue = queue.Queue()
        self._results: queue.Queue = queue.Queue()
        self._outstanding: str | None = None
        self._count = 0
        self._last_seq = 0
        self.connected = threading.Event()
        self.closed = threading.Event()
        self.violation: Violation | None = None
        self._conn: socket.socket | None = None
        threading.Thread(target=self._serve, daemon=True).start()

    # --- host side -----------------------------------------------------------------

    def run_step(self, kind: str, *, timeout: float, **fields) -> StepResult:
        """Give the guest one step and wait for its answer, a violation, or the deadline."""
        self._count += 1
        step_id = f"{self._count}"
        self._outstanding = step_id
        self._steps.put({"id": step_id, "kind": kind, "timeout": timeout, **fields})
        deadline = time.monotonic() + timeout + 2 if self.server.defenses.on("deadline") else float("inf")
        while time.monotonic() < deadline:
            try:
                return self._results.get(timeout=0.05)
            except queue.Empty:
                if self.closed.is_set() and self._results.empty():
                    raise self.violation or ChannelClosed("guest went away") from None
        raise StepTimeout(f"no result within {timeout + 2:g}s")

    def close(self) -> None:
        self.closed.set()
        self._steps.put(None)
        for s in (self._conn, self._listener):
            if s is not None:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                s.close()

    # --- guest side ----------------------------------------------------------------

    def _serve(self) -> None:
        try:
            self._conn, _ = self._listener.accept()
            self._listener.close()  # exactly one connection per sandbox
            self.connected.set()
            while not self.closed.is_set():
                reply = self._handle(self._read_frame())
                body = json.dumps(reply).encode()
                self._conn.settimeout(FRAME_TIMEOUT)
                self._conn.sendall(struct.pack(">I", len(body)) + body)
                if reply["step"] and reply["step"]["kind"] == "stop":
                    break
        except Violation as e:
            self.violation = e
            self.server.telemetry.host("rpc.reject", session=self.session, rule=e.kind, untrusted=e)
        except (OSError, EOFError):
            pass
        finally:
            self.close()

    def _read_frame(self) -> bytes:
        # Idle between frames is fine: the step deadline covers it.
        self._conn.settimeout(None)
        data = self._conn.recv(1)
        if not data:
            raise EOFError
        deadline = time.monotonic() + FRAME_TIMEOUT

        def read(n: int, data: bytes) -> bytes:
            chunks, have = [data], len(data)
            while have < n:
                if self.server.defenses.on("rpc_timeout"):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise Violation("timeout", "frame not completed in time")
                    self._conn.settimeout(left)
                try:
                    chunk = self._conn.recv(min(n - have, 65536))
                except TimeoutError:
                    raise Violation("timeout", "frame not completed in time") from None
                if not chunk:
                    raise EOFError
                chunks.append(chunk)
                have += len(chunk)
            return b"".join(chunks)

        (length,) = struct.unpack(">I", read(4, data))
        if self.server.defenses.on("rpc_size") and not 0 < length <= MAX_FRAME:
            raise Violation("size", f"frame of {length} bytes")
        body = read(length, b"")
        self.server.largest_frame = max(self.server.largest_frame, length)
        return body

    def _handle(self, raw: bytes) -> dict:
        defenses = self.server.defenses
        strict = defenses.on("rpc_schema")
        msg = parse(raw) if strict else json.loads(raw)
        target = self
        if msg["session"] != self.session:
            if defenses.on("rpc_session"):
                raise Violation("session", "session does not match this channel")
            target = self.server.channels[msg["session"]]
        if defenses.on("rpc_replay") and msg["seq"] != self._last_seq + 1:
            raise Violation("replay", f"seq {msg['seq']} after {self._last_seq}")
        self._last_seq = msg["seq"]
        method, params = msg["method"], msg["params"]
        decision = policy.authorize_rpc(method)
        if not decision.allow:
            raise Violation("method", method)
        if strict:
            check_params(method, params)
        if method == "result":
            if strict and params["step"] != target._outstanding:
                raise Violation("schema", "result for a step that is not outstanding")
            target._outstanding = None
            self.server.telemetry.guest(self.session, "stdout", params["stdout"])
            self.server.telemetry.guest(self.session, "stderr", params["stderr"])
            target._results.put(StepResult(params["exit_code"], params["stdout"], params["stderr"]))
            return {"step": None}
        return {"step": self._steps.get() or {"id": "", "kind": "stop"}}


class RpcServer:
    def __init__(self, telemetry, defenses):
        self.telemetry, self.defenses = telemetry, defenses
        self.channels: dict[str, Channel] = {}
        self.largest_frame = 0

    def open(self, session: str, listener: socket.socket) -> Channel:
        self.channels[session] = Channel(self, session, listener)
        return self.channels[session]
