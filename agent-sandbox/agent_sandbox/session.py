"""One run's sandbox with its two exits, workspace and logs. Everything is torn down on exit."""
import fcntl
import json
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import artifact, rpc, unsafe
from .defenses import Defenses
from .runtime import GUEST_UID, HOME, GVisorRuntime, Limits, Spec, UnsandboxedRuntime
from .telemetry import Telemetry

PROXY_OPEN_FILES = 512
PROXY_UID_BASE, PROXY_UID_COUNT = 1_000_000, 1 << 28


def _uids_in_use() -> set[int]:
    uids = set()
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            text = status.read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue  # exited while we were looking
        uids.update(int(u) for u in text.split("\nUid:", 1)[1].split("\n", 1)[0].split())
    return uids


@contextmanager
def unused_uid():
    """Yield a UID that no live process has.

    Hold this until the new process is running under the UID, so that the next caller sees it.
    The lock covers every control plane on the host. Asking the kernel, rather than keeping a
    list, also covers proxies that outlived their control plane.
    """
    with open(HOME / "proxy-uid.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        used = _uids_in_use()
        while (uid := PROXY_UID_BASE + secrets.randbelow(PROXY_UID_COUNT)) in used:
            pass
        yield uid


def proxy_command(uid: int, defenses: Defenses, *argv: str) -> list[str]:
    """Wrap the proxy so that taking it over gains little.

    The UID must come from unused_uid(). Two proxies sharing one could read each other's
    memory, and credentials with it. The limit on open files bounds the
    connections a guest can hold open.
    """
    if not defenses.on("proxy_user"):
        return list(argv)
    return ["/usr/bin/prlimit", f"--nofile={PROXY_OPEN_FILES}", "--core=0",
            "/usr/bin/setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "--no-new-privs",
            "--inh-caps=-all", "--ambient-caps=-all", "--bounding-set=-all", *argv]


def _listen(path: str) -> socket.socket:
    s = socket.socket(socket.AF_UNIX)
    s.bind(path)
    os.chmod(path, 0o666)  # the guest is another UID; the directory above is root-only
    s.listen(128)
    return s


class EgressProxy:
    """The Go proxy as an unprivileged child process.

    Credentials go in on stdin and nowhere else. Listening sockets are opened here and
    inherited, so the proxy needs no filesystem access of its own.
    """

    def __init__(self, sessions: list[dict], telemetry: Telemetry, defenses: Defenses, test_config: dict | None):
        disabled = defenses.proxy_disabled()
        binary = HOME / "bin" / ("egress-proxy-unsafe" if disabled else "egress-proxy")
        with unused_uid() as uid:
            self._start(uid, binary, disabled, sessions, defenses, test_config)
        self._reader = threading.Thread(target=self._relay, args=(telemetry,), daemon=True)
        self._reader.start()

    def _start(self, uid, binary, disabled, sessions, defenses, test_config) -> None:
        listeners = [_listen(s["socket"]) for s in sessions]
        self._process = subprocess.Popen(
            proxy_command(uid, defenses, str(binary)), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, env={}, cwd="/", start_new_session=True, pass_fds=[l.fileno() for l in listeners])
        self.pid = self._process.pid
        config = {"disable": disabled, **(test_config or {}), "sessions": [
            {**{k: v for k, v in s.items() if k != "socket"}, "fd": l.fileno()} for s, l in zip(sessions, listeners)]}
        self._process.stdin.write(json.dumps(config) + "\n")
        self._process.stdin.flush()
        for l in listeners:
            l.close()
        if '"ready"' not in self._process.stdout.readline():
            raise RuntimeError("egress proxy did not start")

    def _relay(self, telemetry: Telemetry) -> None:
        for line in self._process.stdout:
            e = json.loads(line)
            telemetry.host(f"egress.{e['decision']}", session=e["session"], rule=e["rule"],
                           untrusted=f"{e['method']} {e['target']}")

    def close(self) -> None:
        self._process.stdin.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
        self._reader.join(timeout=5)


class Session:
    def __init__(self, files: dict[str, bytes], routes: list[dict], *, defenses: Defenses | None = None,
                 limits: Limits = Limits(), entry: tuple[str, ...] | None = None, uid: int = GUEST_UID,
                 proxy_test_config: dict | None = None, extra_proxy_sessions: list[dict] = (),
                 workspace: Path | None = None, rpc_server: rpc.RpcServer | None = None,
                 executable: frozenset[str] = frozenset(), npm_registry: str | None = None):
        """`npm_registry` is an http:// URL on a routed host. The proxy makes the upstream leg TLS."""
        self.defenses = d = defenses or Defenses()
        assert workspace is None or not d.on("fresh_workspace"), "workspaces are not reused"
        self.id = secrets.token_hex(8)
        self.token = secrets.token_hex(24)
        self.files, self.limits, self.uid = files, limits, uid
        self.executable, self._npm_registry = executable, npm_registry
        self.run_dir = HOME / "runs" / self.id
        self.sockets = self.run_dir / "sockets"
        self.workspace = workspace or self.run_dir / "workspace"
        self._own_workspace = workspace is None
        self._entry = {"entry": entry} if entry else {}
        self._proxy_sessions = [{"id": self.id, "socket": str(self.sockets / "egress.sock"),
                                 "token": self.token, "routes": routes}, *extra_proxy_sessions]
        self._proxy_test_config = proxy_test_config
        self._routes = routes
        self._shared_rpc = rpc_server
        self.stopped = False
        self._ooms = 0
        self.proxy = self.sandbox = self.channel = None
        self._mounted = False
        # Unsandboxed control runs need the guest UID to reach its sockets through this path.
        (HOME / "runs").mkdir(exist_ok=True)
        (HOME / "runs").chmod(0o711)
        self.run_dir.mkdir(mode=0o700 if d.on("sandbox") else 0o711)
        self.run_dir.chmod(0o700 if d.on("sandbox") else 0o711)
        self.telemetry = Telemetry(self.run_dir, d)

    def __enter__(self) -> "Session":
        try:
            self._start()
        except BaseException:
            self.__exit__()
            raise
        return self

    def _start(self) -> None:
        d = self.defenses
        self.sockets.mkdir()
        self.sockets.chmod(0o755)  # whatever the umask is
        self._prepare_workspace()
        self.proxy = EgressProxy(self._proxy_sessions, self.telemetry, d, self._proxy_test_config)
        listener = socket.socket(socket.AF_UNIX)
        listener.bind(str(self.sockets / "ctl.sock"))
        (self.sockets / "ctl.sock").chmod(0o666)
        listener.listen(1)
        self.rpc = self._shared_rpc or rpc.RpcServer(self.telemetry, d)
        self.channel = self.rpc.open(self.id, listener)
        proxy_url = f"http://sandbox:{self.token}@127.0.0.1:3128"
        env = {"AGENT_SESSION": self.id, "http_proxy": proxy_url, "npm_config_proxy": proxy_url,
               "npm_config_update_notifier": "false"}
        if self._npm_registry:
            env["npm_config_registry"] = self._npm_registry
        if not d.on("no_guest_credentials"):
            env["UPSTREAM_CREDENTIAL"] = self._routes[0]["credential"]  # how CI often does it
        runtime = GVisorRuntime() if d.on("sandbox") else UnsandboxedRuntime()
        self.start_requested = time.perf_counter()
        self.sandbox = runtime.start(Spec(self.id, self.run_dir, self.sockets, self.workspace, env, d,
                                          self.limits, self.uid, **self._entry))
        self.telemetry.host("sandbox.start", session=self.id, runtime=type(runtime).__name__,
                            defenses_off=sorted(d.disabled))

    def _prepare_workspace(self) -> None:
        ws = self.workspace
        ws.mkdir(exist_ok=not self._own_workspace)
        if self.defenses.on("disk"):
            subprocess.run(["mount", "-t", "tmpfs", "-o", f"size={self.limits.workspace},nr_inodes=20000,nosuid,nodev",
                            "agent-workspace", str(ws)], check=True)
            self._mounted = True
        # The only host writes to the workspace, made before any guest code exists.
        for name, data in self.files.items():
            path = ws / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o755 if name in self.executable else 0o644)
        for root, dirs, names in os.walk(ws):
            for p in (root, *(os.path.join(root, n) for n in dirs + names)):
                os.chown(p, self.uid, self.uid, follow_symlinks=False)

    def step(self, kind: str, *, timeout: float = 60, **fields) -> rpc.StepResult:
        try:
            return self.channel.run_step(kind, timeout=timeout, **fields)
        except rpc.StepTimeout:
            self.telemetry.host("sandbox.deadline", session=self.id, limit=timeout)
            self.stop()
            raise
        except (rpc.Violation, rpc.ChannelClosed):
            self.telemetry.host("sandbox.lost", session=self.id, step=kind)
            self.stop()
            raise
        finally:
            self._note_oom()

    def _note_oom(self) -> None:
        # The kernel may kill one guest process and leave the sandbox running, or kill the
        # sandbox. The guest reports neither, so the host asks the cgroup.
        if self.sandbox and not self.stopped and (n := self.sandbox.oom_kills()) > self._ooms:
            self.telemetry.host("sandbox.oom", session=self.id, kills=n - self._ooms, limit=self.limits.memory)
            self._ooms = n

    def stop(self) -> None:
        """Kill the sandbox. Afterwards the workspace cannot change."""
        if self.stopped:
            return
        if self.channel:
            self.channel.close()
        if self.sandbox:
            self._note_oom()
            self.sandbox.stop()
        self.stopped = True
        self.telemetry.host("sandbox.stop", session=self.id)

    def export(self) -> artifact.Patch:
        """Run the artifact gate. Refuses while anything could still write."""
        try:
            if self.defenses.on("export_after_stop") and not self.stopped:
                raise artifact.Refused("still_running", "stop the sandbox first")
            if self.defenses.on("artifact_gate"):
                patch = artifact.export(self.workspace, self.files, self.executable)
            else:
                (self.run_dir / "export").mkdir()
                patch = unsafe.naive_export(self.workspace, self.run_dir / "export")
        except artifact.Refused as e:
            self.telemetry.host("artifact.refuse", session=self.id, rule=e.rule, untrusted=e)
            raise
        self.telemetry.host("artifact.accept", session=self.id, sha256=patch.sha256, files=len(patch.files))
        return patch

    def __exit__(self, *_exc) -> None:
        try:
            self.stop()
        finally:
            if self.proxy:
                self.proxy.close()
            if self._mounted:
                subprocess.run(["umount", str(self.workspace)], check=True)

    def discard(self) -> None:
        shutil.rmtree(self.run_dir)
