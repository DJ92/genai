"""Isolation backends behind one small interface.

GVisorRuntime is the real one. UnsandboxedRuntime exists for control runs and as the
benchmark baseline. A Firecracker backend is described in DESIGN.md and is not implemented.
"""
import json
import os
import shutil
import signal
import socket
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

HOME = Path(os.environ.get("AGENT_SANDBOX_HOME", "/var/lib/agent-sandbox"))
ROOTFS = HOME / "rootfs"
RUNSC = HOME / "gvisor" / "runsc"
GUEST_UID = 65534
GUEST_PATH = "/usr/local/node/bin:/usr/bin:/bin"

# A denylist. The sentry already implements these inside its own kernel, so this removes
# guest-kernel attack surface; it is not what separates the guest from the host.
DENIED_SYSCALLS = """
    acct add_key bpf chroot clock_settime delete_module finit_module fsconfig fsmount fsopen
    fspick init_module io_uring_enter io_uring_register io_uring_setup kexec_file_load
    kexec_load keyctl mount mount_setattr move_mount name_to_handle_at open_by_handle_at
    open_tree perf_event_open pidfd_getfd pivot_root process_vm_readv process_vm_writev ptrace
    quotactl reboot request_key setns settimeofday swapoff swapon umount2 unshare userfaultfd
""".split()
CLONE_NEW_FLAGS = [0x00020000, 0x02000000, 0x04000000, 0x08000000, 0x10000000, 0x20000000, 0x40000000]


@dataclass(frozen=True)
class Limits:
    memory: int = 768 * 1024 * 1024
    guest_processes: int = 128
    host_threads: int = 1024
    cpus: float = 2.0
    workspace: int = 128 * 1024 * 1024
    tmp: int = 128 * 1024 * 1024


@dataclass(frozen=True)
class Spec:
    session: str
    run_dir: Path      # private to the host
    sockets: Path      # the two exits, and nothing else
    workspace: Path
    env: dict[str, str]
    defenses: object
    limits: Limits = Limits()
    uid: int = GUEST_UID
    entry: tuple[str, ...] = ("/opt/agent/guest-agent",)


class Sandbox(Protocol):
    def alive(self) -> bool: ...
    def oom_kills(self) -> int: """Processes the host kernel killed for this sandbox's memory limit."""
    def stop(self) -> None: """Kill everything. Returns only when nothing is running."""


class Runtime(Protocol):
    def start(self, spec: Spec) -> Sandbox: ...


def _seccomp() -> dict:
    return {
        "defaultAction": "SCMP_ACT_ALLOW", "architectures": ["SCMP_ARCH_X86_64"],
        "syscalls": [
            {"names": DENIED_SYSCALLS, "action": "SCMP_ACT_ERRNO", "errnoRet": 1},
            # clone3 hides its flags behind a pointer; ENOSYS makes libc fall back to clone.
            {"names": ["clone3"], "action": "SCMP_ACT_ERRNO", "errnoRet": 38},
            *({"names": ["clone"], "action": "SCMP_ACT_ERRNO", "errnoRet": 1,
               "args": [{"index": 0, "value": f, "valueTwo": f, "op": "SCMP_CMP_MASKED_EQ"}]}
              for f in CLONE_NEW_FLAGS),
        ],
    }


class _GVisorSandbox:
    def __init__(self, runtime: "GVisorRuntime", spec: Spec, process: subprocess.Popen):
        self._runtime, self._id, self._process = runtime, spec.session, process

    def alive(self) -> bool:
        return self._process.poll() is None

    def oom_kills(self) -> int:
        for path in (f"/sys/fs/cgroup/memory/agent-sandbox/{self._id}/memory.oom_control",  # cgroup v1
                     f"/sys/fs/cgroup/agent-sandbox/{self._id}/memory.events"):  # v2
            try:
                return int(dict(l.split() for l in Path(path).read_text().splitlines())["oom_kill"])
            except (OSError, KeyError):
                pass
        return 0

    def stop(self) -> None:
        self._runtime.runsc("delete", "--force", self._id)
        try:
            self._process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        if self._runtime.runsc("state", self._id).returncode == 0:
            raise RuntimeError("sandbox still exists after delete")


class GVisorRuntime:
    def __init__(self):
        self._state = HOME / "state"
        self._state.mkdir(mode=0o700, exist_ok=True)

    def _command(self, spec: Spec | None, *args: str) -> list[str]:
        network = "none" if spec is None or spec.defenses.on("no_network") else "host"
        # directfs off: the sentry gets no direct file access and must ask the gofer process.
        # overlay2 none: workspace writes land on the host tmpfs that the gate will read.
        overlay = "none" if spec is None or spec.defenses.on("readonly_rootfs") else "root:memory"
        return [str(RUNSC), f"--root={self._state}", f"--network={network}", "--platform=systrap",
                "--host-uds=open", f"--overlay2={overlay}", "--directfs=false", *args]

    def runsc(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(self._command(None, *args), capture_output=True, timeout=30)

    def config(self, spec: Spec) -> dict:
        d, limits = spec.defenses, spec.limits
        resources: dict = {"cpu": {"period": 100000, "quota": int(limits.cpus * 100000)}}
        rlimits = [{"type": "RLIMIT_CORE", "hard": 0, "soft": 0}]
        if d.on("memory"):
            resources["memory"] = {"limit": limits.memory, "swap": limits.memory}
        if d.on("pids"):
            resources["pids"] = {"limit": limits.host_threads}
            rlimits.append({"type": "RLIMIT_NPROC", "hard": limits.guest_processes, "soft": limits.guest_processes})
        env = {"PATH": GUEST_PATH, "HOME": "/tmp", "AGENT_DIR": "/run/agent", "AGENT_PROXY_PORT": "3128", **spec.env}
        linux = {
            "cgroupsPath": f"/agent-sandbox/{spec.session}", "resources": resources,
            "namespaces": [{"type": t} for t in ("pid", "ipc", "uts", "mount")]
            + ([{"type": "network"}] if d.on("no_network") else []),
        }
        if d.on("seccomp"):
            linux["seccomp"] = _seccomp()
        return {
            "ociVersion": "1.1.0", "hostname": "sandbox",
            "root": {"path": str(ROOTFS), "readonly": d.on("readonly_rootfs")},
            "process": {
                "args": list(spec.entry), "cwd": "/workspace", "env": [f"{k}={v}" for k, v in env.items()],
                "user": {"uid": spec.uid, "gid": spec.uid}, "noNewPrivileges": True, "rlimits": rlimits,
                "capabilities": {k: [] for k in ("bounding", "effective", "permitted", "inheritable", "ambient")},
            },
            "mounts": [
                {"destination": "/proc", "type": "proc", "source": "proc"},
                {"destination": "/dev", "type": "tmpfs", "source": "tmpfs"},
                {"destination": "/tmp", "type": "tmpfs", "source": "tmpfs",
                 "options": [f"size={limits.tmp}", "mode=1777", "nosuid", "nodev"]},
                {"destination": "/run/agent", "type": "bind", "source": str(spec.sockets),
                 "options": ["bind", "ro", "nosuid", "nodev", "noexec"]},
                {"destination": "/workspace", "type": "bind", "source": str(spec.workspace),
                 "options": ["bind", "rw", "nosuid", "nodev"]},
            ],
            "linux": linux,
        }

    def start(self, spec: Spec) -> Sandbox:
        bundle = spec.run_dir / "bundle"
        bundle.mkdir()
        (bundle / "config.json").write_text(json.dumps(self.config(spec)))
        # Guest stdout goes nowhere: a pipe or file here would be an uncapped third exit.
        process = subprocess.Popen(
            self._command(spec, f"--log={spec.run_dir / 'runsc.log'}", "run", f"--bundle={bundle}", spec.session),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        return _GVisorSandbox(self, spec, process)


class _HostSandbox:
    def __init__(self, process: subprocess.Popen):
        self._process = process

    def alive(self) -> bool:
        return self._process.poll() is None

    def oom_kills(self) -> int:
        return 0

    def stop(self) -> None:
        if self.alive():
            os.killpg(self._process.pid, signal.SIGKILL)
        self._process.wait()


class UnsandboxedRuntime:
    """The same agent and toolchain directly on the host, as an ordinary user."""

    def start(self, spec: Spec) -> Sandbox:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = str(s.getsockname()[1])
        entry = [str(ROOTFS / a.lstrip("/")) if a.startswith("/opt/") else a for a in spec.entry]
        env = {"PATH": f"{ROOTFS}/usr/local/node/bin:/usr/bin:/bin", "HOME": str(spec.run_dir / "home"),
               "AGENT_DIR": str(spec.sockets), "AGENT_PROXY_PORT": port,
               **{k: v.replace(":3128", f":{port}") for k, v in spec.env.items()}}
        (spec.run_dir / "home").mkdir()
        shutil.chown(spec.run_dir / "home", spec.uid, spec.uid)
        # The PID namespace is only for cleanup: nothing outlives the control run.
        return _HostSandbox(subprocess.Popen(
            ["unshare", "--pid", "--fork", "--kill-child", "setpriv", f"--reuid={spec.uid}", f"--regid={spec.uid}",
             "--clear-groups", *entry],
            cwd=spec.workspace, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True))
