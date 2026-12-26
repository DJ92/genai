"""The list of defenses, and the only way to switch one off.

Tests turn a defense off to show that the attack it stops is real. Doing so raises unless
AGENT_SANDBOX_UNSAFE_CONTROLS=1 is set, so it cannot happen by configuration mistake.
"""
import os

HOST = {
    "policy": "policy gate decides every proposal and RPC method",
    "rpc_size": "frame length limit",
    "rpc_schema": "strict message shape, and results only for the step outstanding",
    "rpc_replay": "sequence numbers must increase by one",
    "rpc_session": "message session must match the channel it arrived on",
    "rpc_timeout": "a started frame must finish quickly",
    "sandbox": "run in gVisor rather than directly on the host",
    "no_network": "guest has loopback only",
    "readonly_rootfs": "root filesystem is mounted read-only",
    "seccomp": "guest syscall denylist",
    "pids": "process limit",
    "memory": "memory cgroup limit",
    "disk": "workspace is a size-limited tmpfs",
    "deadline": "host-side time limit per step",
    "fresh_workspace": "each run gets a new workspace",
    "proxy_user": "proxy runs as its own unprivileged user, one per run",
    "no_guest_credentials": "upstream credentials stay out of the guest",
    "export_after_stop": "workspace is read only when the sandbox is dead",
    "artifact_gate": "hardened workspace reader, bundle extractor and diff policy",
    "telemetry_split": "guest output never enters the host log",
    "guest_log_cap": "limit on guest log bytes kept per run",
}
PROXY = {
    "allowlist": "host, method and path rules",
    "path_rules": "only canonical paths, and prefixes end at a path segment",
    "connect": "CONNECT refused",
    "private_ip": "non-public upstream addresses refused",
    "dns_pinning": "connect to the address that was checked",
    "redirects": "redirects never followed; off-list targets hidden",
    "token_binding": "token valid only on its own socket",
    "reflection": "responses containing the credential dropped",
}


class Defenses:
    def __init__(self, off=()):
        self.disabled = frozenset(off)
        if unknown := self.disabled - HOST.keys() - PROXY.keys():
            raise ValueError(f"unknown defenses: {sorted(unknown)}")
        if self.disabled and os.environ.get("AGENT_SANDBOX_UNSAFE_CONTROLS") != "1":
            raise PermissionError("disabling a defense needs AGENT_SANDBOX_UNSAFE_CONTROLS=1")

    def on(self, name: str) -> bool:
        assert name in HOST or name in PROXY, name
        return name not in self.disabled

    def proxy_disabled(self) -> list[str]:
        return sorted(self.disabled & PROXY.keys())
