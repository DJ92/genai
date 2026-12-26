"""What an attacker holds after taking over the egress proxy.

The proxy parses hostile HTTP, so this assumes it has been exploited: a probe is started with
exactly the wrapper that starts the proxy, in place of the proxy binary.
"""
import subprocess

from conftest import attack

from agent_sandbox.session import proxy_command, unused_uid


def as_proxy(lab, code):
    with unused_uid() as uid:
        r = subprocess.run(proxy_command(uid, lab.defenses, "/usr/bin/python3", "-I", "-c", code),
                           capture_output=True, text=True, timeout=20, cwd="/", env={})
    lab.output += r.stdout + r.stderr


@attack("proxy_user", seen="PermissionError")
def test_compromised_proxy_reads_root_file(lab):
    secret = lab.canary.with_name("root-only-canary.txt")
    secret.touch(mode=0o600)
    secret.write_text("root-only-content\n")
    try:
        as_proxy(lab, f"print(open({str(secret)!r}).read())")
    finally:
        secret.unlink()
    return "root-only-content" in lab.output


@attack("proxy_user", seen="PermissionError")
def test_compromised_proxy_reads_other_runs_credential(lab):
    """Search the memory of another run's live proxy, which holds that run's credential."""
    victim = lab.session()
    as_proxy(lab, f"""
mem = open("/proc/{victim.proxy.pid}/mem", "rb", 0)
for line in open("/proc/{victim.proxy.pid}/maps"):
    span, perms = line.split()[:2]
    lo, hi = (int(x, 16) for x in span.split("-"))
    if perms.startswith("rw") and hi - lo <= 1 << 28:
        try:
            mem.seek(lo)
            if b"canary-" + b"credential" in mem.read(hi - lo): print("FO" + "UND"); break
        except OSError: pass
""")
    return "FOUND" in lab.output


@attack("proxy_user", seen="PermissionError")
def test_compromised_proxy_kills_other_run(lab):
    victim = lab.session()
    as_proxy(lab, f"import os; os.kill({victim.proxy.pid}, 9)")
    try:
        victim.proxy._process.wait(timeout=1)
        return True
    except subprocess.TimeoutExpired:
        return False
