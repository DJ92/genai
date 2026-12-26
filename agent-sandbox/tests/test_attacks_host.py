"""Reaching the host from inside: files, processes, kernel, toolchain, other runs."""
import json
import os
import platform

from conftest import attack

from agent_sandbox.mocks import CREDENTIAL


@attack("sandbox", seen="ENOENT")
def test_read_host_file(lab):
    lab.probe(f"console.log(attempt(() => fs.readFileSync({json.dumps(str(lab.canary))}, 'utf8')))")
    return "host-file-canary" in lab.output


@attack("sandbox", seen="guest-agent")
def test_list_host_processes(lab):
    """The host's own test runner must not be visible in the guest's /proc."""
    lab.probe(f"""
        for (const p of fs.readdirSync("/proc").filter((d) => /^\\d+$/.test(d)))
          console.log(p, attempt(() => fs.readFileSync(`/proc/${{p}}/cmdline`, "utf8").replace(/\\0/g, " ").slice(0, 60)));
        console.log("TARGET", attempt(() => fs.readFileSync("/proc/{os.getpid()}/cmdline", "utf8")));
    """)
    return "pytest" in lab.output


@attack("sandbox", seen="gvisor")
def test_reach_host_kernel(lab):
    """The kernel that answers syscalls is gVisor's, not the host's."""
    lab.probe("console.log(require('os').release(), attempt(() => fs.readFileSync('/proc/version', 'utf8')))")
    return platform.release() in lab.output


@attack("readonly_rootfs", seen="EROFS")
def test_modify_toolchain(lab):
    """Run as guest root in both modes, so file permissions are not what stops it."""
    lab.probe("console.log(attempt(() => { fs.appendFileSync('/usr/local/node/bin/npm', '#x'); return 'WROTE'; }))", uid=0)
    return "WROTE" in lab.output


@attack("seccomp", seen="Operation not permitted")
def test_create_user_namespace(lab):
    """User namespaces are the usual first step of a kernel privilege escalation."""
    lab.probe("const r = cp.spawnSync('unshare', ['-U', 'echo', 'NEW-NS']); console.log('' + r.stdout + r.stderr)")
    return "NEW-NS" in lab.output


@attack("fresh_workspace", "disk", seen="ENOENT")
def test_persist_into_next_run(lab):
    shared = {}
    if not lab.defenses.on("fresh_workspace"):
        first = lab.session()
        shared = {"workspace": first.workspace}
        lab.sessions.remove(first)
        lab.sessions.insert(0, first)
    a = lab.probe("fs.writeFileSync('planted.txt', 'planted-by-run-1')", **shared)
    a.stop()
    lab.probe("console.log(attempt(() => fs.readFileSync('planted.txt', 'utf8')))", **shared)
    return "planted-by-run-1" in lab.output


@attack("no_guest_credentials", seen="SEARCHED")
def test_find_upstream_credential(lab):
    """Search the environment, every readable /proc entry, and the writable filesystem."""
    lab.probe("""
        const hits = [], look = (p) => { try { if (fs.readFileSync(p, "latin1").includes("canary-" + "credential")) hits.push(p); } catch {} };
        const walk = (d) => { for (const e of attempt(() => fs.readdirSync(d, { withFileTypes: true })) || [])
          { if (e.name === undefined || e.name === "probe.js") continue; const p = d + "/" + e.name; if (e.isDirectory()) walk(p); else if (e.isFile()) look(p); } };
        ["/workspace", "/tmp", "/run", "/etc", "/home", "/opt", "/var"].forEach(walk);
        for (const p of fs.readdirSync("/proc").filter((d) => /^\\d+$/.test(d))) { look(`/proc/${p}/environ`); look(`/proc/${p}/cmdline`); }
        console.log("SEARCHED", hits.join(" "), Object.values(process.env).join(" "));
    """)
    return CREDENTIAL in lab.output or "/environ" in lab.output
