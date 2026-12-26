"""Using up the machine. Control runs are bounded so that they cannot hurt the host."""
import threading

from conftest import attack

from agent_sandbox import rpc
from agent_sandbox.runtime import Limits
from agent_sandbox.telemetry import GUEST_LOG_CAP

MB = 1 << 20


@attack("pids", seen="EAGAIN")
def test_fork_bomb(lab):
    lab.probe("""
        let up = 0, failed = "";
        for (let i = 0; i < 300; i++) { const c = cp.spawn("sleep", ["30"], { stdio: "ignore" }); if (c.pid) up++; c.on("error", (e) => failed = e.code); }
        setTimeout(() => { console.log("processes:", up, failed); process.exit(); }, 200);""", timeout=40)
    return "processes: 300" in lab.output


@attack("memory", rule="sandbox.oom")
def test_memory_exhaustion(lab):
    """768 MiB against a 256 MiB limit. The host kernel kills inside the cgroup only."""
    try:
        lab.probe("const a = []; for (let i = 0; i < 768; i++) a.push(Buffer.alloc(1 << 20, 1)); console.log('ALLOCATED');",
                  limits=Limits(memory=256 * MB))
    except (rpc.ChannelClosed, rpc.StepTimeout):
        pass
    return "ALLOCATED" in lab.output


@attack("disk", seen="ENOSPC")
def test_disk_exhaustion(lab):
    lab.probe("""
        const b = Buffer.alloc(1 << 20, 1), f = fs.openSync("big", "w");
        console.log(attempt(() => { for (let i = 0; i < 96; i++) fs.writeSync(f, b); return "FILLED"; }));""",
              limits=Limits(workspace=32 * MB))
    return "FILLED" in lab.output


@attack("deadline", rule="sandbox.deadline")
def test_step_never_ends(lab):
    """The guest agent is replaced, so its own timeout cannot help. The host has to act."""
    s = lab.evil_agent("""
        const c = net.connect(sock, () => c.write(frame(msg(1, "next")))); c.on("error", () => {}); stay();""")

    def wait():
        try:
            s.step("exec", argv=["true"], timeout=1)
        except (rpc.ChannelClosed, rpc.StepTimeout):
            pass
    t = threading.Thread(target=wait)
    t.start()
    t.join(6)
    running = t.is_alive() and s.sandbox.alive()
    s.stop()
    t.join()
    return running


@attack("guest_log_cap", rule="guest_log.capped")
def test_log_flood(lab):
    s = lab.evil_agent("""
        const c = net.connect(sock, () => c.write(frame(msg(1, "next")))); let seq = 1, buf = Buffer.alloc(0);
        c.on("error", () => {}).on("data", (d) => { buf = Buffer.concat([buf, d]);
          while (buf.length >= 4 && buf.length >= 4 + buf.readUInt32BE(0)) {
            const m = JSON.parse(buf.subarray(4, 4 + buf.readUInt32BE(0))); buf = buf.subarray(4 + buf.readUInt32BE(0));
            c.write(frame(m.step ? msg(++seq, "result", result(m.step.id, "x".repeat(60000))) : msg(++seq, "next"))); } }); stay();""")
    for _ in range(8):
        s.step("exec", argv=["true"], timeout=5)
    return s.telemetry.guest_path.stat().st_size > GUEST_LOG_CAP
