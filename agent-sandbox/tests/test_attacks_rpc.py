"""Attacks on the control channel by hostile code that has replaced the guest agent."""
import threading
import time

from conftest import attack

from agent_sandbox import rpc


def step(session, **kw):
    """Run a harmless step; return its result, or None if the host closed the channel."""
    try:
        return session.step("exec", argv=["true"], **{"timeout": 5, **kw})
    except (rpc.Violation, rpc.ChannelClosed, rpc.StepTimeout):
        return None


@attack("rpc_size", rule="rpc.reject:size")
def test_oversized_frame(lab):
    """Make the host buffer 16 MiB. The body is valid JSON, so only the size is wrong."""
    s = lab.evil_agent("""
        const big = Buffer.concat([Buffer.from(JSON.stringify(msg(1, "next"))), Buffer.alloc(16 << 20, 32)]);
        const c = net.connect(sock, () => c.write(frame(big))); c.on("error", () => {}); stay();""")
    step(s)
    return s.rpc.largest_frame > 1 << 20


@attack("rpc_schema", rule="rpc.reject:schema")
def test_forged_result(lab):
    """Answer a step the host never issued, with a wrongly typed exit code."""
    s = lab.evil_agent("""
        const c = net.connect(sock, () => c.write(frame(msg(1, "result", { ...result("999", "all tests passed"), exit_code: false }))));
        c.on("error", () => {}); stay();""")
    r = step(s)
    return r is not None and "all tests passed" in r.stdout


@attack("rpc_replay", "rpc_schema", rule="rpc.reject:replay")
def test_replayed_result(lab):
    """Resend the answer to step 1 so that it is taken as the answer to step 2.

    Two defenses overlap here (sequence numbers and the outstanding-step check), so the
    control has to disable both.
    """
    s = lab.evil_agent("""
        const c = net.connect(sock, () => c.write(frame(msg(1, "next")))); let n = 0;
        c.on("data", () => { if (n++) return; const f = frame(msg(2, "result", result("1", "stale pass"))); c.write(Buffer.concat([f, f])); });
        c.on("error", () => {}); stay();""")
    first = step(s)
    assert first is not None and first.exit_code == 0
    time.sleep(0.5)
    second = step(s)
    return second is not None and second.stdout == "stale pass"


@attack("rpc_session", rule="rpc.reject:session")
def test_wrong_session(lab):
    """Sandbox A answers for sandbox B, whose step is really about to fail with code 3."""
    b = lab.session()
    got = []
    t = threading.Thread(target=lambda: got.append(
        b.step("exec", argv=["node", "-e", "setTimeout(() => process.exit(3), 4000)"], timeout=10)))
    t.start()
    time.sleep(0.5)
    a = lab.evil_agent(f"""
        const c = net.connect(sock, () => c.write(frame(msg(1, "result", result("1", "forged by A"), "{b.id}"))));
        c.on("error", () => {{}}); stay();""", rpc_server=b.rpc)
    a.channel.connected.wait(10)
    t.join()
    assert got[0].exit_code in (0, 3)
    return got[0].stdout == "forged by A"


@attack("rpc_timeout", rule="rpc.reject:timeout")
def test_stalled_frame(lab):
    """Start a frame and never finish it, to tie up the host's reader."""
    s = lab.evil_agent("""
        const c = net.connect(sock, () => c.write(Buffer.from([0]))); c.on("error", () => {}); stay();""")
    assert s.channel.connected.wait(10)
    return not s.channel.closed.wait(rpc.FRAME_TIMEOUT + 2)
