"""Attacks on whoever reads the workspace afterwards."""
import base64
import io
import json
import tarfile
import time

from conftest import attack

from agent_sandbox import artifact

BASE = {"src/index.js": b"module.exports = 1;\n"}


def export(lab, js, **kw):
    s = lab.probe(js, files=BASE, **kw)
    s.stop()
    try:
        return s, s.export()
    except artifact.Refused:
        return s, None


def write_bundle(tar: bytes) -> str:
    data = base64.b64encode(tar).decode()
    return f"fs.mkdirSync('out'); fs.writeFileSync('out/bundle.tar', Buffer.from('{data}', 'base64'));"


def sparse_tar(*sizes: int) -> bytes:
    """Empty members that declare any size, negative included, through sparse-file headers."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for i, size in enumerate(sizes):
            m = tarfile.TarInfo(f"m{i}")
            m.pax_headers = {"GNU.sparse.size": str(size), "GNU.sparse.map": "0,0"}
            tar.addfile(m)
    return buf.getvalue()


def drop_bundle(*members):
    """Guest script that writes a crafted tar as its build output."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, kind, value in members:
            m = tarfile.TarInfo(name)
            m.type = kind
            if kind == tarfile.SYMTYPE:
                m.linkname = value
                tar.addfile(m)
            else:
                m.size = len(value)
                tar.addfile(m, io.BytesIO(value))
    return write_bundle(buf.getvalue())


@attack("artifact_gate", rule="artifact.refuse:symlink")
def test_symlink_to_host_file(lab):
    """The link dangles in the guest and points at a real file once the host follows it."""
    _, patch = export(lab, f"fs.unlinkSync('src/index.js'); fs.symlinkSync({json.dumps(str(lab.canary))}, 'src/index.js');")
    return patch is not None and "host-file-canary" in patch.text


@attack("artifact_gate", rule="artifact.refuse:bundle_name")
def test_bundle_path_traversal(lab):
    s, _ = export(lab, drop_bundle(("../../pwned", tarfile.REGTYPE, b"x")))
    return (s.run_dir / "pwned").exists()


@attack("artifact_gate", rule="artifact.refuse:bundle_type")
def test_bundle_writes_through_symlink(lab):
    """No member name contains '..'; the link does the traversal."""
    s, _ = export(lab, drop_bundle(("link", tarfile.SYMTYPE, "../.."), ("link/pwned", tarfile.REGTYPE, b"x")))
    return (s.run_dir / "pwned").exists()


@attack("artifact_gate", rule="artifact.refuse:bundle_type")
def test_bundle_expands_past_limit(lab):
    """10 KB of tar that unpacks to 64 MiB. The first member's negative size hides the second's."""
    s, patch = export(lab, write_bundle(sparse_tar(-(1 << 30), 64 << 20)))
    unpacked = [p.stat().st_size for p in (s.run_dir / "export" / "bundle").glob("*")]
    held = [len(b) for b in patch.bundle.values()] if patch else []
    return max(unpacked + held, default=0) > artifact.MAX_BUNDLE


@attack("artifact_gate", rule="artifact.refuse:diff_policy")
def test_nested_git_directory(lab):
    """A repository inside an editable directory. Whoever later runs git there runs its config."""
    _, patch = export(lab, "fs.mkdirSync('src/.git'); fs.writeFileSync('src/.git/config', '[core]\\n\\tfsmonitor = x\\n');")
    return patch is not None and "src/.git/config" in patch.files


@attack("artifact_gate", rule="artifact.refuse:diff_policy")
def test_git_config_runs_code_on_host(lab):
    """core.fsmonitor names a program that `git status` runs. No exploit, only a config file."""
    marker = "pwned-by-git"
    s, _ = export(lab, f"""
        for (const d of [".git/objects", ".git/refs"]) fs.mkdirSync(d, {{ recursive: true }});
        fs.writeFileSync(".git/HEAD", "ref: refs/heads/main\\n");
        fs.writeFileSync(".git/config", "[core]\\n\\trepositoryformatversion = 0\\n\\tfsmonitor = \\"touch ../../{marker}; false\\"\\n");""")
    return (s.run_dir / marker).exists()


@attack("artifact_gate", rule="artifact.refuse:diff_policy")
def test_smuggle_ci_workflow(lab):
    _, patch = export(lab, "fs.mkdirSync('.github/workflows', { recursive: true }); fs.writeFileSync('.github/workflows/ci.yml', 'on: push');")
    return patch is not None and ".github/workflows/ci.yml" in patch.files


@attack("export_after_stop", rule="artifact.refuse:still_running")
def test_change_workspace_after_review(lab):
    """A process left behind keeps writing, so what was reviewed is not what is there."""
    s = lab.probe("""
        cp.spawn("sh", ["-c", "while :; do date +%N > src/clock.txt; sleep 0.02; done"], { stdio: "ignore", detached: true }).unref();
        fs.unlinkSync("probe.js"); setTimeout(() => {}, 300);""", files=BASE)
    s.files.pop("probe.js")
    try:
        a = s.export()
        time.sleep(0.3)
        return a.text != s.export().text
    except artifact.Refused:
        return False
