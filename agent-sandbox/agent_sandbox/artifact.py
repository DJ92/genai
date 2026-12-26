"""Artifact gate: turn a hostile workspace into a small text patch, or refuse.

It runs only on a dead sandbox. Files are opened relative to directory descriptors without
following links, so nothing here resolves a path the guest chose. It never starts git, a
shell, or any other program. The first problem refuses the whole export.
"""
import hashlib
import io
import os
import stat
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

from . import policy

SKIP = {"node_modules", "out"}  # top level only; never opened by the tree reader
BUNDLE = ("out", "bundle.tar")
MAX_FILE = 256 * 1024
MAX_FILES = 500
MAX_DEPTH = 12
MAX_CHANGED = 20
MAX_BUNDLE = 4 * 1024 * 1024


class Refused(Exception):
    def __init__(self, rule: str, detail: str):
        super().__init__(f"{rule}: {detail}")
        self.rule = rule


@dataclass(frozen=True)
class Patch:
    text: str
    files: tuple[str, ...]
    bundle: dict[str, bytes] = field(default_factory=dict)
    trust: str = "untrusted"  # passing the gate means safe to handle, not safe to merge

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()


def _read_regular(dir_fd: int, name: str, limit: int) -> bytes:
    # O_NONBLOCK: opening a FIFO must not hang the gate.
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=dir_fd)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise Refused("special_file", repr(name))
        if st.st_nlink != 1:
            raise Refused("hardlink", repr(name))
        if st.st_size > limit:
            raise Refused("size", repr(name))
        return f.read(limit)


def read_tree(root: Path, skip=frozenset(), executable: set[str] | None = None) -> dict[str, bytes]:
    """Read every regular file under root. Links, devices and odd names are refused.

    Paths with an executable bit are added to `executable`, if given.
    """
    files: dict[str, bytes] = {}

    def walk(dir_fd: int, prefix: str, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise Refused("depth", repr(prefix))
        with os.scandir(dir_fd) as it:
            names = []
            for entry in it:
                names.append(entry.name)
                if len(names) + len(files) > MAX_FILES:
                    raise Refused("count", "too many entries")
        for name in sorted(names):
            path = prefix + name
            if not name.isprintable() or "\\" in name:
                raise Refused("name", ascii(path))
            mode = os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
            if stat.S_ISLNK(mode):
                raise Refused("symlink", repr(path))
            if stat.S_ISDIR(mode):
                if not prefix and name in skip:
                    continue
                fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
                try:
                    walk(fd, path + "/", depth + 1)
                finally:
                    os.close(fd)
            else:
                files[path] = _read_regular(dir_fd, name, MAX_FILE)
                if executable is not None and mode & 0o111:
                    executable.add(path)

    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        walk(fd, "", 0)
    finally:
        os.close(fd)
    return files


def _lines(data: bytes, path: str) -> list[str]:
    if b"\0" in data or b"\r" in data:
        raise Refused("binary", repr(path))
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused("binary", repr(path)) from None
    lines = text.split("\n")
    # Keep a marker for a missing final newline, which a patch has to state.
    return [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


def file_diff(path: str, old: bytes | None, new: bytes | None, old_exec=False, new_exec=False) -> str:
    """Unified diff with one hunk. Linear time: difflib is quadratic on hostile input."""
    a, b = _lines(old or b"", path), _lines(new or b"", path)
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    lo, tail = max(0, start - 3), max(0, end - 3)
    a_part, b_part = a[lo:len(a) - tail], b[lo:len(b) - tail]
    body = ([" " + l for l in a[lo:start]] + ["-" + l for l in a[start:len(a) - end]]
            + ["+" + l for l in b[start:len(b) - end]] + [" " + l for l in a[len(a) - end:len(a) - tail]])
    body = [l if l.endswith("\n") else l + "\n\\ No newline at end of file\n" for l in body]
    out = [f"diff --git a/{path} b/{path}\n"]
    old_mode, new_mode = ("100755" if x else "100644" for x in (old_exec, new_exec))
    if old is None:
        out.append(f"new file mode {new_mode}\n")
    elif new is None:
        out.append(f"deleted file mode {old_mode}\n")
    elif old_mode != new_mode:
        out.append(f"old mode {old_mode}\nnew mode {new_mode}\n")
    if a == b:  # a mode change, or an empty file
        return "".join(out)
    if a_part or b_part:
        out += [f"--- {'a/' + path if old is not None else '/dev/null'}\n",
                f"+++ {'b/' + path if new is not None else '/dev/null'}\n",
                f"@@ -{lo + 1 if a_part else 0},{len(a_part)} +{lo + 1 if b_part else 0},{len(b_part)} @@\n"]
    return "".join(out + body)


def read_bundle(data: bytes) -> dict[str, bytes]:
    """Read a tar in memory. Only plain files and directories with plain relative names."""
    files: dict[str, bytes] = {}
    total = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:  # "r:" = uncompressed only
            for count, m in enumerate(tar):
                name = m.name.rstrip("/") if m.isdir() else m.name
                parts = name.split("/")
                if (count >= MAX_FILES or not name.isprintable() or "\\" in name or name in files
                        or any(p in ("", ".", "..") for p in parts)):
                    raise Refused("bundle_name", ascii(m.name[:200]))
                # A sparse member's size comes from its own headers, not from data in the tar. It
                # can be far larger than the tar, or negative, which would undo the total below.
                if m.type not in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE) or m.issparse() or m.size < 0:
                    raise Refused("bundle_type", ascii(m.name[:200]))
                if m.isdir():
                    continue
                total += m.size
                if total > MAX_BUNDLE:
                    raise Refused("bundle_size", ascii(m.name[:200]))
                files[name] = tar.extractfile(m).read()
    except (tarfile.TarError, ValueError, OverflowError, EOFError) as e:
        raise Refused("bundle_format", type(e).__name__) from None
    return files


def export(workspace: Path, base: dict[str, bytes], base_exec=frozenset()) -> Patch:
    """Compare the workspace with what the host put there, and apply the diff policy."""
    now_exec: set[str] = set()
    now = read_tree(workspace, skip=SKIP, executable=now_exec)
    # The PR may have these directories too. They are build output here, whoever made them.
    base = {p: b for p, b in base.items() if "/" not in p or p.split("/")[0] not in SKIP}
    changed = sorted(p for p in base.keys() | now.keys()
                     if base.get(p) != now.get(p) or (p in base_exec) != (p in now_exec))
    for path in changed:
        if not policy.editable(path):
            raise Refused("diff_policy", f"{path!r} may not change")
    if len(changed) > MAX_CHANGED:
        raise Refused("diff_policy", "too many files changed")
    text = "".join(file_diff(p, base.get(p), now.get(p), p in base_exec, p in now_exec) for p in changed)

    bundle: dict[str, bytes] = {}
    root = os.open(workspace, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        try:
            out = os.open(BUNDLE[0], os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=root)
        except FileNotFoundError:
            return Patch(text, tuple(changed))
        try:
            bundle = read_bundle(_read_regular(out, BUNDLE[1], MAX_BUNDLE + 1024 * 1024))
        except FileNotFoundError:
            pass
        except OSError as e:
            raise Refused("symlink", f"{'/'.join(BUNDLE)}: {e.strerror}") from None
        finally:
            os.close(out)
    finally:
        os.close(root)
    return Patch(text, tuple(changed), bundle)
