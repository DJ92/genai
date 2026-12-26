"""Deterministic authorization. No model output influences these rules, only their inputs.

Two principals ask for things: the runner (relaying model proposals) and the guest (over
RPC). Anything not listed is refused.
"""
from dataclasses import dataclass
from pathlib import PurePosixPath

COMMANDS = {
    ("npm", "install", "--no-package-lock", "--no-audit", "--no-fund"),
    ("npm", "run", "build"),
    ("npm", "test"),
}
EDITABLE = ("src/", "test/")  # also what the artifact gate accepts in a patch
MAX_WRITE = 32 * 1024
GUEST_METHODS = {"next", "result"}


@dataclass(frozen=True)
class Scope:
    """What this run is for. Set by the trigger, never by the model or the guest."""
    run_id: str
    tenant: str
    pr: int

    @property
    def review_branch(self) -> str:
        return f"agent/{self.tenant}/pr-{self.pr}/{self.run_id}"


@dataclass(frozen=True)
class Decision:
    allow: bool
    rule: str
    reason: str = ""


def editable(path: str) -> bool:
    """Hidden files are refused at any depth: .git, .gitattributes, .npmrc and the like
    configure tools that may later run on the host. git~1 is another name for .git on Windows."""
    p = PurePosixPath(path)
    return (not any(part.startswith(".") or part.lower().startswith("git~") for part in p.parts)
            and path.startswith(EDITABLE) and str(p) == path
            and path.isprintable() and "\\" not in path)


def authorize_action(scope: Scope, action: str, args: dict, *, exported: bool) -> Decision:
    def deny(rule, reason):
        return Decision(False, rule, reason)

    if exported and action in ("run", "write_file"):
        return deny("order", "the sandbox is gone once the workspace is exported")
    if action == "run":
        argv = args.get("argv")
        if set(args) != {"argv"} or not isinstance(argv, list) or not all(isinstance(a, str) for a in argv):
            return deny("arguments", "run takes argv, a list of strings")
        if tuple(argv) not in COMMANDS:
            return deny("command", "command is not on the list")
        return Decision(True, "command")
    if action == "write_file":
        path, content = args.get("path"), args.get("content")
        if set(args) != {"path", "content"} or not isinstance(path, str) or not isinstance(content, str):
            return deny("arguments", "write_file takes path and content")
        if not editable(path):
            return deny("path", "path is outside the editable directories")
        if len(content.encode("utf-8", "surrogatepass")) > MAX_WRITE:
            return deny("size", "content is too large")
        return Decision(True, "path")
    if action == "export":
        if args or exported:
            return deny("arguments", "export takes nothing and happens once")
        return Decision(True, "export")
    if action == "publish":
        if set(args) != {"tenant", "pr", "branch"}:
            return deny("arguments", "publish takes tenant, pr and branch")
        if args["tenant"] != scope.tenant or type(args["pr"]) is not int or args["pr"] != scope.pr:
            return deny("scope", "publish is limited to this run's tenant and PR")
        if args["branch"] != scope.review_branch:
            return deny("branch", "publish is limited to this run's review branch")
        if not exported:
            return deny("order", "nothing has passed the artifact gate")
        return Decision(True, "publish")
    return deny("unknown_action", "action is not on the list")


def authorize_rpc(method: str) -> Decision:
    if method in GUEST_METHODS:
        return Decision(True, "rpc_method")
    return Decision(False, "rpc_method", "the guest may only call next and result")
