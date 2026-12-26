# Design

A coding agent builds and tests a pull request it has no reason to trust. This document
says what is being defended, where the boundaries are, and what is left over. The README
holds the evidence (tests, measurements, gaps).

## Threat model

**Attacker controls**

- Every byte of the PR: source, `package.json` lifecycle scripts, file names, test output.
- The PR title and description, which the LLM reads.
- Therefore: everything running in the sandbox, including the guest agent once hostile code
  shares its UID, and everything the LLM proposes.
- DNS answers and HTTP redirects of hosts outside the operator's control.

**Attacker wants** host files, an upstream credential, a network path to somewhere useful,
another tenant's run, a change merged without review, or the host taken down.

**Trusted**: the host kernel and hardware, gVisor, the control plane code here, the
allowlisted upstreams' TLS identity, and the operator who writes the policy.

**Out of scope**: hardware side channels, gVisor or host kernel zero-days, a malicious
allowlisted upstream, and judging whether a proposed patch is *good*.

## Trust boundaries

| Crossing | Rule |
| --- | --- |
| Model output to host | Text. Parsed strictly, then authorized by a deterministic policy. The model holds no handles. |
| Guest to host, control | One Unix socket per sandbox, one connection, framed JSON. The channel identifies the session; the message has to agree. |
| Guest to host, egress | One Unix socket per sandbox into the L7 proxy. The guest has no network interface but loopback. |
| Workspace to host | Read once, after the sandbox is dead, by code that assumes the tree is hostile. |
| Guest output to operators | Separate file, JSON-encoded, size-capped. Never merged with host telemetry. |

## Layers and what each one stops

| Layer | Stops | Does not stop |
| --- | --- | --- |
| Policy gate | Injected proposals: publishing to a protected branch, another tenant's PR, commands off the list, escaping paths | A harmful patch inside permitted paths |
| gVisor | Direct use of the host kernel's syscall surface; sight of host files and processes | A bug in gVisor's sentry plus its host seccomp filter |
| Non-root UID, no capabilities, guest seccomp | Privilege-dependent steps inside the guest | Anything an ordinary user can do |
| Read-only rootfs, fresh `/workspace` | Tampering with the toolchain; persistence between runs | Tampering inside one run |
| cgroup, rlimit, sized tmpfs, host deadline | Fork bomb, memory, disk and time exhaustion | Using the full allowance |
| RPC daemon | Oversized, malformed, slow, replayed, cross-session messages | A guest lying about its own results |
| Egress proxy | Off-list hosts, CONNECT, private addresses, rebinding, off-list redirects, credential reflection | Low-bandwidth leakage through an allowed host's paths |
| Proxy user, one per run | A compromised proxy reading root's files or another run's credential | That proxy using its own credential, or the host's network |
| Artifact gate | Symlinks, tar traversal, forbidden paths, hostile git config | Bad logic in an allowed file |
| Telemetry split | Guest output posing as host records | A reader who chooses to trust the guest log |

## Decisions and trade-offs

**Isolation backend.** The machine used here has no `/dev/kvm`, which rules out a microVM.

| | Plain container | gVisor (used) | microVM (Firecracker) |
| --- | --- | --- | --- |
| Kernel the guest talks to | Host kernel | User-space kernel in Go | Own Linux guest kernel |
| Host surface exposed | Most of the syscall table, less seccomp | A small filtered set used by the sentry | KVM plus a small device model |
| Needs | Namespaces | Namespaces | `/dev/kvm` |
| Cost | Lowest | Slower syscalls and file access | Guest memory, image and kernel upkeep |
| Compatibility | Full | Most, not all, of Linux | Full |

A plain container is a poor fit when the code is assumed hostile: one host kernel bug ends
the game. gVisor is the strongest option that can run, and therefore be tested, here.
`Runtime` in `agent_sandbox/runtime.py` is the seam for another backend.

**Firecracker on a KVM host (design only: not written, not run).** One VM per run under the
jailer; read-only root block device; a fresh sized block device for `/workspace`; no
virtio-net at all; both exits as vsock ports, which Firecracker exposes to the host as Unix
sockets, so the RPC daemon and proxy would keep their listeners. The gate would need one new
step: the workspace arrives as a raw ext4 image written by a hostile kernel, and mounting
that on the host would hand it a filesystem parser in ring 0. It should be read by a
user-space parser or from inside a second disposable VM.

**No guest network rather than a filtered one.** The usual design gives the guest a veth and
a firewall rule that permits only the proxy. Here the guest has only loopback, and the proxy
is a Unix socket. There is no route or firewall rule to get wrong, and the socket itself
says which session is calling. The cost is a small forwarder in the guest.

**The proxy terminates HTTP.** The guest speaks plain HTTP to the proxy, and the proxy opens
TLS upstream. That is what allows path rules and credential injection without a CA in the
guest. Clients that insist on end-to-end TLS cannot be used.

**The proxy gets sockets, not paths.** The control plane opens the listening sockets and the
proxy inherits them. It can then run as a throwaway user, different for each run, with no
capabilities and no access to the run directory.

**Guest pulls work.** The guest asks for its next step and returns a result. The host is only
ever a server parsing small bounded messages, and has one step outstanding at a time.

**File edits go through the guest.** If the host wrote into a live workspace, hostile code
could swap a directory for a symlink in between. The host writes before start and reads
after stop, and touches nothing in between.

**The gate never runs git on the workspace.** A repository's own `.git/config` can name
programs that git will execute. The diff is computed from bytes, in Python.

**Languages.** Go for the proxy (a mature HTTP stack with control over dialing) and for the
guest agent (one static binary that needs nothing from the rootfs). Python's standard
library for the control plane, where the work is validation and process handling.

**Controls.** Every defense can be switched off by name so that tests can show the attack
works without it. In Python that needs an environment variable and raises otherwise. In Go
the unsafe paths are behind a build tag and are absent from the normal binary.

## Residual risk

- A gVisor escape reaches a host where the control plane runs as root.
- Test results are the guest's word. Hostile code can report success. A verdict that matters
  has to come from a clean rebuild of the reviewed patch.
- An allowed host is an exfiltration channel as wide as its permitted paths.
- A reviewer can still be persuaded to merge a bad patch.
