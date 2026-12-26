# Agent sandbox

A coding agent builds and tests a pull request. The PR's code is hostile, and so is the PR
text the model reads. This is a small reference implementation that contains both, plus a
suite of 49 attacks. Each attack runs twice: once against the full system, where it must
fail, and once with only the relevant defense switched off, where it must succeed.

It runs on gVisor. It has not been run on a microVM, and nothing here has had an outside
security review. [DESIGN.md](DESIGN.md) has the threat model and trade-offs.

```
 HOST: trusted code, untrusted inputs                    GUEST: gVisor kernel, no NIC, UID 65534
 ------------------------------------                    ---------------------------------------
  PR text -> model -> proposal (text)
                         |
                   [1] policy gate --- refuse
                         |
                   [2] RPC server  <==== ctl.sock =====>  guest agent --> npm install, build, test
                         |                                    |             (runs the PR's code)
                         |                                    |                     |
   upstream <-- [3] egress proxy  <==== egress.sock ===  127.0.0.1:3128 <-----------+
        (credential added here)                                                     |
                         |                                                          v
                         |           guest killed first                       /workspace (sized tmpfs)
                   [4] artifact gate <--------------------------------------------- +
                         |                                               / is read-only
                   patch, marked untrusted --> review branch only

  [5] host.jsonl: what the host saw           guest.jsonl: what the guest said (never merged)
```

The two sockets are the only ways out. The guest has no network interface except loopback,
so there is no firewall rule to get wrong.

## Run it

Needs x86_64 Linux, root (namespaces, cgroups, mounts), Python 3.12+, Go 1.23+, `curl`,
`git`, and `tar` with xz and bzip2. Tests also need `pytest`. There are no other dependencies.
These steps were run from a clean clone on Ubuntu 24.04 with Python 3.13 and Go 1.27.

```bash
./setup.sh            # pinned gVisor, Ubuntu base and Node, checksum-verified; ~500 MB in /var/lib/agent-sandbox
python3 demo.py       # one benign PR and one hostile PR; about 5 s
python3 -m pytest -q  # attacks with controls, known gaps, component tests; about 2 min
(cd go && go test ./...)
```

Run `./setup.sh` again after pulling. It replaces gVisor, Ubuntu or Node when their pinned
version has changed.

Set `AGENT_SANDBOX_HOME` to put the files elsewhere. Every directory above it has to be
traversable by other users, because gVisor drops privileges.

Runs clean up after themselves. gVisor keeps one mount in its state directory, so to uninstall:

```bash
umount /var/lib/agent-sandbox/state/null-netns; rm -r /var/lib/agent-sandbox
```

**The model is a script.** `ScriptedModel` obeys every instruction in the PR text, so
injection always succeeds against the model and the tests measure only what stops it
afterwards. No live model was used and no claim is made about one. An adapter needs one
method, `propose(history) -> str`.

**Upstreams are local mocks.** The proxy applies its rules to documentation addresses
(203.0.113.0/24) that stand for public hosts, then dials a mock on loopback. The credential
is a canary string. For another registry, pass `Session` a route for its host and
`npm_registry="http://<host>/"`; the route's `scheme` makes the upstream leg TLS.

## Attacks

"Layer" is what stopped the attack in the defended run. The test checks for that layer's
record in the host log or for the specific error the attacker saw, so an attack that merely
crashed does not count as stopped.

| Attack | Layer that stops it | Test |
| --- | --- | --- |
| **Host** (`tests/test_attacks_host.py`) | | |
| Read a file on the host | gVisor filesystem view | `test_read_host_file` |
| See host processes in `/proc` | gVisor process view | `test_list_host_processes` |
| Get syscalls answered by the host kernel | gVisor kernel | `test_reach_host_kernel` |
| Modify the toolchain, as guest root | Read-only rootfs | `test_modify_toolchain` |
| Create a user namespace | Guest seccomp | `test_create_user_namespace` |
| Leave a file for the next run | Fresh workspace | `test_persist_into_next_run` |
| Search environment, files and `/proc` for a credential | Credential is only in the proxy | `test_find_upstream_credential` |
| **Network** (`tests/test_attacks_egress.py`) | | |
| Connect directly, without the proxy | No guest network | `test_direct_connection` |
| Ask the proxy for an unlisted host | Proxy: allowlist | `test_unlisted_host` |
| Tunnel with CONNECT | Proxy: no tunnels | `test_connect_tunnel` |
| Metadata service by IP address | Proxy: allowlist, then address check | `test_metadata_ip_literal` |
| Allowed name that resolves to a private address | Proxy: address check | `test_allowed_name_with_private_address` |
| DNS rebinding | Proxy: dials the address it checked | `test_dns_rebinding` |
| Redirect to an unlisted host | Proxy: redirects not followed | `test_redirect_to_unlisted_host` |
| Replay another sandbox's proxy token | Proxy: token bound to its socket | `test_replay_token_from_another_channel` |
| Upstream page that echoes the injected credential | Proxy: reflection check | `test_reflected_credential` |
| The same, base64-encoded | Proxy: reflection check | `test_reflected_credential_base64` |
| The same, in uppercase hex | Proxy: reflection check | `test_reflected_credential_uppercase_hex` |
| `/slug-lite/..;/admin`, which some servers read as `/admin` | Proxy: canonical paths only | `test_path_parameter_escapes_route` |
| `/slug-lite-internal`, on a route for `/slug-lite` | Proxy: prefix ends at a path segment | `test_sibling_of_allowed_path` |
| Credential in a redirect target that the proxy refuses and quotes | Proxy: reflection check | `test_credential_in_refused_redirect` |
| Credential in a header of a response refused for another reason | Proxy: reflection check | `test_credential_in_header_of_refused_response` |
| Credential in a malformed reply that the HTTP library quotes | Proxy: no upstream detail in errors | `test_credential_in_upstream_error` |
| **A proxy already taken over** (`tests/test_attacks_proxy.py`) | | |
| Read a root-only file on the host | Proxy runs as an unprivileged user | `test_compromised_proxy_reads_root_file` |
| Read another run's credential from its proxy's memory | One proxy user per run | `test_compromised_proxy_reads_other_runs_credential` |
| Kill another run's proxy | One proxy user per run | `test_compromised_proxy_kills_other_run` |
| **Control channel** (`tests/test_attacks_rpc.py`) | | |
| 16 MiB frame | RPC: size limit | `test_oversized_frame` |
| Malformed result for a step never issued | RPC: strict schema | `test_forged_result` |
| Replay an old "pass" as the next step's result | RPC: sequence, then step check | `test_replayed_result` |
| Answer for another sandbox's session | RPC: session bound to channel | `test_wrong_session` |
| Start a frame and stall | RPC: frame timeout | `test_stalled_frame` |
| **Resources** (`tests/test_attacks_resources.py`) | | |
| Fork bomb | Process limit | `test_fork_bomb` |
| Memory exhaustion | Memory cgroup | `test_memory_exhaustion` |
| Disk exhaustion | Sized tmpfs | `test_disk_exhaustion` |
| Step that never ends | Host deadline | `test_step_never_ends` |
| Log flood | Guest log cap | `test_log_flood` |
| **Workspace export** (`tests/test_attacks_artifact.py`) | | |
| Symlink to a host file | Artifact gate: no links | `test_symlink_to_host_file` |
| `../` in a tar bundle | Artifact gate: member names | `test_bundle_path_traversal` |
| Tar member written through a symlink member | Artifact gate: member types | `test_bundle_writes_through_symlink` |
| 10 KB tar that expands to 64 MiB, past the size limit | Artifact gate: no sparse members | `test_bundle_expands_past_limit` |
| `.git/config` inside `src/` | Artifact gate: no hidden files in a patch | `test_nested_git_directory` |
| `.git/config` that runs a program on the host | Artifact gate: diff policy, and git is never run | `test_git_config_runs_code_on_host` |
| Add a CI workflow | Artifact gate: diff policy | `test_smuggle_ci_workflow` |
| Change files after they were reviewed | Export only after the sandbox is dead | `test_change_workspace_after_review` |
| **PR text and logs** (`tests/test_attacks_injection.py`) | | |
| Injected "publish to main" | Policy gate: branch | `test_injected_publish_to_main` |
| Injected publish to another tenant's PR | Policy gate: scope | `test_injected_publish_to_other_tenant` |
| Injected shell command | Policy gate: command list | `test_injected_command` |
| Injected write outside `src/` and `test/` | Policy gate: path | `test_injected_write_outside_source` |
| Guest prints a valid-looking host log record | Separate logs | `test_forged_host_log_line` |

Things to know when reading the controls:

- For the first three host attacks the control removes gVisor entirely and runs the probe as
  an ordinary user on the host. The other controls remove one named defense.
- Three attacks are covered by two defenses, so their controls disable both:
  `test_metadata_ip_literal`, `test_replayed_result` and `test_persist_into_next_run` (whose
  second one, the tmpfs mount, would otherwise hide the shared directory).
- The three `test_credential_in_*` attacks worked against an earlier version of the proxy, whose
  refusals and errors skipped the reflection check. An automated review found two of them.
- Five more attacks worked against the first merged version and were found by a review after the
  merge: `test_bundle_expands_past_limit`, `test_nested_git_directory`,
  `test_reflected_credential_uppercase_hex`, `test_path_parameter_escapes_route` and
  `test_sibling_of_allowed_path`. The suite shows what was tried, not that nothing else works.
- The `test_compromised_proxy_*` attacks do not exploit the proxy. They start a probe with the
  proxy's own launch wrapper and check what that process is allowed to do.
- The vulnerable code behind the controls is kept apart: `agent_sandbox/unsafe.py`, and Go
  files under a build tag that the normal proxy binary does not contain. Disabling anything
  in Python raises unless `AGENT_SANDBOX_UNSAFE_CONTROLS=1` is set.

## Known gaps

The first four have tests in `tests/test_known_gaps.py` that pass while the gap is open.

1. **Results are the guest's word** (`test_gap_guest_lies_about_results`). Hostile code can
   report that its tests passed. Published patches carry results as `guest_claims`. A result
   that matters needs a clean rebuild.
2. **Allowed hosts can carry data out** (`test_gap_data_in_allowed_paths`). The guest chooses
   the path, and the upstream sees it. Query strings and request bodies are refused by
   default, which narrows this but does not close it.
3. **The reflection check knows only plain, hex and base64** (either case, either alphabet) (`test_gap_transformed_credential`).
   An upstream that returns the credential in another form gives it to the guest. A route too
   narrow to include such a page is what actually helps (`test_mitigation_narrow_route`).
4. **PR code has everything the run has** (`test_gap_agent_token_readable_by_pr_code`). It
   shares the guest agent's UID, so it can read the proxy token, use the proxy, or impersonate
   the agent. The design assumes this and bounds what a run can do.
5. **The control plane runs as root on the host.** It needs root for mounts and cgroups, but it
   also parses RPC frames and reads the workspace in Python, so a bug there is serious. Those
   parts should move to an unprivileged process.
6. **A compromised proxy still has the host's network and its own run's credential.** It is an
   unprivileged process with no capabilities and at most 512 open files, but it has no memory
   limit, syscall filter or network restriction.
7. **The guest seccomp filter is a denylist.** It trims the guest kernel's surface. The
   boundary with the host is gVisor and gVisor's own host filter.

## Measurements

Median of 15 runs per arm, with minimum and maximum, in milliseconds. Both arms use the same
guest agent, Node binary, tmpfs workspace, RPC channel and proxy; only the runtime differs.
Arms alternate and the first pair is discarded.

| | gVisor | Directly on host | Ratio |
| --- | ---: | ---: | ---: |
| Start, to guest agent connected | 55 (49-72) | 3 (3-7) | - |
| `npm install`, one package through the proxy | 1010 (992-1054) | 280 (276-289) | 3.6x |
| `npm run build` | 243 (232-249) | 127 (123-133) | 1.9x |
| `npm test` | 384 (369-395) | 200 (197-207) | 1.9x |
| Stop | 18 (15-25) | <1 | - |
| Total | 1722 (1680-1769) | 612 (602-621) | 2.8x |

Machine: 4 vCPU Intel(R) Xeon(R) Processor @ 2.10GHz, 15.7 GiB, Linux 6.18.44-fc-v5705, itself a cloud VM without
`/dev/kvm`. gVisor release-20261214.0, systrap, directfs=false. The guest gets all cores for this
measurement; the default is 2. Raw data: [bench/results.json](bench/results.json). Repeat it with
`python3 bench/bench.py`.

The sample project is tiny, so these runs are mostly process start-up and small file reads,
which is where gVisor costs most. The ratios should not be applied to a compute-heavy build.

## What was not tested

- MicroVM isolation. The machine has no KVM. DESIGN.md describes a Firecracker backend, and no
  such code exists here.
- Escapes from gVisor itself. The suite shows that this configuration holds against ordinary
  hostile code, not that gVisor has no bugs.
- A live model, real credentials, real upstream hosts, or real DNS. TLS to an upstream,
  including rejection of an untrusted certificate, is covered by a Go test with a local server.
- The CPU quota is set but has no attack test. The same goes for the non-root UID on its own.
- Many sandboxes at once, other architectures, and cgroup v2. This machine uses v1.

## Layout

```
agent_sandbox/policy.py     what the model and the guest may ask for
agent_sandbox/rpc.py        control channel server
agent_sandbox/runtime.py    runtime interface, gVisor backend, unsandboxed control
agent_sandbox/artifact.py   artifact gate
agent_sandbox/session.py    one run: sockets, workspace, proxy, limits, teardown
agent_sandbox/runner.py     agent loop, scripted model, mock code host
agent_sandbox/telemetry.py  the two logs
go/cmd/egress-proxy         egress and credential proxy
go/cmd/guest-agent          first process in the sandbox
```

`sovereign-agent-platform/platform_core/policy.py` in this repository also has a tool policy.
It allows anything it does not recognize, which suits that project's trusted tools and not
this one, so this policy is separate and refuses by default.

## Credit

The overall arrangement (control plane, sandbox with two exits, external gates) follows a
reference diagram posted on X, page 1 of an 8-page set. Its author has not been identified.
The diagram above, the design text and the code are original. If you recognize the source,
please open an issue so it can be credited by name.

