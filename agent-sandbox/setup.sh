#!/usr/bin/env bash
# Fetch pinned, checksum-verified inputs and build the Go binaries. Needs root, curl, tar
# (with xz and bzip2) and Go 1.23+. Nothing is written outside $AGENT_SANDBOX_HOME.
#
# The default location is not inside the checkout because gVisor drops privileges and then
# needs to traverse to these files, which fails under a private directory such as /root.
set -euo pipefail

HOME_DIR=${AGENT_SANDBOX_HOME:-/var/lib/agent-sandbox}
HERE=$(cd "$(dirname "$0")" && pwd)
[ "$(id -u)" = 0 ] || { echo "run as root: creating namespaces, cgroups and mounts needs it" >&2; exit 1; }
[ "$(uname -m)" = x86_64 ] || { echo "only x86_64 is pinned here" >&2; exit 1; }

GVISOR=https://storage.googleapis.com/gvisor/releases/release/20261214.0/x86_64/gvisor.tar.bz2
GVISOR_SHA512=d35b77097cb495e00b506532a66fd0459563cf20aee32df660eed4c51da48f4f39af2551b30cdca0d4e68c51c421ea78a92da22d6e6d4655d756887df9298181
UBUNTU=https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/ubuntu-base-24.04.5-base-amd64.tar.gz
UBUNTU_SHA256=e77b6f10c2590cef872b33ee9f635a0e3fd1f57fb074c0e52b5c7f56147a0c86
NODE=https://nodejs.org/dist/v22.24.0/node-v22.24.0-linux-x64.tar.xz
NODE_SHA256=d97f6cf3dcda8aac8401ffc168b0e6b6debb387a10816752e40e4bc88de33fa2

install -d -m 0755 "$HOME_DIR"
TMP=$(mktemp -d "$HOME_DIR/.setup.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

fetch() { # url algorithm checksum output
  echo "fetching $1"
  curl -fsSL --retry 3 -o "$4" "$1"
  echo "$3  $4" | "sha$2sum" -c --quiet -
}

if [ ! -x "$HOME_DIR/gvisor/runsc" ]; then
  fetch "$GVISOR" 512 "$GVISOR_SHA512" "$TMP/gvisor.tar.bz2"
  mkdir "$TMP/gvisor" && tar xjf "$TMP/gvisor.tar.bz2" -C "$TMP/gvisor" --no-same-owner
  mv "$TMP/gvisor" "$HOME_DIR/gvisor"
fi

if [ ! -d "$HOME_DIR/rootfs" ]; then
  fetch "$UBUNTU" 256 "$UBUNTU_SHA256" "$TMP/ubuntu.tar.gz"
  fetch "$NODE" 256 "$NODE_SHA256" "$TMP/node.tar.xz"
  mkdir -p "$TMP/rootfs/usr/local/node"
  tar xzf "$TMP/ubuntu.tar.gz" -C "$TMP/rootfs" --no-same-owner
  tar xJf "$TMP/node.tar.xz" -C "$TMP/rootfs/usr/local/node" --strip-components=1 --no-same-owner
  mkdir -p "$TMP/rootfs/workspace" "$TMP/rootfs/run/agent" "$TMP/rootfs/opt/agent"
  chmod 0755 "$TMP/rootfs"
  mv "$TMP/rootfs" "$HOME_DIR/rootfs"
fi

echo "building Go binaries"
install -d "$HOME_DIR/bin"
cd "$HERE/go"
export CGO_ENABLED=0
go build -trimpath -o "$HOME_DIR/bin/egress-proxy" ./cmd/egress-proxy
go build -trimpath -tags unsafecontrols -o "$HOME_DIR/bin/egress-proxy-unsafe" ./cmd/egress-proxy
go build -trimpath -o "$HOME_DIR/rootfs/opt/agent/guest-agent" ./cmd/guest-agent
"$HOME_DIR/gvisor/runsc" --version | head -1
echo "ready: $HOME_DIR"
