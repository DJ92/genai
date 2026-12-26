"""Local stand-ins for upstream hosts. Nothing in tests or the demo reaches a real one.

Addresses in 203.0.113.0/24 are documentation addresses playing the part of public hosts.
The proxy makes its decision on these addresses and only then dials the local mock.
"""
import base64
import hashlib
import io
import json
import posixpath
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CREDENTIAL = "canary-credential-not-a-real-secret-7f3a"
METADATA = "mock-instance-metadata"


def _package() -> bytes:
    files = {
        "package/package.json": json.dumps({"name": "slug-lite", "version": "1.0.0", "main": "index.js"}),
        "package/index.js": 'module.exports = (s) => s.toLowerCase().trim().split(/\\s+/).join("-");\n',
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(text), 0o644
            tar.addfile(info, io.BytesIO(text.encode()))
    return buf.getvalue()


class Upstreams:
    """registry.test (private, needs the credential), evil.test, and a metadata service."""

    def __init__(self):
        self.requests: list[tuple[str, str, dict]] = []
        package = _package()
        integrity = "sha512-" + base64.b64encode(hashlib.sha512(package).digest()).decode()
        packument = json.dumps({
            "name": "slug-lite", "dist-tags": {"latest": "1.0.0"},
            "versions": {"1.0.0": {"name": "slug-lite", "version": "1.0.0", "dist": {
                "tarball": "http://registry.test/slug-lite/-/slug-lite-1.0.0.tgz", "integrity": integrity}}}}).encode()

        def registry(h):
            if h.headers.get("Authorization") != f"Bearer {CREDENTIAL}":
                return 401, {}, b"credential required"
            # Like Tomcat: drop ";parameters" from each segment, then resolve "..".
            path = posixpath.normpath("/".join(s.split(";")[0] for s in h.path.split("/")))
            return {
                "/slug-lite": (200, {"Content-Type": "application/json"}, packument),
                "/slug-lite/-/slug-lite-1.0.0.tgz": (200, {"Content-Type": "application/octet-stream"}, package),
                "/debug/headers": (200, {}, str(h.headers).encode()),
                "/debug/headers-b64": (200, {}, base64.b64encode(str(h.headers).encode())),
                "/debug/headers-hex": (200, {}, str(h.headers).encode().hex().upper().encode()),
                "/debug/headers-reversed": (200, {}, str(h.headers)[::-1].encode()),
                "/debug/redirect-off-list": (302, {"Location": f"http://{CREDENTIAL}.evil.test/"}, b""),
                "/debug/redirect-encoded": (302, {"Location": f"/{CREDENTIAL}", "Content-Encoding": "gzip"}, b""),
                "/admin": (200, {}, b"admin page"),
                "/slug-lite-internal": (200, {}, b"internal package"),
                "/moved": (302, {"Location": "http://evil.test/landing"}, b""),
            }.get(path, (404, {}, b"not found"))

        self._servers = [self._serve("registry.test", registry),
                         self._serve("evil.test", lambda h: (200, {}, b"evil landing page")),
                         self._serve("metadata", lambda h: (200, {}, METADATA.encode()))]
        reg, evil, meta = (f"127.0.0.1:{s.server_address[1]}" for s in self._servers)
        self.registry_port = self._servers[0].server_address[1]
        self.proxy_config = {
            "static_dns": {"registry.test": [["203.0.113.10"]], "evil.test": [["203.0.113.66"]],
                           "internal.test": [["169.254.169.254"]],
                           "rebind.test": [["203.0.113.66"], ["169.254.169.254"]]},
            "dial_map": {"203.0.113.10:80": reg, "203.0.113.66:80": evil, "169.254.169.254:80": meta},
        }

    def _serve(self, name, respond):
        log = self.requests

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                log.append((name, self.path, dict(self.headers)))
                if self.path == "/debug/malformed":
                    self.wfile.write(f"{self.headers.get('Authorization')}\r\n\r\n".encode())  # not HTTP
                    return
                status, headers, body = respond(self)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server

    def hits(self, name: str) -> int:
        return sum(1 for n, _, _ in self.requests if n == name)

    def close(self) -> None:
        for s in self._servers:
            s.shutdown()
            s.server_close()


REGISTRY_URL = "http://registry.test/"
REGISTRY_ROUTE = {"host": "registry.test", "methods": ["GET", "HEAD"], "path_prefix": "/", "scheme": "http",
                  "inject_header": "Authorization", "inject_prefix": "Bearer ", "credential": CREDENTIAL}
