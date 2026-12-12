"""Tiny token-protected exec/file server for a RunPod pod (reached through the HTTPS proxy, port 7000).
POST /sh  body=bash command -> runs it (timeout 100 s), returns combined output + exit code. Long jobs: nohup inside.
PUT  /f?p=PATH  body=bytes -> writes file.   GET /f?p=PATH -> file bytes."""
import http.server, os, subprocess, urllib.parse
TOKEN = os.environ["SRV_TOKEN"]

class H(http.server.BaseHTTPRequestHandler):
    def _ok(self):
        if self.headers.get("X-Token") != TOKEN:
            self.send_response(403); self.end_headers(); return False
        return True
    def _body(self):
        n = int(self.headers.get("Content-Length", 0)); return self.rfile.read(n)
    def _send(self, code, data):
        self.send_response(code); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_POST(self):
        if not self._ok(): return
        cmd = self._body().decode()
        try:
            r = subprocess.run(["bash", "-lc", cmd], capture_output=True, timeout=100)
            self._send(200, r.stdout + r.stderr + f"\n[exit {r.returncode}]".encode())
        except subprocess.TimeoutExpired as e:
            self._send(200, (e.stdout or b"") + b"\n[timeout]")
    def _path(self): return urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)["p"][0]
    def do_PUT(self):
        if not self._ok(): return
        p = self._path(); os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        open(p, "wb").write(self._body()); self._send(200, b"ok")
    def do_GET(self):
        if self.path.startswith("/ping"): return self._send(200, b"pong")
        if not self._ok(): return
        try: self._send(200, open(self._path(), "rb").read())
        except Exception as e: self._send(404, str(e).encode())
    def log_message(self, *a): pass

http.server.ThreadingHTTPServer(("0.0.0.0", 7000), H).serve_forever()
