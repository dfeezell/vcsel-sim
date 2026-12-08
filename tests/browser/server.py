"""Local server for the browser tests (tests/browser/ui_test.js).

Serves the repository and exposes vcsel_sim.api over HTTP (POST /api/<function>, JSON list of arguments), so
the GUI can be driven in a headless browser without downloading Pyodide: pyodide_shim.js stands in for
Pyodide and forwards each engine call here. The engine is the same Python code the site runs in Pyodide.

    python tests/browser/server.py [port]
"""
import http.server
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from vcsel_sim import api  # noqa: E402


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=REPO, **k)

    def log_message(self, *a):
        pass

    def do_POST(self):
        name = self.path.split("/api/", 1)[1]
        args = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if name == "import_vrt_bytes":
            args[0] = bytes(args[0])
        fn = getattr(api, name, None)
        out = fn(*args) if callable(fn) and not name.startswith("_") else json.dumps({"ok": False, "error": f"no api.{name}"})
        b = out.encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"serving {REPO} on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()
