"""
webapp/serve.py -- zero-dependency web demo (Python standard library only).

    python webapp/serve.py            # then open http://127.0.0.1:8765
    python webapp/serve.py --port 9000

Non-technical reviewers get: preset circuits, a gate builder (click gates to add them,
or type), a live histogram, a BB84 QKD panel (with/without eavesdropper) and a
teleportation panel. No Streamlit, FastAPI, Qiskit or internet needed.
Binds to 127.0.0.1 only (not reachable from other machines) by default.
"""
import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from webapp import demo_logic as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_BODY = 20_000


def _page():
    with open(os.path.join(HERE, "static", "index.html"), "rb") as f:
        return f.read()


class Handler(BaseHTTPRequestHandler):
    server_version = "QuantumDemo/1.0"

    def log_message(self, fmt, *args):          # keep the console quiet
        pass

    def _send(self, code, payload, ctype="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype != "application/json" else ""))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            self._send(200, _page(), "text/html")
        elif path == "/api/presets":
            self._send(200, {"presets": L.PRESETS, "gates": L.gate_help()})
        elif path == "/api/system":
            self._send(200, L.system_info())
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n < 0:                                   # rfile.read(-1) would block until the client closes the socket
                return self._send(400, {"error": "invalid Content-Length"})
            if n > MAX_BODY:
                return self._send(413, {"error": "request too large"})
            data = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            if self.path == "/api/circuit":
                res = L.run_circuit_text(data.get("text"), data.get("shots", 1000), data.get("seed", 1), data.get("backend", "auto"))
            elif self.path == "/api/qkd":
                res = L.run_qkd(data.get("qubits", 400), data.get("eavesdropper", False), data.get("seed", 1))
            elif self.path == "/api/teleport":
                res = L.run_teleport(data.get("theta", 1.2), data.get("phi", 0.5), data.get("seed", 1))
            else:
                return self._send(404, {"error": "not found"})
            self._send(200, res)
        except json.JSONDecodeError:
            self._send(400, {"error": "request body is not valid JSON"})
        except ValueError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:                    # never leak a traceback to the browser
            self._send(500, {"error": f"internal error: {type(e).__name__}"})


def make_server(host="127.0.0.1", port=8765):
    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = make_server(a.host, a.port)
    print(f"Quantum demo running at http://{a.host}:{a.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
