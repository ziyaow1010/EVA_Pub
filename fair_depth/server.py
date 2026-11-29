"""Optional: run the stereo model in its own process / Python environment, so its dependencies do not clash with the
simulator's. Clients use fair_depth.RemoteStereoDepth(url).

  POST /depth   body = npz(left uint8 (H, W, 3), right uint8 (H, W, 3), K (3, 3), baseline_m)  ->  npz(depth float32 (H, W))
  GET  /        -> json: model, iterations, calls, mean seconds per call

usage: CUDA_VISIBLE_DEVICES=0 FOUNDATION_STEREO_REPO=/path/to/FoundationStereo python server.py [port] [iters]
"""
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from fair_depth import FoundationStereoDepth

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8931
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
MODEL = FoundationStereoDepth(iters=ITERS)
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        info = {"model": "FoundationStereo", "iters": ITERS, "calls": MODEL.calls,
                "mean_s": MODEL.seconds / max(MODEL.calls, 1)}
        self._send(json.dumps(info).encode(), "application/json")

    def do_POST(self):
        try:
            z = np.load(io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))))
            with LOCK:                                   # one GPU forward at a time
                d = MODEL(z["left"], z["right"], z["K"], float(z["baseline_m"]))
            out = io.BytesIO()
            np.savez(out, depth=d)
            self._send(out.getvalue(), "application/octet-stream")
        except Exception as ex:                          # report the error to the client instead of hanging it
            self._send(json.dumps({"error": repr(ex)}).encode(), "application/json", 500)


if __name__ == "__main__":
    print(f"fair-depth stereo service on :{PORT} (FoundationStereo, {ITERS} iterations)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
