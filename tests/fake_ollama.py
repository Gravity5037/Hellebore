import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/api/tags":
            b = json.dumps({"models": [{"name": "qwen2.5-coder:1.5b"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        last = req["messages"][-1]["content"]
        b = json.dumps(
            {"message": {"role": "assistant", "content": f"[FAKE-LLM] you said: {last}"}}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def _announce(httpd):
    """Report the port we really bound, and who we are, to the parent.

    Written only when FAKE_OLLAMA_READY_FILE is set, after the bind, through
    a temp file and os.replace so the parent never reads a half-written file.
    """
    path = os.environ.get("FAKE_OLLAMA_READY_FILE")
    if not path:
        return
    info = {
        "pid": os.getpid(),
        "port": httpd.server_address[1],
        "nonce": os.environ.get("FAKE_OLLAMA_NONCE", ""),
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(info, fh)
    os.replace(tmp, path)


if __name__ == "__main__":
    port = int(os.environ.get("FAKE_OLLAMA_PORT", "11434"))
    httpd = HTTPServer(("127.0.0.1", port), H)
    _announce(httpd)
    httpd.serve_forever()
