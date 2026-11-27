"""FlipSnap Mobile-First PWA & Vision Appraisal Server.

Run:
    .\.venv\Scripts\python.exe -m thriftlens.server
"""
from __future__ import annotations

import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .vision import appraise_image_data_url, get_available_providers

WEB_DIR = Path(__file__).resolve().parent / "web"


class FlipSnapHandler(BaseHTTPRequestHandler):
    server_version = "FlipSnap/0.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[FlipSnap] {self.address_string()} - {fmt % args}", flush=True)

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        ctype, _ = mimetypes.guess_type(str(path))
        if path.suffix == ".svg":
            ctype = "image/svg+xml"
        elif path.suffix == ".json":
            ctype = "application/manifest+json"
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_file(WEB_DIR / "index.html")
            return
        if path in ("/manifest.json", "/icon.svg"):
            self._send_file(WEB_DIR / path.lstrip("/"))
            return
        if path == "/api/config":
            self._send_json({"ok": True, "providers": get_available_providers()})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/scan":
            self._send_json({"error": "Endpoint not found"}, status=404)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
            return

        img = str(payload.get("image") or "").strip()
        if not img:
            self._send_json({"error": "Missing image payload"}, status=400)
            return

        try:
            res = appraise_image_data_url(
                img,
                gemini_key=payload.get("gemini_key"),
                openai_key=payload.get("openai_key"),
            )
            self._send_json({"ok": True, "appraisal": res})
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)


def run_server(host: str = "127.0.0.1", port: int = 8430) -> None:
    srv = ThreadingHTTPServer((host, port), FlipSnapHandler)
    print(f"\n  FlipSnap AI Profit Scanner running at http://{host}:{port}\n", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    p = int(os.environ.get("PORT", "8430"))
    run_server(port=p)
