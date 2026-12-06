"""Record the demo screencast in two parts so each run fits a single command.

Part A: title card, dashboard audit, results tables.
Part B: district ranking, limits.
No narration, no burned-in captions.
"""

from __future__ import annotations

import http.server
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PORT = 8013
VIDEO_DIR = Path("docs/video/raw")


def serve_app() -> subprocess.Popen:
    return subprocess.Popen(
        ["python3", "-m", "uvicorn", "sortline.service:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        env={"PYTHONPATH": "src", "PATH": "/usr/local/bin:/usr/bin:/bin"},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def serve_docs() -> socketserver.TCPServer:
    handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory="docs", **k)
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", PORT + 1), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def part_a(page, app_url, docs_url):
    page.goto(f"{docs_url}/title.html", wait_until="load")
    page.wait_for_timeout(15000)
    page.goto(app_url, wait_until="load")
    page.wait_for_timeout(5000)
    page.click("#run")
    page.wait_for_timeout(25000)


def part_c(page, app_url, docs_url):
    page.goto(f"{docs_url}/results.html", wait_until="load")
    page.wait_for_timeout(18000)
    page.mouse.wheel(0, 430)
    page.wait_for_timeout(18000)


def part_b(page, app_url, docs_url):
    page.goto(app_url, wait_until="load")
    page.wait_for_timeout(4000)
    page.mouse.wheel(0, 620)
    page.wait_for_timeout(20000)
    page.goto(f"{docs_url}/limits.html", wait_until="load")
    page.wait_for_timeout(16000)


PARTS = {"a": part_a, "b": part_b, "c": part_c}


def main() -> None:
    part = sys.argv[1] if len(sys.argv) > 1 else "a"
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    app = serve_app()
    docs = serve_docs()
    time.sleep(4)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
            context = browser.new_context(
                viewport={"width": 1280, "height": 720},
                record_video_dir=str(VIDEO_DIR / part),
                record_video_size={"width": 1280, "height": 720},
            )
            page = context.new_page()
            PARTS[part](page, f"http://127.0.0.1:{PORT}/", f"http://127.0.0.1:{PORT+1}")
            context.close()
            browser.close()
    finally:
        app.terminate()
        docs.shutdown()
    print("recorded part", part, [str(v) for v in sorted((VIDEO_DIR / part).glob("*.webm"))])


if __name__ == "__main__":
    main()
