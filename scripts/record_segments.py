"""Record the demo in fixed-duration segments, one video file per beat.

Each segment is recorded in its own browser context so the files can be trimmed
to an exact length and muxed against the narration clips.
"""

from __future__ import annotations

import http.server
import os
import random
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PORT = int(os.environ.get("DEMO_PORT", 8100 + random.randint(1, 60)))
OUT = Path("docs/video/segments")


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


def s1(page, app, docs):  # title card
    page.goto(f"{docs}/title.html", wait_until="load")
    page.wait_for_timeout(18000)


def s2(page, app, docs):  # audit a load
    page.goto(app, wait_until="load")
    page.wait_for_timeout(4000)
    page.click("#run")
    page.wait_for_timeout(23000)


def s3(page, app, docs):  # the numbers
    page.goto(f"{docs}/results.html", wait_until="load")
    page.wait_for_timeout(14000)
    page.mouse.wheel(0, 430)
    page.wait_for_timeout(13000)


def s4(page, app, docs):  # where to inspect
    page.goto(app, wait_until="load")
    page.wait_for_timeout(4000)
    page.mouse.wheel(0, 620)
    page.wait_for_timeout(18000)


def s5(page, app, docs):  # limits and close
    page.goto(f"{docs}/limits.html", wait_until="load")
    page.wait_for_timeout(22000)


SEGMENTS = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5}


def main() -> None:
    names = sys.argv[1:] or list(SEGMENTS)
    OUT.mkdir(parents=True, exist_ok=True)
    app = serve_app()
    docs = serve_docs()
    time.sleep(4)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
            for name in names:
                target = OUT / name
                target.mkdir(parents=True, exist_ok=True)
                for stale in target.glob("*.webm"):
                    stale.unlink()
                context = browser.new_context(
                    viewport={"width": 1280, "height": 720},
                    record_video_dir=str(target),
                    record_video_size={"width": 1280, "height": 720},
                )
                page = context.new_page()
                SEGMENTS[name](page, f"http://127.0.0.1:{PORT}/", f"http://127.0.0.1:{PORT+1}")
                context.close()
                print("recorded", name, [str(v) for v in sorted(target.glob("*.webm"))], flush=True)
            browser.close()
    finally:
        app.terminate()
        docs.shutdown()


if __name__ == "__main__":
    main()
