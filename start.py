#!/usr/bin/env python3
"""Double-clickable launcher.

    python start.py                 # start the gateway, open the browser
    python start.py --no-browser    # start it and print the URLs
    python start.py --port 9000

Everything it does is also reachable as `python -m hsgateway`; this file only
exists so that a copied folder needs no terminal knowledge: double-click, or
`python start.py`, and the pages open.
"""

from __future__ import annotations

import os
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _bootstrap() -> None:
    """Run from the checkout, not from whatever directory the shell was in."""
    os.chdir(HERE)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))


def _open_later(port: int) -> None:
    def go() -> None:
        try:
            webbrowser.open(f"http://localhost:{port}/models")
        except Exception:  # noqa: BLE001 - headless machines have no browser
            pass

    threading.Timer(4.0, go).start()


def main() -> int:
    _bootstrap()
    argv = sys.argv[1:]
    if "--help" in argv or "-h" in argv:
        print(__doc__)
        return 0
    try:
        from hsgateway.__main__ import main as gateway_main  # noqa: PLC0415
        from hsgateway.config import load_settings  # noqa: PLC0415
    except ImportError as exc:
        print(f"missing dependency: {exc}\n", file=sys.stderr)
        print("install it first:\n\n    python -m pip install -e . -r requirements.txt\n"
              "    python -m pip install -r requirements-gpu.txt", file=sys.stderr)
        return 1

    port = 8000
    for index, token in enumerate(argv):
        if token == "--port" and index + 1 < len(argv):
            try:
                port = int(argv[index + 1])
            except ValueError:
                pass
        elif token.startswith("--port="):
            try:
                port = int(token.split("=", 1)[1])
            except ValueError:
                pass
    if "--no-browser" not in argv:
        _open_later(port)

    cleaned = [token for token in argv if token not in ("--no-browser",)]
    if not any(token in ("serve", "worker", "download", "info", "init", "open") for token in cleaned):
        cleaned = ["serve"] + cleaned
    return gateway_main(cleaned)


if __name__ == "__main__":
    raise SystemExit(main())
