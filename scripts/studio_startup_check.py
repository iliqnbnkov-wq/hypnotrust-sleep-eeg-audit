"""Verify HTTP readiness and the first render in fresh, isolated Studio processes."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINTS = ("studio_ux.py", "studio.py")


def first_render(entrypoint: str) -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(ROOT / "app" / entrypoint, default_timeout=45).run()
    errors = [item.value for item in (*app.exception, *app.error)]
    if errors or not any(button.key == "nav_lab" for button in app.sidebar.button):
        raise RuntimeError(f"{entrypoint} failed its first render: {errors}")


def ready_server(entrypoint: str, env: dict[str, str]) -> float:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    opener = build_opener(ProxyHandler({}))
    command = [sys.executable, "-B", "-m", "streamlit", "run", str(ROOT / "app" / entrypoint),
               "--server.address=127.0.0.1", f"--server.port={port}",
               "--server.headless=true", "--server.maxUploadSize=512", "--browser.gatherUsageStats=false"]
    with tempfile.TemporaryFile() as log:
        start = time.perf_counter()
        server = subprocess.Popen(command, cwd=ROOT / "app", env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            while server.poll() is None and time.perf_counter() - start < 30:
                try:
                    with opener.open(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as response:
                        if response.status == 200 and response.read().strip() == b"ok":
                            return time.perf_counter() - start
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(0.05)
            log.seek(0)
            raise RuntimeError(f"{entrypoint} server did not become ready: {log.read().decode(errors='replace')}")
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", choices=ENTRYPOINTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.render:
        first_render(args.render)
        return
    results = {}
    with tempfile.TemporaryDirectory(prefix="hypnotrust-startup-") as directory:
        for entrypoint in ENTRYPOINTS:
            folder = Path(directory) / Path(entrypoint).stem
            folder.mkdir()
            env = os.environ | {"HYPNOTRUST_STUDIO_DATA": str(folder / "registry"),
                                "MPLCONFIGDIR": str(folder / "matplotlib"),
                                "_MNE_FAKE_HOME_DIR": str(folder),
                                "MPLBACKEND": "Agg"}
            server_seconds = ready_server(entrypoint, env)
            start = time.perf_counter()
            subprocess.run([sys.executable, "-B", __file__, "--render", entrypoint],
                           cwd=ROOT, env=env, check=True, timeout=60, stdout=subprocess.DEVNULL)
            results[entrypoint] = {"http_ready_seconds": round(server_seconds, 4),
                                   "first_render_seconds": round(time.perf_counter() - start, 4)}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
