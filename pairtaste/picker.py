"""A local picker: two images side by side, click the one you prefer, every pick saved to JSON.

The server binds to 127.0.0.1 only, on the first free port from 9100 upward, and never opens a
browser. picks.json stores file names only, never paths.
"""

from __future__ import annotations

import json
import random
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import unquote

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
FIRST_PORT = 9100
PORT_TRIES = 200
MAX_BODY = 10_000
CONTENT_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                 ".webp": "image/webp", ".gif": "image/gif", ".bmp": "image/bmp"}


def list_images(folder: Path) -> list[str]:
    names = [p.name for p in Path(folder).iterdir()
             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".")]
    if len(names) < 2:
        raise ValueError(f"need at least two images in {folder}, found {len(names)}")
    return sorted(names)


def load_picks(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    data = json.loads(Path(path).read_text())
    return list(data.get("picks", []))


def save_picks(path: Path, picks: list[dict]) -> None:
    """Write atomically so a crash mid-write never leaves a broken file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "picks": picks}, indent=1) + "\n")
    tmp.replace(path)


class PairSampler:
    """Serve pairs so every image is shown about equally often and no pair repeats."""

    def __init__(self, names: list[str], seed: int = 0, history: list[dict] = ()):
        self.names = list(names)
        self.rng = random.Random(seed)
        self.shown = {n: 0 for n in self.names}
        self.seen: set[frozenset] = set()
        for pick in history:
            if pick.get("left") in self.shown and pick.get("right") in self.shown:
                self.mark(pick["left"], pick["right"])

    def mark(self, a: str, b: str) -> None:
        self.seen.add(frozenset((a, b)))
        self.shown[a] += 1
        self.shown[b] += 1

    def next_pair(self) -> tuple[str, str] | None:
        order = sorted(self.names, key=lambda n: (self.shown[n], self.rng.random()))
        for i, a in enumerate(order):
            for b in order[i + 1:]:
                if frozenset((a, b)) not in self.seen:
                    return (a, b) if self.rng.random() < 0.5 else (b, a)
        return None


class PickerState:
    def __init__(self, folder: Path, picks_path: Path, target: int, seed: int = 0):
        self.folder = Path(folder)
        self.names = list_images(self.folder)
        self.allowed = set(self.names)
        self.picks_path = Path(picks_path)
        self.picks = load_picks(self.picks_path)
        self.target = target
        self.sampler = PairSampler(self.names, seed, self.picks)
        self.lock = threading.Lock()
        self.pair = self.sampler.next_pair()

    def snapshot(self) -> dict:
        done = len(self.picks)
        pair = None if done >= self.target or self.pair is None else self.pair
        return {"done": done, "target": self.target,
                "pair": None if pair is None else {"left": pair[0], "right": pair[1]}}

    def pick(self, left: str, right: str, chose: str) -> dict:
        with self.lock:
            if self.pair is None or (left, right) != self.pair:
                raise ValueError("that pair is not the one on screen")
            if chose not in ("left", "right"):
                raise ValueError("chose must be 'left' or 'right'")
            self.picks.append({"left": left, "right": right, "chose": chose})
            save_picks(self.picks_path, self.picks)
            self.sampler.mark(left, right)
            self.pair = self.sampler.next_pair()
            return self.snapshot()

    def skip(self) -> dict:
        with self.lock:
            if self.pair is not None:
                self.sampler.mark(*self.pair)
                self.pair = self.sampler.next_pair()
            return self.snapshot()


def make_handler(state: PickerState):
    page = resources.files("pairtaste").joinpath("static/picker.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if self.path == "/":
                return self._send(200, page, "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self._json(200, state.snapshot())
            if self.path.startswith("/img/"):
                name = unquote(self.path[len("/img/"):])
                if name not in state.allowed:
                    return self._json(404, {"error": "unknown image"})
                ctype = CONTENT_TYPES.get(Path(name).suffix.lower(), "application/octet-stream")
                return self._send(200, (state.folder / name).read_bytes(), ctype)
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._json(413, {"error": "body too large"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/api/pick":
                    return self._json(200, state.pick(str(body.get("left")), str(body.get("right")),
                                                      str(body.get("chose"))))
                if self.path == "/api/skip":
                    return self._json(200, state.skip())
            except (ValueError, json.JSONDecodeError) as e:
                return self._json(400, {"error": str(e)})
            return self._json(404, {"error": "not found"})

    return Handler


def find_free_port(start: int = FIRST_PORT, host: str = "127.0.0.1") -> int:
    for port in range(start, start + PORT_TRIES):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port between {start} and {start + PORT_TRIES - 1}")


def start_server(state: PickerState, port: int | None = None) -> ThreadingHTTPServer:
    """Start serving in a background thread and return the server (call .shutdown() to stop)."""
    port = port or find_free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def terminal_loop(state: PickerState, read=input, write=print) -> int:
    """Same picking loop without a browser: type 1 or 2, s to skip, q to stop."""
    while True:
        snap = state.snapshot()
        if snap["pair"] is None:
            write(f"done: {snap['done']} picks saved to {state.picks_path.name}")
            return snap["done"]
        left, right = snap["pair"]["left"], snap["pair"]["right"]
        write(f"pick {snap['done'] + 1} of {snap['target']}:  1) {left}   2) {right}")
        answer = read("1, 2, s(kip) or q(uit): ").strip().lower()
        if answer == "q":
            return snap["done"]
        if answer == "s":
            state.skip()
        elif answer in ("1", "2"):
            state.pick(left, right, "left" if answer == "1" else "right")
