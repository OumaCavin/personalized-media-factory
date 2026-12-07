"""The GPU endpoint: a server that holds a GPU open for the agent.

An Endpoint in the course's sense is a GPU that keeps running while the
agent asks it for images, and that is stopped when the agent is done with
it. On a shared cluster the same thing is a Slurm job that loads the image
model once and waits for requests, and this module is what that job runs.

The protocol is three calls:

    POST /image     {"prompt": "...", "seed": 7}  -> {"path": ..., "seconds": ...}
    GET  /health                                    -> {"status": "ok"}
    POST /shutdown                                  -> {"status": "stopping"}

One request at a time. The pipeline is one object on one GPU, and two
generations in the same process at the same time would fight over it, so
the requests are taken one after another.

The server has no authentication. It listens on the compute node of a
cluster, where the only thing that can reach it is the login node and the
other jobs of the same user, and it is stopped as soon as the agent stops
it. A server that listens on the open internet needs a token in front of
it, and that is a different server.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

#: The name of the file that says where the endpoint is.
ENDPOINT_FILE = "endpoint.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ImageServer:
    """The GPU, the images it makes, and the file that says where it is."""

    def __init__(
        self,
        out: Path,
        width: int = 832,
        height: int = 480,
        steps: int = 20,
        seed: int = 7,
    ) -> None:
        self.out = out
        self.width = width
        self.height = height
        self.steps = steps
        self.seed = seed
        self.pipe: Any = None
        self.lock = threading.Lock()
        self.made = 0
        self.loaded_at: float | None = None

    def load(self) -> None:
        """Load the image model onto the GPU.

        The loading is the fixed cost of the endpoint: it is paid once, when
        the endpoint starts, and not once per image.
        """
        from mediagen.worker import load_sana_pipeline

        started = time.perf_counter()
        self.pipe = load_sana_pipeline()
        self.loaded_at = time.perf_counter()
        print(f"image model loaded in {self.loaded_at - started:.1f} s", flush=True)

    def generate(self, prompt: str, seed: int | None = None) -> tuple[str, float]:
        """Make one image and return where it was written and how long it took."""
        import torch

        with self.lock:
            if self.pipe is None:
                self.load()
            chosen = self.seed + self.made if seed is None else seed
            started = time.perf_counter()
            generator = torch.Generator(device="cuda").manual_seed(chosen)
            image = self.pipe(
                prompt=prompt,
                width=self.width,
                height=self.height,
                num_inference_steps=self.steps,
                guidance_scale=4.5,
                generator=generator,
            ).images[0]
            seconds = time.perf_counter() - started
            name = f"image-{self.made}.png"
            self.made += 1
            path = self.out / name
            image.save(path)
            print(f"{name}: {seconds:.1f} s", flush=True)
            self._record(prompt, chosen, seconds, name)
            return str(path), seconds

    def _record(self, prompt: str, seed: int, seconds: float, name: str) -> None:
        """Write one line of the log of what this endpoint made."""
        line = json.dumps(
            {
                "prompt": prompt,
                "seed": seed,
                "seconds": round(seconds, 3),
                "file": name,
                "at": _now(),
            }
        )
        with (self.out / "requests.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(line + chr(10))


def make_handler(server: ImageServer) -> type[BaseHTTPRequestHandler]:
    """The request handler, with the server it talks to inside it."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _reply(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - the name is the library's
            if self.path != "/health":
                self._reply(404, {"error": f"no such path: {self.path}"})
                return
            self._reply(
                200,
                {
                    "status": "ok",
                    "model": "sana",
                    "images": server.made,
                    "loaded": server.pipe is not None,
                },
            )

        def do_POST(self) -> None:  # noqa: N802 - the name is the library's
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                request = json.loads(raw.decode("utf-8") or "{}")
            except ValueError as exc:
                self._reply(400, {"error": f"the body is not JSON: {exc}"})
                return

            if self.path == "/image":
                prompt = str(request.get("prompt") or "").strip()
                if not prompt:
                    self._reply(400, {"error": "the request has no prompt"})
                    return
                try:
                    path, seconds = server.generate(prompt, request.get("seed"))
                except Exception as exc:  # a CUDA error, a missing checkpoint
                    self._reply(500, {"error": repr(exc)})
                    return
                self._reply(200, {"path": path, "seconds": seconds})
                return

            if self.path == "/shutdown":
                self._reply(200, {"status": "stopping"})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            self._reply(404, {"error": f"no such path: {self.path}"})

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[endpoint] {fmt % args}", flush=True)

    return Handler


def write_endpoint_file(out: Path, port: int, model: str = "sana") -> Path:
    """Write the file that says where the endpoint is.

    The agent waits for this file. It is written after the model is loaded,
    so a file that exists is a file that means the endpoint can answer.
    """
    host = socket.gethostname()
    try:
        address = socket.gethostbyname(host)
    except OSError:
        address = ""
    document = {
        "host": host,
        "ip": address,
        "port": port,
        "pid": os.getpid(),
        "model": model,
        "started_at": _now(),
    }
    path = out / ENDPOINT_FILE
    path.write_text(json.dumps(document, indent=2) + chr(10), encoding="utf-8")
    return path


def serve(
    out: Path,
    port: int = 0,
    host: str = "0.0.0.0",
    width: int = 832,
    height: int = 480,
    steps: int = 20,
    seed: int = 7,
    preload: bool = True,
) -> None:
    """Load the model, write the endpoint file and serve until stopped."""
    out.mkdir(parents=True, exist_ok=True)
    server = ImageServer(out=out, width=width, height=height, steps=steps, seed=seed)
    if preload:
        server.load()
    httpd = ThreadingHTTPServer((host, port), make_handler(server))
    actual = httpd.server_address[1]
    write_endpoint_file(out, actual)
    print(f"endpoint listening on {host}:{actual}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("endpoint stopped", flush=True)
    finally:
        httpd.server_close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mediagen-agent-endpoint",
        description="Hold a GPU open and answer image requests.",
    )
    parser.add_argument("--out", required=True, help="where the images are written")
    parser.add_argument("--port", type=int, default=0, help="the port to listen on")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="start listening before the model is loaded",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    serve(
        out=Path(args.out),
        port=args.port,
        host=args.host,
        width=args.width,
        height=args.height,
        steps=args.steps,
        seed=args.seed,
        preload=not args.no_preload,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
