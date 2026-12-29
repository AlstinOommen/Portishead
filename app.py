"""Local demonstration server. Run from the repository root."""

import inspect
import json
import sys
import webbrowser
from pathlib import Path
from wsgiref.simple_server import make_server

import torch
from generate import run

PORT = 8717


def application(env, start):
    def reply(status, body, kind="application/json"):
        start(
            status,
            [
                ("Content-Type", kind + "; charset=utf-8"),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
                (
                    "Content-Security-Policy",
                    "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
                ),
            ],
        )
        return [body]

    host = f"127.0.0.1:{PORT}"
    if (
        env.get("HTTP_HOST") != host
        or env.get("HTTP_ORIGIN", "http://" + host) != "http://" + host
    ):
        return reply("403 Forbidden", b"{}")
    route = env["REQUEST_METHOD"], env["PATH_INFO"]
    if route == ("GET", "/"):
        return reply(
            "200 OK", Path(__file__).with_name("index.html").read_bytes(), "text/html"
        )
    if route != ("POST", "/run"):
        return reply("404 Not Found", b"{}")
    try:
        size = int(env.get("CONTENT_LENGTH") or 0)
        if env.get("CONTENT_TYPE") != "application/json" or not 0 < size <= 2048:
            raise ValueError("Expected a short JSON request")
        args = json.loads(env["wsgi.input"].read(size))
        sig = inspect.signature(run)
        if not isinstance(args, dict):
            raise TypeError("Expected named fields")
        sig.bind(**args)
        for k, v in args.items():
            required = sig.parameters[k].annotation
            if type(v) is not required and not (required is float and type(v) is int):
                raise ValueError("Incorrect field type")
        return reply("200 OK", json.dumps(run(**args), allow_nan=False).encode())
    except (ValueError, TypeError, RecursionError) as exc:
        return reply("400 Bad Request", json.dumps({"error": str(exc)[:160]}).encode())


if __name__ == "__main__":
    torch.set_num_threads(2)
    try:
        server = make_server("127.0.0.1", PORT, application)
    except OSError as error:
        if error.errno not in (48, 98, 10048):
            raise
        server = make_server("127.0.0.1", 0, application)
        PORT = server.server_port
    with server:
        url = f"http://127.0.0.1:{PORT}"
        print(url, flush=True)
        if "--open" in sys.argv:
            webbrowser.open(url)
        server.serve_forever()
