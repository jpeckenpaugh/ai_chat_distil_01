#!/usr/bin/env python3
import argparse
import json
import os
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

from validate_phrase import run_validation


def read_json(path):
    with open(path, "r", encoding="ascii") as handle:
        return json.load(handle)


def list_runs(base_dir):
    runs = []
    if not os.path.isdir(base_dir):
        return runs
    for entry in os.listdir(base_dir):
        run_dir = os.path.join(base_dir, entry)
        if not os.path.isdir(run_dir):
            continue
        run_meta = os.path.join(run_dir, "run.json")
        if os.path.exists(run_meta):
            runs.append({"id": entry, "path": run_meta})
    return runs


def list_models(base_dir):
    models = []
    if os.path.exists(os.path.join(base_dir, "model.keras")):
        models.append(
            {"id": "root", "keras": os.path.join(base_dir, "model.keras"), "dir": base_dir}
        )
    for entry in os.listdir(base_dir):
        run_dir = os.path.join(base_dir, entry)
        if not os.path.isdir(run_dir):
            continue
        model_path = os.path.join(run_dir, "model.keras")
        if os.path.exists(model_path):
            models.append(
                {"id": entry, "keras": model_path, "dir": run_dir}
            )
    return models


ALLOWED_FILE_PREFIXES = [
    os.path.realpath("data/targets"),
    os.path.realpath("artifacts/validate"),
]


def is_allowed_path(path):
    real = os.path.realpath(path)
    return any(real.startswith(prefix + os.sep) or real == prefix for prefix in ALLOWED_FILE_PREFIXES)


class DashboardHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory=None, **kwargs):
        super().__init__(*args, directory=directory, **kwargs)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            self.path = "/dashboard.html"
            return super().do_GET()
        if parsed.path == "/api/manifest":
            return self._send_json(read_json("data/manifest.json"))
        if parsed.path == "/api/models":
            return self._send_json(list_models("artifacts/reconstruct"))
        if parsed.path == "/api/runs":
            return self._send_json(list_runs("artifacts/reconstruct"))
        if parsed.path == "/api/file":
            params = urllib.parse.parse_qs(parsed.query)
            rel_path = params.get("path", [None])[0]
            if not rel_path:
                return self._send_json({"error": "missing path"}, code=400)
            if rel_path.startswith("/"):
                rel_path = rel_path[1:]
            if not is_allowed_path(rel_path):
                return self._send_json({"error": "forbidden"}, code=403)
            if not os.path.exists(rel_path):
                return self._send_json({"error": "not found"}, code=404)
            return self._send_file(rel_path)
        if parsed.path == "/api/validate":
            params = urllib.parse.parse_qs(parsed.query)
            phrase = params.get("phrase", ["hello"])[0]
            mode = params.get("mode", ["full"])[0]
            model_id = params.get("model_id", ["root"])[0]
            models = list_models("artifacts/reconstruct")
            model = next((m for m in models if m["id"] == model_id), None)
            if not model:
                return self._send_json({"error": "model not found"}, code=404)
            tflite_path = os.path.join(model["dir"], "model.tflite")
            result = run_validation(
                "data/manifest.json",
                model["keras"],
                tflite_path,
                phrase,
                4,
                "artifacts/validate",
                mode=mode,
            )
            return self._send_json(result)
        return super().do_GET()

    def _send_json(self, payload, code=200):
        data = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path):
        try:
            with open(path, "rb") as handle:
                data = handle.read()
        except OSError:
            return self._send_json({"error": "not found"}, code=404)
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description="Dashboard server.")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args()

    handler = lambda *handler_args, **handler_kwargs: DashboardHandler(
        *handler_args, directory="html", **handler_kwargs
    )
    server = ThreadingHTTPServer((args.bind, args.port), handler)
    print(f"serving on http://{args.bind}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
