#!/usr/bin/env python3
import argparse
import base64
import json
import os
import sys
import subprocess
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from subprocess import Popen
from time import time

from validate_phrase import run_validation, run_postulate
from add_word import add_word, upsert_word_from_wav


def read_json(path):
    try:
        with open(path, "r", encoding="ascii") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return {}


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


def file_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            file_path = os.path.join(root, name)
            try:
                total += os.path.getsize(file_path)
            except OSError:
                pass
    return total


def assets_stats(manifest_path):
    manifest = read_json(manifest_path)
    if not manifest or "phrases" not in manifest:
        return {}
    phrases = {}
    bands_dir = os.path.join("data", "derived")
    for phrase, meta in manifest["phrases"].items():
        items = {
            "target_wav": file_size(meta.get("target_wav", "")),
            "target_npy": file_size(meta.get("target_npy", "")),
            "derived_int16": file_size(meta.get("derived_int16_npy", "")),
            "phonemes": file_size(meta.get("phonemes_path", "")),
        }
        items["bands_meta"] = file_size(
            os.path.join(bands_dir, f"{phrase}_bands_meta.json")
        )
        for bit in ("int4", "int6", "int8"):
            items[f"band1_{bit}"] = file_size(
                os.path.join(bands_dir, f"{phrase}_band1_{bit}.npy")
            )
            items[f"band2_{bit}"] = file_size(
                os.path.join(bands_dir, f"{phrase}_band2_{bit}.npy")
            )
        hints = meta.get("hints_int16_npy", {})
        for name, path in hints.items():
            items[f"hint_{name}"] = file_size(path)
        full_total = sum(size for size in items.values() if size is not None)
        band_total = None
        for bit in ("int4", "int6", "int8"):
            b1 = items.get(f"band1_{bit}")
            b2 = items.get(f"band2_{bit}")
            if b1 is not None and b2 is not None:
                meta_size = items.get("bands_meta") or 0
                band_total = b1 + b2 + meta_size
                break
        total = band_total if band_total is not None else full_total
        phrases[phrase] = {
            "total_bytes": total,
            "total_bytes_full": full_total,
            "total_bytes_bands": band_total,
            "items": items,
        }
    return phrases


def list_models(base_dir):
    models = []
    if not os.path.isdir(base_dir):
        return models
    if os.path.exists(os.path.join(base_dir, "model.keras")):
        run_meta = os.path.join(base_dir, "run.json")
        run_data = read_json(run_meta) if os.path.exists(run_meta) else None
        tflite_path = os.path.join(base_dir, "model.tflite")
        models.append(
            {
                "id": "root",
                "keras": os.path.join(base_dir, "model.keras"),
                "tflite": tflite_path,
                "tflite_exists": os.path.exists(tflite_path),
                "saved_model": os.path.join(base_dir, "saved_model"),
                "dir": base_dir,
                "run": run_data,
                "sizes": {
                    "keras": file_size(os.path.join(base_dir, "model.keras")),
                    "tflite": file_size(tflite_path),
                    "saved_model": dir_size(os.path.join(base_dir, "saved_model")),
                },
            }
        )
    for entry in os.listdir(base_dir):
        run_dir = os.path.join(base_dir, entry)
        if not os.path.isdir(run_dir):
            continue
        model_path = os.path.join(run_dir, "model.keras")
        if os.path.exists(model_path):
            run_meta = os.path.join(run_dir, "run.json")
            run_data = read_json(run_meta) if os.path.exists(run_meta) else None
            tflite_path = os.path.join(run_dir, "model.tflite")
            models.append(
                {
                    "id": entry,
                    "keras": model_path,
                    "tflite": tflite_path,
                    "tflite_exists": os.path.exists(tflite_path),
                    "saved_model": os.path.join(run_dir, "saved_model"),
                    "dir": run_dir,
                    "run": run_data,
                    "sizes": {
                        "keras": file_size(model_path),
                        "tflite": file_size(tflite_path),
                        "saved_model": dir_size(os.path.join(run_dir, "saved_model")),
                    },
                }
            )
    return models


def convert_model(model_id):
    models = list_models("artifacts/reconstruct")
    model = next((m for m in models if m["id"] == model_id), None)
    if not model:
        return {"error": "model not found"}
    saved_model = os.path.join(model["dir"], "saved_model")
    output = os.path.join(model["dir"], "model.tflite")
    cmd = [
        sys.executable,
        os.path.join(os.path.dirname(__file__), "..", "scripts", "convert_tflite.py"),
        "--manifest",
        "data/manifest.json",
        "--saved-model",
        saved_model,
        "--output",
        output,
    ]
    process = Popen(
        cmd,
        cwd=os.path.join(os.path.dirname(__file__), ".."),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {"id": model_id, "pid": process.pid, "output": output}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def job_path(job_id):
    return os.path.join("artifacts/train_jobs", f"{job_id}.json")


def save_job(job_id, payload):
    ensure_dir("artifacts/train_jobs")
    with open(job_path(job_id), "w", encoding="ascii") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def load_job(job_id):
    path = job_path(job_id)
    if not os.path.exists(path):
        return None
    return read_json(path)


def is_running(pid):
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def run_training(payload):
    run_id = payload.get("run_id") or f"run_{int(time())}"
    if len(run_id) > 80:
        import hashlib
        digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]
        run_id = f"{run_id[:60].rstrip('-')}_h{digest}"
    epochs = str(payload.get("epochs", 100))
    batch_size = str(payload.get("batch_size", 2))
    hint_stride = str(payload.get("hint_stride", 4))
    hint_scale = str(payload.get("hint_scale", 1.0))
    disable_hints = bool(payload.get("disable_hints"))
    mask_derived_prob = str(payload.get("mask_derived_prob", 0.0))
    mask_hints_prob = str(payload.get("mask_hints_prob", 0.0))
    target_mode = payload.get("target_mode", "full")
    band_downsample = str(payload.get("band_downsample", 2))
    band_bits = str(payload.get("band_bits", 4))
    channels = str(payload.get("channels", 64))
    word_embed_dim = str(payload.get("word_embed_dim", 16))
    phoneme_embed_dim = str(payload.get("phoneme_embed_dim", 16))
    phrases = payload.get("phrases") or []

    log_path = os.path.join("artifacts/train_jobs", f"{run_id}.log")
    ensure_dir("artifacts/train_jobs")
    log_handle = open(log_path, "w", encoding="utf-8")

    cmd = [
        sys.executable,
        os.path.join(os.path.dirname(__file__), "..", "main.py"),
        "build",
        "--epochs",
        epochs,
        "--batch-size",
        batch_size,
        "--hint-stride",
        hint_stride,
        "--hint-scale",
        hint_scale,
        "--channels",
        channels,
        "--word-embed-dim",
        word_embed_dim,
        "--phoneme-embed-dim",
        phoneme_embed_dim,
        "--target-mode",
        target_mode,
        "--band-downsample",
        band_downsample,
        "--band-bits",
        band_bits,
        "--demo-output",
        "html/tflite_demo.html",
        "--run-id",
        run_id,
    ]
    if disable_hints:
        cmd.append("--disable-hints")
    if mask_derived_prob != "0.0":
        cmd += ["--mask-derived-prob", mask_derived_prob]
    if mask_hints_prob != "0.0":
        cmd += ["--mask-hints-prob", mask_hints_prob]
    if phrases:
        cmd += ["--phrases", *phrases]

    process = Popen(
        cmd,
        cwd=os.path.join(os.path.dirname(__file__), ".."),
        stdout=log_handle,
        stderr=log_handle,
    )
    job = {
        "id": run_id,
        "pid": process.pid,
        "log_path": log_path,
        "command": cmd,
        "start_time": int(time()),
        "phrases": phrases,
        "disable_hints": disable_hints,
        "target_mode": target_mode,
        "band_downsample": band_downsample,
        "band_bits": band_bits,
    }
    save_job(run_id, job)
    return job


def flush_cache():
    removed = []
    targets = [
        "data",
        "artifacts/reconstruct",
        "artifacts/validate",
        "artifacts/train_jobs",
    ]
    for path in targets:
        if not os.path.exists(path):
            continue
        if os.path.isdir(path):
            for root, dirs, files in os.walk(path, topdown=False):
                for name in files:
                    try:
                        os.remove(os.path.join(root, name))
                    except OSError:
                        pass
                for name in dirs:
                    try:
                        os.rmdir(os.path.join(root, name))
                    except OSError:
                        pass
            try:
                os.rmdir(path)
            except OSError:
                pass
        else:
            try:
                os.remove(path)
            except OSError:
                pass
        removed.append(path)
    ensure_dir("data")
    manifest_path = os.path.join("data", "manifest.json")
    empty_manifest = {
        "sample_rate": 24000,
        "target_seconds": 1.0,
        "voice": "Samantha",
        "rate": 180,
        "trim_threshold": 0.02,
        "hint_stride": 4,
        "mic_filter": {
            "enabled": True,
            "highpass_hz": 90,
            "lowpass_hz": 8000,
            "denoise_nf": -25,
        },
        "phrases": {},
    }
    with open(manifest_path, "w", encoding="ascii") as handle:
        json.dump(empty_manifest, handle, indent=2, sort_keys=True)
    return removed


def read_manifest():
    if not os.path.exists("data/manifest.json"):
        return {}
    return read_json("data/manifest.json")


def mic_filter_config(manifest):
    settings = manifest.get("mic_filter", {}) if manifest else {}
    enabled = settings.get("enabled", True)
    highpass = settings.get("highpass_hz", 90)
    lowpass = settings.get("lowpass_hz", 8000)
    denoise = settings.get("denoise_nf", -25)
    return {
        "enabled": enabled,
        "highpass": highpass,
        "lowpass": lowpass,
        "denoise": denoise,
    }


ALLOWED_FILE_PREFIXES = [
    os.path.realpath("data/derived"),
    os.path.realpath("data/targets"),
    os.path.realpath("artifacts/validate"),
    os.path.realpath("artifacts/train_jobs"),
    os.path.realpath("artifacts/postulate"),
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
            manifest = read_json("data/manifest.json")
            if not manifest:
                manifest = {"phrases": {}}
            return self._send_json(manifest)
        if parsed.path == "/api/assets":
            return self._send_json(assets_stats("data/manifest.json"))
        if parsed.path == "/api/models":
            return self._send_json(list_models("artifacts/reconstruct"))
        if parsed.path == "/api/runs":
            return self._send_json(list_runs("artifacts/reconstruct"))
        if parsed.path == "/api/train-status":
            params = urllib.parse.parse_qs(parsed.query)
            job_id = params.get("job_id", [None])[0]
            if not job_id:
                return self._send_json({"error": "missing job_id"}, code=400)
            job = load_job(job_id)
            if not job:
                return self._send_json({"error": "job not found"}, code=404)
            job["running"] = is_running(job.get("pid"))
            return self._send_json(job)
        if parsed.path == "/api/train-log":
            params = urllib.parse.parse_qs(parsed.query)
            job_id = params.get("job_id", [None])[0]
            if not job_id:
                return self._send_json({"error": "missing job_id"}, code=400)
            job = load_job(job_id)
            if not job:
                return self._send_json({"error": "job not found"}, code=404)
            log_path = job.get("log_path")
            max_bytes = int(params.get("max_bytes", [10000])[0])
            log_text = ""
            if log_path and os.path.exists(log_path):
                with open(log_path, "rb") as handle:
                    handle.seek(0, os.SEEK_END)
                    size = handle.tell()
                    handle.seek(max(0, size - max_bytes))
                    log_text = handle.read().decode("utf-8", errors="replace")
            running = is_running(job.get("pid"))
            run_meta = None
            run_path = os.path.join("artifacts/reconstruct", job_id, "run.json")
            if os.path.exists(run_path):
                run_meta = read_json(run_path)
            payload = {
                "id": job_id,
                "running": running,
                "log": log_text,
                "run_meta": run_meta,
            }
            return self._send_json(payload)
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
            post_fade_ms = float(params.get("post_fade_ms", ["20.0"])[0])
            post_rms = params.get("post_rms", ["1"])[0] != "0"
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
                post_fade_ms=post_fade_ms,
                post_rms_normalize=post_rms,
            )
            return self._send_json(result)
        return super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/train":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return self._send_json({"error": "invalid json"}, code=400)
            job = run_training(payload)
            return self._send_json(job, code=201)
        if parsed.path == "/api/flush":
            removed = flush_cache()
            return self._send_json({"removed": removed}, code=200)
        if parsed.path == "/api/word":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return self._send_json({"error": "invalid json"}, code=400)
            word = payload.get("word", "").strip().lower()
            phonemes = payload.get("phonemes") or None
            if not word:
                return self._send_json({"error": "missing word"}, code=400)
            try:
                result = add_word("data/manifest.json", word, phonemes=phonemes)
            except Exception as exc:
                return self._send_json({"error": str(exc)}, code=500)
            return self._send_json({"word": word, "assets": result}, code=201)
        if parsed.path == "/api/postulate":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return self._send_json({"error": "invalid json"}, code=400)
            word = payload.get("word", "").strip().lower()
            phonemes = payload.get("phonemes") or None
            model_id = payload.get("model_id", "root")
            mode = payload.get("mode", "full")
            post_fade_ms = float(payload.get("post_fade_ms", 20.0))
            post_rms = bool(payload.get("post_rms", True))
            source = payload.get("source", "manifest")
            if not word:
                return self._send_json({"error": "missing word"}, code=400)
            models = list_models("artifacts/reconstruct")
            model = next((m for m in models if m["id"] == model_id), None)
            if not model:
                return self._send_json({"error": "model not found"}, code=404)
            try:
                result = run_postulate(
                    "data/manifest.json",
                    model["keras"],
                    model["tflite"],
                    word,
                    4,
                    "artifacts/postulate",
                    vocab_dir=model["dir"],
                    phonemes=phonemes,
                    source=source,
                    mode=mode,
                    post_fade_ms=post_fade_ms,
                    post_rms_normalize=post_rms,
                )
            except Exception as exc:
                return self._send_json({"error": str(exc)}, code=500)
            return self._send_json(result, code=201)
        if parsed.path == "/api/convert":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return self._send_json({"error": "invalid json"}, code=400)
            model_id = payload.get("model_id")
            if not model_id:
                return self._send_json({"error": "missing model_id"}, code=400)
            result = convert_model(model_id)
            if result.get("error"):
                return self._send_json(result, code=404)
            return self._send_json(result, code=201)
        if parsed.path == "/api/upload":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return self._send_json({"error": "invalid json"}, code=400)
            word = payload.get("word", "").strip().lower()
            phonemes = payload.get("phonemes") or None
            audio_b64 = payload.get("audio_base64")
            mime_type = payload.get("mime_type", "audio/webm")
            if not word:
                return self._send_json({"error": "missing word"}, code=400)
            if not audio_b64:
                return self._send_json({"error": "missing audio"}, code=400)
            try:
                audio_bytes = base64.b64decode(audio_b64)
            except Exception:
                return self._send_json({"error": "invalid audio"}, code=400)
            manifest = read_manifest()
            filter_cfg = mic_filter_config(manifest)
            uploads_dir = os.path.join("artifacts", "mic_uploads")
            ensure_dir(uploads_dir)
            stamp = int(time())
            ext = "webm" if "webm" in mime_type else "wav"
            raw_path = os.path.join(uploads_dir, f"{word}_{stamp}.{ext}")
            with open(raw_path, "wb") as handle:
                handle.write(audio_bytes)
            wav_path = os.path.join(uploads_dir, f"{word}_{stamp}_24k.wav")
            cmd = ["ffmpeg", "-y", "-i", raw_path]
            if filter_cfg["enabled"]:
                filters = [
                    f"highpass=f={filter_cfg['highpass']}",
                    f"lowpass=f={filter_cfg['lowpass']}",
                    f"afftdn=nf={filter_cfg['denoise']}",
                ]
                cmd += ["-af", ",".join(filters)]
            cmd += ["-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", wav_path]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                return self._send_json(
                    {"error": "ffmpeg failed", "details": result.stderr}, code=500
                )
            try:
                assets = upsert_word_from_wav(
                    "data/manifest.json",
                    word,
                    wav_path,
                    phonemes=phonemes,
                    output_dir="data",
                )
            except Exception as exc:
                return self._send_json({"error": str(exc)}, code=500)
            return self._send_json({"word": word, "assets": assets}, code=201)
        return self._send_json({"error": "not found"}, code=404)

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
