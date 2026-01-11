#!/usr/bin/env python3
import argparse
import base64
import json
import os
import sys
import subprocess
import urllib.parse
import wave
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from subprocess import Popen
from time import time

import numpy as np

from validate_phrase import load_manifest, load_vocab, run_postulate, run_validation
from add_word import add_word, generate_assets, generate_phonemes, upsert_word_from_wav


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
        for bit in ("int4", "int6", "int8", "int16"):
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
        for bit in ("int4", "int6", "int8", "int16"):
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


def populate_phonemes(manifest_path):
    manifest = read_json(manifest_path)
    if not manifest or "phrases" not in manifest:
        return {"added": [], "updated": [], "skipped": []}

    phoneme_inventory = [
        "AA0",
        "AA1",
        "AA2",
        "AE0",
        "AE1",
        "AE2",
        "AH0",
        "AH1",
        "AH2",
        "AO0",
        "AO1",
        "AO2",
        "AW0",
        "AW1",
        "AW2",
        "AY0",
        "AY1",
        "AY2",
        "EH0",
        "EH1",
        "EH2",
        "ER0",
        "ER1",
        "ER2",
        "EY0",
        "EY1",
        "EY2",
        "IH0",
        "IH1",
        "IH2",
        "IY0",
        "IY1",
        "IY2",
        "OW0",
        "OW1",
        "OW2",
        "OY0",
        "OY1",
        "OY2",
        "UH0",
        "UH1",
        "UH2",
        "UW0",
        "UW1",
        "UW2",
        "B",
        "CH",
        "D",
        "DH",
        "F",
        "G",
        "HH",
        "JH",
        "K",
        "L",
        "M",
        "N",
        "NG",
        "P",
        "R",
        "S",
        "SH",
        "T",
        "TH",
        "V",
        "W",
        "Y",
        "Z",
        "ZH",
    ]
    tts_map = {
        "AA": "ah",
        "AE": "a",
        "AH": "uh",
        "AO": "aw",
        "AW": "ow",
        "AY": "eye",
        "EH": "eh",
        "ER": "er",
        "EY": "ay",
        "IH": "ih",
        "IY": "ee",
        "OW": "oh",
        "OY": "oy",
        "UH": "uh",
        "UW": "oo",
        "B": "buh",
        "CH": "chuh",
        "D": "duh",
        "DH": "thuh",
        "F": "fuh",
        "G": "guh",
        "HH": "huh",
        "JH": "juh",
        "K": "kuh",
        "L": "luh",
        "M": "muh",
        "N": "nuh",
        "NG": "ng",
        "P": "puh",
        "R": "ruh",
        "S": "suh",
        "SH": "shuh",
        "T": "tuh",
        "TH": "thuh",
        "V": "vuh",
        "W": "wuh",
        "Y": "yuh",
        "Z": "zuh",
        "ZH": "zhuh",
    }
    added = []
    updated = []
    skipped = []
    for phoneme in phoneme_inventory:
        word = f"ph_{phoneme.lower()}"
        base = phoneme.rstrip("012")
        tts_text = tts_map.get(base, base.lower())
        existing = manifest["phrases"].get(word)
        if not existing:
            add_word(manifest_path, word, phonemes=[phoneme], tts_text=tts_text)
            added.append(word)
            continue
        existing_assets = generate_assets(
            word,
            manifest,
            phonemes=[phoneme],
            output_dir="data",
            tts_text=tts_text,
        )
        manifest["phrases"][word] = existing_assets
        updated.append(word)
    if updated:
        with open(manifest_path, "w", encoding="ascii") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
    return {
        "added": added,
        "updated": updated,
        "skipped": skipped,
        "total": len(phoneme_inventory),
    }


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


def list_refiners(base_dir):
    models = []
    if not os.path.isdir(base_dir):
        return models
    for name in sorted(os.listdir(base_dir)):
        run_dir = os.path.join(base_dir, name)
        if not os.path.isdir(run_dir):
            continue
        keras_path = os.path.join(run_dir, "model.keras")
        if not os.path.exists(keras_path):
            continue
        run_meta = os.path.join(run_dir, "run.json")
        run_data = read_json(run_meta) if os.path.exists(run_meta) else None
        models.append(
            {
                "id": name,
                "dir": run_dir,
                "keras": keras_path,
                "run": run_data,
                "sizes": {"keras": file_size(keras_path)},
            }
        )
    return models


def read_wav_float(path):
    with wave.open(path, "rb") as handle:
        channels = handle.getnchannels()
        sample_rate = handle.getframerate()
        sampwidth = handle.getsampwidth()
        frames = handle.readframes(handle.getnframes())
    if sampwidth != 2:
        raise ValueError(f"unsupported wav sample width: {sampwidth}")
    data = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return sample_rate, (data.astype(np.float32) / 32768.0)


def write_wav_float(path, sample_rate, samples):
    ensure_dir(os.path.dirname(path))
    samples = np.clip(samples, -1.0, 1.0)
    pcm = np.round(samples * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def build_refine_features(input_wave, phrase, word_to_id, phoneme_vocab, phonemes):
    target_len = input_wave.shape[0]
    word_vec = np.zeros(len(word_to_id), dtype=np.float32)
    word_id = word_to_id.get(phrase)
    if word_id is not None:
        word_vec[word_id] = 1.0
    phoneme_vec = np.zeros(len(phoneme_vocab), dtype=np.float32)
    for token in phonemes or []:
        idx = phoneme_vocab.get(token, phoneme_vocab.get("<unk>", 1))
        phoneme_vec[idx] += 1.0
    word_block = np.tile(word_vec[None, :], (target_len, 1))
    phoneme_block = np.tile(phoneme_vec[None, :], (target_len, 1))
    wave_block = input_wave.astype(np.float32).reshape(target_len, 1)
    return np.concatenate([wave_block, word_block, phoneme_block], axis=-1)


def apply_refiner(payload):
    refiner_id = payload.get("refiner_id")
    phrase = payload.get("phrase")
    inputs = payload.get("inputs") or {}
    if not refiner_id or not phrase:
        return {"error": "missing refiner_id or phrase"}
    refiners = list_refiners("artifacts/refine")
    refiner = next((r for r in refiners if r["id"] == refiner_id), None)
    if not refiner:
        return {"error": "refiner not found"}
    run_meta = refiner.get("run") or {}
    base_model_path = run_meta.get("base_model_path")
    if not base_model_path:
        base_model_id = run_meta.get("base_model")
        if base_model_id:
            if os.path.exists(base_model_id):
                base_model_path = (
                    os.path.join(base_model_id, "model.keras")
                    if os.path.isdir(base_model_id)
                    else base_model_id
                )
            else:
                base_model_path = os.path.join(
                    "artifacts", "reconstruct", base_model_id, "model.keras"
                )
    if not base_model_path or not os.path.exists(base_model_path):
        return {"error": "refiner base_model_path missing"}

    manifest = load_manifest("data/manifest.json")
    meta = manifest.get("phrases", {}).get(phrase)
    if not meta:
        return {"error": f"phrase not found: {phrase}"}
    base_dir = os.path.dirname(base_model_path)
    word_to_id, phoneme_vocab = load_vocab(base_dir, manifest)
    phonemes = meta.get("phonemes", [])
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))

    import tensorflow as tf

    model = tf.keras.models.load_model(refiner["keras"], safe_mode=False)
    outputs = {}
    for key, input_path in inputs.items():
        if not input_path:
            continue
        if not is_allowed_path(input_path):
            return {"error": f"forbidden path: {input_path}"}
        if not os.path.exists(input_path):
            return {"error": f"missing input: {input_path}"}
        sample_rate, wave_data = read_wav_float(input_path)
        if sample_rate != manifest["sample_rate"]:
            return {"error": "sample rate mismatch for refiner input"}
        if wave_data.shape[0] != target_len:
            if wave_data.shape[0] < target_len:
                pad = target_len - wave_data.shape[0]
                wave_data = np.pad(wave_data, (0, pad), mode="constant")
            else:
                wave_data = wave_data[:target_len]
        features = build_refine_features(
            wave_data, phrase, word_to_id, phoneme_vocab, phonemes
        )
        pred = model.predict(features[None, ...], verbose=0)[0]
        if pred.ndim > 1:
            pred = pred[:, 0]
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        out_path = os.path.join(
            "artifacts",
            "validate",
            f"{base_name}_refined_{refiner_id}.wav",
        )
        write_wav_float(out_path, manifest["sample_rate"], pred)
        outputs[f"{key}_path"] = out_path
    return outputs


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
    band_ranges = payload.get("band_ranges", "default")
    base_band_mode = payload.get("base_band_mode", "pair")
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
        "--band-ranges",
        str(band_ranges),
        "--base-band-mode",
        str(base_band_mode),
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


def run_refine_training(payload):
    run_id = payload.get("run_id") or f"refine_{int(time())}"
    if len(run_id) > 80:
        import hashlib
        digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]
        run_id = f"{run_id[:60].rstrip('-')}_h{digest}"
    epochs = str(payload.get("epochs", 100))
    batch_size = str(payload.get("batch_size", 2))
    base_model = payload.get("base_model") or ""

    log_path = os.path.join("artifacts/train_jobs", f"{run_id}.log")
    ensure_dir("artifacts/train_jobs")
    log_handle = open(log_path, "w", encoding="utf-8")

    cmd = [
        sys.executable,
        os.path.join(os.path.dirname(__file__), "train_refine.py"),
        "--epochs",
        epochs,
        "--batch-size",
        batch_size,
        "--base-model",
        base_model,
        "--run-id",
        run_id,
    ]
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
        "base_model": base_model,
        "epochs": epochs,
        "batch_size": batch_size,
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
    os.path.realpath("artifacts/refine"),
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
        if parsed.path == "/api/refine-models":
            return self._send_json(list_refiners("artifacts/refine"))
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
            else:
                refine_path = os.path.join("artifacts/refine", job_id, "run.json")
                if os.path.exists(refine_path):
                    run_meta = read_json(refine_path)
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
            post_hp_hz = float(params.get("post_hp_hz", ["0.0"])[0])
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
                post_highpass_hz=post_hp_hz,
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
        if parsed.path == "/api/refine-train":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return self._send_json({"error": "invalid json"}, code=400)
            job = run_refine_training(payload)
            return self._send_json(job, code=201)
        if parsed.path == "/api/refine-apply":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                return self._send_json({"error": "invalid json"}, code=400)
            result = apply_refiner(payload)
            return self._send_json(result, code=200)
        if parsed.path == "/api/flush":
            removed = flush_cache()
            return self._send_json({"removed": removed}, code=200)
        if parsed.path == "/api/populate-phonemes":
            result = populate_phonemes("data/manifest.json")
            return self._send_json(result, code=200)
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
