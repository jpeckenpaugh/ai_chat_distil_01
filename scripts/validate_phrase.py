#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import wave
from time import time

import numpy as np
import tensorflow as tf

from add_word import generate_assets, generate_phonemes
from train_reconstruct import unpack_int4, unpack_int6


def get_litert_interpreter():
    try:
        from ai_edge_litert import interpreter as litert_interpreter
    except Exception as exc:
        return None, exc
    return litert_interpreter, None


def load_manifest(path):
    with open(path, "r", encoding="ascii") as handle:
        return json.load(handle)


def read_json(path):
    with open(path, "r", encoding="ascii") as handle:
        return json.load(handle)


def downsample_derived(derived, target_len):
    total = target_len * 2
    if derived.shape[0] < total:
        pad = total - derived.shape[0]
        derived = np.pad(derived, (0, pad), mode="constant")
    if derived.shape[0] > total:
        derived = derived[:total]
    paired = derived.reshape(target_len, 2)
    return paired.mean(axis=1)


def upsample_hint(hint, target_len, stride):
    up = np.repeat(hint, stride)
    if up.shape[0] < target_len:
        pad = target_len - up.shape[0]
        up = np.pad(up, (0, pad), mode="constant")
    if up.shape[0] > target_len:
        up = up[:target_len]
    return up


def build_phoneme_vocab(manifest):
    tokens = []
    for meta in manifest["phrases"].values():
        tokens.extend(meta.get("phonemes", []))

    unique = sorted(set(tokens))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token in unique:
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def phoneme_bow(tokens, vocab):
    vec = np.zeros(len(vocab), dtype=np.float32)
    for token in tokens:
        idx = vocab.get(token, vocab["<unk>"])
        vec[idx] += 1.0
    return vec


def write_pcm16_mono(path, sample_rate, samples):
    samples = samples.astype(np.int16, copy=False)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def rms_level(x):
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def match_rms(x, target_rms):
    if target_rms <= 0:
        return x
    current = rms_level(x)
    if current <= 0:
        return x
    return x * (target_rms / current)


def fade_out_tail(x, sample_rate, fade_ms):
    if fade_ms <= 0:
        return x
    fade_len = int(round(sample_rate * (fade_ms / 1000.0)))
    if fade_len <= 0:
        return x
    fade_len = min(fade_len, len(x))
    window = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    x[-fade_len:] *= window
    return x


def highpass_filter(x, sample_rate, cutoff_hz):
    if cutoff_hz <= 0:
        return x
    dt = 1.0 / float(sample_rate)
    rc = 1.0 / (2.0 * np.pi * float(cutoff_hz))
    alpha = rc / (rc + dt)
    y = np.empty_like(x)
    y[0] = x[0]
    for idx in range(1, len(x)):
        y[idx] = alpha * (y[idx - 1] + x[idx] - x[idx - 1])
    return y


def build_features(
    meta,
    manifest,
    hint_stride,
    mode="full",
    word_to_id=None,
    phoneme_vocab=None,
    time_dim=3,
):
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))
    if word_to_id is None:
        word_to_id = {word: i for i, word in enumerate(manifest["phrases"].keys())}
    if phoneme_vocab is None:
        phoneme_vocab = build_phoneme_vocab(manifest)
    word_count = len(word_to_id)

    base_mode = mode in ("word_phonemes", "word_only", "phonemes_only")
    if base_mode:
        base = np.zeros((target_len, 4), dtype=np.float32)
    else:
        derived = np.load(meta["derived_int16_npy"]).astype(np.float32) / 32767.0
        hints = {}
        for name, path in meta["hints_int16_npy"].items():
            scale = meta["hints_scale"][name]
            hints[name] = np.load(path).astype(np.float32) * scale

        derived_ds = downsample_derived(derived, target_len)
        f1 = upsample_hint(hints["f1"], target_len, hint_stride)
        f2 = upsample_hint(hints["f2"], target_len, hint_stride)
        integ = upsample_hint(hints["integral"], target_len, hint_stride)
        base = np.stack([derived_ds, f1, f2, integ], axis=-1)

    if time_dim:
        t = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        phase = 2.0 * np.pi * t
        time_block = np.stack([t, np.sin(phase), np.cos(phase)], axis=-1)
    else:
        time_block = np.zeros((target_len, 0), dtype=np.float32)
    amp_env = np.zeros(target_len, dtype=np.float32)
    if "amp_env_int16_npy" in meta:
        amp_env = np.load(meta["amp_env_int16_npy"]).astype(np.float32)
        amp_env = amp_env * float(meta.get("amp_env_scale", 1.0))
        idx = np.linspace(0, amp_env.shape[0] - 1, num=target_len, dtype=np.float32)
        amp_env = np.interp(idx, np.arange(amp_env.shape[0], dtype=np.float32), amp_env).astype(np.float32)
    rms_val = float(meta.get("rms_target", 0.0))
    rms_block = np.full(target_len, rms_val, dtype=np.float32)
    word_vec = np.zeros(word_count, dtype=np.float32)
    word_id = word_to_id.get(meta["phrase"])
    if word_id is not None:
        word_vec[word_id] = 1.0
    phoneme_vec = phoneme_bow(meta.get("phonemes", []), phoneme_vocab)

    word_block = np.tile(word_vec[None, :], (target_len, 1))
    phoneme_block = np.tile(phoneme_vec[None, :], (target_len, 1))

    if mode == "no_hints":
        base[:, 1:] = 0.0
    elif mode == "no_derived":
        base[:, 0] = 0.0
    elif mode == "word_phonemes":
        base[:, 0:4] = 0.0
    elif mode == "word_only":
        base[:, 0:4] = 0.0
        phoneme_block[:, :] = 0.0
    elif mode == "phonemes_only":
        base[:, 0:4] = 0.0
        word_block[:, :] = 0.0
    elif mode == "no_word":
        word_block[:, :] = 0.0
    elif mode == "no_phonemes":
        phoneme_block[:, :] = 0.0

    base = np.stack([base[:, 0], base[:, 1], base[:, 2], base[:, 3], amp_env, rms_block], axis=-1)
    features = np.concatenate([base, time_block, word_block, phoneme_block], axis=-1)
    return features.astype(np.float32)


def build_features_text(
    phrase,
    manifest,
    hint_stride,
    phonemes=None,
    mode="full",
    vocab_dir=None,
    time_dim=3,
):
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))
    if vocab_dir:
        word_path = os.path.join(vocab_dir, "word_to_id.json")
        phoneme_path = os.path.join(vocab_dir, "phoneme_vocab.json")
        if os.path.exists(word_path):
            with open(word_path, "r", encoding="ascii") as handle:
                word_to_id = json.load(handle)
        else:
            word_to_id = {word: i for i, word in enumerate(manifest["phrases"].keys())}
        if os.path.exists(phoneme_path):
            with open(phoneme_path, "r", encoding="ascii") as handle:
                phoneme_vocab = json.load(handle)
        else:
            phoneme_vocab = build_phoneme_vocab(manifest)
    else:
        word_to_id = {word: i for i, word in enumerate(manifest["phrases"].keys())}
        phoneme_vocab = build_phoneme_vocab(manifest)
    word_count = len(word_to_id)
    if phonemes is None:
        tokens = phrase.split()
        phonemes = []
        for token in tokens:
            phonemes.extend(generate_phonemes(token))

    base = np.zeros((target_len, 4), dtype=np.float32)
    if time_dim:
        t = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        phase = 2.0 * np.pi * t
        time_block = np.stack([t, np.sin(phase), np.cos(phase)], axis=-1)
    else:
        time_block = np.zeros((target_len, 0), dtype=np.float32)
    amp_env = np.zeros(target_len, dtype=np.float32)
    rms_block = np.zeros(target_len, dtype=np.float32)
    word_vec = np.zeros(word_count, dtype=np.float32)
    tokens = phrase.split()
    if tokens:
        for token in tokens:
            word_id = word_to_id.get(token)
            if word_id is not None:
                word_vec[word_id] += 1.0
    else:
        word_id = word_to_id.get(phrase)
        if word_id is not None:
            word_vec[word_id] = 1.0
    phoneme_vec = phoneme_bow(phonemes, phoneme_vocab)

    word_block = np.tile(word_vec[None, :], (target_len, 1))
    phoneme_block = np.tile(phoneme_vec[None, :], (target_len, 1))

    if mode == "no_hints" or mode == "no_derived":
        base[:, :] = 0.0
    elif mode == "word_phonemes":
        base[:, 0:4] = 0.0
    elif mode == "word_only":
        base[:, 0:4] = 0.0
        phoneme_block[:, :] = 0.0
    elif mode == "phonemes_only":
        base[:, 0:4] = 0.0
        word_block[:, :] = 0.0
    elif mode == "no_word":
        word_block[:, :] = 0.0
    elif mode == "no_phonemes":
        phoneme_block[:, :] = 0.0

    base = np.stack([base[:, 0], base[:, 1], base[:, 2], base[:, 3], amp_env, rms_block], axis=-1)
    features = np.concatenate([base, time_block, word_block, phoneme_block], axis=-1)
    return features.astype(np.float32)

def load_target_wave(meta):
    return np.load(meta["target_npy"]).astype(np.float32)


def similarity_stats(pred, target):
    diff = pred - target
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff**2))
    denom = (np.linalg.norm(pred) * np.linalg.norm(target)) + 1e-8
    corr = float(np.dot(pred, target) / denom)
    return {"mae": mae, "mse": mse, "corr": corr}


def play_wav(path):
    subprocess.run(["afplay", path], check=False)


def run_validation(
    manifest_path,
    model_path,
    tflite_path,
    phrase,
    hint_stride,
    output_dir,
    mode="full",
    post_fade_ms=20.0,
    post_rms_normalize=True,
    post_highpass_hz=0.0,
):
    def load_run_meta(path):
        base = os.path.dirname(path)
        run_path = os.path.join(base, "run.json")
        if os.path.exists(run_path):
            return read_json(run_path)
        return {}

    def upsample_bands(bands, target_len, downsample):
        if bands.ndim != 2 or bands.shape[1] != 2:
            return bands
        up = np.repeat(bands, downsample, axis=0)
        if up.shape[0] < target_len:
            pad = target_len - up.shape[0]
            up = np.pad(up, ((0, pad), (0, 0)), mode="constant")
        if up.shape[0] > target_len:
            up = up[:target_len]
        return up.sum(axis=1)
    def load_base_bands(run_meta, phrase):
        base_path = run_meta.get("base_bands_path")
        if not base_path or not os.path.exists(base_path):
            return None
        meta_path = os.path.join(os.path.dirname(base_path), "base_bands_meta.json")
        if not os.path.exists(meta_path):
            return None
        with open(meta_path, "r", encoding="ascii") as handle:
            meta = json.load(handle)
        scales = meta.get("scales", {})
        band_len = int(meta.get("length", 0))
        base_channels = int(meta.get("base_channels", 2))
        if band_len <= 0:
            return None
        raw = np.load(base_path)
        bits = int(meta.get("bits", 8))
        word_to_id, _ = load_vocab(os.path.dirname(model_path), manifest)
        idx = word_to_id.get(phrase)
        if idx is None:
            return None
        entry = scales.get(phrase)
        if not entry:
            return None
        if bits == 4:
            q1 = unpack_int4(raw[idx, :, 0].astype(np.uint8), band_len)
            q2 = (
                unpack_int4(raw[idx, :, 1].astype(np.uint8), band_len)
                if base_channels > 1
                else None
            )
        elif bits == 6:
            q1 = unpack_int6(raw[idx, :, 0].astype(np.uint8), band_len)
            q2 = (
                unpack_int6(raw[idx, :, 1].astype(np.uint8), band_len)
                if base_channels > 1
                else None
            )
        elif bits == 16:
            q1 = raw[idx, :, 0].astype(np.int16)
            q2 = raw[idx, :, 1].astype(np.int16) if base_channels > 1 else None
        else:
            q1 = raw[idx, :, 0].astype(np.int8).astype(np.int16)
            q2 = raw[idx, :, 1].astype(np.int8).astype(np.int16) if base_channels > 1 else None
        base = np.zeros((band_len, 2), dtype=np.float32)
        scale1 = float(entry.get("scale_band1", 1.0))
        scale2 = float(entry.get("scale_band2", scale1))
        if base_channels == 1:
            base_avg = q1.astype(np.float32) * scale1
            base[:, 0] = base_avg
            base[:, 1] = base_avg
        else:
            base[:, 0] = q1.astype(np.float32) * scale1
            base[:, 1] = q2.astype(np.float32) * scale2
        return base
    manifest = load_manifest(manifest_path)
    if phrase not in manifest["phrases"]:
        raise ValueError(f"unknown phrase: {phrase}")

    meta = dict(manifest["phrases"][phrase])
    meta["phrase"] = phrase
    run_dir = os.path.dirname(model_path)
    word_to_id, phoneme_vocab = load_vocab(run_dir, manifest)
    run_meta = load_run_meta(model_path)
    time_dim = int(run_meta.get("time_dim", 0))
    base_bands = load_base_bands(run_meta, phrase)
    features = build_features(
        meta,
        manifest,
        hint_stride,
        mode=mode,
        word_to_id=word_to_id,
        phoneme_vocab=phoneme_vocab,
        time_dim=time_dim,
    )
    target = load_target_wave(meta)

    keras_model = tf.keras.models.load_model(model_path, safe_mode=False)
    pred = keras_model.predict({"features": features[None, ...]}, verbose=0)[0]
    if pred.ndim == 2:
        if base_bands is not None and pred.shape == base_bands.shape:
            pred = pred + base_bands
        downsample = int(run_meta.get("band_downsample", 2))
        pred = upsample_bands(pred, target.shape[0], downsample)
    if pred.ndim == 2 and pred.shape[1] == 2:
        pred = pred.sum(axis=1)
    pred = fade_out_tail(pred, manifest["sample_rate"], post_fade_ms)
    if post_highpass_hz:
        pred = highpass_filter(pred, manifest["sample_rate"], post_highpass_hz)
    if post_rms_normalize:
        target_rms = meta.get("rms_target")
        if target_rms is None:
            target_rms = rms_level(target)
        pred = match_rms(pred, float(target_rms))

    os.makedirs(output_dir, exist_ok=True)
    stem = f"{phrase}_{mode}"
    pred_path = os.path.join(output_dir, f"{stem}_pred.wav")
    target_path = meta["target_wav"]

    pred_pcm = np.clip(np.round(pred * 32767.0), -32768, 32767).astype(np.int16)
    write_pcm16_mono(pred_path, manifest["sample_rate"], pred_pcm)

    stats = similarity_stats(pred, target)

    tflite_pred = None
    tflite_path_out = None
    tflite_stats = None
    if os.path.exists(tflite_path):
        litert_interpreter, litert_error = get_litert_interpreter()
        if litert_interpreter is not None:
            interpreter = litert_interpreter.Interpreter(model_path=tflite_path)
        else:
            interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        for detail in input_details:
            name = detail["name"]
            if "features" in name:
                interpreter.set_tensor(
                    detail["index"], features[None, ...].astype(np.float32)
                )
        interpreter.invoke()
        output_details = interpreter.get_output_details()
        tflite_pred = interpreter.get_tensor(output_details[0]["index"])[0]
        if tflite_pred.ndim == 2:
            if base_bands is not None and tflite_pred.shape == base_bands.shape:
                tflite_pred = tflite_pred + base_bands
            downsample = int(run_meta.get("band_downsample", 2))
            tflite_pred = upsample_bands(tflite_pred, target.shape[0], downsample)
        if tflite_pred.ndim == 2 and tflite_pred.shape[1] == 2:
            tflite_pred = tflite_pred.sum(axis=1)
        tflite_pred = fade_out_tail(
            tflite_pred, manifest["sample_rate"], post_fade_ms
        )
        if post_highpass_hz:
            tflite_pred = highpass_filter(
                tflite_pred, manifest["sample_rate"], post_highpass_hz
            )
        if post_rms_normalize:
            target_rms = meta.get("rms_target")
            if target_rms is None:
                target_rms = rms_level(target)
            tflite_pred = match_rms(tflite_pred, float(target_rms))
        tflite_path_out = os.path.join(output_dir, f"{stem}_pred_tflite.wav")
        tflite_pcm = np.clip(
            np.round(tflite_pred * 32767.0), -32768, 32767
        ).astype(np.int16)
        write_pcm16_mono(tflite_path_out, manifest["sample_rate"], tflite_pcm)
        tflite_stats = similarity_stats(tflite_pred, target)

    input_bytes = None
    base_bytes = None
    base_path = run_meta.get("base_bands_path")
    if base_path and os.path.exists(base_path):
        meta_path = os.path.join(os.path.dirname(base_path), "base_bands_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="ascii") as handle:
                meta = json.load(handle)
            band_len = int(meta.get("length", 0))
            bits = int(meta.get("bits", 8))
            base_channels = int(meta.get("base_channels", 2))
            if band_len > 0:
                if bits == 4:
                    bytes_per_band = (band_len + 1) // 2
                elif bits == 6:
                    bytes_per_band = (band_len * 6 + 7) // 8
                elif bits == 16:
                    bytes_per_band = band_len * 2
                else:
                    bytes_per_band = band_len
                base_bytes = bytes_per_band * base_channels
        if base_bytes is None:
            try:
                base_bytes = os.path.getsize(base_path)
            except OSError:
                base_bytes = None
    if mode not in BASE_FREE_MODES:
        try:
            input_bytes = os.path.getsize(meta["derived_int16_npy"])
        except OSError:
            input_bytes = None
    if input_bytes is None:
        input_bytes = 0
    if base_bytes is None:
        base_bytes = 0
    input_bytes += base_bytes
    generated_bytes = None
    try:
        generated_bytes = os.path.getsize(pred_path)
    except OSError:
        generated_bytes = None
    return {
        "phrase": phrase,
        "mode": mode,
        "target_path": target_path,
        "keras_path": pred_path,
        "keras_stats": stats,
        "tflite_path": tflite_path_out,
        "tflite_stats": tflite_stats,
        "input_bytes": input_bytes,
        "generated_bytes": generated_bytes,
        "effective_hints_used": mode not in ("no_hints",) + BASE_FREE_MODES,
    }


def run_postulate(
    manifest_path,
    model_path,
    tflite_path,
    phrase,
    hint_stride,
    output_dir,
    vocab_dir=None,
    phonemes=None,
    source="manifest",
    mode="full",
    post_fade_ms=20.0,
    post_rms_normalize=True,
    generate_only=False,
):
    def load_run_meta(path):
        base = os.path.dirname(path)
        run_path = os.path.join(base, "run.json")
        if os.path.exists(run_path):
            return read_json(run_path)
        return {}

    def upsample_bands(bands, target_len, downsample):
        if bands.ndim != 2 or bands.shape[1] != 2:
            return bands
        up = np.repeat(bands, downsample, axis=0)
        if up.shape[0] < target_len:
            pad = target_len - up.shape[0]
            up = np.pad(up, ((0, pad), (0, 0)), mode="constant")
        if up.shape[0] > target_len:
            up = up[:target_len]
        return up.sum(axis=1)
    def load_base_bands(run_meta, phrase):
        base_path = run_meta.get("base_bands_path")
        if not base_path or not os.path.exists(base_path):
            return None
        meta_path = os.path.join(os.path.dirname(base_path), "base_bands_meta.json")
        if not os.path.exists(meta_path):
            return None
        with open(meta_path, "r", encoding="ascii") as handle:
            meta = json.load(handle)
        scales = meta.get("scales", {})
        band_len = int(meta.get("length", 0))
        base_channels = int(meta.get("base_channels", 2))
        if band_len <= 0:
            return None
        raw = np.load(base_path)
        bits = int(meta.get("bits", 8))
        word_to_id, _ = load_vocab(os.path.dirname(model_path), manifest)
        idx = word_to_id.get(phrase)
        if idx is None:
            return None
        entry = scales.get(phrase)
        if not entry:
            return None
        if bits == 4:
            q1 = unpack_int4(raw[idx, :, 0].astype(np.uint8), band_len)
            q2 = (
                unpack_int4(raw[idx, :, 1].astype(np.uint8), band_len)
                if base_channels > 1
                else None
            )
        elif bits == 6:
            q1 = unpack_int6(raw[idx, :, 0].astype(np.uint8), band_len)
            q2 = (
                unpack_int6(raw[idx, :, 1].astype(np.uint8), band_len)
                if base_channels > 1
                else None
            )
        elif bits == 16:
            q1 = raw[idx, :, 0].astype(np.int16)
            q2 = raw[idx, :, 1].astype(np.int16) if base_channels > 1 else None
        else:
            q1 = raw[idx, :, 0].astype(np.int8).astype(np.int16)
            q2 = raw[idx, :, 1].astype(np.int8).astype(np.int16) if base_channels > 1 else None
        base = np.zeros((band_len, 2), dtype=np.float32)
        scale1 = float(entry.get("scale_band1", 1.0))
        scale2 = float(entry.get("scale_band2", scale1))
        if base_channels == 1:
            base_avg = q1.astype(np.float32) * scale1
            base[:, 0] = base_avg
            base[:, 1] = base_avg
        else:
            base[:, 0] = q1.astype(np.float32) * scale1
            base[:, 1] = q2.astype(np.float32) * scale2
        return base

    manifest = load_manifest(manifest_path)
    run_id = f"{phrase}_{int(time())}"
    run_dir = os.path.join(output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    manifest_entry = manifest.get("phrases", {}).get(phrase)
    if source == "text":
        meta = {"phrase": phrase}
    elif source == "manifest":
        if not manifest_entry:
            raise ValueError(f"word not found in manifest: {phrase}")
        assets = dict(manifest_entry)
        meta = dict(assets)
        meta["phrase"] = phrase
    elif source == "mic":
        if not manifest_entry:
            raise ValueError(f"word not found in manifest: {phrase}")
        if manifest_entry.get("source") != "mic":
            raise ValueError(f"word source is not mic: {phrase}")
        assets = dict(manifest_entry)
        meta = dict(assets)
        meta["phrase"] = phrase
    elif source == "tts":
        assets = generate_assets(phrase, manifest, phonemes=phonemes, output_dir=run_dir)
        meta = dict(assets)
        meta["phrase"] = phrase
    else:
        raise ValueError(f"unknown source: {source}")

    word_to_id = None
    phoneme_vocab = None
    word_known = False
    if vocab_dir:
        word_path = os.path.join(vocab_dir, "word_to_id.json")
        phoneme_path = os.path.join(vocab_dir, "phoneme_vocab.json")
        if os.path.exists(word_path):
            with open(word_path, "r", encoding="ascii") as handle:
                word_to_id = json.load(handle)
        if os.path.exists(phoneme_path):
            with open(phoneme_path, "r", encoding="ascii") as handle:
                phoneme_vocab = json.load(handle)
        if word_to_id is not None:
            word_known = phrase in word_to_id

    tokens = phrase.split()
    run_meta = load_run_meta(model_path)
    time_dim = int(run_meta.get("time_dim", 0))
    base_bands = load_base_bands(run_meta, phrase)
    if source == "text":
        resolved_phonemes = phonemes
        if resolved_phonemes is None:
            resolved_phonemes = []
            for token in tokens:
                resolved_phonemes.extend(generate_phonemes(token))
        phonemes = resolved_phonemes
        features = build_features_text(
            phrase,
            manifest,
            hint_stride,
            phonemes=resolved_phonemes,
            mode=mode,
            vocab_dir=vocab_dir,
            time_dim=time_dim,
        )
        target = None
        post_rms_normalize = False
    else:
        features = build_features(
            meta,
            manifest,
            hint_stride,
            mode=mode,
            word_to_id=word_to_id,
            phoneme_vocab=phoneme_vocab,
            time_dim=time_dim,
        )
        target = load_target_wave(meta)
        if phonemes is None:
            phonemes = meta.get("phonemes", [])

    keras_model = tf.keras.models.load_model(model_path, safe_mode=False)
    pred = keras_model.predict({"features": features[None, ...]}, verbose=0)[0]
    if pred.ndim == 2:
        if base_bands is not None and pred.shape == base_bands.shape:
            pred = pred + base_bands
        downsample = int(run_meta.get("band_downsample", 2))
        target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))
        pred = upsample_bands(pred, target_len, downsample)
    if pred.ndim == 2 and pred.shape[1] == 2:
        pred = pred.sum(axis=1)
    pred = fade_out_tail(pred, manifest["sample_rate"], post_fade_ms)
    if post_rms_normalize:
        target_rms = meta.get("rms_target")
        if target_rms is None and target is not None:
            target_rms = rms_level(target)
        if target_rms is not None:
            pred = match_rms(pred, float(target_rms))

    stem = f"{phrase}_{mode}"
    pred_path = os.path.join(run_dir, f"{stem}_pred.wav")
    pred_pcm = np.clip(np.round(pred * 32767.0), -32768, 32767).astype(np.int16)
    write_pcm16_mono(pred_path, manifest["sample_rate"], pred_pcm)

    target_path = meta.get("target_wav") if target is not None else None
    stats = similarity_stats(pred, target) if target is not None else None

    tflite_pred = None
    tflite_path_out = None
    tflite_stats = None
    if os.path.exists(tflite_path):
        litert_interpreter, _ = get_litert_interpreter()
        if litert_interpreter is not None:
            interpreter = litert_interpreter.Interpreter(model_path=tflite_path)
        else:
            interpreter = tf.lite.Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        for detail in input_details:
            name = detail["name"]
            if "features" in name:
                interpreter.set_tensor(
                    detail["index"], features[None, ...].astype(np.float32)
                )
        interpreter.invoke()
        output_details = interpreter.get_output_details()
        tflite_pred = interpreter.get_tensor(output_details[0]["index"])[0]
        if tflite_pred.ndim == 2:
            if base_bands is not None and tflite_pred.shape == base_bands.shape:
                tflite_pred = tflite_pred + base_bands
            downsample = int(run_meta.get("band_downsample", 2))
            target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))
            tflite_pred = upsample_bands(tflite_pred, target_len, downsample)
        if tflite_pred.ndim == 2 and tflite_pred.shape[1] == 2:
            tflite_pred = tflite_pred.sum(axis=1)
        tflite_pred = fade_out_tail(
            tflite_pred, manifest["sample_rate"], post_fade_ms
        )
        if post_rms_normalize:
            target_rms = meta.get("rms_target")
            if target_rms is None and target is not None:
                target_rms = rms_level(target)
            if target_rms is not None:
                tflite_pred = match_rms(tflite_pred, float(target_rms))
        tflite_path_out = os.path.join(run_dir, f"{stem}_pred_tflite.wav")
        tflite_pcm = np.clip(
            np.round(tflite_pred * 32767.0), -32768, 32767
        ).astype(np.int16)
        write_pcm16_mono(tflite_path_out, manifest["sample_rate"], tflite_pcm)
        tflite_stats = similarity_stats(tflite_pred, target) if target is not None else None

    input_bytes = None
    base_bytes = None
    base_path = run_meta.get("base_bands_path")
    if base_path and os.path.exists(base_path):
        meta_path = os.path.join(os.path.dirname(base_path), "base_bands_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="ascii") as handle:
                meta = json.load(handle)
            band_len = int(meta.get("length", 0))
            bits = int(meta.get("bits", 8))
            base_channels = int(meta.get("base_channels", 2))
            if band_len > 0:
                if bits == 4:
                    bytes_per_band = (band_len + 1) // 2
                elif bits == 6:
                    bytes_per_band = (band_len * 6 + 7) // 8
                elif bits == 16:
                    bytes_per_band = band_len * 2
                else:
                    bytes_per_band = band_len
                base_bytes = bytes_per_band * base_channels
        if base_bytes is None:
            try:
                base_bytes = os.path.getsize(base_path)
            except OSError:
                base_bytes = None
    if source != "text" and mode not in BASE_FREE_MODES:
        try:
            input_bytes = os.path.getsize(meta["derived_int16_npy"])
        except OSError:
            input_bytes = None
    if input_bytes is None:
        input_bytes = 0
    if base_bytes is None:
        base_bytes = 0
    input_bytes += base_bytes
    generated_bytes = None
    try:
        generated_bytes = os.path.getsize(pred_path)
    except OSError:
        generated_bytes = None
    pred_peak = float(np.max(np.abs(pred))) if pred.size else 0.0
    pred_rms = rms_level(pred) if pred.size else 0.0
    return {
        "phrase": phrase,
        "mode": mode,
        "word_known": word_known,
        "source": source,
        "tokens": tokens,
        "phoneme_count": len(phonemes or []),
        "target_path": target_path,
        "keras_path": pred_path,
        "keras_stats": stats,
        "tflite_path": tflite_path_out,
        "tflite_stats": tflite_stats,
        "input_bytes": input_bytes,
        "generated_bytes": generated_bytes,
        "effective_hints_used": mode not in ("no_hints",) + BASE_FREE_MODES,
        "pred_peak": pred_peak,
        "pred_rms": pred_rms,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate a phrase output.")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--model", default="artifacts/reconstruct/model.keras")
    parser.add_argument("--tflite-model", default="artifacts/reconstruct/model.tflite")
    parser.add_argument("--phrase", default="hello")
    parser.add_argument("--mode", default="full")
    parser.add_argument("--hint-stride", type=int, default=4)
    parser.add_argument("--output-dir", default="artifacts/validate")
    parser.add_argument("--post-fade-ms", type=float, default=20.0)
    parser.add_argument("--post-rms-normalize", action="store_true")
    parser.add_argument("--no-post-rms-normalize", action="store_true")
    parser.add_argument("--no-play", action="store_true")
    args = parser.parse_args()

    result = run_validation(
        args.manifest,
        args.model,
        args.tflite_model,
        args.phrase,
        args.hint_stride,
        args.output_dir,
        mode=args.mode,
        post_fade_ms=args.post_fade_ms,
        post_rms_normalize=(
            not args.no_post_rms_normalize or args.post_rms_normalize
        ),
    )

    stats = result["keras_stats"]
    print(
        f"{args.phrase} (keras): mae={stats['mae']:.6f} "
        f"mse={stats['mse']:.6f} corr={stats['corr']:.6f}"
    )
    print(f"target: {result['target_path']}")
    print(f"predicted: {result['keras_path']}")

    if result["tflite_stats"] is not None:
        tflite_stats = result["tflite_stats"]
        print(
            f"{args.phrase} (tflite): mae={tflite_stats['mae']:.6f} "
            f"mse={tflite_stats['mse']:.6f} corr={tflite_stats['corr']:.6f}"
        )
        print(f"tflite: {result['tflite_path']}")

    if not args.no_play:
        play_wav(result["target_path"])
        play_wav(result["keras_path"])
        if result["tflite_path"]:
            play_wav(result["tflite_path"])


if __name__ == "__main__":
    main()
BASE_FREE_MODES = ("word_phonemes", "word_only", "phonemes_only")


def load_vocab(run_dir, manifest):
    word_to_id = {word: i for i, word in enumerate(manifest["phrases"].keys())}
    phoneme_vocab = build_phoneme_vocab(manifest)
    if not run_dir:
        return word_to_id, phoneme_vocab
    word_path = os.path.join(run_dir, "word_to_id.json")
    phoneme_path = os.path.join(run_dir, "phoneme_vocab.json")
    if os.path.exists(word_path):
        with open(word_path, "r", encoding="ascii") as handle:
            word_to_id = json.load(handle)
    if os.path.exists(phoneme_path):
        with open(phoneme_path, "r", encoding="ascii") as handle:
            phoneme_vocab = json.load(handle)
    return word_to_id, phoneme_vocab
