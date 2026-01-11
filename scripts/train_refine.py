#!/usr/bin/env python3
import argparse
import json
import os
import time

import numpy as np
import tensorflow as tf

from validate_phrase import build_features, load_manifest, load_target_wave, load_vocab
from train_reconstruct import unpack_int4, unpack_int6


def resolve_base_model(base_model):
    if not base_model:
        raise ValueError("missing base_model")
    if os.path.exists(base_model):
        if os.path.isdir(base_model):
            return os.path.join(base_model, "model.keras")
        return base_model
    return os.path.join("artifacts", "reconstruct", base_model, "model.keras")


def load_run_meta(model_path):
    run_path = os.path.join(os.path.dirname(model_path), "run.json")
    if os.path.exists(run_path):
        with open(run_path, "r", encoding="ascii") as handle:
            return json.load(handle)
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


def load_base_bands(run_meta, phrase, manifest, model_dir):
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
    word_to_id, _ = load_vocab(model_dir, manifest)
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


def build_refine_features(
    input_wave, phrase, word_to_id, phoneme_vocab, phonemes, time_dim=0
):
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
    if time_dim:
        t = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        phase = 2.0 * np.pi * t
        time_block = np.stack([t, np.sin(phase), np.cos(phase)], axis=-1)
    else:
        time_block = np.zeros((target_len, 0), dtype=np.float32)
    wave_block = input_wave.astype(np.float32).reshape(target_len, 1)
    return np.concatenate([wave_block, time_block, word_block, phoneme_block], axis=-1)


def build_refiner_model(target_len, feature_dim, channels=32, kernels=7):
    inputs = tf.keras.Input(shape=(target_len, feature_dim), name="features")
    x = inputs
    for _ in range(4):
        x = tf.keras.layers.Conv1D(
            channels, kernels, padding="same", activation="relu"
        )(x)
    x = tf.keras.layers.Conv1D(1, 1, padding="same", activation="tanh")(x)
    model = tf.keras.Model(inputs, x, name="refiner")
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Train a refiner model to map banded output to float32 targets."
    )
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--output-dir", default="artifacts/refine")
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--kernels", type=int, default=7)
    args = parser.parse_args()

    base_model_path = resolve_base_model(args.base_model)
    if not os.path.exists(base_model_path):
        raise FileNotFoundError(base_model_path)

    manifest = load_manifest(args.manifest)
    run_meta = load_run_meta(base_model_path)
    model_dir = os.path.dirname(base_model_path)
    word_to_id, phoneme_vocab = load_vocab(model_dir, manifest)
    phrases = list(word_to_id.keys())

    hint_stride = int(run_meta.get("hint_stride", 4))
    band_downsample = int(run_meta.get("band_downsample", 2))
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))

    base_model = tf.keras.models.load_model(base_model_path, safe_mode=False)

    inputs = []
    targets = []
    for phrase in phrases:
        meta = manifest["phrases"].get(phrase)
        if not meta:
            continue
        meta = dict(meta)
        meta["phrase"] = phrase
        features = build_features(
            meta,
            manifest,
            hint_stride,
            mode="word_phonemes",
            word_to_id=word_to_id,
            phoneme_vocab=phoneme_vocab,
            time_dim=int(run_meta.get("time_dim", 0)),
        )
        pred = base_model.predict({"features": features[None, ...]}, verbose=0)[0]
        base_bands = load_base_bands(run_meta, phrase, manifest, model_dir)
        if pred.ndim == 2 and base_bands is not None and pred.shape == base_bands.shape:
            pred = pred + base_bands
        if pred.ndim == 2:
            pred = upsample_bands(pred, target_len, band_downsample)
        if pred.ndim == 2 and pred.shape[1] == 2:
            pred = pred.sum(axis=1)
        target = load_target_wave(meta)
        refine_features = build_refine_features(
            pred, phrase, word_to_id, phoneme_vocab, meta.get("phonemes", [])
        )
        inputs.append(refine_features.astype(np.float32))
        targets.append(target.reshape(target_len, 1).astype(np.float32))

    if not inputs:
        raise RuntimeError("no training data for refiner")

    inputs = np.stack(inputs, axis=0)
    targets = np.stack(targets, axis=0)

    model = build_refiner_model(
        target_len,
        inputs.shape[-1],
        channels=args.channels,
        kernels=args.kernels,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.MeanAbsoluteError(),
    )

    model.fit(inputs, targets, epochs=args.epochs, batch_size=args.batch_size)

    run_id = args.run_id or f"refine_{int(time.time())}"
    out_dir = os.path.join(args.output_dir, run_id)
    os.makedirs(out_dir, exist_ok=True)

    meta = {
        "base_model": args.base_model,
        "base_model_path": base_model_path,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "channels": args.channels,
        "kernels": args.kernels,
        "word_count": len(word_to_id),
        "phoneme_count": len(phoneme_vocab),
        "phrases": phrases,
        "target_len": target_len,
        "timestamp": int(time.time()),
    }
    with open(os.path.join(out_dir, "run.json"), "w", encoding="ascii") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)

    keras_path = os.path.join(out_dir, "model.keras")
    model.save(keras_path)
    model.export(os.path.join(out_dir, "saved_model"))

    print(f"saved refiner to {keras_path}")


if __name__ == "__main__":
    main()
