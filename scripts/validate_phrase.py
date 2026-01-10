#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import wave

import numpy as np
import tensorflow as tf


def load_manifest(path):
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


def build_features(meta, manifest, hint_stride):
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))
    word_to_id = {word: i for i, word in enumerate(manifest["phrases"].keys())}
    phoneme_vocab = build_phoneme_vocab(manifest)
    word_count = len(word_to_id)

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

    word_vec = np.zeros(word_count, dtype=np.float32)
    word_vec[word_to_id[meta["phrase"]]] = 1.0
    phoneme_vec = phoneme_bow(meta.get("phonemes", []), phoneme_vocab)

    word_block = np.tile(word_vec[None, :], (target_len, 1))
    phoneme_block = np.tile(phoneme_vec[None, :], (target_len, 1))
    features = np.concatenate([base, word_block, phoneme_block], axis=-1)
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


def main():
    parser = argparse.ArgumentParser(description="Validate a phrase output.")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--model", default="artifacts/reconstruct/model.keras")
    parser.add_argument("--phrase", default="hello")
    parser.add_argument("--hint-stride", type=int, default=4)
    parser.add_argument("--output-dir", default="artifacts/validate")
    parser.add_argument("--no-play", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    if args.phrase not in manifest["phrases"]:
        raise SystemExit(f"unknown phrase: {args.phrase}")

    meta = dict(manifest["phrases"][args.phrase])
    meta["phrase"] = args.phrase

    features = build_features(meta, manifest, args.hint_stride)
    target = load_target_wave(meta)

    model = tf.keras.models.load_model(args.model, safe_mode=False)
    pred = model.predict({"features": features[None, ...]}, verbose=0)[0]

    os.makedirs(args.output_dir, exist_ok=True)
    pred_path = os.path.join(args.output_dir, f"{args.phrase}_pred.wav")
    target_path = meta["target_wav"]

    pred_pcm = np.clip(np.round(pred * 32767.0), -32768, 32767).astype(np.int16)
    write_pcm16_mono(pred_path, manifest["sample_rate"], pred_pcm)

    stats = similarity_stats(pred, target)
    print(f"{args.phrase}: mae={stats['mae']:.6f} mse={stats['mse']:.6f} corr={stats['corr']:.6f}")
    print(f"target: {target_path}")
    print(f"predicted: {pred_path}")

    if not args.no_play:
        play_wav(target_path)
        play_wav(pred_path)


if __name__ == "__main__":
    main()
