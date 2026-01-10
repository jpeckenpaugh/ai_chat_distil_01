#!/usr/bin/env python3
import argparse
import json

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


def build_sample(meta, target_len, hint_stride, phoneme_vocab, word_vec):
    target = np.load(meta["target_npy"]).astype(np.float32)
    derived = np.load(meta["derived_int16_npy"]).astype(np.float32) / 32767.0

    hints = {}
    for name, path in meta["hints_int16_npy"].items():
        scale = meta["hints_scale"][name]
        hints[name] = np.load(path).astype(np.float32) * scale

    derived_ds = downsample_derived(derived, target_len)
    f1 = upsample_hint(hints["f1"], target_len, hint_stride)
    f2 = upsample_hint(hints["f2"], target_len, hint_stride)
    integ = upsample_hint(hints["integral"], target_len, hint_stride)
    features = np.stack([derived_ds, f1, f2, integ], axis=-1).astype(np.float32)

    phoneme_vec = phoneme_bow(meta.get("phonemes", []), phoneme_vocab)
    word_block = np.tile(word_vec[None, :], (target_len, 1))
    phoneme_block = np.tile(phoneme_vec[None, :], (target_len, 1))
    features = np.concatenate([features, word_block, phoneme_block], axis=-1)

    return features, target


def main():
    parser = argparse.ArgumentParser(description="Evaluate reconstruction model.")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--model", default="artifacts/reconstruct/model.keras")
    parser.add_argument("--hint-stride", type=int, default=4)
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))
    phoneme_vocab = build_phoneme_vocab(manifest)
    word_to_id = {word: i for i, word in enumerate(manifest["phrases"].keys())}

    model = tf.keras.models.load_model(args.model, safe_mode=False)

    metrics = []
    for phrase, meta in manifest["phrases"].items():
        word_vec = np.zeros(len(word_to_id), dtype=np.float32)
        word_vec[word_to_id[phrase]] = 1.0
        features, target = build_sample(
            meta, target_len, args.hint_stride, phoneme_vocab, word_vec
        )

        preds = model.predict(
            {
                "features": features[None, ...],
            },
            verbose=0,
        )[0]

        mae = float(np.mean(np.abs(preds - target)))
        mse = float(np.mean((preds - target) ** 2))
        metrics.append((phrase, mae, mse))

    for phrase, mae, mse in metrics:
        print(f"{phrase}: mae={mae:.6f} mse={mse:.6f}")


if __name__ == "__main__":
    main()
