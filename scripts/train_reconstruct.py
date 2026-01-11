#!/usr/bin/env python3
import argparse
import json
import os
import time
import hashlib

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


def build_dataset(
    manifest,
    hint_stride,
    target_len,
    phrases_filter=None,
    hint_scale=1.0,
    disable_hints=False,
    mask_derived_prob=0.0,
    mask_hints_prob=0.0,
):
    phrases = list(manifest["phrases"].keys())
    if phrases_filter:
        phrases = [p for p in phrases if p in phrases_filter]
    word_to_id = {word: i for i, word in enumerate(phrases)}
    phoneme_vocab = build_phoneme_vocab(manifest)
    word_count = len(word_to_id)
    phoneme_count = len(phoneme_vocab)
    feature_dim = 4 + word_count + phoneme_count

    def generator():
        for phrase, meta in manifest["phrases"].items():
            if phrases_filter and phrase not in phrases_filter:
                continue
            target = np.load(meta["target_npy"]).astype(np.float32)
            derived = np.load(meta["derived_int16_npy"]).astype(np.float32) / 32767.0

            hints = {}
            if not disable_hints:
                for name, path in meta["hints_int16_npy"].items():
                    scale = meta["hints_scale"][name]
                    hints[name] = np.load(path).astype(np.float32) * scale

            derived_ds = downsample_derived(derived, target_len)
            if disable_hints:
                f1 = np.zeros(target_len, dtype=np.float32)
                f2 = np.zeros(target_len, dtype=np.float32)
                integ = np.zeros(target_len, dtype=np.float32)
            else:
                f1 = upsample_hint(hints["f1"], target_len, hint_stride) * hint_scale
                f2 = upsample_hint(hints["f2"], target_len, hint_stride) * hint_scale
                integ = upsample_hint(hints["integral"], target_len, hint_stride) * hint_scale

            word_id = np.int32(word_to_id[phrase])
            word_vec = np.zeros(word_count, dtype=np.float32)
            word_vec[word_id] = 1.0
            phoneme_vec = phoneme_bow(meta.get("phonemes", []), phoneme_vocab)

            base = np.stack([derived_ds, f1, f2, integ], axis=-1)
            if mask_derived_prob > 0 and np.random.rand() < mask_derived_prob:
                base[:, 0] = 0.0
            if mask_hints_prob > 0 and np.random.rand() < mask_hints_prob:
                base[:, 1:] = 0.0
            word_block = np.tile(word_vec[None, :], (target_len, 1))
            phoneme_block = np.tile(phoneme_vec[None, :], (target_len, 1))
            features = np.concatenate([base, word_block, phoneme_block], axis=-1)

            yield {
                "features": features.astype(np.float32),
            }, target.astype(np.float32)

    output_signature = (
        {
            "features": tf.TensorSpec(shape=(target_len, feature_dim), dtype=tf.float32),
        },
        tf.TensorSpec(shape=(target_len,), dtype=tf.float32),
    )
    dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature)
    return dataset, word_to_id, phoneme_vocab, feature_dim


def build_model(target_len, feature_dim, channels=32, batch_size=None):
    features_in = tf.keras.Input(
        shape=(target_len, feature_dim), batch_size=batch_size, name="features"
    )
    x = features_in

    def conv_block(x_in):
        x = tf.keras.layers.Conv1D(channels, 9, padding="same")(x_in)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Conv1D(channels, 9, padding="same")(x)
        return tf.keras.layers.Add()([x_in, x])

    x = tf.keras.layers.Conv1D(channels, 9, padding="same")(x)
    x = tf.keras.layers.ReLU()(x)
    x = conv_block(x)
    x = conv_block(x)
    x = tf.keras.layers.Conv1D(1, 1, padding="same")(x)
    x = tf.keras.layers.Activation("tanh")(x)
    x = tf.keras.layers.Reshape((target_len,))(x)

    model = tf.keras.Model(inputs=[features_in], outputs=x)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train a tiny reconstruction model.")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--hint-stride", type=int, default=4)
    parser.add_argument("--hint-scale", type=float, default=1.0)
    parser.add_argument("--disable-hints", action="store_true")
    parser.add_argument("--mask-derived-prob", type=float, default=0.0)
    parser.add_argument("--mask-hints-prob", type=float, default=0.0)
    parser.add_argument("--output-dir", default="artifacts/reconstruct")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--phrases", nargs="*", default=None)
    args = parser.parse_args()

    if args.run_id:
        args.output_dir = os.path.join(args.output_dir, args.run_id)

    manifest = load_manifest(args.manifest)
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))

    dataset, word_to_id, phoneme_vocab, feature_dim = build_dataset(
        manifest,
        args.hint_stride,
        target_len,
        phrases_filter=args.phrases,
        hint_scale=args.hint_scale,
        disable_hints=args.disable_hints,
        mask_derived_prob=args.mask_derived_prob,
        mask_hints_prob=args.mask_hints_prob,
    )
    dataset = dataset.repeat().batch(args.batch_size)

    model = build_model(target_len, feature_dim=feature_dim)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.MeanAbsoluteError(),
    )

    steps_per_epoch = max(1, len(word_to_id) // args.batch_size)
    train_start = time.time()
    model.fit(dataset, epochs=args.epochs, steps_per_epoch=steps_per_epoch)
    train_seconds = time.time() - train_start

    os.makedirs(args.output_dir, exist_ok=True)
    manifest_hash = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode("utf-8")
    ).hexdigest()
    meta = {
        "manifest_path": args.manifest,
        "manifest_sha256": manifest_hash,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "hint_stride": args.hint_stride,
        "hint_scale": args.hint_scale,
        "disable_hints": args.disable_hints,
        "mask_derived_prob": args.mask_derived_prob,
        "mask_hints_prob": args.mask_hints_prob,
        "phrases": args.phrases or list(word_to_id.keys()),
        "word_count": len(word_to_id),
        "phoneme_count": len(phoneme_vocab),
        "feature_dim": feature_dim,
        "train_seconds": train_seconds,
        "timestamp": int(time.time()),
    }

    export_model = build_model(target_len, feature_dim=feature_dim, batch_size=1)
    export_model.set_weights(model.get_weights())

    model_path = os.path.join(args.output_dir, "saved_model")
    export_model.export(model_path)

    keras_path = os.path.join(args.output_dir, "model.keras")
    export_model.save(keras_path)

    meta_path = os.path.join(args.output_dir, "run.json")
    with open(meta_path, "w", encoding="ascii") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)

    mapping_path = os.path.join(args.output_dir, "word_to_id.json")
    with open(mapping_path, "w", encoding="ascii") as handle:
        json.dump(word_to_id, handle, indent=2, sort_keys=True)

    phoneme_path = os.path.join(args.output_dir, "phoneme_vocab.json")
    with open(phoneme_path, "w", encoding="ascii") as handle:
        json.dump(phoneme_vocab, handle, indent=2, sort_keys=True)

    print(f"saved model to {model_path}")
    print(f"saved keras model to {keras_path}")
    print(f"saved run metadata to {meta_path}")


if __name__ == "__main__":
    main()
