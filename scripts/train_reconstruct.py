#!/usr/bin/env python3
import argparse
import json
import os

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


def encode_phonemes(tokens, vocab, max_len):
    ids = [vocab.get(token, vocab["<unk>"]) for token in tokens]
    if len(ids) < max_len:
        ids.extend([vocab["<pad>"]] * (max_len - len(ids)))
    return ids[:max_len]


def build_dataset(manifest, hint_stride, target_len):
    phrases = list(manifest["phrases"].keys())
    word_to_id = {word: i for i, word in enumerate(phrases)}
    phoneme_vocab = build_phoneme_vocab(manifest)
    max_phonemes = max(
        (len(meta.get("phonemes", [])) for meta in manifest["phrases"].values()),
        default=0,
    )

    def generator():
        for phrase, meta in manifest["phrases"].items():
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

            features = np.stack([derived_ds, f1, f2, integ], axis=-1)
            word_id = np.int32(word_to_id[phrase])
            phoneme_ids = np.array(
                encode_phonemes(meta.get("phonemes", []), phoneme_vocab, max_phonemes),
                dtype=np.int32,
            )

            yield {
                "features": features.astype(np.float32),
                "word_id": word_id,
                "phoneme_ids": phoneme_ids,
            }, target.astype(np.float32)

    output_signature = (
        {
            "features": tf.TensorSpec(shape=(target_len, 4), dtype=tf.float32),
            "word_id": tf.TensorSpec(shape=(), dtype=tf.int32),
            "phoneme_ids": tf.TensorSpec(shape=(max_phonemes,), dtype=tf.int32),
        },
        tf.TensorSpec(shape=(target_len,), dtype=tf.float32),
    )
    dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature)
    return dataset, word_to_id, phoneme_vocab, max_phonemes


def build_model(target_len, word_count, phoneme_vocab_size, max_phonemes, embed_dim=8, channels=32):
    features_in = tf.keras.Input(shape=(target_len, 4), name="features")
    word_in = tf.keras.Input(shape=(), dtype=tf.int32, name="word_id")
    phoneme_in = tf.keras.Input(
        shape=(max_phonemes,), dtype=tf.int32, name="phoneme_ids"
    )

    embed = tf.keras.layers.Embedding(word_count, embed_dim, name="word_embed")(word_in)
    embed = tf.keras.layers.Reshape((1, embed_dim))(embed)
    embed = tf.keras.layers.Lambda(
        lambda x: tf.tile(x, [1, target_len, 1]), name="embed_tile"
    )(embed)

    phoneme_embed = tf.keras.layers.Embedding(
        phoneme_vocab_size, embed_dim, name="phoneme_embed"
    )(phoneme_in)
    phoneme_embed = tf.keras.layers.Flatten()(phoneme_embed)
    phoneme_embed = tf.keras.layers.Dense(embed_dim, activation="relu")(phoneme_embed)
    phoneme_embed = tf.keras.layers.Reshape((1, embed_dim))(phoneme_embed)
    phoneme_embed = tf.keras.layers.Lambda(
        lambda x: tf.tile(x, [1, target_len, 1]), name="phoneme_tile"
    )(phoneme_embed)

    x = tf.keras.layers.Concatenate(axis=-1)([features_in, embed, phoneme_embed])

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

    model = tf.keras.Model(inputs=[features_in, word_in, phoneme_in], outputs=x)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train a tiny reconstruction model.")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--hint-stride", type=int, default=4)
    parser.add_argument("--output-dir", default="artifacts/reconstruct")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))

    dataset, word_to_id, phoneme_vocab, max_phonemes = build_dataset(
        manifest, args.hint_stride, target_len
    )
    dataset = dataset.repeat().batch(args.batch_size)

    model = build_model(
        target_len,
        word_count=len(word_to_id),
        phoneme_vocab_size=len(phoneme_vocab),
        max_phonemes=max_phonemes,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.MeanAbsoluteError(),
    )

    steps_per_epoch = max(1, len(word_to_id) // args.batch_size)
    model.fit(dataset, epochs=args.epochs, steps_per_epoch=steps_per_epoch)

    os.makedirs(args.output_dir, exist_ok=True)
    model_path = os.path.join(args.output_dir, "saved_model")
    model.save(model_path)

    mapping_path = os.path.join(args.output_dir, "word_to_id.json")
    with open(mapping_path, "w", encoding="ascii") as handle:
        json.dump(word_to_id, handle, indent=2, sort_keys=True)

    phoneme_path = os.path.join(args.output_dir, "phoneme_vocab.json")
    with open(phoneme_path, "w", encoding="ascii") as handle:
        json.dump(phoneme_vocab, handle, indent=2, sort_keys=True)

    print(f"saved model to {model_path}")


if __name__ == "__main__":
    main()
