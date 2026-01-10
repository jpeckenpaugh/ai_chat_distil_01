#!/usr/bin/env python3
import argparse
import json
import os

import numpy as np
import tensorflow as tf


def get_litert_interpreter():
    try:
        from ai_edge_litert import interpreter as litert_interpreter
    except Exception as exc:
        return None, exc
    return litert_interpreter, None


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

    return features


def convert_tflite(saved_model_dir, output_path):
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_model = converter.convert()
    with open(output_path, "wb") as handle:
        handle.write(tflite_model)


def run_tflite(model_path, inputs):
    litert_interpreter, litert_error = get_litert_interpreter()
    if litert_interpreter is not None:
        interpreter = litert_interpreter.Interpreter(model_path=model_path)
    else:
        print("LiteRT interpreter unavailable, falling back to tf.lite.Interpreter.")
        print(f"LiteRT import error: {litert_error}")
        interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    for detail in input_details:
        name = detail["name"]
        if "features" in name:
            interpreter.set_tensor(detail["index"], inputs["features"])

    interpreter.invoke()
    output_details = interpreter.get_output_details()
    return interpreter.get_tensor(output_details[0]["index"])


def main():
    parser = argparse.ArgumentParser(description="Convert SavedModel to TFLite.")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--saved-model", default="artifacts/reconstruct/saved_model")
    parser.add_argument("--output", default="artifacts/reconstruct/model.tflite")
    parser.add_argument("--hint-stride", type=int, default=4)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()

    convert_tflite(args.saved_model, args.output)
    print(f"wrote {args.output}")

    if not args.parity:
        return

    manifest = load_manifest(args.manifest)
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))
    phoneme_vocab = build_phoneme_vocab(manifest)
    word_to_id = {word: i for i, word in enumerate(manifest["phrases"].keys())}

    phrase = next(iter(manifest["phrases"].keys()))
    meta = manifest["phrases"][phrase]
    word_vec = np.zeros(len(word_to_id), dtype=np.float32)
    word_vec[word_to_id[phrase]] = 1.0
    features = build_sample(
        meta, target_len, args.hint_stride, phoneme_vocab, word_vec
    )

    keras_model = tf.keras.models.load_model(
        os.path.join(os.path.dirname(args.saved_model), "model.keras"),
        safe_mode=False,
    )
    keras_out = keras_model.predict(
        {
            "features": features[None, ...],
        },
        verbose=0,
    )[0]

    tflite_out = run_tflite(
        args.output,
        {
            "features": features[None, ...],
        },
    )[0]

    mae = float(np.mean(np.abs(keras_out - tflite_out)))
    print(f"parity {phrase}: mae={mae:.6f}")


if __name__ == "__main__":
    main()
