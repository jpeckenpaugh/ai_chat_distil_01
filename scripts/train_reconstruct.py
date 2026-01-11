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


def upsample_env(env, target_len):
    if env.shape[0] == target_len:
        return env
    idx = np.linspace(0, env.shape[0] - 1, num=target_len, dtype=np.float32)
    return np.interp(idx, np.arange(env.shape[0], dtype=np.float32), env).astype(np.float32)


def compute_amp_envelope(x_float, length):
    if length <= 0:
        return np.zeros(1, dtype=np.float32)
    if len(x_float) == length:
        return np.abs(x_float).astype(np.float32)
    x = np.abs(x_float).astype(np.float32)
    idx = np.linspace(0, len(x) - 1, num=length, dtype=np.float32)
    return np.interp(idx, np.arange(len(x), dtype=np.float32), x).astype(np.float32)


def upsample_hint(hint, target_len, stride):
    up = np.repeat(hint, stride)
    if up.shape[0] < target_len:
        pad = target_len - up.shape[0]
        up = np.pad(up, (0, pad), mode="constant")
    if up.shape[0] > target_len:
        up = up[:target_len]
    return up


def bandpass_fft(x, sample_rate, low_hz, high_hz):
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / sample_rate)
    mask = (freqs >= low_hz) & (freqs < high_hz)
    spectrum[~mask] = 0
    return np.fft.irfft(spectrum, n=x.shape[0]).astype(np.float32)


def downsample_mean(x, factor):
    if factor <= 1:
        return x
    length = (x.shape[0] // factor) * factor
    trimmed = x[:length]
    return trimmed.reshape(-1, factor).mean(axis=1)


def quantize_signed(x, bits):
    max_abs = float(np.max(np.abs(x)))
    levels = (2 ** (bits - 1)) - 1
    scale = max_abs / levels if max_abs > 0 else 1.0
    quant = np.clip(np.round(x / scale), -levels - 1, levels).astype(np.int16)
    return quant, scale


def unpack_int4(packed, length):
    out = np.zeros(length, dtype=np.int16)
    idx = 0
    for byte in packed:
        lo = np.int16(byte & 0x0F)
        hi = np.int16((byte >> 4) & 0x0F)
        out[idx] = lo - 8
        idx += 1
        if idx >= length:
            break
        out[idx] = hi - 8
        idx += 1
        if idx >= length:
            break
    return out


def unpack_int6(packed, length):
    out = np.zeros(length, dtype=np.int16)
    bit_pos = 0
    for i in range(length):
        byte_idx = bit_pos // 8
        shift = bit_pos % 8
        val = np.int16((packed[byte_idx] >> shift) & 0x3F)
        if shift > 2:
            next_byte = packed[byte_idx + 1] if byte_idx + 1 < len(packed) else 0
            val |= np.int16((next_byte << (8 - shift)) & 0x3F)
        out[i] = val - 32
        bit_pos += 6
    return out


def resolve_band_ranges(band_ranges):
    if band_ranges == "wide":
        return [(0, 360), (360, 3600)]
    return [(0, 240), (240, 3000)]


def load_precomputed_bands(phrase, band_bits, band_downsample, band_ranges):
    bands_dir = os.path.join("data", "derived")
    meta_path = os.path.join(bands_dir, f"{phrase}_bands_meta.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path, "r", encoding="ascii") as handle:
        meta = json.load(handle)
    if int(meta.get("downsample", -1)) != int(band_downsample):
        return None
    requested_ranges = resolve_band_ranges(band_ranges)
    meta_ranges = meta.get("ranges_hz")
    if meta_ranges is not None and meta_ranges != requested_ranges:
        return None
    if meta_ranges is None and band_ranges != "default":
        return None
    band_len = int(meta.get("length", 0))
    if band_len <= 0:
        return None
    band_key = f"int{band_bits}"
    band_meta = meta.get("bands", {}).get(band_key)
    if not band_meta and "scale_band1" in meta:
        meta_bits = meta.get("bits")
        if meta_bits is None or int(meta_bits) == int(band_bits):
            band_meta = {"scale_band1": meta["scale_band1"], "scale_band2": meta["scale_band2"]}
    if not band_meta:
        return None
    b1_path = os.path.join(bands_dir, f"{phrase}_band1_{band_key}.npy")
    b2_path = os.path.join(bands_dir, f"{phrase}_band2_{band_key}.npy")
    if not (os.path.exists(b1_path) and os.path.exists(b2_path)):
        return None
    raw1 = np.load(b1_path)
    raw2 = np.load(b2_path)
    if band_bits == 4:
        q1 = unpack_int4(raw1.astype(np.uint8), band_len)
        q2 = unpack_int4(raw2.astype(np.uint8), band_len)
    elif band_bits == 6:
        q1 = unpack_int6(raw1.astype(np.uint8), band_len)
        q2 = unpack_int6(raw2.astype(np.uint8), band_len)
    elif band_bits == 16:
        q1 = raw1.astype(np.int16)
        q2 = raw2.astype(np.int16)
    else:
        q1 = raw1.astype(np.int8).astype(np.int16)
        q2 = raw2.astype(np.int8).astype(np.int16)
    b1 = q1.astype(np.float32) * float(band_meta["scale_band1"])
    b2 = q2.astype(np.float32) * float(band_meta["scale_band2"])
    return b1, b2


def build_time_features(length):
    t = np.linspace(0.0, 1.0, length, dtype=np.float32)
    phase = 2.0 * np.pi * t
    return np.stack([t, np.sin(phase), np.cos(phase)], axis=-1)


def pack_int4(values):
    vals = (values.astype(np.int16) + 8).astype(np.uint8)
    out_len = (vals.shape[0] + 1) // 2
    packed = np.zeros(out_len, dtype=np.uint8)
    for i in range(0, vals.shape[0], 2):
        lo = vals[i] & 0x0F
        hi = (vals[i + 1] & 0x0F) if i + 1 < vals.shape[0] else 0
        packed[i // 2] = lo | (hi << 4)
    return packed


def pack_int6(values):
    vals = (values.astype(np.int16) + 32).astype(np.uint8)
    out_len = (vals.shape[0] * 6 + 7) // 8
    packed = np.zeros(out_len, dtype=np.uint8)
    bit_pos = 0
    for v in vals:
        byte_idx = bit_pos // 8
        shift = bit_pos % 8
        packed[byte_idx] |= (v << shift) & 0xFF
        if shift > 2:
            packed[byte_idx + 1] |= v >> (8 - shift)
        bit_pos += 6
    return packed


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
    target_mode="full",
    band_downsample=2,
    band_bits=4,
    band_ranges="default",
    base_bands=None,
    base_band_mode="pair",
):
    phrases = list(manifest["phrases"].keys())
    if phrases_filter:
        phrases = list(phrases_filter)
    word_to_id = {word: i for i, word in enumerate(phrases)}
    phoneme_vocab = build_phoneme_vocab(manifest)
    word_count = len(word_to_id)
    phoneme_count = len(phoneme_vocab)
    time_dim = 3
    amp_dim = 2
    feature_dim = 4 + amp_dim + time_dim + word_count + phoneme_count

    saved_bands = set()

    def generator():
        debug_dumped = False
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

            if "amp_env_int16_npy" in meta:
                amp_env = np.load(meta["amp_env_int16_npy"]).astype(np.float32)
                amp_env = amp_env * float(meta.get("amp_env_scale", 1.0))
            else:
                amp_len = int(manifest.get("amp_env_len", 64))
                amp_env = compute_amp_envelope(target, amp_len)
            amp_env = upsample_env(amp_env, target_len)
            rms_val = float(meta.get("rms_target", 0.0))
            rms_block = np.full(target_len, rms_val, dtype=np.float32)
            base = np.stack([derived_ds, f1, f2, integ, amp_env, rms_block], axis=-1)
            if mask_derived_prob > 0 and np.random.rand() < mask_derived_prob:
                base[:, 0] = 0.0
            if mask_hints_prob > 0 and np.random.rand() < mask_hints_prob:
                base[:, 1:4] = 0.0
            time_block = build_time_features(target_len)
            word_block = np.tile(word_vec[None, :], (target_len, 1))
            phoneme_block = np.tile(phoneme_vec[None, :], (target_len, 1))
            features = np.concatenate([base, time_block, word_block, phoneme_block], axis=-1)

            if target_mode == "bands12":
                loaded = load_precomputed_bands(
                    phrase, band_bits, band_downsample, band_ranges
                )
                computed_bands = False
                if loaded is not None:
                    band1, band2 = loaded
                else:
                    ranges = resolve_band_ranges(band_ranges)
                    band1 = bandpass_fft(
                        target, manifest["sample_rate"], ranges[0][0], ranges[0][1]
                    )
                    band2 = bandpass_fft(
                        target, manifest["sample_rate"], ranges[1][0], ranges[1][1]
                    )
                    band1 = downsample_mean(band1, band_downsample)
                    band2 = downsample_mean(band2, band_downsample)
                    q1, s1 = quantize_signed(band1, band_bits)
                    q2, s2 = quantize_signed(band2, band_bits)
                    band1 = (q1.astype(np.float32) * s1).astype(np.float32)
                    band2 = (q2.astype(np.float32) * s2).astype(np.float32)
                    computed_bands = True
                raw_band1 = band1
                raw_band2 = band2
                if base_bands is not None:
                    base = base_bands[word_to_id[phrase]]
                    if base.shape[1] == 1:
                        base_avg = base[:, 0]
                        band1 = band1 - base_avg
                        band2 = band2 - base_avg
                    else:
                        band1 = band1 - base[:, 0]
                        band2 = band2 - base[:, 1]
                if not debug_dumped:
                    debug_dumped = True
                    bands_meta_path = os.path.join("data", "derived", f"{phrase}_bands_meta.json")
                    if os.path.exists(bands_meta_path):
                        with open(bands_meta_path, "r", encoding="ascii") as handle:
                            bands_meta = json.load(handle)
                        scale_entry = bands_meta.get("bands", {}).get(f"int{band_bits}")
                        if not scale_entry and "scale_band1" in bands_meta:
                            scale_entry = {
                                "scale_band1": bands_meta.get("scale_band1"),
                                "scale_band2": bands_meta.get("scale_band2"),
                            }
                        if scale_entry:
                            print(
                                f"[debug] bands_meta scale b1={float(scale_entry['scale_band1']):.6f} "
                                f"b2={float(scale_entry['scale_band2']):.6f}"
                            )
                    print(
                        f"[debug] phrase={phrase} bits={band_bits} down={band_downsample} "
                        f"band_len={band1.shape[0]} base_len={base_bands.shape[1] if base_bands is not None else 'n/a'}"
                    )
                    print(
                        f"[debug] raw band1 min/max={float(raw_band1.min()):.4f}/{float(raw_band1.max()):.4f} "
                        f"raw band2 min/max={float(raw_band2.min()):.4f}/{float(raw_band2.max()):.4f}"
                    )
                    if base_bands is not None:
                        if base.shape[1] == 1:
                            print(
                                f"[debug] base(min/max avg)="
                                f"{float(base[:,0].min()):.4f}/{float(base[:,0].max()):.4f} "
                                f"mode={base_band_mode}"
                            )
                        else:
                            print(
                                f"[debug] base min/max="
                                f"{float(base[:,0].min()):.4f}/{float(base[:,0].max()):.4f} "
                                f"{float(base[:,1].min()):.4f}/{float(base[:,1].max()):.4f}"
                            )
                        print(
                            f"[debug] residual min/max="
                            f"{float(band1.min()):.4f}/{float(band1.max()):.4f} "
                            f"{float(band2.min()):.4f}/{float(band2.max()):.4f}"
                        )
                target_out = np.stack([band1, band2], axis=-1)
                if computed_bands and phrase not in saved_bands:
                    bands_dir = os.path.join("data", "derived")
                    os.makedirs(bands_dir, exist_ok=True)
                    if band_bits == 4:
                        np.save(
                            os.path.join(bands_dir, f"{phrase}_band1_int4.npy"),
                            pack_int4(q1),
                        )
                        np.save(
                            os.path.join(bands_dir, f"{phrase}_band2_int4.npy"),
                            pack_int4(q2),
                        )
                    elif band_bits == 6:
                        np.save(
                            os.path.join(bands_dir, f"{phrase}_band1_int6.npy"),
                            pack_int6(q1),
                        )
                        np.save(
                            os.path.join(bands_dir, f"{phrase}_band2_int6.npy"),
                            pack_int6(q2),
                        )
                    elif band_bits == 16:
                        np.save(
                            os.path.join(bands_dir, f"{phrase}_band1_int16.npy"),
                            q1.astype(np.int16),
                        )
                        np.save(
                            os.path.join(bands_dir, f"{phrase}_band2_int16.npy"),
                            q2.astype(np.int16),
                        )
                    else:
                        np.save(
                            os.path.join(bands_dir, f"{phrase}_band1_int8.npy"),
                            q1.astype(np.int8),
                        )
                        np.save(
                            os.path.join(bands_dir, f"{phrase}_band2_int8.npy"),
                            q2.astype(np.int8),
                        )
                    meta_path = os.path.join(bands_dir, f"{phrase}_bands_meta.json")
                    ranges = resolve_band_ranges(band_ranges)
                    with open(meta_path, "w", encoding="ascii") as handle:
                        json.dump(
                            {
                                "bits": band_bits,
                                "downsample": band_downsample,
                                "length": int(band1.shape[0]),
                                "ranges_hz": ranges,
                                "scale_band1": float(s1),
                                "scale_band2": float(s2),
                            },
                            handle,
                            indent=2,
                            sort_keys=True,
                        )
                    saved_bands.add(phrase)
            else:
                target_out = target.astype(np.float32)

            yield {
                "features": features.astype(np.float32),
            }, target_out

    if target_mode == "bands12":
        out_len = target_len // band_downsample
        output_signature = (
            {
                "features": tf.TensorSpec(shape=(target_len, feature_dim), dtype=tf.float32),
            },
            tf.TensorSpec(shape=(out_len, 2), dtype=tf.float32),
        )
    else:
        output_signature = (
            {
                "features": tf.TensorSpec(shape=(target_len, feature_dim), dtype=tf.float32),
            },
            tf.TensorSpec(shape=(target_len,), dtype=tf.float32),
        )
    dataset = tf.data.Dataset.from_generator(generator, output_signature=output_signature)
    return dataset, word_to_id, phoneme_vocab, feature_dim


def build_model(target_len, feature_dim, channels=64, batch_size=None):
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


def build_model_bands(
    target_len,
    feature_dim,
    downsample=2,
    channels=64,
    batch_size=None,
    word_count=0,
    phoneme_count=0,
    time_dim=3,
    word_embed_dim=16,
    phoneme_embed_dim=16,
):
    features_in = tf.keras.Input(
        shape=(target_len, feature_dim), batch_size=batch_size, name="features"
    )
    if word_count <= 0 or phoneme_count <= 0:
        x = tf.keras.layers.Conv1D(channels, 9, padding="same")(features_in)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Conv1D(channels, 9, padding="same")(x)
        x = tf.keras.layers.ReLU()(x)
    else:
        base_dim = 6 + time_dim
        word_start = base_dim
        word_end = word_start + word_count
        phoneme_start = word_end
        phoneme_end = phoneme_start + phoneme_count
        base = tf.keras.layers.Lambda(
            lambda t: t[:, :, :base_dim], name="base_slice"
        )(features_in)
        word = tf.keras.layers.Lambda(
            lambda t: t[:, :, word_start:word_end], name="word_slice"
        )(features_in)
        phoneme = tf.keras.layers.Lambda(
            lambda t: t[:, :, phoneme_start:phoneme_end], name="phoneme_slice"
        )(features_in)
        word_vec = tf.keras.layers.Lambda(lambda t: t[:, 0, :])(word)
        phoneme_vec = tf.keras.layers.Lambda(lambda t: t[:, 0, :])(phoneme)
        word_embed = tf.keras.layers.Dense(word_embed_dim, activation="relu")(word_vec)
        phoneme_embed = tf.keras.layers.Dense(phoneme_embed_dim, activation="relu")(
            phoneme_vec
        )
        cond = tf.keras.layers.Concatenate()([word_embed, phoneme_embed])
        cond = tf.keras.layers.Dense(channels, activation="relu")(cond)
        cond = tf.keras.layers.RepeatVector(target_len)(cond)
        x = tf.keras.layers.Concatenate()([base, cond])
        x = tf.keras.layers.Conv1D(channels, 9, padding="same")(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Conv1D(channels, 9, padding="same")(x)
        x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.AveragePooling1D(pool_size=downsample, strides=downsample)(x)
    x = tf.keras.layers.Conv1D(2, 1, padding="same")(x)
    model = tf.keras.Model(inputs=[features_in], outputs=x)
    return model


def main():
    parser = argparse.ArgumentParser(description="Train a tiny reconstruction model.")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--word-embed-dim", type=int, default=16)
    parser.add_argument("--phoneme-embed-dim", type=int, default=16)
    parser.add_argument("--hint-stride", type=int, default=4)
    parser.add_argument("--hint-scale", type=float, default=1.0)
    parser.add_argument("--disable-hints", action="store_true")
    parser.add_argument("--mask-derived-prob", type=float, default=0.0)
    parser.add_argument("--mask-hints-prob", type=float, default=0.0)
    parser.add_argument("--target-mode", choices=["full", "bands12"], default="full")
    parser.add_argument("--band-downsample", type=int, default=2)
    parser.add_argument("--band-bits", type=int, default=4)
    parser.add_argument("--band-ranges", choices=["default", "wide"], default="default")
    parser.add_argument(
        "--base-band-mode", choices=["pair", "avg"], default="pair"
    )
    parser.add_argument("--output-dir", default="artifacts/reconstruct")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--phrases", nargs="*", default=None)
    args = parser.parse_args()

    if args.run_id:
        args.output_dir = os.path.join(args.output_dir, args.run_id)

    manifest = load_manifest(args.manifest)
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))

    base_bands = None
    if args.target_mode == "bands12":
        phrase_list = args.phrases or list(manifest["phrases"].keys())
        word_to_id = {word: i for i, word in enumerate(phrase_list)}
        band_stack = []
        for phrase in phrase_list:
            meta = manifest["phrases"].get(phrase)
            if not meta:
                continue
            target = np.load(meta["target_npy"]).astype(np.float32)
            loaded = load_precomputed_bands(
                phrase, args.band_bits, args.band_downsample, args.band_ranges
            )
            if loaded is not None:
                band1, band2 = loaded
            else:
                ranges = resolve_band_ranges(args.band_ranges)
                band1 = bandpass_fft(
                    target, manifest["sample_rate"], ranges[0][0], ranges[0][1]
                )
                band2 = bandpass_fft(
                    target, manifest["sample_rate"], ranges[1][0], ranges[1][1]
                )
                band1 = downsample_mean(band1, args.band_downsample)
                band2 = downsample_mean(band2, args.band_downsample)
                q1, s1 = quantize_signed(band1, args.band_bits)
                q2, s2 = quantize_signed(band2, args.band_bits)
                band1 = (q1.astype(np.float32) * s1).astype(np.float32)
                band2 = (q2.astype(np.float32) * s2).astype(np.float32)
            band_stack.append(np.stack([band1, band2], axis=-1))
        if band_stack:
            base_bands = np.stack(band_stack, axis=0).astype(np.float32)
            if args.base_band_mode == "avg":
                base_bands = np.mean(base_bands, axis=2, keepdims=True)

    dataset, word_to_id, phoneme_vocab, feature_dim = build_dataset(
        manifest,
        args.hint_stride,
        target_len,
        phrases_filter=args.phrases,
        hint_scale=args.hint_scale,
        disable_hints=args.disable_hints,
        mask_derived_prob=args.mask_derived_prob,
        mask_hints_prob=args.mask_hints_prob,
        target_mode=args.target_mode,
        band_downsample=args.band_downsample,
        band_bits=args.band_bits,
        band_ranges=args.band_ranges,
        base_bands=base_bands,
        base_band_mode=args.base_band_mode,
    )
    dataset = dataset.repeat().batch(args.batch_size)

    if args.target_mode == "bands12":
        model = build_model_bands(
            target_len,
            feature_dim=feature_dim,
            downsample=args.band_downsample,
            channels=args.channels,
            word_count=len(word_to_id),
            phoneme_count=len(phoneme_vocab),
            time_dim=3,
            word_embed_dim=args.word_embed_dim,
            phoneme_embed_dim=args.phoneme_embed_dim,
        )
    else:
        model = build_model(target_len, feature_dim=feature_dim, channels=args.channels)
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
        "target_mode": args.target_mode,
        "band_downsample": args.band_downsample,
        "band_bits": args.band_bits,
        "band_ranges_hz": resolve_band_ranges(args.band_ranges),
        "phrases": args.phrases or list(word_to_id.keys()),
        "word_count": len(word_to_id),
        "phoneme_count": len(phoneme_vocab),
        "feature_dim": feature_dim,
        "time_dim": 3,
        "amp_env_len": manifest.get("amp_env_len", 64),
        "train_seconds": train_seconds,
        "channels": args.channels,
        "word_embed_dim": args.word_embed_dim,
        "phoneme_embed_dim": args.phoneme_embed_dim,
        "base_band_mode": args.base_band_mode,
        "timestamp": int(time.time()),
    }
    if base_bands is not None:
        scales = {}
        band_len = base_bands.shape[1]
        base_channels = base_bands.shape[2]
        base_int16 = np.zeros_like(base_bands, dtype=np.int16)
        base_int8 = np.zeros_like(base_bands, dtype=np.int8)
        base_int6 = np.zeros(
            (base_bands.shape[0], (band_len * 6 + 7) // 8, base_channels),
            dtype=np.uint8,
        )
        base_int4 = np.zeros(
            (base_bands.shape[0], (band_len + 1) // 2, base_channels),
            dtype=np.uint8,
        )
        for word, idx in word_to_id.items():
            if base_channels == 1:
                b1 = base_bands[idx, :, 0]
                q1, s1_16 = quantize_signed(b1, 16)
                base_int16[idx, :, 0] = q1.astype(np.int16)
                q1, s1_8 = quantize_signed(b1, 8)
                base_int8[idx, :, 0] = q1.astype(np.int8)
                q1, s1_6 = quantize_signed(b1, 6)
                base_int6[idx, :, 0] = pack_int6(q1).astype(np.uint8)
                q1, s1_4 = quantize_signed(b1, 4)
                base_int4[idx, :, 0] = pack_int4(q1).astype(np.uint8)
                if args.band_bits == 16:
                    scale = float(s1_16)
                elif args.band_bits == 8:
                    scale = float(s1_8)
                elif args.band_bits == 6:
                    scale = float(s1_6)
                else:
                    scale = float(s1_4)
                scales[word] = {"scale_band1": scale, "scale_band2": scale}
            else:
                b1 = base_bands[idx, :, 0]
                b2 = base_bands[idx, :, 1]
                q1, s1_16 = quantize_signed(b1, 16)
                q2, s2_16 = quantize_signed(b2, 16)
                base_int16[idx, :, 0] = q1.astype(np.int16)
                base_int16[idx, :, 1] = q2.astype(np.int16)
                q1, s1_8 = quantize_signed(b1, 8)
                q2, s2_8 = quantize_signed(b2, 8)
                base_int8[idx, :, 0] = q1.astype(np.int8)
                base_int8[idx, :, 1] = q2.astype(np.int8)
                q1, s1_6 = quantize_signed(b1, 6)
                q2, s2_6 = quantize_signed(b2, 6)
                base_int6[idx, :, 0] = pack_int6(q1).astype(np.uint8)
                base_int6[idx, :, 1] = pack_int6(q2).astype(np.uint8)
                q1, s1_4 = quantize_signed(b1, 4)
                q2, s2_4 = quantize_signed(b2, 4)
                base_int4[idx, :, 0] = pack_int4(q1).astype(np.uint8)
                base_int4[idx, :, 1] = pack_int4(q2).astype(np.uint8)
                if args.band_bits == 16:
                    scales[word] = {"scale_band1": float(s1_16), "scale_band2": float(s2_16)}
                elif args.band_bits == 8:
                    scales[word] = {"scale_band1": float(s1_8), "scale_band2": float(s2_8)}
                elif args.band_bits == 6:
                    scales[word] = {"scale_band1": float(s1_6), "scale_band2": float(s2_6)}
                else:
                    scales[word] = {"scale_band1": float(s1_4), "scale_band2": float(s2_4)}
        np.save(os.path.join(args.output_dir, "base_bands_int16.npy"), base_int16)
        np.save(os.path.join(args.output_dir, "base_bands_int8.npy"), base_int8)
        np.save(os.path.join(args.output_dir, "base_bands_int6.npy"), base_int6)
        np.save(os.path.join(args.output_dir, "base_bands_int4.npy"), base_int4)
        meta_path = os.path.join(args.output_dir, "base_bands_meta.json")
        with open(meta_path, "w", encoding="ascii") as handle:
            json.dump(
                {
                    "bits": args.band_bits,
                    "length": int(band_len),
                    "downsample": args.band_downsample,
                    "base_channels": int(base_channels),
                    "base_mode": args.base_band_mode,
                    "scales": scales,
                },
                handle,
                indent=2,
                sort_keys=True,
            )
        meta["base_bands_path"] = os.path.join(
            args.output_dir, f"base_bands_int{args.band_bits}.npy"
        )
        meta["base_bands_shape"] = list(base_bands.shape)

    if args.target_mode == "bands12":
        export_model = build_model_bands(
            target_len,
            feature_dim=feature_dim,
            downsample=args.band_downsample,
            channels=args.channels,
            word_count=len(word_to_id),
            phoneme_count=len(phoneme_vocab),
            time_dim=3,
            word_embed_dim=args.word_embed_dim,
            phoneme_embed_dim=args.phoneme_embed_dim,
            batch_size=1,
        )
    else:
        export_model = build_model(
            target_len, feature_dim=feature_dim, channels=args.channels, batch_size=1
        )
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
