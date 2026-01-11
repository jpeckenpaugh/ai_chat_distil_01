#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import wave

import numpy as np
import pronouncing


def run(cmd):
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(cmd)}\n{result.stdout}\n{result.stderr}"
        )


def read_pcm16_mono(path):
    with wave.open(path, "rb") as wf:
        if wf.getnchannels() != 1:
            raise ValueError(f"expected mono wav, got {wf.getnchannels()} channels")
        if wf.getsampwidth() != 2:
            raise ValueError(f"expected 16-bit PCM, got {wf.getsampwidth() * 8}-bit")
        sample_rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    samples = np.frombuffer(frames, dtype=np.int16)
    return sample_rate, samples


def write_pcm16_mono(path, sample_rate, samples):
    samples = samples.astype(np.int16, copy=False)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def peak_normalize(x):
    peak = np.max(np.abs(x))
    if peak == 0:
        return x, 0.0
    return x / peak, float(peak)


def rms_level(x):
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def center_to_length(x, length):
    if len(x) == length:
        return x
    if len(x) > length:
        start = (len(x) - length) // 2
        return x[start : start + length]
    pad_total = length - len(x)
    left = pad_total // 2
    right = pad_total - left
    return np.pad(x, (left, right), mode="constant")


def trim_by_threshold(x, threshold):
    active = np.where(np.abs(x) >= threshold)[0]
    if active.size == 0:
        return x
    start = active[0]
    end = active[-1] + 1
    return x[start:end]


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


def derive_2x_int16(x_float):
    n = len(x_float)
    out = np.zeros(n * 2, dtype=np.float32)
    out[0::2] = x_float
    out[1:-1:2] = (x_float[:-1] + x_float[1:]) * 0.5
    out[-1] = x_float[-1]
    out_int16 = np.clip(np.round(out * 32767.0), -32768, 32767).astype(np.int16)
    return out_int16


def compute_hints(x_float, stride):
    f1 = np.zeros_like(x_float)
    f1[1:] = x_float[1:] - x_float[:-1]
    f2 = np.zeros_like(x_float)
    f2[2:] = x_float[2:] - 2.0 * x_float[1:-1] + x_float[:-2]
    integ = np.cumsum(x_float)

    def downsample(arr):
        return arr[::stride]

    return {
        "f1": downsample(f1),
        "f2": downsample(f2),
        "integral": downsample(integ),
    }


def compute_amp_envelope(x_float, length):
    if length <= 0:
        return np.zeros(1, dtype=np.float32)
    if len(x_float) == length:
        return np.abs(x_float).astype(np.float32)
    x = np.abs(x_float).astype(np.float32)
    idx = np.linspace(0, len(x) - 1, num=length, dtype=np.float32)
    return np.interp(idx, np.arange(len(x), dtype=np.float32), x).astype(np.float32)


def quantize_int16(arr):
    max_abs = float(np.max(np.abs(arr)))
    scale = max_abs / 32767.0 if max_abs > 0 else 1.0
    quant = np.clip(np.round(arr / scale), -32768, 32767).astype(np.int16)
    return quant, scale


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


def write_band_assets(x_float, sample_rate, derived_dir, word, downsample=2):
    band1 = bandpass_fft(x_float, sample_rate, 0, 240)
    band2 = bandpass_fft(x_float, sample_rate, 240, 3000)
    band1 = downsample_mean(band1, downsample)
    band2 = downsample_mean(band2, downsample)
    meta = {
        "downsample": int(downsample),
        "length": int(band1.shape[0]),
        "bands": {},
        "ranges_hz": [[0, 240], [240, 3000]],
    }

    for bits in (4, 6, 8, 16):
        q1, s1 = quantize_signed(band1, bits)
        q2, s2 = quantize_signed(band2, bits)
        if bits == 4:
            np.save(
                os.path.join(derived_dir, f"{word}_band1_int4.npy"),
                pack_int4(q1),
            )
            np.save(
                os.path.join(derived_dir, f"{word}_band2_int4.npy"),
                pack_int4(q2),
            )
        elif bits == 6:
            np.save(
                os.path.join(derived_dir, f"{word}_band1_int6.npy"),
                pack_int6(q1),
            )
            np.save(
                os.path.join(derived_dir, f"{word}_band2_int6.npy"),
                pack_int6(q2),
            )
        elif bits == 8:
            np.save(
                os.path.join(derived_dir, f"{word}_band1_int8.npy"),
                q1.astype(np.int8),
            )
            np.save(
                os.path.join(derived_dir, f"{word}_band2_int8.npy"),
                q2.astype(np.int8),
            )
        else:
            np.save(
                os.path.join(derived_dir, f"{word}_band1_int16.npy"),
                q1.astype(np.int16),
            )
            np.save(
                os.path.join(derived_dir, f"{word}_band2_int16.npy"),
                q2.astype(np.int16),
            )
        meta["bands"][f"int{bits}"] = {
            "scale_band1": float(s1),
            "scale_band2": float(s2),
        }

    meta_path = os.path.join(derived_dir, f"{word}_bands_meta.json")
    with open(meta_path, "w", encoding="ascii") as handle:
        json.dump(meta, handle, indent=2, sort_keys=True)


def synthesize_phrase(phrase, voice, rate, raw_dir, tts_text=None):
    if tts_text is None:
        tts_text = phrase
    aiff_path = os.path.join(raw_dir, f"{phrase}.aiff")
    wav_path = os.path.join(raw_dir, f"{phrase}.wav")
    run(["say", "-v", voice, "-r", str(rate), "-o", aiff_path, tts_text])
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            aiff_path,
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            wav_path,
        ]
    )
    return wav_path


def generate_phonemes(word):
    phones = pronouncing.phones_for_word(word)
    if not phones:
        return []
    return phones[0].split()


def process_pcm16(pcm16, sample_rate, target_seconds, trim_threshold, tail_fade_ms):
    x_float = pcm16.astype(np.float32) / 32768.0
    x_float, peak = peak_normalize(x_float)
    x_float = trim_by_threshold(x_float, trim_threshold)
    target_len = int(round(sample_rate * target_seconds))
    x_float = center_to_length(x_float, target_len)
    x_float = fade_out_tail(x_float, sample_rate, tail_fade_ms)
    rms_target = rms_level(x_float)
    return x_float, peak, rms_target


def generate_assets(
    word, manifest, phonemes=None, output_dir="data", source="tts", tts_text=None
):
    voice = manifest.get("voice", "Samantha")
    rate = manifest.get("rate", 180)
    sample_rate = manifest.get("sample_rate", 24000)
    target_seconds = manifest.get("target_seconds", 1.0)
    trim_threshold = manifest.get("trim_threshold", 0.02)
    tail_fade_ms = float(manifest.get("tail_fade_ms", 20.0))
    hint_stride = manifest.get("hint_stride", 4)

    raw_dir = os.path.join(output_dir, "raw")
    targets_dir = os.path.join(output_dir, "targets")
    derived_dir = os.path.join(output_dir, "derived")
    hints_dir = os.path.join(output_dir, "hints")
    phonemes_dir = os.path.join(output_dir, "phonemes")
    for path in [raw_dir, targets_dir, derived_dir, hints_dir, phonemes_dir]:
        os.makedirs(path, exist_ok=True)

    raw_wav = synthesize_phrase(word, voice, rate, raw_dir, tts_text=tts_text)
    sr, pcm16 = read_pcm16_mono(raw_wav)
    if sr != sample_rate:
        raise ValueError(f"expected {sample_rate} Hz, got {sr} Hz")

    x_float, peak, rms_target = process_pcm16(
        pcm16, sample_rate, target_seconds, trim_threshold, tail_fade_ms
    )

    target_npy = os.path.join(targets_dir, f"{word}.npy")
    np.save(target_npy, x_float.astype(np.float32))

    target_wav = os.path.join(targets_dir, f"{word}.wav")
    target_pcm16 = np.clip(np.round(x_float * 32767.0), -32768, 32767).astype(
        np.int16
    )
    write_pcm16_mono(target_wav, sample_rate, target_pcm16)

    derived_int16 = derive_2x_int16(x_float)
    derived_path = os.path.join(derived_dir, f"{word}_int16.npy")
    np.save(derived_path, derived_int16)
    write_band_assets(x_float, sample_rate, derived_dir, word, downsample=2)
    write_band_assets(x_float, sample_rate, derived_dir, word, downsample=2)

    hints = compute_hints(x_float, hint_stride)
    amp_len = int(manifest.get("amp_env_len", 64))
    amp_env = compute_amp_envelope(x_float, amp_len)
    amp_quant, amp_scale = quantize_int16(amp_env)
    amp_path = os.path.join(derived_dir, f"{word}_amp_env_int16.npy")
    np.save(amp_path, amp_quant)
    hint_paths = {}
    hint_scales = {}
    for name, arr in hints.items():
        quant, scale = quantize_int16(arr.astype(np.float32))
        path = os.path.join(hints_dir, f"{word}_{name}_int16.npy")
        np.save(path, quant)
        hint_paths[name] = path
        hint_scales[name] = scale

    if phonemes is None:
        phonemes = generate_phonemes(word)
    phoneme_path = os.path.join(phonemes_dir, f"{word}.txt")
    with open(phoneme_path, "w", encoding="ascii") as handle:
        handle.write(" ".join(phonemes) + "\n")

    return {
        "target_npy": target_npy,
        "target_wav": target_wav,
        "derived_int16_npy": derived_path,
        "amp_env_int16_npy": amp_path,
        "amp_env_scale": amp_scale,
        "amp_env_len": amp_len,
        "phonemes": phonemes,
        "phonemes_path": phoneme_path,
        "hints_int16_npy": hint_paths,
        "hints_scale": hint_scales,
        "peak_before_norm": peak,
        "rms_target": rms_target,
        "source": source,
    }


def generate_assets_from_wav(
    word, manifest, wav_path, phonemes=None, output_dir="data", source="mic"
):
    sample_rate = manifest.get("sample_rate", 24000)
    target_seconds = manifest.get("target_seconds", 1.0)
    trim_threshold = manifest.get("trim_threshold", 0.02)
    tail_fade_ms = float(manifest.get("tail_fade_ms", 20.0))
    hint_stride = manifest.get("hint_stride", 4)

    raw_dir = os.path.join(output_dir, "raw")
    targets_dir = os.path.join(output_dir, "targets")
    derived_dir = os.path.join(output_dir, "derived")
    hints_dir = os.path.join(output_dir, "hints")
    phonemes_dir = os.path.join(output_dir, "phonemes")
    for path in [raw_dir, targets_dir, derived_dir, hints_dir, phonemes_dir]:
        os.makedirs(path, exist_ok=True)

    raw_copy = os.path.join(raw_dir, f"{word}_mic.wav")
    if os.path.abspath(wav_path) != os.path.abspath(raw_copy):
        with open(wav_path, "rb") as src, open(raw_copy, "wb") as dst:
            dst.write(src.read())

    sr, pcm16 = read_pcm16_mono(raw_copy)
    if sr != sample_rate:
        raise ValueError(f"expected {sample_rate} Hz, got {sr} Hz")

    x_float, peak, rms_target = process_pcm16(
        pcm16, sample_rate, target_seconds, trim_threshold, tail_fade_ms
    )

    target_npy = os.path.join(targets_dir, f"{word}.npy")
    np.save(target_npy, x_float.astype(np.float32))

    target_wav = os.path.join(targets_dir, f"{word}.wav")
    target_pcm16 = np.clip(np.round(x_float * 32767.0), -32768, 32767).astype(
        np.int16
    )
    write_pcm16_mono(target_wav, sample_rate, target_pcm16)

    derived_int16 = derive_2x_int16(x_float)
    derived_path = os.path.join(derived_dir, f"{word}_int16.npy")
    np.save(derived_path, derived_int16)

    hints = compute_hints(x_float, hint_stride)
    amp_len = int(manifest.get("amp_env_len", 64))
    amp_env = compute_amp_envelope(x_float, amp_len)
    amp_quant, amp_scale = quantize_int16(amp_env)
    amp_path = os.path.join(derived_dir, f"{word}_amp_env_int16.npy")
    np.save(amp_path, amp_quant)
    hint_paths = {}
    hint_scales = {}
    for name, arr in hints.items():
        quant, scale = quantize_int16(arr.astype(np.float32))
        path = os.path.join(hints_dir, f"{word}_{name}_int16.npy")
        np.save(path, quant)
        hint_paths[name] = path
        hint_scales[name] = scale

    if phonemes is None:
        phonemes = generate_phonemes(word)
    phoneme_path = os.path.join(phonemes_dir, f"{word}.txt")
    with open(phoneme_path, "w", encoding="ascii") as handle:
        handle.write(" ".join(phonemes) + "\n")

    return {
        "target_npy": target_npy,
        "target_wav": target_wav,
        "derived_int16_npy": derived_path,
        "amp_env_int16_npy": amp_path,
        "amp_env_scale": amp_scale,
        "amp_env_len": amp_len,
        "phonemes": phonemes,
        "phonemes_path": phoneme_path,
        "hints_int16_npy": hint_paths,
        "hints_scale": hint_scales,
        "peak_before_norm": peak,
        "rms_target": rms_target,
        "source": source,
    }


def add_word(
    manifest_path,
    word,
    phonemes=None,
    output_dir="data",
    tts_text=None,
):
    if not os.path.exists(manifest_path):
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        empty_manifest = {
            "sample_rate": 24000,
            "target_seconds": 1.0,
            "voice": "Samantha",
            "rate": 180,
            "trim_threshold": 0.02,
            "hint_stride": 4,
            "amp_env_len": 64,
            "tail_fade_ms": 20.0,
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

    with open(manifest_path, "r", encoding="ascii") as handle:
        manifest = json.load(handle)

    if word in manifest["phrases"]:
        raise ValueError(f"word already exists: {word}")

    assets = generate_assets(
        word,
        manifest,
        phonemes=phonemes,
        output_dir=output_dir,
        tts_text=tts_text,
    )
    manifest["phrases"][word] = assets

    with open(manifest_path, "w", encoding="ascii") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    return assets


def upsert_word_from_wav(
    manifest_path,
    word,
    wav_path,
    phonemes=None,
    output_dir="data",
):
    if not os.path.exists(manifest_path):
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        empty_manifest = {
            "sample_rate": 24000,
            "target_seconds": 1.0,
            "voice": "Samantha",
            "rate": 180,
            "trim_threshold": 0.02,
            "hint_stride": 4,
            "amp_env_len": 64,
            "tail_fade_ms": 20.0,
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

    with open(manifest_path, "r", encoding="ascii") as handle:
        manifest = json.load(handle)

    assets = generate_assets_from_wav(
        word, manifest, wav_path, phonemes=phonemes, output_dir=output_dir
    )
    manifest["phrases"][word] = assets

    with open(manifest_path, "w", encoding="ascii") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    return assets


def main():
    parser = argparse.ArgumentParser(description="Add a new word and assets.")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--word", required=True)
    parser.add_argument("--phonemes", nargs="*", default=None)
    args = parser.parse_args()

    add_word(args.manifest, args.word, phonemes=args.phonemes)
    print(f"added word: {args.word}")


if __name__ == "__main__":
    main()
