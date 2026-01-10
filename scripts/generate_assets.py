#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import wave

import numpy as np


PHONEMES = {
    "hello": ["HH", "AH0", "L", "OW1"],
    "goodbye": ["G", "UH1", "D", "B", "AY2"],
}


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


def quantize_int16(arr):
    max_abs = float(np.max(np.abs(arr)))
    scale = max_abs / 32767.0 if max_abs > 0 else 1.0
    quant = np.clip(np.round(arr / scale), -32768, 32767).astype(np.int16)
    return quant, scale


def synthesize_phrase(phrase, voice, rate, raw_dir):
    aiff_path = os.path.join(raw_dir, f"{phrase}.aiff")
    wav_path = os.path.join(raw_dir, f"{phrase}.wav")
    run(["say", "-v", voice, "-r", str(rate), "-o", aiff_path, phrase])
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


def main():
    parser = argparse.ArgumentParser(
        description="Generate training assets for closed-system phrases."
    )
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--voice", default="Samantha")
    parser.add_argument("--rate", type=int, default=180)
    parser.add_argument("--phrases", nargs="+", default=["hello", "goodbye"])
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--target-seconds", type=float, default=1.0)
    parser.add_argument("--trim-threshold", type=float, default=0.02)
    parser.add_argument("--hint-stride", type=int, default=4)
    args = parser.parse_args()

    raw_dir = os.path.join(args.output_dir, "raw")
    targets_dir = os.path.join(args.output_dir, "targets")
    derived_dir = os.path.join(args.output_dir, "derived")
    hints_dir = os.path.join(args.output_dir, "hints")
    phonemes_dir = os.path.join(args.output_dir, "phonemes")

    for path in [raw_dir, targets_dir, derived_dir, hints_dir, phonemes_dir]:
        os.makedirs(path, exist_ok=True)

    manifest = {
        "sample_rate": args.sample_rate,
        "target_seconds": args.target_seconds,
        "voice": args.voice,
        "rate": args.rate,
        "trim_threshold": args.trim_threshold,
        "hint_stride": args.hint_stride,
        "phrases": {},
    }

    target_len = int(round(args.sample_rate * args.target_seconds))

    for phrase in args.phrases:
        raw_wav = synthesize_phrase(phrase, args.voice, args.rate, raw_dir)
        sample_rate, pcm16 = read_pcm16_mono(raw_wav)
        if sample_rate != args.sample_rate:
            raise ValueError(
                f"{phrase}: expected {args.sample_rate} Hz, got {sample_rate} Hz"
            )

        x_float = pcm16.astype(np.float32) / 32768.0
        x_float, peak = peak_normalize(x_float)
        x_float = trim_by_threshold(x_float, args.trim_threshold)
        x_float = center_to_length(x_float, target_len)

        target_npy = os.path.join(targets_dir, f"{phrase}.npy")
        np.save(target_npy, x_float.astype(np.float32))

        target_wav = os.path.join(targets_dir, f"{phrase}.wav")
        target_pcm16 = np.clip(np.round(x_float * 32767.0), -32768, 32767).astype(
            np.int16
        )
        write_pcm16_mono(target_wav, args.sample_rate, target_pcm16)

        derived_int16 = derive_2x_int16(x_float)
        derived_path = os.path.join(derived_dir, f"{phrase}_int16.npy")
        np.save(derived_path, derived_int16)

        hints = compute_hints(x_float, args.hint_stride)
        hint_paths = {}
        hint_scales = {}
        for name, arr in hints.items():
            quant, scale = quantize_int16(arr.astype(np.float32))
            path = os.path.join(hints_dir, f"{phrase}_{name}_int16.npy")
            np.save(path, quant)
            hint_paths[name] = path
            hint_scales[name] = scale

        phoneme_tokens = PHONEMES.get(phrase, [])
        phoneme_path = os.path.join(phonemes_dir, f"{phrase}.txt")
        with open(phoneme_path, "w", encoding="ascii") as handle:
            handle.write(" ".join(phoneme_tokens) + "\n")

        manifest["phrases"][phrase] = {
            "target_npy": target_npy,
            "target_wav": target_wav,
            "derived_int16_npy": derived_path,
            "phonemes": phoneme_tokens,
            "phonemes_path": phoneme_path,
            "hints_int16_npy": hint_paths,
            "hints_scale": hint_scales,
            "peak_before_norm": peak,
        }

    manifest_path = os.path.join(args.output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="ascii") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)

    print(f"wrote manifest {manifest_path}")


if __name__ == "__main__":
    main()
