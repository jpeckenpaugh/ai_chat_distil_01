#!/usr/bin/env python3
import argparse
import os
import wave
from array import array


def read_pcm16_mono(path):
    with wave.open(path, "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frame_count = wf.getnframes()

        if channels != 1:
            raise ValueError(f"expected mono audio, got {channels} channels")
        if sample_width != 2:
            raise ValueError(f"expected 16-bit PCM, got sample width {sample_width}")

        frames = wf.readframes(frame_count)
        samples = array("h")
        samples.frombytes(frames)

    return sample_rate, samples


def write_pcm16_mono(path, sample_rate, samples):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())


def max_energy_window(samples, start, end, window_len):
    if end - start < window_len:
        raise ValueError("search window shorter than clip length")

    sum_sq = [0] * (end - start + 1)
    running = 0
    for i in range(start, end):
        s = samples[i]
        running += s * s
        sum_sq[i - start + 1] = running

    best_start = start
    best_energy = -1
    max_start = end - window_len
    for window_start in range(start, max_start + 1):
        local_start = window_start - start
        local_end = local_start + window_len
        energy = sum_sq[local_end] - sum_sq[local_start]
        if energy > best_energy:
            best_energy = energy
            best_start = window_start

    return best_start, best_energy


def extract_clips(args):
    sample_rate, samples = read_pcm16_mono(args.input)
    if sample_rate != args.sample_rate:
        raise ValueError(
            f"expected {args.sample_rate} Hz, got {sample_rate} Hz; "
            "resample when recording or with ffmpeg"
        )

    clip_len = int(round(args.clip_seconds * sample_rate))
    search_before = int(round(args.search_before_seconds * sample_rate))
    search_after = int(round(args.search_after_seconds * sample_rate))

    os.makedirs(args.output_dir, exist_ok=True)

    for index, phrase in enumerate(args.phrases):
        expected_start = int(
            round((args.lead_in_ms + index * args.gap_ms) / 1000.0 * sample_rate)
        )
        search_start = max(0, expected_start - search_before)
        search_end = min(len(samples), expected_start + search_after)

        best_start, best_energy = max_energy_window(
            samples, search_start, search_end, clip_len
        )
        clip = samples[best_start : best_start + clip_len]
        out_path = os.path.join(args.output_dir, f"{phrase}.wav")
        write_pcm16_mono(out_path, sample_rate, clip)

        start_sec = best_start / sample_rate
        print(
            f"wrote {out_path} (start={start_sec:.3f}s, energy={best_energy})"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Extract fixed-length clips by max-energy window around scheduled speech."
    )
    parser.add_argument("--input", required=True, help="Path to baseline_raw.wav")
    parser.add_argument(
        "--output-dir",
        default="data/baseline",
        help="Directory to write phrase clips",
    )
    parser.add_argument(
        "--phrases",
        nargs="+",
        default=["hello", "goodbye"],
        help="Phrases in scheduled order",
    )
    parser.add_argument("--sample-rate", type=int, default=24000)
    parser.add_argument("--clip-seconds", type=float, default=1.0)
    parser.add_argument("--lead-in-ms", type=int, default=1200)
    parser.add_argument("--gap-ms", type=int, default=2000)
    parser.add_argument("--search-before-seconds", type=float, default=0.6)
    parser.add_argument("--search-after-seconds", type=float, default=1.6)

    args = parser.parse_args()
    extract_clips(args)


if __name__ == "__main__":
    main()
