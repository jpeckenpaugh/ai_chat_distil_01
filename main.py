#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys


def run_script(script_path, args):
    command = [sys.executable, script_path] + args
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="Closed-system speech POC CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser("generate-assets", help="Generate training assets.")
    gen_parser.add_argument("--output-dir", default="data")
    gen_parser.add_argument("--voice", default="Samantha")
    gen_parser.add_argument("--rate", default="180")
    gen_parser.add_argument("--phrases", nargs="+", default=["hello", "goodbye"])
    gen_parser.add_argument("--sample-rate", default="24000")
    gen_parser.add_argument("--target-seconds", default="1.0")
    gen_parser.add_argument("--trim-threshold", default="0.02")
    gen_parser.add_argument("--hint-stride", default="4")

    train_parser = subparsers.add_parser("train", help="Train reconstruction model.")
    train_parser.add_argument("--manifest", default="data/manifest.json")
    train_parser.add_argument("--epochs", default="500")
    train_parser.add_argument("--batch-size", default="2")
    train_parser.add_argument("--hint-stride", default="4")
    train_parser.add_argument("--output-dir", default="artifacts/reconstruct")

    args, extra = parser.parse_known_args()
    root = os.path.dirname(os.path.abspath(__file__))

    if args.command == "generate-assets":
        script = os.path.join(root, "scripts", "generate_assets.py")
        script_args = [
            "--output-dir",
            args.output_dir,
            "--voice",
            args.voice,
            "--rate",
            args.rate,
            "--phrases",
            *args.phrases,
            "--sample-rate",
            args.sample_rate,
            "--target-seconds",
            args.target_seconds,
            "--trim-threshold",
            args.trim_threshold,
            "--hint-stride",
            args.hint_stride,
        ] + extra
        run_script(script, script_args)
        return

    if args.command == "train":
        script = os.path.join(root, "scripts", "train_reconstruct.py")
        script_args = [
            "--manifest",
            args.manifest,
            "--epochs",
            args.epochs,
            "--batch-size",
            args.batch_size,
            "--hint-stride",
            args.hint_stride,
            "--output-dir",
            args.output_dir,
        ] + extra
        run_script(script, script_args)
        return


if __name__ == "__main__":
    main()
