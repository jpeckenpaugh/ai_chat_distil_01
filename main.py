#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys
from glob import glob


def run_script(script_path, args):
    command = [sys.executable, script_path] + args
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def list_models(base_dir):
    patterns = [
        os.path.join(base_dir, "model.keras"),
        os.path.join(base_dir, "*", "model.keras"),
    ]
    models = []
    for pattern in patterns:
        for path in glob(pattern):
            if os.path.isfile(path):
                models.append(path)
    models = sorted(set(models))
    return models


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
    train_parser.add_argument("--epochs", default="100")
    train_parser.add_argument("--batch-size", default="2")
    train_parser.add_argument("--hint-stride", default="4")
    train_parser.add_argument("--hint-scale", default="1.0")
    train_parser.add_argument("--disable-hints", action="store_true")
    train_parser.add_argument("--mask-derived-prob", default="0.0")
    train_parser.add_argument("--mask-hints-prob", default="0.0")
    train_parser.add_argument("--channels", default="64")
    train_parser.add_argument("--word-embed-dim", default="16")
    train_parser.add_argument("--phoneme-embed-dim", default="16")
    train_parser.add_argument("--target-mode", default="full")
    train_parser.add_argument("--band-downsample", default="2")
    train_parser.add_argument("--band-bits", default="4")
    train_parser.add_argument("--band-ranges", default="default")
    train_parser.add_argument("--base-band-mode", default="pair")
    train_parser.add_argument("--output-dir", default="artifacts/reconstruct")
    train_parser.add_argument("--run-id", default=None)
    train_parser.add_argument("--phrases", nargs="*", default=None)

    eval_parser = subparsers.add_parser("eval", help="Evaluate reconstruction model.")
    eval_parser.add_argument("--manifest", default="data/manifest.json")
    eval_parser.add_argument("--model", default="artifacts/reconstruct/model.keras")
    eval_parser.add_argument("--hint-stride", default="4")

    tflite_parser = subparsers.add_parser("convert-tflite", help="Convert SavedModel to TFLite.")
    tflite_parser.add_argument("--manifest", default="data/manifest.json")
    tflite_parser.add_argument("--saved-model", default="artifacts/reconstruct/saved_model")
    tflite_parser.add_argument("--output", default="artifacts/reconstruct/model.tflite")
    tflite_parser.add_argument("--hint-stride", default="4")
    tflite_parser.add_argument("--parity", action="store_true")

    serve_parser = subparsers.add_parser("serve", help="Start a local static server.")
    serve_parser.add_argument("--port", default="8080")
    serve_parser.add_argument("--bind", default="127.0.0.1")

    build_parser = subparsers.add_parser("build", help="Run train -> tflite -> demo pipeline.")
    build_parser.add_argument("--manifest", default="data/manifest.json")
    build_parser.add_argument("--epochs", default="100")
    build_parser.add_argument("--batch-size", default="2")
    build_parser.add_argument("--hint-stride", default="4")
    build_parser.add_argument("--hint-scale", default="1.0")
    build_parser.add_argument("--disable-hints", action="store_true")
    build_parser.add_argument("--mask-derived-prob", default="0.0")
    build_parser.add_argument("--mask-hints-prob", default="0.0")
    build_parser.add_argument("--channels", default="64")
    build_parser.add_argument("--word-embed-dim", default="16")
    build_parser.add_argument("--phoneme-embed-dim", default="16")
    build_parser.add_argument("--target-mode", default="full")
    build_parser.add_argument("--band-downsample", default="2")
    build_parser.add_argument("--band-bits", default="4")
    build_parser.add_argument("--band-ranges", default="default")
    build_parser.add_argument("--base-band-mode", default="pair")
    build_parser.add_argument("--output-dir", default="artifacts/reconstruct")
    build_parser.add_argument("--demo-output", default="html/tflite_demo.html")
    build_parser.add_argument("--run-id", default=None)
    build_parser.add_argument("--phrases", nargs="*", default=None)
    build_parser.add_argument("--parity", action="store_true")

    dash_parser = subparsers.add_parser("dashboard", help="Serve dashboard with API.")
    dash_parser.add_argument("--port", default="8080")
    dash_parser.add_argument("--bind", default="127.0.0.1")

    vendor_parser = subparsers.add_parser("vendor-runtime", help="Vendor LiteRT web runtime.")
    vendor_parser.add_argument("--output-dir", default="html/vendor")
    vendor_parser.add_argument("--litert-version", default="2.0.0")

    validate_parser = subparsers.add_parser("validate", help="Play and score a phrase.")
    validate_parser.add_argument("--manifest", default="data/manifest.json")
    validate_parser.add_argument("--model", default="artifacts/reconstruct/model.keras")
    validate_parser.add_argument("--tflite-model", default="artifacts/reconstruct/model.tflite")
    validate_parser.add_argument("--model-id", default=None)
    validate_parser.add_argument("--list-models", action="store_true")
    validate_parser.add_argument("--phrase", default="hello")
    validate_parser.add_argument("--hint-stride", default="4")
    validate_parser.add_argument("--output-dir", default="artifacts/validate")
    validate_parser.add_argument("--no-play", action="store_true")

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
            "--hint-scale",
            args.hint_scale,
            "--channels",
            args.channels,
            "--word-embed-dim",
            args.word_embed_dim,
            "--phoneme-embed-dim",
            args.phoneme_embed_dim,
            "--output-dir",
            args.output_dir,
        ] + extra
        if args.disable_hints:
            script_args.append("--disable-hints")
        script_args += ["--target-mode", args.target_mode]
        script_args += ["--band-downsample", args.band_downsample]
        script_args += ["--band-bits", args.band_bits]
        script_args += ["--band-ranges", args.band_ranges]
        script_args += ["--base-band-mode", args.base_band_mode]
        if args.mask_derived_prob != "0.0":
            script_args += ["--mask-derived-prob", args.mask_derived_prob]
        if args.mask_hints_prob != "0.0":
            script_args += ["--mask-hints-prob", args.mask_hints_prob]
        if args.run_id:
            script_args += ["--run-id", args.run_id]
        if args.phrases:
            script_args += ["--phrases", *args.phrases]
        run_script(script, script_args)
        return

    if args.command == "eval":
        script = os.path.join(root, "scripts", "eval_reconstruct.py")
        script_args = [
            "--manifest",
            args.manifest,
            "--model",
            args.model,
            "--hint-stride",
            args.hint_stride,
        ] + extra
        run_script(script, script_args)
        return

    if args.command == "convert-tflite":
        script = os.path.join(root, "scripts", "convert_tflite.py")
        script_args = [
            "--manifest",
            args.manifest,
            "--saved-model",
            args.saved_model,
            "--output",
            args.output,
            "--hint-stride",
            args.hint_stride,
        ]
        if args.parity:
            script_args.append("--parity")
        script_args += extra
        run_script(script, script_args)
        return

    if args.command == "serve":
        command = [
            sys.executable,
            "-m",
            "http.server",
            args.port,
            "--bind",
            args.bind,
        ]
        result = subprocess.run(command)
        if result.returncode != 0:
            raise SystemExit(result.returncode)
        return

    if args.command == "build":
        train_script = os.path.join(root, "scripts", "train_reconstruct.py")
        train_args = [
            "--manifest",
            args.manifest,
            "--epochs",
            args.epochs,
            "--batch-size",
            args.batch_size,
            "--hint-stride",
            args.hint_stride,
            "--hint-scale",
            args.hint_scale,
            "--channels",
            args.channels,
            "--word-embed-dim",
            args.word_embed_dim,
            "--phoneme-embed-dim",
            args.phoneme_embed_dim,
            "--output-dir",
            args.output_dir,
        ]
        if args.disable_hints:
            train_args.append("--disable-hints")
        train_args += ["--target-mode", args.target_mode]
        train_args += ["--band-downsample", args.band_downsample]
        train_args += ["--band-bits", args.band_bits]
        train_args += ["--band-ranges", args.band_ranges]
        train_args += ["--base-band-mode", args.base_band_mode]
        if args.mask_derived_prob != "0.0":
            train_args += ["--mask-derived-prob", args.mask_derived_prob]
        if args.mask_hints_prob != "0.0":
            train_args += ["--mask-hints-prob", args.mask_hints_prob]
        if args.run_id:
            train_args += ["--run-id", args.run_id]
        if args.phrases:
            train_args += ["--phrases", *args.phrases]
        run_script(train_script, train_args)

        tflite_script = os.path.join(root, "scripts", "convert_tflite.py")
        output_dir = (
            os.path.join(args.output_dir, args.run_id)
            if args.run_id
            else args.output_dir
        )
        tflite_args = [
            "--manifest",
            args.manifest,
            "--saved-model",
            os.path.join(output_dir, "saved_model"),
            "--output",
            os.path.join(output_dir, "model.tflite"),
            "--hint-stride",
            args.hint_stride,
        ]
        if args.parity:
            tflite_args.append("--parity")
        run_script(tflite_script, tflite_args)

        demo_script = os.path.join(root, "scripts", "build_tflite_demo.py")
        run_script(
            demo_script,
            [
                "--manifest",
                args.manifest,
                "--tflite-model",
                os.path.join(output_dir, "model.tflite"),
                "--output",
                args.demo_output,
                "--hint-stride",
                args.hint_stride,
            ],
        )
        return

    if args.command == "dashboard":
        script = os.path.join(root, "scripts", "dashboard_server.py")
        script_args = [
            "--port",
            args.port,
            "--bind",
            args.bind,
        ] + extra
        run_script(script, script_args)
        return

    if args.command == "vendor-runtime":
        script = os.path.join(root, "scripts", "vendor_litert_web.py")
        script_args = [
            "--output-dir",
            args.output_dir,
            "--litert-version",
            args.litert_version,
        ] + extra
        run_script(script, script_args)
        return

    if args.command == "validate":
        base_dir = "artifacts/reconstruct"
        if args.list_models:
            models = list_models(base_dir)
            if not models:
                print("no models found under artifacts/reconstruct")
            else:
                for path in models:
                    print(path)
            return

        if args.model_id:
            args.model = os.path.join(base_dir, args.model_id, "model.keras")

        script = os.path.join(root, "scripts", "validate_phrase.py")
        script_args = [
            "--manifest",
            args.manifest,
            "--model",
            args.model,
            "--tflite-model",
            args.tflite_model,
            "--phrase",
            args.phrase,
            "--hint-stride",
            args.hint_stride,
            "--output-dir",
            args.output_dir,
        ]
        if args.no_play:
            script_args.append("--no-play")
        script_args += extra
        run_script(script, script_args)
        return


if __name__ == "__main__":
    main()
