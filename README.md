# Closed-System Speech POC

This repo is a proof-of-concept for reconstructing canonical speech waveforms
for a closed set of phrases using lightweight models and TFLite-friendly ops.

## Quickstart

Install dependencies:
```
venv/bin/pip install -r requirements.txt
```

Note: `ai_edge_litert` is included to use the LiteRT interpreter. If it fails to
load on your platform, the CLI falls back to `tf.lite.Interpreter` and prints
the import error.

Generate training assets (macOS `say`, voice Samantha):
```
venv/bin/python main.py generate-assets
```

Train the reconstruction model:
```
venv/bin/python main.py train
```

Evaluate reconstruction quality:
```
venv/bin/python main.py eval
```

Convert to TFLite (with parity check):
```
venv/bin/python main.py convert-tflite --parity
```

Build everything (train + tflite + demo):
```
venv/bin/python main.py build --parity
```

Vendor LiteRT web runtime locally:
```
venv/bin/python main.py vendor-runtime
```

Train with a tagged output directory:
```
venv/bin/python main.py train --epochs 1000 --run-id run_1000e
```

Validate a phrase (plays target then predicted):
```
venv/bin/python main.py validate --phrase hello
```

List available models:
```
venv/bin/python main.py validate --list-models
```

Validate with a specific run ID:
```
venv/bin/python main.py validate --model-id run_1000e --phrase hello
```

Serve the demo locally:
```
venv/bin/python main.py serve --port 8080
```

Serve the dashboard with API:
```
venv/bin/python main.py dashboard --port 8080
```

From the dashboard, you can:
- List assets and models
- Run validation modes
- Start training jobs (with optional phrase subset)

## Files

- `POC.md` - POC definitions, assumptions, and phases.
- `TODO.md` - Project task list and LiteRT conversion roadmap.
- `OVERVIEW.md` - System overview and model framing.
- `scripts/generate_assets.py` - Generate WAVs, derived arrays, and hints.
- `scripts/train_reconstruct.py` - Train a small Keras model for reconstruction.
- `scripts/eval_reconstruct.py` - Report MAE/MSE vs targets.
- `scripts/convert_tflite.py` - Convert to TFLite and optionally check parity.
- `main.py` - CLI wrapper.

## Data layout (generated)

```
data/
  manifest.json
  raw/
    hello.aiff
    hello.wav
    goodbye.aiff
    goodbye.wav
  targets/
    hello.npy
    hello.wav
    goodbye.npy
    goodbye.wav
  derived/
    hello_int16.npy
    goodbye_int16.npy
  hints/
    hello_f1_int16.npy
    hello_f2_int16.npy
    hello_integral_int16.npy
    goodbye_f1_int16.npy
    goodbye_f2_int16.npy
    goodbye_integral_int16.npy
  phonemes/
    hello.txt
    goodbye.txt
```

## SavedModel output

After training, the model is saved to:
```
artifacts/reconstruct/saved_model/
```

## Next steps

- Convert the SavedModel to TFLite (LiteRT 2.0 target).
- Validate TFLite output parity with the SavedModel.
