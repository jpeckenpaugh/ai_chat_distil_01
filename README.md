# Closed-System Speech POC

This repo is a proof-of-concept for reconstructing canonical speech waveforms
for a closed set of phrases using lightweight models and TFLite-friendly ops.

## Quickstart

Install dependencies:
```
venv/bin/pip install -r requirements.txt
```

Generate training assets (macOS `say`, voice Samantha):
```
venv/bin/python main.py generate-assets
```

Train the reconstruction model:
```
venv/bin/python main.py train
```

## Files

- `POC.md` - POC definitions, assumptions, and phases.
- `TODO.md` - Project task list and LiteRT conversion roadmap.
- `OVERVIEW.md` - System overview and model framing.
- `scripts/generate_assets.py` - Generate WAVs, derived arrays, and hints.
- `scripts/train_reconstruct.py` - Train a small Keras model for reconstruction.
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
