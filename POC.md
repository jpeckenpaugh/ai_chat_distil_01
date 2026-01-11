# POC - Training Inputs and Reconstruction Focus

This POC defines the minimal input set for the training pipeline and
the initial learning objective: reconstruct the target float32 waveform.

## Inputs per sample

1. Word (e.g., "hello")
2. Phonemes (sequence)
3. Target waveform (float32 array, 24,000 samples)
4. Base bands (bands 1+2) stored as int4/6/8/16 with downsample.
   - Example: downsample=4 -> 6,000 samples per band.
   - base band mode: avg (single channel) or pair (two channels).
5. Source metadata (tts vs mic) and normalization stats (peak, RMS)

## Training focus (Phase 1)

- Task: reconstruct the float32 target waveform from word/phoneme inputs and base bands.
- Output: 24,000 float32 samples aligned to the target.

## Training focus (Phase 2)

- Randomly mask base bands to force robustness.
- Use text-only postulate mode for unseen words (no target stats).

## Phases and tasks

### Phase 0 - Definitions and setup

- [x] Define phrase inventory and target durations (24,000 samples each).
  - Phrases: "hello", "goodbye"
  - Target duration: 1.0s at 24 kHz (24,000 samples)
- [x] Define phoneme format and extraction method.
  - Format: ARPAbet tokens (CMU dict style)
  - Extraction: CMU dict lookup by word
- [x] Define derived waveform rules (2x length, int16).
  - Rule: linear interpolation (insert midpoint between each adjacent sample)
  - Output: 48,000 samples, int16 quantized
- [x] Define hint schemas (f'(x), f''(x), integral) and mapping metadata.
  - f'(x): first difference on float32 target, downsample by stride 4
  - f''(x): second difference on float32 target, downsample by stride 4
  - integral: cumulative sum over float32 target, downsample by stride 4
  - Mapping: stride=4, offset=0, window=4
- [x] Choose canonical sample rate and normalization policy.
  - Sample rate: 24,000 Hz
  - Normalization: peak normalize to -1.0..1.0 and center waveform in 1.0s window
  - Source voice: macOS `say` voice "Samantha" (rate 180 WPM)
  - Mic filter: highpass/lowpass + denoise (via ffmpeg)

### Phase 1 - Training asset generation

- [x] Generate canonical float32 targets for each phrase.
- [x] Generate base band assets (bands 1+2, downsampled).
- [x] Compute phoneme sequences for each phrase.
- [x] Package assets into a consistent folder layout and manifest.
- [x] Allow mic-recorded replacements for targets (same pipeline).

### Phase 2 - Model and training pipeline

- [x] Implement input pipeline for word, phonemes, and base bands.
- [x] Build a lightweight model to reconstruct float32 targets.
- [x] Define reconstruction metrics (MAE/MSE/corr).
- [x] Train on full inputs until reconstruction targets are met.
- [x] Train with masking for base bands to support text-only postulate.

Run (Phase 2 draft):
```
venv/bin/pip install -r requirements.txt
venv/bin/python scripts/train_reconstruct.py --manifest data/manifest.json
```

### Phase 3 - Input ablation and robustness

- [x] Hide base band inputs and retrain for recovery.
- [ ] Evaluate text-only postulate quality for unseen words.

### Phase 4 - Refiner (post-processing)

- [x] Add refiner training plumbing (banded -> float32).
- [ ] Validate refiner improves clarity without muffling.
