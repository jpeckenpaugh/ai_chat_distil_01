# POC - Training Inputs and Reconstruction Focus

This POC defines the minimal input set for the training pipeline and
the initial learning objective: reconstruct the target float32 waveform.

## Inputs per sample

1. Word (e.g., "hello")
2. Phonemes (sequence)
3. Target waveform (float32 array, 24,000 samples)
4. Derived waveform (int16 array, 48,000 samples; 2x length)
5. Encoding hints (e.g., f'(x), f''(x), integral, or other derivatives)
   - Example: f'(x) packed as int16 length 6,000 with a defined mapping
     (stride/window size and offset) for alignment to 24,000 samples.
6. Source metadata (tts vs mic) and normalization stats (peak, RMS)

## Training focus (Phase 1)

- Task: reconstruct the float32 target waveform from the other inputs.
- Output: 24,000 float32 samples aligned to the target.

## Training focus (Phase 2)

- Randomly mask inputs (derived/hints) to force robustness.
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
- [x] Generate derived int16 waveforms (48,000 samples).
- [x] Compute phoneme sequences for each phrase.
- [x] Compute hint arrays and mapping metadata.
- [x] Package assets into a consistent folder layout and manifest.
- [x] Allow mic-recorded replacements for targets (same pipeline).

### Phase 2 - Model and training pipeline

- [x] Implement input pipeline for word, phonemes, derived int16, and hints.
- [x] Build a lightweight model to reconstruct float32 targets.
- [x] Define reconstruction metrics (MAE/MSE/corr).
- [x] Train on full inputs until reconstruction targets are met.
- [x] Train with masking for derived/hints to support text-only postulate.

Run (Phase 2 draft):
```
venv/bin/pip install -r requirements.txt
venv/bin/python scripts/train_reconstruct.py --manifest data/manifest.json
```

### Phase 3 - Input ablation and robustness

- [x] Hide hint inputs and retrain for recovery.
- [x] Hide derived int16 inputs and retrain for recovery.
- [ ] Evaluate text-only postulate quality for unseen words.
