# TODO - Closed-System Speech Canonicalization

This task list follows the phases in `OVERVIEW.md` and focuses on:
- Building the closed training data set (TTS + mic)
- Training a lightweight reconstruction model with text-only fallback
- Implementing a LiteRT-friendly inference path using standard TensorFlow ops

---

## Phase 0 - Project setup and data contracts

- [x] Define canonical phrase and style inventories in a config file (start with 2 phrases, 1 style).
- [x] Define fixed sample rate, silence trim policy, and fixed length per phrase.
- [x] Add data schema docs for baseline inputs and gold targets (naming and folder layout).
- [x] Create a reproducible preprocessing script that enforces all normalization rules.
- [x] Add a simple data manifest generator (one row per wave with phrase IDs).

---

## Phase 1 - Gold target creation

- [x] Record or synthesize authoritative gold waveforms for each phrase.
- [x] Normalize gold waves with the same preprocessing pipeline as baseline inputs.
- [x] Validate duration and sample count for each phrase; fail on mismatch.
- [ ] Add checksum validation so gold targets stay immutable.
- [x] Allow mic-recorded targets to replace TTS.

---

## Phase 2 - Baseline data generation (closed enumeration)

- [ ] Enumerate Web Speech API settings (voice, rate, pitch, platform).
- [x] Generate baseline waves for each phrase using macOS `say`.
- [x] Normalize all baseline waves with the shared preprocessing pipeline.
- [ ] Validate that each baseline wave has a matching gold target.
- [ ] Freeze the baseline set to guarantee the closed input universe.

---

## Phase 3 - Reconstruction model

- [x] Implement a compact Conv1D reconstruction model.
- [x] Ensure all ops are LiteRT compatible (conv/relu/add/tanh).
- [x] Train on base bands + word/phoneme features.
- [x] Add masking for base bands to support text-only postulate.
- [x] Export SavedModel + .keras + .tflite.

---

## Phase 4 - Text-only robustness

- [ ] Evaluate text-only postulate quality for unseen words.
- [ ] Tune masking probabilities for best tradeoff.

---

## Phase 5 - Phoneme inventory assets

- [x] Add a phoneme inventory generator (adds `ph_*` words).
- [ ] Tune phoneme TTS mapping to reduce letter-name pronunciation.
- [x] Add progress feedback for phoneme population.

---

## Phase 6 - Refiner model

- [x] Add refiner training plumbing (banded -> float32).
- [ ] Add refiner eval metrics (MAE/MSE/corr on target).
- [ ] Compare refined vs raw audio in Validate.

---

## Phase 7 - TFLite (LiteRT 2.0) conversion path

- [ ] Define a single inference entrypoint per mode (guided and blind).
- [ ] Ensure model inputs are fixed-shape or use supported dynamic shapes.
- [ ] Use `venv/bin/python` and `venv/bin/pip` for TensorFlow/LiteRT tooling.
- [ ] Constrain the model to the widest available standard op set for web/mobile (built-in TFLite ops, no custom ops).
- [x] Convert SavedModels to TFLite using `tf.lite.TFLiteConverter`.
- [x] Validate TFLite outputs match SavedModel outputs within tolerance.
- [ ] Document the runtime contract (input waveform format, phrase/style IDs).
- [ ] Verify web deployment path for LiteRT 2.0 (model load, inference, and ops coverage).

---

## Phase 8 - Offline inference packaging

- [ ] Package a minimal inference runner (Python or C++) for guided and blind modes.
- [ ] Add deterministic preprocessing for inference (same as training).
- [ ] Add a small golden test set to verify output identity.
- [ ] Add a performance checklist (latency, memory, model size).

---

## Phase 9 - Extension readiness (styles and phrases)

- [ ] Extend phrase and style inventories in config.
- [ ] Add new gold targets for each (phrase, style).
- [ ] Regenerate baseline enumerations for new phrases.
- [ ] Retrain Model G + D, then Model B with distillation.
- [ ] Repeat TFLite conversion and parity validation.
