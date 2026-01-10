# TODO - Closed-System Speech Canonicalization

This task list follows the phases in `OVERVIEW.md` and focuses on:
- Building the closed training data set
- Training guided + blind models with distillation
- Implementing a TFLite (LiteRT) friendly inference path using standard, available TensorFlow ops

---

## Phase 0 - Project setup and data contracts

- [ ] Define canonical phrase and style inventories in a config file (start with 2 phrases, 1 style).
- [ ] Define fixed sample rate, loudness target, silence trim policy, and fixed length per phrase.
- [ ] Add data schema docs for baseline inputs and gold targets (naming and folder layout).
- [ ] Create a reproducible preprocessing script that enforces all normalization rules.
- [ ] Add a simple data manifest generator (one row per wave with phrase/style IDs).

---

## Phase 1 - Gold target creation

- [ ] Record or synthesize authoritative gold waveforms for each (phrase, style).
- [ ] Normalize gold waves with the same preprocessing pipeline as baseline inputs.
- [ ] Validate duration and sample count for each phrase; fail on mismatch.
- [ ] Add checksum validation so gold targets stay immutable.

---

## Phase 2 - Baseline data generation (closed enumeration)

- [ ] Enumerate Web Speech API settings (voice, rate, pitch, platform).
- [ ] Generate baseline waves for each phrase using the full enumeration.
- [ ] Normalize all baseline waves with the shared preprocessing pipeline.
- [ ] Validate that each baseline wave has a matching (phrase, style) gold target.
- [ ] Freeze the baseline set to guarantee the closed input universe.

---

## Phase 3 - Model G (guided) and shared decoder D

- [ ] Implement encoder + decoder architecture with FiLM conditioning.
- [ ] Ensure all ops are TFLite compatible (avoid unsupported layers).
- [ ] Keep the model capacity focused on the closed input/output domain (no open-vocab components).
- [ ] Train Model G + Decoder D to convergence against gold targets.
- [ ] Track multi-resolution STFT loss and waveform L1 (if used).
- [ ] Export a SavedModel for Model G + Decoder D.

---

## Phase 4 - Model B (blind) with distillation

- [ ] Add blind encoder that predicts latent z without phrase/style input.
- [ ] Add latent distillation loss against guided latent z.
- [ ] Train Model B while freezing or slowing Model G (as per schedule).
- [ ] Validate parity between guided and blind outputs on the closed set.
- [ ] Export a SavedModel for Model B + Decoder D.

---

## Phase 5 - TFLite (LiteRT 2.0) conversion path

- [ ] Define a single inference entrypoint per mode (guided and blind).
- [ ] Ensure model inputs are fixed-shape or use supported dynamic shapes.
- [ ] Use `venv/bin/python` and `venv/bin/pip` for TensorFlow/LiteRT tooling.
- [ ] Constrain the model to the widest available standard op set for web/mobile (built-in TFLite ops, no custom ops).
- [ ] Convert SavedModels to TFLite using `tf.lite.TFLiteConverter` (LiteRT 2.0).
- [ ] Validate TFLite outputs match SavedModel outputs within tolerance.
- [ ] Document the runtime contract (input waveform format, phrase/style IDs).
- [ ] Verify web deployment path for LiteRT 2.0 (model load, inference, and ops coverage).

---

## Phase 6 - Offline inference packaging

- [ ] Package a minimal inference runner (Python or C++) for guided and blind modes.
- [ ] Add deterministic preprocessing for inference (same as training).
- [ ] Add a small golden test set to verify output identity.
- [ ] Add a performance checklist (latency, memory, model size).

---

## Phase 7 - Extension readiness (styles and phrases)

- [ ] Extend phrase and style inventories in config.
- [ ] Add new gold targets for each (phrase, style).
- [ ] Regenerate baseline enumerations for new phrases.
- [ ] Retrain Model G + D, then Model B with distillation.
- [ ] Repeat TFLite conversion and parity validation.
