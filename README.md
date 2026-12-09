<p align="center">
  <a href="https://www.livive.net/">
    <img src="docs/assets/livive-banner.png" alt="Livive — interactive portfolio of games, AI/ML, vision, language, and dev tools" width="100%">
  </a>
</p>

# ai_chat_distil_01

A closed-system speech reconstruction POC: train a lightweight Conv1D model to
rebuild canonical 24 kHz waveforms for a fixed phrase set, then export a
LiteRT-friendly inference path with base bands, derivative hints, text-only
fallback, and an optional refiner.

[![CI](https://github.com/jpeckenpaugh/ai_chat_distil_01/actions/workflows/ci.yml/badge.svg)](https://github.com/jpeckenpaugh/ai_chat_distil_01/actions/workflows/ci.yml)

**▶ [Explore the project page](https://www.livive.net/p/ai_chat_distil_01/)** —
design notes, status, and the Livive write-up. The dashboard and LiteRT demo
run locally; see [Quick start](#quick-start).

## What it is

- **Closed-set canonicalization.** The design treats the input universe as known
  at training time, so every valid input maps to one authoritative waveform for
  each phrase.
- **Banded reconstruction.** Word and phoneme features plus base bands (1+2)
  are dequantized and decoded into a 24,000-sample, 24 kHz float32 target.
- **LiteRT-friendly by design.** A compact Keras Conv1D stack using
  conv/relu/add/tanh ops, with SavedModel, `.keras`, and `.tflite` exports plus
  an optional output-parity check.
- **Ablation-friendly text-only path.** Mask derived arrays and hints during
  training; validation modes drop base bands, hints, or word/phoneme inputs to
  compare reconstruction against text-only postulates.
- **End-to-end local tooling.** TTS and mic asset generation, training,
  validation/playback, refiner plumbing, a dashboard API, and browser demo
  pages backed by a vendored LiteRT.js runtime.

## Quick start

```sh
uv sync
uv run python main.py generate-assets   # macOS `say`; writes data/
uv run python main.py train
uv run python main.py eval
uv run python main.py convert-tflite --parity
uv run python main.py dashboard --port 8080
```

The dashboard opens at <http://127.0.0.1:8080/> and covers word/phoneme
assets, mic recording, training, validation, postulates, and the refiner.
Static demo pages can be served with `uv run python main.py serve --port 8080`.

Run the test suite with the same command CI uses:

```sh
uv run --no-sync python -m unittest discover -s tests -v
```

## Documentation

| Doc | Contents |
| --- | --- |
| [Usage & CLI reference](docs/USAGE.md) | install, asset generation, training, TFLite conversion, dashboard, validation, data layout |
| [System overview](OVERVIEW.md) | closed-system framing, inference modes, architecture, losses, training phases, style extension |
| [POC notes](POC.md) | input and target contracts, derived bands/hints, phase checklist |
| [TODO](TODO.md) | open work across data, text-only robustness, refiner, LiteRT, and packaging |
| [Config](config/default.json) | sample rate, target duration, training defaults, mic filter settings |

## Project layout

```
main.py       CLI entrypoint (generate, train, eval, convert, serve, build, dashboard, validate)
scripts/      asset generation, training, TFLite conversion, validation, refiner, dashboard API
config/       default sample-rate, duration, training, and mic-filter settings
html/         local dashboard, speech probe, TFLite demo, vendored LiteRT.js runtime
docker/       Dockerfile and Compose service for the dashboard
docs/         usage reference and Livive banner asset
tests/        CLI and configuration smoke tests
```

## License

No `LICENSE` file is currently included in this repository. Contact the
repository owner before reusing the code or assets.

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/ai_chat_distil_01)](https://getaiatlas.com/projects/jpeckenpaugh/ai_chat_distil_01)
