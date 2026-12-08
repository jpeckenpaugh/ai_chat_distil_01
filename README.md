[![Livive](docs/assets/livive-banner.png)](https://www.livive.net/)

# Closed-System Speech POC (`ai_chat_distil_01`)

Proof-of-concept for reconstructing canonical speech waveforms for a closed set of phrases using lightweight models and LiteRT-friendly ops.

## Quickstart

```bash
uv sync
uv run python main.py generate-assets
uv run python main.py train
uv run python main.py eval
uv run python main.py convert-tflite --parity
uv run python main.py dashboard --port 8080
```

## Documentation

- [Usage & CLI Reference](docs/USAGE.md)
- [Overview](OVERVIEW.md)
- [POC Notes](POC.md)
- [TODO](TODO.md)

## Testing

```bash
python3 -m unittest discover -s tests -v
```

-----

[![Mapped by AI-Atlas](https://getaiatlas.com/api/badge/jpeckenpaugh/ai_chat_distil_01)](https://getaiatlas.com/projects/jpeckenpaugh/ai_chat_distil_01)
