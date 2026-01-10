#!/usr/bin/env python3
import argparse
import base64
import json
import os

import numpy as np
import tensorflow as tf


def load_manifest(path):
    with open(path, "r", encoding="ascii") as handle:
        return json.load(handle)


def downsample_derived(derived, target_len):
    total = target_len * 2
    if derived.shape[0] < total:
        pad = total - derived.shape[0]
        derived = np.pad(derived, (0, pad), mode="constant")
    if derived.shape[0] > total:
        derived = derived[:total]
    paired = derived.reshape(target_len, 2)
    return paired.mean(axis=1)


def upsample_hint(hint, target_len, stride):
    up = np.repeat(hint, stride)
    if up.shape[0] < target_len:
        pad = target_len - up.shape[0]
        up = np.pad(up, (0, pad), mode="constant")
    if up.shape[0] > target_len:
        up = up[:target_len]
    return up


def build_phoneme_vocab(manifest):
    tokens = []
    for meta in manifest["phrases"].values():
        tokens.extend(meta.get("phonemes", []))

    unique = sorted(set(tokens))
    vocab = {"<pad>": 0, "<unk>": 1}
    for token in unique:
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_phonemes(tokens, vocab, max_len):
    ids = [vocab.get(token, vocab["<unk>"]) for token in tokens]
    if len(ids) < max_len:
        ids.extend([vocab["<pad>"]] * (max_len - len(ids)))
    return ids[:max_len]


def build_sample(meta, target_len, hint_stride, phoneme_vocab, word_vec):
    derived = np.load(meta["derived_int16_npy"]).astype(np.float32) / 32767.0

    hints = {}
    for name, path in meta["hints_int16_npy"].items():
        scale = meta["hints_scale"][name]
        hints[name] = np.load(path).astype(np.float32) * scale

    derived_ds = downsample_derived(derived, target_len)
    f1 = upsample_hint(hints["f1"], target_len, hint_stride)
    f2 = upsample_hint(hints["f2"], target_len, hint_stride)
    integ = upsample_hint(hints["integral"], target_len, hint_stride)
    features = np.stack([derived_ds, f1, f2, integ], axis=-1).astype(np.float32)

    phoneme_vec = np.zeros(len(phoneme_vocab), dtype=np.float32)
    for token in meta.get("phonemes", []):
        idx = phoneme_vocab.get(token, phoneme_vocab["<unk>"])
        phoneme_vec[idx] += 1.0

    word_block = np.tile(word_vec[None, :], (target_len, 1))
    phoneme_block = np.tile(phoneme_vec[None, :], (target_len, 1))
    features = np.concatenate([features, word_block, phoneme_block], axis=-1)

    return features


def b64_from_array(arr):
    return base64.b64encode(arr.tobytes()).decode("ascii")


def build_payload(manifest, hint_stride):
    target_len = int(round(manifest["sample_rate"] * manifest["target_seconds"]))
    phoneme_vocab = build_phoneme_vocab(manifest)
    word_to_id = {word: i for i, word in enumerate(manifest["phrases"].keys())}

    phrases = {}
    for phrase, meta in manifest["phrases"].items():
        word_vec = np.zeros(len(word_to_id), dtype=np.float32)
        word_vec[word_to_id[phrase]] = 1.0
        features = build_sample(
            meta, target_len, hint_stride, phoneme_vocab, word_vec
        )
        word_vec = np.zeros(len(word_to_id), dtype=np.float32)
        word_vec[word_to_id[phrase]] = 1.0
        phrases[phrase] = {
            "featuresB64": b64_from_array(features.reshape(-1)),
        }

    return {
        "sampleRate": manifest["sample_rate"],
        "targetLen": target_len,
        "featureDim": 4 + len(word_to_id) + len(phoneme_vocab),
        "phrases": phrases,
    }


def infer_input_info(tflite_path):
    if not tflite_path or not os.path.exists(tflite_path):
        return None, None
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    details = interpreter.get_input_details()
    order = []
    names = []
    for detail in details:
        name = detail.get("name", "")
        names.append(name)
        shape = detail.get("shape", [])
        if "features" in name:
            order.append("features")
        else:
            order.append("features")
    if len(order) != len(details) or len(names) != len(details):
        return None, None
    return order, names


def main():
    parser = argparse.ArgumentParser(description="Build a standalone TFLite demo HTML.")
    parser.add_argument("--manifest", default="data/manifest.json")
    parser.add_argument("--output", default="html/tflite_demo.html")
    parser.add_argument("--hint-stride", type=int, default=4)
    parser.add_argument("--tflite-model", default="artifacts/reconstruct/model.tflite")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    payload = build_payload(manifest, args.hint_stride)
    order, names = infer_input_info(args.tflite_model)
    payload["inputOrder"] = order
    payload["inputNames"] = names
    payload_json = json.dumps(payload)

    build_id = f"{os.path.basename(args.output)}:{int(os.path.getmtime(args.output)) if os.path.exists(args.output) else 'new'}"

    html = f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <meta http-equiv="Cache-Control" content="no-store" />
    <meta http-equiv="Pragma" content="no-cache" />
    <meta http-equiv="Expires" content="0" />
    <title>TFLite Speech Reconstruct Demo</title>
    <style>
      :root {{
        --bg: #f3f0e8;
        --panel: #fffaf0;
        --ink: #1f1c16;
        --muted: #5c564d;
        --accent: #8b4c2f;
      }}
      * {{ box-sizing: border-box; }}
      body {{
        margin: 0;
        min-height: 100vh;
        font-family: "IBM Plex Serif", "Georgia", serif;
        color: var(--ink);
        background: radial-gradient(circle at top, #f7f1e6, var(--bg));
      }}
      main {{
        max-width: 880px;
        margin: 0 auto;
        padding: 40px 24px 60px;
      }}
      h1 {{
        margin: 0 0 12px;
        font-size: clamp(2rem, 2.5vw + 1.2rem, 3rem);
      }}
      p {{
        margin: 0 0 24px;
        color: var(--muted);
      }}
      .panel {{
        background: var(--panel);
        border-radius: 18px;
        padding: 24px;
        box-shadow: 0 16px 30px rgba(0, 0, 0, 0.12);
        display: grid;
        gap: 16px;
      }}
      .row {{
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        align-items: center;
      }}
      button {{
        border: none;
        border-radius: 999px;
        padding: 12px 18px;
        font-size: 1rem;
        background: var(--accent);
        color: #fff;
        cursor: pointer;
      }}
      input[type="file"] {{
        padding: 8px;
      }}
      .status {{
        min-height: 1.2em;
        color: var(--muted);
      }}
      code {{
        background: #f2e6d5;
        padding: 2px 6px;
        border-radius: 6px;
      }}
    </style>
    <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs/dist/tf.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite/dist/tf-tflite.min.js"></script>
  </head>
  <body>
    <main>
      <h1>TFLite Speech Reconstruct Demo</h1>
      <p>
        Load <code>model.tflite</code>, then play the reconstructed wave for
        "hello" or "goodbye".
      </p>
      <section class="panel">
        <div class="row">
          <select id="modelSelect">
            <option value="">Select a detected model</option>
          </select>
          <input type="file" id="modelFile" accept=".tflite" />
          <button id="loadBtn">Load model</button>
        </div>
        <div class="row">
          <button data-phrase="hello">Play "hello"</button>
          <button data-phrase="goodbye">Play "goodbye"</button>
        </div>
        <div class="status" id="status">Model not loaded.</div>
        <div class="status" id="buildId"></div>
      </section>
    </main>

    <script>
      const payload = {payload_json};
      const statusEl = document.getElementById("status");
      const buildIdEl = document.getElementById("buildId");
      const modelSelect = document.getElementById("modelSelect");
      const modelFile = document.getElementById("modelFile");
      const loadBtn = document.getElementById("loadBtn");
      const buttons = document.querySelectorAll("button[data-phrase]");
      let model = null;
      const buildId = "{build_id}";
      buildIdEl.textContent = `Build: ${{buildId}}`;
      console.log("[tflite_demo] build", buildId);

      function setStatus(message) {{
        statusEl.textContent = message;
      }}

      function decodeBase64Float32(b64) {{
        const binary = atob(b64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {{
          bytes[i] = binary.charCodeAt(i);
        }}
        return new Float32Array(bytes.buffer);
      }}

      function decodeBase64Float32(b64) {{
        const binary = atob(b64);
        const bytes = new Uint8Array(binary.length);
        for (let i = 0; i < binary.length; i++) {{
          bytes[i] = binary.charCodeAt(i);
        }}
        return new Float32Array(bytes.buffer);
      }}

      async function loadModel() {{
        let buffer = null;
        if (modelSelect.value) {{
          const response = await fetch(modelSelect.value);
          if (!response.ok) {{
            setStatus("Failed to fetch selected model.");
            return;
          }}
          buffer = await response.arrayBuffer();
        }} else if (modelFile.files.length) {{
          buffer = await modelFile.files[0].arrayBuffer();
        }} else {{
          setStatus("Select or upload a .tflite model first.");
          return;
        }}
        model = await tflite.loadTFLiteModel(buffer);
        setStatus("Model loaded.");
      }}

      async function detectModels() {{
        const candidates = [
          "../artifacts/reconstruct/",
          "/artifacts/reconstruct/"
        ];
        for (const path of candidates) {{
          try {{
            const response = await fetch(path);
            if (!response.ok) continue;
            const text = await response.text();
            const matches = Array.from(text.matchAll(/href="([^"]+\\.tflite)"/g));
            if (matches.length === 0) continue;
            matches.forEach((match) => {{
              const href = match[1];
              const option = document.createElement("option");
              option.value = path + href;
              option.textContent = href;
              modelSelect.appendChild(option);
            }});
            setStatus("Detected models from server listing.");
            return;
          }} catch (err) {{
            console.warn("model detection failed", err);
          }}
        }}
        setStatus("No server models detected. Upload a .tflite file.");
      }}

      async function runPhrase(phrase) {{
        if (!model) {{
          setStatus("Load the model first.");
          return;
        }}
        const data = payload.phrases[phrase];
        if (!data) {{
          setStatus(`Unknown phrase: ${{phrase}}`);
          return;
        }}

        const features = decodeBase64Float32(data.featuresB64);
        const featuresTensor = tf.tensor(
          features,
          [1, payload.targetLen, payload.featureDim]
        );

        let output = null;
        const order = payload.inputOrder || ["features", "word", "phonemes"];
        const nameMap = {{
          features: featuresTensor,
        }};
        console.log("[tflite_demo] input order", order);
        console.log("[tflite_demo] input names", payload.inputNames);
        console.log("[tflite_demo] shapes", {{
          features: featuresTensor.shape,
        }});

        if (payload.inputNames && payload.inputNames.length === order.length) {{
          const inputMap = {{}};
          order.forEach((key, index) => {{
            const name = payload.inputNames[index];
            inputMap[name] = nameMap[key];
          }});
          output = model.predict(inputMap);
        }} else {{
          output = model.predict(featuresTensor);
        }}
        const outputData = await output.data();

        featuresTensor.dispose();
        output.dispose();

        playWave(outputData);
      }}

      function playWave(samples) {{
        const context = new (window.AudioContext || window.webkitAudioContext)();
        const buffer = context.createBuffer(1, samples.length, payload.sampleRate);
        const channel = buffer.getChannelData(0);
        let max = 0;
        for (let i = 0; i < samples.length; i++) {{
          const v = samples[i];
          channel[i] = v;
          if (Math.abs(v) > max) max = Math.abs(v);
        }}
        if (max > 1.0) {{
          for (let i = 0; i < channel.length; i++) {{
            channel[i] /= max;
          }}
        }}
        const source = context.createBufferSource();
        source.buffer = buffer;
        source.connect(context.destination);
        source.start();
      }}

      loadBtn.addEventListener("click", () => {{
        loadModel().catch((err) => {{
          console.error(err);
          setStatus("Failed to load model.");
        }});
      }});

      buttons.forEach((button) => {{
        button.addEventListener("click", () => {{
          runPhrase(button.dataset.phrase).catch((err) => {{
            console.error(err);
            setStatus("Inference failed.");
          }});
        }});
      }});

      detectModels();
    </script>
  </body>
</html>
"""

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="ascii") as handle:
        handle.write(html)

    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
