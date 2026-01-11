# Closed-System Speech Canonicalization & Style Extension  
**Two-Phrase MVP → Multi-Style → Multi-Phrase**

This document specifies a **closed-system training and inference design** for speech enhancement / canonicalization using a finite set of phrases.  
Initial scope: **2 phrases (“hello”, “goodbye”)**, **1 style (“vanilla”)**, offline inference.  
Design explicitly supports later extension to **multiple styles** and **20–50 phrases** without architectural changes.

---

## Current Implementation (POC)

The current repo implements a banded reconstruction pipeline with:
- Inputs: word + phoneme features plus base bands (bands 1+2, downsampled).
- Base bands are stored per-word (avg or pair) and dequantized at inference.
- Target: 24k float32 waveform (1.0s at 24 kHz).
- Sources: TTS (macOS `say`) and mic recordings (filtered + normalized).
- Optional refiner: post-process banded output to improve fidelity.

Text-only postulate runs with word/phoneme inputs and no target stats.

---

## 1. Problem Framing (Closed System)

We define a finite input/output universe known at training time.

### Phrase Set
```

P = { hello, goodbye }

```

### Style Set (Phase 1)
```

S = { vanilla }

```

### Gold Targets
For each phrase `p ∈ P` and style `s ∈ S`, define **exactly one** canonical waveform:
```

y[p, s]

```

These are **authoritative outputs**.  
All valid inputs must map to these.

---

## 2. Inference Modes (All Supported in Training)

The system must support the following mappings:

### Mode A — Guided Enhancement
```

(phrase_id, style_id, baseline_wave) → gold_wave

```

### Mode B — Blind Enhancement
```

(baseline_wave) → gold_wave

```

### Mode C — Phrase-Only Generation (Optional, Later)
```

(phrase_id, style_id) → gold_wave

```

> Phase 1 focuses on Modes A and B.  
> Mode C can be implemented later as either:
> - a trivial lookup of `y[p,s]`, or  
> - a tiny phrase→wave generator.

---

## 3. Data Specification

### 3.1 Baseline Input Waves (Closed Enumeration)

For each phrase `p`, generate baseline waves via Web Speech API:

Vary **systematically**:
- voice ID
- speech rate (e.g., 0.8 / 1.0 / 1.2)
- pitch (e.g., 0.8 / 1.0 / 1.2)
- platform / OS (if available)

Let:
```

X[p] = { x[p,1], x[p,2], ..., x[p,N] }

```

This is your **entire allowed input domain**.

---

### 3.2 Canonical Preprocessing (Critical)

All waves (baseline and gold) must be normalized identically:

- Sample rate: `SR = 24_000 Hz` (example)
- Mono
- Loudness normalized (e.g., LUFS target)
- Silence trimmed using fixed policy
- **Time-normalized to fixed length per phrase**

Example:
```

len(hello)   = 24_000 samples (1.0 s)
len(goodbye) = 36_000 samples (1.5 s)

```

This removes alignment complexity and enforces determinism.

---

## 4. Model Architecture (Two-Model + Shared Decoder)

### 4.1 High-Level Structure

```

```
        ┌────────────┐
```

baseline →  │            │
wave         │  Encoder   │
│            │
└─────┬──────┘
│
┌───────▼────────┐
│ Shared Latent z │  ← distillation target
└───────┬────────┘
│
┌─────▼──────┐
│  Decoder D │
└─────┬──────┘
│
enhanced wave

```

### 4.2 Model Definitions

#### Model G — Guided Latent Predictor
Inputs:
- baseline wave `x`
- phrase ID `p`
- style ID `s`

Output:
- latent representation `z_G`

#### Model B — Blind Latent Predictor
Inputs:
- baseline wave `x`

Output:
- latent representation `z_B`

#### Decoder D — Shared
Inputs:
- baseline wave `x`
- latent `z`

Output:
- enhanced wave `ŷ`

---

## 5. Conditioning Design

### 5.1 Embeddings

- Phrase embedding: `E_p ∈ R^d`
- Style embedding:  `E_s ∈ R^d`
- Mode embedding (optional): `E_m ∈ R^d`

Concatenate:
```

E = [E_p ; E_s ; E_m]

```

### 5.2 Conditioning Mechanism

Use **FiLM modulation** in conv blocks:
```

h ← γ(E) ⊙ h + β(E)

```

This keeps ops simple (mul/add) and LiteRT-friendly.

---

## 6. Training Objectives

### 6.1 Core Supervised Loss (Both Models)

Against gold target `y[p,s]`:

- Multi-resolution STFT magnitude loss (**primary**)
- Optional waveform L1 (low weight)

```

L_gt = STFT(ŷ, y[p,s])

```

---

### 6.2 Latent Distillation Loss (Key Mechanism)

Transfer information from G → B:

```

L_distill = || z_B − stopgrad(z_G) ||²

```

This forces the blind model to infer the same enhancement plan as the guided model.

---

### 6.3 Total Losses

**Guided Model G**
```

L_G = L_gt(G)

```

**Blind Model B**
```

L_B = L_gt(B) + λ * L_distill

```

Where `λ` is gradually increased during training.

---

## 7. Training Schedule (Closed-System)

### Phase 1 — Train Guided Model
- Train G + D only
- Use full conditioning (phrase + wave)
- Objective: near-perfect reconstruction of gold targets

### Phase 2 — Introduce Blind Model
- Freeze or slow G
- Train B with:
  - gold loss
  - latent distillation from G

### Phase 3 — Conditioning Dropout (Optional)
Randomly drop phrase/style conditioning during training of G to improve robustness.

---

## 8. Phase 2 Extension: Style Tags

Extend:
```

S = { vanilla, happy, angry, frustrated, ... }

```

For each `(p, s)` define:
```

y[p, s]

```

No architectural change required:
- add style embeddings
- balance training batches across styles
- optionally add auxiliary style classifier head to prevent collapse

---

## 9. Inference Behavior Summary

| Mode | Inputs Available            | Path Used                  |
|-----:|----------------------------|----------------------------|
| A    | wave + phrase + style      | G → D                      |
| B    | wave only                  | B → D                      |
| C    | phrase + style only        | lookup OR small generator  |

---

## 10. Why This Works for Your Goal

- Fully **closed-system**: all valid inputs known
- Overfitting is intentional and safe
- Deterministic gold outputs
- Clean path to styles and more phrases
- Distillation lets models “scratch each other’s backs”
- Compatible with offline inference and later LiteRT deployment

---

## 11. Recommended Immediate Next Action

1. Produce **gold vanilla waves** for “hello” and “goodbye”
2. Generate baseline Web Speech variants exhaustively
3. Implement preprocessing + fixed-length normalization
4. Train Guided Model G + Decoder D until convergence
5. Add Blind Model B and latent distillation
