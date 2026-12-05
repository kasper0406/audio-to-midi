# Audio-to-Midi

**Audio-to-Midi** is a **2.95M-parameter** polyphonic piano transcription model in [JAX](https://github.com/jax-ml/jax) & [Equinox](https://github.com/patrick-kidger/equinox), paired with a unified Rust data-loading and MIDI-decoding engine (`rust-plugins`). It achieves **98.72% Note Onset F1 / 94.17% Onset+Offset F1 / 93.42% Onset+Offset+Velocity F1 / 96.01% Frame F1** on **MAESTRO v3.0.0** `test`, hits **98.35% Onset / 93.09% Onset+Offset** zero-shot across 14 unseen acoustic/pop Logic pianos, holds **98.13% Onset / 91.51% Onset+Offset** through unseen real rooms and 64 kbps iPhone Voice Memos, emits **0.00 ghost notes/min** across 7.3 hours of non-piano noise, and exports directly to FP16 Core ML for Apple Neural Engine (ANE) in the [Piano Transcriber iOS app](https://github.com/kasper0406/PianoTranscriberApp).

> **Scope:** Trained for solo piano (including room/phone noise distractors and real-room iPhone capture); not intended for other instruments.

---

## Benchmarks (`v0.4.0`, 2.95M params)

Evaluated with standard sustain-extended references (`CC64 >= 64`), `mir_eval` defaults, unified Rust decoder (`0.40/0.35/0.20`, `gap=3`, `pedal_extend=0.60`, `offset_confirm=0.40/3`), and auto-loaded EMA weights.

### MAESTRO v3.0.0 `test` (`N = 177`)

| Model | Params | Note Onset F1 | Onset+Offset F1 | Onset+Offset+Vel F1 | Frame F1 |
|---|---:|---:|---:|---:|---:|
| Kong et al. High-Res (2021) | ~20M | 96.72% | 82.47% | 80.92% | 89.62% |
| hFT-Transformer (Toyama et al., 2023) | ~5.5M | 97.44% | 90.53% | 89.48% | 93.24% |
| Transkun semi-CRF (Yan & Duan, 2024) | ~20M | ~97.7% | ~92.0% | ~90.8% | ~94.0% |
| Audio-to-Midi `v0.3.0` (mono) | 2.95M | 98.45% | 93.31% | 92.40% | 95.49% |
| **Audio-to-Midi `v0.4.0` (ours)** | **2.95M** | **98.72%** | **94.17%** | **93.42%** | **96.01%** |

- **MAESTRO v3.0.0 `validation` (`N = 137`):** `98.59%` Onset · `94.01%` Onset+Offset · `93.32%` Onset+Offset+Vel · `96.16%` Frame.

### Real-World Robustness (Unseen Pianos, Rooms, iPhone Mic & Noise)

| Benchmark | Onset F1 | OO F1 | OOV F1 | Frame F1 | Notes |
|---|---:|---:|---:|---:|---|
| **iPhone Mic — Unseen MIT Rooms** (`test`, `N=20`, 40 rooms, mono) | **98.13%** | **91.51%** | **90.20%** | **94.67%** | Real 64 kbps AAC Voice Memo (`music_stand`: `98.07 / 91.32%`; `living_room`: `98.15 / 91.64%`) |
| **Phone Noise @ 10 dB SNR** (`test`, `N=20`, unseen distractors) | **97.98%** | **91.20%** | **89.93%** | **94.42%** | `speech @ 10 dB`: `97.56%` ON / `89.62%` OO |
| **Pure-Distractor Ghost Notes** (974 clips, 7.3 h, 0 piano) | — | — | — | — | **`0.00` ghost notes/min** (`0` false notes across 6.5 h speech + 40 m hum/clicks/metronome) |
| **Zero-Shot Logic Pro OOD** (`N=95`, 0% Logic in training) | **97.80%** | **89.82%** | **61.97%** | **95.69%** | Across 14 acoustic/pop pianos: **`98.35%` ON / `93.09%` OO** (2 non-acoustic outliers pull mean) |

---

## Architecture (`2,951,887` params)

Operates on `5.0 s` stereo windows at `16 kHz` (`(2, 80000)`, duplicating `[M, M]` for mono inputs; `50 Hz` / `20 ms` frame rate, `hop_length=320`) on a 2D `(T=250, F=88, C=128)` time × pitch grid:

```mermaid
flowchart LR
    A["Stereo Audio<br/>(2, 80000) @ 16 kHz"] --> B["Phase-Intact Stereo Stem<br/>Frozen Conv1d STFT (2048 + 512) per L/R<br/>4-ch log1p Mel + 2D CNN (32→48→64)"]
    B --> C["6× Dual-Axis v2 Layer<br/>Freq Attn (88 keys + RelBias)<br/>↔ Time Attn (250 frames + RoPE)<br/>+ Depth-Wise AttnRes"]
    C --> D["Conditioned 5-Head Decoder<br/>Onset · Offset · Frame<br/>Velocity · Sustain Pedal"]
    D --> E["Unified Rust Decoder (C ABI v4)<br/>Offset Hysteresis + Pedal Extend<br/>PyO3 (Python) / Swift (iOS) → MIDI"]
```

- **Phase-intact ANE-ready frontend (`stems.py`):** Dual-resolution frozen strided `Conv1d` STFT (`n_fft=2048` + `n_fft=512`) run independently on `L` and `R` (`[|STFT(L)|, |STFT(R)|]`, eliminating waveform fold-down phase cancellation while preserving stereo spatial cues and staying compatible with mono `[M, M]` capture).
- **Dual-Axis v2 (`model.py`):** 6 layers (`dim=128`, `4` heads) alternating frequency attention with learnable relative semitone-interval bias (`freq_rel_bias`) and RoPE time attention, connected across depth with Attention Residuals (`AttnRes`).
- **Conditioned heads & Rust decoder (`rust-plugins/`):** `frame` and `offset` condition on `stop_gradient(onset, pedal)`; one Rust implementation (C ABI v4, `f64` timestamps, O(T) offset-confirmation hysteresis) powers both Python (`modelutil`) and iOS Swift with bit-exact parity.

---

## Training Recipe

Trained for `100,000` steps (`batch=64 × 5 s`, `14.45 h` on a single RTX 5090, 0 NaNs/skips):

- **Data (50 / 50 multi-engine blend):** 50% stereo [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) (`train`) + 50% commercial-safe multi-engine renders (112 h across 12 voices: 40% [kasper0406/piano-emulator](https://github.com/kasper0406/piano-emulator) v2 7 presets, 25% `sfizz` Salamander Grand V3 16-layer, 15% `sfizz` VCSL Knight Upright & Kawai Grand, 20% `fluidsynth` FluidR3 & MuseScore General) with 25% stratified offline studio FX chains (including compression/AGC and sustain-damping variation).
- **Live stereo, phone & noise augmentation (`rust-plugins`):** 50% `L/R` channel swap + 25% random mono-duplicate `[M, M]` + 20% live `phone_mic` simulation (peak-aligned MIT IR Survey `train/` rooms via `--rir-dir`, MEMS EQ, causal AGC/saturation, mic noise floor) + 20% live non-piano distractors + 5% pure-distractor negatives.
- **Optimization & losses:** Layer-aware **Muon** (`3e-3` on 2D hidden matrices) + **AdamW** (`1e-4` on Conv/1D/norm/heads), `2k`-step warmup + cosine decay to `5%`, FP32 EMA (`0.999`), active-frame mid-note offset suppression (`active_offset_neg_weight=2.0`), and boosted sustain-pedal supervision (`pedal_weight=2.5`, `pedal_edge_weight=2.5`).

---

## Pre-trained Model

Download `Audio2Midi_JaxCheckpoint_v0.4.0.tgz` (~22 MB) from [GitHub Releases](https://github.com/kasper0406/audio-to-midi/releases) and unpack it in the repo root (creates `audio_to_midi_checkpoints/`):

```bash
tar -xzf Audio2Midi_JaxCheckpoint_v0.4.0.tgz
```

All CLIs (`infer.py`, `evaluate.py`, `export.py`, `audio_to_midi.py`) automatically load `ema_params` when present. For iOS integration, see [ModelManager.swift](https://github.com/kasper0406/PianoTranscriberApp/blob/main/PianoTranscriber/ModelManager.swift).

---

## Setup

```bash
# 1. Install JAX (CPU or CUDA), then Python dependencies
pip install -r requirements.txt

# 2. Build the Rust plugin (requires Rust + maturin) and ensure ffmpeg is on PATH
pip install maturin
cd rust-plugins && maturin develop --release
```

---

## Usage

### Inference

```bash
python infer.py input.wav --midi output.mid --checkpoint ./audio_to_midi_checkpoints
# or interactive CLI with matplotlib visualization:
python audio_to_midi.py input.wav output.mid
```

*(MIDI export writes clean sustain-extended sounding durations without redundant `CC64` by default; pass `--emit-pedal-cc` to also include `CC64` events.)*

![Audio-to-Midi v0.4.0 factored transcription visualization](screenshots/output_distribution.png)

*`v0.4.0` (2.95M Stereo Dual-Axis v2 EMA) on a 9.4 s MAESTRO v3.0.0 validation excerpt (Beethoven, Op. 90, I): input spectrogram, predicted frame and onset heads, Rust-decoded piano roll colored by velocity, and sustain pedal probability.*

### Evaluation

```bash
# MAESTRO v3.0.0 test split (mir_eval, sustain-extended by default)
python evaluate.py /path/to/maestro-v3.0.0 \
  --dataset-format maestro --split test --decoder rust --include-velocity

# Held-out real-room iPhone-mic benchmark (MIT IR Survey val/test rooms)
python scripts/prepare_rir_corpus.py --source mit --output-dir /path/to/rir_corpus
python scripts/eval_phone_mic.py \
  --maestro-dir /path/to/maestro-v3.0.0 --rir-dir /path/to/rir_corpus \
  --split test --decoder rust --include-velocity
```

### Training

```bash
python train.py \
  --maestro-dir /path/to/maestro-v3.0.0 \
  --dataset-dir /path/to/multi_engine_pool \
  --distractor-dir /path/to/distractor_corpus \
  --rir-dir /path/to/rir_corpus \
  --stem dft-multires --backbone dual-axis \
  --dual-axis-dim 128 --dual-axis-heads 4 --dual-axis-layers 6 \
  --optimizer muon --num-steps 100000
```

### Core ML Export (iOS / Apple Neural Engine)

`export.py` exports directly from JAX → StableHLO → `stablehlo-coreml` → [coremltools](https://github.com/apple/coremltools) (`mlProgram`, `(1, 2, 80000)` stereo input, FP16 compute with FP32 STFT stem, einsum attention, rotate-half RoPE, and FP16-safe `AttnRes`):

```bash
python export.py \
  --checkpoint ./audio_to_midi_checkpoints \
  --output Audio2Midi.mlpackage \
  --no-plot
```
