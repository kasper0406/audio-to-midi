# Audio-to-Midi

**Audio-to-Midi** is a **3.71M-parameter** polyphonic piano transcription model in [JAX](https://github.com/jax-ml/jax) & [Equinox](https://github.com/patrick-kidger/equinox), paired with a unified Rust data-loading and MIDI-decoding engine (`rust-plugins`). It achieves **98.78% Note Onset F1 / 94.40% Onset+Offset F1 / 93.64% Onset+Offset+Velocity F1 / 96.11% Frame F1** (and **95.10% macro / 97.22% micro** sustain-pedal Frame F1) on **MAESTRO v3.0.0** `test`, hits **98.61% Onset / 93.60% Onset+Offset** zero-shot across 14 unseen acoustic/pop Logic pianos, holds **98.23% Onset / 91.79% Onset+Offset** under simulated iPhone-mic capture with measured unseen room impulse responses and 64 kbps AAC round-trip, handles far-field reverberant public spaces, predicts playable **finger-release (raw key-up)** durations via an auxiliary 7-head decoder (`infer.py` / `audio_to_midi.py --finger-release`), and exports cleanly to **7.07 MiB FP16** weights (`7` outputs) via StableHLO → Core ML for Apple Neural Engine (ANE) in the [Piano Transcriber iOS app](https://github.com/kasper0406/PianoTranscriberApp).

> **Scope:** Trained for solo piano (including room/phone noise distractors, real-room iPhone capture, and far-field reverberant spaces); not intended for other instruments.

---

## Benchmarks (`v0.5.0`, 3.71M params)

Evaluated with standard sustain-extended references (`CC64 >= 64`), `mir_eval` defaults, unified Rust decoder (`0.40/0.35/0.20`, `gap=3`, `pedal_extend=0.60`, `offset_confirm=0.40/3`), and auto-loaded EMA weights.

### MAESTRO v3.0.0 `test` (`N = 177`)

| Model | Params | Note Onset F1 | Onset+Offset F1 | Onset+Offset+Vel F1 | Frame F1 |
|---|---:|---:|---:|---:|---:|
| Kong et al. High-Res (2021) | ~20M | 96.72% | 82.47% | 80.92% | 89.62% |
| hFT-Transformer (Toyama et al., 2023) | ~5.5M | 97.44% | 90.53% | 89.48% | 93.24% |
| Transkun semi-CRF (Yan & Duan, 2024) | ~20M | ~97.7% | ~92.0% | ~90.8% | ~94.0% |
| **Audio-to-Midi `v0.5.0` (ours)** | **3.71M** | **98.78%** | **94.40%** | **93.64%** | **96.11%** |

- **Sustain Pedal Frame F1 (`test`, `N = 177`):** **`95.10%` macro / `97.22%` micro**.
- **MAESTRO v3.0.0 `validation` (`N = 137`):** `98.65%` Onset · `94.26%` Onset+Offset · `93.53%` Onset+Offset+Vel · `96.29%` Frame (`96.23%` macro / `97.56%` micro pedal Frame F1).

### Real-World Robustness & Playable Finger-Release

| Benchmark | Onset F1 | OO F1 | OOV F1 | Frame F1 | Notes |
|---|---:|---:|---:|---:|---|
| **iPhone Mic Sim — Unseen MIT Rooms** (`test`, `N=20`, 40-RIR test pool, mono) | **98.23%** | **91.79%** | **90.38%** | **94.71%** | Measured MIT RIRs + simulated MEMS mic + 64 kbps AAC round-trip (`music_stand`: `98.29 / 92.01%`; `living_room`: `98.25 / 91.82%`) |
| **Phone Noise @ 10 dB SNR** (`test`, `N=20`, unseen distractors) | **98.26%** | **91.79%** | **90.56%** | **94.73%** | `speech @ 10 dB`: `97.86%` ON / `90.73%` OO |
| **Far-Field Reverb & Terminal Noise** (`val10`, 4-tier mean) | **66.81%** | **47.25%** | **40.84%** | **71.51%** | `large_hall_clean`: `89.1 / 66.6%`, `5 dB`: `76.1 / 58.7%`, `0 dB`: `60.3 / 40.4%`, `-4 dB`: `41.8 / 23.4%`; `0` ghosts on 30 pure terminal-roar clips |
| **Pure-Distractor Ghost Notes** (`1,851` clips, `13.8 h`, 0 piano) | — | — | — | — | `0.000/min` on all `877` val clips (`6.5 h`); `0.014/min` on `974` held-out test clips (`0/798` speech, `0/24` clicks/metro/thumps; `6` notes in `2/152` `room_hum`) |
| **Zero-Shot Logic Pro OOD** (`N=95`, 0% Logic in training) | **97.84%** | **89.88%** | **60.32%** | **95.69%** | Across 14 acoustic/pop pianos (`Ac-14`): **`98.61%` ON / `93.60%` OO** (2 non-acoustic outliers pull mean) |
| **Playable Finger-Release** (raw key-up GT, MAESTRO `test`, `N=177`) | **98.78%** | **82.86%** | **82.16%** | **86.82%** | Pedaled notes: `74.36%` macro / `75.05%` micro OO (`77.0 ms` MAE, `+1.0 ms` med bias); dry notes: `91.74%` / `94.86%`; real stereo *La Campanella* max `8` simultaneous keys (`0.00% >= 12` keys) |

---

## Architecture (`3,707,081` params)

Operates on `5.0 s` stereo windows at `16 kHz` (`(2, 80000)`, duplicating `[M, M]` for mono inputs; `50 Hz` / `20 ms` frame rate, `hop_length=320`) on a 2D `(T=250, F=88, C=128)` time × pitch grid:

```mermaid
flowchart LR
    A["Stereo Audio<br/>(2, 80000) @ 16 kHz"] --> B["Harmonic-Contrast Stereo Stem<br/>Frozen Conv1d STFT (2048 + 512) per L/R<br/>36 bins/oct (f, 2f, 3f) + 15-frame Contrast<br/>14-ch + 2D CNN (32→48→64)"]
    B --> C["8× Dual-Axis v2 Layer<br/>dim=128 · 4 heads · ffn=2×<br/>Freq Attn (88 keys + RelBias)<br/>↔ Time Attn (250 frames + RoPE)<br/>+ Depth-Wise AttnRes"]
    C --> D["Conditioned 7-Head Decoder<br/>Onset · Offset · Frame · Velocity · Pedal<br/>+ Auxiliary key_frame · key_offset"]
    D --> E["Factored MIDI Decoder<br/>Rust C ABI v4 (PyO3 / iOS Swift)<br/>+ Calibrated Finger-Release (Python CLI) → MIDI"]
```

- **Harmonic-contrast ANE-ready stereo frontend (`stems.py`, `dft-harmonic`):** Dual-resolution frozen strided `Conv1d` STFT (`n_fft=2048` + `n_fft=512`) run independently on `L` and `R`, projected onto a `36` bins/octave (`3` bins/semitone, `264` base bins) geometric frequency grid where harmonics `f`, `2f`, and `3f` align via static slices (`0` gather ops), paired with a 15-frame smooth lower-order temporal noise-floor contrast branch (`14` channels total) that preserves stereo spatial cues while rejecting stationary room/terminal roar.
- **Dual-Axis v2 (`model.py`):** `8` layers (`dim=128`, `4` heads, `ffn=2×`) alternating frequency attention with learnable relative semitone-interval bias (`freq_rel_bias`) and RoPE time attention, connected across depth with Attention Residuals (`AttnRes`).
- **Conditioned 7-head decoder & Rust decoder (`rust-plugins/`):** `frame`, `offset`, `velocity`, and the auxiliary playable finger-release heads (`key_frame`, `key_offset`) condition on `stop_gradient(onset, pedal)`; one Rust implementation (C ABI v4, `f64` timestamps, O(T) offset-confirmation hysteresis) powers both Python (`modelutil`) and iOS Swift with bit-exact parity.

---

## Training Recipe

Trained for `100,000` steps (`batch=64 × 5 s`, `~19.4 h` active compute on a single RTX 5090, `0` NaNs/skips):

- **Data (50 / 50 multi-engine blend):** 50% stereo [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) (`train`) + 50% commercial-safe `multi_engine_pool_v6` (`112 h` across 12 voices: 40% open-plate [kasper0406/piano-emulator](https://github.com/kasper0406/piano-emulator) across 7 presets, 25% `sfizz` Salamander Grand V3 16-layer, 15% `sfizz` VCSL Knight Upright & Kawai Grand, 20% `fluidsynth` FluidR3 & MuseScore General) with 25% stratified offline studio FX chains (including compression/AGC and sustain-damping variation).
- **Live stereo, phone, far-field & noise augmentation (`rust-plugins`):** 50% `L/R` channel swap + 25% random mono-duplicate `[M, M]` + 15% live `phone_mic` simulation (peak-aligned MIT IR Survey `train/` rooms via `--rir-dir`, MEMS EQ, causal AGC/saturation, mic noise floor) + 6% live far-field large-hall reverb & ambient roar (`--farfield-dir`, plus 2% pure far-field negatives) + 15% live non-piano distractors + 6% pure-distractor negatives (`--distractor-negative-probability 0.06`).
- **Optimization & losses:** Layer-aware **Muon** (`3e-3` on 2D hidden matrices) + **AdamW** (`1e-4` on Conv/1D/norm/heads), `2k`-step warmup + cosine decay to `5%`, FP32 EMA (`0.999`), active-frame mid-note offset suppression (`active_offset_neg_weight=2.0`), boosted sustain-pedal supervision (`pedal_weight=2.5`, `pedal_edge_weight=2.5`), and auxiliary `--finger-release-head` supervision (`finger_release_weight=0.5`).

---

## Pre-trained Model

Download `Audio2Midi_JaxCheckpoint_v0.5.0.tgz` (~26 MB) from [GitHub Releases](https://github.com/kasper0406/audio-to-midi/releases) and unpack it in the repo root (creates `audio_to_midi_checkpoints/`):

```bash
tar -xzf Audio2Midi_JaxCheckpoint_v0.5.0.tgz
```

All CLIs (`infer.py`, `evaluate.py`, `export.py`, `audio_to_midi.py`) automatically load `ema_params` when present; the calibrated `--finger-release` decoding mode is provided by `infer.py` and `audio_to_midi.py`. For the companion iOS app (currently decoding the 5 core acoustic heads via Rust C ABI v4), see [PianoTranscriberApp](https://github.com/kasper0406/PianoTranscriberApp).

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
# Default acoustic sustain-extended transcription:
python infer.py input.wav --midi output.mid --checkpoint ./audio_to_midi_checkpoints

# Playable finger-release (raw key-up durations + CC64 sustain pedal):
python infer.py input.wav --midi playable.mid --finger-release --emit-pedal-cc --checkpoint ./audio_to_midi_checkpoints

# Or interactive CLI with matplotlib visualization:
python audio_to_midi.py input.wav output.mid
python audio_to_midi.py input.wav playable.mid --finger-release --emit-pedal-cc
```

*(Default MIDI export writes clean sustain-extended sounding durations without redundant `CC64`; pass `--emit-pedal-cc` to include `CC64` events, or pass `--finger-release` to decode calibrated playable key-up durations from the `key_frame` + `key_offset` heads: `onset=0.40, key_offset=0.15, key_frame=0.30, ocf=0, min_gap=1, pedal_extend=None`.)*

![Audio-to-Midi v0.5.0 factored transcription visualization](screenshots/output_distribution.png)

*`v0.5.0` (3.71M Harmonic-Contrast Stereo Dual-Axis v2 EMA) on a 9.4 s MAESTRO v3.0.0 validation excerpt (Beethoven, Op. 90, I): harmonic log-frequency spectrogram, predicted frame and onset heads, Rust-decoded piano roll colored by velocity (81 notes), and sustain pedal probability.*

### Evaluation

```bash
# MAESTRO v3.0.0 test split (mir_eval, sustain-extended by default)
python evaluate.py /path/to/maestro-v3.0.0 \
  --dataset-format maestro --split test --decoder rust --include-velocity

# Held-out real-room iPhone-mic simulation benchmark (MIT IR Survey val/test rooms)
python scripts/prepare_rir_corpus.py --source mit --output-dir /path/to/rir_corpus
python scripts/eval_phone_mic.py \
  --maestro-dir /path/to/maestro-v3.0.0 --rir-dir /path/to/rir_corpus \
  --split test --max-pieces 20 --decoder rust --include-velocity
```

### Training

```bash
python train.py \
  --maestro-dir /path/to/maestro-v3.0.0 \
  --dataset-dir /path/to/multi_engine_pool_v6 \
  --distractor-dir /path/to/distractor_corpus \
  --distractor-probability 0.15 --distractor-negative-probability 0.06 \
  --rir-dir /path/to/rir_corpus --phone-mic-probability 0.15 \
  --farfield-dir /path/to/farfield_corpus \
  --farfield-probability 0.06 --farfield-negative-probability 0.02 \
  --stem dft-harmonic --backbone dual-axis \
  --dual-axis-dim 128 --dual-axis-heads 4 --dual-axis-layers 8 --dual-axis-ffn-expansion 2.0 \
  --finger-release-head --finger-release-weight 0.5 \
  --optimizer muon --lr-schedule cosine --warmup-steps 2000 --lr-min-ratio 0.05 --num-steps 100000
```

### Core ML Export (iOS / Apple Neural Engine)

`export.py` lowers the checkpoint from JAX → StableHLO → `stablehlo-coreml` → [coremltools](https://github.com/apple/coremltools) (`mlProgram`, `7.07 MiB` FP16 trainable weights, `79.88 GMACs` per 5 s `(2, 80000)` stereo window, FP32 STFT + harmonic-contrast stem, einsum attention, rotate-half RoPE, FP16-safe `AttnRes`, and all `7` FP16 outputs: `onset`, `offset`, `frame`, `velocity`, `pedal`, `key_frame`, `key_offset`; requires `stablehlo-coreml` and `coremltools`, plus macOS for the post-export `MLModel.predict` smoke check):

```bash
python export.py \
  --checkpoint ./audio_to_midi_checkpoints \
  --output Audio2Midi.mlpackage \
  --no-plot
```
