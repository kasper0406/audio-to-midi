# Audio-to-Midi

**Audio-to-Midi** is a **4.38M-parameter** polyphonic piano transcription model built in [JAX](https://github.com/jax-ml/jax) & [Equinox](https://github.com/patrick-kidger/equinox), paired with a unified Rust data-loading and MIDI-decoding engine (`rust-plugins`).

It transcribes stereo or mono solo piano recordings into expressive MIDI — including sustain pedal (`CC64`) and playable **finger-release (key-up)** durations (`--finger-release`) — handles real-room phone mics, ambient noise, and far-field reverb, and exports cleanly to **8.34 MiB FP16** Core ML weights (`7` outputs) for Apple Neural Engine (ANE) in the [Piano Transcriber iOS app](https://github.com/kasper0406/PianoTranscriberApp). An optional **8.75M `M=2` ensemble** checkpoint is also provided for offline, maximum-accuracy transcription.

> **Scope:** Trained for solo piano (including room/phone noise distractors, real-room iPhone capture, and far-field reverberant spaces); not intended for other instruments.

---

## Benchmarks (`v0.7.0`, 4.38M params)

Evaluated with standard sustain-extended references (`CC64 >= 64`), `mir_eval` defaults, unified Rust decoder (`0.40/0.35/0.20`, `gap=3`, `pedal_extend=0.60`, `offset_confirm=0.40/3`), and auto-loaded EMA weights.

### MAESTRO v3.0.0 `test` (`N = 177`)

| Model | Params | Note Onset F1 | Onset+Offset F1 | Onset+Offset+Vel F1 | Frame F1 |
|---|---:|---:|---:|---:|---:|
| Kong et al. High-Res (2021)\* | ~20M | 96.72% | 82.47% | 80.92% | 89.62% |
| hFT-Transformer (Toyama et al., 2023) | ~5.5M | 97.44% | 90.53% | 89.48% | 93.24% |
| Transkun semi-CRF (Yan & Duan, 2024) | 12.9M | 98.32% | 93.48% | 92.94% | 95.35% |
| **Audio-to-Midi `v0.7.0` (ours)** | **4.38M** | **98.86%** | **94.76%** | **94.08%** | **96.30%** |
| **Audio-to-Midi `v0.7.0` Ensemble (`M=2`, ours)** | **8.75M** | **98.95%** | **95.03%** | **94.44%** | **96.46%** |

*\*Kong et al. (2021) reported on MAESTRO v2.0.0 `test`; all other rows evaluated on MAESTRO v3.0.0 `test`.*

- **Sustain Pedal Frame F1 (`test`, `N = 177`):** **`95.96%` macro / `97.44%` micro** (`v0.7.0` `4.38M`); **`95.61%` macro / `97.57%` micro** (`M=2` Ensemble).
- **MAESTRO v3.0.0 `validation` (`N = 137`):** `98.75%` Onset · `94.70%` Onset+Offset · `94.07%` Onset+Offset+Vel · `96.49%` Frame (`96.46%` macro / `97.75%` micro pedal Frame F1); `M=2` Ensemble reaches `98.83% / 94.91% / 94.36% / 96.63%` (`96.64%` macro / `97.87%` micro pedal Frame F1).

### Real-World Robustness & Playable Finger-Release (`v0.7.0`, 4.38M)

| Benchmark | Onset F1 | OO F1 | OOV F1 | Frame F1 | Notes |
|---|---:|---:|---:|---:|---|
| **iPhone Mic Sim — Unseen MIT Rooms** (`test`, `N=20`, 40-RIR test pool, mono) | **98.50%** | **92.82%** | **91.70%** | **95.15%** | Measured MIT RIRs + simulated MEMS mic + 64 kbps AAC round-trip (`music_stand`: `98.50 / 92.70%`; `living_room`: `98.51 / 92.81%`) |
| **Phone Noise @ 10 dB SNR** (`test`, `N=20`, unseen distractors) | **98.42%** | **92.48%** | **91.49%** | **95.00%** | `20/15/10 dB` OO: `93.40 / 93.10 / 92.48%`; `speech @ 10 dB`: `98.16%` ON / `91.70%` OO |
| **Far-Field Reverb & Terminal Noise** (`val10`, production RMS=1.0, 4-tier mean) | **72.32%** | **57.68%** | **51.16%** | **74.86%** | `large_hall_clean`: `97.05 / 90.87%` (`26` retriggers, `0` other FPs), `5 dB`: `80.34 / 64.81%`, `0 dB`: `64.60 / 45.69%`, `-4 dB`: `47.28 / 29.34%`; `0/30` ghosts (`0` notes, `0` pedals) on pure terminal-roar clips (`prod` & `raw`) |
| **Pure-Distractor Ghost Notes** (`1,851` clips, `13.8 h`, 0 piano) | — | — | — | — | **`0.000/min` (`0 / 1,851` clips)** across all `877` val clips (`6.5 h`) and all `974` held-out test clips (`7.3 h`: `0/798` speech, `0/152` room hum, `0/24` clicks/metro/thumps) |
| **Zero-Shot Logic Pro OOD** (`N=95`, 0% Logic in training) | **98.19%** | **92.17%** | **60.38%** | **96.64%** | Across 14 acoustic/pop pianos (`Ac-14`, `N=83`): **`98.69%` ON / `94.29%` OO / `97.25%` Frame** (2 non-acoustic outliers pull All-16 mean) |
| **Playable Finger-Release** (raw key-up GT, MAESTRO `test`, `N=177`) | **98.86%** | **83.50%** | **82.87%** | **87.24%** | Pedaled notes: `75.15%` macro / `75.77%` micro OO (`74.9 ms` MAE, `+1.2 ms` med bias); dry notes: `92.42%` / `95.27%` (`33.5 ms` MAE); real stereo *La Campanella* max `8` simultaneous keys (`0.01% >= 8`, `0.00% >= 12` keys) |

*Optional **`v0.7.0` 2-Model Ensemble (`8.75M`, `M=2`, `16.69 MiB` FP16, `196.71 GMACs` / 5 s)** pushes Logic `Ac-14` to **`98.94%` ON / `94.81%` OO** (`All-16` **`92.76%`** OO), MIT-RIR `test20` `aac64` to **`98.64%` ON / `93.38%` OO**, Phone-Noise `20/15/10 dB` to **`93.77 / 93.50 / 92.91%`** OO (`0 / 1,851` ghost notes), and Calibrated Finger-Release `test177` to **`83.86%`** OO (`75.63%` pedaled / `92.87%` dry), while holding `72.16%` ON / `56.81%` OO on 4-tier Far-Field `prod` (`large_hall_clean` `97.33 / 90.81%`, `0/30` pure-roar ghosts).*

---

## Architecture (`4,375,075` params)

Operates on `5.0 s` stereo windows at `16 kHz` (`(2, 80000)`, duplicating `[M, M]` for mono inputs; `50 Hz` / `20 ms` frame rate, `hop_length=320`) on a 2D `(T=250, F=88, C=128)` time × pitch grid:

```mermaid
flowchart LR
    A["Stereo Audio<br/>(2, 80000) @ 16 kHz"] --> B["Harmonic-Contrast Stereo Stem<br/>Frozen Conv1d STFT (2048 + 512) per L/R<br/>36 bins/oct (f, 2f, 3f) + 15-frame Contrast<br/>14-ch + 2D CNN (32→48→64)"]
    B --> C["10× Dual-Axis v2 Layer<br/>dim=128 · 4 heads · ffn=2×<br/>Freq Attn (88 keys + RelBias)<br/>↔ Time Attn (250 frames + RoPE)<br/>+ Depth-Wise AttnRes"]
    C --> D["Conditioned 7-Head Decoder<br/>k=7 Feedback Conv · Onset/Offset/Frame/Vel/Pedal<br/>+ Refined key_frame · key_offset Branch"]
    D --> E["Factored MIDI Decoder<br/>Rust C ABI v4 (PyO3 / iOS Swift)<br/>+ Calibrated Finger-Release (Python CLI) → MIDI"]
```

- **Harmonic-contrast ANE-ready stereo frontend (`stems.py`, `dft-harmonic`):** Dual-resolution frozen strided `Conv1d` STFT (`n_fft=2048` + `n_fft=512`) run independently on `L` and `R`, projected onto a `36` bins/octave (`3` bins/semitone, `264` base bins) geometric frequency grid where harmonics `f`, `2f`, and `3f` align via static slices (`0` gather ops), paired with a 15-frame smooth lower-order temporal noise-floor contrast branch (`14` channels total) that preserves stereo spatial cues while rejecting stationary room/terminal roar.
- **Dual-Axis v2 (`model.py`):** `10` layers (`dim=128`, `4` heads, `ffn=2×`) alternating frequency attention with learnable relative semitone-interval bias (`freq_rel_bias`) and RoPE time attention, connected across depth with Attention Residuals (`AttnRes`).
- **Conditioned 7-head decoder with `k=7` feedback & finger-release refinement (`model.py`, `rust-plugins/`):** `frame`, `offset`, `velocity`, and the auxiliary playable finger-release heads (`key_frame`, `key_offset`) condition on `stop_gradient(onset, pedal)` through a wider `k=7` temporal feedback convolution (`--decoder-feedback-kernel-size 7`), while `--finger-release-refine` adds a dedicated `k=7, dim=16` temporal refinement branch for `key_frame` and `key_offset`. One Rust implementation (C ABI v4, `f64` timestamps, O(T) offset-confirmation hysteresis) powers both Python (`modelutil`) and iOS Swift with bit-exact parity.

---

## Training Recipe

Trained for `150,000` steps (`batch=64 × 5 s`, `36 h 06 m` wall time on a single RTX 5090, `0` NaNs/skips):

- **Data (50 / 50 multi-engine blend):** 50% stereo [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) (`train`) + 50% commercial-safe `224 h` (`26,880` × `30 s` clips) stationary multi-engine union pool across 12 voices (40% open-plate [kasper0406/piano-emulator](https://github.com/kasper0406/piano-emulator) across 7 presets, 25% `sfizz` Salamander Grand V3 16-layer, 15% `sfizz` VCSL Knight Upright & Kawai Grand, 20% `fluidsynth` FluidR3 & MuseScore General), spanning MAESTRO train MIDI (`65%`), procedural solo-piano repertoire (`25%`: pop chords, ballad arpeggios, jazz voicings, dry staccato, repedaling, and prior-breaker studies), and random polyphonic archetypes (`10%`), with `33.5%` stratified offline studio & character FX chains (heavy-FX clips excluded from far-field reverb stacking).
- **Live stereo, phone, far-field & noise augmentation (`rust-plugins`):** 50% `L/R` channel swap + 25% random mono-duplicate `[M, M]` + 15% live `phone_mic` simulation (peak-aligned MIT IR Survey `train/` rooms via `--rir-dir`, MEMS EQ, causal AGC/saturation, mic noise floor) + 8% live far-field large-hall reverb & ambient roar with train/eval RMS normalization parity and bed-free hall tier (`--farfield-dir`, `--farfield-probability 0.08`, plus 2% pure far-field negatives) + 15% live non-piano distractors + 6% pure-distractor negatives (`--distractor-negative-probability 0.06`).
- **Optimization & losses:** Layer-aware **Muon** (`3e-3` on hidden 2D/3D linear & transformer weights and 3D/4D hidden Conv1d/Conv2d kernels, `98.7%` of params) + **AdamW** (`1e-4` on LayerNorms, biases, embeddings, output heads, and 1D/scalar params, `1.3%` of params) — or `--optimizer normuon` (Neuron-wise Normalized Muon, used for the diverse second ensemble member) — with a `150k` **WSD** (Warmup-Stable-Decay) schedule (`2k`-step linear warmup, `118k`-step constant peak plateau, `30k`-step cosine cooldown to `1%`), FP32 EMA (`0.999`), active-frame mid-note offset suppression (`active_offset_neg_weight=2.0`), boosted sustain-pedal supervision (`pedal_weight=2.5`, `pedal_edge_weight=2.5`), and refined auxiliary `--finger-release-head --finger-release-refine` supervision (`finger_release_weight=0.5`).

---

## Pre-trained Model

Download `Audio2Midi_JaxCheckpoint_v0.7.0.tgz` (`31.04 MiB`) from [GitHub Releases](https://github.com/kasper0406/audio-to-midi/releases) and unpack it in the repo root (creates `audio_to_midi_checkpoints/`):

```bash
tar -xzf Audio2Midi_JaxCheckpoint_v0.7.0.tgz
```

All CLIs (`infer.py`, `evaluate.py`, `export.py`, `audio_to_midi.py`, `scripts/eval_phone_mic.py`, `scripts/eval_phone_noise.py`) automatically load `ema_params` when present; the calibrated `--finger-release` decoding mode is provided by `infer.py` and `audio_to_midi.py`. An optional higher-accuracy **`M=2` cross-optimizer ensemble** checkpoint (`Audio2Midi_JaxCheckpoint_v0.7.0_Ensemble.tgz`, `62.04 MiB`, unpacks to `audio_to_midi_checkpoints_v0.7.0_ensemble/`) is also available on the release page: all inference and evaluation CLIs default to `--ensemble-mode all` (automatically averaging FP32 probabilities across all `M` members, with zero overhead on `M=1` checkpoints), and support `--ensemble-mode member --ensemble-member <idx>` to run a single member (`export.py` accepts `--ensemble-member <idx>` for single-member Core ML export and warns if omitted on `M>=2` checkpoints). For the companion iOS app (currently decoding the 5 core acoustic heads via Rust C ABI v4), see [PianoTranscriberApp](https://github.com/kasper0406/PianoTranscriberApp).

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

![Audio-to-Midi v0.7.0 factored transcription visualization](screenshots/output_distribution.png)

*`v0.7.0` (4.38M Harmonic-Contrast Stereo Dual-Axis v2 EMA) on a 9.4 s MAESTRO v3.0.0 validation excerpt (Beethoven, Op. 90, I): harmonic log-frequency spectrogram, predicted frame and onset heads, Rust-decoded piano roll colored by velocity (80 notes), and sustain pedal probability.*

### Evaluation

```bash
# MAESTRO v3.0.0 test split (mir_eval, sustain-extended by default; add --diagnostics for #98/#99 breakdowns)
python evaluate.py /path/to/maestro-v3.0.0 \
  --dataset-format maestro --split test --decoder rust --include-velocity

# Held-out real-room iPhone-mic simulation benchmark (MIT IR Survey val/test rooms)
python scripts/prepare_rir_corpus.py --source mit --output-dir /path/to/rir_corpus
python scripts/eval_phone_mic.py \
  --maestro-dir /path/to/maestro-v3.0.0 --rir-dir /path/to/rir_corpus \
  --split test --max-pieces 20 --decoder rust --include-velocity
```

### Training

Checked-in `v0.7.0` baseline recipe (writes to `./audio_to_midi_checkpoints_v070_baseline` by default so unpacked release checkpoints in `./audio_to_midi_checkpoints` are never clobbered; set `RESUME=1` to resume in an existing directory, or pass `--dry-run` to validate CLI flags):

```bash
MAESTRO_DIR=/path/to/maestro-v3.0.0 \
DATASET_DIR=/path/to/multi_engine_pool \
DISTRACTOR_DIR=/path/to/distractor_corpus \
RIR_DIR=/path/to/rir_corpus \
FARFIELD_DIR=/path/to/farfield_corpus \
  ./recipes/v070_baseline.sh
```

Or invoke `train.py` directly:

```bash
python train.py \
  --maestro-dir /path/to/maestro-v3.0.0 \
  --dataset-dir /path/to/multi_engine_pool \
  --distractor-dir /path/to/distractor_corpus \
  --distractor-probability 0.15 --distractor-negative-probability 0.06 \
  --rir-dir /path/to/rir_corpus --phone-mic-probability 0.15 \
  --farfield-dir /path/to/farfield_corpus \
  --farfield-probability 0.08 --farfield-negative-probability 0.02 \
  --stem dft-harmonic --backbone dual-axis \
  --dual-axis-dim 128 --dual-axis-heads 4 --dual-axis-layers 10 --dual-axis-ffn-expansion 2.0 \
  --decoder-feedback-kernel-size 7 \
  --finger-release-head --finger-release-weight 0.5 --finger-release-refine \
  --optimizer muon --lr-schedule wsd --warmup-steps 2000 \
  --lr-decay-steps 30000 --lr-min-ratio 0.01 --num-steps 150000
```

### Core ML Export (iOS / Apple Neural Engine)

`export.py` lowers the checkpoint from JAX → StableHLO → `stablehlo-coreml` → [coremltools](https://github.com/apple/coremltools) (`mlProgram`, `8.34 MiB` FP16 trainable weights, `98.36 GMACs` per 5 s `(2, 80000)` stereo window, FP32 STFT + harmonic-contrast stem, einsum attention, rotate-half RoPE, FP16-safe `AttnRes`, and all `7` FP16 outputs: `onset`, `offset`, `frame`, `velocity`, `pedal`, `key_frame`, `key_offset`; requires `stablehlo-coreml` and `coremltools`, plus macOS for the post-export `MLModel.predict` smoke check):

```bash
python export.py \
  --checkpoint ./audio_to_midi_checkpoints \
  --output Audio2Midi.mlpackage \
  --no-plot
```
