# Audio-to-Midi

**Audio-to-Midi** is a compact (**2.95M-parameter**) polyphonic piano transcription model written in [JAX](https://github.com/jax-ml/jax) & [Equinox](https://github.com/patrick-kidger/equinox), paired with a unified Rust data-loading and MIDI-decoding engine (`rust-plugins`). It achieves **98.41% Note Onset F1 / 93.30% Onset+Offset F1 / 92.43% Onset+Offset+Velocity F1** on the **MAESTRO v3.0.0** test set while remaining small and static-shape enough to export directly to FP16 CoreML and run on Apple Neural Engine (ANE) in the [Piano Transcriber iOS app](https://github.com/kasper0406/PianoTranscriberApp).

> **Scope:** The model is trained specifically on solo piano recordings (with real-world room/phone noise distractors) and is not intended for non-piano instruments.

---

## Benchmark Results (`v0.2.0`, 2.95M params)

All MAESTRO and OOD numbers use standard sustain-extended reference offsets (`CC64 >= 64`), `mir_eval` default tolerances (`50 ms` onset, `max(50 ms, 20%)` offset), stock factored-decoder thresholds (`0.30 / 0.35 / 0.20`, `min_gap_frames=3`, `pedal_extend_threshold=0.60`), and the Rust decoder.

### MAESTRO v3.0.0 Test Split (`N = 177`)

| Model | Params | Note Onset F1 | Onset+Offset F1 | Onset+Offset+Vel F1 | Frame F1 |
|---|---:|---:|---:|---:|---:|
| Kong et al. High-Res (2021) | ~20M | 96.72% | 82.47% | 80.92% | 89.62% |
| hFT-Transformer (Toyama et al., 2023) | ~5.5M | 97.44% | 90.53% | 89.48% | 93.24% |
| Transkun semi-CRF (Yan & Duan, 2024) | ~20M | ~97.7% | ~92.0% | ~90.8% | ~94.0% |
| **Audio-to-Midi `v0.2.0` (ours)** | **2.95M** | **98.41%** | **93.30%** | **92.43%** | **95.45%** |

- **MAESTRO v3.0.0 Validation Split (`N = 137`):** `98.21%` Onset | `93.06%` Onset+Offset | `92.27%` Onset+Offset+Vel | `95.65%` Frame.

### Out-of-Domain Generalization & Real-World Noise Robustness

| Benchmark | Note Onset F1 | Onset+Offset F1 | Onset+Offset+Vel F1 | Frame F1 | Notes |
|---|---:|---:|---:|---:|---|
| **Zero-Shot 16-Piano Logic Pro OOD** (`N = 95`, 0% Logic audio in training) | **95.80%** | **82.29%** | **61.81%** | **93.86%** | Acoustic/pop presets reach `97.8–98.7%` ON / `89.2–93.5%` OO (`songwriter`, `ballad`, `studio-grand`, `easy`, `squeeze-pop`, `vintage-upright`) |
| **Phone Noise @ 10 dB SNR** (`MAESTRO test`, `N = 20`, unseen distractors) | **97.20%** | **89.20%** | **87.69%** | **93.18%** | Only `-1.17 pp` ON / `-2.98 pp` OO vs. clean; `speech @ 10 dB`: `96.59%` ON / `87.49%` OO |
| **Pure-Distractor Ghost Notes** (974 unseen non-piano clips, 7.3 h) | — | — | — | — | **`0.02` ghost notes/min** (10 false notes in 436.6 min; 1 false note in 6.5 h of pure human speech; `0.00` false pedals/min) |

---

## Architecture (`2,946,279` parameters)

The model operates on `5.0 s` windows of `16 kHz` audio at a `50 Hz` (`20 ms`, `hop_length=320`) output frame rate and preserves a 2D time × pitch structure all the way to the transcription heads:

1. **Multi-Resolution In-Graph DFT Stem (`stems.py` → `MultiResDFTStem`)**:
   - Frozen Hann-windowed strided `Conv1d` dual-resolution STFT (`n_fft=2048` projected to `229` mel bins for bass pitch resolution + `n_fft=512` projected to `128` mel bins for crisp transient onset/offset timing, `27.5–8000 Hz`, mono-summed with `log1p` magnitude compression).
   - Expressing the STFT as a real strided `Conv1d` avoids FFT custom ops so the full audio-to-probabilities graph exports cleanly through StableHLO → CoreML MIL and runs natively on ANE.
   - A 2D convolutional acoustic stem (`32 → 48 → 64` channels, `2×` frequency downsampling) projects the time-frequency features onto an `88`-key pitch grid.
2. **Dual-Axis Frequency–Time Transformer (`model.py`)**:
   - **6 Dual-Axis layers** (`dim=128`, `4` heads, `2×` FFN expansion, stochastic depth `0.1`, dropout `0.1`) operating on `(T, F=88, C=128)`.
   - Each layer alternates **Frequency-axis attention** across all 88 piano keys (resolving overtones, octaves, and dense chords) with **Time-axis attention** using Rotary Position Embeddings (RoPE, tracking note attacks, sustain tails, and damper releases).
3. **Conditioned Multi-Head Decoder (`DualAxisConditionedDecoder`)**:
   - Predicts 5 factored heads per frame: **onset**, **offset**, **frame**, **velocity** (88 keys each), and **sustain pedal** (onset/offset/frame).
   - `frame` and `offset` heads condition on `stop_gradient(onset)` and `stop_gradient(pedal)` for clean temporal boundaries and sustain-aware note releases.
4. **Unified Rust + C ABI Post-Processor (`rust-plugins`)**:
   - Deterministic factored note + sustain-pedal decoding implemented once in Rust and exposed both to Python (via PyO3 `modelutil`) and to Swift / iOS (via C ABI), guaranteeing bit-identical decoding between offline evaluation and the iOS app.

---

## Training Data & Recipe

`v0.2.0` was trained for `100,000` steps (`batch=64 × 5 s`, ~`18.8 h` on a single RTX 5090, 0 NaNs / 0 skipped steps) using a 50 / 50 blend of real concert recordings and synthetic acoustic + studio-FX piano data:

- **50% [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro)** (`train` split only): real acoustic grand-piano performances indexed at the window level with RMS and MIDI caching.
- **50% [kasper0406/piano-emulator](https://github.com/kasper0406/piano-emulator) + Offline Studio FX (`scripts/offline_fx_chains.py`, `scripts/prepare_fx_pool.py`)**:
  - Clean acoustic piano renders generated with our open-source Rust physical-modeling piano synthesizer [piano-emulator](https://github.com/kasper0406/piano-emulator) across 7 acoustic presets (`concert-grand`, `studio-grand`, `warm-upright`, `salon-bright`, `felt-intimate`, `vintage-honkytonk`, `bright-compressed-stage`).
  - Paired with versioned offline FX chains (plate/room reverb, bus compression, amp saturation, chorus/modulation) with exact latency compensation and zero-overlap MIDI alignment to bridge the timbre gap to produced pop/stage/upright recordings without contaminating held-out benchmarks.
- **Live Phone-Noise Distractor Mixing (`rust-plugins/src/distractor.rs`)**:
  - Online mixing of non-piano distractors (speech, room hum, metronome, key clicks, pedal thumps) on `20%` of training windows plus `5%` pure-distractor negative windows (all-zero piano targets) to drive real-world ghost notes to near zero.
- **Optimization & Losses (`train.py`, `losses.py`)**:
  - **Layer-aware Muon + AdamW**: Muon (`lr=3e-3`, `30×` multiplier, `consistent_rms=0.2`) on 2D hidden linear matrices; AdamW (`lr=1e-4`, `weight_decay=0.005`) on Conv, 1D, norm, and output head parameters; `2,000`-step warmup with cosine decay to `5%`.
  - **FP32 EMA** (`decay=0.999`, automatically loaded by default during inference, evaluation, and export).
  - **Forensics-guided losses**: balanced head weights (`onset=3.0`, `offset=2.5`, `frame=1.0`, `velocity=2.0`, `pedal=2.0`), soft-onset boost (`1.0`), held-key re-strike weighting (`2.5`), pedal-edge weighting (`2.0`), and velocity correlation loss (`0.02`).

---

## Pre-trained Model

Download the latest release checkpoint (`Audio2Midi_JaxCheckpoint_v0.2.0.tgz`, ~22 MB) from the [GitHub Releases](https://github.com/kasper0406/audio-to-midi/releases) page and unpack it in the root of this repository (it creates `audio_to_midi_checkpoints/`):

```bash
tar -xzf Audio2Midi_JaxCheckpoint_v0.2.0.tgz
```

`infer.py`, `evaluate.py`, `export.py`, and `audio_to_midi.py` automatically restore FP32 EMA weights (`ema_params`) whenever present and fall back seamlessly to raw `params` on older checkpoints.

For iOS deployment, see the CoreML export section below and [ModelManager.swift in PianoTranscriberApp](https://github.com/kasper0406/PianoTranscriberApp/blob/main/PianoTranscriber/ModelManager.swift).

---

## Setup

1. Create a Python environment, install [JAX](https://jax.readthedocs.io/en/latest/installation.html) (CPU or CUDA), and install the remaining dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Build and install the Rust plugin (`modelutil`) from `rust-plugins/`:
   - Install Rust: https://www.rust-lang.org/tools/install
   - Install Maturin and compile in release mode:
     ```bash
     pip install maturin
     cd rust-plugins && maturin develop --release
     ```
3. Ensure `ffmpeg` is available on `PATH` for reading arbitrary audio formats.

---

## Inference

Transcribe any piano audio file to MIDI using `infer.py`:

```bash
python infer.py input.wav --midi output.mid --checkpoint ./audio_to_midi_checkpoints
```

Or use the interactive CLI with matplotlib probability visualization:

```bash
python audio_to_midi.py input.wav output.mid
```

![Audio-to-Midi v0.2.0 factored transcription visualization](screenshots/output_distribution.png)

*`v0.2.0` (2.95M Dual-Axis EMA) inference on a 9.4 s MAESTRO v3.0.0 validation excerpt (Beethoven, Piano Sonata No. 27 in E Minor, Op. 90, I): log-mel input spectrogram, predicted frame and onset probabilities, Rust-decoded MIDI piano roll colored by predicted velocity, and sustain pedal (CC64) probability.*

---

## Evaluation

### MAESTRO v3.0.0 (`mir_eval`)

Unpack [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) preserving its standard layout (`maestro-v3.0.0.csv` + year subdirectories with `.wav`/`.flac` and `.midi`):

```bash
python evaluate.py /path/to/maestro-v3.0.0 \
  --dataset-format maestro \
  --split test \
  --apply-sustain \
  --checkpoint ./audio_to_midi_checkpoints \
  --decoder rust \
  --include-velocity \
  --json-out results_maestro_test.json
```

By default, MAESTRO evaluation extends reference note offsets while the sustain pedal is held (`CC64 >= 64`, `--apply-sustain`), matching published literature. Pass `--no-apply-sustain` for raw MIDI note-off offsets.

### Phone-Noise & Ghost-Note Benchmark

```bash
python scripts/eval_phone_noise.py \
  --maestro-dir /path/to/maestro-v3.0.0 \
  --distractor-dir /path/to/distractor_corpus \
  --checkpoint ./audio_to_midi_checkpoints \
  --split test \
  --decoder rust \
  --include-velocity
```

---

## Training

Co-train on MAESTRO v3.0.0 + a `piano-emulator` FX pool (or [SwiftMidiBouncer](https://github.com/kasper0406/SwiftMidiBouncer) dataset) + phone-noise distractors:

```bash
python train.py \
  --maestro-dir /path/to/maestro-v3.0.0 \
  --dataset-dir /path/to/piano_emulator_fx_pool \
  --maestro-ratio 0.5 \
  --distractor-dir /path/to/distractor_corpus \
  --distractor-probability 0.20 \
  --distractor-negative-probability 0.05 \
  --stem dft-multires \
  --backbone dual-axis \
  --dual-axis-dim 128 \
  --dual-axis-heads 4 \
  --dual-axis-layers 6 \
  --optimizer muon \
  --ema-decay 0.999 \
  --warmup-steps 2000 \
  --num-steps 100000 \
  --remat-transformer
```

Use `--maestro-ratio 1.0` to train purely on MAESTRO. To build an offline FX-augmented paired pool from dry [piano-emulator](https://github.com/kasper0406/piano-emulator) renders, see `scripts/prepare_fx_pool.py` and `scripts/offline_fx_chains.py`.

---

## Exporting to CoreML (iOS / Apple Neural Engine)

`export.py` exports the JAX model **directly to FP16 CoreML (`mlProgram`, iOS 18+)** via `jax.export` → StableHLO → `stablehlo-coreml` → [coremltools](https://github.com/apple/coremltools) (no TensorFlow intermediate required):

```bash
python export.py \
  --checkpoint ./audio_to_midi_checkpoints \
  --output Audio2Midi.mlpackage \
  --no-plot
```

The exported `.mlpackage` accepts FP16 `samples` of shape `(2, 80000)` (`5.0 s` at `16 kHz`) and outputs `onset`, `offset`, `frame`, `velocity`, and `pedal` probability tensors ready for the Rust C ABI decoder in [PianoTranscriberApp](https://github.com/kasper0406/PianoTranscriberApp).
