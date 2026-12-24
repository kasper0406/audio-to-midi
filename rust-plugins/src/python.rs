use crate::common::{
    build_factored_frame_targets_at_sample_grid, build_factored_frame_targets_with_bounds,
    decode_packed_events, normalize_velocity_f64, parse_events_csv_str,
    try_stitch_probs_with_starts, DecodeConfig, FactoredTargetIndex, NoteEvent,
    ParsedTrackEvents, PedalEvent, SampleWindowGrid, VelocityReadout, FRAME_OFFSET,
    NUM_PIANO_KEYS, OFFSET_OFFSET, PACKED_HEAD_DIM, PACKED_TARGET_DIM,
    PACKED_TARGET_WITH_KEY_RELEASE_DIM, PEDAL_MASK_INDEX, PEDAL_OFFSET,
    VELOCITY_MASK_OFFSET, VELOCITY_OFFSET,
};
use crate::distractor::{
    decode_plain_wav_bytes, derive_distractor_rng, derive_farfield_rng,
    mix_positive_distractor_sample, probe_audio_channels_ffprobe, read_plain_wav,
    replace_with_negative_distractor_sample, resample_1d_rate, sample_continuous_ambient_crop,
    ClipAudio, DistractorBank, MAX_CLIP_FILE_BYTES,
};

use std::cell::RefCell;
use std::fmt;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use ndarray::{Array2, Array3};
use numpy::{ PyArray, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArray, PyUntypedArrayMethods };
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::wrap_pyfunction;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PyModule, PyTuple};
use pyo3::exceptions::{PyTypeError, PyValueError};

use half::f16;
use sha2::{Sha256, Digest};
use rand::prelude::*;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform, Normal};
use rayon::prelude::*;
use std::f64::consts::PI;

use log::{debug, error};

fn get_sample_files(_py: Python, dataset_dir: String, sample_names: &Bound<'_, PyList>) -> Result<Vec<String>, PyErr> {
    let mut sample_files = vec![];
    for maybe_sample_name in sample_names.iter() {
        match maybe_sample_name.extract::<String>() {
            Ok(sample_name) => {
                let sample_csv_file = format!("{}/{}", dataset_dir, sample_name);
                sample_files.push(sample_csv_file);
            },
            Err(_) => {
                return Err(PyTypeError::new_err("Sample names must be a list of strings!"));
            }
        }
    }
    Ok(sample_files)
}

#[derive(Debug)]
enum AudioLoadingError {
    IoError(std::io::Error, String),
    FfmpegError(i32),
    ParseSampleRateError(),
}
impl std::error::Error for AudioLoadingError {}
impl fmt::Display for AudioLoadingError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            AudioLoadingError::IoError(err, file) => write!(f, "IO error: {}, file: {}", err, file),
            AudioLoadingError::FfmpegError(status) => write!(f, "ffmpeg terminated with status: {}", status),
            AudioLoadingError::ParseSampleRateError() => write!(f, "failed to parse ffprobe sample rate"),
        }
    }
}

fn is_aac_file(input_file: &str) -> bool {
    input_file.ends_with(".aac")
}

fn get_aac_sample_rate(input_file: &str) -> Result<f64, AudioLoadingError> {
    let output = Command::new("ffprobe")
        .arg(input_file)
        .arg("-show_streams")
        .arg("-show_entries")
        .arg("stream=sample_rate")
        .arg("-of")
        .arg("default=noprint_wrappers=1:nokey=1")
        .arg("-v")
        .arg("quiet")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .map_err(|err| AudioLoadingError::IoError(err, String::from(input_file)))?;

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let line = stdout_str.lines().next().unwrap_or("");
    let sample_rate: u32 = line
        .trim()
        .parse()
        .map_err(|_err| AudioLoadingError::ParseSampleRateError())?;
    debug!["Obtained sample rate {} for {}", sample_rate, input_file];
    Ok(sample_rate as f64)
}

fn deinterleave_stereo_f32le(bytes: &[u8], sample_rate: u32, maybe_max_duration: Option<f32>) -> (Vec<f32>, Vec<f32>) {
    let pair_count = bytes.len() / 8;
    let mut left_samples = Vec::with_capacity(pair_count);
    let mut right_samples = Vec::with_capacity(pair_count);

    for chunk in bytes.chunks_exact(8) {
        let left = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let right = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
        left_samples.push(left);
        right_samples.push(right);
    }

    if let Some(max_duration) = maybe_max_duration {
        // Ensure the number of samples is exactly max_duration * sample_rate!
        let desired_sample_count = ((sample_rate as f32) * max_duration) as usize;
        left_samples.resize(desired_sample_count, 0.0);
        right_samples.resize(desired_sample_count, 0.0);
    }

    (left_samples, right_samples)
}

fn build_ffmpeg_args(
    input_file: &str,
    output_file: &str,
    sample_rate: u32,
    maybe_max_duration: Option<f32>,
    aac_delay_secs: Option<f64>,
) -> Vec<String> {
    let mut args = vec![String::from("-y")];
    if let Some(max_duration) = maybe_max_duration {
        args.push(String::from("-t"));
        args.push(format!("{}", max_duration));
    }
    if aac_delay_secs.is_some() {
        // Unfortunately aac conversion using ffmpeg adds a delay to the beginning of the audio
        args.push(String::from("-c:a"));
        args.push(String::from("aac"));
    }

    args.push(String::from("-i"));
    args.push(String::from(input_file));

    if let Some(delay) = aac_delay_secs {
        args.push(String::from("-af"));
        args.push(format!("atrim=start={}", delay));
    }

    // Force 2-channel stereo output so mono inputs are duplicated to both channels
    // and multi-channel inputs are downmixed without channelsplit layout failures.
    args.push(String::from("-ac"));
    args.push(String::from("2"));
    args.push(String::from("-ar"));
    args.push(format!("{}", sample_rate));
    args.push(String::from("-f"));
    args.push(String::from("f32le"));
    args.push(String::from(output_file));
    args
}

fn normalize_stereo_samples(left_samples: &[f32], right_samples: &[f32]) -> (Vec<f16>, Vec<f16>) {
    let max_value_left = left_samples.iter().map(|sample| sample.abs()).reduce(f32::max).unwrap_or(0.0);
    let max_value_right = right_samples.iter().map(|sample| sample.abs()).reduce(f32::max).unwrap_or(0.0);
    let total_max = max_value_left.max(max_value_right);
    if total_max <= 0.05 || !total_max.is_finite() || left_samples.is_empty() || right_samples.is_empty() {
        // If the audio is very quiet or empty, avoid normalizing due to division by 0 concerns
        let left_samples: Vec<f16> = left_samples.iter()
            .map(|sample| f16::from_f32(*sample))
            .collect();
        let right_samples: Vec<f16> = right_samples.iter()
            .map(|sample| f16::from_f32(*sample))
            .collect();

        (left_samples, right_samples)
    } else {
        let len = left_samples.len().min(right_samples.len());
        let total_elements = (len * 2) as f64;
        let variance = left_samples.iter().zip(right_samples.iter())
            .fold(0f64, |acc, (left, right)| acc + ((*left as f64).powi(2) + (*right as f64).powi(2)) / total_elements);
        if variance <= 0.0 || !variance.is_finite() {
            return (
                left_samples.iter().map(|sample| f16::from_f32(*sample)).collect(),
                right_samples.iter().map(|sample| f16::from_f32(*sample)).collect(),
            );
        }
        let adjustment = (1.0 / variance).sqrt();

        let normalized_left: Vec<f16> = left_samples.iter()
            .map(|sample| f16::from_f64((*sample as f64) * adjustment))
            .collect();
        let normalized_right: Vec<f16> = right_samples.iter()
            .map(|sample| f16::from_f64((*sample as f64) * adjustment))
            .collect();

        (normalized_left, normalized_right)
    }
}

fn deinterleave_mono_f32le_to_stereo(
    bytes: &[u8],
    sample_rate: u32,
    maybe_max_duration: Option<f32>,
) -> (Vec<f32>, Vec<f32>) {
    let count = bytes.len() / 4;
    let mut mono = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(4) {
        mono.push(f32::from_le_bytes(chunk.try_into().unwrap()));
    }
    if let Some(max_duration) = maybe_max_duration {
        let desired_sample_count = ((sample_rate as f32) * max_duration) as usize;
        mono.resize(desired_sample_count, 0.0);
    }
    let right = mono.clone();
    (mono, right)
}

fn generate_raw_audio_using_ffmpeg_piped(
    input_file: &str,
    sample_rate: u32,
    maybe_max_duration: Option<f32>,
) -> Result<(Vec<f16>, Vec<f16>), AudioLoadingError> {
    let aac_delay_secs = if is_aac_file(input_file) {
        debug!["Processing aac file {}", input_file];
        let aac_sample_rate = get_aac_sample_rate(input_file)?;
        let delay = (2 * 1024) as f64 / aac_sample_rate; // 2 AAC frames of 1024 samples over the sample rate
        debug!["Detecting AAC file, correcting with delay {}", delay];
        Some(delay)
    } else {
        None
    };

    // Match soundfile & read_plain_wav channel semantics:
    // - Mono (1 ch) decodes as 1-channel and duplicates L=R at exact 0 dB (avoiding FFmpeg's -3 dB pan law).
    // - Multichannel (>2 ch) downmixes to mono via -ac 1 and duplicates L=R so center channels are preserved.
    // - Stereo (2 ch) or unknown probes decode as 2-channel stereo.
    let probed_channels = probe_audio_channels_ffprobe(Path::new(input_file));
    let decode_mono = matches!(probed_channels, Some(c) if c == 1 || c > 2);

    let mut args = build_ffmpeg_args(input_file, "pipe:1", sample_rate, maybe_max_duration, aac_delay_secs);
    if decode_mono {
        if let Some(pos) = args.iter().position(|a| a == "-ac") {
            if pos + 1 < args.len() {
                args[pos + 1] = String::from("1");
            }
        }
    }

    let mut child = Command::new("ffmpeg")
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|err| AudioLoadingError::IoError(err, String::from(input_file)))?;

    let mut stdout = match child.stdout.take() {
        Some(stdout) => stdout,
        None => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(AudioLoadingError::IoError(
                std::io::Error::new(std::io::ErrorKind::BrokenPipe, "missing ffmpeg stdout"),
                String::from(input_file),
            ));
        }
    };
    let mut bytes = Vec::new();
    if let Err(err) = stdout.read_to_end(&mut bytes) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(AudioLoadingError::IoError(err, String::from(input_file)));
    }

    let status = child
        .wait()
        .map_err(|err| AudioLoadingError::IoError(err, String::from(input_file)))?;
    if !status.success() {
        return Err(AudioLoadingError::FfmpegError(status.code().unwrap_or(-1)));
    }

    let (left_samples, right_samples) = if decode_mono {
        deinterleave_mono_f32le_to_stereo(&bytes, sample_rate, maybe_max_duration)
    } else {
        deinterleave_stereo_f32le(&bytes, sample_rate, maybe_max_duration)
    };
    Ok(normalize_stereo_samples(&left_samples, &right_samples))
}

fn load_audio_sample_uncached(file_path: &str, sample_rate: u32) -> Result<(Vec<f16>, Vec<f16>), AudioLoadingError> {
    // Fast zero-subprocess native WAV path using distractor.rs::read_plain_wav
    let is_wav = Path::new(file_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("wav"))
        .unwrap_or(false);
    if is_wav {
        if let Ok(clip) = read_plain_wav(Path::new(file_path), sample_rate) {
            return match clip {
                ClipAudio::Mono(m) => Ok(normalize_stereo_samples(&m, &m)),
                ClipAudio::Stereo(l, r) => Ok(normalize_stereo_samples(&l, &r)),
            };
        }
        // Fall through to piped ffmpeg for non-PCM compressed WAVs or clips exceeding read_plain_wav's cap.
    }

    generate_raw_audio_using_ffmpeg_piped(file_path, sample_rate, None)
}

fn load_audio_sample(file_path: &str, sample_rate: u32) -> Result<(Vec<f32>, Vec<f32>), AudioLoadingError> {
    let (left_samples, right_samples) = load_audio_sample_uncached(file_path, sample_rate)?;
    Ok((
        left_samples.iter().map(|sample| sample.to_f32()).collect(),
        right_samples.iter().map(|sample| sample.to_f32()).collect(),
    ))
}

#[pyfunction]
fn load_full_audio(py: Python, file: String, sample_rate: u32) -> PyResult<Py<PyArray2<f32>>> {
    let (left_samples, right_samples) = py.detach(move || {
        load_audio_sample(&file, sample_rate)
            .map_err(|err| PyTypeError::new_err(format!("Failed to read sample: {:?}", err)))
    })?;

    let samples_vec = vec![left_samples, right_samples];
    Ok(PyArray2::from_vec2(py, &samples_vec)?.unbind())
}

fn file_exists(file: &str) -> bool {
    match std::fs::metadata(file) {
        Ok(_metadata) => true,
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                error!["Failed to check file existence: {}", file];
            }
            false
        }
    }
}

fn resolve_audio_samples(sample_file: &str) -> Result<String, String> {
    for ext in ["aac", "aif", "wav", "flac"] {
        let candidate = format!("{}.{}", sample_file, ext);
        if file_exists(&candidate) {
            return Ok(candidate);
        }
    }
    Err(format!("Audio not found for sample: {}", sample_file))
}

fn convert_notes_and_pedals_to_frame_events(
    notes: &[NoteEvent],
    pedals: &[crate::common::PedalEvent],
    has_pedal: bool,
    model_output_size: i32,
    start_frame: i32,
    num_frames_with_backing_samples: i32,
    duration_per_frame: f64,
) -> Vec<Vec<f32>> {
    let num_frames = model_output_size.max(0) as usize;
    let valid_frames = (num_frames_with_backing_samples.max(0) as usize).min(num_frames);
    let window_start_sec = (start_frame as f64) * duration_per_frame;
    let window_end_sec = ((start_frame as i64 + valid_frames as i64) as f64) * duration_per_frame;
    build_factored_frame_targets_with_bounds(
        notes,
        pedals,
        has_pedal,
        num_frames,
        window_start_sec,
        window_end_sec,
        duration_per_frame,
        valid_frames,
    )
}

fn convert_notes_and_pedals_to_frame_events_at_sample_grid(
    notes: &[NoteEvent],
    pedals: &[crate::common::PedalEvent],
    has_pedal: bool,
    model_output_size: i32,
    start_sample: usize,
    sample_rate: u32,
    samples_per_window: usize,
    num_frames_with_backing_samples: i32,
    duration_per_frame: f64,
) -> Vec<Vec<f32>> {
    let num_frames = model_output_size.max(0) as usize;
    let grid = SampleWindowGrid::new(start_sample, sample_rate, samples_per_window, num_frames);
    convert_notes_and_pedals_to_frame_events_with_grid(
        notes,
        pedals,
        has_pedal,
        grid,
        num_frames_with_backing_samples,
        duration_per_frame,
    )
}

fn convert_notes_and_pedals_to_frame_events_with_grid(
    notes: &[NoteEvent],
    pedals: &[crate::common::PedalEvent],
    has_pedal: bool,
    grid: SampleWindowGrid,
    num_frames_with_backing_samples: i32,
    duration_per_frame: f64,
) -> Vec<Vec<f32>> {
    let valid_frames = (num_frames_with_backing_samples.max(0) as usize).min(grid.num_frames);
    build_factored_frame_targets_at_sample_grid(
        notes,
        pedals,
        has_pedal,
        duration_per_frame,
        valid_frames,
        grid,
    )
}

/// Deterministically sample a random training window `(start_sample, samples_to_copy)`
/// from `(crop_seed, clip_idx, split_idx)` via SHA-256, matching Python
/// `audio_to_midi_dataset.derive_crop_start_sample` bit-for-bit across thread counts.
///
/// Draws a signed offset uniformly from `[-half_window, +half_window]` around
/// `anchor = min(split_idx * samples_per_window, total_samples - samples_per_window)`
/// and clamps `anchor + offset` to `[0, total_samples - samples_per_window]` so:
/// - interior splits remain 100% continuous uniform across `2 * half_window + 1` offsets, and
/// - first/last splits visit exact clip-start (`0`) / clip-end (`max_start`) ~50% of visits and
///   explore shifted offsets/STFT phases the other ~50%, preventing clip-edge starvation.
fn derive_crop_start_sample(
    crop_seed: u64,
    clip_idx: usize,
    split_idx: usize,
    num_samples: usize,
    samples_per_window: usize,
) -> (usize, usize) {
    if samples_per_window == 0 || num_samples <= samples_per_window {
        return (0, num_samples);
    }
    let base_start = split_idx.saturating_mul(samples_per_window);
    let max_start = num_samples - samples_per_window;
    let half_window = samples_per_window / 2;
    let anchor = base_start.min(max_start);
    let span = (2 * half_window + 1) as u64;
    if span <= 1 {
        return (anchor.min(max_start), samples_per_window);
    }

    let mut hasher = Sha256::new();
    hasher.update(crop_seed.to_le_bytes());
    hasher.update((clip_idx as u64).to_le_bytes());
    hasher.update((split_idx as u64).to_le_bytes());
    let digest = hasher.finalize();

    let span_u128 = span as u128;
    let limit = (1u128 << 64) - ((1u128 << 64) % span_u128);
    let mut chosen_mod: Option<u64> = None;
    for chunk in digest.chunks_exact(8) {
        let word = u64::from_le_bytes(chunk.try_into().unwrap());
        if (word as u128) < limit {
            chosen_mod = Some(word % span);
            break;
        }
    }
    let raw_mod = chosen_mod.unwrap_or_else(|| {
        let fallback = u64::from_le_bytes(digest[..8].try_into().unwrap());
        fallback % span
    });
    let signed_offset = (raw_mod as i128) - (half_window as i128);
    let shifted = (anchor as i128) + signed_offset;
    let clamped = shifted.clamp(0, max_start as i128) as usize;
    (clamped, samples_per_window)
}

#[cfg(test)]
fn convert_to_frame_events(
    parsed: &ParsedTrackEvents,
    model_output_size: i32,
    start_frame: i32,
    num_frames_with_backing_samples: i32,
    duration_per_frame: f64,
) -> Vec<Vec<f32>> {
    convert_notes_and_pedals_to_frame_events(
        &parsed.notes,
        &parsed.pedals,
        parsed.has_pedal,
        model_output_size,
        start_frame,
        num_frames_with_backing_samples,
        duration_per_frame,
    )
}

struct EventsAndAudio {
    samples: Vec<(Vec<f32>, Vec<f32>)>,
    events: Vec<Vec<Vec<f32>>>,
    sample_names: Vec<String>,
}

fn get_events_from_file_sync(path: &str) -> Result<ParsedTrackEvents, std::io::Error> {
    let contents = std::fs::read_to_string(path)?;
    let pedal_path = Path::new(path).with_extension("pedal.csv");
    let pedal_contents = std::fs::read_to_string(&pedal_path).ok();
    Ok(parse_events_csv_str(&contents, pedal_contents.as_deref()))
}

#[derive(Debug, Clone, Copy)]
struct PreWindowTuningJitter {
    probability: f64,
    max_cents: f64,
    aug_seed: u64,
    batch_clips_hash: u64,
}

const TUNING_JITTER_DEFAULT_MAX_CENTS: f64 = 30.0;
const TUNING_JITTER_DOMAIN_TAG: &[u8; 20] = b"a2m_tuning_jitter_v1";

fn sha256_strings_u64(items: &[String]) -> u64 {
    let mut hasher = Sha256::new();
    for s in items {
        hasher.update(s.as_bytes());
        hasher.update([0u8]);
    }
    let digest = hasher.finalize();
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

fn derive_bouncer_window_jitter_seed(
    aug_seed: u64,
    batch_clips_hash: u64,
    clip_idx: usize,
    split_idx: usize,
    sample_file_name: &str,
) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"a2m_bouncer_jitter_seed_v1");
    hasher.update(aug_seed.to_le_bytes());
    hasher.update(batch_clips_hash.to_le_bytes());
    hasher.update((clip_idx as u64).to_le_bytes());
    hasher.update((split_idx as u64).to_le_bytes());
    hasher.update(sample_file_name.as_bytes());
    let digest = hasher.finalize();
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

/// Deterministically draw an optional pitch-shift resampling `ratio = 2^(cents / 1200)`
/// (`cents` uniform in `[-min(max_cents, 49), +min(max_cents, 49)]`) from `jitter_seed` via SHA-256.
///
/// Matches Python `labels.sample_tuning_jitter_ratio` bit-for-bit and returns `None` when not
/// triggered (`u >= probability`), disabled (`probability <= 0`), or within `1e-9` of `1.0`.
fn sample_tuning_jitter_ratio_from_seed(
    jitter_seed: u64,
    tuning_jitter_probability: f64,
    max_cents: f64,
) -> Option<f64> {
    if !tuning_jitter_probability.is_finite()
        || tuning_jitter_probability <= 0.0
        || !max_cents.is_finite()
        || max_cents <= 0.0
    {
        return None;
    }
    let mut hasher = Sha256::new();
    hasher.update(TUNING_JITTER_DOMAIN_TAG);
    hasher.update(jitter_seed.to_le_bytes());
    let digest = hasher.finalize();

    let w0 = u64::from_le_bytes(digest[0..8].try_into().unwrap());
    let u_prob = ((w0 >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    if u_prob >= tuning_jitter_probability {
        return None;
    }

    let w1 = u64::from_le_bytes(digest[8..16].try_into().unwrap());
    let u_unit = ((w1 >> 11) as f64) * (1.0 / (((1u64 << 53) - 1) as f64));
    let cents_clamped = max_cents.min(49.0);
    let cents = -cents_clamped + (2.0 * cents_clamped) * u_unit;
    let ratio = 2.0f64.powf(cents / 1200.0);
    if !ratio.is_finite() || ratio <= 0.0 || (ratio - 1.0).abs() < 1e-9 {
        None
    } else {
        Some(ratio)
    }
}

/// Domain-separated RNG stream for standalone raw-array `tuning_jitter_sample` calls so tuning
/// jitter never consumes draws from `sample_rng` (preserving phone-mic / reverb / EQ streams).
#[inline]
fn derive_tuning_jitter_rng(seed: u64) -> StdRng {
    let mixed = seed
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        .rotate_left(29)
        ^ 0x7041_4731_77E2_0096;
    StdRng::seed_from_u64(mixed)
}

/// Compute valid output frames `V = min(T, ceil(A * T / (r * N)))` from actual available source
/// samples `avail_src` (`A`), excluding sinc filter context taps and enforcing the resampler's
/// exact source-position inequality `(f * N / T) * r < A` against floating-point ceiling overshoot.
#[inline]
fn compute_jittered_backing_frames(
    avail_src: usize,
    samples_per_window: usize,
    num_frames: usize,
    ratio: f64,
) -> usize {
    if avail_src == 0 || samples_per_window == 0 || num_frames == 0 {
        return 0;
    }
    if ratio == 1.0 {
        let num = (avail_src as u128) * (num_frames as u128) + (samples_per_window as u128) - 1;
        return ((num / (samples_per_window as u128)) as usize).min(num_frames);
    }
    let avail_f = avail_src as f64;
    let nf_f = num_frames as f64;
    let exact_frames =
        (((avail_src as u128) * (num_frames as u128)) as f64) / ((samples_per_window as f64) * ratio);
    let mut v = (exact_frames.ceil() as usize).min(num_frames);
    while v > 0
        && (((((v - 1) as u128) * (samples_per_window as u128)) as f64) / nf_f) * ratio >= avail_f
    {
        v -= 1;
    }
    while v < num_frames
        && ((((v as u128) * (samples_per_window as u128)) as f64) / nf_f) * ratio < avail_f
    {
        v += 1;
    }
    v
}

/// Resolve `(eff_start_sample, avail_src, valid_frames, pre_offset, read_after)` for a jittered
/// window, matching Python `labels.resolve_jittered_window_bounds`.
#[inline]
fn resolve_jittered_window_bounds(
    raw_start_sample: usize,
    total_samples: usize,
    samples_per_window: usize,
    num_frames: usize,
    ratio: f64,
) -> (usize, usize, usize, usize, usize) {
    let needed_span = ((samples_per_window as f64) * ratio).ceil() as usize;
    let eff_start_sample = if ratio > 1.0
        && raw_start_sample + samples_per_window <= total_samples
        && raw_start_sample + needed_span > total_samples
    {
        if total_samples >= needed_span {
            raw_start_sample.min(total_samples - needed_span)
        } else {
            0
        }
    } else {
        raw_start_sample
    };
    let avail_src = total_samples.saturating_sub(eff_start_sample);
    let valid_frames =
        compute_jittered_backing_frames(avail_src, samples_per_window, num_frames, ratio);
    let pre_offset = eff_start_sample.min(SINC_HALF_WIDTH - 1);
    let post_with_guard = if samples_per_window == 0 {
        0
    } else {
        (((samples_per_model_last(samples_per_window)) as f64) * ratio).floor() as usize
            + 1
            + SINC_HALF_WIDTH
    };
    let read_after = avail_src.min(post_with_guard);
    (eff_start_sample, avail_src, valid_frames, pre_offset, read_after)
}

#[inline]
const fn samples_per_model_last(samples_per_window: usize) -> usize {
    samples_per_window.saturating_sub(1)
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
fn build_windowed_events_and_audio_with_clip_counts(
    sample_files: &[String],
    audio_samples: &[(Vec<f32>, Vec<f32>)],
    events: &[ParsedTrackEvents],
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    apply_sustain: bool,
    include_finger_release: bool,
    random_crop_seed: Option<u64>,
) -> (EventsAndAudio, Vec<usize>) {
    build_windowed_events_and_audio_with_clip_counts_and_jitter(
        sample_files,
        audio_samples,
        events,
        sample_rate,
        model_duration,
        num_model_outputs,
        apply_sustain,
        include_finger_release,
        random_crop_seed,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_windowed_events_and_audio_with_clip_counts_and_jitter(
    sample_files: &[String],
    audio_samples: &[(Vec<f32>, Vec<f32>)],
    events: &[ParsedTrackEvents],
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    apply_sustain: bool,
    include_finger_release: bool,
    random_crop_seed: Option<u64>,
    pre_tuning_jitter: Option<PreWindowTuningJitter>,
) -> (EventsAndAudio, Vec<usize>) {
    let duration_per_frame = model_duration / num_model_outputs as f64;
    let samples_per_model_call = (sample_rate as f64 * model_duration) as usize;
    let num_frames_usize = num_model_outputs.max(0) as usize;
    debug!(
        "Event frame count {}, max_duration = {}, dpf = {}",
        num_model_outputs, model_duration, duration_per_frame
    );

    let per_clip: Vec<(Vec<(Vec<f32>, Vec<f32>)>, Vec<Vec<Vec<f32>>>, Vec<String>)> = events
        .par_iter()
        .zip(audio_samples.par_iter())
        .zip(sample_files.par_iter())
        .enumerate()
        .map(|(clip_idx, ((events, samples), sample_file_name))| {
            // Apply sustain extension once across the full piece in source time before slicing
            // or pitch-jittering into windows, matching `ParsedMidi.sustain_extended_label_notes()`.
            let extended_notes = if apply_sustain {
                Some(events.sustain_extended_notes())
            } else {
                None
            };
            let active_notes = extended_notes.as_deref().unwrap_or(&events.notes);
            let need_separate_raw =
                include_finger_release && apply_sustain && !events.pedals.is_empty();

            let (left_samples, right_samples) = samples;
            let num_samples = left_samples.len().min(right_samples.len());
            let num_splits = if samples_per_model_call == 0 {
                0
            } else {
                ((num_samples as f64) / samples_per_model_call as f64).ceil() as usize
            };

            let mut sample_splits = Vec::with_capacity(num_splits);
            let mut event_splits = Vec::with_capacity(num_splits);
            let mut sample_name_split = Vec::with_capacity(num_splits);
            for split in 0..num_splits {
                let base_start_sample = split * samples_per_model_call;
                let base_samples_to_copy =
                    samples_per_model_call.min(num_samples - base_start_sample);
                // Only include it if we have more than half of the samples so we do not train on too much silence
                if base_samples_to_copy <= samples_per_model_call / 2 {
                    continue;
                }
                let (raw_start_sample, samples_to_copy) = match random_crop_seed {
                    Some(crop_seed) => derive_crop_start_sample(
                        crop_seed,
                        clip_idx,
                        split,
                        num_samples,
                        samples_per_model_call,
                    ),
                    None => (base_start_sample, base_samples_to_copy),
                };

                let jitter_ratio = pre_tuning_jitter.and_then(|tj| {
                    let j_seed = derive_bouncer_window_jitter_seed(
                        tj.aug_seed,
                        tj.batch_clips_hash,
                        clip_idx,
                        split,
                        sample_file_name,
                    );
                    sample_tuning_jitter_ratio_from_seed(j_seed, tj.probability, tj.max_cents)
                });

                if let Some(ratio) = jitter_ratio {
                    let (start_sample, avail_src, valid_frames, pre_offset, read_after) =
                        resolve_jittered_window_bounds(
                            raw_start_sample,
                            num_samples,
                            samples_per_model_call,
                            num_frames_usize,
                            ratio,
                        );
                    let grid = SampleWindowGrid::new(
                        start_sample,
                        sample_rate,
                        samples_per_model_call,
                        num_frames_usize,
                    )
                    .with_tuning_jitter(ratio, Some(start_sample + avail_src));

                    let mut frame_events = convert_notes_and_pedals_to_frame_events_with_grid(
                        active_notes,
                        &events.pedals,
                        events.has_pedal,
                        grid,
                        valid_frames as i32,
                        duration_per_frame,
                    );
                    if include_finger_release {
                        if need_separate_raw {
                            let raw_events = convert_notes_and_pedals_to_frame_events_with_grid(
                                &events.notes,
                                &events.pedals,
                                events.has_pedal,
                                grid,
                                valid_frames as i32,
                                duration_per_frame,
                            );
                            for (dst, raw) in frame_events.iter_mut().zip(raw_events.iter()) {
                                dst.reserve(2 * NUM_PIANO_KEYS);
                                dst.extend_from_slice(&raw[OFFSET_OFFSET..FRAME_OFFSET]);
                                dst.extend_from_slice(&raw[FRAME_OFFSET..VELOCITY_OFFSET]);
                            }
                        } else {
                            for dst in frame_events.iter_mut() {
                                let mut aux = Vec::with_capacity(2 * NUM_PIANO_KEYS);
                                aux.extend_from_slice(&dst[OFFSET_OFFSET..FRAME_OFFSET]);
                                aux.extend_from_slice(&dst[FRAME_OFFSET..VELOCITY_OFFSET]);
                                dst.extend_from_slice(&aux);
                            }
                        }
                    }

                    let slice_start = start_sample - pre_offset;
                    let slice_end = start_sample + read_after;
                    let (split_samples_left, split_samples_right) =
                        resample_tuning_jitter_stereo_window(
                            &left_samples[slice_start..slice_end],
                            &right_samples[slice_start..slice_end],
                            pre_offset,
                            avail_src,
                            samples_per_model_call,
                            ratio,
                        );

                    sample_splits.push((split_samples_left, split_samples_right));
                    event_splits.push(frame_events);
                    sample_name_split.push(format!("{}+{}", sample_file_name, split));
                    continue;
                }

                let start_sample = raw_start_sample;
                let num_frames_u128 = num_model_outputs.max(0) as u128;
                let spw_u128 = samples_per_model_call as u128;
                let num_frames_with_backing_samples = if samples_to_copy == 0 || spw_u128 == 0 {
                    0
                } else {
                    (((samples_to_copy as u128) * num_frames_u128 + spw_u128 - 1) / spw_u128)
                        .min(num_frames_u128) as i32
                };
                debug![
                    "Copying {} samples starting at {} for split {}",
                    samples_to_copy, start_sample, split
                ];

                let mut frame_events = if random_crop_seed.is_some() {
                    convert_notes_and_pedals_to_frame_events_at_sample_grid(
                        active_notes,
                        &events.pedals,
                        events.has_pedal,
                        num_model_outputs,
                        start_sample,
                        sample_rate,
                        samples_per_model_call,
                        num_frames_with_backing_samples,
                        duration_per_frame,
                    )
                } else {
                    let start_frame = (split as i32) * num_model_outputs;
                    convert_notes_and_pedals_to_frame_events(
                        active_notes,
                        &events.pedals,
                        events.has_pedal,
                        num_model_outputs,
                        start_frame,
                        num_frames_with_backing_samples,
                        duration_per_frame,
                    )
                };
                if include_finger_release {
                    if need_separate_raw {
                        let raw_events = if random_crop_seed.is_some() {
                            convert_notes_and_pedals_to_frame_events_at_sample_grid(
                                &events.notes,
                                &events.pedals,
                                events.has_pedal,
                                num_model_outputs,
                                start_sample,
                                sample_rate,
                                samples_per_model_call,
                                num_frames_with_backing_samples,
                                duration_per_frame,
                            )
                        } else {
                            let start_frame = (split as i32) * num_model_outputs;
                            convert_notes_and_pedals_to_frame_events(
                                &events.notes,
                                &events.pedals,
                                events.has_pedal,
                                num_model_outputs,
                                start_frame,
                                num_frames_with_backing_samples,
                                duration_per_frame,
                            )
                        };
                        for (dst, raw) in frame_events.iter_mut().zip(raw_events.iter()) {
                            dst.reserve(2 * NUM_PIANO_KEYS);
                            dst.extend_from_slice(&raw[OFFSET_OFFSET..FRAME_OFFSET]);
                            dst.extend_from_slice(&raw[FRAME_OFFSET..VELOCITY_OFFSET]);
                        }
                    } else {
                        for dst in frame_events.iter_mut() {
                            let mut aux = Vec::with_capacity(2 * NUM_PIANO_KEYS);
                            aux.extend_from_slice(&dst[OFFSET_OFFSET..FRAME_OFFSET]);
                            aux.extend_from_slice(&dst[FRAME_OFFSET..VELOCITY_OFFSET]);
                            dst.extend_from_slice(&aux);
                        }
                    }
                }
                let mut split_samples_left = vec![0.0f32; samples_per_model_call];
                let mut split_samples_right = vec![0.0f32; samples_per_model_call];
                split_samples_left[..samples_to_copy]
                    .copy_from_slice(&left_samples[start_sample..start_sample + samples_to_copy]);
                split_samples_right[..samples_to_copy]
                    .copy_from_slice(&right_samples[start_sample..start_sample + samples_to_copy]);

                sample_splits.push((split_samples_left, split_samples_right));
                event_splits.push(frame_events);
                sample_name_split.push(format!["{}+{}", sample_file_name, split]);
            }

            (sample_splits, event_splits, sample_name_split)
        })
        .collect();

    let total_windows: usize = per_clip.iter().map(|(s, _, _)| s.len()).sum();
    let mut all_samples = Vec::with_capacity(total_windows);
    let mut all_events = Vec::with_capacity(total_windows);
    let mut all_names = Vec::with_capacity(total_windows);
    let mut clip_window_counts = Vec::with_capacity(per_clip.len());
    for (s, e, n) in per_clip {
        clip_window_counts.push(s.len());
        all_samples.extend(s);
        all_events.extend(e);
        all_names.extend(n);
    }

    (
        EventsAndAudio {
            samples: all_samples,
            events: all_events,
            sample_names: all_names,
        },
        clip_window_counts,
    )
}

#[cfg(test)]
fn build_windowed_events_and_audio(
    sample_files: &[String],
    audio_samples: &[(Vec<f32>, Vec<f32>)],
    events: &[ParsedTrackEvents],
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    apply_sustain: bool,
    include_finger_release: bool,
) -> EventsAndAudio {
    build_windowed_events_and_audio_with_clip_counts_and_jitter(
        sample_files,
        audio_samples,
        events,
        sample_rate,
        model_duration,
        num_model_outputs,
        apply_sustain,
        include_finger_release,
        None,
        None,
    )
    .0
}

fn expand_clip_mask_to_windows(
    clip_mask: Option<&[bool]>,
    clip_window_counts: &[usize],
) -> Result<Option<Vec<bool>>, String> {
    let Some(mask) = clip_mask else {
        return Ok(None);
    };
    if mask.len() != clip_window_counts.len() {
        return Err(format!(
            "farfield_positive_mask length {} does not match sample_names length {}",
            mask.len(),
            clip_window_counts.len()
        ));
    }
    let total: usize = clip_window_counts.iter().sum();
    let mut expanded = Vec::with_capacity(total);
    for (&eligible, &count) in mask.iter().zip(clip_window_counts.iter()) {
        expanded.extend(std::iter::repeat(eligible).take(count));
    }
    Ok(Some(expanded))
}

#[allow(clippy::too_many_arguments)]
fn load_events_and_audio_rust_with_crop(
    sample_files: &[String],
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    apply_sustain: bool,
    include_finger_release: bool,
    random_crop_seed: Option<u64>,
    pre_tuning_jitter: Option<PreWindowTuningJitter>,
) -> Result<(EventsAndAudio, Vec<usize>), String> {
    let pairs: Result<Vec<((Vec<f32>, Vec<f32>), ParsedTrackEvents)>, String> = sample_files
        .par_iter()
        .map(|sample_file| {
            let audio_filename = resolve_audio_samples(sample_file)?;
            let audio = load_audio_sample(&audio_filename, sample_rate)
                .map_err(|err| format!("Failed reading audio '{}': {}", audio_filename, err))?;
            let event_filename = format!("{}.csv", sample_file);
            let parsed = get_events_from_file_sync(&event_filename)
                .map_err(|e| format!("Failed reading events CSV '{}': {}", event_filename, e))?;
            Ok((audio, parsed))
        })
        .collect();

    let pairs = pairs?;
    let mut audio_samples = Vec::with_capacity(pairs.len());
    let mut events = Vec::with_capacity(pairs.len());
    for (audio, ev) in pairs {
        audio_samples.push(audio);
        events.push(ev);
    }

    Ok(build_windowed_events_and_audio_with_clip_counts_and_jitter(
        sample_files,
        &audio_samples,
        &events,
        sample_rate,
        model_duration,
        num_model_outputs,
        apply_sustain,
        include_finger_release,
        random_crop_seed,
        pre_tuning_jitter,
    ))
}

#[cfg(test)]
fn load_events_and_audio_rust(
    sample_files: &[String],
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    apply_sustain: bool,
    include_finger_release: bool,
) -> Result<(EventsAndAudio, Vec<usize>), String> {
    load_events_and_audio_rust_with_crop(
        sample_files,
        sample_rate,
        model_duration,
        num_model_outputs,
        apply_sustain,
        include_finger_release,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_events_and_preloaded_audio_rust(
    sample_files: &[String],
    raw_audio: Vec<(Vec<f32>, Vec<f32>)>,
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    apply_sustain: bool,
    include_finger_release: bool,
    random_crop_seed: Option<u64>,
    pre_tuning_jitter: Option<PreWindowTuningJitter>,
) -> Result<(EventsAndAudio, Vec<usize>), String> {
    if sample_files.len() != raw_audio.len() {
        return Err(format!(
            "preloaded_audio length {} does not match sample_names length {}",
            raw_audio.len(),
            sample_files.len()
        ));
    }

    let pairs: Result<Vec<((Vec<f32>, Vec<f32>), ParsedTrackEvents)>, String> = sample_files
        .par_iter()
        .zip(raw_audio.into_par_iter())
        .map(|(sample_file, (raw_l, raw_r))| {
            // Apply the exact same stereo RMS normalization + f16 quantization as load_audio_sample
            let (norm_l_f16, norm_r_f16) = normalize_stereo_samples(&raw_l, &raw_r);
            let norm_l: Vec<f32> = norm_l_f16.into_iter().map(|s| s.to_f32()).collect();
            let norm_r: Vec<f32> = norm_r_f16.into_iter().map(|s| s.to_f32()).collect();

            let event_filename = format!("{}.csv", sample_file);
            let parsed = get_events_from_file_sync(&event_filename)
                .map_err(|e| format!("Failed reading events CSV '{}': {}", event_filename, e))?;
            Ok(((norm_l, norm_r), parsed))
        })
        .collect();

    let pairs = pairs?;
    let mut audio_samples = Vec::with_capacity(pairs.len());
    let mut events = Vec::with_capacity(pairs.len());
    for (audio, ev) in pairs {
        audio_samples.push(audio);
        events.push(ev);
    }

    Ok(build_windowed_events_and_audio_with_clip_counts_and_jitter(
        sample_files,
        &audio_samples,
        &events,
        sample_rate,
        model_duration,
        num_model_outputs,
        apply_sustain,
        include_finger_release,
        random_crop_seed,
        pre_tuning_jitter,
    ))
}

fn pack_events_and_audio_arrays(
    events_and_audio: &EventsAndAudio,
    samples_per_window: usize,
    num_frames: usize,
    vocab_size: usize,
) -> (Array3<f32>, Array3<f32>) {
    let batch = events_and_audio.samples.len();
    if batch == 0 {
        return (
            Array3::<f32>::zeros((0, 2, samples_per_window)),
            Array3::<f32>::zeros((0, num_frames, vocab_size)),
        );
    }
    let mut audio_out = Array3::<f32>::zeros((batch, 2, samples_per_window));
    let mut events_out = Array3::<f32>::zeros((batch, num_frames, vocab_size));

    let audio_stride = 2 * samples_per_window;
    if audio_stride > 0 {
        if let Some(audio_dst) = audio_out.as_slice_mut() {
            audio_dst
                .par_chunks_mut(audio_stride)
                .enumerate()
                .for_each(|(b, dst)| {
                    let (ref left, ref right) = events_and_audio.samples[b];
                    dst[..samples_per_window].copy_from_slice(&left[..samples_per_window]);
                    dst[samples_per_window..audio_stride].copy_from_slice(&right[..samples_per_window]);
                });
        }
    }
    let events_stride = num_frames * vocab_size;
    if events_stride > 0 {
        if let Some(events_dst) = events_out.as_slice_mut() {
            events_dst
                .par_chunks_mut(events_stride)
                .enumerate()
                .for_each(|(b, dst)| {
                    let item_events = &events_and_audio.events[b];
                    for f in 0..num_frames {
                        let start = f * vocab_size;
                        dst[start..start + vocab_size].copy_from_slice(&item_events[f][..vocab_size]);
                    }
                });
        }
    }
    (audio_out, events_out)
}

fn audio_and_samples_to_python(py: Python, events_and_audio: EventsAndAudio) -> PyResult<(Py<PyList>, Py<PyList>, Py<PyList>)> {
    let mut audio_results = vec![];
    let mut events_by_frame_results = vec![];
    let mut sample_name_results = vec![];
    let (all_audio_samples, events_by_frame, sample_names) = (events_and_audio.samples, events_and_audio.events, events_and_audio.sample_names);
    let iter = all_audio_samples.into_iter()
        .zip(events_by_frame.into_iter())
        .zip(sample_names.into_iter())
        .map(|(((a, b), c), d)| (a, b, c, d));
    for (left_samples, right_samples, events_by_frame, sample_name) in iter {
        let samples_vec = vec![left_samples, right_samples];
        let audio_array = PyArray2::from_vec2(py, &samples_vec)?.unbind();
        audio_results.push(audio_array);

        let converted_events_by_frame: Py<PyArray2<f32>> = PyArray2::from_vec2(py, &events_by_frame)?.unbind();
        events_by_frame_results.push(converted_events_by_frame);

        sample_name_results.push(sample_name);
    }
    Ok((
        PyList::new(py, &audio_results)?.unbind(),
        PyList::new(py, &events_by_frame_results)?.unbind(),
        PyList::new(py, &sample_name_results)?.unbind(),
    ))
}

fn is_stereo_eligible(
    idx: usize,
    is_mono: Option<&[bool]>,
    allow_stereo_augment_on_mono: bool,
) -> bool {
    if allow_stereo_augment_on_mono {
        return true;
    }
    !is_mono.and_then(|flags| flags.get(idx).copied()).unwrap_or(false)
}

fn channel_switch_sample(
    sample: &mut (Vec<f32>, Vec<f32>),
    channel_switch_probability: f64,
    stereo_eligible: bool,
    rng: &mut impl Rng,
) {
    if channel_switch_probability <= 0.0 || !stereo_eligible {
        return;
    }
    if rng.gen::<f64>() >= channel_switch_probability {
        return;
    }
    std::mem::swap(&mut sample.0, &mut sample.1);
}

fn mono_fold_sample(
    sample: &mut (Vec<f32>, Vec<f32>),
    mono_fold_probability: f64,
    stereo_eligible: bool,
    rng: &mut impl Rng,
) {
    if mono_fold_probability <= 0.0 || !mono_fold_probability.is_finite() || !stereo_eligible {
        return;
    }
    if rng.gen::<f64>() >= mono_fold_probability {
        return;
    }
    let n = sample.0.len().min(sample.1.len());
    if n == 0 {
        return;
    }
    let orig_rms = stereo_rms(&sample.0[..n], &sample.1[..n]);
    let orig_peak = stereo_peak(&sample.0[..n], &sample.1[..n]);
    let mut mono = Vec::with_capacity(n);
    let mut mono_sq_sum = 0.0f64;
    for i in 0..n {
        let m = 0.5f32 * (sample.0[i] + sample.1[i]);
        let m_f64 = m as f64;
        mono_sq_sum += m_f64 * m_f64;
        mono.push(m);
    }
    let mono_rms = (mono_sq_sum / (n as f64)).sqrt();
    // Guard against anti-phase stereo collapsing non-quiet labeled audio to silence.
    if orig_rms > 1e-6 && mono_rms <= 0.1 * orig_rms {
        return;
    }
    sample.0[..n].copy_from_slice(&mono);
    sample.1[..n].copy_from_slice(&mono);
    let max_peak = orig_peak.max(1.0);
    match_rms_and_guard_peak(&mut sample.0[..n], &mut sample.1[..n], orig_rms, max_peak);
}

fn pan_sample(
    sample: &mut (Vec<f32>, Vec<f32>),
    pan_probability: f64,
    stereo_eligible: bool,
    rng: &mut impl Rng,
) {
    if pan_probability <= 0.0 || !stereo_eligible {
        return;
    }
    if rng.gen::<f64>() >= pan_probability {
        return;
    }

    let eps = 0.01;
    let (ref mut left_channel, ref mut right_channel) = sample;
    let left_channel_empty = left_channel.iter().all(|s| s.abs() < eps);
    let right_channel_empty = right_channel.iter().all(|s| s.abs() < eps);
    if left_channel_empty || right_channel_empty {
        // Skip panning as we only have one channel playing, and this would
        // be mixed properly by the gain/channel swap transformations
        return;
    }

    let pan_factor: f32 = Uniform::from(0.0f32..1.0f32).sample(rng);
    let left_gain = (2.0 * (1.0 - pan_factor)).min(1.0);
    let right_gain = (2.0 * pan_factor).min(1.0);

    for i in 0..left_channel.len() {
        left_channel[i] *= left_gain;
        right_channel[i] *= right_gain;
    }
}

fn gain_sample(
    idx: usize,
    sample: &mut (Vec<f32>, Vec<f32>),
    gain_probability: f64,
    gain_max_db: f64,
    rng: &mut impl Rng,
) {
    if gain_probability <= 0.0 || !gain_max_db.is_finite() || gain_max_db <= 0.0 {
        return;
    }
    if rng.gen::<f64>() >= gain_probability {
        return;
    }
    let gain_db = Uniform::new_inclusive(-gain_max_db, gain_max_db).sample(rng);
    let gain = 10.0f64.powf(gain_db / 20.0) as f32;
    debug!["Gain adjustment for {}: {:.2} dB (scale={:.4})", idx, gain_db, gain];

    let (ref mut left_channel, ref mut right_channel) = sample;
    for i in 0..left_channel.len() {
        left_channel[i] *= gain;
        right_channel[i] *= gain;
    }
}

fn mono_downmix_rms(left: &[f32], right: &[f32]) -> f64 {
    let n = left.len().min(right.len());
    if n == 0 {
        return 0.0;
    }
    let sum_sq: f64 = left[..n]
        .iter()
        .zip(right[..n].iter())
        .map(|(&l, &r)| {
            let m = 0.5 * ((l as f64) + (r as f64));
            m * m
        })
        .sum();
    (sum_sq / (n as f64)).sqrt()
}

fn noise_sample(idx: usize, sample: &mut (Vec<f32>, Vec<f32>), noise_probability: f64, rng: &mut impl Rng) {
    if noise_probability <= 0.0 {
        return;
    }
    if rng.gen::<f64>() >= noise_probability {
        return;
    }
    let rms = mono_downmix_rms(&sample.0, &sample.1);
    let snr_db = Uniform::new_inclusive(25.0f64, 40.0f64).sample(rng);
    let sigma = (rms.max(1e-4) * 10.0f64.powf(-snr_db / 20.0)) as f32;
    if !(sigma > 0.0 && sigma.is_finite()) {
        return;
    }
    let noise_distr = Normal::new(0.0f32, sigma).unwrap();
    debug!["Adding SNR-referenced noise for {} (rms={:.5}, snr_db={:.2}, sigma={:.6})", idx, rms, snr_db, sigma];

    let (ref mut left_channel, ref mut right_channel) = sample;
    for i in 0..left_channel.len() {
        left_channel[i] += noise_distr.sample(rng);
        right_channel[i] += noise_distr.sample(rng);
    }
}

fn stereo_rms(left: &[f32], right: &[f32]) -> f64 {
    let n = left.len().min(right.len());
    if n == 0 {
        return 0.0;
    }
    let sum_sq: f64 = left[..n]
        .iter()
        .zip(right[..n].iter())
        .map(|(&l, &r)| (l as f64) * (l as f64) + (r as f64) * (r as f64))
        .sum();
    (sum_sq / (2 * n) as f64).sqrt()
}

fn stereo_peak(left: &[f32], right: &[f32]) -> f32 {
    let lp = left.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let rp = right.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    lp.max(rp)
}

/// Preserve input loudness and guard against clipping/non-finite samples after filtering or reverb.
fn match_rms_and_guard_peak(left: &mut [f32], right: &mut [f32], target_rms: f64, max_allowed_peak: f32) {
    for s in left.iter_mut().chain(right.iter_mut()) {
        if !s.is_finite() {
            *s = 0.0;
        }
    }
    let out_rms = stereo_rms(left, right);
    if target_rms > 1e-6 && out_rms > 1e-6 {
        let scale = (target_rms / out_rms) as f32;
        for s in left.iter_mut().chain(right.iter_mut()) {
            *s *= scale;
        }
    }
    let peak = stereo_peak(left, right);
    if peak > max_allowed_peak && max_allowed_peak > 0.0 {
        let scale = max_allowed_peak / peak;
        for s in left.iter_mut().chain(right.iter_mut()) {
            *s *= scale;
        }
    }
}

const SINC_HALF_WIDTH: usize = 4;
const SINC_NUM_TAPS: usize = SINC_HALF_WIDTH * 2; // 8 taps
const SINC_LUT_STEPS_PER_UNIT: usize = 1024;
const SINC_LUT_LEN: usize = SINC_HALF_WIDTH * SINC_LUT_STEPS_PER_UNIT + 1; // 4097 entries covering [0, 4]
const UNIT_KERNEL_PHASES: usize = 1024;
const CUTOFF_KERNEL_PHASES: usize = 512;

struct SincLut {
    sinc_table: Vec<f32>,
    hann_table: Vec<f32>,
    unit_kernel: Vec<[f32; SINC_NUM_TAPS]>,
}

impl SincLut {
    fn new() -> Self {
        let mut sinc_table = Vec::with_capacity(SINC_LUT_LEN);
        let mut hann_table = Vec::with_capacity(SINC_LUT_LEN);
        let inv_scale = 1.0 / (SINC_LUT_STEPS_PER_UNIT as f64);
        let half_w = SINC_HALF_WIDTH as f64;
        for idx in 0..SINC_LUT_LEN {
            let u = (idx as f64) * inv_scale;
            let sinc_val = if u < 1e-12 {
                1.0
            } else {
                let pu = PI * u;
                pu.sin() / pu
            };
            let hann_val = 0.5 * (1.0 + (PI * u / half_w).cos());
            sinc_table.push(sinc_val as f32);
            hann_table.push(hann_val as f32);
        }

        // Precompute exact normalized 8-tap Hann-windowed sinc weights for cutoff == 1.0 (ratio <= 1.0)
        let mut unit_kernel = Vec::with_capacity(UNIT_KERNEL_PHASES + 1);
        for p in 0..=UNIT_KERNEL_PHASES {
            let frac = (p as f64) / (UNIT_KERNEL_PHASES as f64);
            let mut weights = [0.0f64; SINC_NUM_TAPS];
            let mut sum = 0.0f64;
            for t in 0..SINC_NUM_TAPS {
                let x = frac + ((SINC_HALF_WIDTH as isize - 1 - t as isize) as f64);
                let ax = x.abs();
                let w = if ax >= half_w {
                    0.0
                } else {
                    let sinc = if ax < 1e-12 {
                        1.0
                    } else {
                        (PI * x).sin() / (PI * x)
                    };
                    let win = 0.5 * (1.0 + (PI * x / half_w).cos());
                    sinc * win
                };
                weights[t] = w;
                sum += w;
            }
            let inv_sum = if sum.abs() > 1e-12 { 1.0 / sum } else { 0.0 };
            let mut row = [0.0f32; SINC_NUM_TAPS];
            for t in 0..SINC_NUM_TAPS {
                row[t] = (weights[t] * inv_sum) as f32;
            }
            unit_kernel.push(row);
        }

        Self {
            sinc_table,
            hann_table,
            unit_kernel,
        }
    }

    #[inline(always)]
    fn lookup_table(table: &[f32], u: f64) -> f64 {
        let scaled = u * (SINC_LUT_STEPS_PER_UNIT as f64);
        let max_idx = SINC_LUT_LEN - 2;
        if scaled <= 0.0 {
            return table[0] as f64;
        }
        let i0 = (scaled as usize).min(max_idx);
        let frac = (scaled - (i0 as f64)).clamp(0.0, 1.0);
        let v0 = table[i0] as f64;
        let v1 = table[i0 + 1] as f64;
        v0 + frac * (v1 - v0)
    }

    /// Build a 512-phase normalized 8-tap Hann-sinc table for `cutoff < 1.0` using only LUT lookups
    /// (zero `sin`/`cos` calls!).
    fn fill_cutoff_kernel(&self, cutoff: f64, out: &mut [[f32; SINC_NUM_TAPS]; CUTOFF_KERNEL_PHASES + 1]) {
        let half_w = SINC_HALF_WIDTH as f64;
        for p in 0..=CUTOFF_KERNEL_PHASES {
            let frac = (p as f64) / (CUTOFF_KERNEL_PHASES as f64);
            let mut weights = [0.0f64; SINC_NUM_TAPS];
            let mut sum = 0.0f64;
            for t in 0..SINC_NUM_TAPS {
                let x = frac + ((SINC_HALF_WIDTH as isize - 1 - t as isize) as f64);
                let ax = x.abs();
                let w = if ax >= half_w {
                    0.0
                } else {
                    // sin(pi * x * cutoff) / (pi * x) == cutoff * sinc(x * cutoff)
                    let sinc = cutoff * Self::lookup_table(&self.sinc_table, ax * cutoff);
                    let win = Self::lookup_table(&self.hann_table, ax);
                    sinc * win
                };
                weights[t] = w;
                sum += w;
            }
            let inv_sum = if sum.abs() > 1e-12 { 1.0 / sum } else { 0.0 };
            for t in 0..SINC_NUM_TAPS {
                out[p][t] = (weights[t] * inv_sum) as f32;
            }
        }
    }
}

static SINC_LUT: OnceLock<SincLut> = OnceLock::new();

#[inline]
fn sinc_lut() -> &'static SincLut {
    SINC_LUT.get_or_init(SincLut::new)
}

struct TuningScratch {
    last_cutoff_bits: u64,
    cutoff_kernel: Box<[[f32; SINC_NUM_TAPS]; CUTOFF_KERNEL_PHASES + 1]>,
    out_left: Vec<f32>,
    out_right: Vec<f32>,
}

impl TuningScratch {
    fn new() -> Self {
        Self {
            last_cutoff_bits: 0,
            cutoff_kernel: Box::new([[0.0f32; SINC_NUM_TAPS]; CUTOFF_KERNEL_PHASES + 1]),
            out_left: Vec::new(),
            out_right: Vec::new(),
        }
    }
}

thread_local! {
    static TUNING_SCRATCH: RefCell<TuningScratch> = RefCell::new(TuningScratch::new());
}

#[allow(dead_code)]
fn resample_hann_sinc_1d_with_table(
    input: &[f32],
    ratio: f64,
    table: &[[f32; SINC_NUM_TAPS]],
    output: &mut Vec<f32>,
) {
    let n = input.len();
    output.clear();
    output.resize(n, 0.0f32);
    if n == 0 {
        return;
    }
    let phases = table.len() - 1;
    let phases_f = phases as f64;
    let max_phase_idx = phases - 1;
    let n_f = n as f64;
    let n_isize = n as isize;

    for i in 0..n {
        let src_pos = (i as f64) * ratio;
        if src_pos >= n_f {
            break;
        }
        let center = src_pos.floor() as isize;
        let frac = src_pos - (center as f64);
        let p_f = frac * phases_f;
        let p0 = (p_f as usize).min(max_phase_idx);
        let alpha = (p_f - (p0 as f64)).clamp(0.0, 1.0) as f32;
        let k0 = &table[p0];
        let k1 = &table[p0 + 1];

        if center >= 3 && (center as usize) + 4 < n {
            let base = (center - 3) as usize;
            let s = &input[base..base + 8];
            let acc = s[0] * (k0[0] + alpha * (k1[0] - k0[0]))
                + s[1] * (k0[1] + alpha * (k1[1] - k0[1]))
                + s[2] * (k0[2] + alpha * (k1[2] - k0[2]))
                + s[3] * (k0[3] + alpha * (k1[3] - k0[3]))
                + s[4] * (k0[4] + alpha * (k1[4] - k0[4]))
                + s[5] * (k0[5] + alpha * (k1[5] - k0[5]))
                + s[6] * (k0[6] + alpha * (k1[6] - k0[6]))
                + s[7] * (k0[7] + alpha * (k1[7] - k0[7]));
            output[i] = acc;
        } else {
            let mut acc = 0.0f32;
            for t in 0..SINC_NUM_TAPS {
                let k = center - 3 + (t as isize);
                if k >= 0 && k < n_isize {
                    let w = k0[t] + alpha * (k1[t] - k0[t]);
                    acc += input[k as usize] * w;
                }
            }
            output[i] = acc;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resample_hann_sinc_stereo_window_with_table(
    left: &[f32],
    right: &[f32],
    pre_offset: usize,
    avail_after: usize,
    out_len: usize,
    ratio: f64,
    table: &[[f32; SINC_NUM_TAPS]],
    out_left: &mut Vec<f32>,
    out_right: &mut Vec<f32>,
) -> usize {
    let raw_in_len = left.len().min(right.len());
    out_left.clear();
    out_left.resize(out_len, 0.0f32);
    out_right.clear();
    out_right.resize(out_len, 0.0f32);
    if out_len == 0 || raw_in_len <= pre_offset || avail_after == 0 {
        return 0;
    }
    let eff_avail = avail_after.min(raw_in_len - pre_offset);
    let in_len = pre_offset + eff_avail;
    let left = &left[..in_len];
    let right = &right[..in_len];
    let eff_avail_f = eff_avail as f64;
    let pre_f = pre_offset as f64;
    let phases = table.len() - 1;
    let phases_f = phases as f64;
    let max_phase_idx = phases - 1;
    let in_isize = in_len as isize;
    let mut backed_out = 0usize;

    for i in 0..out_len {
        let rel_pos = (i as f64) * ratio;
        if rel_pos >= eff_avail_f {
            break;
        }
        backed_out = i + 1;
        let src_pos = pre_f + rel_pos;
        let center = src_pos.floor() as isize;
        let frac = src_pos - (center as f64);
        let p_f = frac * phases_f;
        let p0 = (p_f as usize).min(max_phase_idx);
        let alpha = (p_f - (p0 as f64)).clamp(0.0, 1.0) as f32;
        let k0 = &table[p0];
        let k1 = &table[p0 + 1];

        let w0 = k0[0] + alpha * (k1[0] - k0[0]);
        let w1 = k0[1] + alpha * (k1[1] - k0[1]);
        let w2 = k0[2] + alpha * (k1[2] - k0[2]);
        let w3 = k0[3] + alpha * (k1[3] - k0[3]);
        let w4 = k0[4] + alpha * (k1[4] - k0[4]);
        let w5 = k0[5] + alpha * (k1[5] - k0[5]);
        let w6 = k0[6] + alpha * (k1[6] - k0[6]);
        let w7 = k0[7] + alpha * (k1[7] - k0[7]);

        if center >= 3 && (center as usize) + 4 < in_len {
            let base = (center - 3) as usize;
            let ls = &left[base..base + 8];
            let rs = &right[base..base + 8];
            out_left[i] = ls[0] * w0
                + ls[1] * w1
                + ls[2] * w2
                + ls[3] * w3
                + ls[4] * w4
                + ls[5] * w5
                + ls[6] * w6
                + ls[7] * w7;
            out_right[i] = rs[0] * w0
                + rs[1] * w1
                + rs[2] * w2
                + rs[3] * w3
                + rs[4] * w4
                + rs[5] * w5
                + rs[6] * w6
                + rs[7] * w7;
        } else {
            let ws = [w0, w1, w2, w3, w4, w5, w6, w7];
            let mut acc_l = 0.0f32;
            let mut acc_r = 0.0f32;
            for t in 0..SINC_NUM_TAPS {
                let k = center - 3 + (t as isize);
                if k >= 0 && k < in_isize {
                    let ku = k as usize;
                    acc_l += left[ku] * ws[t];
                    acc_r += right[ku] * ws[t];
                }
            }
            out_left[i] = acc_l;
            out_right[i] = acc_r;
        }
    }
    backed_out
}

fn resample_hann_sinc_stereo_with_table(
    left: &[f32],
    right: &[f32],
    ratio: f64,
    table: &[[f32; SINC_NUM_TAPS]],
    out_left: &mut Vec<f32>,
    out_right: &mut Vec<f32>,
) {
    let n = left.len().min(right.len());
    resample_hann_sinc_stereo_window_with_table(
        left, right, 0, n, n, ratio, table, out_left, out_right,
    );
}

/// Resample a stereo source slice `left`/`right` (starting `pre_offset` guard samples before the
/// window start and containing `avail_after` valid source samples from the window start before EOF)
/// into an `out_len`-sample window at `ratio`, matching RMS and guarding peaks on the backed region.
fn resample_tuning_jitter_stereo_window(
    left: &[f32],
    right: &[f32],
    pre_offset: usize,
    avail_after: usize,
    out_len: usize,
    ratio: f64,
) -> (Vec<f32>, Vec<f32>) {
    let raw_in_len = left.len().min(right.len());
    if out_len == 0 || raw_in_len <= pre_offset || avail_after == 0 {
        return (vec![0.0f32; out_len], vec![0.0f32; out_len]);
    }
    let eff_avail = avail_after.min(raw_in_len - pre_offset);
    let valid_in_len = pre_offset + eff_avail;
    let left = &left[..valid_in_len];
    let right = &right[..valid_in_len];
    if !ratio.is_finite() || ratio <= 0.0 || (ratio - 1.0).abs() < 1e-9 {
        let copy_len = eff_avail.min(out_len);
        let mut out_l = vec![0.0f32; out_len];
        let mut out_r = vec![0.0f32; out_len];
        out_l[..copy_len].copy_from_slice(&left[pre_offset..pre_offset + copy_len]);
        out_r[..copy_len].copy_from_slice(&right[pre_offset..pre_offset + copy_len]);
        return (out_l, out_r);
    }

    let lut = sinc_lut();
    let (mut res_l, mut res_r, backed_out) = TUNING_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let TuningScratch {
            ref mut last_cutoff_bits,
            ref mut cutoff_kernel,
            ref mut out_left,
            ref mut out_right,
        } = *scratch;
        let backed = if ratio <= 1.0 {
            resample_hann_sinc_stereo_window_with_table(
                left,
                right,
                pre_offset,
                eff_avail,
                out_len,
                ratio,
                &lut.unit_kernel,
                out_left,
                out_right,
            )
        } else {
            let cutoff = 1.0 / ratio;
            let bits = cutoff.to_bits();
            if *last_cutoff_bits != bits {
                lut.fill_cutoff_kernel(cutoff, cutoff_kernel);
                *last_cutoff_bits = bits;
            }
            resample_hann_sinc_stereo_window_with_table(
                left,
                right,
                pre_offset,
                eff_avail,
                out_len,
                ratio,
                &cutoff_kernel[..],
                out_left,
                out_right,
            )
        };
        (out_left.clone(), out_right.clone(), backed)
    });

    if backed_out > 0 {
        let src_span = (((backed_out as f64) * ratio).ceil() as usize)
            .max(1)
            .min(eff_avail);
        let src_l = &left[pre_offset..pre_offset + src_span];
        let src_r = &right[pre_offset..pre_offset + src_span];
        let orig_peak = stereo_peak(src_l, src_r);
        let orig_rms = stereo_rms(src_l, src_r);
        let max_peak = orig_peak.max(1.0);
        match_rms_and_guard_peak(
            &mut res_l[..backed_out],
            &mut res_r[..backed_out],
            orig_rms,
            max_peak,
        );
    }
    (res_l, res_r)
}

/// Resample a 1D signal by `ratio` (`out[i] = in[i * ratio]`) using a precomputed `OnceLock`
/// oversampled 8-tap Hann-windowed sinc LUT (zero inner-loop `sin`/`cos`), preserving exact
/// output length (zero-padded past the end of `input`).
#[allow(dead_code)]
fn resample_hann_sinc(input: &[f32], ratio: f64) -> Vec<f32> {
    let n = input.len();
    if n == 0 || !ratio.is_finite() || ratio <= 0.0 || (ratio - 1.0).abs() < 1e-9 {
        return input.to_vec();
    }
    let lut = sinc_lut();
    let mut output = Vec::with_capacity(n);
    if ratio <= 1.0 {
        resample_hann_sinc_1d_with_table(input, ratio, &lut.unit_kernel, &mut output);
    } else {
        let cutoff = 1.0 / ratio;
        TUNING_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let bits = cutoff.to_bits();
            if scratch.last_cutoff_bits != bits {
                lut.fill_cutoff_kernel(cutoff, &mut scratch.cutoff_kernel);
                scratch.last_cutoff_bits = bits;
            }
            resample_hann_sinc_1d_with_table(input, ratio, &scratch.cutoff_kernel[..], &mut output);
        });
    }
    output
}

/// Fine tuning jitter (±30 cents) via resampling-based pitch shift for a single sample.
///
/// Within ±50 cents (half a semitone), the MIDI pitch/key indices do not change.
/// Because resampling scales time by `1 / ratio`, frame labels are resampled along
/// the time axis by the exact same `ratio` (`out_frame[f] = in_frame[round(f * ratio)]`)
/// while preserving all key indices and exact output lengths.
fn tuning_jitter_sample(
    idx: usize,
    sample: &mut (Vec<f32>, Vec<f32>),
    events: &mut Vec<Vec<f32>>,
    tuning_jitter_probability: f64,
    max_cents: f64,
    rng: &mut impl Rng,
) {
    if tuning_jitter_probability <= 0.0 || max_cents <= 0.0 {
        return;
    }
    if rng.gen::<f64>() >= tuning_jitter_probability {
        return;
    }
    let cents_clamped = max_cents.min(49.0);
    let cents = Uniform::new_inclusive(-cents_clamped, cents_clamped).sample(rng);
    let ratio = 2.0f64.powf(cents / 1200.0);
    debug!["Applying tuning jitter to idx {}: {:.2} cents (ratio={:.6})", idx, cents, ratio];

    let orig_peak = stereo_peak(&sample.0, &sample.1);
    let orig_rms = stereo_rms(&sample.0, &sample.1);

    if !sample.0.is_empty() && (ratio - 1.0).abs() >= 1e-9 {
        let lut = sinc_lut();
        TUNING_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let TuningScratch {
                ref mut last_cutoff_bits,
                ref mut cutoff_kernel,
                ref mut out_left,
                ref mut out_right,
            } = *scratch;
            if ratio <= 1.0 {
                resample_hann_sinc_stereo_with_table(
                    &sample.0,
                    &sample.1,
                    ratio,
                    &lut.unit_kernel,
                    out_left,
                    out_right,
                );
            } else {
                let cutoff = 1.0 / ratio;
                let bits = cutoff.to_bits();
                if *last_cutoff_bits != bits {
                    lut.fill_cutoff_kernel(cutoff, cutoff_kernel);
                    *last_cutoff_bits = bits;
                }
                resample_hann_sinc_stereo_with_table(
                    &sample.0,
                    &sample.1,
                    ratio,
                    &cutoff_kernel[..],
                    out_left,
                    out_right,
                );
            }
            let n_l = sample.0.len();
            let n_r = sample.1.len();
            sample.0.copy_from_slice(&out_left[..n_l]);
            sample.1.copy_from_slice(&out_right[..n_r]);
        });
    }
    let max_peak = orig_peak.max(1.0);
    match_rms_and_guard_peak(&mut sample.0, &mut sample.1, orig_rms, max_peak);

    // Resample event timeline by the same ratio; pitch/key dimension is unchanged within ±50 cents.
    // Continuous channels use inverse nearest-neighbor warping; isolated 1-frame velocity_mask
    // attacks are forward-projected so nearest-neighbor downsampling (ratio > 1) never drops them.
    let num_frames = events.len();
    if num_frames > 0 {
        let vocab_size = events[0].len();
        let mut new_events = vec![vec![0.0; vocab_size]; num_frames];
        for (frame, dst) in new_events.iter_mut().enumerate() {
            let src = (frame as f64 * ratio).round() as usize;
            if src < num_frames {
                let copy_prefix = VELOCITY_MASK_OFFSET.min(vocab_size).min(events[src].len());
                dst[..copy_prefix].copy_from_slice(&events[src][..copy_prefix]);
                if vocab_size > PACKED_TARGET_DIM && events[src].len() >= vocab_size {
                    dst[PACKED_TARGET_DIM..vocab_size]
                        .copy_from_slice(&events[src][PACKED_TARGET_DIM..vocab_size]);
                }
            }
        }
        for (frame, src) in events.iter().enumerate() {
            let dst = (frame as f64 / ratio).round() as usize;
            if dst < num_frames && src.len() >= PACKED_TARGET_DIM {
                for key in 0..NUM_PIANO_KEYS {
                    if src[VELOCITY_MASK_OFFSET + key] > 0.5 {
                        new_events[dst][VELOCITY_MASK_OFFSET + key] = 1.0;
                        new_events[dst][VELOCITY_OFFSET + key] = src[VELOCITY_OFFSET + key];
                    }
                }
            }
        }
        *events = new_events;
    }
}

const MAX_CACHED_FFT_LOG2: usize = 22; // up to 4,194,304-point FFT

struct FftPlanF32 {
    n: usize,
    bitrev: Vec<u32>,
    // Packed forward twiddles across all stages: stage with `half = 1, 2, 4, ..., n/2`
    // lives at slice `[half - 1 .. 2 * half - 1]`. Total length = `n.saturating_sub(1)`.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl FftPlanF32 {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two());
        let mut bitrev = vec![0u32; n];
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            bitrev[i] = j as u32;
        }

        let total_tw = n.saturating_sub(1);
        let mut tw_re = vec![0.0f32; total_tw];
        let mut tw_im = vec![0.0f32; total_tw];
        let mut half = 1usize;
        while half < n {
            let len = half << 1;
            let offset = half - 1;
            let step = -2.0 * PI / (len as f64);
            for k in 0..half {
                let ang = step * (k as f64);
                tw_re[offset + k] = ang.cos() as f32;
                tw_im[offset + k] = ang.sin() as f32;
            }
            half <<= 1;
        }
        Self { n, bitrev, tw_re, tw_im }
    }
}

static FFT_PLANS_F32: [OnceLock<FftPlanF32>; MAX_CACHED_FFT_LOG2 + 1] =
    [const { OnceLock::new() }; MAX_CACHED_FFT_LOG2 + 1];

fn with_fft_plan_f32<R>(n: usize, f: impl FnOnce(&FftPlanF32) -> R) -> R {
    debug_assert!(n.is_power_of_two());
    let log2 = n.trailing_zeros() as usize;
    if log2 <= MAX_CACHED_FFT_LOG2 {
        let plan = FFT_PLANS_F32[log2].get_or_init(|| FftPlanF32::new(n));
        f(plan)
    } else {
        let plan = FftPlanF32::new(n);
        f(&plan)
    }
}

/// In-place iterative radix-2 Cooley-Tukey forward FFT in `f32` using cached twiddles
/// and unrolled small stages for SIMD auto-vectorization.
fn fft_forward_f32(re: &mut [f32], im: &mut [f32], plan: &FftPlanF32) {
    let n = plan.n;
    debug_assert_eq!(re.len(), n);
    debug_assert_eq!(im.len(), n);
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation using cached lookup table
    for (i, &j_u32) in plan.bitrev.iter().enumerate() {
        let j = j_u32 as usize;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Stage len = 2 (half = 1, twiddle = 1)
    for i in (0..n).step_by(2) {
        let u_re = re[i];
        let u_im = im[i];
        let v_re = re[i + 1];
        let v_im = im[i + 1];
        re[i] = u_re + v_re;
        im[i] = u_im + v_im;
        re[i + 1] = u_re - v_re;
        im[i + 1] = u_im - v_im;
    }

    if n < 4 {
        return;
    }

    // Stage len = 4 (half = 2, twiddles = [1, -i])
    for i in (0..n).step_by(4) {
        // k = 0: w = (1, 0)
        let u0_re = re[i];
        let u0_im = im[i];
        let v0_re = re[i + 2];
        let v0_im = im[i + 2];
        re[i] = u0_re + v0_re;
        im[i] = u0_im + v0_im;
        re[i + 2] = u0_re - v0_re;
        im[i + 2] = u0_im - v0_im;

        // k = 1: w = (0, -1) -> v = (im, -re)
        let u1_re = re[i + 1];
        let u1_im = im[i + 1];
        let v1_re = im[i + 3];
        let v1_im = -re[i + 3];
        re[i + 1] = u1_re + v1_re;
        im[i + 1] = u1_im + v1_im;
        re[i + 3] = u1_re - v1_re;
        im[i + 3] = u1_im - v1_im;
    }

    // Stages len = 8, 16, ..., n: pair consecutive radix-2 stages into fused radix-4 passes
    // (halving L2/L3 memory traffic while using the exact same precomputed twiddles).
    let mut half = 4usize;
    while (half << 2) <= n {
        let q = half;
        let len4 = q << 2;
        let tw2_off = q - 1;
        let tw4_off = (q << 1) - 1;
        let tw2_re = &plan.tw_re[tw2_off..tw2_off + q];
        let tw2_im = &plan.tw_im[tw2_off..tw2_off + q];
        let tw4_re = &plan.tw_re[tw4_off..tw4_off + q];
        let tw4_im = &plan.tw_im[tw4_off..tw4_off + q];

        for (re_chunk, im_chunk) in re.chunks_exact_mut(len4).zip(im.chunks_exact_mut(len4)) {
            let (re_01, re_23) = re_chunk.split_at_mut(q << 1);
            let (re_0, re_1) = re_01.split_at_mut(q);
            let (re_2, re_3) = re_23.split_at_mut(q);

            let (im_01, im_23) = im_chunk.split_at_mut(q << 1);
            let (im_0, im_1) = im_01.split_at_mut(q);
            let (im_2, im_3) = im_23.split_at_mut(q);

            for k in 0..q {
                let w2r = tw2_re[k];
                let w2i = tw2_im[k];
                let w1r = tw4_re[k];
                let w1i = tw4_im[k];

                let x0r = re_0[k];
                let x0i = im_0[k];
                let x1r = re_1[k];
                let x1i = im_1[k];
                let x2r = re_2[k];
                let x2i = im_2[k];
                let x3r = re_3[k];
                let x3i = im_3[k];

                // First radix-2 layer (stride q, twiddle W_{2q}^k)
                let p1r = x1r * w2r - x1i * w2i;
                let p1i = x1r * w2i + x1i * w2r;
                let a0r = x0r + p1r;
                let a0i = x0i + p1i;
                let a1r = x0r - p1r;
                let a1i = x0i - p1i;

                let p3r = x3r * w2r - x3i * w2i;
                let p3i = x3r * w2i + x3i * w2r;
                let a2r = x2r + p3r;
                let a2i = x2i + p3i;
                let a3r = x2r - p3r;
                let a3i = x2i - p3i;

                // Second radix-2 layer (stride 2q, twiddles W_{4q}^k and -i * W_{4q}^k)
                let t0r = a2r * w1r - a2i * w1i;
                let t0i = a2r * w1i + a2i * w1r;

                let b3r = a3r * w1r - a3i * w1i;
                let b3i = a3r * w1i + a3i * w1r;
                let t1r = b3i;
                let t1i = -b3r;

                re_0[k] = a0r + t0r;
                im_0[k] = a0i + t0i;
                re_2[k] = a0r - t0r;
                im_2[k] = a0i - t0i;

                re_1[k] = a1r + t1r;
                im_1[k] = a1i + t1i;
                re_3[k] = a1r - t1r;
                im_3[k] = a1i - t1i;
            }
        }
        half = len4;
    }

    // Final single radix-2 stage if log2(n) is odd
    if half < n {
        let len = half << 1;
        let tw_offset = half - 1;
        let tw_re = &plan.tw_re[tw_offset..tw_offset + half];
        let tw_im = &plan.tw_im[tw_offset..tw_offset + half];

        for (re_chunk, im_chunk) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
            let (re_lo, re_hi) = re_chunk.split_at_mut(half);
            let (im_lo, im_hi) = im_chunk.split_at_mut(half);
            for k in 0..half {
                let wr = tw_re[k];
                let wi = tw_im[k];
                let ur = re_lo[k];
                let ui = im_lo[k];
                let hr = re_hi[k];
                let hi = im_hi[k];
                let vr = hr * wr - hi * wi;
                let vi = hr * wi + hi * wr;
                re_lo[k] = ur + vr;
                im_lo[k] = ui + vi;
                re_hi[k] = ur - vr;
                im_hi[k] = ui - vi;
            }
        }
    }
}

/// In-place inverse FFT via `IFFT(X) = conj(FFT(conj(X))) / n`, reusing the forward SIMD kernel.
fn fft_inverse_f32(re: &mut [f32], im: &mut [f32], plan: &FftPlanF32) {
    let n = plan.n;
    if n <= 1 {
        return;
    }
    for v in im.iter_mut() {
        *v = -*v;
    }
    fft_forward_f32(re, im, plan);
    let inv_n = 1.0f32 / (n as f32);
    let neg_inv_n = -inv_n;
    for r in re.iter_mut() {
        *r *= inv_n;
    }
    for v in im.iter_mut() {
        *v *= neg_inv_n;
    }
}

/// Trim trailing RIR samples only while their cumulative L1 magnitude stays `<= 1e-6`.
///
/// By Holder's inequality, bounding the sum of discarded tap magnitudes guarantees that even a
/// coherent constant input has pointwise convolution error `<= max(|x|) * 1e-6`, avoiding drift
/// from long low-amplitude tails while still trimming exact zeros and truly negligible tails.
fn effective_rir_len(rir: &[f32]) -> usize {
    if rir.is_empty() {
        return 0;
    }
    const MAX_DISCARDED_L1: f64 = 1e-6;
    let mut len = rir.len();
    let mut discarded_l1 = 0.0f64;
    while len > 1 {
        let tap = (rir[len - 1] as f64).abs();
        if !tap.is_finite() || discarded_l1 + tap > MAX_DISCARDED_L1 {
            break;
        }
        discarded_l1 += tap;
        len -= 1;
    }
    len
}

struct ReverbScratch {
    a_re: Vec<f32>,
    a_im: Vec<f32>,
    b_re: Vec<f32>,
    b_im: Vec<f32>,
}

impl ReverbScratch {
    fn new() -> Self {
        Self {
            a_re: Vec::new(),
            a_im: Vec::new(),
            b_re: Vec::new(),
            b_im: Vec::new(),
        }
    }

    fn prepare(&mut self, fft_len: usize) {
        if self.a_re.len() < fft_len {
            self.a_re.resize(fft_len, 0.0);
            self.a_im.resize(fft_len, 0.0);
            self.b_re.resize(fft_len, 0.0);
            self.b_im.resize(fft_len, 0.0);
        }
        self.a_re[..fft_len].fill(0.0);
        self.a_im[..fft_len].fill(0.0);
        self.b_re[..fft_len].fill(0.0);
        self.b_im[..fft_len].fill(0.0);
    }
}

thread_local! {
    static REVERB_SCRATCH: RefCell<ReverbScratch> = RefCell::new(ReverbScratch::new());
}

/// Shared frequency-domain stereo unpack + multiply + repack + IFFT + wet/dry blend.
#[inline]
fn fft_stereo_multiply_ifft_blend(
    left: &mut [f32],
    right: &mut [f32],
    sig_len: usize,
    a_re: &mut [f32],
    a_im: &mut [f32],
    b_re: &[f32],
    b_im: &[f32],
    fft_len: usize,
    plan: &FftPlanF32,
    dry: f32,
    wet: f32,
) {
    // Unpack Hermitian-symmetric spectra L, R and Hl, Hr, multiply, and repack Y = L*Hl + i*(R*Hr)
    a_re[0] *= b_re[0];
    a_im[0] *= b_im[0];

    if fft_len >= 2 {
        let half = fft_len >> 1;
        a_re[half] *= b_re[half];
        a_im[half] *= b_im[half];

        for k in 1..half {
            let kn = fft_len - k;
            let zk_re = a_re[k];
            let zk_im = a_im[k];
            let zn_re = a_re[kn];
            let zn_im = a_im[kn];

            let l_re = 0.5 * (zk_re + zn_re);
            let l_im = 0.5 * (zk_im - zn_im);
            let r_re = 0.5 * (zk_im + zn_im);
            let r_im = 0.5 * (zn_re - zk_re);

            let hk_re = b_re[k];
            let hk_im = b_im[k];
            let hn_re = b_re[kn];
            let hn_im = b_im[kn];

            let hl_re = 0.5 * (hk_re + hn_re);
            let hl_im = 0.5 * (hk_im - hn_im);
            let hr_re = 0.5 * (hk_im + hn_im);
            let hr_im = 0.5 * (hn_re - hk_re);

            let yl_re = l_re * hl_re - l_im * hl_im;
            let yl_im = l_re * hl_im + l_im * hl_re;
            let yr_re = r_re * hr_re - r_im * hr_im;
            let yr_im = r_re * hr_im + r_im * hr_re;

            a_re[k] = yl_re - yr_im;
            a_im[k] = yl_im + yr_re;
            a_re[kn] = yl_re + yr_im;
            a_im[kn] = -yl_im + yr_re;
        }
    }

    fft_inverse_f32(a_re, a_im, plan);

    for i in 0..sig_len {
        left[i] = dry * left[i] + wet * a_re[i];
        right[i] = dry * right[i] + wet * a_im[i];
    }
}

/// Fast stereo causal linear convolution using a pre-FFT'd packed RIR spectrum `(b_re, b_im)`
/// computed with the exact same `fft_forward_f32` kernel (100% bit-identical to uncached path).
fn fft_convolve_stereo_blend_with_spectrum_in_place(
    left: &mut [f32],
    right: &mut [f32],
    b_re: &[f32],
    b_im: &[f32],
    fft_len: usize,
    dry: f32,
    wet: f32,
) {
    let sig_len = left.len().min(right.len());
    if sig_len == 0 || fft_len == 0 {
        return;
    }
    REVERB_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare(fft_len);
        let ReverbScratch {
            ref mut a_re,
            ref mut a_im,
            ..
        } = *scratch;
        let a_re = &mut a_re[..fft_len];
        let a_im = &mut a_im[..fft_len];

        a_re[..sig_len].copy_from_slice(&left[..sig_len]);
        a_im[..sig_len].copy_from_slice(&right[..sig_len]);

        with_fft_plan_f32(fft_len, |plan| {
            fft_forward_f32(a_re, a_im, plan);
            fft_stereo_multiply_ifft_blend(
                left, right, sig_len, a_re, a_im, b_re, b_im, fft_len, plan, dry, wet,
            );
        });
    });
}

/// Fast stereo causal linear convolution using 3 packed `f32` FFTs (instead of 6 `f64` FFTs)
/// with thread-local scratch reuse, blending `dry * x + wet * (x * rir)` directly in-place.
fn fft_convolve_stereo_blend_in_place(
    left: &mut [f32],
    right: &mut [f32],
    rir_l: &[f32],
    rir_r: &[f32],
    dry: f32,
    wet: f32,
) {
    let sig_len = left.len().min(right.len());
    let eff_l = effective_rir_len(rir_l);
    let eff_r = effective_rir_len(rir_r);
    let max_ker = eff_l.max(eff_r);
    if sig_len == 0 || max_ker == 0 {
        return;
    }
    let fft_len = (sig_len + max_ker - 1).next_power_of_two();

    REVERB_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare(fft_len);
        let ReverbScratch {
            ref mut a_re,
            ref mut a_im,
            ref mut b_re,
            ref mut b_im,
        } = *scratch;
        let a_re = &mut a_re[..fft_len];
        let a_im = &mut a_im[..fft_len];
        let b_re = &mut b_re[..fft_len];
        let b_im = &mut b_im[..fft_len];

        // Pack stereo signal into one complex array: z = left + i * right
        a_re[..sig_len].copy_from_slice(&left[..sig_len]);
        a_im[..sig_len].copy_from_slice(&right[..sig_len]);

        // Pack stereo RIR into one complex array: h = rir_l + i * rir_r
        b_re[..eff_l].copy_from_slice(&rir_l[..eff_l]);
        b_im[..eff_r].copy_from_slice(&rir_r[..eff_r]);

        with_fft_plan_f32(fft_len, |plan| {
            fft_forward_f32(a_re, a_im, plan);
            fft_forward_f32(b_re, b_im, plan);
            fft_stereo_multiply_ifft_blend(
                left, right, sig_len, a_re, a_im, b_re, b_im, fft_len, plan, dry, wet,
            );
        });
    });
}

/// Fast causal mono linear convolution using a pre-FFT'd mono RIR spectrum `(b_re, b_im)`
/// computed with the exact same `fft_forward_f32` kernel (100% bit-identical to uncached path).
fn fft_convolve_mono_blend_with_spectrum_in_place(
    signal: &mut [f32],
    b_re: &[f32],
    b_im: &[f32],
    fft_len: usize,
    dry: f32,
    wet: f32,
) {
    let sig_len = signal.len();
    if sig_len == 0 || fft_len == 0 {
        return;
    }
    REVERB_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare(fft_len);
        let ReverbScratch {
            ref mut a_re,
            ref mut a_im,
            ..
        } = *scratch;
        let a_re = &mut a_re[..fft_len];
        let a_im = &mut a_im[..fft_len];

        a_re[..sig_len].copy_from_slice(signal);

        with_fft_plan_f32(fft_len, |plan| {
            fft_forward_f32(a_re, a_im, plan);
            for i in 0..fft_len {
                let re = a_re[i] * b_re[i] - a_im[i] * b_im[i];
                let im = a_re[i] * b_im[i] + a_im[i] * b_re[i];
                a_re[i] = re;
                a_im[i] = im;
            }
            fft_inverse_f32(a_re, a_im, plan);
        });

        for i in 0..sig_len {
            signal[i] = dry * signal[i] + wet * a_re[i];
        }
    });
}

/// Fast causal mono linear convolution blending `dry * x + wet * (x * rir)` in-place.
fn fft_convolve_mono_blend_in_place(
    signal: &mut [f32],
    rir: &[f32],
    dry: f32,
    wet: f32,
) {
    let sig_len = signal.len();
    let eff_ker = effective_rir_len(rir);
    if sig_len == 0 || eff_ker == 0 {
        return;
    }
    let fft_len = (sig_len + eff_ker - 1).next_power_of_two();
    REVERB_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare(fft_len);
        let ReverbScratch {
            ref mut a_re,
            ref mut a_im,
            ref mut b_re,
            ref mut b_im,
        } = *scratch;
        let a_re = &mut a_re[..fft_len];
        let a_im = &mut a_im[..fft_len];
        let b_re = &mut b_re[..fft_len];
        let b_im = &mut b_im[..fft_len];

        a_re[..sig_len].copy_from_slice(signal);
        b_re[..eff_ker].copy_from_slice(&rir[..eff_ker]);

        with_fft_plan_f32(fft_len, |plan| {
            fft_forward_f32(a_re, a_im, plan);
            fft_forward_f32(b_re, b_im, plan);
            for i in 0..fft_len {
                let re = a_re[i] * b_re[i] - a_im[i] * b_im[i];
                let im = a_re[i] * b_im[i] + a_im[i] * b_re[i];
                a_re[i] = re;
                a_im[i] = im;
            }
            fft_inverse_f32(a_re, a_im, plan);
        });

        for i in 0..sig_len {
            signal[i] = dry * signal[i] + wet * a_re[i];
        }
    });
}

/// Fast causal linear convolution `signal * kernel`, truncated to `signal.len()`.
#[allow(dead_code)]
fn fft_convolve_same_len(signal: &[f32], kernel: &[f32]) -> Vec<f32> {
    let sig_len = signal.len();
    let eff_ker = effective_rir_len(kernel);
    if sig_len == 0 || eff_ker == 0 {
        return signal.to_vec();
    }
    let fft_len = (sig_len + eff_ker - 1).next_power_of_two();
    let mut out = vec![0.0f32; sig_len];
    REVERB_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare(fft_len);
        let ReverbScratch {
            ref mut a_re,
            ref mut a_im,
            ref mut b_re,
            ref mut b_im,
        } = *scratch;
        let a_re = &mut a_re[..fft_len];
        let a_im = &mut a_im[..fft_len];
        let b_re = &mut b_re[..fft_len];
        let b_im = &mut b_im[..fft_len];

        a_re[..sig_len].copy_from_slice(signal);
        b_re[..eff_ker].copy_from_slice(&kernel[..eff_ker]);

        with_fft_plan_f32(fft_len, |plan| {
            fft_forward_f32(a_re, a_im, plan);
            fft_forward_f32(b_re, b_im, plan);
            for i in 0..fft_len {
                let re = a_re[i] * b_re[i] - a_im[i] * b_im[i];
                let im = a_re[i] * b_im[i] + a_im[i] * b_re[i];
                a_re[i] = re;
                a_im[i] = im;
            }
            fft_inverse_f32(a_re, a_im, plan);
        });
        out.copy_from_slice(&a_re[..sig_len]);
    });
    out
}

/// Generate a synthetic exponential-decay room impulse response (direct sound at sample 0,
/// early reflections, and mildly damped diffuse late tail), L2-normalized.
fn generate_synthetic_rir(sample_rate: u32, rt60_secs: f64, rng: &mut impl Rng) -> Vec<f32> {
    let sr = (sample_rate.max(1)) as f64;
    let rir_len = ((rt60_secs * sr).ceil() as usize).clamp(16, (sample_rate as usize).saturating_mul(2).max(16));
    let tau = (rt60_secs / (3.0 * 10.0f64.ln())).max(1e-3);

    let mut rir = vec![0.0f64; rir_len];
    // Direct path at t = 0 preserves onset timing so labels stay aligned
    rir[0] = 1.0;

    // Sparse early reflections (5 ms .. 80 ms)
    let num_early = rng.gen_range(5..=12);
    let min_early = ((0.005 * sr) as usize).max(1).min(rir_len.saturating_sub(1));
    let max_early = ((0.080 * sr) as usize).max(min_early).min(rir_len.saturating_sub(1));
    for _ in 0..num_early {
        let pos = if min_early == max_early { min_early } else { rng.gen_range(min_early..=max_early) };
        let t = (pos as f64) / sr;
        let sign = if rng.gen::<bool>() { 1.0 } else { -1.0 };
        let amp = rng.gen_range(0.25..0.60) * (-t / tau).exp();
        rir[pos] += sign * amp;
    }

    // Diffuse exponential-decay tail with 1-pole low-pass air/wall damping
    let tail_start = ((0.015 * sr) as usize).max(1).min(rir_len);
    let noise_dist = Normal::new(0.0f64, 1.0f64).unwrap();
    let damping_alpha = rng.gen_range(0.25..0.75);
    let mut lp_state = 0.0f64;
    let decay_step = (-1.0 / (sr * tau)).exp();
    let mut env = 0.35 * (-(tail_start as f64) / (sr * tau)).exp();
    for i in tail_start..rir_len {
        let raw = noise_dist.sample(rng);
        lp_state = damping_alpha * raw + (1.0 - damping_alpha) * lp_state;
        rir[i] += env * lp_state;
        env *= decay_step;
    }

    let norm = rir.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        rir.iter().map(|&v| (v / norm) as f32).collect()
    } else {
        let mut delta = vec![0.0f32; rir_len];
        delta[0] = 1.0;
        delta
    }
}

/// Minimal RIFF/WAVE reader for loading optional real RIR WAV files (PCM 16/24/32-bit or IEEE float32).
#[allow(dead_code)]
fn read_wav_rir_mono(path: &Path, target_sample_rate: u32) -> Option<Vec<f32>> {
    read_wav_rir_mono_with_max_secs(path, target_sample_rate, 2.0)
}

fn read_wav_rir_mono_with_max_secs(
    path: &Path,
    target_sample_rate: u32,
    max_rir_secs: f64,
) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    decode_wav_rir_mono_bytes(&bytes, target_sample_rate, max_rir_secs)
}

fn decode_wav_rir_mono_bytes(
    bytes: &[u8],
    target_sample_rate: u32,
    max_rir_secs: f64,
) -> Option<Vec<f32>> {
    let max_secs = max_rir_secs.clamp(0.1, 6.0);
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }

    let mut pos = 12usize;
    let mut audio_format: u16 = 0;
    let mut num_channels: u16 = 0;
    let mut file_sr: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        pos += 8;
        if pos + chunk_size > bytes.len() {
            break;
        }
        let chunk = &bytes[pos..pos + chunk_size];
        if chunk_id == b"fmt " && chunk.len() >= 16 {
            audio_format = u16::from_le_bytes(chunk[0..2].try_into().ok()?);
            num_channels = u16::from_le_bytes(chunk[2..4].try_into().ok()?);
            file_sr = u32::from_le_bytes(chunk[4..8].try_into().ok()?);
            bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().ok()?);
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
        }
        pos += chunk_size + (chunk_size & 1);
    }

    let data = data_slice?;
    if num_channels == 0 || file_sr == 0 {
        return None;
    }
    let bytes_per_sample = (bits_per_sample / 8) as usize;
    let frame_bytes = bytes_per_sample * (num_channels as usize);
    if bytes_per_sample == 0 || frame_bytes == 0 {
        return None;
    }

    let max_raw_frames = (file_sr as usize).saturating_mul(20).max(16);
    let num_frames = (data.len() / frame_bytes).min(max_raw_frames);
    let mut mono = Vec::with_capacity(num_frames);
    for frame in data.chunks_exact(frame_bytes).take(num_frames) {
        let mut sum = 0.0f32;
        for ch in 0..(num_channels as usize) {
            let s_bytes = &frame[ch * bytes_per_sample..(ch + 1) * bytes_per_sample];
            let sample = match (audio_format, bits_per_sample) {
                (1, 16) => i16::from_le_bytes(s_bytes.try_into().ok()?) as f32 / 32768.0,
                (1, 24) => {
                    let v = ((s_bytes[0] as i32)
                        | ((s_bytes[1] as i32) << 8)
                        | ((s_bytes[2] as i32) << 16))
                        << 8
                        >> 8;
                    v as f32 / 8388608.0
                }
                (1, 32) => i32::from_le_bytes(s_bytes.try_into().ok()?) as f32 / 2147483648.0,
                (3, 32) => f32::from_le_bytes(s_bytes.try_into().ok()?),
                _ => return None,
            };
            sum += if sample.is_finite() { sample } else { 0.0 };
        }
        mono.push(sum / (num_channels as f32));
    }

    if mono.is_empty() {
        return None;
    }

    // Bound source slice around the direct peak BEFORE resampling (keeping a 5 ms pre-peak margin
    // for anti-alias filter/sinc support and capping tail to ~2.1 s so allocation stays bounded).
    let raw_peak_idx = mono
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let pre_margin = ((file_sr as f64) * 0.005).round() as usize;
    let src_start = raw_peak_idx.saturating_sub(pre_margin.clamp(16, 256));
    let src_max_len = ((file_sr as f64) * (max_secs + 0.15)).ceil() as usize;
    let src_end = (raw_peak_idx.saturating_add(src_max_len)).min(mono.len());
    let mut work = mono[src_start..src_end].to_vec();

    // Band-limited anti-aliased resampling BEFORE target-rate direct-path peak alignment
    if file_sr != target_sample_rate && !work.is_empty() {
        let max_target_frames = ((target_sample_rate as f64) * (max_secs + 0.25)).ceil() as usize;
        let max_target_frames = max_target_frames.max(64);
        work = resample_1d_rate(&work, file_sr, target_sample_rate, max_target_frames).ok()?;
    }

    // Align to exact target-rate direct-path peak at sample 0 so real RIRs never shift note onsets.
    let target_peak_idx = work
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut trimmed = work[target_peak_idx..].to_vec();

    let max_rir_samples = ((target_sample_rate as f64) * max_secs).ceil() as usize;
    let max_rir_samples = max_rir_samples.max(16);
    if trimmed.len() > max_rir_samples {
        trimmed.truncate(max_rir_samples);
    }
    trimmed.shrink_to_fit();

    let norm = trimmed.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        return None;
    }
    for v in &mut trimmed {
        *v = ((*v as f64) / norm) as f32;
    }
    Some(trimmed)
}

/// Load a real mono or stereo RIR WAV file with direct-path peak alignment at sample 0,
/// positive direct-path polarity, tail capped at `max_rir_secs`, and L2 normalization.
/// Preserves true stereo L/R impulse responses for 2-channel hall RIRs (e.g. `rirs_stereo/train`).
#[allow(dead_code)]
fn read_wav_rir_stereo_with_max_secs(
    path: &Path,
    target_sample_rate: u32,
    max_rir_secs: f64,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let clip = read_plain_wav(path, target_sample_rate).ok()?;
    decode_wav_rir_stereo_clip(clip, target_sample_rate, max_rir_secs)
}

fn decode_wav_rir_stereo_bytes(
    path: &Path,
    bytes: &[u8],
    target_sample_rate: u32,
    max_rir_secs: f64,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let clip = decode_plain_wav_bytes(path, bytes, target_sample_rate).ok()?;
    decode_wav_rir_stereo_clip(clip, target_sample_rate, max_rir_secs)
}

fn decode_wav_rir_stereo_clip(
    clip: ClipAudio,
    target_sample_rate: u32,
    max_rir_secs: f64,
) -> Option<(Vec<f32>, Vec<f32>)> {
    let max_secs = max_rir_secs.clamp(0.1, 6.0);
    let (raw_l, raw_r) = match clip {
        ClipAudio::Mono(m) => (m.clone(), m),
        ClipAudio::Stereo(l, r) => (l, r),
    };
    let n = raw_l.len().min(raw_r.len());
    if n == 0 {
        return None;
    }

    // Align both channels to the earliest direct arrival (>= 25% of channel peak) using a shared
    // offset so louder early reflections never erase direct taps and stereo ITD stays intact.
    let mut peak_l_val = 0.0f32;
    let mut peak_r_val = 0.0f32;
    for i in 0..n {
        peak_l_val = peak_l_val.max(raw_l[i].abs());
        peak_r_val = peak_r_val.max(raw_r[i].abs());
    }
    let peak_val = peak_l_val.max(peak_r_val);
    if peak_val <= 1e-12 {
        return None;
    }
    let l_active = peak_l_val >= 0.1 * peak_val;
    let r_active = peak_r_val >= 0.1 * peak_val;
    let l_thresh = 0.25 * peak_l_val;
    let r_thresh = 0.25 * peak_r_val;
    let onset_l_idx = if l_active {
        raw_l[..n].iter().position(|&v| v.abs() >= l_thresh).unwrap_or(0)
    } else {
        0
    };
    let onset_r_idx = if r_active {
        raw_r[..n].iter().position(|&v| v.abs() >= r_thresh).unwrap_or(0)
    } else {
        0
    };
    let shared_start = match (l_active, r_active) {
        (true, true) => onset_l_idx.min(onset_r_idx),
        (true, false) => onset_l_idx,
        (false, true) => onset_r_idx,
        (false, false) => 0,
    };

    let max_rir_samples = ((target_sample_rate as f64) * max_secs).ceil() as usize;
    let max_rir_samples = max_rir_samples.max(16);
    let end = (shared_start + max_rir_samples).min(n);
    let mut rir_l = raw_l[shared_start..end].to_vec();
    let mut rir_r = raw_r[shared_start..end].to_vec();

    // Ensure positive direct-path polarity at each active channel's direct arrival tap.
    let mut direct_sum = 0.0f32;
    if l_active && onset_l_idx >= shared_start && (onset_l_idx - shared_start) < rir_l.len() {
        direct_sum += rir_l[onset_l_idx - shared_start];
    }
    if r_active && onset_r_idx >= shared_start && (onset_r_idx - shared_start) < rir_r.len() {
        direct_sum += rir_r[onset_r_idx - shared_start];
    }
    if direct_sum < 0.0 {
        for v in &mut rir_l {
            *v = -*v;
        }
        for v in &mut rir_r {
            *v = -*v;
        }
    }

    let norm_l = rir_l.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let norm_r = rir_r.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let shared_norm = (0.5 * (norm_l * norm_l + norm_r * norm_r)).sqrt();
    if shared_norm <= 1e-12 {
        return None;
    }
    for v in &mut rir_l {
        *v = ((*v as f64) / shared_norm) as f32;
    }
    for v in &mut rir_r {
        *v = ((*v as f64) / shared_norm) as f32;
    }
    Some((rir_l, rir_r))
}

// ---------------------------------------------------------------------------
// Thread-safe, byte-bounded in-memory RIR discovery, waveform & spectrum caches
// ---------------------------------------------------------------------------

const MAX_CACHED_RIR_ROOTS: usize = 64;
const MAX_RIR_DISCOVERY_CACHE_BYTES: usize = 4 * 1024 * 1024; // 4 MiB cap on cached path lists/stamps
const MAX_RIR_WAVEFORM_CACHE_BYTES: usize = 128 * 1024 * 1024; // 128 MiB/worker (full corpus ~44 MiB)
const MAX_RIR_SPECTRUM_CACHE_BYTES: usize = 64 * 1024 * 1024; // 64 MiB/worker

static RIR_WAVEFORM_CACHE_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);
static RIR_SPECTRUM_CACHE_ENABLED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(true);
static RIR_GENERATION_COUNTER: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PathStamp {
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    len: u64,
    mtime_secs: i64,
    mtime_nanos: u32,
    #[cfg(unix)]
    ctime_secs: i64,
    #[cfg(unix)]
    ctime_nanos: u32,
}

impl PathStamp {
    fn from_metadata(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                dev: meta.dev(),
                ino: meta.ino(),
                len: meta.len(),
                mtime_secs: meta.mtime(),
                mtime_nanos: meta.mtime_nsec().clamp(0, u32::MAX as i64) as u32,
                ctime_secs: meta.ctime(),
                ctime_nanos: meta.ctime_nsec().clamp(0, u32::MAX as i64) as u32,
            }
        }
        #[cfg(not(unix))]
        {
            let (mtime_secs, mtime_nanos) = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| (d.as_secs() as i64, d.subsec_nanos()))
                .unwrap_or((0, 0));
            Self {
                len: meta.len(),
                mtime_secs,
                mtime_nanos,
            }
        }
    }
}

#[derive(Clone)]
struct CachedRirDiscovery {
    allowed_root: std::path::PathBuf,
    train_subdir_exists: bool,
    train_subdir_stamp: Option<PathStamp>,
    dir_stamps: Vec<(std::path::PathBuf, PathStamp)>,
    files: std::sync::Arc<Vec<std::path::PathBuf>>,
    approx_bytes: usize,
}

impl CachedRirDiscovery {
    fn estimate_bytes(
        allowed_root: &Path,
        dir_stamps: &[(std::path::PathBuf, PathStamp)],
        files: &[std::path::PathBuf],
    ) -> usize {
        let mut total = allowed_root.as_os_str().len() + std::mem::size_of::<Self>();
        for (p, _) in dir_stamps {
            total = total
                .saturating_add(p.as_os_str().len())
                .saturating_add(std::mem::size_of::<(std::path::PathBuf, PathStamp)>());
        }
        for p in files {
            total = total
                .saturating_add(p.as_os_str().len())
                .saturating_add(std::mem::size_of::<std::path::PathBuf>());
        }
        total
    }

    fn is_fresh(&self, canonical_root: &Path) -> bool {
        let train_subdir = canonical_root.join("train");
        match std::fs::symlink_metadata(&train_subdir) {
            Ok(meta) => {
                if !self.train_subdir_exists {
                    return false;
                }
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return false;
                }
                let stamp = PathStamp::from_metadata(&meta);
                if self.train_subdir_stamp != Some(stamp) {
                    return false;
                }
            }
            Err(_) => {
                if self.train_subdir_exists {
                    return false;
                }
            }
        }
        for (dir_path, expected_stamp) in &self.dir_stamps {
            let Ok(meta) = std::fs::symlink_metadata(dir_path) else {
                return false;
            };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return false;
            }
            if PathStamp::from_metadata(&meta) != *expected_stamp {
                return false;
            }
        }
        true
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RirWaveformKey {
    canonical_path: std::path::PathBuf,
    stamp: PathStamp,
    sample_rate: u32,
    max_secs_bits: u64,
    is_stereo: bool,
}

#[derive(Clone)]
enum CachedRirWaveform {
    Mono {
        samples: std::sync::Arc<Vec<f32>>,
        eff_len: usize,
        generation: u64,
    },
    Stereo {
        left: std::sync::Arc<Vec<f32>>,
        right: std::sync::Arc<Vec<f32>>,
        eff_l: usize,
        eff_r: usize,
        generation: u64,
    },
}

impl CachedRirWaveform {
    fn approx_bytes(&self, key: &RirWaveformKey) -> usize {
        // Key is shared via a single Arc<RirWaveformKey> between map and order queue.
        let key_bytes = key
            .canonical_path
            .as_os_str()
            .len()
            .saturating_add(std::mem::size_of::<RirWaveformKey>())
            .saturating_add(2 * std::mem::size_of::<usize>())
            .saturating_add(2 * std::mem::size_of::<std::sync::Arc<RirWaveformKey>>());
        let payload_bytes = match self {
            CachedRirWaveform::Mono { samples, .. } => {
                samples.capacity().saturating_mul(std::mem::size_of::<f32>())
            }
            CachedRirWaveform::Stereo { left, right, .. } => left
                .capacity()
                .saturating_add(right.capacity())
                .saturating_mul(std::mem::size_of::<f32>()),
        };
        key_bytes.saturating_add(payload_bytes)
    }
}

struct ByteBoundedLru<K, V> {
    map: std::collections::HashMap<std::sync::Arc<K>, (V, usize)>,
    order: std::collections::VecDeque<std::sync::Arc<K>>,
    total_bytes: usize,
    max_bytes: usize,
}

impl<K: Eq + std::hash::Hash, V: Clone> ByteBoundedLru<K, V> {
    fn new(max_bytes: usize) -> Self {
        Self {
            map: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            total_bytes: 0,
            max_bytes,
        }
    }

    fn get(&mut self, key: &K) -> Option<V> {
        let (arc_key, val) = self
            .map
            .get_key_value(key)
            .map(|(k, (v, _))| (k.clone(), v.clone()))?;
        if let Some(pos) = self
            .order
            .iter()
            .position(|k| std::sync::Arc::ptr_eq(k, &arc_key) || k.as_ref() == key)
        {
            self.order.remove(pos);
        }
        self.order.push_back(arc_key);
        Some(val)
    }

    fn insert(&mut self, key: K, val: V, bytes: usize) {
        if bytes > self.max_bytes {
            return;
        }
        if let Some((old_arc, (_, old_bytes))) = self.map.remove_entry(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old_bytes);
            if let Some(pos) = self
                .order
                .iter()
                .position(|k| std::sync::Arc::ptr_eq(k, &old_arc) || k.as_ref() == &key)
            {
                self.order.remove(pos);
            }
        }
        while self.total_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some((_, ev_bytes)) = self.map.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(ev_bytes);
            }
        }
        let arc_key = std::sync::Arc::new(key);
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.order.push_back(arc_key.clone());
        self.map.insert(arc_key, (val, bytes));
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.total_bytes = 0;
    }

    #[cfg(test)]
    fn contains_any<F: Fn(&K) -> bool>(&self, pred: F) -> bool {
        self.map.keys().any(|k| pred(k.as_ref()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RirSpectrumVariant {
    StereoPacked,
    StereoDuplicateMono,
    MonoPositivePolarity,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct RirSpectrumKey {
    generation: u64,
    fft_len: usize,
    variant: RirSpectrumVariant,
}

#[derive(Clone)]
struct CachedRirSpectrum {
    b_re: std::sync::Arc<Vec<f32>>,
    b_im: std::sync::Arc<Vec<f32>>,
}

static RIR_DISCOVERY_CACHE: OnceLock<
    std::sync::RwLock<std::collections::HashMap<std::path::PathBuf, CachedRirDiscovery>>,
> = OnceLock::new();

static RIR_WAVEFORM_CACHE: OnceLock<std::sync::Mutex<ByteBoundedLru<RirWaveformKey, CachedRirWaveform>>> =
    OnceLock::new();

static RIR_SPECTRUM_CACHE: OnceLock<std::sync::Mutex<ByteBoundedLru<RirSpectrumKey, CachedRirSpectrum>>> =
    OnceLock::new();

fn rir_discovery_cache(
) -> &'static std::sync::RwLock<std::collections::HashMap<std::path::PathBuf, CachedRirDiscovery>> {
    RIR_DISCOVERY_CACHE.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

fn rir_waveform_cache() -> &'static std::sync::Mutex<ByteBoundedLru<RirWaveformKey, CachedRirWaveform>> {
    RIR_WAVEFORM_CACHE.get_or_init(|| {
        std::sync::Mutex::new(ByteBoundedLru::new(MAX_RIR_WAVEFORM_CACHE_BYTES))
    })
}

fn rir_spectrum_cache() -> &'static std::sync::Mutex<ByteBoundedLru<RirSpectrumKey, CachedRirSpectrum>> {
    RIR_SPECTRUM_CACHE.get_or_init(|| {
        std::sync::Mutex::new(ByteBoundedLru::new(MAX_RIR_SPECTRUM_CACHE_BYTES))
    })
}

fn clear_rir_caches_internal() {
    if let Ok(mut guard) = rir_discovery_cache().write() {
        guard.clear();
    }
    if let Ok(mut guard) = rir_waveform_cache().lock() {
        guard.clear();
    }
    if let Ok(mut guard) = rir_spectrum_cache().lock() {
        guard.clear();
    }
}

fn set_rir_cache_mode_internal(waveform_enabled: bool, spectrum_enabled: bool) {
    RIR_WAVEFORM_CACHE_ENABLED.store(waveform_enabled, std::sync::atomic::Ordering::Relaxed);
    RIR_SPECTRUM_CACHE_ENABLED.store(
        waveform_enabled && spectrum_enabled,
        std::sync::atomic::Ordering::Relaxed,
    );
}

#[pyfunction]
fn clear_rir_caches() {
    clear_rir_caches_internal();
}

#[pyfunction]
fn set_rir_cache_mode(waveform_enabled: bool, spectrum_enabled: bool) {
    set_rir_cache_mode_internal(waveform_enabled, spectrum_enabled);
}

/// Verify that `path` is a non-symlink regular file residing strictly inside `allowed_root`
/// (with no symlinked intermediate components between `allowed_root` and `path`), returning
/// its canonical path and metadata stamp.
fn validate_rir_file_within_root(
    path: &Path,
    allowed_root: Option<&Path>,
) -> Option<(std::path::PathBuf, PathStamp)> {
    let lmeta = std::fs::symlink_metadata(path).ok()?;
    if lmeta.file_type().is_symlink() || !lmeta.file_type().is_file() {
        return None;
    }
    let canonical_path = std::fs::canonicalize(path).ok()?;
    if let Some(root) = allowed_root {
        if !canonical_path.starts_with(root) {
            return None;
        }
        // Walk ancestors from path up to root to reject any symlinked parent component.
        let mut cur = path.parent();
        while let Some(dir) = cur {
            let dmeta = std::fs::symlink_metadata(dir).ok()?;
            if dmeta.file_type().is_symlink() || !dmeta.file_type().is_dir() {
                return None;
            }
            if dir == root {
                break;
            }
            cur = dir.parent();
        }
    }
    let stamp = PathStamp::from_metadata(&lmeta);
    Some((canonical_path, stamp))
}

/// Open `canonical_path`, verify via `fstat` that the opened descriptor matches `stamp_before`,
/// read up to `MAX_CLIP_FILE_BYTES`, and re-validate both the descriptor stamp and path containment
/// within `allowed_root`. Returns `None` on any validation mismatch so swapped/out-of-root audio
/// can never be returned in either cached or uncached mode.
fn read_validated_rir_bytes_with_hook<F>(
    path: &Path,
    canonical_path: &Path,
    stamp_before: PathStamp,
    allowed_root: Option<&Path>,
    after_read_hook: F,
) -> Option<Vec<u8>>
where
    F: FnOnce(),
{
    use std::io::Read;

    let file = std::fs::File::open(canonical_path).ok()?;
    let fd_meta = file.metadata().ok()?;
    if !fd_meta.is_file() || fd_meta.len() > MAX_CLIP_FILE_BYTES {
        return None;
    }
    if PathStamp::from_metadata(&fd_meta) != stamp_before {
        return None;
    }
    let mut bytes = Vec::with_capacity((fd_meta.len() as usize).min(1024 * 1024));
    let limit = MAX_CLIP_FILE_BYTES.saturating_add(1);
    (&file).take(limit).read_to_end(&mut bytes).ok()?;
    if (bytes.len() as u64) > MAX_CLIP_FILE_BYTES {
        return None;
    }
    after_read_hook();
    let fd_meta_after = file.metadata().ok()?;
    if !fd_meta_after.is_file() || PathStamp::from_metadata(&fd_meta_after) != stamp_before {
        return None;
    }
    let (canon_after, stamp_after) = validate_rir_file_within_root(path, allowed_root)?;
    if canon_after != canonical_path || stamp_after != stamp_before {
        return None;
    }
    Some(bytes)
}

fn read_wav_rir_mono_cached(
    path: &Path,
    target_sample_rate: u32,
    max_rir_secs: f64,
    allowed_root: Option<&Path>,
) -> Option<(std::sync::Arc<Vec<f32>>, usize, u64)> {
    read_wav_rir_mono_cached_with_hook(path, target_sample_rate, max_rir_secs, allowed_root, || {})
}

fn read_wav_rir_mono_cached_with_hook<F>(
    path: &Path,
    target_sample_rate: u32,
    max_rir_secs: f64,
    allowed_root: Option<&Path>,
    after_read_hook: F,
) -> Option<(std::sync::Arc<Vec<f32>>, usize, u64)>
where
    F: FnOnce(),
{
    let max_secs = max_rir_secs.clamp(0.1, 6.0);
    let (canonical_path, stamp_before) = validate_rir_file_within_root(path, allowed_root)?;
    let cache_enabled = RIR_WAVEFORM_CACHE_ENABLED.load(std::sync::atomic::Ordering::Relaxed);
    let key = RirWaveformKey {
        canonical_path: canonical_path.clone(),
        stamp: stamp_before,
        sample_rate: target_sample_rate,
        max_secs_bits: max_secs.to_bits(),
        is_stereo: false,
    };
    if cache_enabled {
        if let Ok(mut cache) = rir_waveform_cache().lock() {
            if let Some(CachedRirWaveform::Mono {
                samples,
                eff_len,
                generation,
            }) = cache.get(&key)
            {
                return Some((samples, eff_len, generation));
            }
        }
    }
    // Validate opened file descriptor and post-read containment in BOTH cached and uncached modes.
    let bytes = read_validated_rir_bytes_with_hook(
        path,
        &canonical_path,
        stamp_before,
        allowed_root,
        after_read_hook,
    )?;
    // Decode outside the global lock.
    let decoded = decode_wav_rir_mono_bytes(&bytes, target_sample_rate, max_secs)?;
    let eff_len = effective_rir_len(&decoded);
    let samples = std::sync::Arc::new(decoded);
    if !cache_enabled {
        return Some((samples, eff_len, 0));
    }
    let generation = RIR_GENERATION_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let entry = CachedRirWaveform::Mono {
        samples: samples.clone(),
        eff_len,
        generation,
    };
    let bytes_est = entry.approx_bytes(&key);
    if let Ok(mut cache) = rir_waveform_cache().lock() {
        cache.insert(key, entry, bytes_est);
    }
    Some((samples, eff_len, generation))
}

fn read_wav_rir_stereo_cached(
    path: &Path,
    target_sample_rate: u32,
    max_rir_secs: f64,
    allowed_root: Option<&Path>,
) -> Option<(std::sync::Arc<Vec<f32>>, std::sync::Arc<Vec<f32>>, usize, usize, u64)> {
    read_wav_rir_stereo_cached_with_hook(
        path,
        target_sample_rate,
        max_rir_secs,
        allowed_root,
        || {},
    )
}

fn read_wav_rir_stereo_cached_with_hook<F>(
    path: &Path,
    target_sample_rate: u32,
    max_rir_secs: f64,
    allowed_root: Option<&Path>,
    after_read_hook: F,
) -> Option<(std::sync::Arc<Vec<f32>>, std::sync::Arc<Vec<f32>>, usize, usize, u64)>
where
    F: FnOnce(),
{
    let max_secs = max_rir_secs.clamp(0.1, 6.0);
    let (canonical_path, stamp_before) = validate_rir_file_within_root(path, allowed_root)?;
    let cache_enabled = RIR_WAVEFORM_CACHE_ENABLED.load(std::sync::atomic::Ordering::Relaxed);
    let key = RirWaveformKey {
        canonical_path: canonical_path.clone(),
        stamp: stamp_before,
        sample_rate: target_sample_rate,
        max_secs_bits: max_secs.to_bits(),
        is_stereo: true,
    };
    if cache_enabled {
        if let Ok(mut cache) = rir_waveform_cache().lock() {
            if let Some(CachedRirWaveform::Stereo {
                left,
                right,
                eff_l,
                eff_r,
                generation,
            }) = cache.get(&key)
            {
                return Some((left, right, eff_l, eff_r, generation));
            }
        }
    }
    // Validate opened file descriptor and post-read containment in BOTH cached and uncached modes.
    let bytes = read_validated_rir_bytes_with_hook(
        path,
        &canonical_path,
        stamp_before,
        allowed_root,
        after_read_hook,
    )?;
    let (mut l, mut r) = decode_wav_rir_stereo_bytes(&canonical_path, &bytes, target_sample_rate, max_secs)?;
    l.shrink_to_fit();
    r.shrink_to_fit();
    let eff_l = effective_rir_len(&l);
    let eff_r = effective_rir_len(&r);
    let left = std::sync::Arc::new(l);
    let right = std::sync::Arc::new(r);
    if !cache_enabled {
        return Some((left, right, eff_l, eff_r, 0));
    }
    let generation = RIR_GENERATION_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let entry = CachedRirWaveform::Stereo {
        left: left.clone(),
        right: right.clone(),
        eff_l,
        eff_r,
        generation,
    };
    let bytes_est = entry.approx_bytes(&key);
    if let Ok(mut cache) = rir_waveform_cache().lock() {
        cache.insert(key, entry, bytes_est);
    }
    Some((left, right, eff_l, eff_r, generation))
}

fn get_or_compute_rir_spectrum<F>(
    generation: u64,
    fft_len: usize,
    variant: RirSpectrumVariant,
    compute_fn: F,
) -> Option<CachedRirSpectrum>
where
    F: FnOnce(&mut [f32], &mut [f32]),
{
    if generation == 0 || !RIR_SPECTRUM_CACHE_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let key = RirSpectrumKey {
        generation,
        fft_len,
        variant,
    };
    if let Ok(mut cache) = rir_spectrum_cache().lock() {
        if let Some(spec) = cache.get(&key) {
            return Some(spec);
        }
    }
    // Compute forward FFT outside global cache lock.
    let mut b_re = vec![0.0f32; fft_len];
    let mut b_im = vec![0.0f32; fft_len];
    compute_fn(&mut b_re, &mut b_im);
    with_fft_plan_f32(fft_len, |plan| {
        fft_forward_f32(&mut b_re, &mut b_im, plan);
    });
    let bytes = b_re
        .capacity()
        .saturating_add(b_im.capacity())
        .saturating_mul(std::mem::size_of::<f32>())
        .saturating_add(std::mem::size_of::<RirSpectrumKey>())
        .saturating_add(2 * std::mem::size_of::<usize>())
        .saturating_add(2 * std::mem::size_of::<std::sync::Arc<RirSpectrumKey>>());
    let spec = CachedRirSpectrum {
        b_re: std::sync::Arc::new(b_re),
        b_im: std::sync::Arc::new(b_im),
    };
    if let Ok(mut cache) = rir_spectrum_cache().lock() {
        cache.insert(key, spec.clone(), bytes);
    }
    Some(spec)
}

fn collect_wav_files_recursive(
    dir: &Path,
    allowed_root: &Path,
    out: &mut Vec<std::path::PathBuf>,
    dir_stamps: &mut Vec<(std::path::PathBuf, PathStamp)>,
) {
    if let Ok(meta) = std::fs::symlink_metadata(dir) {
        if !meta.file_type().is_symlink() && meta.is_dir() {
            dir_stamps.push((dir.to_path_buf(), PathStamp::from_metadata(&meta)));
        }
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            // Reject symlinks that could cross split boundaries (e.g. train -> val/test) or escape root.
            continue;
        }
        if ft.is_dir() {
            if let Some(dir_name) = path.file_name().and_then(|n| n.to_str()) {
                if dir_name.eq_ignore_ascii_case("val") || dir_name.eq_ignore_ascii_case("test") {
                    continue;
                }
            }
            if let Ok(canon_dir) = std::fs::canonicalize(&path) {
                if canon_dir.starts_with(allowed_root) {
                    subdirs.push(canon_dir);
                }
            }
        } else if ft.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("wav"))
                .unwrap_or(false)
        {
            if let Ok(canon_file) = std::fs::canonicalize(&path) {
                if canon_file.starts_with(allowed_root) {
                    out.push(canon_file);
                }
            }
        }
    }
    subdirs.sort();
    for subdir in subdirs {
        collect_wav_files_recursive(&subdir, allowed_root, out, dir_stamps);
    }
}

fn discover_rir_bank(rir_dir: &Option<String>) -> (Option<std::path::PathBuf>, Vec<std::path::PathBuf>) {
    let Some(dir_str) = rir_dir else {
        return (None, vec![]);
    };
    let root = Path::new(dir_str);
    let Ok(canonical_root) = std::fs::canonicalize(root) else {
        return (None, vec![]);
    };

    let use_cache = RIR_WAVEFORM_CACHE_ENABLED.load(std::sync::atomic::Ordering::Relaxed);
    if use_cache {
        if let Ok(guard) = rir_discovery_cache().read() {
            if let Some(cached) = guard.get(&canonical_root) {
                if cached.is_fresh(&canonical_root) {
                    return (Some(cached.allowed_root.clone()), (*cached.files).clone());
                }
            }
        }
    }

    let train_subdir = canonical_root.join("train");
    let mut files = Vec::new();
    let mut dir_stamps = Vec::new();
    if let Ok(root_meta) = std::fs::symlink_metadata(&canonical_root) {
        if !root_meta.file_type().is_symlink() && root_meta.is_dir() {
            dir_stamps.push((canonical_root.clone(), PathStamp::from_metadata(&root_meta)));
        }
    }

    let (allowed_root, train_subdir_exists, train_subdir_stamp) = match std::fs::symlink_metadata(&train_subdir) {
        Ok(meta) => {
            // Strict train-only split discovery: reject symlinked train/ dirs (prevents val/test aliasing).
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return (None, vec![]);
            }
            let Ok(canonical_train) = std::fs::canonicalize(&train_subdir) else {
                return (None, vec![]);
            };
            if canonical_train != train_subdir {
                return (None, vec![]);
            }
            collect_wav_files_recursive(&train_subdir, &train_subdir, &mut files, &mut dir_stamps);
            (train_subdir, true, Some(PathStamp::from_metadata(&meta)))
        }
        Err(_) => {
            if let Ok(entries) = std::fs::read_dir(&canonical_root) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let Ok(ft) = entry.file_type() else {
                        continue;
                    };
                    if ft.is_symlink() || !ft.is_file() {
                        continue;
                    }
                    if path
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .map(|ext| ext.eq_ignore_ascii_case("wav"))
                        .unwrap_or(false)
                    {
                        if let Ok(canon_file) = std::fs::canonicalize(&path) {
                            if canon_file.starts_with(&canonical_root) {
                                files.push(canon_file);
                            }
                        }
                    }
                }
            }
            (canonical_root.clone(), false, None)
        }
    };
    files.sort();
    if use_cache {
        let approx_bytes = CachedRirDiscovery::estimate_bytes(&allowed_root, &dir_stamps, &files);
        if approx_bytes <= MAX_RIR_DISCOVERY_CACHE_BYTES {
            let entry = CachedRirDiscovery {
                allowed_root: allowed_root.clone(),
                train_subdir_exists,
                train_subdir_stamp,
                dir_stamps,
                files: std::sync::Arc::new(files.clone()),
                approx_bytes,
            };
            if let Ok(mut guard) = rir_discovery_cache().write() {
                let current_bytes: usize = guard
                    .iter()
                    .filter(|(k, _)| *k != &canonical_root)
                    .map(|(_, v)| v.approx_bytes)
                    .sum();
                if (guard.len() >= MAX_CACHED_RIR_ROOTS && !guard.contains_key(&canonical_root))
                    || current_bytes.saturating_add(approx_bytes) > MAX_RIR_DISCOVERY_CACHE_BYTES
                {
                    guard.clear();
                }
                guard.insert(canonical_root, entry);
            }
        }
    }
    (Some(allowed_root), files)
}

#[allow(dead_code)]
fn discover_rir_files(rir_dir: &Option<String>) -> Vec<std::path::PathBuf> {
    discover_rir_bank(rir_dir).1
}

/// Room-impulse-response reverb augmentation for a single sample using synthetic exponential-decay
/// RIRs or an optional directory of real `.wav` RIR files. Labels are unchanged.
#[allow(dead_code)]
fn reverb_sample<R: Rng>(
    sample: &mut (Vec<f32>, Vec<f32>),
    reverb_probability: f64,
    sample_rate: u32,
    real_rir_files: &[std::path::PathBuf],
    reverb_min_wet: f32,
    reverb_max_wet: f32,
    reverb_max_rt60: f64,
    rng: &mut R,
) {
    reverb_sample_with_root(
        sample,
        reverb_probability,
        sample_rate,
        real_rir_files,
        None,
        reverb_min_wet,
        reverb_max_wet,
        reverb_max_rt60,
        rng,
    );
}

fn reverb_sample_with_root<R: Rng>(
    sample: &mut (Vec<f32>, Vec<f32>),
    reverb_probability: f64,
    sample_rate: u32,
    real_rir_files: &[std::path::PathBuf],
    allowed_root: Option<&Path>,
    reverb_min_wet: f32,
    reverb_max_wet: f32,
    reverb_max_rt60: f64,
    rng: &mut R,
) {
    if reverb_probability <= 0.0
        || !reverb_max_rt60.is_finite()
        || reverb_max_rt60 <= 0.0
        || !reverb_min_wet.is_finite()
        || !reverb_max_wet.is_finite()
        || reverb_min_wet > reverb_max_wet
    {
        return;
    }
    if rng.gen::<f64>() >= reverb_probability {
        return;
    }
    let n = sample.0.len();
    if n == 0 {
        return;
    }

    let min_rt60 = 0.15f64.min(reverb_max_rt60);
    let max_rt60 = reverb_max_rt60;
    let sample_rt60 = |rng: &mut R| -> f64 {
        if max_rt60 > min_rt60 {
            rng.gen_range(min_rt60..=max_rt60)
        } else {
            min_rt60
        }
    };

    enum ReverbRir {
        CachedReal {
            samples: std::sync::Arc<Vec<f32>>,
            eff_len: usize,
            generation: u64,
        },
        Synth(Vec<f32>, Vec<f32>),
    }

    let rir_choice = if !real_rir_files.is_empty() {
        let pick = rng.gen_range(0..real_rir_files.len());
        if let Some((samples, eff_len, generation)) =
            read_wav_rir_mono_cached(&real_rir_files[pick], sample_rate, 2.0, allowed_root)
        {
            ReverbRir::CachedReal {
                samples,
                eff_len,
                generation,
            }
        } else {
            let rt60 = sample_rt60(rng);
            ReverbRir::Synth(
                generate_synthetic_rir(sample_rate, rt60, rng),
                generate_synthetic_rir(sample_rate, rt60, rng),
            )
        }
    } else {
        let rt60 = sample_rt60(rng);
        ReverbRir::Synth(
            generate_synthetic_rir(sample_rate, rt60, rng),
            generate_synthetic_rir(sample_rate, rt60, rng),
        )
    };

    let min_wet = reverb_min_wet.clamp(0.0, 1.0);
    let max_wet = reverb_max_wet.clamp(min_wet, 1.0);
    let wet = if max_wet > min_wet {
        rng.gen_range(min_wet..=max_wet)
    } else {
        min_wet
    };
    let dry = 1.0f32 - wet;
    let orig_rms = stereo_rms(&sample.0, &sample.1);
    let orig_peak = stereo_peak(&sample.0, &sample.1);

    let (ref mut left, ref mut right) = sample;
    match rir_choice {
        ReverbRir::CachedReal {
            samples,
            eff_len,
            generation,
        } => {
            let sig_len = left.len().min(right.len());
            if sig_len > 0 && eff_len > 0 {
                let fft_len = (sig_len + eff_len - 1).next_power_of_two();
                if let Some(spec) = get_or_compute_rir_spectrum(
                    generation,
                    fft_len,
                    RirSpectrumVariant::StereoDuplicateMono,
                    |b_re, b_im| {
                        b_re[..eff_len].copy_from_slice(&samples[..eff_len]);
                        b_im[..eff_len].copy_from_slice(&samples[..eff_len]);
                    },
                ) {
                    fft_convolve_stereo_blend_with_spectrum_in_place(
                        left, right, &spec.b_re, &spec.b_im, fft_len, dry, wet,
                    );
                } else {
                    fft_convolve_stereo_blend_in_place(left, right, &samples, &samples, dry, wet);
                }
            }
        }
        ReverbRir::Synth(rir_l, rir_r) => {
            fft_convolve_stereo_blend_in_place(left, right, &rir_l, &rir_r, dry, wet);
        }
    }
    let max_peak = orig_peak.max(1.0);
    match_rms_and_guard_peak(left, right, orig_rms, max_peak);
}

#[derive(Debug, Copy, Clone)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoeffs {
    fn low_shelf(sample_rate: f64, freq_hz: f64, gain_db: f64, q: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }

    fn high_shelf(sample_rate: f64, freq_hz: f64, gain_db: f64, q: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;

        let b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cos_w0 + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0);
        let a2 = (a + 1.0) - (a - 1.0) * cos_w0 - two_sqrt_a_alpha;

        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }

    fn peaking_eq(sample_rate: f64, freq_hz: f64, gain_db: f64, q: f64) -> Self {
        let a = 10.0f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;

        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }

    fn highpass(sample_rate: f64, freq_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * freq_hz / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);

        let b0 = (1.0 + cos_w0) * 0.5;
        let b1 = -(1.0 + cos_w0);
        let b2 = (1.0 + cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }

    fn lowpass(sample_rate: f64, freq_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * freq_hz / sample_rate;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);

        let b0 = (1.0 - cos_w0) * 0.5;
        let b1 = 1.0 - cos_w0;
        let b2 = (1.0 - cos_w0) * 0.5;
        let a0 = 1.0 + alpha;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;

        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0 }
    }

    #[allow(dead_code)]
    fn apply_in_place(&self, samples: &mut [f32]) {
        // Direct Form II Transposed in f64 for numerical stability
        let mut z1 = 0.0f64;
        let mut z2 = 0.0f64;
        for s in samples.iter_mut() {
            let x = *s as f64;
            let y = self.b0 * x + z1;
            z1 = self.b1 * x - self.a1 * y + z2;
            z2 = self.b2 * x - self.a2 * y;
            *s = y as f32;
        }
    }

    fn apply_cascade_3_in_place(filters: &[BiquadCoeffs; 3], samples: &mut [f32]) {
        // Fused 3-stage Direct Form II Transposed in f64 (single memory pass, states in registers)
        let f0 = filters[0];
        let f1 = filters[1];
        let f2 = filters[2];
        let (mut z01, mut z02) = (0.0f64, 0.0f64);
        let (mut z11, mut z12) = (0.0f64, 0.0f64);
        let (mut z21, mut z22) = (0.0f64, 0.0f64);
        for s in samples.iter_mut() {
            let x0 = *s as f64;
            let y0 = f0.b0 * x0 + z01;
            z01 = f0.b1 * x0 - f0.a1 * y0 + z02;
            z02 = f0.b2 * x0 - f0.a2 * y0;

            let y1 = f1.b0 * y0 + z11;
            z11 = f1.b1 * y0 - f1.a1 * y1 + z12;
            z12 = f1.b2 * y0 - f1.a2 * y1;

            let y2 = f2.b0 * y1 + z21;
            z21 = f2.b1 * y1 - f2.a1 * y2 + z22;
            z22 = f2.b2 * y1 - f2.a2 * y2;

            *s = y2 as f32;
        }
    }

    fn apply_cascade_4_in_place(filters: &[BiquadCoeffs; 4], samples: &mut [f32]) {
        // Fused 4-stage Direct Form II Transposed in f64 (single memory pass, states in registers)
        let f0 = filters[0];
        let f1 = filters[1];
        let f2 = filters[2];
        let f3 = filters[3];
        let (mut z01, mut z02) = (0.0f64, 0.0f64);
        let (mut z11, mut z12) = (0.0f64, 0.0f64);
        let (mut z21, mut z22) = (0.0f64, 0.0f64);
        let (mut z31, mut z32) = (0.0f64, 0.0f64);
        for s in samples.iter_mut() {
            let x0 = *s as f64;
            let y0 = f0.b0 * x0 + z01;
            z01 = f0.b1 * x0 - f0.a1 * y0 + z02;
            z02 = f0.b2 * x0 - f0.a2 * y0;

            let y1 = f1.b0 * y0 + z11;
            z11 = f1.b1 * y0 - f1.a1 * y1 + z12;
            z12 = f1.b2 * y0 - f1.a2 * y1;

            let y2 = f2.b0 * y1 + z21;
            z21 = f2.b1 * y1 - f2.a1 * y2 + z22;
            z22 = f2.b2 * y1 - f2.a2 * y2;

            let y3 = f3.b0 * y2 + z31;
            z31 = f3.b1 * y2 - f3.a1 * y3 + z32;
            z32 = f3.b2 * y2 - f3.a2 * y3;

            *s = y3 as f32;
        }
    }
}

fn log_uniform(lo: f64, hi: f64, rng: &mut impl Rng) -> f64 {
    let lo_c = lo.max(1.0);
    let hi_c = hi.max(lo_c * 1.001);
    (lo_c.ln() + rng.gen::<f64>() * (hi_c.ln() - lo_c.ln())).exp()
}

/// Random microphone / EQ coloration for a single sample using cascaded biquad low-shelf,
/// peaking, and high-shelf filters. Labels are unchanged.
fn eq_sample(
    sample: &mut (Vec<f32>, Vec<f32>),
    eq_probability: f64,
    eq_max_db: f64,
    sample_rate: u32,
    rng: &mut impl Rng,
) {
    if eq_probability <= 0.0 || !eq_max_db.is_finite() || eq_max_db <= 0.0 || sample_rate < 400 {
        return;
    }
    if rng.gen::<f64>() >= eq_probability {
        return;
    }
    if sample.0.is_empty() {
        return;
    }

    let sr = sample_rate as f64;
    let nyquist_margin = 0.45 * sr;

    let low_f = log_uniform(80.0, 350.0f64.min(nyquist_margin * 0.5), rng);
    let low_gain = rng.gen_range(-eq_max_db..=eq_max_db);
    let peak_f = log_uniform(350.0f64.min(nyquist_margin * 0.5), 3500.0f64.min(nyquist_margin * 0.85), rng);
    let peak_gain = rng.gen_range(-eq_max_db..=eq_max_db);
    let peak_q = rng.gen_range(0.7..3.0);
    let high_f = log_uniform(2500.0f64.min(nyquist_margin * 0.7), 7000.0f64.min(nyquist_margin), rng);
    let high_gain = rng.gen_range(-eq_max_db..=eq_max_db);

    let filters = [
        BiquadCoeffs::low_shelf(sr, low_f, low_gain, 0.707),
        BiquadCoeffs::peaking_eq(sr, peak_f, peak_gain, peak_q),
        BiquadCoeffs::high_shelf(sr, high_f, high_gain, 0.707),
    ];

    let orig_rms = stereo_rms(&sample.0, &sample.1);
    let orig_peak = stereo_peak(&sample.0, &sample.1);

    let (ref mut left, ref mut right) = sample;
    BiquadCoeffs::apply_cascade_3_in_place(&filters, left);
    BiquadCoeffs::apply_cascade_3_in_place(&filters, right);
    let max_peak = orig_peak.max(1.0);
    match_rms_and_guard_peak(left, right, orig_rms, max_peak);
}

/// Generate a synthetic small-to-medium room RIR for iPhone/music-stand capture:
/// direct impulse (1.0) at sample 0, 4-6 discrete early reflections at 2..32 ms,
/// and a damped short diffuse tail with RT60 in [0.15, 0.70] s, L2-normalized.
fn generate_synthetic_phone_rir(sample_rate: u32, rt60_secs: f64, rng: &mut impl Rng) -> Vec<f32> {
    let sr = (sample_rate.max(1)) as f64;
    let rir_len = ((rt60_secs * sr).ceil() as usize)
        .clamp(16, (sample_rate as usize).saturating_mul(2).max(16));
    let tau = (rt60_secs / (3.0 * 10.0f64.ln())).max(1e-3);

    let mut rir = vec![0.0f64; rir_len];
    // Direct path at sample 0 preserves exact onset timing.
    rir[0] = 1.0;

    // 4-6 discrete early reflections (music stand / desk / nearby walls) at 2..32 ms.
    let num_early = rng.gen_range(4..=6);
    let min_early = ((0.002 * sr).round() as usize).max(1).min(rir_len.saturating_sub(1));
    let max_early = ((0.032 * sr).round() as usize).max(min_early).min(rir_len.saturating_sub(1));
    for _ in 0..num_early {
        let pos = if min_early == max_early {
            min_early
        } else {
            rng.gen_range(min_early..=max_early)
        };
        let t = (pos as f64) / sr;
        let sign = if rng.gen::<bool>() { 1.0 } else { -1.0 };
        let amp = rng.gen_range(0.18..0.52) * (-t / tau).exp();
        rir[pos] += sign * amp;
    }

    // Damped short diffuse room tail starting after first early reflections (~12 ms).
    let tail_start = ((0.012 * sr).round() as usize).max(1).min(rir_len);
    let noise_dist = Normal::new(0.0f64, 1.0f64).unwrap();
    let damping_alpha = rng.gen_range(0.20..0.60);
    let mut lp_state = 0.0f64;
    let decay_step = (-1.0 / (sr * tau)).exp();
    let mut env = 0.28 * (-(tail_start as f64) / (sr * tau)).exp();
    for i in tail_start..rir_len {
        let raw = noise_dist.sample(rng);
        lp_state = damping_alpha * raw + (1.0 - damping_alpha) * lp_state;
        rir[i] += env * lp_state;
        env *= decay_step;
    }

    let norm = rir.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        rir.iter().map(|&v| (v / norm) as f32).collect()
    } else {
        let mut delta = vec![0.0f32; rir_len];
        delta[0] = 1.0;
        delta
    }
}

/// Realistic iPhone MEMS microphone & music-stand/table room capture augmentation.
///
/// Processes a single mono fold-down channel (2x faster than stereo), then copies back to (L, R):
///   1. Mono fold-down: `0.5 * (L + R)`
///   2. Room / music-stand early reflections (75% real peak-aligned `.wav` RIR if available,
///      else synthetic early-reflection room RIR), wet mix in [0.18, 0.55]
///   3. 4-stage iPhone MEMS biquad EQ (HPF 70-145 Hz, mid-body peaking 240-680 Hz,
///      MEMS presence peaking 2.4-5.2 kHz, gentle LPF 5.6-7.4 kHz)
///   4. Zero-lookahead music-stand RMS AGC (attack 4-15 ms, release 70-180 ms,
///      threshold -22..-13 dBFS after temporary -20 dBFS norm, ratio 2.0-5.0)
///      + 50% chance of subtle `tanh` MEMS preamp soft saturation (drive 1.2-2.5)
///   5. Subtle 1-pole colored MEMS self-noise floor (SNR 28-44 dB)
///   6. RMS-matched and peak-guarded output copied back to `(L, R)`.
///
/// Returns `true` if applied so the caller can skip generic reverb + EQ on the same sample.
#[allow(dead_code)]
fn phone_mic_sample<R: Rng>(
    sample: &mut (Vec<f32>, Vec<f32>),
    phone_mic_probability: f64,
    sample_rate: u32,
    real_rir_files: &[std::path::PathBuf],
    rng: &mut R,
) -> bool {
    phone_mic_sample_with_root(sample, phone_mic_probability, sample_rate, real_rir_files, None, rng)
}

fn phone_mic_sample_with_root<R: Rng>(
    sample: &mut (Vec<f32>, Vec<f32>),
    phone_mic_probability: f64,
    sample_rate: u32,
    real_rir_files: &[std::path::PathBuf],
    allowed_root: Option<&Path>,
    rng: &mut R,
) -> bool {
    if phone_mic_probability <= 0.0
        || !phone_mic_probability.is_finite()
        || sample_rate < 400
        || sample.0.is_empty()
        || sample.1.is_empty()
    {
        return false;
    }
    if rng.gen::<f64>() >= phone_mic_probability {
        return false;
    }

    let n = sample.0.len().min(sample.1.len());
    let orig_rms = stereo_rms(&sample.0, &sample.1);
    let orig_peak = stereo_peak(&sample.0, &sample.1);

    // 1. Mono fold-down (single-channel processing)
    let mut mono = Vec::with_capacity(n);
    for i in 0..n {
        mono.push(0.5 * (sample.0[i] + sample.1[i]));
    }

    // 2. Room / music-stand early reflections
    enum PhoneRir {
        CachedReal {
            samples: std::sync::Arc<Vec<f32>>,
            eff_len: usize,
            generation: u64,
        },
        Synth(Vec<f32>),
    }

    let rir_choice = if !real_rir_files.is_empty() && rng.gen::<f64>() < 0.75 {
        let pick = rng.gen_range(0..real_rir_files.len());
        if let Some((samples, eff_len, generation)) =
            read_wav_rir_mono_cached(&real_rir_files[pick], sample_rate, 2.0, allowed_root)
        {
            PhoneRir::CachedReal {
                samples,
                eff_len,
                generation,
            }
        } else {
            let rt60 = rng.gen_range(0.15f64..=0.70f64);
            PhoneRir::Synth(generate_synthetic_phone_rir(sample_rate, rt60, rng))
        }
    } else {
        let rt60 = rng.gen_range(0.15f64..=0.70f64);
        PhoneRir::Synth(generate_synthetic_phone_rir(sample_rate, rt60, rng))
    };
    let wet = rng.gen_range(0.18f32..=0.55f32);
    let dry = 1.0f32 - wet;
    match rir_choice {
        PhoneRir::CachedReal {
            samples,
            eff_len,
            generation,
        } => {
            if !mono.is_empty() && eff_len > 0 {
                let negate = !samples.is_empty() && samples[0] < 0.0;
                let fft_len = (mono.len() + eff_len - 1).next_power_of_two();
                if let Some(spec) = get_or_compute_rir_spectrum(
                    generation,
                    fft_len,
                    RirSpectrumVariant::MonoPositivePolarity,
                    |b_re, _b_im| {
                        // Ensure positive direct-path polarity at sample 0 BEFORE FFT so
                        // dry+wet always reinforces onsets and matches uncached bits exactly.
                        if negate {
                            for i in 0..eff_len {
                                b_re[i] = -samples[i];
                            }
                        } else {
                            b_re[..eff_len].copy_from_slice(&samples[..eff_len]);
                        }
                    },
                ) {
                    fft_convolve_mono_blend_with_spectrum_in_place(
                        &mut mono, &spec.b_re, &spec.b_im, fft_len, dry, wet,
                    );
                } else if negate {
                    let flipped: Vec<f32> = samples.iter().map(|&v| -v).collect();
                    fft_convolve_mono_blend_in_place(&mut mono, &flipped, dry, wet);
                } else {
                    fft_convolve_mono_blend_in_place(&mut mono, &samples, dry, wet);
                }
            }
        }
        PhoneRir::Synth(rir) => {
            fft_convolve_mono_blend_in_place(&mut mono, &rir, dry, wet);
        }
    }

    // 3. iPhone MEMS 4-stage biquad EQ
    let sr = sample_rate as f64;
    let nyq_cap = 0.47 * sr;
    let q_butter = std::f64::consts::FRAC_1_SQRT_2;

    let hpf_lo = 70.0f64.min(nyq_cap * 0.25);
    let hpf_hi = 145.0f64.min(nyq_cap * 0.35).max(hpf_lo * 1.01);
    let hpf_f = log_uniform(hpf_lo, hpf_hi, rng);

    let mid_lo = 240.0f64.min(nyq_cap * 0.45);
    let mid_hi = 680.0f64.min(nyq_cap * 0.65).max(mid_lo * 1.01);
    let mid_f = log_uniform(mid_lo, mid_hi, rng);
    let mid_gain = rng.gen_range(-5.0f64..=5.5f64);
    let mid_q = rng.gen_range(0.8f64..=2.4f64);

    let pres_lo = 2400.0f64.min(nyq_cap * 0.75);
    let pres_hi = 5200.0f64.min(nyq_cap * 0.90).max(pres_lo * 1.01);
    let pres_f = log_uniform(pres_lo, pres_hi, rng);
    let pres_gain = rng.gen_range(1.0f64..=5.0f64);
    let pres_q = rng.gen_range(0.7f64..=1.8f64);

    let lpf_lo = 5600.0f64.min(nyq_cap * 0.92);
    let lpf_hi = 7400.0f64.min(nyq_cap).max(lpf_lo * 1.01);
    let lpf_f = log_uniform(lpf_lo, lpf_hi, rng);

    let filters = [
        BiquadCoeffs::highpass(sr, hpf_f, q_butter),
        BiquadCoeffs::peaking_eq(sr, mid_f, mid_gain, mid_q),
        BiquadCoeffs::peaking_eq(sr, pres_f, pres_gain, pres_q),
        BiquadCoeffs::lowpass(sr, lpf_f, q_butter),
    ];
    BiquadCoeffs::apply_cascade_4_in_place(&filters, &mut mono);

    // 4. Music-stand AGC / soft limiter + optional MEMS preamp soft saturation
    let attack_ms = rng.gen_range(4.0f64..=15.0f64);
    let release_ms = rng.gen_range(70.0f64..=180.0f64);
    let threshold_db = rng.gen_range(-22.0f64..=-13.0f64);
    let ratio = rng.gen_range(2.0f64..=5.0f64);
    let apply_sat = rng.gen::<f64>() < 0.50;
    let sat_drive = if apply_sat {
        rng.gen_range(1.2f64..=2.5f64)
    } else {
        1.0
    };

    let mono_rms = (mono
        .iter()
        .map(|&v| {
            let vf = v as f64;
            vf * vf
        })
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    if mono_rms > 1e-6 && mono_rms.is_finite() {
        // Temporary -20 dBFS normalization (10^(-20/20) = 0.1) so AGC threshold is level-consistent.
        let norm_scale = 0.1 / mono_rms;
        let alpha_att = (-1.0 / (attack_ms * 1e-3 * sr)).exp();
        let alpha_rel = (-1.0 / (release_ms * 1e-3 * sr)).exp();
        let inv_ratio_comp = 1.0 - 1.0 / ratio;
        let mut env_sq = 0.0f64;

        for s in &mut mono {
            let x = (*s as f64) * norm_scale;
            let x2 = x * x;
            let alpha = if x2 > env_sq { alpha_att } else { alpha_rel };
            env_sq = alpha * env_sq + (1.0 - alpha) * x2;
            let env_rms = env_sq.max(1e-12).sqrt();
            let env_db = 20.0 * env_rms.log10();
            let gain = if env_db > threshold_db {
                let gain_db = -(env_db - threshold_db) * inv_ratio_comp;
                10.0f64.powf(gain_db / 20.0)
            } else {
                1.0
            };
            let mut y = x * gain;
            if apply_sat {
                y = (sat_drive * y).tanh() / sat_drive;
            }
            *s = y as f32;
        }
    }

    // 5. Subtle 1-pole colored MEMS self-noise floor (SNR 28..44 dB)
    let snr_db = rng.gen_range(28.0f64..=44.0f64);
    let color_alpha = rng.gen_range(0.15f64..=0.55f64);
    let post_rms = (mono
        .iter()
        .map(|&v| {
            let vf = v as f64;
            vf * vf
        })
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    if post_rms > 1e-6 && post_rms.is_finite() {
        let target_noise_rms = post_rms * 10.0f64.powf(-snr_db / 20.0);
        // Stationary variance of y[n] = a*w[n] + (1-a)*y[n-1] is a / (2 - a).
        let norm_factor = ((2.0 - color_alpha) / color_alpha).sqrt() * target_noise_rms;
        let noise_dist = Normal::new(0.0f64, 1.0f64).unwrap();
        let mut lp_state = 0.0f64;
        for s in &mut mono {
            let w = noise_dist.sample(rng);
            lp_state = color_alpha * w + (1.0 - color_alpha) * lp_state;
            *s += (lp_state * norm_factor) as f32;
        }
    }

    // 6. Copy mono back to (L, R) and restore level with peak guard
    sample.0[..n].copy_from_slice(&mono);
    sample.1[..n].copy_from_slice(&mono);
    let max_peak = orig_peak.max(1.0);
    match_rms_and_guard_peak(&mut sample.0, &mut sample.1, orig_rms, max_peak);
    true
}

/// Generate a synthetic large-hall RIR (RT60 in [1.2, 3.5] s, up to 4.0 s tail) with
/// direct-path impulse at sample 0, 6-10 early reflections at 8..80 ms, and a damped
/// diffuse reverberation tail, L2-normalized.
fn generate_synthetic_farfield_rir(sample_rate: u32, rt60_secs: f64, rng: &mut impl Rng) -> Vec<f32> {
    let sr = (sample_rate.max(1)) as f64;
    let rir_len = ((rt60_secs * sr).ceil() as usize)
        .clamp(16, (sample_rate as usize).saturating_mul(4).max(16));
    let tau = (rt60_secs / (3.0 * 10.0f64.ln())).max(1e-3);

    let mut rir = vec![0.0f64; rir_len];
    rir[0] = 1.0;

    let num_early = rng.gen_range(6..=10);
    let min_early = ((0.008 * sr).round() as usize).max(1).min(rir_len.saturating_sub(1));
    let max_early = ((0.080 * sr).round() as usize).max(min_early).min(rir_len.saturating_sub(1));
    for _ in 0..num_early {
        let pos = if min_early == max_early {
            min_early
        } else {
            rng.gen_range(min_early..=max_early)
        };
        let t = (pos as f64) / sr;
        let sign = if rng.gen::<bool>() { 1.0 } else { -1.0 };
        let amp = rng.gen_range(0.15..0.55) * (-t / tau).exp();
        rir[pos] += sign * amp;
    }

    let tail_start = ((0.020 * sr).round() as usize).max(1).min(rir_len);
    let noise_dist = Normal::new(0.0f64, 1.0f64).unwrap();
    let damping_alpha = rng.gen_range(0.12..0.42);
    let mut lp_state = 0.0f64;
    let decay_step = (-1.0 / (sr * tau)).exp();
    let mut env = 0.35 * (-(tail_start as f64) / (sr * tau)).exp();
    for i in tail_start..rir_len {
        let raw = noise_dist.sample(rng);
        lp_state = damping_alpha * raw + (1.0 - damping_alpha) * lp_state;
        rir[i] += env * lp_state;
        env *= decay_step;
    }

    let norm = rir.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if norm > 1e-12 {
        rir.iter().map(|&v| (v / norm) as f32).collect()
    } else {
        let mut delta = vec![0.0f32; rir_len];
        delta[0] = 1.0;
        delta
    }
}

/// Synthesize a realistic stereo public-space ambient roar with 80-95% of energy below 500 Hz
/// (cascaded 2-stage low-pass roar + faint broadband air floor + mild stereo decorrelation).
fn generate_synthetic_farfield_ambient_bed(
    window_len: usize,
    sample_rate: u32,
    rng: &mut impl Rng,
) -> (Vec<f32>, Vec<f32>) {
    if window_len == 0 {
        return (Vec::new(), Vec::new());
    }
    let sr = (sample_rate.max(400)) as f64;
    let nyq_cap = 0.45 * sr;
    let cutoff = log_uniform(
        180.0f64.min(nyq_cap * 0.5),
        420.0f64.min(nyq_cap * 0.85),
        rng,
    );
    let q_butter = std::f64::consts::FRAC_1_SQRT_2;
    let lpf1 = BiquadCoeffs::lowpass(sr, cutoff, q_butter);
    let lpf2 = BiquadCoeffs::lowpass(sr, (cutoff * 1.15).min(nyq_cap), q_butter);
    let air_rel_gain = 10.0f64.powf(rng.gen_range(-20.0f64..=-13.0f64) / 20.0) as f32;
    let side_weight = rng.gen_range(0.15f32..=0.40f32);

    // Warm up filters with 256 samples to eliminate start-of-window transient dip.
    let warmup = 256usize;
    let total = window_len + warmup;
    let noise_dist = Normal::new(0.0f64, 1.0f64).unwrap();
    let mut left_raw = Vec::with_capacity(total);
    let mut right_raw = Vec::with_capacity(total);
    let mut air_l = Vec::with_capacity(window_len);
    let mut air_r = Vec::with_capacity(window_len);
    let mut pink_l = 0.0f64;
    let mut pink_r = 0.0f64;

    for i in 0..total {
        let common = noise_dist.sample(rng) as f32;
        let diff_l = noise_dist.sample(rng) as f32;
        let diff_r = noise_dist.sample(rng) as f32;
        left_raw.push(common + side_weight * diff_l);
        right_raw.push(common + side_weight * diff_r);
        if i >= warmup {
            let w_l = noise_dist.sample(rng);
            let w_r = noise_dist.sample(rng);
            pink_l = 0.25 * w_l + 0.75 * pink_l;
            pink_r = 0.25 * w_r + 0.75 * pink_r;
            air_l.push(pink_l as f32);
            air_r.push(pink_r as f32);
        }
    }

    lpf1.apply_in_place(&mut left_raw);
    lpf2.apply_in_place(&mut left_raw);
    lpf1.apply_in_place(&mut right_raw);
    lpf2.apply_in_place(&mut right_raw);

    let mut out_l = left_raw[warmup..].to_vec();
    let mut out_r = right_raw[warmup..].to_vec();
    let roar_rms = stereo_rms(&out_l, &out_r);
    let air_rms = stereo_rms(&air_l, &air_r);
    if roar_rms > 1e-8 && air_rms > 1e-8 {
        let air_scale = ((roar_rms / air_rms) as f32) * air_rel_gain;
        for i in 0..window_len {
            out_l[i] += air_l[i] * air_scale;
            out_r[i] += air_r[i] * air_scale;
        }
    }
    (out_l, out_r)
}

/// Positive far-field ambient mixing SNR bounds (uniform `U(-4.0, +10.0]` dB).
/// Reverted from PR #84's 50/50 hard-SNR split after `v0.6.0` evaluation showed
/// starving `> 0 dB` exposure regressed `large_hall_clean` and `heathrow_like_-4dB`.
const FARFIELD_SNR_MIN_DB: f64 = -4.0;
const FARFIELD_SNR_MAX_DB: f64 = 10.0;

/// Fraction of far-field positives that skip the ambient bed (bed-free large-hall sub-tier).
/// Half of bed-free positives (`12.5%` overall) use exact `wet = 1.0`, and half (`12.5%` overall)
/// draw `wet ~ U(0.85, 1.0)`. The remaining `75%` noisy sub-tier uses `wet ~ U(0.55, 0.90)`.
const FARFIELD_BED_FREE_PROB: f64 = 0.25;
const FARFIELD_BED_FREE_FULL_WET_PROB: f64 = 0.50;
const FARFIELD_BED_FREE_MIN_WET: f32 = 0.85;
const FARFIELD_NOISY_MIN_WET: f32 = 0.55;
const FARFIELD_NOISY_MAX_WET: f32 = 0.90;

/// Shared symmetric far-field level stage constants (used identically by BOTH positives & negatives):
/// - `50%` production-normalized mode: pre-scale non-silent audio to a realistic microphone level
///   `U(-25.5, -6.0)` dBFS (RMS >= `0.0531 > 0.05`, guaranteeing `peak > 0.05` on 100% of
///   non-silent waveforms including crest-factor-1 square waves) and apply the exact production
///   `normalize_stereo_samples` gate (`peak > 0.05` -> shared stereo gain `sqrt(1 / variance)` to
///   unit RMS `1.0`, NO artificial `1.5` peak cap).
/// - `50%` raw unnormalized mode: scale stereo by one shared gain to `U(-40.0, -6.0)` dBFS with
///   shared `max_peak = 6.0` (identical for positives and negatives -> ZERO negative-only dead zone).
const FARFIELD_PROD_NORM_PROB: f64 = 0.50;
const FARFIELD_PROD_PRE_MIN_DB: f64 = -25.5;
const FARFIELD_PROD_PRE_MAX_DB: f64 = -6.0;
const FARFIELD_PROD_NORM_PEAK_GATE: f32 = 0.05;
const FARFIELD_RAW_MIN_DB: f64 = -40.0;
const FARFIELD_RAW_MAX_DB: f64 = -6.0;
const FARFIELD_RAW_MAX_PEAK: f32 = 6.0;

#[derive(Debug, Copy, Clone, PartialEq)]
struct FarFieldPositiveParams {
    bed_free: bool,
    wet: f32,
}

/// Sample positive far-field sub-tier (`25%` bed-free vs `75%` noisy) and reverb wet ratio.
fn sample_farfield_positive_params<R: Rng>(rng: &mut R) -> FarFieldPositiveParams {
    let bed_free = rng.gen::<f64>() < FARFIELD_BED_FREE_PROB;
    let wet = if bed_free {
        if rng.gen::<f64>() < FARFIELD_BED_FREE_FULL_WET_PROB {
            1.0f32
        } else {
            rng.gen_range(FARFIELD_BED_FREE_MIN_WET..=1.0f32)
        }
    } else {
        rng.gen_range(FARFIELD_NOISY_MIN_WET..=FARFIELD_NOISY_MAX_WET)
    };
    FarFieldPositiveParams { bed_free, wet }
}

/// Sample positive far-field piano-to-ambient SNR in dB uniformly from `[-4.0, +10.0]`.
fn sample_farfield_snr_db<R: Rng>(rng: &mut R) -> f64 {
    rng.gen_range(FARFIELD_SNR_MIN_DB..=FARFIELD_SNR_MAX_DB)
}

/// Apply the shared symmetric far-field final level stage to stereo audio in-place:
///   - `50%` production-normalized mode: pre-scale non-silent audio to `U(-25.5, -6)` dBFS and apply
///     the exact production `normalize_stereo_samples` gate (`peak > 0.05` -> shared stereo gain
///     `sqrt(1 / variance)` to unit RMS `1.0`, NO `1.5` peak cap).
///   - `50%` raw unnormalized mode: scale stereo by one shared gain to `U(-40, -6)` dBFS with
///     `max_peak = 6.0`.
/// Used identically by both `farfield_positive_sample_with_root` and `farfield_negative_sample`
/// so there is zero negative-only dead zone and symmetric level handling across both roles.
fn apply_farfield_level_stage<R: Rng>(left: &mut [f32], right: &mut [f32], rng: &mut R) {
    let n = left.len().min(right.len());
    if n == 0 {
        return;
    }
    let left = &mut left[..n];
    let right = &mut right[..n];
    for s in left.iter_mut().chain(right.iter_mut()) {
        if !s.is_finite() {
            *s = 0.0;
        }
    }

    let use_prod_norm = rng.gen::<f64>() < FARFIELD_PROD_NORM_PROB;
    let mix_rms = stereo_rms(left, right);

    if use_prod_norm {
        let pre_db = rng.gen_range(FARFIELD_PROD_PRE_MIN_DB..=FARFIELD_PROD_PRE_MAX_DB);
        if mix_rms.is_finite() && mix_rms > 0.0 {
            let pre_rms = 10.0f64.powf(pre_db / 20.0);
            let pre_scale = pre_rms / mix_rms;
            if pre_scale.is_finite() && pre_scale > 0.0 {
                for i in 0..n {
                    let l = ((left[i] as f64) * pre_scale) as f32;
                    let r = ((right[i] as f64) * pre_scale) as f32;
                    left[i] = if l.is_finite() { l } else { 0.0 };
                    right[i] = if r.is_finite() { r } else { 0.0 };
                }
            }
        }
        let total_max = stereo_peak(left, right);
        if total_max > FARFIELD_PROD_NORM_PEAK_GATE && total_max.is_finite() {
            let total_elements = (n * 2) as f64;
            let variance = left
                .iter()
                .zip(right.iter())
                .fold(0.0f64, |acc, (&l, &r)| {
                    acc + ((l as f64).powi(2) + (r as f64).powi(2)) / total_elements
                });
            if variance > 0.0 && variance.is_finite() {
                let adjustment = (1.0 / variance).sqrt();
                if adjustment.is_finite() && adjustment > 0.0 {
                    for i in 0..n {
                        let l = ((left[i] as f64) * adjustment) as f32;
                        let r = ((right[i] as f64) * adjustment) as f32;
                        left[i] = if l.is_finite() { l } else { 0.0 };
                        right[i] = if r.is_finite() { r } else { 0.0 };
                    }
                }
            }
        }
    } else {
        let target_db = rng.gen_range(FARFIELD_RAW_MIN_DB..=FARFIELD_RAW_MAX_DB);
        if mix_rms.is_finite() && mix_rms > 0.0 {
            let target_rms = 10.0f64.powf(target_db / 20.0);
            let mut scale = target_rms / mix_rms;
            let peak = stereo_peak(left, right) as f64;
            let max_peak = FARFIELD_RAW_MAX_PEAK as f64;
            if peak * scale > max_peak && peak > 0.0 {
                scale = max_peak / peak;
            }
            if scale.is_finite() && scale > 0.0 {
                for i in 0..n {
                    let l = ((left[i] as f64) * scale) as f32;
                    let r = ((right[i] as f64) * scale) as f32;
                    left[i] = if l.is_finite() { l } else { 0.0 };
                    right[i] = if r.is_finite() { r } else { 0.0 };
                }
            }
        }
    }
}

/// Apply far-field public-space acoustic chain to a positive piano window:
///   1. Large-hall RIR convolution (RT60 in [1.2, 3.5] s):
///      - `25%` bed-free large-hall sub-tier (`12.5%` exact `wet = 1.0`, `12.5%` `wet ~ U(0.85, 1.0)`),
///        skipping ambient bed mixing completely.
///      - `75%` noisy large-hall sub-tier (`wet ~ U(0.55, 0.90)`).
///   2. Optional distance air-absorption low-pass filter (50% chance, 2.5-6 kHz).
///   3. Continuous ambient bed mixing (75% noisy sub-tier only; real `farfield_dir` bank if
///      provided, else synthetic <500 Hz-dominant terminal roar) at uniform SNR in [-4, +10] dB.
///   4. Shared symmetric level stage (`50%` production-normalized unit RMS `1.0` vs `50%` raw
///      unnormalized `U(-40, -6)` dBFS with `max_peak = 6.0`).
#[allow(dead_code)]
fn farfield_positive_sample<R: Rng>(
    sample: &mut (Vec<f32>, Vec<f32>),
    sample_rate: u32,
    hall_rir_files: &[std::path::PathBuf],
    ambient_bank: Option<&DistractorBank>,
    rng: &mut R,
) -> Result<(), String> {
    farfield_positive_sample_with_root(sample, sample_rate, hall_rir_files, None, ambient_bank, rng)
}

fn farfield_positive_sample_with_root<R: Rng>(
    sample: &mut (Vec<f32>, Vec<f32>),
    sample_rate: u32,
    hall_rir_files: &[std::path::PathBuf],
    allowed_root: Option<&Path>,
    ambient_bank: Option<&DistractorBank>,
    rng: &mut R,
) -> Result<(), String> {
    let n = sample.0.len().min(sample.1.len());
    if n == 0 || sample_rate < 400 {
        return Ok(());
    }

    let orig_rms = stereo_rms(&sample.0, &sample.1);
    let orig_peak = stereo_peak(&sample.0, &sample.1);
    let ff_params = sample_farfield_positive_params(rng);

    // 1. Large-hall direct-aligned RIR convolution (preserves true stereo L/R hall RIRs)
    enum FarfieldRir {
        CachedReal {
            left: std::sync::Arc<Vec<f32>>,
            right: std::sync::Arc<Vec<f32>>,
            eff_l: usize,
            eff_r: usize,
            generation: u64,
        },
        Synth(Vec<f32>, Vec<f32>),
    }

    let rir_choice = if !hall_rir_files.is_empty() && rng.gen::<f64>() < 0.75 {
        let pick = rng.gen_range(0..hall_rir_files.len());
        if let Some((left, right, eff_l, eff_r, generation)) =
            read_wav_rir_stereo_cached(&hall_rir_files[pick], sample_rate, 4.0, allowed_root)
        {
            FarfieldRir::CachedReal {
                left,
                right,
                eff_l,
                eff_r,
                generation,
            }
        } else {
            let rt60 = rng.gen_range(1.2f64..=3.5f64);
            FarfieldRir::Synth(
                generate_synthetic_farfield_rir(sample_rate, rt60, rng),
                generate_synthetic_farfield_rir(sample_rate, rt60, rng),
            )
        }
    } else {
        let rt60 = rng.gen_range(1.2f64..=3.5f64);
        FarfieldRir::Synth(
            generate_synthetic_farfield_rir(sample_rate, rt60, rng),
            generate_synthetic_farfield_rir(sample_rate, rt60, rng),
        )
    };
    let wet = ff_params.wet;
    let dry = 1.0f32 - wet;
    match rir_choice {
        FarfieldRir::CachedReal {
            left,
            right,
            eff_l,
            eff_r,
            generation,
        } => {
            let sig_len = sample.0.len().min(sample.1.len());
            let max_ker = eff_l.max(eff_r);
            if sig_len > 0 && max_ker > 0 {
                let fft_len = (sig_len + max_ker - 1).next_power_of_two();
                if let Some(spec) = get_or_compute_rir_spectrum(
                    generation,
                    fft_len,
                    RirSpectrumVariant::StereoPacked,
                    |b_re, b_im| {
                        b_re[..eff_l].copy_from_slice(&left[..eff_l]);
                        b_im[..eff_r].copy_from_slice(&right[..eff_r]);
                    },
                ) {
                    fft_convolve_stereo_blend_with_spectrum_in_place(
                        &mut sample.0,
                        &mut sample.1,
                        &spec.b_re,
                        &spec.b_im,
                        fft_len,
                        dry,
                        wet,
                    );
                } else {
                    fft_convolve_stereo_blend_in_place(
                        &mut sample.0,
                        &mut sample.1,
                        &left,
                        &right,
                        dry,
                        wet,
                    );
                }
            }
        }
        FarfieldRir::Synth(rir_l, rir_r) => {
            fft_convolve_stereo_blend_in_place(
                &mut sample.0,
                &mut sample.1,
                &rir_l,
                &rir_r,
                dry,
                wet,
            );
        }
    }
    match_rms_and_guard_peak(&mut sample.0, &mut sample.1, orig_rms, orig_peak.max(1.0));

    // 2. Optional distance air-absorption low-pass filter (2.5 - 6.0 kHz)
    if rng.gen::<f64>() < 0.50 {
        let sr = sample_rate as f64;
        let nyq_cap = 0.46 * sr;
        let lo = 2500.0f64.min(nyq_cap * 0.7);
        let hi = 6000.0f64.min(nyq_cap).max(lo * 1.01);
        let cutoff = log_uniform(lo, hi, rng);
        let lpf = BiquadCoeffs::lowpass(sr, cutoff, std::f64::consts::FRAC_1_SQRT_2);
        let pre_eq_rms = stereo_rms(&sample.0, &sample.1);
        let pre_eq_peak = stereo_peak(&sample.0, &sample.1);
        lpf.apply_in_place(&mut sample.0);
        lpf.apply_in_place(&mut sample.1);
        match_rms_and_guard_peak(
            &mut sample.0,
            &mut sample.1,
            pre_eq_rms,
            pre_eq_peak.max(1.0),
        );
    }

    // 3 & 4. Continuous ambient bed mixing (75% noisy sub-tier only; 25% bed-free skips bed & SNR)
    if !ff_params.bed_free {
        let (bed_l, bed_r) = match ambient_bank {
            Some(bank) => match sample_continuous_ambient_crop(bank, n, sample_rate, rng)? {
                Some(bed) => bed,
                None => generate_synthetic_farfield_ambient_bed(n, sample_rate, rng),
            },
            None => generate_synthetic_farfield_ambient_bed(n, sample_rate, rng),
        };

        // Mix piano + ambient bed at uniform SNR in [-4, +10] dB
        let piano_rms = stereo_rms(&sample.0, &sample.1);
        let bed_rms = stereo_rms(&bed_l, &bed_r);
        if bed_rms.is_finite() && bed_rms >= 1e-7 {
            if piano_rms.is_finite() && piano_rms >= 1e-5 {
                let snr_db = sample_farfield_snr_db(rng);
                let n_scale = ((piano_rms / bed_rms) * 10.0f64.powf(-snr_db / 20.0)) as f32;
                if n_scale.is_finite() && n_scale > 0.0 {
                    for i in 0..n {
                        let nl = sample.0[i] + bed_l[i] * n_scale;
                        let nr = sample.1[i] + bed_r[i] * n_scale;
                        if nl.is_finite() {
                            sample.0[i] = nl;
                        }
                        if nr.is_finite() {
                            sample.1[i] = nr;
                        }
                    }
                }
            } else {
                // Silent piano window: fill with ambient bed without exploding SNR scale
                sample.0[..n].copy_from_slice(&bed_l[..n]);
                sample.1[..n].copy_from_slice(&bed_r[..n]);
            }
        }
    }

    // 5. Shared symmetric level stage (50% prod-norm unit RMS vs 50% raw U(-40, -6) dBFS)
    apply_farfield_level_stage(&mut sample.0, &mut sample.1, rng);
    Ok(())
}

/// Replace a window with a pure far-field ambient bed scaled via the exact same symmetric
/// level stage as `farfield_positive_sample_with_root` (50% production-normalized unit RMS `1.0`
/// vs 50% raw `U(-40, -6)` dBFS with `max_peak = 6.0`) and hard-zero all piano/pedal event
/// targets (`pedal_mask = 1.0`, bypassing label smoothing).
fn farfield_negative_sample<R: Rng>(
    sample: &mut (Vec<f32>, Vec<f32>),
    events: &mut [Vec<f32>],
    sample_rate: u32,
    ambient_bank: Option<&DistractorBank>,
    rng: &mut R,
) -> Result<(), String> {
    let n = sample.0.len().min(sample.1.len());
    if n == 0 {
        return Ok(());
    }

    let (mut bed_l, mut bed_r) = match ambient_bank {
        Some(bank) => match sample_continuous_ambient_crop(bank, n, sample_rate, rng)? {
            Some(bed) => bed,
            None => generate_synthetic_farfield_ambient_bed(n, sample_rate, rng),
        },
        None => generate_synthetic_farfield_ambient_bed(n, sample_rate, rng),
    };

    apply_farfield_level_stage(&mut bed_l, &mut bed_r, rng);

    sample.0 = bed_l;
    sample.1 = bed_r;
    for frame in events.iter_mut() {
        frame.fill(0.0);
        frame[PEDAL_MASK_INDEX] = 1.0;
    }
    Ok(())
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum FarFieldRole {
    None,
    Positive,
    Negative,
}

fn label_smoothing_sample(events: &mut [Vec<f32>], alpha: f32) {
    if alpha <= 0.0 {
        return;
    }
    let hi = 1.0 - alpha;
    for frame in events.iter_mut() {
        for (event_idx, val) in frame.iter_mut().enumerate() {
            // Never apply binary label smoothing to continuous velocity, pedal_mask, or velocity_mask
            if (VELOCITY_OFFSET..PEDAL_OFFSET).contains(&event_idx)
                || (PEDAL_MASK_INDEX..PACKED_TARGET_DIM).contains(&event_idx)
            {
                continue;
            }
            *val = val.min(hi).max(alpha);
        }
    }
}

#[derive(Debug, Clone)]
#[pyclass(from_py_object)]
struct DatasetTransfromSettings {
    #[pyo3(get, set)]
    pan_probability: f64,

    #[pyo3(get)]
    channel_switch_probability: f64,

    #[pyo3(get, set)]
    gain_probability: f64,

    #[pyo3(get, set)]
    noise_probability: f64,

    #[pyo3(get, set)]
    label_smoothing_alpha: f32,

    #[pyo3(get)]
    tuning_jitter_probability: f64,

    #[pyo3(get, set)]
    reverb_probability: f64,

    #[pyo3(get, set)]
    eq_probability: f64,

    #[pyo3(get, set)]
    rir_dir: Option<String>,

    #[pyo3(get, set)]
    seed: Option<u64>,

    #[pyo3(get, set)]
    gain_max_db: f64,

    #[pyo3(get, set)]
    eq_max_db: f64,

    #[pyo3(get, set)]
    reverb_min_wet: f32,

    #[pyo3(get, set)]
    reverb_max_wet: f32,

    #[pyo3(get, set)]
    reverb_max_rt60: f64,

    #[pyo3(get, set)]
    distractor_dir: Option<String>,

    #[pyo3(get, set)]
    distractor_probability: f64,

    #[pyo3(get, set)]
    distractor_negative_probability: f64,

    #[pyo3(get, set)]
    distractor_split: String,

    #[pyo3(get)]
    phone_mic_probability: f64,

    #[pyo3(get)]
    mono_fold_probability: f64,

    #[pyo3(get)]
    farfield_probability: f64,

    #[pyo3(get)]
    farfield_negative_probability: f64,

    #[pyo3(get)]
    farfield_dir: Option<String>,

    #[pyo3(get)]
    farfield_rir_dir: Option<String>,

    #[pyo3(get)]
    farfield_split: String,
}

fn validate_transform_ranges(
    gain_max_db: f64,
    eq_max_db: f64,
    reverb_min_wet: f32,
    reverb_max_wet: f32,
    reverb_max_rt60: f64,
) -> Result<(), String> {
    if !gain_max_db.is_finite() || gain_max_db < 0.0 {
        return Err(format!("gain_max_db must be finite and >= 0.0, got {}", gain_max_db));
    }
    if !eq_max_db.is_finite() || eq_max_db < 0.0 {
        return Err(format!("eq_max_db must be finite and >= 0.0, got {}", eq_max_db));
    }
    if !reverb_min_wet.is_finite() || !(0.0..=1.0).contains(&reverb_min_wet) {
        return Err(format!(
            "reverb_min_wet must be finite and in [0.0, 1.0], got {}",
            reverb_min_wet
        ));
    }
    if !reverb_max_wet.is_finite() || !(0.0..=1.0).contains(&reverb_max_wet) {
        return Err(format!(
            "reverb_max_wet must be finite and in [0.0, 1.0], got {}",
            reverb_max_wet
        ));
    }
    if reverb_min_wet > reverb_max_wet {
        return Err(format!(
            "reverb_min_wet ({}) must be <= reverb_max_wet ({})",
            reverb_min_wet, reverb_max_wet
        ));
    }
    if !reverb_max_rt60.is_finite() || reverb_max_rt60 <= 0.0 {
        return Err(format!(
            "reverb_max_rt60 must be finite and > 0.0, got {}",
            reverb_max_rt60
        ));
    }
    Ok(())
}

fn validate_unit_probability(name: &str, value: f64) -> Result<(), String> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(format!(
            "{} must be finite and in [0.0, 1.0], got {}",
            name, value
        ));
    }
    Ok(())
}

fn extract_f64_no_bool(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<f64> {
    if obj.is_instance_of::<PyBool>()
        || obj
            .get_type()
            .name()
            .map(|n| n == "bool" || n == "bool_")
            .unwrap_or(false)
    {
        return Err(PyValueError::new_err(format!(
            "{} must be a finite float, not bool",
            name
        )));
    }
    obj.extract::<f64>()
}

fn extract_f64_no_bool_arg(obj: &Bound<'_, PyAny>) -> PyResult<f64> {
    extract_f64_no_bool(obj, "probability")
}

fn validate_distractor_settings(
    distractor_dir: &Option<String>,
    distractor_probability: f64,
    distractor_negative_probability: f64,
    distractor_split: &str,
) -> Result<(), String> {
    if !distractor_probability.is_finite() || !(0.0..=1.0).contains(&distractor_probability) {
        return Err(format!(
            "distractor_probability must be finite and in [0.0, 1.0], got {}",
            distractor_probability
        ));
    }
    if !distractor_negative_probability.is_finite()
        || !(0.0..=1.0).contains(&distractor_negative_probability)
    {
        return Err(format!(
            "distractor_negative_probability must be finite and in [0.0, 1.0], got {}",
            distractor_negative_probability
        ));
    }
    if distractor_probability + distractor_negative_probability > 1.0 {
        return Err(format!(
            "distractor_probability ({}) + distractor_negative_probability ({}) must be <= 1.0",
            distractor_probability, distractor_negative_probability
        ));
    }
    if distractor_probability > 0.0 || distractor_negative_probability > 0.0 {
        let has_dir = distractor_dir
            .as_deref()
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false);
        if !has_dir {
            return Err(
                "distractor_dir must be provided when distractor_probability > 0 or distractor_negative_probability > 0"
                    .to_string(),
            );
        }
        if distractor_split.trim().is_empty() {
            return Err("distractor_split must be a non-empty string".to_string());
        }
    }
    Ok(())
}

fn load_distractor_bank_if_enabled(
    settings: &DatasetTransfromSettings,
    sample_rate: u32,
) -> Result<Option<std::sync::Arc<DistractorBank>>, String> {
    if settings.distractor_probability <= 0.0 && settings.distractor_negative_probability <= 0.0 {
        return Ok(None);
    }
    let dir = settings
        .distractor_dir
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| {
            "distractor_dir must be provided when distractor probabilities are > 0".to_string()
        })?;
    let bank = DistractorBank::load_cached(dir, &settings.distractor_split, sample_rate)?;
    Ok(Some(bank))
}

fn has_heldout_split_component(path: &Path) -> bool {
    path.components().any(|comp| {
        matches!(
            comp,
            std::path::Component::Normal(name)
                if name.eq_ignore_ascii_case("val") || name.eq_ignore_ascii_case("test")
        )
    })
}

fn validate_farfield_settings(
    farfield_dir: &Option<String>,
    farfield_rir_dir: &Option<String>,
    farfield_probability: f64,
    farfield_negative_probability: f64,
    farfield_split: &str,
) -> Result<(), String> {
    validate_unit_probability("farfield_probability", farfield_probability)?;
    validate_unit_probability("farfield_negative_probability", farfield_negative_probability)?;
    if farfield_probability + farfield_negative_probability > 1.0 {
        return Err(format!(
            "farfield_probability ({}) + farfield_negative_probability ({}) must be <= 1.0",
            farfield_probability, farfield_negative_probability
        ));
    }
    if farfield_split != "train" {
        return Err(format!(
            "farfield_split for training transforms must be 'train', got '{}'",
            farfield_split
        ));
    }
    if let Some(rir_dir) = farfield_rir_dir.as_deref().filter(|s| !s.trim().is_empty()) {
        if has_heldout_split_component(Path::new(rir_dir)) {
            return Err(format!(
                "farfield_rir_dir '{}' must not reference a held-out val/test split directory",
                rir_dir
            ));
        }
    }
    if let Some(dir) = farfield_dir.as_deref().filter(|s| !s.trim().is_empty()) {
        if has_heldout_split_component(Path::new(dir)) {
            return Err(format!(
                "farfield_dir '{}' must not reference a held-out val/test split directory",
                dir
            ));
        }
    }
    Ok(())
}

fn resolve_farfield_ambient_dir(dir: &str) -> String {
    let base = Path::new(dir);
    let nested = base.join("ambient");
    if nested.join("manifest.json").is_file() {
        return nested.to_string_lossy().into_owned();
    }
    dir.to_owned()
}

fn resolve_farfield_rir_dir(
    farfield_rir_dir: &Option<String>,
    farfield_dir: &Option<String>,
) -> Option<String> {
    if let Some(explicit) = farfield_rir_dir.as_deref().filter(|s| !s.trim().is_empty()) {
        let p = Path::new(explicit);
        if let Ok(canon) = std::fs::canonicalize(p) {
            if has_heldout_split_component(&canon) {
                return None;
            }
        }
        return Some(explicit.to_owned());
    }
    let root = farfield_dir.as_deref().filter(|s| !s.trim().is_empty())?;
    let base = Path::new(root);
    let Ok(canon_base) = std::fs::canonicalize(base) else {
        return None;
    };
    if has_heldout_split_component(&canon_base) {
        return None;
    }
    for candidate in ["rirs_stereo", "rirs_mono"] {
        let sub = base.join(candidate);
        let Ok(meta) = std::fs::symlink_metadata(&sub) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        let Ok(canon_sub) = std::fs::canonicalize(&sub) else {
            continue;
        };
        if canon_sub.starts_with(&canon_base) && !has_heldout_split_component(&canon_sub) {
            return Some(sub.to_string_lossy().into_owned());
        }
    }
    None
}

fn load_farfield_bank_if_enabled(
    settings: &DatasetTransfromSettings,
    sample_rate: u32,
) -> Result<Option<std::sync::Arc<DistractorBank>>, String> {
    if settings.farfield_probability <= 0.0 && settings.farfield_negative_probability <= 0.0 {
        return Ok(None);
    }
    let Some(dir) = settings.farfield_dir.as_deref().filter(|s| !s.trim().is_empty()) else {
        return Ok(None);
    };
    let resolved_dir = resolve_farfield_ambient_dir(dir);
    let bank = DistractorBank::load_cached(&resolved_dir, &settings.farfield_split, sample_rate)?;
    Ok(Some(bank))
}

impl DatasetTransfromSettings {
    #[allow(clippy::too_many_arguments)]
    fn try_new(
        pan_probability: f64,
        channel_switch_probability: f64,
        gain_probability: f64,
        noise_probability: f64,
        label_smoothing_alpha: f32,
        tuning_jitter_probability: f64,
        reverb_probability: f64,
        eq_probability: f64,
        rir_dir: Option<String>,
        seed: Option<u64>,
        gain_max_db: f64,
        eq_max_db: f64,
        reverb_min_wet: f32,
        reverb_max_wet: f32,
        reverb_max_rt60: f64,
        distractor_dir: Option<String>,
        distractor_probability: f64,
        distractor_negative_probability: f64,
        distractor_split: String,
        phone_mic_probability: f64,
        mono_fold_probability: f64,
        farfield_probability: f64,
        farfield_negative_probability: f64,
        farfield_dir: Option<String>,
        farfield_rir_dir: Option<String>,
        farfield_split: String,
    ) -> Result<Self, String> {
        validate_transform_ranges(
            gain_max_db,
            eq_max_db,
            reverb_min_wet,
            reverb_max_wet,
            reverb_max_rt60,
        )?;
        validate_unit_probability("channel_switch_probability", channel_switch_probability)?;
        validate_unit_probability("tuning_jitter_probability", tuning_jitter_probability)?;
        validate_unit_probability("phone_mic_probability", phone_mic_probability)?;
        validate_unit_probability("mono_fold_probability", mono_fold_probability)?;
        validate_distractor_settings(
            &distractor_dir,
            distractor_probability,
            distractor_negative_probability,
            &distractor_split,
        )?;
        validate_farfield_settings(
            &farfield_dir,
            &farfield_rir_dir,
            farfield_probability,
            farfield_negative_probability,
            &farfield_split,
        )?;
        Ok(DatasetTransfromSettings {
            pan_probability,
            channel_switch_probability,
            gain_probability,
            noise_probability,
            label_smoothing_alpha,
            tuning_jitter_probability,
            reverb_probability,
            eq_probability,
            rir_dir,
            seed,
            gain_max_db,
            eq_max_db,
            reverb_min_wet,
            reverb_max_wet,
            reverb_max_rt60,
            distractor_dir,
            distractor_probability,
            distractor_negative_probability,
            distractor_split,
            phone_mic_probability,
            mono_fold_probability,
            farfield_probability,
            farfield_negative_probability,
            farfield_dir,
            farfield_rir_dir,
            farfield_split,
        })
    }

    fn validate(&self) -> PyResult<()> {
        validate_transform_ranges(
            self.gain_max_db,
            self.eq_max_db,
            self.reverb_min_wet,
            self.reverb_max_wet,
            self.reverb_max_rt60,
        )
        .map_err(PyValueError::new_err)?;
        validate_unit_probability("channel_switch_probability", self.channel_switch_probability)
            .map_err(PyValueError::new_err)?;
        validate_unit_probability("tuning_jitter_probability", self.tuning_jitter_probability)
            .map_err(PyValueError::new_err)?;
        validate_unit_probability("phone_mic_probability", self.phone_mic_probability)
            .map_err(PyValueError::new_err)?;
        validate_unit_probability("mono_fold_probability", self.mono_fold_probability)
            .map_err(PyValueError::new_err)?;
        validate_distractor_settings(
            &self.distractor_dir,
            self.distractor_probability,
            self.distractor_negative_probability,
            &self.distractor_split,
        )
        .map_err(PyValueError::new_err)?;
        validate_farfield_settings(
            &self.farfield_dir,
            &self.farfield_rir_dir,
            self.farfield_probability,
            self.farfield_negative_probability,
            &self.farfield_split,
        )
        .map_err(PyValueError::new_err)
    }
}

#[pymethods]
impl DatasetTransfromSettings {
    #[new]
    #[pyo3(signature = (
        pan_probability = 0.0,
        channel_switch_probability = 0.0,
        gain_probability = 0.0,
        noise_probability = 0.0,
        label_smoothing_alpha = 0.0,
        tuning_jitter_probability = 0.0,
        reverb_probability = 0.0,
        eq_probability = 0.0,
        rir_dir = None,
        seed = None,
        gain_max_db = 3.0,
        eq_max_db = 3.0,
        reverb_min_wet = 0.10,
        reverb_max_wet = 0.35,
        reverb_max_rt60 = 0.60,
        distractor_dir = None,
        distractor_probability = 0.0,
        distractor_negative_probability = 0.0,
        distractor_split = String::from("train"),
        phone_mic_probability = 0.0,
        mono_fold_probability = 0.0,
        farfield_probability = 0.0,
        farfield_negative_probability = 0.0,
        farfield_dir = None,
        farfield_rir_dir = None,
        farfield_split = String::from("train"),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        pan_probability: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_arg)] channel_switch_probability: f64,
        gain_probability: f64,
        noise_probability: f64,
        label_smoothing_alpha: f32,
        #[pyo3(from_py_with = extract_f64_no_bool_arg)] tuning_jitter_probability: f64,
        reverb_probability: f64,
        eq_probability: f64,
        rir_dir: Option<String>,
        seed: Option<u64>,
        gain_max_db: f64,
        eq_max_db: f64,
        reverb_min_wet: f32,
        reverb_max_wet: f32,
        reverb_max_rt60: f64,
        distractor_dir: Option<String>,
        distractor_probability: f64,
        distractor_negative_probability: f64,
        distractor_split: String,
        #[pyo3(from_py_with = extract_f64_no_bool_arg)] phone_mic_probability: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_arg)] mono_fold_probability: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_arg)] farfield_probability: f64,
        #[pyo3(from_py_with = extract_f64_no_bool_arg)] farfield_negative_probability: f64,
        farfield_dir: Option<String>,
        farfield_rir_dir: Option<String>,
        farfield_split: String,
    ) -> PyResult<Self> {
        Self::try_new(
            pan_probability,
            channel_switch_probability,
            gain_probability,
            noise_probability,
            label_smoothing_alpha,
            tuning_jitter_probability,
            reverb_probability,
            eq_probability,
            rir_dir,
            seed,
            gain_max_db,
            eq_max_db,
            reverb_min_wet,
            reverb_max_wet,
            reverb_max_rt60,
            distractor_dir,
            distractor_probability,
            distractor_negative_probability,
            distractor_split,
            phone_mic_probability,
            mono_fold_probability,
            farfield_probability,
            farfield_negative_probability,
            farfield_dir,
            farfield_rir_dir,
            farfield_split,
        )
        .map_err(PyValueError::new_err)
    }

    #[setter]
    fn set_channel_switch_probability(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = extract_f64_no_bool(value, "channel_switch_probability")?;
        validate_unit_probability("channel_switch_probability", v).map_err(PyValueError::new_err)?;
        self.channel_switch_probability = v;
        Ok(())
    }

    #[setter]
    fn set_tuning_jitter_probability(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = extract_f64_no_bool(value, "tuning_jitter_probability")?;
        validate_unit_probability("tuning_jitter_probability", v).map_err(PyValueError::new_err)?;
        self.tuning_jitter_probability = v;
        Ok(())
    }

    #[setter]
    fn set_phone_mic_probability(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = extract_f64_no_bool(value, "phone_mic_probability")?;
        validate_unit_probability("phone_mic_probability", v).map_err(PyValueError::new_err)?;
        self.phone_mic_probability = v;
        Ok(())
    }

    #[setter]
    fn set_mono_fold_probability(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = extract_f64_no_bool(value, "mono_fold_probability")?;
        validate_unit_probability("mono_fold_probability", v).map_err(PyValueError::new_err)?;
        self.mono_fold_probability = v;
        Ok(())
    }

    #[setter]
    fn set_farfield_probability(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = extract_f64_no_bool(value, "farfield_probability")?;
        validate_farfield_settings(
            &self.farfield_dir,
            &self.farfield_rir_dir,
            v,
            self.farfield_negative_probability,
            &self.farfield_split,
        )
        .map_err(PyValueError::new_err)?;
        self.farfield_probability = v;
        Ok(())
    }

    #[setter]
    fn set_farfield_negative_probability(&mut self, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = extract_f64_no_bool(value, "farfield_negative_probability")?;
        validate_farfield_settings(
            &self.farfield_dir,
            &self.farfield_rir_dir,
            self.farfield_probability,
            v,
            &self.farfield_split,
        )
        .map_err(PyValueError::new_err)?;
        self.farfield_negative_probability = v;
        Ok(())
    }

    #[setter]
    fn set_farfield_dir(&mut self, value: Option<String>) -> PyResult<()> {
        validate_farfield_settings(
            &value,
            &self.farfield_rir_dir,
            self.farfield_probability,
            self.farfield_negative_probability,
            &self.farfield_split,
        )
        .map_err(PyValueError::new_err)?;
        self.farfield_dir = value;
        Ok(())
    }

    #[setter]
    fn set_farfield_rir_dir(&mut self, value: Option<String>) -> PyResult<()> {
        validate_farfield_settings(
            &self.farfield_dir,
            &value,
            self.farfield_probability,
            self.farfield_negative_probability,
            &self.farfield_split,
        )
        .map_err(PyValueError::new_err)?;
        self.farfield_rir_dir = value;
        Ok(())
    }

    #[setter]
    fn set_farfield_split(&mut self, value: String) -> PyResult<()> {
        validate_farfield_settings(
            &self.farfield_dir,
            &self.farfield_rir_dir,
            self.farfield_probability,
            self.farfield_negative_probability,
            &value,
        )
        .map_err(PyValueError::new_err)?;
        self.farfield_split = value;
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            r#"DatasetTransfromSettings(
                pan_probability={},
                channel_switch_probability={},
                gain_probability={},
                noise_probability={},
                label_smoothing_alpha={},
                tuning_jitter_probability={},
                reverb_probability={},
                eq_probability={},
                rir_dir={:?},
                seed={:?},
                gain_max_db={},
                eq_max_db={},
                reverb_min_wet={},
                reverb_max_wet={},
                reverb_max_rt60={},
                distractor_dir={:?},
                distractor_probability={},
                distractor_negative_probability={},
                distractor_split={:?},
                phone_mic_probability={},
                mono_fold_probability={},
                farfield_probability={},
                farfield_negative_probability={},
                farfield_dir={:?},
                farfield_rir_dir={:?},
                farfield_split={:?}
            )"#,
            self.pan_probability,
            self.channel_switch_probability,
            self.gain_probability,
            self.noise_probability,
            self.label_smoothing_alpha,
            self.tuning_jitter_probability,
            self.reverb_probability,
            self.eq_probability,
            self.rir_dir,
            self.seed,
            self.gain_max_db,
            self.eq_max_db,
            self.reverb_min_wet,
            self.reverb_max_wet,
            self.reverb_max_rt60,
            self.distractor_dir,
            self.distractor_probability,
            self.distractor_negative_probability,
            self.distractor_split,
            self.phone_mic_probability,
            self.mono_fold_probability,
            self.farfield_probability,
            self.farfield_negative_probability,
            self.farfield_dir,
            self.farfield_rir_dir,
            self.farfield_split
        )
    }
}

fn try_transform_for_training_with_rng(
    events_and_audio: &mut EventsAndAudio,
    sample_rate: u32,
    settings: &DatasetTransfromSettings,
    is_mono: Option<&[bool]>,
    allow_stereo_augment_on_mono: bool,
    farfield_positive_mask: Option<&[bool]>,
    rng: &mut impl Rng,
) -> Result<(), String> {
    let distractor_bank = load_distractor_bank_if_enabled(settings, sample_rate)?;
    let farfield_bank = load_farfield_bank_if_enabled(settings, sample_rate)?;
    let size = events_and_audio.samples.len();
    if let Some(mask) = farfield_positive_mask {
        if mask.len() != size {
            return Err(format!(
                "farfield_positive_mask length {} does not match batch size {}",
                mask.len(),
                size
            ));
        }
    }
    if size == 0 {
        return Ok(());
    }

    // Phase 1: pre-mixup per-sample augmentations in parallel with deterministically pre-drawn seeds.
    let pre_seeds: Vec<u64> = (0..size).map(|_| rng.gen::<u64>()).collect();
    let p_ff_pos = settings.farfield_probability;
    let p_ff_neg = settings.farfield_negative_probability;
    let farfield_active = p_ff_pos > 0.0 || p_ff_neg > 0.0;
    let farfield_roles: Vec<FarFieldRole> = if farfield_active {
        pre_seeds
            .iter()
            .enumerate()
            .map(|(idx, &seed)| {
                let mut ff_rng = derive_farfield_rng(seed);
                let u = ff_rng.gen::<f64>();
                if u < p_ff_neg {
                    FarFieldRole::Negative
                } else if u < p_ff_neg + p_ff_pos {
                    let pos_eligible = farfield_positive_mask
                        .and_then(|mask| mask.get(idx).copied())
                        .unwrap_or(true);
                    if pos_eligible {
                        FarFieldRole::Positive
                    } else {
                        FarFieldRole::None
                    }
                } else {
                    FarFieldRole::None
                }
            })
            .collect()
    } else {
        vec![FarFieldRole::None; size]
    };

    let (real_rir_root, real_rir_files) =
        if settings.reverb_probability > 0.0 || settings.phone_mic_probability > 0.0 {
            discover_rir_bank(&settings.rir_dir)
        } else {
            (None, Vec::new())
        };
    let (farfield_rir_root, farfield_rir_files) = if p_ff_pos > 0.0 {
        let resolved_ff_rir =
            resolve_farfield_rir_dir(&settings.farfield_rir_dir, &settings.farfield_dir);
        discover_rir_bank(&resolved_ff_rir)
    } else {
        (None, Vec::new())
    };

    events_and_audio
        .samples
        .par_iter_mut()
        .zip(events_and_audio.events.par_iter_mut())
        .enumerate()
        .for_each(|(idx, (sample, events))| {
            let role = farfield_roles[idx];
            if role == FarFieldRole::Negative {
                return;
            }
            let mut sample_rng = StdRng::seed_from_u64(pre_seeds[idx]);
            let stereo_eligible = is_stereo_eligible(idx, is_mono, allow_stereo_augment_on_mono);
            pan_sample(sample, settings.pan_probability, stereo_eligible, &mut sample_rng);
            channel_switch_sample(sample, settings.channel_switch_probability, stereo_eligible, &mut sample_rng);
            if settings.tuning_jitter_probability > 0.0 {
                let mut tj_rng = derive_tuning_jitter_rng(pre_seeds[idx]);
                tuning_jitter_sample(
                    idx,
                    sample,
                    events,
                    settings.tuning_jitter_probability,
                    TUNING_JITTER_DEFAULT_MAX_CENTS,
                    &mut tj_rng,
                );
            }
            if role == FarFieldRole::Positive {
                return;
            }
            let applied_phone_mic = phone_mic_sample_with_root(
                sample,
                settings.phone_mic_probability,
                sample_rate,
                &real_rir_files,
                real_rir_root.as_deref(),
                &mut sample_rng,
            );
            if !applied_phone_mic {
                reverb_sample_with_root(
                    sample,
                    settings.reverb_probability,
                    sample_rate,
                    &real_rir_files,
                    real_rir_root.as_deref(),
                    settings.reverb_min_wet,
                    settings.reverb_max_wet,
                    settings.reverb_max_rt60,
                    &mut sample_rng,
                );
                eq_sample(sample, settings.eq_probability, settings.eq_max_db, sample_rate, &mut sample_rng);
                mono_fold_sample(sample, settings.mono_fold_probability, stereo_eligible, &mut sample_rng);
            }
        });

    // Phase 2: post-acoustic per-sample augmentations in parallel with deterministically pre-drawn seeds.
    let post_seeds: Vec<u64> = (0..size).map(|_| rng.gen::<u64>()).collect();
    let p_pos = settings.distractor_probability;
    let p_neg = settings.distractor_negative_probability;
    events_and_audio
        .samples
        .par_iter_mut()
        .zip(events_and_audio.events.par_iter_mut())
        .enumerate()
        .try_for_each(|(idx, (sample, events))| -> Result<(), String> {
            let role = farfield_roles[idx];
            if role != FarFieldRole::None {
                let mut ff_rng = derive_farfield_rng(post_seeds[idx]);
                match role {
                    FarFieldRole::Negative => {
                        farfield_negative_sample(
                            sample,
                            events,
                            sample_rate,
                            farfield_bank.as_deref(),
                            &mut ff_rng,
                        )?;
                        return Ok(());
                    }
                    FarFieldRole::Positive => {
                        farfield_positive_sample_with_root(
                            sample,
                            sample_rate,
                            &farfield_rir_files,
                            farfield_rir_root.as_deref(),
                            farfield_bank.as_deref(),
                            &mut ff_rng,
                        )?;
                        label_smoothing_sample(events, settings.label_smoothing_alpha);
                        return Ok(());
                    }
                    FarFieldRole::None => {}
                }
            }
            let mut sample_rng = StdRng::seed_from_u64(post_seeds[idx]);
            if let Some(ref bank) = distractor_bank {
                let mut d_rng = derive_distractor_rng(post_seeds[idx]);
                let u = d_rng.gen::<f64>();
                if u < p_neg {
                    let applied = replace_with_negative_distractor_sample(
                        sample,
                        events,
                        bank,
                        sample_rate,
                        &mut d_rng,
                    )?;
                    if applied {
                        gain_sample(
                            idx,
                            sample,
                            settings.gain_probability,
                            settings.gain_max_db,
                            &mut sample_rng,
                        );
                        // Bypass Gaussian noise (legacy branch only) and label smoothing
                        // (pure-distractor negatives must strictly carry hard-zero targets).
                        return Ok(());
                    }
                } else if u < p_neg + p_pos {
                    let applied =
                        mix_positive_distractor_sample(sample, bank, sample_rate, &mut d_rng)?;
                    if applied {
                        gain_sample(
                            idx,
                            sample,
                            settings.gain_probability,
                            settings.gain_max_db,
                            &mut sample_rng,
                        );
                        // Legacy branch carries Gaussian noise; mixed distractor branch skips it
                        // so real distractor SNR is exact and unmasked.
                        label_smoothing_sample(events, settings.label_smoothing_alpha);
                        return Ok(());
                    }
                }
            }
            gain_sample(idx, sample, settings.gain_probability, settings.gain_max_db, &mut sample_rng);
            noise_sample(idx, sample, settings.noise_probability, &mut sample_rng);
            label_smoothing_sample(events, settings.label_smoothing_alpha);
            Ok(())
        })?;
    Ok(())
}

fn try_transform_for_training_with_options(
    events_and_audio: &mut EventsAndAudio,
    sample_rate: u32,
    settings: &DatasetTransfromSettings,
    is_mono: Option<&[bool]>,
    allow_stereo_augment_on_mono: bool,
    farfield_positive_mask: Option<&[bool]>,
) -> Result<(), String> {
    if let Some(seed) = settings.seed {
        // Derive the stream from the batch's sample names too, so a fixed seed stays reproducible
        // without giving every batch the identical sequence of augmentation parameters.
        let mut hasher = Sha256::new();
        for name in &events_and_audio.sample_names {
            hasher.update(name.as_bytes());
            hasher.update([0u8]);
        }
        let digest = hasher.finalize();
        let names_hash = u64::from_le_bytes(digest[..8].try_into().unwrap());
        let mut rng = StdRng::seed_from_u64(seed ^ names_hash);
        try_transform_for_training_with_rng(
            events_and_audio,
            sample_rate,
            settings,
            is_mono,
            allow_stereo_augment_on_mono,
            farfield_positive_mask,
            &mut rng,
        )
    } else {
        let mut rng = rand::thread_rng();
        try_transform_for_training_with_rng(
            events_and_audio,
            sample_rate,
            settings,
            is_mono,
            allow_stereo_augment_on_mono,
            farfield_positive_mask,
            &mut rng,
        )
    }
}

#[cfg(test)]
fn transform_for_training_with_options(
    events_and_audio: &mut EventsAndAudio,
    sample_rate: u32,
    settings: &DatasetTransfromSettings,
    is_mono: Option<&[bool]>,
    allow_stereo_augment_on_mono: bool,
) {
    try_transform_for_training_with_options(
        events_and_audio,
        sample_rate,
        settings,
        is_mono,
        allow_stereo_augment_on_mono,
        None,
    )
    .expect("transform_for_training_with_options failed");
}

#[cfg(test)]
fn transform_for_training(
    events_and_audio: &mut EventsAndAudio,
    sample_rate: u32,
    settings: &DatasetTransfromSettings,
) {
    transform_for_training_with_options(events_and_audio, sample_rate, settings, None, true);
}

fn extract_optional_bool_mask(
    mask_opt: Option<&Bound<'_, PyAny>>,
    expected_len: usize,
    arg_name: &str,
) -> PyResult<Option<Vec<bool>>> {
    let Some(obj) = mask_opt else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }

    let values: Vec<bool> = if let Ok(untyped) = obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err(format!(
                "{} must be a 1D bool array, got {}D array",
                arg_name,
                untyped.ndim()
            )));
        }
        if obj.cast::<PyArray<bool, ndarray::Ix1>>().is_err() {
            return Err(PyTypeError::new_err(format!(
                "{} must have dtype=bool, got dtype={}",
                arg_name,
                untyped.dtype()
            )));
        }
        // Convert via NumPy's `tolist()` instead of reading raw `PyReadonlyArray1<bool>` bytes:
        // NumPy allows non-canonical backing bytes (e.g. `uint8` values 2 or 255 viewed as `bool_`),
        // which would violate Rust's `bool` validity invariant if dereferenced as `&[bool]`.
        // `tolist()` safely normalizes every non-zero byte to Python `True` for all strides.
        obj.call_method0("tolist")?.extract::<Vec<bool>>()?
    } else if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let mut out = Vec::with_capacity(obj.len().unwrap_or(0));
        for item in obj.try_iter()? {
            let item = item?;
            if item.is_instance_of::<PyBool>() {
                out.push(item.extract::<bool>()?);
            } else {
                let type_name = item.get_type().name()?;
                let name_str = type_name.to_string_lossy();
                if name_str == "bool_" || name_str == "bool" {
                    let py_val = item.call_method0("item")?;
                    if py_val.is_instance_of::<PyBool>() {
                        out.push(py_val.extract::<bool>()?);
                    } else {
                        return Err(PyTypeError::new_err(format!(
                            "{} elements must be bool, got {}",
                            arg_name, name_str
                        )));
                    }
                } else {
                    return Err(PyTypeError::new_err(format!(
                        "{} elements must be bool, got {}",
                        arg_name, name_str
                    )));
                }
            }
        }
        out
    } else {
        return Err(PyTypeError::new_err(format!(
            "{} must be a 1D bool numpy array or sequence of bools, got {}",
            arg_name,
            obj.get_type().name()?.to_string_lossy()
        )));
    };

    if values.len() != expected_len {
        return Err(PyValueError::new_err(format!(
            "{} length {} does not match expected length {}",
            arg_name,
            values.len(),
            expected_len
        )));
    }
    Ok(Some(values))
}

#[pyfunction]
#[pyo3(signature = (audio, events, settings, is_mono=None, allow_stereo_augment_on_mono=false, sample_rate=16000, farfield_positive_mask=None))]
fn transform_events_and_audio(
    py: Python<'_>,
    audio: PyReadonlyArray3<'_, f32>,
    events: PyReadonlyArray3<'_, f32>,
    settings: DatasetTransfromSettings,
    is_mono: Option<Vec<bool>>,
    allow_stereo_augment_on_mono: bool,
    sample_rate: u32,
    farfield_positive_mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Py<PyArray3<f32>>, Py<PyArray3<f32>>)> {
    settings.validate()?;
    let audio_view = audio.as_array();
    let events_view = events.as_array();

    let audio_shape = audio_view.shape();
    let events_shape = events_view.shape();
    let batch = audio_shape[0];
    let channels = audio_shape[1];
    let num_samples = audio_shape[2];
    let num_frames = events_shape[1];
    let vocab_size = events_shape[2];
    if vocab_size != PACKED_TARGET_DIM && vocab_size != PACKED_TARGET_WITH_KEY_RELEASE_DIM {
        return Err(PyValueError::new_err(format!(
            "Expected {} or {} target columns, got {}",
            PACKED_TARGET_DIM, PACKED_TARGET_WITH_KEY_RELEASE_DIM, vocab_size
        )));
    }

    if events_shape[0] != batch {
        return Err(PyValueError::new_err(format!(
            "Batch size mismatch: audio has {} items, events has {}",
            batch, events_shape[0]
        )));
    }
    if channels != 2 {
        return Err(PyValueError::new_err(format!(
            "Expected stereo audio with 2 channels, got {}",
            channels
        )));
    }
    if let Some(ref flags) = is_mono {
        if flags.len() != batch {
            return Err(PyValueError::new_err(format!(
                "is_mono length {} does not match batch size {}",
                flags.len(),
                batch
            )));
        }
    }
    let ff_pos_mask = extract_optional_bool_mask(farfield_positive_mask, batch, "farfield_positive_mask")?;

    if batch == 0 {
        // Still validate/load the distractor bank so invalid manifests fail eagerly
        load_distractor_bank_if_enabled(&settings, sample_rate).map_err(PyValueError::new_err)?;
        let empty_audio = Array3::<f32>::zeros((0, 2, num_samples));
        let empty_events = Array3::<f32>::zeros((0, num_frames, vocab_size));
        return Ok((
            empty_audio.into_pyarray(py).unbind(),
            empty_events.into_pyarray(py).unbind(),
        ));
    }

    let names_vec: Vec<String> = (0..batch).map(|b| format!("sample_{}", b)).collect();
    let flat_audio_opt = audio_view.as_slice().map(|s| s.to_vec());
    let flat_events_opt = events_view.as_slice().map(|s| s.to_vec());

    let (samples_vec_fallback, events_vec_fallback) = if flat_audio_opt.is_none() || flat_events_opt.is_none() {
        let mut samples_vec = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut left = Vec::with_capacity(num_samples);
            let mut right = Vec::with_capacity(num_samples);
            for s in 0..num_samples {
                left.push(audio_view[[b, 0, s]]);
                right.push(audio_view[[b, 1, s]]);
            }
            samples_vec.push((left, right));
        }
        let mut events_vec = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut item_events = Vec::with_capacity(num_frames);
            for f in 0..num_frames {
                let mut frame = Vec::with_capacity(vocab_size);
                for v in 0..vocab_size {
                    frame.push(events_view[[b, f, v]]);
                }
                item_events.push(frame);
            }
            events_vec.push(item_events);
        }
        (Some(samples_vec), Some(events_vec))
    } else {
        (None, None)
    };

    let (audio_out, events_out) = py.detach(move || -> Result<(Array3<f32>, Array3<f32>), String> {
        let samples_vec = match (samples_vec_fallback, flat_audio_opt) {
            (Some(v), _) => v,
            (None, Some(audio_flat)) => {
                let stride_b = 2 * num_samples;
                (0..batch)
                    .into_par_iter()
                    .map(|b| {
                        let base = b * stride_b;
                        let left = audio_flat[base..base + num_samples].to_vec();
                        let right = audio_flat[base + num_samples..base + stride_b].to_vec();
                        (left, right)
                    })
                    .collect()
            }
            (None, None) => unreachable!(),
        };
        let events_vec = match (events_vec_fallback, flat_events_opt) {
            (Some(v), _) => v,
            (None, Some(events_flat)) => {
                let stride_b = num_frames * vocab_size;
                (0..batch)
                    .into_par_iter()
                    .map(|b| {
                        let base_b = b * stride_b;
                        let mut item_events = Vec::with_capacity(num_frames);
                        for f in 0..num_frames {
                            let base_f = base_b + f * vocab_size;
                            item_events.push(events_flat[base_f..base_f + vocab_size].to_vec());
                        }
                        item_events
                    })
                    .collect()
            }
            (None, None) => unreachable!(),
        };

        let mut events_and_audio = EventsAndAudio {
            samples: samples_vec,
            events: events_vec,
            sample_names: names_vec,
        };
        try_transform_for_training_with_options(
            &mut events_and_audio,
            sample_rate,
            &settings,
            is_mono.as_deref(),
            allow_stereo_augment_on_mono,
            ff_pos_mask.as_deref(),
        )?;
        Ok(pack_events_and_audio_arrays(
            &events_and_audio,
            num_samples,
            num_frames,
            vocab_size,
        ))
    })
    .map_err(PyValueError::new_err)?;

    Ok((
        audio_out.into_pyarray(py).unbind(),
        events_out.into_pyarray(py).unbind(),
    ))
}

fn extract_preloaded_audio_list(
    py: Python<'_>,
    preloaded_audio: &Bound<'_, PyList>,
) -> PyResult<Vec<(Vec<f32>, Vec<f32>)>> {
    let align = std::mem::align_of::<f32>();
    let elem_size = std::mem::size_of::<f32>() as isize;
    let mut out = Vec::with_capacity(preloaded_audio.len());
    for (idx, item) in preloaded_audio.iter().enumerate() {
        let raw_arr = item.cast::<PyArray<f32, ndarray::Ix2>>().map_err(|_| {
            PyTypeError::new_err(format!(
                "preloaded_audio[{}] must be a 2D float32 numpy array of shape (2, N)",
                idx
            ))
        })?;
        // Validate pointer alignment and non-negative element-multiple byte strides BEFORE
        // constructing an ndarray view so unaligned or non-4-byte-strided views (e.g. (24, 5))
        // fall back to a safe aligned C-contiguous copy via NumPy.
        let ptr = raw_arr.data() as usize;
        let strides_ok = raw_arr.strides().iter().all(|&s| s >= 0 && s % elem_size == 0);
        let aligned = if ptr != 0 && ptr % align == 0 && strides_ok {
            raw_arr.clone()
        } else {
            ensure_aligned_f32_array::<ndarray::Ix2>(py, &item, 2)?
        };
        let arr = aligned.readonly();
        let view = arr.as_array();
        if view.shape()[0] != 2 {
            return Err(PyValueError::new_err(format!(
                "preloaded_audio[{}] must have shape (2, N), got {:?}",
                idx,
                view.shape()
            )));
        }
        let n = view.shape()[1];
        if let Some(slice) = view.as_slice() {
            let left = slice[..n].to_vec();
            let right = slice[n..2 * n].to_vec();
            out.push((left, right));
        } else {
            let left: Vec<f32> = view.row(0).iter().copied().collect();
            let right: Vec<f32> = view.row(1).iter().copied().collect();
            out.push((left, right));
        }
    }
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (dataset_dir, sample_names, preloaded_audio, sample_rate, model_duration, num_model_outputs, apply_sustain=true, include_finger_release=false, random_crop_seed=None))]
#[allow(clippy::too_many_arguments)]
fn load_events_and_preloaded_audio(
    py: Python<'_>,
    dataset_dir: String,
    sample_names: &Bound<'_, PyList>,
    preloaded_audio: &Bound<'_, PyList>,
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    apply_sustain: bool,
    include_finger_release: bool,
    random_crop_seed: Option<u64>,
) -> PyResult<(Py<PyArray3<f32>>, Py<PyArray3<f32>>, Py<PyList>)> {
    if sample_names.len() != preloaded_audio.len() {
        return Err(PyValueError::new_err(format!(
            "preloaded_audio length {} does not match sample_names length {}",
            preloaded_audio.len(),
            sample_names.len()
        )));
    }
    let sample_files = get_sample_files(py, dataset_dir, sample_names)?;
    let raw_audio = extract_preloaded_audio_list(py, preloaded_audio)?;
    let samples_per_window = (sample_rate as f64 * model_duration) as usize;
    let num_frames = num_model_outputs.max(0) as usize;
    let vocab_size = if include_finger_release {
        PACKED_TARGET_WITH_KEY_RELEASE_DIM
    } else {
        PACKED_TARGET_DIM
    };

    let (audio_out, events_out, out_names) = py
        .detach(move || -> Result<(Array3<f32>, Array3<f32>, Vec<String>), String> {
            let (events_and_audio, _clip_window_counts) = load_events_and_preloaded_audio_rust(
                &sample_files,
                raw_audio,
                sample_rate,
                model_duration,
                num_model_outputs,
                apply_sustain,
                include_finger_release,
                random_crop_seed,
                None,
            )?;
            let (audio_arr, events_arr) = pack_events_and_audio_arrays(
                &events_and_audio,
                samples_per_window,
                num_frames,
                vocab_size,
            );
            Ok((audio_arr, events_arr, events_and_audio.sample_names))
        })
        .map_err(PyValueError::new_err)?;

    Ok((
        audio_out.into_pyarray(py).unbind(),
        events_out.into_pyarray(py).unbind(),
        PyList::new(py, &out_names)?.unbind(),
    ))
}

#[pyfunction]
#[pyo3(signature = (dataset_dir, sample_names, preloaded_audio, sample_rate, model_duration, num_model_outputs, settings, apply_sustain=true, include_finger_release=false, farfield_positive_mask=None, random_crop_seed=None))]
#[allow(clippy::too_many_arguments)]
fn load_events_and_preloaded_audio_with_transformations(
    py: Python<'_>,
    dataset_dir: String,
    sample_names: &Bound<'_, PyList>,
    preloaded_audio: &Bound<'_, PyList>,
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    settings: DatasetTransfromSettings,
    apply_sustain: bool,
    include_finger_release: bool,
    farfield_positive_mask: Option<&Bound<'_, PyAny>>,
    random_crop_seed: Option<u64>,
) -> PyResult<(Py<PyArray3<f32>>, Py<PyArray3<f32>>, Py<PyList>)> {
    settings.validate()?;
    if sample_names.len() != preloaded_audio.len() {
        return Err(PyValueError::new_err(format!(
            "preloaded_audio length {} does not match sample_names length {}",
            preloaded_audio.len(),
            sample_names.len()
        )));
    }
    let clip_ff_mask =
        extract_optional_bool_mask(farfield_positive_mask, sample_names.len(), "farfield_positive_mask")?;
    let sample_files = get_sample_files(py, dataset_dir, sample_names)?;
    let raw_audio = extract_preloaded_audio_list(py, preloaded_audio)?;
    let samples_per_window = (sample_rate as f64 * model_duration) as usize;
    let num_frames = num_model_outputs.max(0) as usize;
    let vocab_size = if include_finger_release {
        PACKED_TARGET_WITH_KEY_RELEASE_DIM
    } else {
        PACKED_TARGET_DIM
    };

    let pre_tj = if settings.tuning_jitter_probability > 0.0 {
        let aug_seed = settings.seed.unwrap_or_else(|| rand::thread_rng().gen::<u64>());
        let batch_clips_hash = sha256_strings_u64(&sample_files);
        Some(PreWindowTuningJitter {
            probability: settings.tuning_jitter_probability,
            max_cents: TUNING_JITTER_DEFAULT_MAX_CENTS,
            aug_seed,
            batch_clips_hash,
        })
    } else {
        None
    };
    let mut post_settings = settings;
    post_settings.tuning_jitter_probability = 0.0;

    let (audio_out, events_out, out_names) = py
        .detach(move || -> Result<(Array3<f32>, Array3<f32>, Vec<String>), String> {
            let (mut events_and_audio, clip_window_counts) = load_events_and_preloaded_audio_rust(
                &sample_files,
                raw_audio,
                sample_rate,
                model_duration,
                num_model_outputs,
                apply_sustain,
                include_finger_release,
                random_crop_seed,
                pre_tj,
            )?;
            let window_ff_mask =
                expand_clip_mask_to_windows(clip_ff_mask.as_deref(), &clip_window_counts)?;
            try_transform_for_training_with_options(
                &mut events_and_audio,
                sample_rate,
                &post_settings,
                None,
                true,
                window_ff_mask.as_deref(),
            )?;
            let (audio_arr, events_arr) = pack_events_and_audio_arrays(
                &events_and_audio,
                samples_per_window,
                num_frames,
                vocab_size,
            );
            Ok((audio_arr, events_arr, events_and_audio.sample_names))
        })
        .map_err(PyValueError::new_err)?;

    Ok((
        audio_out.into_pyarray(py).unbind(),
        events_out.into_pyarray(py).unbind(),
        PyList::new(py, &out_names)?.unbind(),
    ))
}

#[pyfunction]
#[pyo3(signature = (dataset_dir, sample_names, sample_rate, model_duration, num_model_outputs, settings, skip_cache, apply_sustain=true, include_finger_release=false, farfield_positive_mask=None, random_crop_seed=None))]
#[allow(clippy::too_many_arguments)]
fn load_events_and_audio_with_transformations(
    py: Python,
    dataset_dir: String,
    sample_names: &Bound<'_, PyList>,
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    settings: DatasetTransfromSettings,
    #[allow(unused_variables)] skip_cache: bool,
    apply_sustain: bool,
    include_finger_release: bool,
    farfield_positive_mask: Option<&Bound<'_, PyAny>>,
    random_crop_seed: Option<u64>,
) -> PyResult<(Py<PyList>, Py<PyList>, Py<PyList>)> {
    settings.validate()?;
    let clip_ff_mask =
        extract_optional_bool_mask(farfield_positive_mask, sample_names.len(), "farfield_positive_mask")?;
    let sample_files = get_sample_files(py, dataset_dir, sample_names)?;

    let pre_tj = if settings.tuning_jitter_probability > 0.0 {
        let aug_seed = settings.seed.unwrap_or_else(|| rand::thread_rng().gen::<u64>());
        let batch_clips_hash = sha256_strings_u64(&sample_files);
        Some(PreWindowTuningJitter {
            probability: settings.tuning_jitter_probability,
            max_cents: TUNING_JITTER_DEFAULT_MAX_CENTS,
            aug_seed,
            batch_clips_hash,
        })
    } else {
        None
    };
    let mut post_settings = settings;
    post_settings.tuning_jitter_probability = 0.0;

    let events_and_audio = py.detach(move || -> Result<EventsAndAudio, String> {
        let (mut events_and_audio, clip_window_counts) = load_events_and_audio_rust_with_crop(
            &sample_files,
            sample_rate,
            model_duration,
            num_model_outputs,
            apply_sustain,
            include_finger_release,
            random_crop_seed,
            pre_tj,
        )?;
        let window_ff_mask =
            expand_clip_mask_to_windows(clip_ff_mask.as_deref(), &clip_window_counts)?;
        try_transform_for_training_with_options(
            &mut events_and_audio,
            sample_rate,
            &post_settings,
            None,
            true,
            window_ff_mask.as_deref(),
        )?;
        Ok(events_and_audio)
    })
    .map_err(PyValueError::new_err)?;

    audio_and_samples_to_python(py, events_and_audio)
}

#[pyfunction]
fn apply_augmentations(
    py: Python,
    audio_list: &Bound<'_, PyList>,
    events_list: &Bound<'_, PyList>,
    sample_rate: u32,
    settings: DatasetTransfromSettings,
) -> PyResult<(Py<PyList>, Py<PyList>)> {
    settings.validate()?;
    if audio_list.len() != events_list.len() {
        return Err(PyTypeError::new_err("audio_list and events_list must have the same length"));
    }

    let mut samples = Vec::with_capacity(audio_list.len());
    let mut events = Vec::with_capacity(events_list.len());
    let mut sample_names = Vec::with_capacity(audio_list.len());

    let mut expected_cols: Option<usize> = None;
    for (idx, (audio_item, event_item)) in audio_list.iter().zip(events_list.iter()).enumerate() {
        let audio_arr: PyReadonlyArray2<'_, f32> = audio_item.extract()?;
        let audio_view = audio_arr.as_array();
        if audio_view.shape()[0] != 2 {
            return Err(PyTypeError::new_err(format!("Expected stereo audio (2, N), got {:?}", audio_view.shape())));
        }
        let left: Vec<f32> = audio_view.row(0).iter().copied().collect();
        let right: Vec<f32> = audio_view.row(1).iter().copied().collect();
        samples.push((left, right));

        let ev_arr: PyReadonlyArray2<'_, f32> = event_item.extract()?;
        let ev_view = ev_arr.as_array();
        let ncols = ev_view.ncols();
        if ncols != PACKED_TARGET_DIM && ncols != PACKED_TARGET_WITH_KEY_RELEASE_DIM {
            return Err(PyValueError::new_err(format!(
                "Expected {} or {} target columns, got {}",
                PACKED_TARGET_DIM, PACKED_TARGET_WITH_KEY_RELEASE_DIM, ncols
            )));
        }
        if let Some(prev) = expected_cols {
            if prev != ncols {
                return Err(PyValueError::new_err(format!(
                    "Inconsistent target columns across batch: {} vs {}",
                    prev, ncols
                )));
            }
        } else {
            expected_cols = Some(ncols);
        }
        let ev_vec: Vec<Vec<f32>> = ev_view.outer_iter().map(|row| row.iter().copied().collect()).collect();
        events.push(ev_vec);
        sample_names.push(format!("sample_{}", idx));
    }

    let mut batch = EventsAndAudio { samples, events, sample_names };
    py.detach(|| -> Result<(), String> {
        try_transform_for_training_with_options(&mut batch, sample_rate, &settings, None, true, None)
    })
    .map_err(PyValueError::new_err)?;

    let (py_audio, py_events, _py_names) = audio_and_samples_to_python(py, batch)?;
    Ok((py_audio, py_events))
}

#[pyfunction]
#[pyo3(signature = (dataset_dir, sample_names, sample_rate, model_duration, num_model_outputs, skip_cache, apply_sustain=true, include_finger_release=false, random_crop_seed=None))]
#[allow(clippy::too_many_arguments)]
fn load_events_and_audio(
    py: Python,
    dataset_dir: String,
    sample_names: &Bound<'_, PyList>,
    sample_rate: u32,
    model_duration: f64,
    num_model_outputs: i32,
    #[allow(unused_variables)] skip_cache: bool,
    apply_sustain: bool,
    include_finger_release: bool,
    random_crop_seed: Option<u64>,
) -> PyResult<(Py<PyList>, Py<PyList>, Py<PyList>)> {
    let sample_files = get_sample_files(py, dataset_dir, sample_names)?;

    let (events_and_audio, _clip_window_counts) = py
        .detach(move || {
            load_events_and_audio_rust_with_crop(
                &sample_files,
                sample_rate,
                model_duration,
                num_model_outputs,
                apply_sustain,
                include_finger_release,
                random_crop_seed,
                None,
            )
        })
        .map_err(PyValueError::new_err)?;

    audio_and_samples_to_python(py, events_and_audio)
}

#[pyfunction]
#[pyo3(signature = (csv_contents, num_frames, window_start_sec, duration_per_frame, pedal_csv_contents=None, valid_frames=None, apply_sustain=true))]
fn build_csv_frame_targets(
    py: Python<'_>,
    csv_contents: &str,
    num_frames: usize,
    window_start_sec: f64,
    duration_per_frame: f64,
    pedal_csv_contents: Option<&str>,
    valid_frames: Option<usize>,
    apply_sustain: bool,
) -> PyResult<Py<PyArray2<f32>>> {
    if !duration_per_frame.is_finite() || duration_per_frame <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "duration_per_frame must be finite and positive, got {duration_per_frame}"
        )));
    }
    if !window_start_sec.is_finite() {
        return Err(PyValueError::new_err(format!(
            "window_start_sec must be finite, got {window_start_sec}"
        )));
    }
    if num_frames == 0 {
        return Ok(Array2::<f32>::zeros((0, PACKED_TARGET_DIM)).into_pyarray(py).unbind());
    }
    let parsed = parse_events_csv_str(csv_contents, pedal_csv_contents);
    let extended_notes = if apply_sustain {
        Some(parsed.sustain_extended_notes())
    } else {
        None
    };
    let active_notes = extended_notes.as_deref().unwrap_or(&parsed.notes);
    let valid = valid_frames.unwrap_or(num_frames).min(num_frames);
    let targets = crate::common::build_factored_frame_targets(
        active_notes,
        &parsed.pedals,
        parsed.has_pedal,
        num_frames,
        window_start_sec,
        duration_per_frame,
        valid,
    );
    Ok(PyArray2::from_vec2(py, &targets)?.unbind())
}

fn parse_nonneg_usize_opt(val: Option<i64>, name: &str) -> PyResult<Option<usize>> {
    match val {
        None => Ok(None),
        Some(v) if v >= 0 => Ok(Some(v as usize)),
        Some(v) => Err(PyValueError::new_err(format!("{name} must be >= 0, got {v}"))),
    }
}

fn parse_window_starts(starts: Vec<i64>) -> PyResult<Vec<usize>> {
    let mut out = Vec::with_capacity(starts.len());
    for (idx, s) in starts.into_iter().enumerate() {
        if s < 0 {
            return Err(PyValueError::new_err(format!(
                "window_frame_starts[{idx}] must be >= 0, got {s}"
            )));
        }
        out.push(s as usize);
    }
    Ok(out)
}

/// Ensure a Python array-like object is a properly 4-byte-aligned `f32` NumPy array with
/// non-negative, element-multiple byte strides before constructing an `ndarray::ArrayView`.
///
/// Fast path: already-aligned `f32` `PyArray` with element-aligned non-negative strides (zero-copy).
/// Fallback: materializes a fresh aligned C-contiguous `float32` copy via `numpy.ascontiguousarray`.
fn ensure_aligned_f32_array<'py, D: ndarray::Dimension>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    expected_ndim: usize,
) -> PyResult<Bound<'py, PyArray<f32, D>>> {
    let align = std::mem::align_of::<f32>();
    let elem_size = std::mem::size_of::<f32>() as isize;

    if let Ok(arr) = obj.cast::<PyArray<f32, D>>() {
        let ptr = arr.data() as usize;
        let strides_ok = arr.strides().iter().all(|&s| s >= 0 && s % elem_size == 0);
        if ptr != 0 && ptr % align == 0 && strides_ok {
            return Ok(arr.clone());
        }
    }

    let np_mod = py.import("numpy")?;
    let f32_dtype = np_mod.getattr("float32")?;
    let kwargs = pyo3::types::PyDict::new(py);
    kwargs.set_item("dtype", f32_dtype)?;
    kwargs.set_item("order", "C")?;
    kwargs.set_item("copy", true)?;
    let contig = np_mod.call_method("array", (obj,), Some(&kwargs))?;
    let ndim: usize = contig.getattr("ndim")?.extract()?;
    if ndim != expected_ndim {
        return Err(PyValueError::new_err(format!(
            "Expected {expected_ndim}D float32 array, got {ndim}D"
        )));
    }
    let arr = contig.cast_into::<PyArray<f32, D>>().map_err(|_| {
        PyValueError::new_err(format!("Expected {expected_ndim}D float32 numpy array"))
    })?;
    let ptr = arr.data() as usize;
    let strides_ok = arr.strides().iter().all(|&s| s >= 0 && s % elem_size == 0);
    if ptr == 0 || ptr % align != 0 || !strides_ok {
        return Err(PyValueError::new_err(
            "Failed to materialize an aligned C-contiguous float32 array",
        ));
    }
    Ok(arr)
}

#[pyfunction]
#[pyo3(signature = (py_probs, overlap, duration_per_frame, valid_frames=None, window_frame_starts=None))]
fn stitch_probs(
    py: Python,
    py_probs: &Bound<'_, PyAny>,
    overlap: f64,
    duration_per_frame: f64,
    valid_frames: Option<i64>,
    window_frame_starts: Option<Vec<i64>>,
) -> PyResult<Py<PyArray2<f32>>> {
    let valid_opt = parse_nonneg_usize_opt(valid_frames, "valid_frames")?;
    let aligned = ensure_aligned_f32_array::<ndarray::Ix3>(py, py_probs, 3)?;
    let array = aligned.readonly();
    let probs = array.as_array();

    let stitched_probs = if let Some(raw_starts) = window_frame_starts {
        let starts = parse_window_starts(raw_starts)?;
        try_stitch_probs_with_starts(&probs, &starts, valid_opt)
            .map_err(PyValueError::new_err)?
    } else if let Some(v) = valid_opt {
        let [num_windows, frames_per_window, _] = *probs.shape() else {
            return Err(PyValueError::new_err(
                "Expected 3D probs array (num_windows, frames_per_window, channels)",
            ));
        };
        let overlapping_frames = if duration_per_frame > 0.0 && overlap > 0.0 {
            (overlap / duration_per_frame).clamp(0.0, frames_per_window.saturating_sub(1) as f64)
        } else {
            0.0
        };
        let step = (frames_per_window as f64) - overlapping_frames;
        let window_bases: Vec<usize> = (0..num_windows)
            .map(|w| ((w as f64) * step) as usize)
            .collect();
        try_stitch_probs_with_starts(&probs, &window_bases, Some(v))
            .map_err(PyValueError::new_err)?
    } else {
        crate::common::stitch_probs(&probs, overlap, duration_per_frame)
    };
    Ok(stitched_probs.into_pyarray(py).unbind())
}

#[pyfunction]
#[pyo3(signature = (py_probs, window_frame_starts, valid_frames=None))]
fn stitch_probs_with_starts(
    py: Python,
    py_probs: &Bound<'_, PyAny>,
    window_frame_starts: Vec<i64>,
    valid_frames: Option<i64>,
) -> PyResult<Py<PyArray2<f32>>> {
    let starts = parse_window_starts(window_frame_starts)?;
    let valid_opt = parse_nonneg_usize_opt(valid_frames, "valid_frames")?;
    let aligned = ensure_aligned_f32_array::<ndarray::Ix3>(py, py_probs, 3)?;
    let array = aligned.readonly();
    let probs = array.as_array();

    let stitched = try_stitch_probs_with_starts(&probs, &starts, valid_opt)
        .map_err(PyValueError::new_err)?;
    Ok(stitched.into_pyarray(py).unbind())
}

/// Extractor for non-negative `u32` frame counts matching `labels.validate_decode_config`:
/// accepts `int` and `numbers.Integral` scalars (e.g. `np.int64`), and explicitly rejects
/// `bool`, `np.bool_`, floats, strings, `np.ndarray`, negatives, and values `> u32::MAX`.
#[derive(Clone, Copy, Debug)]
struct PyNonBoolU32(u32);

impl<'a, 'py> FromPyObject<'a, 'py> for PyNonBoolU32 {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let ob = ob.to_owned();
        if ob.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "Expected a non-negative int (not bool), got {ob}"
            )));
        }
        if !ob.is_instance_of::<PyInt>() {
            let integral = ob.py().import("numbers")?.getattr("Integral")?;
            if !ob.is_instance(&integral)? {
                return Err(PyValueError::new_err(format!(
                    "Expected a non-negative int scalar, got {ob}"
                )));
            }
        }
        let val: i128 = ob.extract().map_err(|_| {
            PyValueError::new_err(format!("Expected a non-negative int scalar, got {ob}"))
        })?;
        if val < 0 || val > u32::MAX as i128 {
            return Err(PyValueError::new_err(format!(
                "Frame count must be in 0..={}, got {val}",
                u32::MAX
            )));
        }
        Ok(PyNonBoolU32(val as u32))
    }
}

/// Extractor for strict real scalar `f64` parameters matching `labels.validate_decode_config`:
/// accepts `float`, `int`, and `numbers.Real` scalars (e.g. `np.float32`), and explicitly
/// rejects `bool`, `np.bool_`, strings, and `np.ndarray`.
#[derive(Clone, Copy, Debug)]
struct PyStrictF64(f64);

impl<'a, 'py> FromPyObject<'a, 'py> for PyStrictF64 {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let ob = ob.to_owned();
        if ob.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "Expected a real number (not bool), got {ob}"
            )));
        }
        if !ob.is_instance_of::<PyFloat>() && !ob.is_instance_of::<PyInt>() {
            let real = ob.py().import("numbers")?.getattr("Real")?;
            if !ob.is_instance(&real)? {
                return Err(PyValueError::new_err(format!(
                    "Expected a real scalar number, got {ob}"
                )));
            }
        }
        let val: f64 = ob.extract().map_err(|_| {
            PyValueError::new_err(format!("Expected a real scalar number, got {ob}"))
        })?;
        Ok(PyStrictF64(val))
    }
}

#[pyfunction]
#[pyo3(
    signature = (
        py_probs,
        duration_per_frame = PyStrictF64(0.02),
        onset_threshold = PyStrictF64(0.4),
        offset_threshold = PyStrictF64(0.35),
        frame_threshold = PyStrictF64(0.2),
        pedal_onset_threshold = PyStrictF64(0.3),
        pedal_offset_threshold = PyStrictF64(0.3),
        pedal_frame_threshold = PyStrictF64(0.3),
        min_gap_frames = PyNonBoolU32(3),
        velocity_readout = "peak",
        pedal_extend_threshold = Some(PyStrictF64(0.6)),
        offset_confirm_frame_threshold = Some(PyStrictF64(0.4)),
        offset_confirm_frames = PyNonBoolU32(3),
    ),
    text_signature = "(py_probs, duration_per_frame=0.02, onset_threshold=0.4, offset_threshold=0.35, frame_threshold=0.2, pedal_onset_threshold=0.3, pedal_offset_threshold=0.3, pedal_frame_threshold=0.3, min_gap_frames=3, velocity_readout='peak', pedal_extend_threshold=0.6, offset_confirm_frame_threshold=0.4, offset_confirm_frames=3)"
)]
#[allow(clippy::too_many_arguments)]
fn decode_factored_events_rust(
    py: Python,
    py_probs: &Bound<'_, PyAny>,
    duration_per_frame: PyStrictF64,
    onset_threshold: PyStrictF64,
    offset_threshold: PyStrictF64,
    frame_threshold: PyStrictF64,
    pedal_onset_threshold: PyStrictF64,
    pedal_offset_threshold: PyStrictF64,
    pedal_frame_threshold: PyStrictF64,
    min_gap_frames: PyNonBoolU32,
    velocity_readout: &str,
    pedal_extend_threshold: Option<PyStrictF64>,
    offset_confirm_frame_threshold: Option<PyStrictF64>,
    offset_confirm_frames: PyNonBoolU32,
) -> PyResult<(Py<PyList>, Py<PyList>)> {
    let duration_per_frame = duration_per_frame.0;
    if !duration_per_frame.is_finite() || duration_per_frame <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "duration_per_frame must be finite and positive, got {duration_per_frame}"
        )));
    }
    let vel_mode = match velocity_readout {
        "peak" => VelocityReadout::Peak,
        "attack_window" => VelocityReadout::AttackWindow,
        other => {
            return Err(PyValueError::new_err(format!(
                "velocity_readout must be 'peak' or 'attack_window', got {other:?}"
            )));
        }
    };
    let config = DecodeConfig {
        onset_threshold: onset_threshold.0,
        offset_threshold: offset_threshold.0,
        frame_threshold: frame_threshold.0,
        pedal_onset_threshold: pedal_onset_threshold.0,
        pedal_offset_threshold: pedal_offset_threshold.0,
        pedal_frame_threshold: pedal_frame_threshold.0,
        min_gap_frames: min_gap_frames.0 as usize,
        velocity_readout: vel_mode,
        pedal_extend_threshold: pedal_extend_threshold.map(|v| v.0),
        offset_confirm_frame_threshold: offset_confirm_frame_threshold.map(|v| v.0),
        offset_confirm_frames: offset_confirm_frames.0 as usize,
    };
    config.validate().map_err(PyValueError::new_err)?;

    let aligned = ensure_aligned_f32_array::<ndarray::Ix2>(py, py_probs, 2)?;
    let array = aligned.readonly();
    let probs = array.as_array();
    if !matches!(probs.ncols(), PEDAL_OFFSET | PACKED_HEAD_DIM | PACKED_TARGET_DIM) {
        return Err(PyValueError::new_err(format!(
            "Expected {}, {}, or {} columns, got {}",
            PEDAL_OFFSET, PACKED_HEAD_DIM, PACKED_TARGET_DIM, probs.ncols()
        )));
    }
    let decoded = decode_packed_events(&probs, &config).expect("validated packed width");

    let notes: Vec<(f64, f64, u8, f32)> = decoded
        .notes
        .into_iter()
        .map(|n| {
            (
                n.onset_time_frames * duration_per_frame,
                n.offset_time_frames * duration_per_frame,
                n.key,
                n.velocity_norm,
            )
        })
        .collect();
    let pedals: Vec<(f64, f64)> = decoded
        .pedals
        .into_iter()
        .map(|p| {
            (
                p.onset_time_frames * duration_per_frame,
                p.offset_time_frames * duration_per_frame,
            )
        })
        .collect();
    Ok((PyList::new(py, &notes)?.unbind(), PyList::new(py, &pedals)?.unbind()))
}

#[pyclass]
struct MaestroTargetIndex {
    inner: FactoredTargetIndex,
}

#[pymethods]
impl MaestroTargetIndex {
    #[new]
    #[pyo3(signature = (notes, pedals, sustain_intervals, has_pedal))]
    fn new(
        notes: PyReadonlyArray2<'_, f64>,
        pedals: PyReadonlyArray2<'_, f64>,
        sustain_intervals: PyReadonlyArray2<'_, f64>,
        has_pedal: bool,
    ) -> PyResult<Self> {
        let notes_v = notes.as_array();
        if notes_v.ndim() != 2 || notes_v.shape()[1] != 4 {
            return Err(PyValueError::new_err(format!(
                "notes must have shape (N, 4), got {:?}",
                notes_v.shape()
            )));
        }
        let pedals_v = pedals.as_array();
        if pedals_v.ndim() != 2 || pedals_v.shape()[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "pedals must have shape (P, 3), got {:?}",
                pedals_v.shape()
            )));
        }
        let sustain_v = sustain_intervals.as_array();
        if sustain_v.ndim() != 2 || sustain_v.shape()[1] != 2 {
            return Err(PyValueError::new_err(format!(
                "sustain_intervals must have shape (S, 2), got {:?}",
                sustain_v.shape()
            )));
        }

        let mut raw_notes = Vec::with_capacity(notes_v.shape()[0]);
        for row in notes_v.rows() {
            let onset_sec = row[0];
            let offset_sec = row[1];
            let key_f = row[2];
            let vel_f = row[3];
            if !onset_sec.is_finite() || !offset_sec.is_finite() || !key_f.is_finite() || !vel_f.is_finite() {
                return Err(PyValueError::new_err("notes contains non-finite values"));
            }
            if key_f.fract() != 0.0 {
                return Err(PyValueError::new_err(format!(
                    "note key must be an integer, got {key_f}"
                )));
            }
            let key_i = key_f as i64;
            if key_i < 0 || key_i >= NUM_PIANO_KEYS as i64 {
                continue;
            }
            raw_notes.push(NoteEvent {
                onset_sec,
                offset_sec,
                key: key_i as u8,
                velocity: normalize_velocity_f64(vel_f) as f32,
            });
        }

        let mut label_pedals = Vec::with_capacity(pedals_v.shape()[0]);
        for row in pedals_v.rows() {
            let onset_sec = row[0];
            let offset_sec = row[1];
            let value = row[2];
            if !onset_sec.is_finite() || !offset_sec.is_finite() || !value.is_finite() {
                return Err(PyValueError::new_err("pedals contains non-finite values"));
            }
            label_pedals.push(PedalEvent {
                onset_sec,
                offset_sec,
                value,
            });
        }

        let mut intervals = Vec::with_capacity(sustain_v.shape()[0]);
        for row in sustain_v.rows() {
            let ps = row[0];
            let pe = row[1];
            if !ps.is_finite() || !pe.is_finite() {
                return Err(PyValueError::new_err("sustain_intervals contains non-finite values"));
            }
            intervals.push((ps, pe));
        }

        Ok(Self {
            inner: FactoredTargetIndex::new(raw_notes, label_pedals, intervals, has_pedal, true),
        })
    }

    #[pyo3(signature = (num_frames, start_frame, duration_per_frame, num_frames_with_backing_samples=None, apply_sustain=false, include_finger_release=false, window_start_sec=None, sample_grid=None))]
    #[allow(clippy::too_many_arguments)]
    fn to_frame_events(
        &self,
        py: Python<'_>,
        num_frames: i64,
        start_frame: i64,
        duration_per_frame: f64,
        num_frames_with_backing_samples: Option<i64>,
        apply_sustain: bool,
        include_finger_release: bool,
        window_start_sec: Option<f64>,
        sample_grid: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyArray2<f32>>> {
        if !duration_per_frame.is_finite() || duration_per_frame <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "duration_per_frame must be positive, got {duration_per_frame}"
            )));
        }
        if num_frames < 0 {
            return Err(PyValueError::new_err(format!(
                "num_frames must be non-negative, got {num_frames}"
            )));
        }
        if let Some(sec) = window_start_sec {
            if !sec.is_finite() {
                return Err(PyValueError::new_err(format!(
                    "window_start_sec must be finite, got {sec}"
                )));
            }
        }
        let n_frames = num_frames as usize;
        let resolved_grid = extract_sample_window_grid(sample_grid, n_frames)?;
        let (flat, target_dim) = match (resolved_grid, window_start_sec) {
            (Some(g), _) => {
                let start_sec = (g.start_sample as f64) / (g.sample_rate as f64);
                self.inner.rasterize_window_with_grid_flat(
                    n_frames,
                    start_sec,
                    duration_per_frame,
                    num_frames_with_backing_samples,
                    apply_sustain,
                    include_finger_release,
                    Some(g),
                )
            }
            (None, Some(sec)) => self.inner.rasterize_window_at_sec_flat(
                n_frames,
                sec,
                duration_per_frame,
                num_frames_with_backing_samples,
                apply_sustain,
                include_finger_release,
            ),
            (None, None) => self.inner.rasterize_window_flat(
                n_frames,
                start_frame,
                duration_per_frame,
                num_frames_with_backing_samples,
                apply_sustain,
                include_finger_release,
            ),
        };
        let arr = Array2::from_shape_vec((n_frames, target_dim), flat).map_err(|e| {
            PyValueError::new_err(format!("Failed to shape factored target array: {e}"))
        })?;
        Ok(arr.into_pyarray(py).unbind())
    }
}

fn extract_sample_window_grid(
    grid_opt: Option<&Bound<'_, PyAny>>,
    num_frames: usize,
) -> PyResult<Option<SampleWindowGrid>> {
    let Some(obj) = grid_opt else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let seq_len = obj.len().map_err(|_| {
        PyTypeError::new_err(
            "sample_grid must be a tuple of (start_sample, sample_rate, samples_per_window[, ratio[, source_end_sample]])",
        )
    })?;
    if !(3..=5).contains(&seq_len) {
        return Err(PyValueError::new_err(format!(
            "sample_grid must have 3, 4, or 5 elements, got {seq_len}"
        )));
    }
    let s0: usize = obj.get_item(0)?.extract()?;
    let sr: u32 = obj.get_item(1)?.extract()?;
    let spw: usize = obj.get_item(2)?.extract()?;
    let ratio: f64 = if seq_len >= 4 {
        let r_obj = obj.get_item(3)?;
        if r_obj.is_none() {
            1.0
        } else {
            let r = extract_f64_no_bool(&r_obj, "sample_grid ratio")?;
            if !r.is_finite() || r <= 0.0 {
                return Err(PyValueError::new_err(format!(
                    "sample_grid ratio must be finite and positive, got {r}"
                )));
            }
            r
        }
    } else {
        1.0
    };
    let source_end_sample: Option<usize> = if seq_len == 5 {
        let end_obj = obj.get_item(4)?;
        if end_obj.is_none() {
            None
        } else {
            Some(end_obj.extract::<usize>()?)
        }
    } else {
        None
    };
    let g = SampleWindowGrid::new(s0, sr, spw, num_frames)
        .with_tuning_jitter(ratio, source_end_sample);
    Ok(g.is_valid().then_some(g))
}

#[pyfunction]
#[pyo3(signature = (jitter_seed, probability, max_cents=None))]
fn sample_tuning_jitter_ratio(
    jitter_seed: u64,
    probability: &Bound<'_, PyAny>,
    max_cents: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<f64>> {
    let prob = extract_f64_no_bool(probability, "probability")?;
    validate_unit_probability("probability", prob).map_err(PyValueError::new_err)?;
    let mc = match max_cents {
        Some(obj) => extract_f64_no_bool(obj, "max_cents")?,
        None => TUNING_JITTER_DEFAULT_MAX_CENTS,
    };
    if !mc.is_finite() || mc < 0.0 {
        return Err(PyValueError::new_err(format!(
            "max_cents must be finite and >= 0.0, got {mc}"
        )));
    }
    Ok(sample_tuning_jitter_ratio_from_seed(jitter_seed, prob, mc))
}

#[pyfunction]
#[pyo3(signature = (stereo_slice, ratio, out_len, pre_offset=0, avail_after=None))]
fn resample_tuning_jitter_window(
    py: Python<'_>,
    stereo_slice: &Bound<'_, PyAny>,
    ratio: &Bound<'_, PyAny>,
    out_len: usize,
    pre_offset: usize,
    avail_after: Option<usize>,
) -> PyResult<Py<PyArray2<f32>>> {
    let ratio = extract_f64_no_bool(ratio, "ratio")?;
    if !ratio.is_finite() || ratio <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "ratio must be finite and positive, got {ratio}"
        )));
    }
    let aligned = ensure_aligned_f32_array::<ndarray::Ix2>(py, stereo_slice, 2)?;
    let arr = aligned.readonly();
    let view = arr.as_array();
    if view.shape()[0] != 2 {
        return Err(PyValueError::new_err(format!(
            "stereo_slice must have shape (2, N), got {:?}",
            view.shape()
        )));
    }
    let n = view.shape()[1];
    let (left, right) = if let Some(slice) = view.as_slice() {
        (slice[..n].to_vec(), slice[n..2 * n].to_vec())
    } else {
        (
            view.row(0).iter().copied().collect(),
            view.row(1).iter().copied().collect(),
        )
    };
    let eff_avail = avail_after.unwrap_or_else(|| n.saturating_sub(pre_offset));
    let out_arr = py.detach(move || {
        let (res_l, res_r) = resample_tuning_jitter_stereo_window(
            &left, &right, pre_offset, eff_avail, out_len, ratio,
        );
        let mut flat = Vec::with_capacity(2 * out_len);
        flat.extend_from_slice(&res_l);
        flat.extend_from_slice(&res_r);
        Array2::from_shape_vec((2, out_len), flat)
            .expect("exact (2, out_len) stereo shape")
    });
    Ok(out_arr.into_pyarray(py).unbind())
}

#[pymodule]
fn modelutil(m: &Bound<'_, PyModule>) -> PyResult<()> {
    env_logger::init();

    m.add_class::<DatasetTransfromSettings>()?;
    m.add_class::<MaestroTargetIndex>()?;

    m.add_function(wrap_pyfunction!(load_full_audio, m)?)?;
    m.add_function(wrap_pyfunction!(load_events_and_audio, m)?)?;
    m.add_function(wrap_pyfunction!(load_events_and_audio_with_transformations, m)?)?;
    m.add_function(wrap_pyfunction!(load_events_and_preloaded_audio, m)?)?;
    m.add_function(wrap_pyfunction!(load_events_and_preloaded_audio_with_transformations, m)?)?;
    m.add_function(wrap_pyfunction!(build_csv_frame_targets, m)?)?;
    m.add_function(wrap_pyfunction!(apply_augmentations, m)?)?;
    m.add_function(wrap_pyfunction!(transform_events_and_audio, m)?)?;
    m.add_function(wrap_pyfunction!(stitch_probs, m)?)?;
    m.add_function(wrap_pyfunction!(stitch_probs_with_starts, m)?)?;
    m.add_function(wrap_pyfunction!(decode_factored_events_rust, m)?)?;
    m.add_function(wrap_pyfunction!(clear_rir_caches, m)?)?;
    m.add_function(wrap_pyfunction!(set_rir_cache_mode, m)?)?;
    m.add_function(wrap_pyfunction!(sample_tuning_jitter_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(resample_tuning_jitter_window, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{key_to_piano_index, KEY_FRAME_OFFSET, KEY_OFFSET_OFFSET, ONSET_OFFSET};
    use uuid::Uuid;

    #[test]
    fn build_ffmpeg_args_forces_stereo_for_mono_and_non_aac() {
        let args = build_ffmpeg_args("mono.wav", "/tmp/out.raw", 16000, None, None);
        assert!(args.windows(2).any(|w| w == ["-ac", "2"]));
        assert!(args.windows(2).any(|w| w == ["-ar", "16000"]));
        assert!(args.windows(2).any(|w| w == ["-f", "f32le"]));
        assert!(!args.iter().any(|a| a.contains("channelsplit")));
        assert!(!args.iter().any(|a| a == "-af"));
    }

    #[test]
    fn build_ffmpeg_args_applies_aac_delay_and_stereo_upmix() {
        let args = build_ffmpeg_args("mono.aac", "/tmp/out.raw", 16000, Some(5.0), Some(0.0464));
        assert!(args.windows(2).any(|w| w == ["-c:a", "aac"]));
        assert!(args.windows(2).any(|w| w == ["-af", "atrim=start=0.0464"]));
        assert!(args.windows(2).any(|w| w == ["-ac", "2"]));
        assert!(args.windows(2).any(|w| w == ["-t", "5"]));
    }

    #[test]
    fn deinterleave_stereo_f32le_splits_channels_and_resizes() {
        let interleaved: Vec<f32> = vec![1.0, -1.0, 2.0, -2.0, 3.0, -3.0];
        let mut bytes = Vec::new();
        for s in &interleaved {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        let (left, right) = deinterleave_stereo_f32le(&bytes, 16000, None);
        assert_eq!(left, vec![1.0, 2.0, 3.0]);
        assert_eq!(right, vec![-1.0, -2.0, -3.0]);

        let (left_pad, right_pad) = deinterleave_stereo_f32le(&bytes, 10, Some(0.5));
        assert_eq!(left_pad, vec![1.0, 2.0, 3.0, 0.0, 0.0]);
        assert_eq!(right_pad, vec![-1.0, -2.0, -3.0, 0.0, 0.0]);
    }

    #[test]
    fn normalize_stereo_samples_handles_empty_quiet_and_mono_duplicated() {
        // Empty audio must not panic
        let (l_empty, r_empty) = normalize_stereo_samples(&[], &[]);
        assert!(l_empty.is_empty() && r_empty.is_empty());

        // Quiet audio passes through unnormalized
        let (l_quiet, r_quiet) = normalize_stereo_samples(&[0.01, -0.02], &[0.01, -0.02]);
        assert!((l_quiet[0].to_f32() - 0.01).abs() < 1e-3);
        assert!((r_quiet[1].to_f32() + 0.02).abs() < 1e-3);

        // Mono duplicated to both channels normalizes to unit RMS
        let mono = vec![0.5, -0.5, 0.5, -0.5];
        let (l_norm, r_norm) = normalize_stereo_samples(&mono, &mono);
        assert_eq!(l_norm, r_norm);
        assert!((l_norm[0].to_f32() - 1.0).abs() < 1e-2);
    }

    fn make_sine_batch(num_items: usize, num_samples: usize, num_frames: usize, sample_rate: u32, freq_hz: f64) -> EventsAndAudio {
        let mut samples = Vec::with_capacity(num_items);
        let mut events = Vec::with_capacity(num_items);
        let mut sample_names = Vec::with_capacity(num_items);
        for item in 0..num_items {
            let mut left = Vec::with_capacity(num_samples);
            let mut right = Vec::with_capacity(num_samples);
            for i in 0..num_samples {
                let t = (i as f64) / (sample_rate as f64);
                let v = (0.5 * (2.0 * PI * freq_hz * t).sin()) as f32;
                left.push(v);
                right.push(v * 0.8);
            }
            let mut ev = vec![vec![0.0f32; PACKED_TARGET_DIM]; num_frames];
            let active_key = (39 + item) % 88;
            for f in 0..num_frames {
                ev[f][FRAME_OFFSET + active_key] = 1.0;
                ev[f][VELOCITY_OFFSET + active_key] = 0.8;
            }
            if num_frames > 0 {
                ev[0][ONSET_OFFSET + active_key] = 1.0;
            }
            samples.push((left, right));
            events.push(ev);
            sample_names.push(format!("s{}", item));
        }
        EventsAndAudio { samples, events, sample_names }
    }

    fn zero_settings(seed: Option<u64>) -> DatasetTransfromSettings {
        DatasetTransfromSettings::try_new(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, seed,
            3.0, 3.0, 0.10, 0.35, 0.60,
            None, 0.0, 0.0, String::from("train"),
            0.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
            String::from("train"),
        )
        .unwrap()
    }

    fn assert_finite_and_bounded(batch: &EventsAndAudio, max_abs: f32) {
        for (l, r) in &batch.samples {
            for &s in l.iter().chain(r.iter()) {
                assert!(s.is_finite(), "non-finite audio sample: {}", s);
                assert!(s.abs() <= max_abs, "clipped/excessive audio sample: {} > {}", s, max_abs);
            }
        }
        for ev in &batch.events {
            for frame in ev {
                for &v in frame {
                    assert!(v.is_finite() && (0.0..=1.0).contains(&v), "invalid label value: {}", v);
                }
            }
        }
    }

    #[test]
    fn transform_for_training_handles_empty_batch_and_uses_pan_probability() {
        let mut settings = zero_settings(Some(42));
        settings.pan_probability = 1.0;

        let mut empty = EventsAndAudio {
            samples: vec![],
            events: vec![],
            sample_names: vec![],
        };
        transform_for_training(&mut empty, 16000, &settings);

        let mut batch = EventsAndAudio {
            samples: (0..20).map(|_| (vec![1.0; 16], vec![1.0; 16])).collect(),
            events: (0..20).map(|_| vec![vec![0.0; PACKED_TARGET_DIM]; 4]).collect(),
            sample_names: (0..20).map(|i| format!("s{}", i)).collect(),
        };
        transform_for_training(&mut batch, 16000, &settings);
        let any_panned = batch.samples.iter().any(|(l, r)| (l[0] - r[0]).abs() > 1e-4);
        assert!(any_panned, "expected pan_probability=1.0 to pan samples even when channel_switch_probability=0.0");
    }

    #[test]
    fn seeded_augmentation_differs_across_batches_but_is_reproducible() {
        let mut settings = zero_settings(Some(11));
        settings.gain_probability = 1.0;
        let run = |names: [&str; 2]| {
            let mut batch = make_sine_batch(2, 400, 10, 16000, 440.0);
            batch.sample_names = names.iter().map(|n| n.to_string()).collect();
            transform_for_training(&mut batch, 16000, &settings);
            batch.samples
        };
        assert_eq!(run(["a+0", "a+1"]), run(["a+0", "a+1"]));
        assert_ne!(run(["a+0", "a+1"]), run(["b+0", "b+1"]));
    }

    #[test]
    fn tuning_jitter_deterministic_preserves_length_keys_and_bounds() {
        let mut settings = zero_settings(Some(999));
        settings.tuning_jitter_probability = 1.0;

        let mut b1 = make_sine_batch(3, 4000, 100, 16000, 440.0);
        let mut b2 = make_sine_batch(3, 4000, 100, 16000, 440.0);
        let orig_b1 = b1.samples.clone();

        transform_for_training(&mut b1, 16000, &settings);
        transform_for_training(&mut b2, 16000, &settings);

        // Deterministic seed yields identical outputs
        assert_eq!(b1.samples, b2.samples);
        assert_eq!(b1.events, b2.events);
        assert_finite_and_bounded(&b1, 1.05);

        for idx in 0..3 {
            assert_eq!(b1.samples[idx].0.len(), 4000);
            assert_eq!(b1.samples[idx].1.len(), 4000);
            assert_eq!(b1.events[idx].len(), 100);
            // Audio actually changed (shifted)
            assert_ne!(b1.samples[idx].0, orig_b1[idx].0);
            // Key index unchanged (only active_key is non-zero; no semitone shift within ±30 cents)
            let active_key = (39 + idx) % 88;
            for f in 1..95 {
                assert!(b1.events[idx][f][FRAME_OFFSET + active_key] > 0.5);
                for k in 0..NUM_PIANO_KEYS {
                    if k != active_key {
                        assert_eq!(b1.events[idx][f][FRAME_OFFSET + k], 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn reverb_synthetic_and_real_wav_preserves_length_labels_and_determinism() {
        let mut settings = zero_settings(Some(77));
        settings.reverb_probability = 1.0;

        let mut b1 = make_sine_batch(2, 4000, 100, 16000, 440.0);
        let orig_events = b1.events.clone();
        let orig_audio = b1.samples.clone();
        let mut b2 = make_sine_batch(2, 4000, 100, 16000, 440.0);

        transform_for_training(&mut b1, 16000, &settings);
        transform_for_training(&mut b2, 16000, &settings);

        assert_eq!(b1.samples, b2.samples);
        assert_eq!(b1.events, orig_events); // Reverb never alters labels
        assert_ne!(b1.samples, orig_audio);
        assert_finite_and_bounded(&b1, 1.05);
        assert_eq!(b1.samples[0].0.len(), 4000);

        // Also test optional real RIR WAV directory
        let tmp_dir = std::env::temp_dir().join(format!("a2m_rir_test_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let wav_path = tmp_dir.join("room.wav");
        // Write a valid 16-bit mono PCM WAV with direct impulse + reflection
        let rir_samples: Vec<i16> = (0..64)
            .map(|i| match i {
                2 => 30000,   // peak at index 2 (verify pre-delay trimming!)
                20 => 10000,
                40 => -5000,
                _ => 0,
            })
            .collect();
        let data_bytes = (rir_samples.len() * 2) as u32;
        let mut wav_bytes = Vec::new();
        wav_bytes.extend_from_slice(b"RIFF");
        wav_bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav_bytes.extend_from_slice(b"WAVEfmt ");
        wav_bytes.extend_from_slice(&16u32.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes());     // PCM
        wav_bytes.extend_from_slice(&1u16.to_le_bytes());     // mono
        wav_bytes.extend_from_slice(&16000u32.to_le_bytes()); // sr
        wav_bytes.extend_from_slice(&32000u32.to_le_bytes()); // byte rate
        wav_bytes.extend_from_slice(&2u16.to_le_bytes());     // block align
        wav_bytes.extend_from_slice(&16u16.to_le_bytes());    // bits/sample
        wav_bytes.extend_from_slice(b"data");
        wav_bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for s in rir_samples {
            wav_bytes.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(&wav_path, wav_bytes).unwrap();

        let parsed_rir = read_wav_rir_mono(&wav_path, 16000).expect("failed to parse test WAV RIR");
        assert!(parsed_rir[0] > 0.8, "peak impulse should be aligned at sample 0");

        let mut real_settings = zero_settings(Some(77));
        real_settings.reverb_probability = 1.0;
        real_settings.rir_dir = Some(tmp_dir.to_string_lossy().into_owned());
        let mut b_real = make_sine_batch(1, 2000, 50, 16000, 440.0);
        let orig_real_ev = b_real.events.clone();
        transform_for_training(&mut b_real, 16000, &real_settings);
        assert_eq!(b_real.events, orig_real_ev);
        assert_eq!(b_real.samples[0].0.len(), 2000);
        assert_finite_and_bounded(&b_real, 1.05);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn eq_filtering_preserves_length_labels_determinism_and_bounds() {
        let mut settings = zero_settings(Some(314));
        settings.eq_probability = 1.0;

        let mut b1 = make_sine_batch(3, 4000, 100, 16000, 440.0);
        let orig_events = b1.events.clone();
        let orig_audio = b1.samples.clone();
        let mut b2 = make_sine_batch(3, 4000, 100, 16000, 440.0);

        transform_for_training(&mut b1, 16000, &settings);
        transform_for_training(&mut b2, 16000, &settings);

        assert_eq!(b1.samples, b2.samples);
        assert_eq!(b1.events, orig_events); // EQ never alters labels
        assert_ne!(b1.samples, orig_audio);
        assert_finite_and_bounded(&b1, 1.05);
        for (l, r) in &b1.samples {
            assert_eq!(l.len(), 4000);
            assert_eq!(r.len(), 4000);
        }
    }

    #[test]
    fn transform_for_training_skips_pan_and_channel_switch_on_mono_unless_enabled() {
        let mut settings = zero_settings(Some(42));
        settings.pan_probability = 1.0;
        settings.channel_switch_probability = 1.0;

        let make_batch = || EventsAndAudio {
            samples: (0..16).map(|_| (vec![0.8; 16], vec![0.8; 16])).collect(),
            events: (0..16).map(|_| vec![vec![0.0; PACKED_TARGET_DIM]; 4]).collect(),
            sample_names: (0..16).map(|i| format!("m{}", i)).collect(),
        };
        let all_mono = vec![true; 16];

        // Default (allow_stereo_augment_on_mono = false): mono samples must remain untouched
        let mut batch_blocked = make_batch();
        transform_for_training_with_options(&mut batch_blocked, 16000, &settings, Some(&all_mono), false);
        assert!(
            batch_blocked.samples.iter().all(|(l, r)| l.iter().all(|&x| (x - 0.8).abs() < 1e-6) && r.iter().all(|&x| (x - 0.8).abs() < 1e-6)),
            "mono samples must not be panned or channel-switched when allow_stereo_augment_on_mono=false"
        );

        // Explicit opt-in (allow_stereo_augment_on_mono = true): panning runs on mono samples
        let mut batch_allowed = make_batch();
        transform_for_training_with_options(&mut batch_allowed, 16000, &settings, Some(&all_mono), true);
        let any_panned = batch_allowed.samples.iter().any(|(l, r)| (l[0] - r[0]).abs() > 1e-4);
        assert!(any_panned, "expected pan to run on mono samples when allow_stereo_augment_on_mono=true");
    }

    #[test]
    fn key_to_piano_index_and_convert_to_frame_events_enforce_bounds() {
        assert_eq!(key_to_piano_index(20), None);
        assert_eq!(key_to_piano_index(21), Some(0));
        assert_eq!(key_to_piano_index(108), Some(87));
        assert_eq!(key_to_piano_index(109), None);

        // Out-of-range key in convert_to_frame_events must be ignored rather than panicking
        let parsed = ParsedTrackEvents {
            notes: vec![
                NoteEvent { onset_sec: 0.0, offset_sec: 0.04, key: 0, velocity: 0.75 },
                NoteEvent { onset_sec: 0.0, offset_sec: 0.04, key: 100, velocity: 0.5 },
            ],
            pedals: vec![],
            has_pedal: false,
        };
        let frames = convert_to_frame_events(&parsed, 5, 0, 5, 0.02);
        assert_eq!(frames.len(), 5);
        assert_eq!(frames[0].len(), PACKED_TARGET_DIM);
        assert!(frames[0][0] > 0.9); // onset peak
        assert_eq!(frames[0][FRAME_OFFSET], 1.0);
        assert!((frames[0][VELOCITY_OFFSET] - 0.75).abs() < 1e-6);
        assert_eq!(frames[0][PEDAL_MASK_INDEX], 0.0);
    }

    #[test]
    fn resolve_audio_samples_supports_aac_aif_wav_and_flac() {
        let tmp_dir = std::env::temp_dir().join(format!("a2m_resolve_ext_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        for ext in ["aac", "aif", "wav", "flac"] {
            let stem = tmp_dir.join(format!("sample_{}", ext));
            let file_path = tmp_dir.join(format!("sample_{}.{}", ext, ext));
            std::fs::write(&file_path, b"").unwrap();

            let resolved = resolve_audio_samples(&stem.to_string_lossy()).unwrap();
            assert_eq!(resolved, file_path.to_string_lossy());
        }
        assert!(resolve_audio_samples(&tmp_dir.join("missing").to_string_lossy()).is_err());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn parallel_transform_is_bit_identical_across_thread_counts() {
        let settings = DatasetTransfromSettings::try_new(
            0.8,   // pan
            0.5,   // channel_switch
            0.8,   // gain
            0.8,   // noise
            0.005, // label_smoothing
            0.7,   // tuning_jitter
            0.7,   // reverb
            0.7,   // eq
            None,
            Some(2026),
            3.0,   // gain_max_db
            3.0,   // eq_max_db
            0.10,  // reverb_min_wet
            0.35,  // reverb_max_wet
            0.60,  // reverb_max_rt60
            None,
            0.0,
            0.0,
            String::from("train"),
            0.3, // phone_mic
            0.25, // mono_fold
            0.10, // farfield_positive
            0.05, // farfield_negative
            None,
            None,
            String::from("train"),
        )
        .unwrap();
        let is_mono: Vec<bool> = (0..16).map(|i| i % 3 == 0).collect();

        let pool_1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool_4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        let mut b_single = make_sine_batch(16, 4000, 100, 16000, 440.0);
        let mut b_multi = make_sine_batch(16, 4000, 100, 16000, 440.0);

        pool_1.install(|| {
            transform_for_training_with_options(&mut b_single, 16000, &settings, Some(&is_mono), false);
        });
        pool_4.install(|| {
            transform_for_training_with_options(&mut b_multi, 16000, &settings, Some(&is_mono), false);
        });

        assert_eq!(b_single.samples, b_multi.samples);
        assert_eq!(b_single.events, b_multi.events);
        assert_finite_and_bounded(&b_multi, 5.0);
    }

    #[test]
    fn snr_referenced_noise_scales_with_rms_and_keeps_silence_quiet() {
        let mut settings = zero_settings(Some(2027));
        settings.noise_probability = 1.0;

        let n = 16_000usize;
        // 3 windows: loud (mono RMS ~ 1.0), quiet (mono RMS ~ 0.1), silent (RMS = 0.0)
        let make_const_tone = |amp: f32| -> (Vec<f32>, Vec<f32>) {
            let sig: Vec<f32> = (0..n)
                .map(|i| amp * (2.0 * PI * 440.0 * (i as f64) / 16000.0).sin() as f32 * std::f32::consts::SQRT_2)
                .collect();
            (sig.clone(), sig)
        };
        let orig_loud = make_const_tone(1.0);
        let orig_quiet = make_const_tone(0.1);
        let orig_silent = (vec![0.0f32; n], vec![0.0f32; n]);

        let mut batch = EventsAndAudio {
            samples: vec![orig_loud.clone(), orig_quiet.clone(), orig_silent.clone()],
            events: vec![vec![vec![0.0; PACKED_TARGET_DIM]; 10]; 3],
            sample_names: vec!["loud".into(), "quiet".into(), "silent".into()],
        };
        transform_for_training(&mut batch, 16000, &settings);

        let noise_rms = |orig: &(Vec<f32>, Vec<f32>), aug: &(Vec<f32>, Vec<f32>)| -> f64 {
            let mut sq = 0.0f64;
            for i in 0..n {
                let dl = (aug.0[i] - orig.0[i]) as f64;
                let dr = (aug.1[i] - orig.1[i]) as f64;
                sq += dl * dl + dr * dr;
            }
            (sq / (2 * n) as f64).sqrt()
        };

        let loud_sig_rms = mono_downmix_rms(&orig_loud.0, &orig_loud.1);
        let loud_n_rms = noise_rms(&orig_loud, &batch.samples[0]);
        let loud_snr_db = 20.0 * (loud_sig_rms / loud_n_rms).log10();
        assert!(
            (24.0..=41.0).contains(&loud_snr_db),
            "expected loud SNR in [25, 40] dB, got {:.2} dB",
            loud_snr_db
        );

        let quiet_sig_rms = mono_downmix_rms(&orig_quiet.0, &orig_quiet.1);
        let quiet_n_rms = noise_rms(&orig_quiet, &batch.samples[1]);
        let quiet_snr_db = 20.0 * (quiet_sig_rms / quiet_n_rms).log10();
        assert!(
            (24.0..=41.0).contains(&quiet_snr_db),
            "expected quiet SNR in [25, 40] dB, got {:.2} dB",
            quiet_snr_db
        );

        let silent_n_rms = noise_rms(&orig_silent, &batch.samples[2]);
        assert!(
            (0.9e-6..=6.5e-6).contains(&silent_n_rms),
            "silent window noise RMS must stay in ~[1e-6, 5.6e-6] continuous floor, got {}",
            silent_n_rms
        );

        // Continuity check across 1e-4 floor: rms=9.99e-5 vs rms=1.001e-4 with same seed
        let below = make_const_tone(9.99e-5);
        let above = make_const_tone(1.001e-4);
        let mut b_below = EventsAndAudio {
            samples: vec![below.clone()],
            events: vec![vec![vec![0.0; PACKED_TARGET_DIM]; 4]],
            sample_names: vec!["boundary".into()],
        };
        let mut b_above = EventsAndAudio {
            samples: vec![above.clone()],
            events: vec![vec![vec![0.0; PACKED_TARGET_DIM]; 4]],
            sample_names: vec!["boundary".into()],
        };
        transform_for_training(&mut b_below, 16000, &settings);
        transform_for_training(&mut b_above, 16000, &settings);
        let nr_below = noise_rms(&below, &b_below.samples[0]);
        let nr_above = noise_rms(&above, &b_above.samples[0]);
        assert!(
            (nr_above / nr_below - 1.0).abs() < 0.02,
            "discontinuous noise across 1e-4 floor: below={}, above={}",
            nr_below,
            nr_above
        );
        assert!(nr_below < 6.5e-6 && nr_above < 6.5e-6);
    }

    #[test]
    fn velocity_mask_is_preserved_across_label_smoothing_and_tuning_jitter() {
        // 1. Label smoothing must NEVER touch velocity_mask, velocity, or pedal_mask
        let mut settings = zero_settings(Some(10));
        settings.label_smoothing_alpha = 0.05;
        let mut batch = make_sine_batch(1, 800, 20, 16000, 440.0);
        batch.events[0][2][VELOCITY_MASK_OFFSET + 39] = 1.0;
        batch.events[0][5][PEDAL_MASK_INDEX] = 1.0;
        let orig_vel_mask: Vec<Vec<f32>> = batch.events[0]
            .iter()
            .map(|r| r[VELOCITY_MASK_OFFSET..PACKED_TARGET_DIM].to_vec())
            .collect();
        transform_for_training(&mut batch, 16000, &settings);
        for f in 0..20 {
            assert_eq!(
                &batch.events[0][f][VELOCITY_MASK_OFFSET..PACKED_TARGET_DIM],
                &orig_vel_mask[f][..]
            );
        }
        assert_eq!(batch.events[0][5][PEDAL_MASK_INDEX], 1.0);
        assert_eq!(batch.events[0][0][PEDAL_MASK_INDEX], 0.0);

        // 2. Tuning jitter forward-projects isolated 1-frame velocity_mask attacks without dropping them
        // (regression test for seed=2 / 313-frame clip where nearest-neighbor inverse warp skipped isolated frames)
        for seed in [2u64, 7, 42, 99] {
            let mut tj_settings = zero_settings(Some(seed));
            tj_settings.tuning_jitter_probability = 1.0;
            let mut t_batch = make_sine_batch(1, 8000, 313, 16000, 440.0);
            for f in 0..313 {
                t_batch.events[0][f][VELOCITY_MASK_OFFSET + 39] = 0.0;
            }
            for &src_f in &[30usize, 100, 156, 220] {
                t_batch.events[0][src_f][VELOCITY_MASK_OFFSET + 39] = 1.0;
                t_batch.events[0][src_f][VELOCITY_OFFSET + 39] = 0.67;
            }
            transform_for_training(&mut t_batch, 16000, &tj_settings);
            let mask_frames: Vec<usize> = (0..313)
                .filter(|&f| t_batch.events[0][f][VELOCITY_MASK_OFFSET + 39] > 0.5)
                .collect();
            assert_eq!(
                mask_frames.len(),
                4,
                "seed={}: expected all 4 isolated attacks preserved, got {:?}",
                seed,
                mask_frames
            );
            for &f in &mask_frames {
                assert!((t_batch.events[0][f][VELOCITY_OFFSET + 39] - 0.67).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn transform_range_validation_and_small_rt60_no_panic() {
        assert!(validate_transform_ranges(f64::NAN, 3.0, 0.1, 0.35, 0.6).is_err());
        assert!(validate_transform_ranges(f64::INFINITY, 3.0, 0.1, 0.35, 0.6).is_err());
        assert!(validate_transform_ranges(-1.0, 3.0, 0.1, 0.35, 0.6).is_err());
        assert!(validate_transform_ranges(3.0, -0.5, 0.1, 0.35, 0.6).is_err());
        assert!(validate_transform_ranges(3.0, f64::NAN, 0.1, 0.35, 0.6).is_err());
        assert!(validate_transform_ranges(3.0, 3.0, -0.1, 0.35, 0.6).is_err());
        assert!(validate_transform_ranges(3.0, 3.0, 0.5, 0.3, 0.6).is_err());
        assert!(validate_transform_ranges(3.0, 3.0, 0.1, 1.1, 0.6).is_err());
        assert!(validate_transform_ranges(3.0, 3.0, f32::NAN, 0.35, 0.6).is_err());
        assert!(validate_transform_ranges(3.0, 3.0, 0.1, 0.35, 0.0).is_err());
        assert!(validate_transform_ranges(3.0, 3.0, 0.1, 0.35, -0.2).is_err());
        assert!(validate_transform_ranges(3.0, 3.0, 0.1, 0.35, f64::INFINITY).is_err());

        // Small positive reverb_max_rt60 < 0.15 must be valid and never panic
        assert!(validate_transform_ranges(0.0, 0.0, 0.0, 0.0, 0.05).is_ok());
        let mut small_rt60 = zero_settings(Some(123));
        small_rt60.reverb_probability = 1.0;
        small_rt60.reverb_max_rt60 = 0.05;
        let mut batch = make_sine_batch(2, 2000, 50, 16000, 440.0);
        transform_for_training(&mut batch, 16000, &small_rt60);
        assert_finite_and_bounded(&batch, 1.05);
    }

    fn write_mono_pcm16_wav(path: &Path, sample_rate: u32, samples: &[f32]) {
        let mut pcm = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            pcm.extend_from_slice(&v.to_le_bytes());
        }
        let data_bytes = pcm.len() as u32;
        let mut wav = Vec::with_capacity(44 + pcm.len());
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        wav.extend_from_slice(&pcm);
        std::fs::write(path, wav).unwrap();
    }

    fn create_test_distractor_dir(sr: u32) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("a2m_dist_test_{}", Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("audio")).unwrap();

        let n = (sr * 4) as usize; // 4 seconds (> 2 s RIR truncation)
        let cont: Vec<f32> = (0..n)
            .map(|i| 0.3 * (2.0 * PI * 180.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let trans: Vec<f32> = (0..n)
            .map(|i| 0.4 * (2.0 * PI * 900.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let multi: Vec<f32> = (0..n)
            .map(|i| 0.35 * (2.0 * PI * 1500.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();

        write_mono_pcm16_wav(&dir.join("audio/cont.wav"), sr, &cont);
        write_mono_pcm16_wav(&dir.join("audio/trans.wav"), sr, &trans);
        write_mono_pcm16_wav(&dir.join("audio/multi.wav"), sr, &multi);

        let manifest = r#"{
            "version": 1,
            "sample_rate": 16000,
            "category_weights": {
                "room_hum": 0.4,
                "key_clicks": 0.3,
                "speech": 0.3
            },
            "entries": [
                {
                    "path": "audio/cont.wav",
                    "category": "room_hum",
                    "mode": "continuous",
                    "split": "train",
                    "snr_min_db": 20.0,
                    "snr_max_db": 20.0
                },
                {
                    "path": "audio/trans.wav",
                    "category": "speech",
                    "mode": "transient",
                    "split": "train",
                    "snr_min_db": 15.0,
                    "snr_max_db": 15.0
                },
                {
                    "path": "audio/multi.wav",
                    "category": "key_clicks",
                    "mode": "multi_burst",
                    "split": "train",
                    "snr_min_db": 18.0,
                    "snr_max_db": 18.0
                }
            ]
        }"#;
        std::fs::write(dir.join("manifest.json"), manifest).unwrap();
        dir
    }

    #[test]
    fn distractor_validation_rejects_invalid_probs_and_missing_dir() {
        assert!(validate_distractor_settings(&None, -0.1, 0.0, "train").is_err());
        assert!(validate_distractor_settings(&None, 1.1, 0.0, "train").is_err());
        assert!(validate_distractor_settings(&None, 0.0, -0.1, "train").is_err());
        assert!(validate_distractor_settings(&None, 0.0, 1.1, "train").is_err());
        assert!(validate_distractor_settings(&None, f64::NAN, 0.0, "train").is_err());
        assert!(validate_distractor_settings(&Some("/tmp".into()), 0.6, 0.5, "train").is_err());
        assert!(validate_distractor_settings(&None, 0.15, 0.0, "train").is_err());
        assert!(validate_distractor_settings(&None, 0.0, 0.03, "train").is_err());
        assert!(validate_distractor_settings(&Some("   ".into()), 0.1, 0.0, "train").is_err());
        assert!(validate_distractor_settings(&Some("/tmp".into()), 0.1, 0.0, "").is_err());
        assert!(validate_distractor_settings(&None, 0.0, 0.0, "train").is_ok());
        assert!(validate_distractor_settings(&Some("/tmp".into()), 0.5, 0.5, "train").is_ok());
    }

    #[test]
    fn distractor_disabled_preserves_bit_exact_legacy_parity() {
        let dir = create_test_distractor_dir(16000);
        let mut s_none = zero_settings(Some(2028));
        s_none.gain_probability = 0.8;
        s_none.noise_probability = 0.8;
        s_none.label_smoothing_alpha = 0.01;
        s_none.reverb_probability = 0.5;

        let mut s_zero_probs = s_none.clone();
        s_zero_probs.distractor_dir = Some(dir.to_string_lossy().into_owned());
        s_zero_probs.distractor_probability = 0.0;
        s_zero_probs.distractor_negative_probability = 0.0;

        let mut b1 = make_sine_batch(6, 8000, 100, 16000, 440.0);
        let mut b2 = make_sine_batch(6, 8000, 100, 16000, 440.0);
        transform_for_training(&mut b1, 16000, &s_none);
        transform_for_training(&mut b2, 16000, &s_zero_probs);

        assert_eq!(b1.samples, b2.samples);
        assert_eq!(b1.events, b2.events);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn distractor_positive_exact_snr_continuous_transient_and_silent_floor() {
        let sr = 16000u32;
        let dir = std::env::temp_dir().join(format!("a2m_dist_snr_{}", Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("audio")).unwrap();

        let n = (sr * 3) as usize;
        let noise_wave: Vec<f32> = (0..n)
            .map(|i| 0.35 * (2.0 * PI * 700.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        write_mono_pcm16_wav(&dir.join("audio/d.wav"), sr, &noise_wave);

        for (mode, target_snr) in [("continuous", 15.0f64), ("transient", 12.0f64)] {
            let manifest = format!(
                r#"{{"version":1,"entries":[{{"path":"audio/d.wav","category":"speech","mode":"{}","split":"train","snr_min_db":{},"snr_max_db":{}}}]}}"#,
                mode, target_snr, target_snr
            );
            std::fs::write(dir.join("manifest.json"), manifest).unwrap();

            let mut settings = zero_settings(Some(500));
            settings.distractor_dir = Some(dir.to_string_lossy().into_owned());
            settings.distractor_probability = 1.0;

            let win_len = (sr * 2) as usize;
            let mut batch = make_sine_batch(2, win_len, 100, sr, 440.0);
            // Make sample 1 completely silent to test 1e-5 RMS floor safety
            batch.samples[1].0.fill(0.0);
            batch.samples[1].1.fill(0.0);
            let orig_samples = batch.samples.clone();
            let orig_events = batch.events.clone();

            transform_for_training(&mut batch, sr, &settings);

            // Labels completely untouched on positive mix
            assert_eq!(batch.events, orig_events);

            // Compute diff (added distractor) on sample 0 over active samples
            let diff_l: Vec<f32> = batch.samples[0]
                .0
                .iter()
                .zip(orig_samples[0].0.iter())
                .map(|(a, b)| a - b)
                .collect();
            let diff_r: Vec<f32> = batch.samples[0]
                .1
                .iter()
                .zip(orig_samples[0].1.iter())
                .map(|(a, b)| a - b)
                .collect();

            let active_indices: Vec<usize> = (0..win_len)
                .filter(|&i| diff_l[i].abs() > 1e-9 || diff_r[i].abs() > 1e-9)
                .collect();
            assert!(!active_indices.is_empty(), "mode={}: expected non-zero distractor", mode);
            let start = *active_indices.first().unwrap();
            let end = *active_indices.last().unwrap() + 1;
            if mode == "transient" {
                assert!(
                    end - start < win_len,
                    "transient burst should be shorter than full 2 s window or bounded; got {}",
                    end - start
                );
            }

            let p_rms = mono_downmix_rms(&orig_samples[0].0[start..end], &orig_samples[0].1[start..end]);
            let d_rms = mono_downmix_rms(&diff_l[start..end], &diff_r[start..end]);
            let measured_snr = 20.0 * (p_rms / d_rms).log10();
            assert!(
                (measured_snr - target_snr).abs() < 0.15,
                "mode={}: expected SNR {:.2} dB, got {:.3} dB",
                mode,
                target_snr,
                measured_snr
            );

            // Silent piano window must NOT explode gain (RMS <= 1e-5 * 10^(-snr/20) * 1.1)
            let silent_rms = mono_downmix_rms(&batch.samples[1].0, &batch.samples[1].1);
            let expected_cap = 1e-5 * 10.0f64.powf(-target_snr / 20.0) * 1.2;
            assert!(
                silent_rms.is_finite() && silent_rms <= expected_cap,
                "mode={}: silent piano floor violated: rms={} > cap={}",
                mode,
                silent_rms,
                expected_cap
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn distractor_negative_zeros_targets_sets_pedal_mask_and_bypasses_label_smoothing() {
        let sr = 16000u32;
        let dir = create_test_distractor_dir(sr);

        let mut settings = zero_settings(Some(900));
        settings.distractor_dir = Some(dir.to_string_lossy().into_owned());
        settings.distractor_negative_probability = 1.0;
        settings.label_smoothing_alpha = 0.05; // MUST be bypassed on negatives!

        let mut batch = make_sine_batch(3, 16000, 50, sr, 440.0);
        // Set non-zero velocity_mask & pedal_mask=0 initially so we confirm overwrite
        for b in 0..3 {
            for f in 0..50 {
                batch.events[b][f][PEDAL_MASK_INDEX] = 0.0;
                batch.events[b][f][VELOCITY_MASK_OFFSET + 39] = 1.0;
            }
        }
        let orig_audio = batch.samples.clone();

        transform_for_training(&mut batch, sr, &settings);

        for b in 0..3 {
            assert_ne!(batch.samples[b], orig_audio[b], "negative audio must be replaced");
            let rms = mono_downmix_rms(&batch.samples[b].0, &batch.samples[b].1);
            assert!(rms > 0.01 && rms.is_finite(), "expected realistic distractor RMS, got {}", rms);

            for f in 0..50 {
                for col in 0..PEDAL_MASK_INDEX {
                    assert_eq!(
                        batch.events[b][f][col], 0.0,
                        "negative head target col {} must be strictly 0.0 (no label smoothing)",
                        col
                    );
                }
                assert_eq!(
                    batch.events[b][f][PEDAL_MASK_INDEX], 1.0,
                    "negative pedal_mask must be 1.0"
                );
                for col in VELOCITY_MASK_OFFSET..PACKED_TARGET_DIM {
                    assert_eq!(
                        batch.events[b][f][col], 0.0,
                        "negative velocity_mask col {} must be strictly 0.0",
                        col
                    );
                }
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn distractor_parallel_transform_is_bit_identical_across_thread_counts() {
        let sr = 16000u32;
        let dir = create_test_distractor_dir(sr);

        let mut settings = zero_settings(Some(3030));
        settings.distractor_dir = Some(dir.to_string_lossy().into_owned());
        settings.distractor_probability = 0.45;
        settings.distractor_negative_probability = 0.25;
        settings.gain_probability = 0.5;
        settings.noise_probability = 0.5;
        settings.label_smoothing_alpha = 0.01;

        let pool_1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool_8 = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();

        let mut b_1 = make_sine_batch(16, 16000, 50, sr, 440.0);
        let mut b_8 = make_sine_batch(16, 16000, 50, sr, 440.0);

        pool_1.install(|| transform_for_training(&mut b_1, sr, &settings));
        pool_8.install(|| transform_for_training(&mut b_8, sr, &settings));

        assert_eq!(b_1.samples, b_8.samples);
        assert_eq!(b_1.events, b_8.events);
        assert_finite_and_bounded(&b_8, 10.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn reference_convolve_f64_same_len(signal: &[f32], kernel: &[f32]) -> Vec<f32> {
        let n = signal.len();
        let m = kernel.len();
        if n == 0 || m == 0 {
            return signal.to_vec();
        }
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            let mut acc = 0.0f64;
            let k_max = m.min(i + 1);
            for k in 0..k_max {
                acc += (signal[i - k] as f64) * (kernel[k] as f64);
            }
            out[i] = acc as f32;
        }
        out
    }

    fn reference_resample_hann_sinc_f64(input: &[f32], ratio: f64) -> Vec<f32> {
        let n = input.len();
        if n == 0 || (ratio - 1.0).abs() < 1e-9 {
            return input.to_vec();
        }
        let half_width: isize = 4;
        let cutoff = (1.0 / ratio).min(1.0);
        let mut output = vec![0.0f32; n];
        for i in 0..n {
            let src_pos = (i as f64) * ratio;
            if src_pos >= (n as f64) {
                break;
            }
            let center = src_pos.floor() as isize;
            let mut acc = 0.0f64;
            let mut weight_sum = 0.0f64;
            for k in (center - half_width + 1)..=(center + half_width) {
                let x = src_pos - (k as f64);
                if x.abs() >= (half_width as f64) {
                    continue;
                }
                let sinc_arg = PI * x * cutoff;
                let sinc = if sinc_arg.abs() < 1e-12 {
                    cutoff
                } else {
                    sinc_arg.sin() / (PI * x)
                };
                let window = 0.5 * (1.0 + (PI * x / (half_width as f64)).cos());
                let w = sinc * window;
                weight_sum += w;
                if k >= 0 && (k as usize) < n {
                    acc += (input[k as usize] as f64) * w;
                }
            }
            if weight_sum.abs() > 1e-12 {
                output[i] = (acc / weight_sum) as f32;
            }
        }
        output
    }

    #[test]
    fn fast_f32_fft_reverb_matches_reference_f64_convolution_and_edge_lengths() {
        let mut rng = StdRng::seed_from_u64(0x51A7);
        for &(sig_len, ker_l_len, ker_r_len) in &[
            (0usize, 16usize, 16usize),
            (1, 1, 1),
            (2, 1, 2),
            (3, 3, 2),
            (4, 4, 4),
            (7, 5, 9),
            (16, 12, 8),
            (255, 64, 100),
            (1024, 300, 450),
        ] {
            let left: Vec<f32> = (0..sig_len).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let right: Vec<f32> = (0..sig_len).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let mut rir_l: Vec<f32> = (0..ker_l_len)
                .map(|k| rng.gen_range(-0.5..0.5) * (-(k as f32) / 40.0).exp())
                .collect();
            let mut rir_r: Vec<f32> = (0..ker_r_len)
                .map(|k| rng.gen_range(-0.5..0.5) * (-(k as f32) / 50.0).exp())
                .collect();
            if !rir_l.is_empty() {
                rir_l[0] = 0.8;
            }
            if !rir_r.is_empty() {
                rir_r[0] = 0.7;
            }
            // Append trailing near-zero tail to exercise effective_rir_len trimming
            rir_l.extend(std::iter::repeat(1e-8f32).take(16));
            rir_r.extend(std::iter::repeat(0.0f32).take(32));

            let ref_l = reference_convolve_f64_same_len(&left, &rir_l);
            let ref_r = reference_convolve_f64_same_len(&right, &rir_r);

            let fast_l = fft_convolve_same_len(&left, &rir_l);
            let max_diff_1d = ref_l
                .iter()
                .zip(fast_l.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_1d < 1e-4,
                "1D FFT conv mismatch for sig_len={sig_len}: max_diff={max_diff_1d}"
            );

            let dry = 0.7f32;
            let wet = 0.3f32;
            let mut st_l = left.clone();
            let mut st_r = right.clone();
            fft_convolve_stereo_blend_in_place(&mut st_l, &mut st_r, &rir_l, &rir_r, dry, wet);
            for i in 0..sig_len {
                let exp_l = dry * left[i] + wet * ref_l[i];
                let exp_r = dry * right[i] + wet * ref_r[i];
                assert!(
                    (st_l[i] - exp_l).abs() < 1e-4,
                    "stereo L mismatch at sig_len={sig_len} i={i}: got {}, exp {}",
                    st_l[i],
                    exp_l
                );
                assert!(
                    (st_r[i] - exp_r).abs() < 1e-4,
                    "stereo R mismatch at sig_len={sig_len} i={i}: got {}, exp {}",
                    st_r[i],
                    exp_r
                );
            }
        }
    }

    #[test]
    fn fast_sinc_lut_matches_reference_f64_hann_sinc_and_edge_lengths() {
        let mut rng = StdRng::seed_from_u64(0x9981);
        for &cents in &[-49.0f64, -30.0, -7.5, 0.0, 7.5, 30.0, 49.0] {
            let ratio = 2.0f64.powf(cents / 1200.0);
            for &n in &[0usize, 1, 3, 7, 8, 64, 2048] {
                let sig: Vec<f32> = (0..n)
                    .map(|i| {
                        let t = (i as f32) / 16000.0;
                        0.4 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                            + 0.3 * (2.0 * std::f32::consts::PI * 1320.0 * t).cos()
                            + rng.gen_range(-0.05..0.05)
                    })
                    .collect();
                let ref_out = reference_resample_hann_sinc_f64(&sig, ratio);
                let fast_out = resample_hann_sinc(&sig, ratio);
                assert_eq!(ref_out.len(), fast_out.len());
                let max_diff = ref_out
                    .iter()
                    .zip(fast_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-4,
                    "LUT sinc mismatch for cents={cents} n={n}: max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    fn fused_biquad_cascade_matches_sequential_biquads() {
        let filters = [
            BiquadCoeffs::low_shelf(16000.0, 180.0, 2.5, 0.707),
            BiquadCoeffs::peaking_eq(16000.0, 1200.0, -2.0, 1.4),
            BiquadCoeffs::high_shelf(16000.0, 4800.0, 3.0, 0.707),
        ];
        let mut rng = StdRng::seed_from_u64(0xB10A);
        let orig: Vec<f32> = (0..4096).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let mut seq = orig.clone();
        for f in &filters {
            f.apply_in_place(&mut seq);
        }
        let mut fused = orig;
        BiquadCoeffs::apply_cascade_3_in_place(&filters, &mut fused);
        let max_diff = seq
            .iter()
            .zip(fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "fused biquad diff too large: {max_diff}");
    }

    #[test]
    fn fast_reverb_tuning_eq_bit_exact_across_rayon_threads_1_vs_8() {
        let sr = 16000u32;
        let mut settings = zero_settings(Some(4242));
        settings.pan_probability = 0.5;
        settings.channel_switch_probability = 0.5;
        settings.tuning_jitter_probability = 1.0;
        settings.reverb_probability = 1.0;
        settings.reverb_max_rt60 = 0.6;
        settings.eq_probability = 1.0;
        settings.gain_probability = 0.8;
        settings.noise_probability = 0.5;

        let pool_1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool_8 = rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();

        let mut b_1 = make_sine_batch(16, 16000, 50, sr, 440.0);
        let mut b_8 = make_sine_batch(16, 16000, 50, sr, 440.0);

        pool_1.install(|| transform_for_training(&mut b_1, sr, &settings));
        pool_8.install(|| transform_for_training(&mut b_8, sr, &settings));

        assert_eq!(b_1.samples, b_8.samples);
        assert_eq!(b_1.events, b_8.events);
        assert_finite_and_bounded(&b_8, 10.0);
    }

    #[test]
    fn effective_rir_len_cumulative_l1_guards_coherent_long_tail() {
        // Impulse followed by 31,999 coherent taps of 1e-6 (total L1 = 0.032 >> 1e-6).
        // Per-tap trimming used to discard all 31,999 taps and cause ~0.004 error on a DC input.
        let mut rir = vec![1e-6f32; 32_000];
        rir[0] = 1.0;
        let eff = effective_rir_len(&rir);
        assert!(eff >= 31_998, "coherent 1e-6 tail must not be trimmed away, got eff={eff}");

        let dc_sig = vec![1.0f32; 32_000];
        let fast = fft_convolve_same_len(&dc_sig, &rir);
        // Exact convolution of DC=1.0 with [1.0, 1e-6, ..., 1e-6] at index i is 1.0 + i * 1e-6
        let max_err = fast
            .iter()
            .enumerate()
            .map(|(i, &v)| (v as f64 - (1.0 + (i as f64) * 1e-6)).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-4, "coherent tail convolution error too large: {max_err}");

        // Exact trailing zeros and truly negligible tails (L1 <= 1e-6) ARE trimmed
        let mut padded = vec![1.0f32, 0.5, 0.25];
        padded.extend(std::iter::repeat(0.0f32).take(1024));
        assert_eq!(effective_rir_len(&padded), 3);
    }

    #[test]
    fn parallel_load_audio_sample_is_thread_safe_across_rayon_workers() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!(
            "a2m_parallel_load_test_{}_{}",
            std::process::id(),
            nonce
        ));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let wav_path = tmp_dir.join("tone.wav");

        // Write a tiny valid 16 kHz stereo 16-bit PCM WAV (0.1 s = 1600 frames).
        let sr = 16_000u32;
        let num_frames = 1600usize;
        let mut pcm_bytes = Vec::with_capacity(num_frames * 4);
        for i in 0..num_frames {
            let s = ((2.0 * std::f64::consts::PI * 440.0 * (i as f64) / (sr as f64)).sin() * 8000.0) as i16;
            pcm_bytes.extend_from_slice(&s.to_le_bytes());
            pcm_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let data_len = pcm_bytes.len() as u32;
        let mut wav_bytes = Vec::with_capacity(44 + pcm_bytes.len());
        wav_bytes.extend_from_slice(b"RIFF");
        wav_bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav_bytes.extend_from_slice(b"WAVE");
        wav_bytes.extend_from_slice(b"fmt ");
        wav_bytes.extend_from_slice(&16u32.to_le_bytes());
        wav_bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav_bytes.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav_bytes.extend_from_slice(&sr.to_le_bytes());
        wav_bytes.extend_from_slice(&(sr * 4).to_le_bytes());
        wav_bytes.extend_from_slice(&4u16.to_le_bytes());
        wav_bytes.extend_from_slice(&16u16.to_le_bytes());
        wav_bytes.extend_from_slice(b"data");
        wav_bytes.extend_from_slice(&data_len.to_le_bytes());
        wav_bytes.extend_from_slice(&pcm_bytes);
        std::fs::write(&wav_path, &wav_bytes).unwrap();

        let wav_str = wav_path.to_string_lossy().into_owned();
        let results: Vec<(Vec<f32>, Vec<f32>)> = (0..8)
            .into_par_iter()
            .map(|_| load_audio_sample(&wav_str, sr).unwrap())
            .collect();
        for (left, right) in &results {
            assert_eq!(left.len(), num_frames);
            assert_eq!(right.len(), num_frames);
            assert_eq!(left, &results[0].0);
            assert_eq!(right, &results[0].1);
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn sync_loader_loads_pedal_csv_and_handles_missing_audio_and_bad_ffmpeg() {
        let tmp_dir = std::env::temp_dir().join(format!("a2m_sync_loader_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let sr = 16_000u32;
        let samples = vec![0.25f32; sr as usize * 5];
        for idx in 0..2 {
            let stem = tmp_dir.join(format!("clip_{idx}"));
            write_test_f32_mono_wav(&stem.with_extension("wav"), sr, &samples);
            std::fs::write(
                stem.with_extension("csv"),
                "time,duration,key,velocity\n0.20,0.40,60,0.80\n",
            )
            .unwrap();
            std::fs::write(
                stem.with_extension("pedal.csv"),
                "time,duration,value\n0.10,1.00,127\n",
            )
            .unwrap();
        }

        let stems: Vec<String> = (0..2)
            .map(|idx| tmp_dir.join(format!("clip_{idx}")).to_string_lossy().into_owned())
            .collect();
        let (loaded, counts) = load_events_and_audio_rust(&stems, sr, 5.0, 250, true, false)
            .expect("sync rayon loader should load WAV + CSV + companion .pedal.csv");
        assert_eq!(counts, vec![1, 1]);
        assert_eq!(loaded.events.len(), 2);
        // Verify companion .pedal.csv populated PEDAL_MASK_INDEX and PEDAL_OFFSET
        for item_events in &loaded.events {
            assert_eq!(item_events[10][PEDAL_MASK_INDEX], 1.0);
            assert!(
                item_events.iter().any(|row| row[PEDAL_OFFSET + 2] > 0.5),
                "expected active pedal frame channel from companion .pedal.csv"
            );
        }

        // Missing audio returns Err instead of panicking
        let missing = vec![tmp_dir.join("does_not_exist").to_string_lossy().into_owned()];
        let err = load_events_and_audio_rust(&missing, sr, 5.0, 250, true, false)
            .err()
            .expect("missing audio must return Err");
        assert!(err.contains("Audio not found"));

        // Corrupt non-WAV input passed through piped ffmpeg returns FfmpegError cleanly without hanging
        let bad_flac = tmp_dir.join("corrupt.flac");
        std::fs::write(&bad_flac, b"not a valid flac stream").unwrap();
        let ffmpeg_res = generate_raw_audio_using_ffmpeg_piped(
            &bad_flac.to_string_lossy(),
            sr,
            None,
        );
        assert!(
            matches!(ffmpeg_res, Err(AudioLoadingError::FfmpegError(_))),
            "expected FfmpegError on corrupt input, got {:?}",
            ffmpeg_res
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    fn write_test_f32_mono_wav(path: &Path, sample_rate: u32, samples: &[f32]) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let data_len = (samples.len() * 4) as u32;
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&32u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, &wav).unwrap();
    }

    #[test]
    fn fused_biquad_cascade_4_matches_sequential_hpf_peak_peak_lpf() {
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let filters = [
            BiquadCoeffs::highpass(16000.0, 110.0, q),
            BiquadCoeffs::peaking_eq(16000.0, 420.0, 3.5, 1.4),
            BiquadCoeffs::peaking_eq(16000.0, 3400.0, 3.0, 1.1),
            BiquadCoeffs::lowpass(16000.0, 6400.0, q),
        ];
        let mut rng = StdRng::seed_from_u64(0x4B10);
        let orig: Vec<f32> = (0..4096).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let mut seq = orig.clone();
        for f in &filters {
            f.apply_in_place(&mut seq);
        }
        let mut fused = orig;
        BiquadCoeffs::apply_cascade_4_in_place(&filters, &mut fused);
        let max_diff = seq
            .iter()
            .zip(fused.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "fused 4-stage biquad diff too large: {max_diff}");
    }

    #[test]
    fn discover_rir_files_prefers_recursive_train_subdir_and_preserves_flat_compat() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "a2m_rir_discovery_test_{}_{}",
            std::process::id(),
            nonce
        ));

        // 1. Flat directory compatibility (no train/ subdir)
        let flat_dir = root.join("flat");
        write_test_f32_mono_wav(&flat_dir.join("room_b.wav"), 16000, &[1.0, 0.2]);
        write_test_f32_mono_wav(&flat_dir.join("room_a.WAV"), 16000, &[1.0, 0.1]);
        std::fs::write(flat_dir.join("readme.txt"), b"ignore").unwrap();
        let flat_found = discover_rir_files(&Some(flat_dir.to_string_lossy().into_owned()));
        assert_eq!(flat_found.len(), 2);
        assert!(flat_found[0].ends_with("room_a.WAV"));
        assert!(flat_found[1].ends_with("room_b.wav"));

        // 2. Split directory (train/ exists): scans train/ recursively and strictly excludes val/test/root
        let split_dir = root.join("split");
        write_test_f32_mono_wav(&split_dir.join("train/small/r1.wav"), 16000, &[1.0, 0.2]);
        write_test_f32_mono_wav(&split_dir.join("train/r0.wav"), 16000, &[1.0, 0.1]);
        write_test_f32_mono_wav(&split_dir.join("val/val_leak.wav"), 16000, &[1.0, 0.3]);
        write_test_f32_mono_wav(&split_dir.join("test/test_leak.wav"), 16000, &[1.0, 0.4]);
        write_test_f32_mono_wav(&split_dir.join("stray_root.wav"), 16000, &[1.0, 0.5]);

        let split_found = discover_rir_files(&Some(split_dir.to_string_lossy().into_owned()));
        assert_eq!(split_found.len(), 2);
        for p in &split_found {
            let s = p.to_string_lossy();
            assert!(s.contains("/train/"), "non-train RIR leaked: {s}");
            assert!(!s.contains("val_leak") && !s.contains("test_leak") && !s.contains("stray_root"));
        }

        // 3. Cross-split symlinks (WAV symlink train/alias.wav -> ../val/val_leak.wav and
        //    symlinked train/ dir -> val/) must be strictly rejected.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                split_dir.join("val/val_leak.wav"),
                split_dir.join("train/alias_val.wav"),
            )
            .unwrap();
            let after_wav_symlink =
                discover_rir_files(&Some(split_dir.to_string_lossy().into_owned()));
            assert_eq!(
                after_wav_symlink.len(),
                2,
                "cross-split WAV symlink inside train/ must be rejected"
            );

            let symlink_train_root = root.join("symlink_train_root");
            write_test_f32_mono_wav(&symlink_train_root.join("val/heldout.wav"), 16000, &[1.0, 0.2]);
            std::os::unix::fs::symlink(
                symlink_train_root.join("val"),
                symlink_train_root.join("train"),
            )
            .unwrap();
            let bad_train =
                discover_rir_files(&Some(symlink_train_root.to_string_lossy().into_owned()));
            assert!(
                bad_train.is_empty(),
                "symlinked train/ directory pointing to val/ must be rejected"
            );
        }

        // 4. 48 kHz -> 16 kHz RIR loading anti-aliases 12 kHz ultrasonic tail & aligns direct peak to sample 0
        let sr_48 = 48_000u32;
        let len_48 = 24_000usize; // 0.5 s
        let mut rir_48 = vec![0.0f32; len_48];
        let peak_48 = 480usize;
        rir_48[peak_48] = 1.0;
        for i in (peak_48 + 48)..len_48 {
            let t = ((i - peak_48) as f64) / (sr_48 as f64);
            // 12 kHz ultrasonic sine (aliases to 4 kHz if naive stride-3 decimation is used!)
            rir_48[i] = (0.35 * (2.0 * PI * 12_000.0 * t).sin()) as f32;
        }
        let rir_48_path = root.join("rir_48k.wav");
        write_test_f32_mono_wav(&rir_48_path, sr_48, &rir_48);
        let rir_16 = read_wav_rir_mono(&rir_48_path, 16_000).expect("48k RIR should load");
        assert!(!rir_16.is_empty());
        // Direct peak strictly at sample 0
        let max_idx_16 = rir_16
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(max_idx_16, 0, "48->16 kHz RIR direct peak must align to sample 0");
        // Check tail RMS (after 20 ms): naive decimation leaves ~0.25 RMS (relative to tail),
        // whereas 4th-order Butterworth anti-aliasing at 7.2 kHz strongly attenuates 12 kHz!
        let tail_start = 320usize.min(rir_16.len());
        let tail_rms = (rir_16[tail_start..]
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            / ((rir_16.len() - tail_start).max(1) as f64))
            .sqrt();
        assert!(
            tail_rms < 0.004,
            "12 kHz ultrasonic component aliased into 16 kHz RIR tail: tail_rms={tail_rms:.5}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn phone_mic_preserves_impulse_onset_timing_mono_and_skips_generic_reverb_eq() {
        let sr = 16000u32;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let rir_root = std::env::temp_dir().join(format!(
            "a2m_phone_mic_rir_{}_{}",
            std::process::id(),
            nonce
        ));
        // Include a real RIR with leading silence AND negative direct peak to verify alignment & polarity fix.
        let mut rir = vec![0.0f32; 800];
        rir[120] = -1.0; // leading silence + inverted direct impulse
        rir[200] = 0.25;
        rir[340] = -0.15;
        write_test_f32_mono_wav(&rir_root.join("train/room1.wav"), sr, &rir);
        let rir_files = discover_rir_files(&Some(rir_root.to_string_lossy().into_owned()));
        assert_eq!(rir_files.len(), 1);

        let impulse_idx = 2000usize;
        for seed in 0u64..12 {
            let mut rng = StdRng::seed_from_u64(1000 + seed);
            let mut left = vec![0.0f32; 8000];
            let mut right = vec![0.0f32; 8000];
            left[impulse_idx] = 0.9;
            right[impulse_idx] = 0.7;
            let mut sample = (left, right);

            let use_real = if seed % 2 == 0 { &rir_files[..] } else { &[][..] };
            let applied = phone_mic_sample(&mut sample, 1.0, sr, use_real, &mut rng);
            assert!(applied);
            assert_eq!(sample.0, sample.1, "phone_mic output must be exact mono (L == R)");
            for &v in &sample.0 {
                assert!(v.is_finite(), "non-finite sample produced");
            }

            let peak_idx = sample
                .0
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().partial_cmp(&b.abs()).unwrap())
                .map(|(i, _)| i)
                .unwrap();
            let shift = (peak_idx as isize - impulse_idx as isize).abs();
            assert!(
                shift <= 2,
                "seed={seed}: impulse onset shifted by {shift} samples (peak_idx={peak_idx}, expected={impulse_idx})"
            );
        }

        // Verify phone_mic skips generic reverb_sample + eq_sample when it fires
        let mut s_only_phone = zero_settings(Some(777));
        s_only_phone.phone_mic_probability = 1.0;
        s_only_phone.rir_dir = Some(rir_root.to_string_lossy().into_owned());

        let mut s_with_reverb_eq = s_only_phone.clone();
        s_with_reverb_eq.reverb_probability = 1.0;
        s_with_reverb_eq.eq_probability = 1.0;

        let mut b1 = make_sine_batch(4, 8000, 50, sr, 440.0);
        let mut b2 = make_sine_batch(4, 8000, 50, sr, 440.0);
        let orig_events = b1.events.clone();
        transform_for_training(&mut b1, sr, &s_only_phone);
        transform_for_training(&mut b2, sr, &s_with_reverb_eq);
        assert_eq!(b1.samples, b2.samples, "generic reverb+EQ must be skipped when phone_mic fires");
        assert_eq!(b1.events, orig_events, "phone_mic must not alter target labels");

        // Determinism across Rayon thread counts
        let pool_1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let pool_4 = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let mut bt1 = make_sine_batch(8, 8000, 50, sr, 440.0);
        let mut bt4 = make_sine_batch(8, 8000, 50, sr, 440.0);
        pool_1.install(|| transform_for_training(&mut bt1, sr, &s_only_phone));
        pool_4.install(|| transform_for_training(&mut bt4, sr, &s_only_phone));
        assert_eq!(bt1.samples, bt4.samples);
        assert_finite_and_bounded(&bt4, 10.0);

        let _ = std::fs::remove_dir_all(&rir_root);
    }

    #[test]
    fn phone_mic_attenuates_low_bass_and_compresses_dynamic_range() {
        let sr = 16000u32;
        let n = 32000usize; // 2.0 s

        // 1. Low-bass (< 100 Hz) attenuation check using Goertzel / DFT magnitude ratio at 40 Hz vs 1000 Hz
        let tone_mag = |sig: &[f32], freq_hz: f64| -> f64 {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            // Measure steady-state second half to avoid initial filter transient
            let start = sig.len() / 2;
            for (k, &s) in sig[start..].iter().enumerate() {
                let ang = 2.0 * PI * freq_hz * (k as f64) / (sr as f64);
                re += (s as f64) * ang.cos();
                im -= (s as f64) * ang.sin();
            }
            (re * re + im * im).sqrt() / ((sig.len() - start) as f64)
        };

        let mut bass_ratios_db = Vec::new();
        for seed in 0u64..8 {
            let mut left = Vec::with_capacity(n);
            for i in 0..n {
                let t = (i as f64) / (sr as f64);
                // Equal-amplitude 40 Hz sub-bass + 1000 Hz mid-band tone
                let s = 0.25 * (2.0 * PI * 40.0 * t).sin() + 0.25 * (2.0 * PI * 1000.0 * t).sin();
                left.push(s as f32);
            }
            let right = left.clone();
            let mut sample = (left, right);
            let mut rng = StdRng::seed_from_u64(5000 + seed);
            assert!(phone_mic_sample(&mut sample, 1.0, sr, &[], &mut rng));
            let m40 = tone_mag(&sample.0, 40.0);
            let m1000 = tone_mag(&sample.0, 1000.0);
            let ratio_db = 20.0 * ((m40 + 1e-12) / (m1000 + 1e-12)).log10();
            bass_ratios_db.push(ratio_db);
        }
        let mean_bass_db: f64 = bass_ratios_db.iter().sum::<f64>() / (bass_ratios_db.len() as f64);
        assert!(
            mean_bass_db < -8.0,
            "expected strong <100 Hz HPF attenuation (mean 40Hz/1000Hz < -8 dB), got {:.2} dB ({:?})",
            mean_bass_db,
            bass_ratios_db
        );

        // 2. AGC dynamic-range compression: 85% quiet pp passage (0.03) + 15% loud ff burst (0.50).
        // After temporary -20 dBFS overall normalization, the ff burst sits around -12 dBFS,
        // exercising AGC thresholds across the full [-22, -13] dBFS range.
        let split = (n * 85) / 100;
        let mut left = vec![0.0f32; n];
        for i in 0..n {
            let t = (i as f64) / (sr as f64);
            let amp = if i < split { 0.03 } else { 0.50 };
            left[i] = (amp * (2.0 * PI * 880.0 * t).sin()) as f32;
        }
        let rms_slice = |s: &[f32]| -> f64 {
            (s.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (s.len() as f64)).sqrt()
        };
        let in_quiet = rms_slice(&left[2000..split - 2000]);
        let in_loud = rms_slice(&left[split + 800..n - 400]);
        let in_dr_db = 20.0 * (in_loud / in_quiet).log10();

        let mut compressed_deltas = Vec::new();
        for seed in 0u64..8 {
            let mut sample = (left.clone(), left.clone());
            let mut rng = StdRng::seed_from_u64(9000 + seed);
            assert!(phone_mic_sample(&mut sample, 1.0, sr, &[], &mut rng));
            let out_quiet = rms_slice(&sample.0[2000..split - 2000]);
            let out_loud = rms_slice(&sample.0[split + 800..n - 400]);
            let out_dr_db = 20.0 * (out_loud / out_quiet).log10();
            let delta = in_dr_db - out_dr_db;
            assert!(
                delta > 0.5,
                "seed={seed}: expected positive AGC dynamic-range compression, got {delta:.2} dB"
            );
            compressed_deltas.push(delta);
        }
        let mean_reduction_db: f64 =
            compressed_deltas.iter().sum::<f64>() / (compressed_deltas.len() as f64);
        assert!(
            mean_reduction_db > 3.0,
            "expected AGC to compress loud/quiet burst by > 3.0 dB on average, got {:.2} dB ({:?})",
            mean_reduction_db,
            compressed_deltas
        );

        // 3. Validation rejects out-of-range / non-finite phone_mic_probability and mono_fold_probability
        for bad_p in [-0.01f64, 1.01, f64::NAN, f64::INFINITY] {
            let res = DatasetTransfromSettings::try_new(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None,
                3.0, 3.0, 0.10, 0.35, 0.60, None, 0.0, 0.0, String::from("train"),
                bad_p,
                0.0,
                0.0, 0.0, None, None, String::from("train"),
            );
            assert!(res.is_err(), "expected error for phone_mic_probability={bad_p}");
            let res_mf = DatasetTransfromSettings::try_new(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None,
                3.0, 3.0, 0.10, 0.35, 0.60, None, 0.0, 0.0, String::from("train"),
                0.0,
                bad_p,
                0.0, 0.0, None, None, String::from("train"),
            );
            assert!(res_mf.is_err(), "expected error for mono_fold_probability={bad_p}");
            let res_ff = DatasetTransfromSettings::try_new(
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None,
                3.0, 3.0, 0.10, 0.35, 0.60, None, 0.0, 0.0, String::from("train"),
                0.0,
                0.0,
                bad_p, 0.0, None, None, String::from("train"),
            );
            assert!(res_ff.is_err(), "expected error for farfield_probability={bad_p}");
        }
        let res_sum = DatasetTransfromSettings::try_new(
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None, None,
            3.0, 3.0, 0.10, 0.35, 0.60, None, 0.0, 0.0, String::from("train"),
            0.0, 0.0, 0.6, 0.5, None, None, String::from("train"),
        );
        assert!(res_sum.is_err(), "expected error when farfield pos + neg > 1.0");
    }

    #[test]
    fn mono_fold_duplicates_mono_preserves_rms_and_skips_when_phone_mic_active() {
        let n = 4000;
        let left: Vec<f32> = (0..n).map(|i| 0.5 * (2.0 * PI * 440.0 * (i as f64) / 16000.0).sin() as f32).collect();
        let right: Vec<f32> = (0..n).map(|i| 0.3 * (2.0 * PI * 660.0 * (i as f64) / 16000.0).cos() as f32).collect();
        let orig_rms = stereo_rms(&left, &right);

        let mut sample = (left.clone(), right.clone());
        let mut rng = StdRng::seed_from_u64(42);
        mono_fold_sample(&mut sample, 1.0, true, &mut rng);
        assert_eq!(sample.0, sample.1, "mono_fold must duplicate L == R exactly");
        let new_rms = stereo_rms(&sample.0, &sample.1);
        assert!((new_rms - orig_rms).abs() < 1e-4, "expected RMS preservation: orig={orig_rms}, got={new_rms}");

        // Anti-phase stereo must NOT collapse labeled audio to silence (cancellation guard skips fold)
        let anti_right: Vec<f32> = left.iter().map(|v| -v).collect();
        let mut anti = (left.clone(), anti_right.clone());
        mono_fold_sample(&mut anti, 1.0, true, &mut rng);
        assert_eq!(anti.0, left, "anti-phase left channel must be preserved");
        assert_eq!(anti.1, anti_right, "anti-phase right channel must be preserved");

        // Skipped when stereo_eligible is false
        let mut ineligible = (left.clone(), right.clone());
        mono_fold_sample(&mut ineligible, 1.0, false, &mut rng);
        assert_eq!(ineligible.0, left);
        assert_eq!(ineligible.1, right);

        // Skipped when phone_mic fires (bit-exact parity with mono_fold_probability=0.0)
        let make_batch = || EventsAndAudio {
            samples: vec![(left.clone(), right.clone())],
            events: vec![vec![vec![0.0f32; PACKED_TARGET_DIM]; 10]],
            sample_names: vec![String::from("phone_mono_fold_test")],
        };
        let mut s_phone_only = zero_settings(Some(777));
        s_phone_only.phone_mic_probability = 1.0;
        let mut s_phone_and_fold = zero_settings(Some(777));
        s_phone_and_fold.phone_mic_probability = 1.0;
        s_phone_and_fold.mono_fold_probability = 1.0;

        let mut b1 = make_batch();
        let mut b2 = make_batch();
        transform_for_training(&mut b1, 16000, &s_phone_only);
        transform_for_training(&mut b2, 16000, &s_phone_and_fold);
        assert_eq!(b1.samples, b2.samples, "mono_fold must be skipped when phone_mic fires");
    }

    #[test]
    fn farfield_synthetic_roar_is_low_freq_dominant_and_profiles_are_exclusive() {
        let sr = 16000u32;
        let n = 16384usize;
        let mut rng = StdRng::seed_from_u64(1337);
        let (bed_l, bed_r) = generate_synthetic_farfield_ambient_bed(n, sr, &mut rng);
        assert_eq!(bed_l.len(), n);
        assert_eq!(bed_r.len(), n);
        assert!(bed_l != bed_r, "synthetic ambient bed should be gently stereo-decorrelated");

        // Verify >=80% of synthetic ambient roar power sits below 500 Hz via FFT
        let mut re = bed_l.clone();
        let mut im = vec![0.0f32; n];
        with_fft_plan_f32(n, |plan| fft_forward_f32(&mut re, &mut im, plan));
        let mut low_pow = 0.0f64;
        let mut total_pow = 0.0f64;
        for k in 1..=(n / 2) {
            let p = (re[k] as f64).powi(2) + (im[k] as f64).powi(2);
            let freq = (k as f64) * (sr as f64) / (n as f64);
            total_pow += p;
            if freq <= 500.0 {
                low_pow += p;
            }
        }
        let low_frac = low_pow / total_pow.max(1e-12);
        assert!(
            low_frac >= 0.80,
            "expected >=80% of synthetic far-field ambient power below 500 Hz, got {:.3}",
            low_frac
        );

        // Positive far-field sample preserves labels, applies hall reverb + roar, and scales to [-40, -6] dBFS
        let win_len = 80000usize;
        let piano_l: Vec<f32> = (0..win_len)
            .map(|i| 0.8 * (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let piano_r = piano_l.clone();
        let mut ev = vec![vec![0.0f32; PACKED_TARGET_DIM]; 250];
        ev[10][ONSET_OFFSET + 48] = 1.0;
        ev[10][FRAME_OFFSET + 48] = 1.0;
        ev[10][PEDAL_MASK_INDEX] = 1.0;

        let mut pos_batch = EventsAndAudio {
            samples: vec![(piano_l.clone(), piano_r.clone())],
            events: vec![ev.clone()],
            sample_names: vec![String::from("ff_pos")],
        };
        let mut pos_settings = zero_settings(Some(99));
        pos_settings.farfield_probability = 1.0;
        pos_settings.phone_mic_probability = 1.0; // must be bypassed by farfield!
        pos_settings.gain_probability = 1.0;
        pos_settings.gain_max_db = 12.0;
        transform_for_training(&mut pos_batch, sr, &pos_settings);
        assert_finite_and_bounded(&pos_batch, 12.0);
        assert_eq!(pos_batch.events[0], ev, "farfield positive must preserve exact MIDI targets");
        let pos_rms = stereo_rms(&pos_batch.samples[0].0, &pos_batch.samples[0].1);
        let pos_db = 20.0 * pos_rms.max(1e-9).log10();
        assert!(
            (-41.0..=-5.5).contains(&pos_db) || (pos_rms - 1.0).abs() < 1e-2,
            "expected farfield positive RMS in [-40, -6] dBFS (raw) or ~1.0 (prod-norm), got {:.2} dBFS (rms={:.4})",
            pos_db,
            pos_rms
        );

        // Negative far-field sample hard-zeros all note targets, sets pedal_mask=1, bypasses label smoothing
        let mut neg_batch = EventsAndAudio {
            samples: vec![(piano_l, piano_r)],
            events: vec![ev],
            sample_names: vec![String::from("ff_neg")],
        };
        let mut neg_settings = zero_settings(Some(100));
        neg_settings.farfield_negative_probability = 1.0;
        neg_settings.label_smoothing_alpha = 0.05;
        transform_for_training(&mut neg_batch, sr, &neg_settings);
        assert_finite_and_bounded(&neg_batch, 12.0);
        for frame in &neg_batch.events[0] {
            for (idx, &v) in frame.iter().enumerate() {
                if idx == PEDAL_MASK_INDEX {
                    assert_eq!(v, 1.0);
                } else {
                    assert_eq!(v, 0.0, "farfield negative must hard-zero target idx={idx}");
                }
            }
        }
        let neg_rms = stereo_rms(&neg_batch.samples[0].0, &neg_batch.samples[0].1);
        let neg_db = 20.0 * neg_rms.max(1e-9).log10();
        assert!(
            (-41.0..=-5.5).contains(&neg_db) || (neg_rms - 1.0).abs() < 1e-2,
            "expected farfield negative RMS in [-40, -6] dBFS (raw) or ~1.0 (prod-norm), got {:.2} dBFS (rms={:.4})",
            neg_db,
            neg_rms
        );

        // Stereo RIR alignment preserves earliest direct arrival + exact inter-channel delay (ITD)
        let rir_tmp = std::env::temp_dir().join(format!("test_stereo_rir_itd_{}.wav", std::process::id()));
        let sr_rir = 16000u32;
        let mut stereo_pcm = Vec::new();
        for i in 0..64usize {
            // Direct arrivals at R=10 (0.50), L=11 (0.55) followed by louder reflections at R=20 (0.95), L=21 (1.0)
            let l: f32 = if i == 11 { 0.55 } else if i == 21 { 1.0 } else { 0.0 };
            let r: f32 = if i == 10 { 0.50 } else if i == 20 { 0.95 } else { 0.0 };
            stereo_pcm.extend_from_slice(&l.to_le_bytes());
            stereo_pcm.extend_from_slice(&r.to_le_bytes());
        }
        let data_bytes = stereo_pcm.len() as u32;
        let mut wav = Vec::with_capacity(44 + stereo_pcm.len());
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&3u16.to_le_bytes()); // IEEE float32
        wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
        wav.extend_from_slice(&sr_rir.to_le_bytes());
        wav.extend_from_slice(&(sr_rir * 8).to_le_bytes());
        wav.extend_from_slice(&8u16.to_le_bytes());
        wav.extend_from_slice(&32u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        wav.extend_from_slice(&stereo_pcm);
        std::fs::write(&rir_tmp, &wav).unwrap();

        let (aligned_l, aligned_r) =
            read_wav_rir_stereo_with_max_secs(&rir_tmp, sr_rir, 4.0).expect("stereo RIR load failed");
        let _ = std::fs::remove_file(&rir_tmp);
        // R's direct arrival stays at sample 0, L's direct arrival stays at sample 1 (louder reflections don't erase them!)
        assert!(aligned_r[0] > 0.3, "earlier direct arrival on R must stay at sample 0, got {}", aligned_r[0]);
        assert!(aligned_l[0].abs() < 1e-6, "L must still be 0 at sample 0, got {}", aligned_l[0]);
        assert!(aligned_l[1] > 0.3, "later direct arrival on L must stay at sample 1, got {}", aligned_l[1]);
        assert!(aligned_r[10] > aligned_r[0], "louder reflection on R must remain at relative offset 10");
        assert!(aligned_l[11] > aligned_l[1], "louder reflection on L must remain at relative offset 11");
    }

    #[test]
    fn finger_release_targets_sustain_jitter_and_negatives() {
        let sr = 16_000u32;
        let n = 80_000usize;
        let num_frames = 250i32;
        // Key 39 (C4) held by finger 0.2s..0.6s, sustain pedal held 0.1s..2.0s
        let parsed_with_pedal = ParsedTrackEvents {
            notes: vec![NoteEvent {
                onset_sec: 0.2,
                offset_sec: 0.6,
                key: 39,
                velocity: 0.75,
            }],
            pedals: vec![crate::common::PedalEvent {
                onset_sec: 0.1,
                offset_sec: 2.0,
                value: 1.0,
            }],
            has_pedal: true,
        };
        let parsed_no_pedal = ParsedTrackEvents {
            notes: vec![NoteEvent {
                onset_sec: 1.0,
                offset_sec: 1.5,
                key: 43,
                velocity: 0.6,
            }],
            pedals: vec![],
            has_pedal: false,
        };
        let audio = vec![
            (vec![0.1f32; n], vec![0.1f32; n]),
            (vec![0.1f32; n], vec![0.1f32; n]),
        ];
        let names = vec![String::from("with_ped"), String::from("no_ped")];
        let mut batch = build_windowed_events_and_audio(
            &names,
            &audio,
            &[parsed_with_pedal, parsed_no_pedal],
            sr,
            5.0,
            num_frames,
            true,
            true,
        );
        assert_eq!(batch.events.len(), 2);
        assert_eq!(batch.events[0][0].len(), PACKED_TARGET_WITH_KEY_RELEASE_DIM);
        assert_eq!(batch.events[1][0].len(), PACKED_TARGET_WITH_KEY_RELEASE_DIM);

        // Clip 0 (with pedal): frame 50 (1.0s) is active in sustain-extended `frame`,
        // but 0 in raw `key_frame` (finger released at 0.6s = frame 30).
        assert_eq!(batch.events[0][20][FRAME_OFFSET + 39], 1.0);
        assert_eq!(batch.events[0][20][KEY_FRAME_OFFSET + 39], 1.0);
        assert_eq!(batch.events[0][50][FRAME_OFFSET + 39], 1.0);
        assert_eq!(batch.events[0][50][KEY_FRAME_OFFSET + 39], 0.0);
        // Raw key_offset peaks at frame 30 (0.6s), sustain-extended offset peaks at frame 100 (2.0s)
        assert!(batch.events[0][30][KEY_OFFSET_OFFSET + 39] > 0.9);
        assert_eq!(batch.events[0][30][OFFSET_OFFSET + 39], 0.0);
        assert!(batch.events[0][100][OFFSET_OFFSET + 39] > 0.9);
        assert_eq!(batch.events[0][100][KEY_OFFSET_OFFSET + 39], 0.0);

        // Clip 1 (no pedal): raw key_frame == frame and key_offset == offset everywhere
        for f in 0..250 {
            assert_eq!(
                batch.events[1][f][KEY_OFFSET_OFFSET..KEY_FRAME_OFFSET],
                batch.events[1][f][OFFSET_OFFSET..FRAME_OFFSET]
            );
            assert_eq!(
                batch.events[1][f][KEY_FRAME_OFFSET..PACKED_TARGET_WITH_KEY_RELEASE_DIM],
                batch.events[1][f][FRAME_OFFSET..VELOCITY_OFFSET]
            );
        }

        // Tuning jitter preserves 620-col finger-release targets
        let mut tj_batch = EventsAndAudio {
            samples: batch.samples.clone(),
            events: batch.events.clone(),
            sample_names: batch.sample_names.clone(),
        };
        let mut tj_settings = zero_settings(Some(77));
        tj_settings.tuning_jitter_probability = 1.0;
        transform_for_training(&mut tj_batch, sr, &tj_settings);
        assert_eq!(tj_batch.events[0][0].len(), PACKED_TARGET_WITH_KEY_RELEASE_DIM);
        assert!(tj_batch.events[0].iter().any(|r| r[KEY_FRAME_OFFSET + 39] > 0.5));
        assert!(tj_batch.events[1].iter().any(|r| r[KEY_FRAME_OFFSET + 43] > 0.5));

        // Pure far-field negative hard-zeros key_frame & key_offset too
        let mut neg_settings = zero_settings(Some(99));
        neg_settings.farfield_negative_probability = 1.0;
        transform_for_training(&mut batch, sr, &neg_settings);
        for item in &batch.events {
            for frame in item {
                for col in KEY_OFFSET_OFFSET..PACKED_TARGET_WITH_KEY_RELEASE_DIM {
                    assert_eq!(frame[col], 0.0);
                }
            }
        }
    }

    #[test]
    #[cfg(unix)]
    fn resolve_farfield_rir_dir_rejects_symlink_to_heldout_split() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "a2m_ff_rir_symlink_test_{}_{}",
            std::process::id(),
            nonce
        ));
        let ff_dir = root.join("farfield");
        let val_dir = root.join("val");
        std::fs::create_dir_all(&ff_dir).unwrap();
        std::fs::create_dir_all(&val_dir).unwrap();
        write_test_f32_mono_wav(&val_dir.join("leak.wav"), 16_000, &[1.0, 0.2]);
        std::os::unix::fs::symlink(&val_dir, ff_dir.join("rirs_stereo")).unwrap();

        let resolved = resolve_farfield_rir_dir(
            &None,
            &Some(ff_dir.to_string_lossy().into_owned()),
        );
        assert!(resolved.is_none(), "symlinked rirs_stereo -> val/ must be rejected");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rir_caches_are_bit_exact_and_invalidate_on_nested_changes() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "a2m_rir_cache_parity_test_{}_{}",
            std::process::id(),
            nonce
        ));
        let train_dir = root.join("train");
        let sub_dir = train_dir.join("room_sub");
        let stereo_dir = root.join("stereo_rirs/train");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::create_dir_all(&stereo_dir).unwrap();

        let sr = 16_000u32;
        // One positive-impulse RIR and one negative-impulse RIR (exercises phone_mic polarity flip!)
        let mut rir_pos = vec![0.0f32; 2048];
        rir_pos[12] = 1.0;
        rir_pos[60] = 0.35;
        rir_pos[200] = -0.18;
        let mut rir_neg = vec![0.0f32; 2048];
        rir_neg[16] = -1.0;
        rir_neg[80] = 0.42;
        rir_neg[250] = -0.22;
        write_test_f32_mono_wav(&train_dir.join("pos.wav"), sr, &rir_pos);
        write_test_f32_mono_wav(&sub_dir.join("neg.wav"), sr, &rir_neg);

        // Asymmetric stereo hall RIR (L != R)
        let mut rir_l = vec![0.0f32; 2048];
        let mut rir_r = vec![0.0f32; 2048];
        rir_l[10] = 0.9;
        rir_l[95] = 0.28;
        rir_r[14] = -0.85;
        rir_r[120] = 0.33;
        {
            let path = stereo_dir.join("hall.wav");
            let data_bytes = (rir_l.len() * 2 * 4) as u32;
            let mut wav = Vec::with_capacity(44 + data_bytes as usize);
            wav.extend_from_slice(b"RIFF");
            wav.extend_from_slice(&(36u32 + data_bytes).to_le_bytes());
            wav.extend_from_slice(b"WAVE");
            wav.extend_from_slice(b"fmt ");
            wav.extend_from_slice(&16u32.to_le_bytes());
            wav.extend_from_slice(&3u16.to_le_bytes()); // IEEE float32
            wav.extend_from_slice(&2u16.to_le_bytes()); // stereo
            wav.extend_from_slice(&sr.to_le_bytes());
            wav.extend_from_slice(&(sr * 8).to_le_bytes());
            wav.extend_from_slice(&8u16.to_le_bytes());
            wav.extend_from_slice(&32u16.to_le_bytes());
            wav.extend_from_slice(b"data");
            wav.extend_from_slice(&data_bytes.to_le_bytes());
            for (&l, &r) in rir_l.iter().zip(rir_r.iter()) {
                wav.extend_from_slice(&l.to_le_bytes());
                wav.extend_from_slice(&r.to_le_bytes());
            }
            std::fs::write(&path, &wav).unwrap();
        }

        let rir_opt = Some(root.to_string_lossy().into_owned());
        let stereo_opt = Some(root.join("stereo_rirs").to_string_lossy().into_owned());

        // Base deterministic audio
        let n = 4096usize;
        let base_l: Vec<f32> = (0..n).map(|i| 0.25 * (i as f32 * 0.031).sin()).collect();
        let base_r: Vec<f32> = (0..n).map(|i| 0.22 * (i as f32 * 0.047).cos()).collect();

        let run_all = |wf_cache: bool, spec_cache: bool| -> Vec<(Vec<u32>, Vec<u32>)> {
            set_rir_cache_mode_internal(wf_cache, spec_cache);
            let mono_files = discover_rir_files(&rir_opt);
            let stereo_files = discover_rir_files(&stereo_opt);
            assert_eq!(mono_files.len(), 2);
            assert_eq!(stereo_files.len(), 1);
            let mut outputs = Vec::new();
            for seed in 0..6u64 {
                // 1. Reverb
                let mut s1 = (base_l.clone(), base_r.clone());
                let mut rng1 = StdRng::seed_from_u64(100 + seed);
                reverb_sample(&mut s1, 1.0, sr, &mono_files, 0.25, 0.65, 1.5, &mut rng1);
                outputs.push((
                    s1.0.iter().map(|v| v.to_bits()).collect(),
                    s1.1.iter().map(|v| v.to_bits()).collect(),
                ));
                // 2. Phone mic (with positive & negative polarity RIRs)
                let mut s2 = (base_l.clone(), base_r.clone());
                let mut rng2 = StdRng::seed_from_u64(200 + seed);
                phone_mic_sample(&mut s2, 1.0, sr, &mono_files, &mut rng2);
                outputs.push((
                    s2.0.iter().map(|v| v.to_bits()).collect(),
                    s2.1.iter().map(|v| v.to_bits()).collect(),
                ));
                // 3. Far-field positive (true stereo hall RIR)
                let mut s3 = (base_l.clone(), base_r.clone());
                let mut rng3 = StdRng::seed_from_u64(300 + seed);
                farfield_positive_sample(&mut s3, sr, &stereo_files, None, &mut rng3).unwrap();
                outputs.push((
                    s3.0.iter().map(|v| v.to_bits()).collect(),
                    s3.1.iter().map(|v| v.to_bits()).collect(),
                ));
            }
            outputs
        };

        clear_rir_caches_internal();
        let uncached = run_all(false, false);
        clear_rir_caches_internal();
        let decoded_cold = run_all(true, false);
        let decoded_warm = run_all(true, false);
        clear_rir_caches_internal();
        let spectra_cold = run_all(true, true);
        let spectra_warm = run_all(true, true);

        assert_eq!(uncached, decoded_cold, "decoded cache (cold) must match uncached bit-for-bit");
        assert_eq!(uncached, decoded_warm, "decoded cache (warm) must match uncached bit-for-bit");
        assert_eq!(uncached, spectra_cold, "spectrum cache (cold) must match uncached bit-for-bit");
        assert_eq!(uncached, spectra_warm, "spectrum cache (warm) must match uncached bit-for-bit");

        // Discovery cache invalidation when a new WAV is added inside a nested subdir
        set_rir_cache_mode_internal(true, true);
        let before = discover_rir_files(&rir_opt);
        assert_eq!(before.len(), 2);
        write_test_f32_mono_wav(&sub_dir.join("added_nested.wav"), sr, &rir_pos);
        let after = discover_rir_files(&rir_opt);
        assert_eq!(after.len(), 3, "discovery cache must invalidate when a nested subdir file is added");

        // Restore defaults and clean up
        #[cfg(unix)]
        {
            // Verify symlink swap BEFORE decode and DURING/AFTER read is strictly rejected
            // in BOTH cached and uncached modes for BOTH mono and stereo RIR readers!
            let val_dir = root.join("val");
            std::fs::create_dir_all(&val_dir).unwrap();
            let val_wav = val_dir.join("heldout_leak.wav");
            write_test_f32_mono_wav(&val_wav, sr, &rir_pos);
            let swapped = sub_dir.join("added_nested.wav");
            std::fs::remove_file(&swapped).unwrap();
            std::os::unix::fs::symlink(&val_wav, &swapped).unwrap();
            let canonical_train = std::fs::canonicalize(&train_dir).unwrap();
            assert!(
                read_wav_rir_mono_cached(&swapped, sr, 2.0, Some(&canonical_train)).is_none(),
                "symlinked file escaping train/ root must be rejected at pre-decode check"
            );

            // Post-read swap regression: file is valid before open & during read, then swapped
            // to an out-of-root symlink right before post-read validation!
            for cache_enabled in [true, false] {
                clear_rir_caches_internal();
                set_rir_cache_mode_internal(cache_enabled, cache_enabled);

                let mono_victim = sub_dir.join(format!("race_mono_{cache_enabled}.wav"));
                write_test_f32_mono_wav(&mono_victim, sr, &rir_pos);
                let mono_victim_canon = std::fs::canonicalize(&mono_victim).unwrap();
                let mono_victim_hook = mono_victim.clone();
                let val_wav_hook = val_wav.clone();
                let res_mono = read_wav_rir_mono_cached_with_hook(
                    &mono_victim,
                    sr,
                    2.0,
                    Some(&canonical_train),
                    || {
                        std::fs::remove_file(&mono_victim_hook).unwrap();
                        std::os::unix::fs::symlink(&val_wav_hook, &mono_victim_hook).unwrap();
                    },
                );
                assert!(
                    res_mono.is_none(),
                    "mono reader must reject decoded samples on post-read validation failure (cache={cache_enabled})"
                );
                assert!(
                    !rir_waveform_cache()
                        .lock()
                        .unwrap()
                        .contains_any(|k| k.canonical_path == mono_victim_canon),
                    "mono post-read rejection must not cache the rejected victim path"
                );

                let stereo_victim = sub_dir.join(format!("race_stereo_{cache_enabled}.wav"));
                write_test_f32_mono_wav(&stereo_victim, sr, &rir_pos);
                let stereo_victim_canon = std::fs::canonicalize(&stereo_victim).unwrap();
                let stereo_victim_hook = stereo_victim.clone();
                let val_wav_hook2 = val_wav.clone();
                let res_stereo = read_wav_rir_stereo_cached_with_hook(
                    &stereo_victim,
                    sr,
                    2.0,
                    Some(&canonical_train),
                    || {
                        std::fs::remove_file(&stereo_victim_hook).unwrap();
                        std::os::unix::fs::symlink(&val_wav_hook2, &stereo_victim_hook).unwrap();
                    },
                );
                assert!(
                    res_stereo.is_none(),
                    "stereo reader must reject decoded samples on post-read validation failure (cache={cache_enabled})"
                );
                assert!(
                    !rir_waveform_cache()
                        .lock()
                        .unwrap()
                        .contains_any(|k| k.canonical_path == stereo_victim_canon),
                    "stereo post-read rejection must not cache the rejected victim path"
                );
            }
        }

        set_rir_cache_mode_internal(true, true);
        clear_rir_caches_internal();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn sample_farfield_snr_db_uniform_bounds_and_determinism() {
        assert_eq!(FARFIELD_SNR_MIN_DB, -4.0);
        assert_eq!(FARFIELD_SNR_MAX_DB, 10.0);

        const N_DRAWS: usize = 10_000;
        let seed = 20260417u64;
        let mut rng1 = StdRng::seed_from_u64(seed);
        let mut rng2 = StdRng::seed_from_u64(seed);

        let mut le_zero_count = 0usize;
        let mut total_sum = 0.0f64;
        let mut min_val = f64::INFINITY;
        let mut max_val = f64::NEG_INFINITY;

        for i in 0..N_DRAWS {
            let v1 = sample_farfield_snr_db(&mut rng1);
            let v2 = sample_farfield_snr_db(&mut rng2);
            assert_eq!(
                v1.to_bits(),
                v2.to_bits(),
                "sample_farfield_snr_db must be bit-for-bit deterministic at draw {i}"
            );
            assert!(v1.is_finite(), "SNR draw must be finite, got {v1}");
            assert!(
                (-4.0f64..=10.0f64).contains(&v1),
                "SNR draw {v1} outside exact bounds [-4.0, 10.0]"
            );
            min_val = min_val.min(v1);
            max_val = max_val.max(v1);
            total_sum += v1;
            if v1 <= 0.0f64 {
                le_zero_count += 1;
            }
        }

        let le_zero_frac = (le_zero_count as f64) / (N_DRAWS as f64);
        let mean_val = total_sum / (N_DRAWS as f64);
        assert!(min_val < -3.9, "expected draws near -4.0 dB, got min={min_val}");
        assert!(max_val > 9.9, "expected draws near +10.0 dB, got max={max_val}");
        // Uniform[-4, 10]: P(X <= 0) = 4/14 = 0.2857, E[X] = +3.0 dB
        assert!(
            (0.265..=0.305).contains(&le_zero_frac),
            "expected <= 0 dB fraction near 4/14 (0.2857), got {le_zero_frac:.4}"
        );
        assert!(
            (2.85..=3.15).contains(&mean_val),
            "expected uniform mean near +3.0 dB, got {mean_val:.4}"
        );
    }

    #[test]
    fn farfield_positive_sample_produces_finite_deterministic_outputs_across_regimes() {
        let sr = 16_000u32;
        let n = 16_000usize;
        let base_l: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let base_r: Vec<f32> = (0..n)
            .map(|i| 0.45 * (2.0 * PI * 554.37 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();

        let mut prod_norm_count = 0usize;
        let mut raw_count = 0usize;
        for seed in 0..40u64 {
            let mut s1 = (base_l.clone(), base_r.clone());
            let mut s2 = (base_l.clone(), base_r.clone());
            let mut rng1 = StdRng::seed_from_u64(7000 + seed);
            let mut rng2 = StdRng::seed_from_u64(7000 + seed);
            farfield_positive_sample(&mut s1, sr, &[], None, &mut rng1).unwrap();
            farfield_positive_sample(&mut s2, sr, &[], None, &mut rng2).unwrap();

            assert_eq!(s1.0.len(), n);
            assert_eq!(s1.1.len(), n);
            for i in 0..n {
                assert!(s1.0[i].is_finite(), "non-finite L sample at seed={seed}, idx={i}");
                assert!(s1.1[i].is_finite(), "non-finite R sample at seed={seed}, idx={i}");
                assert_eq!(
                    s1.0[i].to_bits(),
                    s2.0[i].to_bits(),
                    "farfield_positive_sample L must be deterministic at seed={seed}, idx={i}"
                );
                assert_eq!(
                    s1.1[i].to_bits(),
                    s2.1[i].to_bits(),
                    "farfield_positive_sample R must be deterministic at seed={seed}, idx={i}"
                );
            }
            let rms = stereo_rms(&s1.0, &s1.1);
            let rms_db = 20.0 * rms.max(1e-12).log10();
            let peak = stereo_peak(&s1.0, &s1.1);
            assert!(peak.is_finite(), "non-finite peak at seed={seed}");
            if (rms - 1.0).abs() < 1e-3 {
                prod_norm_count += 1;
            } else {
                raw_count += 1;
                assert!(
                    (-40.5..=-5.9).contains(&rms_db),
                    "expected raw farfield positive RMS in [-40, -6] dBFS, got {rms_db:.2} dBFS at seed={seed}"
                );
                assert!(
                    peak <= FARFIELD_RAW_MAX_PEAK + 1e-3,
                    "raw farfield positive peak {peak} exceeded {} at seed={seed}",
                    FARFIELD_RAW_MAX_PEAK
                );
            }
        }
        assert!(prod_norm_count >= 10, "expected ~50% prod-norm positives, got {prod_norm_count}/40");
        assert!(raw_count >= 10, "expected ~50% raw positives, got {raw_count}/40");

        // Silent piano window fallback must also stay finite across both bed-free & noisy sub-tiers
        for seed in 0..16u64 {
            let mut silent = (vec![0.0f32; n], vec![0.0f32; n]);
            let mut rng_s = StdRng::seed_from_u64(9999 + seed);
            farfield_positive_sample(&mut silent, sr, &[], None, &mut rng_s).unwrap();
            assert!(silent.0.iter().all(|v| v.is_finite()));
            assert!(silent.1.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn sample_farfield_positive_params_bed_free_and_wet_distribution() {
        const N_DRAWS: usize = 20_000;
        let mut rng1 = StdRng::seed_from_u64(20261211);
        let mut rng2 = StdRng::seed_from_u64(20261211);

        let mut bed_free_count = 0usize;
        let mut bed_free_full_wet_count = 0usize;
        let mut bed_free_partial_wet_count = 0usize;
        let mut noisy_count = 0usize;
        let mut noisy_wet_min = f32::INFINITY;
        let mut noisy_wet_max = f32::NEG_INFINITY;
        let mut bf_partial_min = f32::INFINITY;
        let mut bf_partial_max = f32::NEG_INFINITY;

        for _ in 0..N_DRAWS {
            let p1 = sample_farfield_positive_params(&mut rng1);
            let p2 = sample_farfield_positive_params(&mut rng2);
            assert_eq!(p1, p2, "sample_farfield_positive_params must be deterministic");
            if p1.bed_free {
                bed_free_count += 1;
                assert!(
                    (0.85f32..=1.0f32).contains(&p1.wet),
                    "bed-free wet out of [0.85, 1.0]: {}",
                    p1.wet
                );
                if p1.wet == 1.0f32 {
                    bed_free_full_wet_count += 1;
                } else {
                    bed_free_partial_wet_count += 1;
                    bf_partial_min = bf_partial_min.min(p1.wet);
                    bf_partial_max = bf_partial_max.max(p1.wet);
                }
            } else {
                noisy_count += 1;
                assert!(
                    (0.55f32..=0.90f32).contains(&p1.wet),
                    "noisy wet out of [0.55, 0.90]: {}",
                    p1.wet
                );
                noisy_wet_min = noisy_wet_min.min(p1.wet);
                noisy_wet_max = noisy_wet_max.max(p1.wet);
            }
        }

        let bf_frac = (bed_free_count as f64) / (N_DRAWS as f64);
        let bf_full_frac = (bed_free_full_wet_count as f64) / (N_DRAWS as f64);
        let bf_part_frac = (bed_free_partial_wet_count as f64) / (N_DRAWS as f64);
        let noisy_frac = (noisy_count as f64) / (N_DRAWS as f64);

        assert!((0.235..=0.265).contains(&bf_frac), "expected ~25% bed-free, got {bf_frac:.4}");
        assert!((0.110..=0.140).contains(&bf_full_frac), "expected ~12.5% bed-free wet=1.0, got {bf_full_frac:.4}");
        assert!((0.110..=0.140).contains(&bf_part_frac), "expected ~12.5% bed-free U(0.85,1.0), got {bf_part_frac:.4}");
        assert!((0.735..=0.765).contains(&noisy_frac), "expected ~75% noisy, got {noisy_frac:.4}");
        assert!(bf_partial_min < 0.855 && bf_partial_max > 0.995);
        assert!(noisy_wet_min < 0.555 && noisy_wet_max > 0.895);
    }

    #[test]
    fn farfield_symmetric_level_stage_prod_norm_and_no_dead_zone() {
        let sr = 16_000u32;
        let n = 4_096usize;
        // High-crest piano-like impulse burst (crest factor > 8.0) so prod-norm verifies NO 1.5 peak cap!
        let mut spiky_l = vec![0.02f32; n];
        let mut spiky_r = vec![0.02f32; n];
        for i in 0..n {
            let t = (i as f64) / (sr as f64);
            let env = (-((i % 1024) as f64) / 28.0).exp() as f32;
            spiky_l[i] = env * (2.0 * PI * 440.0 * t).sin() as f32;
            spiky_r[i] = env * (2.0 * PI * 554.37 * t).sin() as f32;
        }
        // Very quiet input (peak = 0.005 < 0.05) to confirm pre-norm scaling still triggers prod-norm!
        let quiet_l: Vec<f32> = spiky_l.iter().map(|&v| v * 0.005).collect();
        let quiet_r: Vec<f32> = spiky_r.iter().map(|&v| v * 0.005).collect();

        let mut rng = StdRng::seed_from_u64(5150);
        let mut prod_count = 0usize;
        let mut raw_count = 0usize;
        let mut prod_max_peak = 0.0f32;
        const TRIALS: usize = 400;
        for _ in 0..TRIALS {
            let mut l = quiet_l.clone();
            let mut r = quiet_r.clone();
            apply_farfield_level_stage(&mut l, &mut r, &mut rng);
            let rms = stereo_rms(&l, &r);
            let db = 20.0 * rms.max(1e-12).log10();
            let pk = stereo_peak(&l, &r);
            assert!(
                !(-5.5..=-0.1).contains(&db),
                "unexpected dead-zone RMS {db:.2} dBFS (rms={rms:.4})"
            );
            if (rms - 1.0).abs() < 1e-3 {
                prod_count += 1;
                prod_max_peak = prod_max_peak.max(pk);
            } else {
                raw_count += 1;
                assert!(
                    (-40.2..=-5.8).contains(&db),
                    "raw level outside [-40, -6] dBFS: {db:.2} dBFS"
                );
                assert!(pk <= FARFIELD_RAW_MAX_PEAK + 1e-3);
            }
        }
        let prod_frac = (prod_count as f64) / (TRIALS as f64);
        assert!(
            (0.43..=0.57).contains(&prod_frac),
            "expected ~50% prod-norm trigger rate even from quiet inputs, got {prod_frac:.3} ({prod_count}/{TRIALS})"
        );
        assert!(
            prod_max_peak > 3.0,
            "prod-norm must NOT cap high-crest piano peaks at 1.5, observed max peak={prod_max_peak:.3}"
        );
        assert_eq!(prod_count + raw_count, TRIALS);

        // Exact symmetry between farfield_positive_sample and farfield_negative_sample over 120 seeds each
        let mut pos_prod = 0usize;
        let mut neg_prod = 0usize;
        let dummy_ev = vec![vec![0.0f32; PACKED_TARGET_DIM]; 8];
        for seed in 0..120u64 {
            let mut ps = (spiky_l.clone(), spiky_r.clone());
            let mut prng = StdRng::seed_from_u64(10_000 + seed);
            farfield_positive_sample(&mut ps, sr, &[], None, &mut prng).unwrap();
            let prms = stereo_rms(&ps.0, &ps.1);
            let pdb = 20.0 * prms.max(1e-12).log10();
            assert!(
                !(-5.5..=-0.1).contains(&pdb),
                "positive landed in dead zone: {pdb:.2} dBFS at seed={seed}"
            );
            if (prms - 1.0).abs() < 1e-3 {
                pos_prod += 1;
            } else {
                assert!((-40.5..=-5.8).contains(&pdb), "pos raw out of range: {pdb:.2}");
            }

            let mut ns = (spiky_l.clone(), spiky_r.clone());
            let mut nev = dummy_ev.clone();
            let mut nrng = StdRng::seed_from_u64(20_000 + seed);
            farfield_negative_sample(&mut ns, &mut nev, sr, None, &mut nrng).unwrap();
            let nrms = stereo_rms(&ns.0, &ns.1);
            let ndb = 20.0 * nrms.max(1e-12).log10();
            assert!(
                !(-5.5..=-0.1).contains(&ndb),
                "negative landed in dead zone: {ndb:.2} dBFS at seed={seed}"
            );
            if (nrms - 1.0).abs() < 1e-3 {
                neg_prod += 1;
            } else {
                assert!((-40.5..=-5.8).contains(&ndb), "neg raw out of range: {ndb:.2}");
            }
        }
        assert!((42..=78).contains(&pos_prod), "expected ~60/120 prod-norm positives, got {pos_prod}");
        assert!((42..=78).contains(&neg_prod), "expected ~60/120 prod-norm negatives, got {neg_prod}");

        // Constant-magnitude square wave (minimum possible crest factor = 1.0): every prod-norm
        // draw (even at the -25.5 dBFS lower endpoint) must clear the 0.05 peak gate and hit RMS=1.0!
        let sq_l: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 0.002 } else { -0.002 }).collect();
        let sq_r: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { -0.002 } else { 0.002 }).collect();
        let mut sq_rng = StdRng::seed_from_u64(8080);
        let mut sq_prod = 0usize;
        let mut sq_raw = 0usize;
        for _ in 0..200 {
            let mut l = sq_l.clone();
            let mut r = sq_r.clone();
            apply_farfield_level_stage(&mut l, &mut r, &mut sq_rng);
            let rms = stereo_rms(&l, &r);
            let db = 20.0 * rms.max(1e-12).log10();
            if (rms - 1.0).abs() < 1e-3 {
                sq_prod += 1;
            } else {
                sq_raw += 1;
                assert!(
                    (-40.2..=-5.8).contains(&db),
                    "crest-factor-1 waveform missed prod-norm gate or exceeded raw range: {db:.2} dBFS"
                );
            }
        }
        assert!(
            (80..=120).contains(&sq_prod),
            "expected ~50% prod-norm on crest-factor-1 square wave, got {sq_prod}/200"
        );
        assert_eq!(sq_prod + sq_raw, 200);
        assert!(
            10.0f64.powf(FARFIELD_PROD_PRE_MIN_DB / 20.0) > (FARFIELD_PROD_NORM_PEAK_GATE as f64),
            "FARFIELD_PROD_PRE_MIN_DB must stay strictly above 20*log10(0.05)"
        );

        // Sub-1e-8 RMS nonzero square wave (±1e-9): f64 gain path must scale cleanly in BOTH modes
        let tiny_l: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { 1e-9 } else { -1e-9 }).collect();
        let tiny_r: Vec<f32> = (0..n).map(|i| if i % 2 == 0 { -1e-9 } else { 1e-9 }).collect();
        let mut tiny_rng = StdRng::seed_from_u64(8181);
        let mut tiny_prod = 0usize;
        let mut tiny_raw = 0usize;
        for _ in 0..100 {
            let mut l = tiny_l.clone();
            let mut r = tiny_r.clone();
            apply_farfield_level_stage(&mut l, &mut r, &mut tiny_rng);
            let rms = stereo_rms(&l, &r);
            let db = 20.0 * rms.max(1e-12).log10();
            if (rms - 1.0).abs() < 1e-3 {
                tiny_prod += 1;
            } else {
                tiny_raw += 1;
                assert!(
                    (-40.2..=-5.8).contains(&db),
                    "sub-1e-8 nonzero waveform bypassed raw/prod scaling: {db:.2} dBFS"
                );
            }
        }
        assert!(
            (32..=68).contains(&tiny_prod),
            "expected ~50% prod-norm on ±1e-9 square wave, got {tiny_prod}/100"
        );
        assert_eq!(tiny_prod + tiny_raw, 100);

        // Pure silence stays exact 0.0 under BOTH prod-norm and raw branches
        let mut sil_rng = StdRng::seed_from_u64(9090);
        for _ in 0..20 {
            let mut sil_l = vec![0.0f32; n];
            let mut sil_r = vec![0.0f32; n];
            apply_farfield_level_stage(&mut sil_l, &mut sil_r, &mut sil_rng);
            assert!(sil_l.iter().all(|&v| v == 0.0));
            assert!(sil_r.iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn farfield_bed_free_subtier_skips_ambient_bed_on_waveform() {
        // Use a pure 4000 Hz ambient bed + pure 220 Hz piano tone, with identity RIR:
        // bed-free positives must have ZERO energy at 4000 Hz (~25%), noisy positives have high 4000 Hz energy (~75%).
        let sr = 16_000u32;
        let n = 8_192usize;
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "a2m_ff_bed_free_test_{}_{}",
            std::process::id(),
            nonce
        ));
        let amb_wav = root.join("train/tone4k.wav");
        std::fs::create_dir_all(amb_wav.parent().unwrap()).unwrap();
        let tone4k: Vec<f32> = (0..(sr as usize * 2))
            .map(|i| 0.5 * (2.0 * PI * 4000.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        write_test_f32_mono_wav(&amb_wav, sr, &tone4k);
        let manifest = r#"{"version":1,"entries":[{"path":"train/tone4k.wav","category":"ambient","split":"train","mode":"continuous"}]}"#;
        std::fs::write(root.join("manifest.json"), manifest).unwrap();
        let bank = DistractorBank::load_cached(&root.to_string_lossy(), "train", sr).unwrap();

        let piano_220: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 220.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        // Bin for 4000 Hz in 8192-point FFT at 16 kHz is k = 2048
        let mut bed_free_observed = 0usize;
        let mut noisy_observed = 0usize;
        const TRIALS: usize = 80;
        for seed in 0..TRIALS as u64 {
            let mut s = (piano_220.clone(), piano_220.clone());
            let mut rng = StdRng::seed_from_u64(30_000 + seed);
            farfield_positive_sample(&mut s, sr, &[], Some(&bank), &mut rng).unwrap();
            let mut re = s.0.clone();
            let mut im = vec![0.0f32; n];
            with_fft_plan_f32(n, |plan| fft_forward_f32(&mut re, &mut im, plan));
            let p_4k = (re[2048] as f64).powi(2) + (im[2048] as f64).powi(2);
            let p_total: f64 = (1..=(n / 2))
                .map(|k| (re[k] as f64).powi(2) + (im[k] as f64).powi(2))
                .sum();
            let frac_4k = p_4k / p_total.max(1e-12);
            if frac_4k < 1e-4 {
                bed_free_observed += 1;
            } else {
                noisy_observed += 1;
            }
        }
        let _ = std::fs::remove_dir_all(&root);

        assert!(
            (10..=32).contains(&bed_free_observed),
            "expected ~25% (20/80) bed-free positives with zero 4kHz bed energy, got {bed_free_observed}/{TRIALS}"
        );
        assert_eq!(bed_free_observed + noisy_observed, TRIALS);
    }

    #[test]
    fn farfield_positive_mask_gates_positives_allows_negatives_and_keeps_legacy_parity() {
        let sr = 16_000u32;
        let n = 4_096usize;
        let piano_l: Vec<f32> = (0..n)
            .map(|i| 0.4 * (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let piano_r: Vec<f32> = (0..n)
            .map(|i| 0.35 * (2.0 * PI * 660.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let mut ev = vec![vec![0.0f32; PACKED_TARGET_DIM]; 10];
        ev[2][ONSET_OFFSET + 48] = 1.0;
        ev[2][FRAME_OFFSET + 48] = 1.0;
        ev[2][PEDAL_MASK_INDEX] = 1.0;

        let make_batch = || EventsAndAudio {
            samples: vec![
                (piano_l.clone(), piano_r.clone()),
                (piano_l.clone(), piano_r.clone()),
            ],
            events: vec![ev.clone(), ev.clone()],
            sample_names: vec![String::from("clip_a"), String::from("clip_b")],
        };

        // 1. With farfield_probability=1.0 and mask=[true, false]:
        //    - idx 0 gets far-field positive (altered from normal gain-only output)
        //    - idx 1 skips far-field positive and matches farfield_probability=0.0 bit-for-bit!
        let mut ff_settings = zero_settings(Some(4242));
        ff_settings.farfield_probability = 1.0;
        ff_settings.gain_probability = 1.0;
        ff_settings.gain_max_db = 3.0;

        let mut no_ff_settings = zero_settings(Some(4242));
        no_ff_settings.gain_probability = 1.0;
        no_ff_settings.gain_max_db = 3.0;

        let mut masked_batch = make_batch();
        let mut ref_no_ff = make_batch();
        let mut unmasked_batch = make_batch();
        let mut all_true_batch = make_batch();

        try_transform_for_training_with_options(
            &mut masked_batch,
            sr,
            &ff_settings,
            None,
            true,
            Some(&[true, false]),
        )
        .unwrap();
        try_transform_for_training_with_options(
            &mut ref_no_ff,
            sr,
            &no_ff_settings,
            None,
            true,
            None,
        )
        .unwrap();
        try_transform_for_training_with_options(
            &mut unmasked_batch,
            sr,
            &ff_settings,
            None,
            true,
            None,
        )
        .unwrap();
        try_transform_for_training_with_options(
            &mut all_true_batch,
            sr,
            &ff_settings,
            None,
            true,
            Some(&[true, true]),
        )
        .unwrap();

        // None mask and all-true mask must be bit-for-bit identical
        assert_eq!(unmasked_batch.samples, all_true_batch.samples);
        assert_eq!(unmasked_batch.events, all_true_batch.events);
        // idx 0 (mask=true) matches unmasked far-field positive bit-for-bit
        assert_eq!(masked_batch.samples[0], unmasked_batch.samples[0]);
        assert_ne!(masked_batch.samples[0], ref_no_ff.samples[0]);
        // idx 1 (mask=false) skips far-field positive and matches legacy no-farfield path bit-for-bit!
        assert_eq!(masked_batch.samples[1], ref_no_ff.samples[1]);
        assert_eq!(masked_batch.events[1], ref_no_ff.events[1]);

        // 2. mask=[false, false] still allows farfield_negative cleanly!
        let mut neg_settings = zero_settings(Some(5353));
        neg_settings.farfield_negative_probability = 1.0;
        let mut neg_batch = make_batch();
        try_transform_for_training_with_options(
            &mut neg_batch,
            sr,
            &neg_settings,
            None,
            true,
            Some(&[false, false]),
        )
        .unwrap();
        for item in &neg_batch.events {
            for frame in item {
                assert_eq!(frame[ONSET_OFFSET + 48], 0.0);
                assert_eq!(frame[FRAME_OFFSET + 48], 0.0);
                assert_eq!(frame[PEDAL_MASK_INDEX], 1.0);
            }
        }

        // 3. Mismatched mask length returns Err
        let mut bad_batch = make_batch();
        let err = try_transform_for_training_with_options(
            &mut bad_batch,
            sr,
            &ff_settings,
            None,
            true,
            Some(&[true]),
        );
        assert!(err.is_err());

        // 4. Legacy parity: when farfield_probability=0 and farfield_negative_probability=0,
        //    providing any valid mask produces bit-for-bit identical output to None.
        let mut leg_a = make_batch();
        let mut leg_b = make_batch();
        try_transform_for_training_with_options(&mut leg_a, sr, &no_ff_settings, None, true, None).unwrap();
        try_transform_for_training_with_options(&mut leg_b, sr, &no_ff_settings, None, true, Some(&[false, false])).unwrap();
        assert_eq!(leg_a.samples, leg_b.samples);
        assert_eq!(leg_a.events, leg_b.events);

        // 5. Per-clip mask expansion to variable window counts
        let expanded = expand_clip_mask_to_windows(Some(&[true, false, true]), &[2, 3, 1]).unwrap();
        assert_eq!(expanded, Some(vec![true, true, false, false, false, true]));
        assert!(expand_clip_mask_to_windows(Some(&[true]), &[2, 3]).is_err());
        assert_eq!(expand_clip_mask_to_windows(None, &[2, 3]).unwrap(), None);
    }

    #[test]
    fn random_crop_windowing_shifts_audio_and_aligns_midi_targets_deterministically() {
        // Cross-language SHA-256 golden test vectors shared with Python `tests/test_training_pipeline_fixes.py`:
        let golden = [
            ((42u64, 0usize, 0usize, 480_000usize, 80_000usize), (31_374usize, 80_000usize)),
            ((42, 0, 1, 480_000, 80_000), (77_095, 80_000)),
            ((42, 0, 5, 480_000, 80_000), (400_000, 80_000)),
            ((137, 7, 2, 480_000, 80_000), (186_369, 80_000)),
            ((999, 3, 5, 480_000, 80_000), (366_934, 80_000)),
            ((12_345, 1, 0, 21_500, 8_000), (0, 8_000)),
            ((12_345, 1, 2, 21_500, 8_000), (13_500, 8_000)),
        ];
        for ((seed, clip_i, split_i, total_s, win_s), expected) in golden {
            assert_eq!(
                derive_crop_start_sample(seed, clip_i, split_i, total_s, win_s),
                expected
            );
        }

        let sr = 1000u32;
        let dur = 1.0f64;
        let num_frames = 50i32; // dpf = 0.02s = 20 samples
        let spw = 1000usize;
        let total_samples = 3000usize; // 3.0s -> 3 windows

        let left: Vec<f32> = (0..total_samples).map(|i| i as f32).collect();
        let right: Vec<f32> = (0..total_samples).map(|i| (i as f32) + 0.5).collect();

        // Note C4 (MIDI 60 -> key 39) from 1.230s to 1.630s, sustained by pedal [1.100s, 2.100s]
        let parsed = parse_events_csv_str(
            "time,duration,key,velocity\n1.230,0.400,60,100\n",
            Some("time,duration,value\n1.100,1.000,1.0\n"),
        );
        let files = vec!["clip_a".to_string()];
        let audio = vec![(left.clone(), right.clone())];
        let events = vec![parsed.clone()];

        // 1. Fixed grid (random_crop_seed = None) cuts exact multiples [0, 1000, 2000]
        let (fixed, fixed_counts) = build_windowed_events_and_audio_with_clip_counts(
            &files, &audio, &events, sr, dur, num_frames, true, true, None,
        );
        assert_eq!(fixed_counts, vec![3]);
        assert_eq!(fixed.samples[0].0[0], 0.0);
        assert_eq!(fixed.samples[1].0[0], 1000.0);
        assert_eq!(fixed.samples[2].0[0], 2000.0);

        // 2. Seeded random crops visit both exact clip-start/clip-end AND shifted offsets across seeds
        let mut seen_starts = [
            std::collections::HashSet::new(),
            std::collections::HashSet::new(),
            std::collections::HashSet::new(),
        ];
        let extended = parsed.sustain_extended_notes();
        for seed in 1u64..=32u64 {
            let (cropped, counts) = build_windowed_events_and_audio_with_clip_counts(
                &files, &audio, &events, sr, dur, num_frames, true, true, Some(seed),
            );
            let (cropped_again, _) = build_windowed_events_and_audio_with_clip_counts(
                &files, &audio, &events, sr, dur, num_frames, true, true, Some(seed),
            );
            assert_eq!(counts, vec![3]);
            assert_eq!(cropped.samples, cropped_again.samples);
            assert_eq!(cropped.events, cropped_again.events);

            for split in 0..3 {
                let (exp_start, exp_copy) =
                    derive_crop_start_sample(seed, 0, split, total_samples, spw);
                assert_eq!(exp_copy, spw);
                assert!(exp_start + spw <= total_samples);
                seen_starts[split].insert(exp_start);

                assert_eq!(
                    &cropped.samples[split].0[..],
                    &left[exp_start..exp_start + spw]
                );
                assert_eq!(
                    &cropped.samples[split].1[..],
                    &right[exp_start..exp_start + spw]
                );

                let ref_primary = convert_notes_and_pedals_to_frame_events_at_sample_grid(
                    &extended, &parsed.pedals, true, num_frames, exp_start, sr, spw, num_frames, 0.02,
                );
                let ref_raw = convert_notes_and_pedals_to_frame_events_at_sample_grid(
                    &parsed.notes, &parsed.pedals, true, num_frames, exp_start, sr, spw, num_frames, 0.02,
                );
                for f in 0..(num_frames as usize) {
                    assert_eq!(
                        &cropped.events[split][f][..PACKED_TARGET_DIM],
                        &ref_primary[f][..]
                    );
                    assert_eq!(
                        &cropped.events[split][f][KEY_OFFSET_OFFSET..KEY_FRAME_OFFSET],
                        &ref_raw[f][OFFSET_OFFSET..FRAME_OFFSET]
                    );
                    assert_eq!(
                        &cropped.events[split][f]
                            [KEY_FRAME_OFFSET..PACKED_TARGET_WITH_KEY_RELEASE_DIM],
                        &ref_raw[f][FRAME_OFFSET..VELOCITY_OFFSET]
                    );
                }
            }
        }
        assert!(seen_starts[0].contains(&0) && seen_starts[0].len() >= 10);
        assert!(seen_starts[1].len() >= 20);
        assert!(seen_starts[2].contains(&2000) && seen_starts[2].len() >= 10);

        // 3. Exact integer backing-frame ceiling division on 40,640-sample short clip in 80,000-sample window
        //    (40,640 * 250 / 80,000 == 127 exact -> frame 127 must remain zero-padded with pedal_mask=0 & velocity_mask=0!)
        let short_l = vec![0.1f32; 40_640];
        let short_r = vec![0.1f32; 40_640];
        let short_parsed = parse_events_csv_str(
            "time,duration,key,velocity,event_type\n2.540,0.100,60,100,note\n",
            None,
        );
        let (short_res, short_counts) = build_windowed_events_and_audio_with_clip_counts(
            &["short_clip".to_string()],
            &[(short_l, short_r)],
            &[short_parsed],
            16_000,
            5.0,
            250,
            true,
            false,
            Some(7),
        );
        assert_eq!(short_counts, vec![1]);
        assert_eq!(short_res.events[0][126][PEDAL_MASK_INDEX], 1.0);
        assert_eq!(short_res.events[0][127][PEDAL_MASK_INDEX], 0.0);
        assert_eq!(short_res.events[0][127][VELOCITY_MASK_OFFSET + 39], 0.0);
    }

    #[test]
    fn issue96_pre_raster_tuning_jitter_sub_2ms_alignment_no_silent_tail_and_short_clip_bounds() {
        use crate::common::{decode_packed_events, DecodeConfig};

        let sr = 16_000u32;
        let dur = 5.0f64;
        let spw = 80_000usize;
        let num_frames = 250i32;
        let dpf = dur / (num_frames as f64); // 0.02s = 20ms
        let total_samples = 2 * spw; // 10.0s -> 2 full windows

        // Continuous 440 Hz stereo carrier across the entire 10.0s clip so any silent tail is obvious
        let left: Vec<f32> = (0..total_samples)
            .map(|i| 0.5 * (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let right: Vec<f32> = (0..total_samples)
            .map(|i| 0.45 * (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).cos() as f32)
            .collect();

        // Sub-frame notes across split 0 and split 1, including:
        // - sustained note [1.107s, 1.311s] extended by pedal [1.250s, 1.823s] (tests finger_release too)
        // - un-sustained sub-frame notes [2.413s, 2.789s], [3.634s, 4.112s]
        // - tail note [5.018s, 5.056s] in source time: at +30 cents (ratio ~ 1.01748), this maps to
        //   [4.9318s, 4.9691s] inside split 0's 5.0s output window (the final ~87 ms tail!)
        // - split 1 note [7.319s, 7.904s]
        let parsed = parse_events_csv_str(
            "time,duration,key,velocity\n\
             1.107,0.204,60,100\n\
             2.413,0.376,64,92\n\
             3.634,0.478,67,108\n\
             5.018,0.038,71,96\n\
             7.319,0.585,72,104\n",
            Some("time,duration,value\n1.250,0.573,1.0\n"),
        );
        let extended_notes = parsed.sustain_extended_notes();

        // 1. Direct grid rasterization + audio resampling across explicit ratios on BOTH sides of 1.0
        for &cents in &[-30.0f64, -17.5, -6.2, 6.2, 18.4, 30.0] {
            let ratio = 2.0f64.powf(cents / 1200.0);
            let start_sample = 0usize;
            let avail_src = total_samples - start_sample;
            let grid = SampleWindowGrid::new(start_sample, sr, spw, num_frames as usize)
                .with_tuning_jitter(ratio, Some(start_sample + avail_src));
            let primary = convert_notes_and_pedals_to_frame_events_with_grid(
                &extended_notes,
                &parsed.pedals,
                true,
                grid,
                num_frames,
                dpf,
            );
            let raw = convert_notes_and_pedals_to_frame_events_with_grid(
                &parsed.notes,
                &parsed.pedals,
                true,
                grid,
                num_frames,
                dpf,
            );

            // Pack primary (250, 444) into ndarray for canonical Kong decoding
            let mut flat = Vec::with_capacity((num_frames as usize) * PACKED_TARGET_DIM);
            for row in &primary {
                flat.extend_from_slice(row);
            }
            let arr = Array2::from_shape_vec((num_frames as usize, PACKED_TARGET_DIM), flat).unwrap();
            let cfg = DecodeConfig {
                pedal_extend_threshold: None, // targets already carry sustain-extended offsets
                ..Default::default()
            };
            let decoded = decode_packed_events(&arr.view(), &cfg).unwrap();

            for src_note in &extended_notes {
                let exp_on = src_note.onset_sec / ratio;
                let exp_off = src_note.offset_sec / ratio;
                if exp_on >= dur - 0.015 || exp_off > dur - 0.010 {
                    continue;
                }
                let dec = decoded
                    .notes
                    .iter()
                    .find(|n| n.key == src_note.key && (n.onset_time_frames * dpf - exp_on).abs() < 0.05)
                    .unwrap_or_else(|| {
                        panic!("missing decoded note key={} at cents={}", src_note.key, cents)
                    });
                let on_err_ms = ((dec.onset_time_frames * dpf) - exp_on).abs() * 1000.0;
                let off_err_ms = ((dec.offset_time_frames * dpf) - exp_off).abs() * 1000.0;
                assert!(
                    on_err_ms <= 2.0,
                    "cents={cents} key={}: onset error {on_err_ms:.3} ms > 2.0 ms",
                    src_note.key
                );
                assert!(
                    off_err_ms <= 2.0,
                    "cents={cents} key={}: offset error {off_err_ms:.3} ms > 2.0 ms",
                    src_note.key
                );
            }

            // Finger-release raw offset check on sustained C4 (key 39, raw offset 1.311s)
            let mut raw_flat = Vec::with_capacity((num_frames as usize) * PACKED_TARGET_DIM);
            for row in &raw {
                raw_flat.extend_from_slice(row);
            }
            let raw_arr =
                Array2::from_shape_vec((num_frames as usize, PACKED_TARGET_DIM), raw_flat).unwrap();
            let raw_dec = decode_packed_events(&raw_arr.view(), &cfg).unwrap();
            let c4_raw = raw_dec.notes.iter().find(|n| n.key == 39).unwrap();
            let raw_off_err_ms =
                ((c4_raw.offset_time_frames * dpf) - (1.311 / ratio)).abs() * 1000.0;
            assert!(
                raw_off_err_ms <= 2.0,
                "cents={cents}: finger-release offset err {raw_off_err_ms:.3} ms > 2.0 ms"
            );

            // At +30 cents (ratio > 1), verify no silent tail in final 100 ms AND tail note at 5.025s survives!
            if cents == 30.0 {
                let post_guard = (((spw - 1) as f64) * ratio).floor() as usize + 1 + SINC_HALF_WIDTH;
                assert_eq!(post_guard, 81_402);
                let (res_l, res_r) = resample_tuning_jitter_stereo_window(
                    &left[..post_guard],
                    &right[..post_guard],
                    0,
                    avail_src,
                    spw,
                    ratio,
                );
                let tail_start = spw - (sr as usize / 10); // final 100 ms = 1600 samples
                let tail_rms = stereo_rms(&res_l[tail_start..], &res_r[tail_start..]);
                assert!(
                    tail_rms > 0.25,
                    "expected non-silent final 100 ms when source audio exists, got RMS={tail_rms}"
                );
                let tail_key = 71 - 21; // B4 = key 50
                let tail_mask_frames: Vec<usize> = (0..(num_frames as usize))
                    .filter(|&f| primary[f][VELOCITY_MASK_OFFSET + tail_key] > 0.5)
                    .collect();
                assert_eq!(
                    tail_mask_frames.len(),
                    1,
                    "tail onset at 5.025s must survive in final 87ms at +30 cents"
                );
            }
        }

        // 2. End-to-end `build_windowed_events_and_audio_with_clip_counts_and_jitter`:
        //    - probability = 0.0 is bit-for-bit identical to None
        //    - probability = 1.0 samples both ratio < 1 and ratio > 1 across seeds, AND shifts final
        //      split start_sample back when ratio > 1 so split 1 ALSO has zero silent tail!
        let files = vec!["clip_tj".to_string()];
        let audio = vec![(left.clone(), right.clone())];
        let events = vec![parsed.clone()];

        let (base_none, _) = build_windowed_events_and_audio_with_clip_counts_and_jitter(
            &files, &audio, &events, sr, dur, num_frames, true, true, Some(42), None,
        );
        let (base_zero, _) = build_windowed_events_and_audio_with_clip_counts_and_jitter(
            &files,
            &audio,
            &events,
            sr,
            dur,
            num_frames,
            true,
            true,
            Some(42),
            Some(PreWindowTuningJitter {
                probability: 0.0,
                max_cents: 30.0,
                aug_seed: 99,
                batch_clips_hash: sha256_strings_u64(&files),
            }),
        );
        assert_eq!(base_none.samples, base_zero.samples);
        assert_eq!(base_none.events, base_zero.events);

        let batch_hash = sha256_strings_u64(&files);
        let mut saw_lt_1 = false;
        let mut saw_gt_1 = false;
        for aug_seed in 1u64..=20u64 {
            for split in 0..2 {
                let j_seed =
                    derive_bouncer_window_jitter_seed(aug_seed, batch_hash, 0, split, &files[0]);
                if let Some(r) = sample_tuning_jitter_ratio_from_seed(j_seed, 1.0, 30.0) {
                    if r < 1.0 {
                        saw_lt_1 = true;
                    } else if r > 1.0 {
                        saw_gt_1 = true;
                    }
                }
            }
            let (jit, _) = build_windowed_events_and_audio_with_clip_counts_and_jitter(
                &files,
                &audio,
                &events,
                sr,
                dur,
                num_frames,
                true,
                true,
                None, // non-random crop ALSO takes grid path + near-end shift back!
                Some(PreWindowTuningJitter {
                    probability: 1.0,
                    max_cents: 30.0,
                    aug_seed,
                    batch_clips_hash: batch_hash,
                }),
            );
            for (split, (s_l, s_r)) in jit.samples.iter().enumerate().take(2) {
                let tail_start = spw - 1600;
                let tail_rms = stereo_rms(&s_l[tail_start..], &s_r[tail_start..]);
                assert!(
                    tail_rms > 0.25,
                    "aug_seed={aug_seed} split={split}: unexpected silent tail RMS={tail_rms}"
                );
            }
        }
        assert!(saw_lt_1 && saw_gt_1, "expected seeds to cover both ratio < 1 and ratio > 1");

        // 3. Short clip (`avail_src = 40,500`): filter guard does NOT inflate `valid_frames`, and
        //    post-EOF note at sample 40,550 (< frame-rounded 127*320=40,640) is excluded from velocity_mask!
        let short_avail = 40_500usize;
        let ratio_up = 2.0f64.powf(30.0 / 1200.0);
        let v_up = compute_jittered_backing_frames(short_avail, spw, 250, ratio_up);
        let exp_v_up = (((short_avail as f64) * 250.0) / ((spw as f64) * ratio_up)).ceil() as usize;
        assert_eq!(v_up, exp_v_up);

        let ratio_down = 2.0f64.powf(-30.0 / 1200.0);
        let v_down = compute_jittered_backing_frames(short_avail, spw, 250, ratio_down);
        let post_eof_note = vec![NoteEvent {
            onset_sec: 40_550.0 / (sr as f64),
            offset_sec: 40_900.0 / (sr as f64),
            key: 39,
            velocity: 0.8,
        }];
        let short_grid = SampleWindowGrid::new(0, sr, spw, 250)
            .with_tuning_jitter(ratio_down, Some(short_avail));
        let short_targets = convert_notes_and_pedals_to_frame_events_with_grid(
            &post_eof_note,
            &[],
            true,
            short_grid,
            v_down as i32,
            dpf,
        );
        for (f, row) in short_targets.iter().enumerate().take(250) {
            for (col, &val) in row.iter().enumerate() {
                if col == PEDAL_MASK_INDEX {
                    continue;
                }
                assert_eq!(
                    val, 0.0,
                    "post-EOF onset at sample 40550 >= 40500 leaked into col={col} at frame={f}"
                );
            }
        }
        assert_eq!(short_targets[v_down - 1][PEDAL_MASK_INDEX], 1.0);
        assert_eq!(short_targets[v_down][PEDAL_MASK_INDEX], 0.0);

        // 4. Exact backing-frame ceiling guard against float overshoot:
        //    A=65928, N=80000, T=250, r=1.005 -> exact 205 (NOT 206 from 205.00000000000003.ceil())!
        assert_eq!(compute_jittered_backing_frames(65_928, 80_000, 250, 1.005), 205);
        assert_eq!(compute_jittered_backing_frames(65_929, 80_000, 250, 1.005), 206);

        // 5. Float-drift EOF rejection (`(64002.0 / 44100.0) * 44100.0 == 64001.99999999999`):
        //    FactoredTargetIndex (620 cols) must reject both note & pedal exactly at `64002 / 44100`!
        let sr_44k = 44_100u32;
        let eof_44k = 64_002usize;
        let exact_eof_sec = (eof_44k as f64) / (sr_44k as f64);
        let idx_44k = FactoredTargetIndex::new(
            vec![NoteEvent {
                onset_sec: exact_eof_sec,
                offset_sec: exact_eof_sec + 0.25,
                key: 40,
                velocity: 0.85,
            }],
            vec![crate::common::PedalEvent {
                onset_sec: exact_eof_sec,
                offset_sec: exact_eof_sec + 0.40,
                value: 1.0,
            }],
            vec![(exact_eof_sec, exact_eof_sec + 0.40)],
            true,
            true,
        );
        let spw_44k = (sr_44k as usize) * 5;
        let vf_44k = compute_jittered_backing_frames(eof_44k, spw_44k, 250, ratio_down);
        let grid_44k = SampleWindowGrid::new(0, sr_44k, spw_44k, 250)
            .with_tuning_jitter(ratio_down, Some(eof_44k));
        let (flat_44k, dim_44k) = idx_44k.rasterize_window_with_grid_flat(
            250,
            0.0,
            0.02,
            Some(vf_44k as i64),
            true,
            true,
            Some(grid_44k),
        );
        assert_eq!(dim_44k, PACKED_TARGET_WITH_KEY_RELEASE_DIM);
        for f in 0..250 {
            let base = f * dim_44k;
            for col in 0..dim_44k {
                if col == PEDAL_MASK_INDEX && f < vf_44k {
                    assert_eq!(flat_44k[base + col], 1.0);
                } else {
                    assert_eq!(
                        flat_44k[base + col],
                        0.0,
                        "exact-EOF event leaked into 620-col target at frame={f} col={col}"
                    );
                }
            }
        }

        // 6. `start = 0` branch when `N < total_samples < ceil(N * r)` AND sinc tap bounding by `pre_offset + eff_avail`:
        let (eff_s, av_s, _vf_s, pre_s, rd_s) =
            resolve_jittered_window_bounds(500, 80_500, 80_000, 250, ratio_up);
        assert_eq!(eff_s, 0);
        assert_eq!(av_s, 80_500);
        assert_eq!(pre_s, 0);
        assert_eq!(rd_s, 80_500);

        let mut buf_l = vec![0.4f32; 120];
        let mut buf_r = vec![0.4f32; 120];
        for k in 103..120 {
            buf_l[k] = f32::NAN;
            buf_r[k] = 1e9;
        }
        let (bounded_l, bounded_r) =
            resample_tuning_jitter_stereo_window(&buf_l, &buf_r, 3, 100, 128, 1.01);
        assert!(bounded_l.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(bounded_r.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }
}
