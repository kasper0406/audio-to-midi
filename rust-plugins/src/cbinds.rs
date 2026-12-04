//! C FFI bindings for iOS / CoreML post-processing (C API Version 3 — configurable factored
//! decoder with fractional timestamps, tail trimming, and v2 backward compatibility).
//!
//! # C API v3 Additions (`modelutil_api_version() == 3`)
//! - **Backward compatibility:** All v2 symbols (`extract_factored_midi_events`,
//!   `extract_midi_events`, `free_transcription_result`, `free_midi_events`) and structs
//!   (`MidiEvent`, `MidiEventList`, `PedalEvent`, `TranscriptionResult`) remain 100% intact.
//! - **Configurable v3 entrypoint (`extract_factored_midi_events_v3`):** Accepts an optional
//!   `*const CDecodeConfig` (all 6 probability thresholds, `min_gap_frames`,
//!   `velocity_readout_mode`, `pedal_extend_threshold`, and `valid_frames` tail trimming; pass
//!   `NULL` for defaults), stitches windows using hop-aligned integer frame starts, and returns
//!   fractional-second `TimedMidiEvent` / `TimedPedalEvent` slices in `TranscriptionResultV3`
//!   (release with `free_transcription_result_v3`).
//! - **Runtime ABI check:** callers can query `modelutil_api_version()` (returns `3`) at startup.

use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};

use half::f16;
use ndarray::ArrayView;
use ndarray::Dim;
use ndarray::Ix;
use ndarray::ShapeBuilder;

use crate::common::{
    compute_hop_aligned_window_starts, try_stitch_probs_with_starts, DecodeConfig, VelocityReadout,
    NUM_PEDAL_CHANNELS, NUM_PIANO_KEYS, PACKED_HEAD_DIM,
};

/// Current C FFI ABI version implemented by `modelutil`.
pub const MODELUTIL_API_VERSION: u32 = 3;

/// C ABI velocity readout mode: read velocity directly at the onset peak frame (`vel[t]`).
pub const VELOCITY_READOUT_PEAK: u32 = 0;
/// C ABI velocity readout mode: frame-weighted mean over `[t, min(t+2, end_frame - 1)]`.
pub const VELOCITY_READOUT_ATTACK_WINDOW: u32 = 1;

/// Return the C FFI ABI version implemented by this library (`3` for configurable v3 + v2 compat).
#[no_mangle]
pub extern "C" fn modelutil_api_version() -> u32 {
    MODELUTIL_API_VERSION
}

#[repr(C)]
pub struct MidiEvent {
    attack_time: u64,
    note: u8,
    duration: u64,
    /// Decoded MIDI velocity in 1..=127 (no longer hardcoded to 7).
    velocity: u8,
}

#[repr(C)]
pub struct MidiEventList {
    ptr: *mut MidiEvent,
    length: usize,
    _capacity: usize,
}

#[repr(C)]
pub struct PedalEvent {
    onset_frame: u64,
    offset_frame: u64,
}

#[repr(C)]
pub struct TranscriptionResult {
    notes_ptr: *mut MidiEvent,
    notes_length: usize,
    _notes_capacity: usize,
    pedals_ptr: *mut PedalEvent,
    pedals_length: usize,
    _pedals_capacity: usize,
}

#[repr(C)]
pub struct MLMultiArrayWrapper<const N: usize> {
    strides: [u64; N],
    dims: [u64; N],
    data: *const u8,
}

macro_rules! define_mlmultiarray_helpers {
    ($($N:expr),*) => {
        $(
            impl MLMultiArrayWrapper<$N> {
                /// Validate pointer alignment, checked dimension/stride conversion (`usize::try_from`),
                /// checked shape product, checked max element offset, and checked byte span (`<= isize::MAX`)
                /// before constructing an `ndarray::ArrayView`.
                pub fn try_view<'a, T>(&self) -> Option<ArrayView<'a, T, Dim<[Ix; $N]>>> {
                    if self.data.is_null() {
                        return None;
                    }
                    let align = std::mem::align_of::<T>();
                    let addr = self.data as usize;
                    if align > 1 && addr % align != 0 {
                        return None;
                    }

                    let mut dims = [0usize; $N];
                    let mut strides = [0usize; $N];
                    let max_isize = isize::MAX as usize;
                    for i in 0..$N {
                        let d = usize::try_from(self.dims[i]).ok()?;
                        let s = usize::try_from(self.strides[i]).ok()?;
                        if d > max_isize || s > max_isize {
                            return None;
                        }
                        dims[i] = d;
                        strides[i] = s;
                    }

                    let mut total_elems: usize = 1;
                    for &d in &dims {
                        total_elems = total_elems.checked_mul(d)?;
                    }
                    if total_elems > max_isize {
                        return None;
                    }

                    if total_elems > 0 {
                        let mut max_offset: usize = 0;
                        for i in 0..$N {
                            let dim_span = (dims[i] - 1).checked_mul(strides[i])?;
                            max_offset = max_offset.checked_add(dim_span)?;
                        }
                        let elem_span = max_offset.checked_add(1)?;
                        let byte_span = elem_span.checked_mul(std::mem::size_of::<T>())?;
                        if byte_span > max_isize {
                            return None;
                        }
                        addr.checked_add(byte_span)?;
                    }

                    let shape = Dim(dims).strides(Dim(strides));
                    Some(unsafe { ArrayView::from_shape_ptr(shape, self.data as *const T) })
                }

                pub fn view<'a, T>(&self) -> ArrayView<'a, T, Dim<[Ix; $N]>> {
                    self.try_view::<T>()
                        .expect("Invalid MLMultiArrayWrapper metadata or pointer")
                }
            }
        )*
    };
}

pub type MLMultiArrayWrapper1 = MLMultiArrayWrapper<1>;
pub type MLMultiArrayWrapper2 = MLMultiArrayWrapper<2>;
pub type MLMultiArrayWrapper3 = MLMultiArrayWrapper<3>;
define_mlmultiarray_helpers!(1, 2, 3);

fn notes_to_c_vec(notes: Vec<crate::common::DecodedNote>) -> Vec<MidiEvent> {
    let mut events = Vec::with_capacity(notes.len());
    for note in notes {
        let duration = note.offset_frame.saturating_sub(note.onset_frame).max(1) as u64;
        events.push(MidiEvent {
            attack_time: note.onset_frame as u64,
            note: note.key,
            duration,
            velocity: note.velocity,
        });
    }
    events
}

/// Decode factored 5-head CoreML outputs (`onset`, `offset`, `frame`, `velocity`, `pedal`),
/// each of shape `(num_windows, frames_per_window, C)` in `f16` (`C = 88` for key heads,
/// `C = 3` for sustain pedal `[onset, offset, frame]`).
///
/// The caller must release the returned pointer with `free_transcription_result`.
#[no_mangle]
pub extern "C" fn extract_factored_midi_events(
    onset: MLMultiArrayWrapper3,
    offset: MLMultiArrayWrapper3,
    frame: MLMultiArrayWrapper3,
    velocity: MLMultiArrayWrapper3,
    pedal: MLMultiArrayWrapper3,
    overlap: f64,
    duration_per_frame: f64,
) -> *mut TranscriptionResult {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(onset_view) = onset.try_view::<f16>() else {
            return std::ptr::null_mut();
        };
        let Some(offset_view) = offset.try_view::<f16>() else {
            return std::ptr::null_mut();
        };
        let Some(frame_view) = frame.try_view::<f16>() else {
            return std::ptr::null_mut();
        };
        let Some(velocity_view) = velocity.try_view::<f16>() else {
            return std::ptr::null_mut();
        };
        if onset_view.shape()[2] != NUM_PIANO_KEYS
            || offset_view.shape() != onset_view.shape()
            || frame_view.shape() != onset_view.shape()
            || velocity_view.shape() != onset_view.shape()
        {
            return std::ptr::null_mut();
        }

        let stitched_onset = crate::common::stitch_probs(&onset_view, overlap, duration_per_frame);
        let stitched_offset = crate::common::stitch_probs(&offset_view, overlap, duration_per_frame);
        let stitched_frame = crate::common::stitch_probs(&frame_view, overlap, duration_per_frame);
        let stitched_velocity = crate::common::stitch_probs(&velocity_view, overlap, duration_per_frame);

        let stitched_pedal = if let Some(pedal_view) = pedal.try_view::<f16>() {
            if pedal_view.shape()[0] == onset_view.shape()[0]
                && pedal_view.shape()[1] == onset_view.shape()[1]
                && pedal_view.shape()[2] >= NUM_PEDAL_CHANNELS
            {
                Some(crate::common::stitch_probs(&pedal_view, overlap, duration_per_frame))
            } else {
                None
            }
        } else {
            None
        };

        let pedal_view = stitched_pedal.as_ref().map(|p| p.view());
        let decoded = crate::common::decode_factored_events(
            &stitched_onset.view(),
            &stitched_offset.view(),
            &stitched_frame.view(),
            &stitched_velocity.view(),
            pedal_view.as_ref(),
            &DecodeConfig::default(),
        );

        let mut notes = ManuallyDrop::new(notes_to_c_vec(decoded.notes));
        let mut pedals = ManuallyDrop::new(
            decoded
                .pedals
                .into_iter()
                .map(|p| PedalEvent {
                    onset_frame: p.onset_frame as u64,
                    offset_frame: p.offset_frame as u64,
                })
                .collect::<Vec<PedalEvent>>(),
        );

        Box::into_raw(Box::new(TranscriptionResult {
            notes_ptr: notes.as_mut_ptr(),
            notes_length: notes.len(),
            _notes_capacity: notes.capacity(),
            pedals_ptr: pedals.as_mut_ptr(),
            pedals_length: pedals.len(),
            _pedals_capacity: pedals.capacity(),
        }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn free_transcription_result(ptr: *mut TranscriptionResult) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            unsafe {
                let res = Box::from_raw(ptr);
                if !res.notes_ptr.is_null() {
                    drop(Vec::from_raw_parts(
                        res.notes_ptr,
                        res.notes_length,
                        res._notes_capacity,
                    ));
                }
                if !res.pedals_ptr.is_null() {
                    drop(Vec::from_raw_parts(
                        res.pedals_ptr,
                        res.pedals_length,
                        res._pedals_capacity,
                    ));
                }
            }
        }
    }));
}

/// Backward-compatible single-tensor C entrypoint accepting packed factored outputs
/// of shape `(num_windows, frames_per_window, 355)` (or `>= 352`) in `f16`.
///
/// New iOS callers should prefer `extract_factored_midi_events` to also receive sustain pedal events.
#[no_mangle]
pub extern "C" fn extract_midi_events(
    data: MLMultiArrayWrapper3,
    overlap: f64,
    duration_per_frame: f64,
) -> *mut MidiEventList {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(array_view) = data.try_view::<f16>() else {
            return std::ptr::null_mut();
        };
        if array_view.shape()[2] < 4 * NUM_PIANO_KEYS {
            return std::ptr::null_mut();
        }

        let stitched = crate::common::stitch_probs(&array_view, overlap, duration_per_frame);
        let Some(decoded) = crate::common::decode_packed_events(&stitched.view(), &DecodeConfig::default()) else {
            return std::ptr::null_mut();
        };

        let mut events = ManuallyDrop::new(notes_to_c_vec(decoded.notes));
        let ptr = events.as_mut_ptr();
        let length = events.len();
        let _capacity = events.capacity();
        Box::into_raw(Box::new(MidiEventList {
            ptr,
            length,
            _capacity,
        }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub extern "C" fn free_midi_events(ptr: *mut MidiEventList) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            unsafe {
                let list = Box::from_raw(ptr);
                if !list.ptr.is_null() {
                    drop(Vec::from_raw_parts(list.ptr, list.length, list._capacity));
                }
            }
        }
    }));
}

// ============================================================================
// C API Version 3 — configurable factored decoder with fractional timestamps
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CDecodeConfig {
    pub onset_threshold: f32,
    pub offset_threshold: f32,
    pub frame_threshold: f32,
    pub pedal_onset_threshold: f32,
    pub pedal_offset_threshold: f32,
    pub pedal_frame_threshold: f32,
    pub min_gap_frames: u32,
    /// `0` = `VELOCITY_READOUT_PEAK`, `1` = `VELOCITY_READOUT_ATTACK_WINDOW`.
    pub velocity_readout_mode: u32,
    /// Sustain-pedal extension frame threshold in `(0.0, 1.0)`; `<= 0.0` disables pedal extension.
    pub pedal_extend_threshold: f32,
    /// Optional valid stitched frame count for tail trimming; `0` disables trimming.
    pub valid_frames: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedMidiEvent {
    pub onset_sec: f32,
    pub offset_sec: f32,
    /// Piano key index in 0..88 (MIDI note = key + 21).
    pub key: u8,
    /// Decoded MIDI velocity in 1..=127.
    pub velocity: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedPedalEvent {
    pub onset_sec: f32,
    pub offset_sec: f32,
}

#[repr(C)]
pub struct TranscriptionResultV3 {
    pub notes_ptr: *mut TimedMidiEvent,
    pub notes_length: usize,
    pub _notes_capacity: usize,
    pub pedals_ptr: *mut TimedPedalEvent,
    pub pedals_length: usize,
    pub _pedals_capacity: usize,
}

/// Return a `CDecodeConfig` initialized with the unified default decoder settings.
#[no_mangle]
pub extern "C" fn default_decode_config_v3() -> CDecodeConfig {
    let d = DecodeConfig::default();
    CDecodeConfig {
        onset_threshold: d.onset_threshold as f32,
        offset_threshold: d.offset_threshold as f32,
        frame_threshold: d.frame_threshold as f32,
        pedal_onset_threshold: d.pedal_onset_threshold as f32,
        pedal_offset_threshold: d.pedal_offset_threshold as f32,
        pedal_frame_threshold: d.pedal_frame_threshold as f32,
        min_gap_frames: d.min_gap_frames as u32,
        velocity_readout_mode: match d.velocity_readout {
            VelocityReadout::Peak => VELOCITY_READOUT_PEAK,
            VelocityReadout::AttackWindow => VELOCITY_READOUT_ATTACK_WINDOW,
        },
        pedal_extend_threshold: d.pedal_extend_threshold.unwrap_or(0.0) as f32,
        valid_frames: 0,
    }
}

fn validate_c_f32_threshold(val: f32) -> Option<f64> {
    if val.is_finite() && val > 0.0 && val < 1.0 {
        Some(val as f64)
    } else {
        None
    }
}

fn parse_c_decode_config_value(cfg: CDecodeConfig) -> Option<(DecodeConfig, Option<usize>)> {
    let velocity_readout = match cfg.velocity_readout_mode {
        VELOCITY_READOUT_PEAK => VelocityReadout::Peak,
        VELOCITY_READOUT_ATTACK_WINDOW => VelocityReadout::AttackWindow,
        _ => return None,
    };
    if !cfg.pedal_extend_threshold.is_finite() || cfg.pedal_extend_threshold >= 1.0 {
        return None;
    }
    let pedal_extend_threshold = if cfg.pedal_extend_threshold <= 0.0 {
        None
    } else {
        Some(validate_c_f32_threshold(cfg.pedal_extend_threshold)?)
    };
    let decode_cfg = DecodeConfig {
        onset_threshold: validate_c_f32_threshold(cfg.onset_threshold)?,
        offset_threshold: validate_c_f32_threshold(cfg.offset_threshold)?,
        frame_threshold: validate_c_f32_threshold(cfg.frame_threshold)?,
        pedal_onset_threshold: validate_c_f32_threshold(cfg.pedal_onset_threshold)?,
        pedal_offset_threshold: validate_c_f32_threshold(cfg.pedal_offset_threshold)?,
        pedal_frame_threshold: validate_c_f32_threshold(cfg.pedal_frame_threshold)?,
        min_gap_frames: cfg.min_gap_frames as usize,
        velocity_readout,
        pedal_extend_threshold,
    };
    if decode_cfg.validate().is_err() {
        return None;
    }
    let valid_frames = if cfg.valid_frames > 0 {
        usize::try_from(cfg.valid_frames).ok()
    } else {
        None
    };
    if cfg.valid_frames > 0 && valid_frames.is_none() {
        return None;
    }
    Some((decode_cfg, valid_frames))
}

fn parse_c_decode_config(config: *const CDecodeConfig) -> Option<(DecodeConfig, Option<usize>)> {
    if config.is_null() {
        // Route NULL through default_decode_config_v3() so NULL and &default_decode_config_v3()
        // always evaluate identical effective f32-quantized thresholds.
        return parse_c_decode_config_value(default_decode_config_v3());
    }
    if (config as usize) % std::mem::align_of::<CDecodeConfig>() != 0 {
        return None;
    }
    parse_c_decode_config_value(unsafe { *config })
}

/// C API v3 entrypoint: decode factored 5-head CoreML outputs with configurable thresholds,
/// gap hysteresis, velocity readout, optional sustain-pedal extension, and valid-frame tail
/// trimming, returning fractional-second `TimedMidiEvent` and `TimedPedalEvent` lists.
///
/// Pass `config = NULL` to use default decoder settings without tail trimming.
///
/// # Ownership Contract
/// The caller owns the returned `TranscriptionResultV3` pointer and must release it at most once
/// by passing the unmodified original pointer to `free_transcription_result_v3` without mutating
/// its pointer/length/capacity ownership fields.
#[no_mangle]
pub extern "C" fn extract_factored_midi_events_v3(
    onset: MLMultiArrayWrapper3,
    offset: MLMultiArrayWrapper3,
    frame: MLMultiArrayWrapper3,
    velocity: MLMultiArrayWrapper3,
    pedal: MLMultiArrayWrapper3,
    overlap: f64,
    duration_per_frame: f64,
    config: *const CDecodeConfig,
) -> *mut TranscriptionResultV3 {
    catch_unwind(AssertUnwindSafe(|| {
        if !duration_per_frame.is_finite()
            || duration_per_frame <= 0.0
            || !overlap.is_finite()
            || overlap < 0.0
        {
            return std::ptr::null_mut();
        }
        let Some((decode_cfg, valid_frames)) = parse_c_decode_config(config) else {
            return std::ptr::null_mut();
        };
        let Some(onset_view) = onset.try_view::<f16>() else {
            return std::ptr::null_mut();
        };
        let Some(offset_view) = offset.try_view::<f16>() else {
            return std::ptr::null_mut();
        };
        let Some(frame_view) = frame.try_view::<f16>() else {
            return std::ptr::null_mut();
        };
        let Some(velocity_view) = velocity.try_view::<f16>() else {
            return std::ptr::null_mut();
        };
        if onset_view.shape()[2] != NUM_PIANO_KEYS
            || offset_view.shape() != onset_view.shape()
            || frame_view.shape() != onset_view.shape()
            || velocity_view.shape() != onset_view.shape()
        {
            return std::ptr::null_mut();
        }

        let num_windows = onset_view.shape()[0];
        let frames_per_window = onset_view.shape()[1];
        let window_starts = compute_hop_aligned_window_starts(
            num_windows,
            frames_per_window,
            overlap,
            duration_per_frame,
        );

        let Ok(stitched_onset) =
            try_stitch_probs_with_starts(&onset_view, &window_starts, valid_frames)
        else {
            return std::ptr::null_mut();
        };
        let Ok(stitched_offset) =
            try_stitch_probs_with_starts(&offset_view, &window_starts, valid_frames)
        else {
            return std::ptr::null_mut();
        };
        let Ok(stitched_frame) =
            try_stitch_probs_with_starts(&frame_view, &window_starts, valid_frames)
        else {
            return std::ptr::null_mut();
        };
        let Ok(stitched_velocity) =
            try_stitch_probs_with_starts(&velocity_view, &window_starts, valid_frames)
        else {
            return std::ptr::null_mut();
        };

        let stitched_pedal = if pedal.data.is_null() {
            None
        } else {
            let Some(pedal_view) = pedal.try_view::<f16>() else {
                return std::ptr::null_mut();
            };
            if pedal_view.shape()[0] == num_windows
                && pedal_view.shape()[1] == frames_per_window
                && pedal_view.shape()[2] >= NUM_PEDAL_CHANNELS
            {
                let Ok(stitched) =
                    try_stitch_probs_with_starts(&pedal_view, &window_starts, valid_frames)
                else {
                    return std::ptr::null_mut();
                };
                Some(stitched)
            } else {
                None
            }
        };

        let pedal_view = stitched_pedal.as_ref().map(|p| p.view());
        let decoded = crate::common::decode_factored_events(
            &stitched_onset.view(),
            &stitched_offset.view(),
            &stitched_frame.view(),
            &stitched_velocity.view(),
            pedal_view.as_ref(),
            &decode_cfg,
        );

        let mut notes = ManuallyDrop::new(
            decoded
                .notes
                .into_iter()
                .map(|n| TimedMidiEvent {
                    onset_sec: (n.onset_time_frames * duration_per_frame) as f32,
                    offset_sec: (n.offset_time_frames * duration_per_frame) as f32,
                    key: n.key,
                    velocity: n.velocity,
                })
                .collect::<Vec<TimedMidiEvent>>(),
        );
        let mut pedals = ManuallyDrop::new(
            decoded
                .pedals
                .into_iter()
                .map(|p| TimedPedalEvent {
                    onset_sec: (p.onset_time_frames * duration_per_frame) as f32,
                    offset_sec: (p.offset_time_frames * duration_per_frame) as f32,
                })
                .collect::<Vec<TimedPedalEvent>>(),
        );

        Box::into_raw(Box::new(TranscriptionResultV3 {
            notes_ptr: notes.as_mut_ptr(),
            notes_length: notes.len(),
            _notes_capacity: notes.capacity(),
            pedals_ptr: pedals.as_mut_ptr(),
            pedals_length: pedals.len(),
            _pedals_capacity: pedals.capacity(),
        }))
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Release a `TranscriptionResultV3` returned by `extract_factored_midi_events_v3`.
///
/// # C Ownership Contract
/// - Pass `NULL` (no-op) or the exact pointer returned by `extract_factored_midi_events_v3`.
/// - Pass each non-null pointer at most once (double-free is undefined behavior).
/// - Do not mutate `notes_ptr`, `notes_length`, `_notes_capacity`, `pedals_ptr`,
///   `pedals_length`, or `_pedals_capacity` before freeing.
#[no_mangle]
pub extern "C" fn free_transcription_result_v3(ptr: *mut TranscriptionResultV3) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || (ptr as usize) % std::mem::align_of::<TranscriptionResultV3>() != 0 {
            return;
        }
        unsafe {
            let res = Box::from_raw(ptr);
            if !res.notes_ptr.is_null()
                && (res.notes_ptr as usize) % std::mem::align_of::<TimedMidiEvent>() == 0
                && res.notes_length <= res._notes_capacity
            {
                drop(Vec::from_raw_parts(
                    res.notes_ptr,
                    res.notes_length,
                    res._notes_capacity,
                ));
            }
            if !res.pedals_ptr.is_null()
                && (res.pedals_ptr as usize) % std::mem::align_of::<TimedPedalEvent>() == 0
                && res.pedals_length <= res._pedals_capacity
            {
                drop(Vec::from_raw_parts(
                    res.pedals_ptr,
                    res.pedals_length,
                    res._pedals_capacity,
                ));
            }
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::{build_factored_frame_targets, NoteEvent, PedalEvent as CommonPedalEvent};

    fn make_wrapper(buf: &[f16], dims: [u64; 3]) -> MLMultiArrayWrapper3 {
        let strides = [dims[1] * dims[2], dims[2], 1];
        MLMultiArrayWrapper3 {
            strides,
            dims,
            data: buf.as_ptr() as *const u8,
        }
    }

    #[test]
    fn extract_factored_and_free_notes_velocities_and_pedals() {
        let dpf = 0.02f32;
        let num_frames = 40usize;
        let notes = vec![
            NoteEvent { onset_sec: 0.10, offset_sec: 0.30, key: 39, velocity: 0.80 },
            NoteEvent { onset_sec: 0.30, offset_sec: 0.50, key: 39, velocity: 0.30 },
        ];
        let pedals = vec![CommonPedalEvent {
            onset_sec: 0.08,
            offset_sec: 0.52,
            value: 1.0,
        }];
        let targets = build_factored_frame_targets(&notes, &pedals, true, num_frames, 0.0, dpf as f64, num_frames);

        let mut onset_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut offset_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut frame_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut vel_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut pedal_buf = vec![f16::from_f32(0.0); num_frames * NUM_PEDAL_CHANNELS];

        for t in 0..num_frames {
            for k in 0..NUM_PIANO_KEYS {
                onset_buf[t * NUM_PIANO_KEYS + k] = f16::from_f32(targets[t][k]);
                offset_buf[t * NUM_PIANO_KEYS + k] = f16::from_f32(targets[t][NUM_PIANO_KEYS + k]);
                frame_buf[t * NUM_PIANO_KEYS + k] = f16::from_f32(targets[t][2 * NUM_PIANO_KEYS + k]);
                vel_buf[t * NUM_PIANO_KEYS + k] = f16::from_f32(targets[t][3 * NUM_PIANO_KEYS + k]);
            }
            for c in 0..NUM_PEDAL_CHANNELS {
                pedal_buf[t * NUM_PEDAL_CHANNELS + c] = f16::from_f32(targets[t][4 * NUM_PIANO_KEYS + c]);
            }
        }

        let key_dims = [1u64, num_frames as u64, NUM_PIANO_KEYS as u64];
        let pedal_dims = [1u64, num_frames as u64, NUM_PEDAL_CHANNELS as u64];
        let res_ptr = extract_factored_midi_events(
            make_wrapper(&onset_buf, key_dims),
            make_wrapper(&offset_buf, key_dims),
            make_wrapper(&frame_buf, key_dims),
            make_wrapper(&vel_buf, key_dims),
            make_wrapper(&pedal_buf, pedal_dims),
            0.0,
            dpf as f64,
        );
        assert!(!res_ptr.is_null());
        unsafe {
            let res = &*res_ptr;
            assert_eq!(res.notes_length, 2);
            let n_slice = std::slice::from_raw_parts(res.notes_ptr, res.notes_length);
            assert_eq!(n_slice[0].attack_time, 5);
            assert_eq!(n_slice[0].note, 39);
            assert_eq!(n_slice[0].duration, 10);
            assert_eq!(n_slice[0].velocity, 102); // round(0.80 * 127)
            assert_eq!(n_slice[1].attack_time, 15);
            assert_eq!(n_slice[1].note, 39);
            // Extended from frame 25 to pedal release at frame 26 by default pedal_extend_threshold=0.80
            assert_eq!(n_slice[1].duration, 11);
            assert_eq!(n_slice[1].velocity, 38); // round(0.30 * 127)

            assert_eq!(res.pedals_length, 1);
            let p_slice = std::slice::from_raw_parts(res.pedals_ptr, res.pedals_length);
            assert_eq!(p_slice[0].onset_frame, 4);
            assert_eq!(p_slice[0].offset_frame, 26);
        }
        free_transcription_result(res_ptr);
    }

    #[test]
    fn extract_midi_events_packed_compat_overlap_0_and_0_25() {
        let dpf = 0.02f32;
        let num_frames = 20usize;
        let notes = vec![NoteEvent {
            onset_sec: 0.04,
            offset_sec: 0.20,
            key: 0,
            velocity: 0.60,
        }];
        let targets = build_factored_frame_targets(&notes, &[], false, num_frames, 0.0, dpf as f64, num_frames);
        let dims = [2u64, num_frames as u64, PACKED_HEAD_DIM as u64];
        let mut buf = vec![f16::from_f32(0.0); (dims[0] * dims[1] * dims[2]) as usize];
        for t in 0..num_frames {
            for c in 0..PACKED_HEAD_DIM {
                buf[t * PACKED_HEAD_DIM + c] = f16::from_f32(targets[t][c]);
            }
        }

        for overlap in [0.0, 0.25] {
            let wrapper = make_wrapper(&buf, dims);
            let list_ptr = extract_midi_events(wrapper, overlap, dpf as f64);
            assert!(!list_ptr.is_null());
            unsafe {
                let list = &*list_ptr;
                assert_eq!(list.length, 1);
                let slice = std::slice::from_raw_parts(list.ptr, list.length);
                assert_eq!(slice[0].attack_time, 2);
                assert_eq!(slice[0].note, 0);
                assert_eq!(slice[0].duration, 8);
                assert_eq!(slice[0].velocity, 76); // round(0.60 * 127), not 7
            }
            free_midi_events(list_ptr);
        }
    }

    #[test]
    fn extract_and_free_empty_events() {
        let dims = [1u64, 10, PACKED_HEAD_DIM as u64];
        let buf = vec![f16::from_f32(0.0); (10 * PACKED_HEAD_DIM) as usize];
        let list_ptr = extract_midi_events(make_wrapper(&buf, dims), 0.0, 0.02);
        assert!(!list_ptr.is_null());
        unsafe {
            assert_eq!((*list_ptr).length, 0);
        }
        free_midi_events(list_ptr);
    }

    #[test]
    fn null_and_unaligned_pointers_handled_safely() {
        let null_wrapper = MLMultiArrayWrapper3 {
            strides: [20 * PACKED_HEAD_DIM as u64, PACKED_HEAD_DIM as u64, 1],
            dims: [1, 20, PACKED_HEAD_DIM as u64],
            data: std::ptr::null(),
        };
        assert!(extract_midi_events(null_wrapper, 0.0, 0.02).is_null());

        let unaligned_wrapper = MLMultiArrayWrapper3 {
            strides: [20 * PACKED_HEAD_DIM as u64, PACKED_HEAD_DIM as u64, 1],
            dims: [1, 20, PACKED_HEAD_DIM as u64],
            data: 1usize as *const u8,
        };
        assert!(extract_midi_events(unaligned_wrapper, 0.0, 0.02).is_null());

        // Too few channels (including legacy 90-channel buffers) rejected safely
        let small_buf = vec![f16::from_f32(0.0); 20];
        let small_wrapper = make_wrapper(&small_buf, [1, 10, 2]);
        assert!(extract_midi_events(small_wrapper, 0.0, 0.02).is_null());

        let legacy_90_buf = vec![f16::from_f32(0.0); 10 * 90];
        let legacy_90_wrapper = make_wrapper(&legacy_90_buf, [1, 10, 90]);
        assert!(extract_midi_events(legacy_90_wrapper, 0.0, 0.02).is_null());

        free_midi_events(std::ptr::null_mut());
        free_transcription_result(std::ptr::null_mut());
        free_transcription_result_v3(std::ptr::null_mut());
    }

    #[test]
    fn extract_factored_v3_fractional_timestamps_custom_config_pedal_extend_and_tail_trim() {
        let dpf = 0.02f64;
        let num_frames = 60usize;
        let key_dims = [1u64, num_frames as u64, NUM_PIANO_KEYS as u64];
        let pedal_dims = [1u64, num_frames as u64, NUM_PEDAL_CHANNELS as u64];

        let mut onset_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let offset_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut frame_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut vel_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut pedal_buf = vec![f16::from_f32(0.0); num_frames * NUM_PEDAL_CHANNELS];

        let k = 39usize;
        // Asymmetric onset peak around frame 10 -> positive sub-frame shift (fractional timestamp)
        onset_buf[9 * NUM_PIANO_KEYS + k] = f16::from_f32(0.4);
        onset_buf[10 * NUM_PIANO_KEYS + k] = f16::from_f32(0.9);
        onset_buf[11 * NUM_PIANO_KEYS + k] = f16::from_f32(0.7);
        // Frame active on [10..25), with a 2-frame dip at frames 14..15 (survives min_gap_frames=3!)
        for t in 10..25 {
            frame_buf[t * NUM_PIANO_KEYS + k] = f16::from_f32(0.9);
            vel_buf[t * NUM_PIANO_KEYS + k] = f16::from_f32(0.8);
        }
        frame_buf[10 * NUM_PIANO_KEYS + k] = f16::from_f32(0.2);
        vel_buf[10 * NUM_PIANO_KEYS + k] = f16::from_f32(0.4);
        frame_buf[14 * NUM_PIANO_KEYS + k] = f16::from_f32(0.1);
        frame_buf[15 * NUM_PIANO_KEYS + k] = f16::from_f32(0.1);

        // High-confidence sustain pedal held over [8..40)
        pedal_buf[8 * NUM_PEDAL_CHANNELS + 0] = f16::from_f32(0.95);
        pedal_buf[40 * NUM_PEDAL_CHANNELS + 1] = f16::from_f32(0.95);
        for t in 8..40 {
            pedal_buf[t * NUM_PEDAL_CHANNELS + 2] = f16::from_f32(0.85);
        }

        // Phantom note in padded tail at frames 50..56 (should be trimmed when valid_frames = 45)
        let k_tail = 50usize;
        onset_buf[50 * NUM_PIANO_KEYS + k_tail] = f16::from_f32(0.95);
        for t in 50..56 {
            frame_buf[t * NUM_PIANO_KEYS + k_tail] = f16::from_f32(0.95);
            vel_buf[t * NUM_PIANO_KEYS + k_tail] = f16::from_f32(0.7);
        }

        // Verify default_decode_config_v3() mirrors unified DecodeConfig::default()
        let def_cfg = default_decode_config_v3();
        assert!((def_cfg.onset_threshold - 0.30).abs() < 1e-6);
        assert!((def_cfg.offset_threshold - 0.35).abs() < 1e-6);
        assert!((def_cfg.frame_threshold - 0.20).abs() < 1e-6);
        assert_eq!(def_cfg.min_gap_frames, 3);
        assert_eq!(def_cfg.velocity_readout_mode, VELOCITY_READOUT_PEAK);
        assert!((def_cfg.pedal_extend_threshold - 0.60).abs() < 1e-6);
        assert_eq!(def_cfg.valid_frames, 0);

        // 1. NULL config -> unified defaults (min_gap_frames=3, peak velocity, pedal_extend=0.60, no trim)
        let res_default = extract_factored_midi_events_v3(
            make_wrapper(&onset_buf, key_dims),
            make_wrapper(&offset_buf, key_dims),
            make_wrapper(&frame_buf, key_dims),
            make_wrapper(&vel_buf, key_dims),
            make_wrapper(&pedal_buf, pedal_dims),
            0.0,
            dpf,
            std::ptr::null(),
        );
        assert!(!res_default.is_null());
        unsafe {
            let res = &*res_default;
            assert_eq!(res.notes_length, 2); // key 39 + tail key 50
            let notes = std::slice::from_raw_parts(res.notes_ptr, res.notes_length);
            // Key 39 closes on 2-frame dip at frame 14, then default pedal_extend=0.80 extends to pedal release (0.80s)
            assert_eq!(notes[0].key, 39);
            assert!(notes[0].onset_sec > 0.20 && notes[0].onset_sec < 0.21); // fractional shift!
            assert!((notes[0].offset_sec - 0.80).abs() < 1e-3);
            assert_eq!(notes[0].velocity, 51); // peak vel[10]=0.4 -> round(0.4*127)=51
            assert_eq!(notes[1].key, 50); // untrimmed tail note present
        }
        free_transcription_result_v3(res_default);

        // 1b. Explicit raw config (min_gap_frames=0, pedal_extend_threshold=0.0 disables pedal extension)
        let mut raw_cfg = default_decode_config_v3();
        raw_cfg.min_gap_frames = 0;
        raw_cfg.pedal_extend_threshold = 0.0;
        let res_raw = extract_factored_midi_events_v3(
            make_wrapper(&onset_buf, key_dims),
            make_wrapper(&offset_buf, key_dims),
            make_wrapper(&frame_buf, key_dims),
            make_wrapper(&vel_buf, key_dims),
            make_wrapper(&pedal_buf, pedal_dims),
            0.0,
            dpf,
            &raw_cfg as *const CDecodeConfig,
        );
        assert!(!res_raw.is_null());
        unsafe {
            let res = &*res_raw;
            assert_eq!(res.notes_length, 2);
            let notes = std::slice::from_raw_parts(res.notes_ptr, res.notes_length);
            assert_eq!(notes[0].key, 39);
            assert!((notes[0].offset_sec - 0.28).abs() < 1e-4);
            assert_eq!(notes[0].velocity, 51);
        }
        free_transcription_result_v3(res_raw);

        // 2. Custom v3 config: min_gap_frames=3, attack_window, pedal_extend=0.60, valid_frames=45
        let mut cfg = default_decode_config_v3();
        cfg.min_gap_frames = 3;
        cfg.velocity_readout_mode = VELOCITY_READOUT_ATTACK_WINDOW;
        cfg.pedal_extend_threshold = 0.60;
        cfg.valid_frames = 45;

        let res_v3 = extract_factored_midi_events_v3(
            make_wrapper(&onset_buf, key_dims),
            make_wrapper(&offset_buf, key_dims),
            make_wrapper(&frame_buf, key_dims),
            make_wrapper(&vel_buf, key_dims),
            make_wrapper(&pedal_buf, pedal_dims),
            0.0,
            dpf,
            &cfg as *const CDecodeConfig,
        );
        assert!(!res_v3.is_null());
        unsafe {
            let res = &*res_v3;
            assert_eq!(res.notes_length, 1); // tail note trimmed out by valid_frames=45!
            let notes = std::slice::from_raw_parts(res.notes_ptr, res.notes_length);
            assert_eq!(notes[0].key, 39);
            assert!(notes[0].onset_sec > 0.20 && notes[0].onset_sec < 0.21);
            // Extended from frame 25 (0.50s) to pedal release at frame 40 (0.80s)
            assert!((notes[0].offset_sec - 0.80).abs() < 1e-3);
            // Attack-window weighted velocity over f16-quantized [10, 11, 12] (~0.76 -> 96 or 97)
            let w0 = f16::from_f32(0.2).to_f32() as f64;
            let v0 = f16::from_f32(0.4).to_f32() as f64;
            let w1 = f16::from_f32(0.9).to_f32() as f64;
            let v1 = f16::from_f32(0.8).to_f32() as f64;
            let expected_vel_norm = ((w0 * v0 + w1 * v1 + w1 * v1) / (w0 + w1 + w1)) as f32;
            assert_eq!(notes[0].velocity, crate::common::velocity_norm_to_midi(expected_vel_norm));

            assert_eq!(res.pedals_length, 1);
            let pedals = std::slice::from_raw_parts(res.pedals_ptr, res.pedals_length);
            assert!((pedals[0].onset_sec - 0.16).abs() < 1e-3);
            assert!((pedals[0].offset_sec - 0.80).abs() < 1e-3);
        }
        free_transcription_result_v3(res_v3);
    }

    #[test]
    fn extract_factored_v3_rejects_invalid_configs_and_null_inputs() {
        let key_dims = [1u64, 10, NUM_PIANO_KEYS as u64];
        let pedal_dims = [1u64, 10, NUM_PEDAL_CHANNELS as u64];
        let key_buf = vec![f16::from_f32(0.0); 10 * NUM_PIANO_KEYS];
        let pedal_buf = vec![f16::from_f32(0.0); 10 * NUM_PEDAL_CHANNELS];
        let w_key = || make_wrapper(&key_buf, key_dims);
        let w_ped = || make_wrapper(&pedal_buf, pedal_dims);

        // Null tensor wrapper
        let null_w = MLMultiArrayWrapper3 {
            strides: [10 * NUM_PIANO_KEYS as u64, NUM_PIANO_KEYS as u64, 1],
            dims: key_dims,
            data: std::ptr::null(),
        };
        assert!(extract_factored_midi_events_v3(null_w, w_key(), w_key(), w_key(), w_ped(), 0.0, 0.02, std::ptr::null()).is_null());

        // Invalid threshold / mode / pedal_extend_threshold / dpf / overlap
        let mut bad_thr = default_decode_config_v3();
        bad_thr.onset_threshold = 0.0;
        assert!(extract_factored_midi_events_v3(w_key(), w_key(), w_key(), w_key(), w_ped(), 0.0, 0.02, &bad_thr).is_null());

        let mut bad_mode = default_decode_config_v3();
        bad_mode.velocity_readout_mode = 99;
        assert!(extract_factored_midi_events_v3(w_key(), w_key(), w_key(), w_key(), w_ped(), 0.0, 0.02, &bad_mode).is_null());

        let mut bad_ped_ext = default_decode_config_v3();
        bad_ped_ext.pedal_extend_threshold = 1.0;
        assert!(extract_factored_midi_events_v3(w_key(), w_key(), w_key(), w_key(), w_ped(), 0.0, 0.02, &bad_ped_ext).is_null());

        let mut nan_ped_ext = default_decode_config_v3();
        nan_ped_ext.pedal_extend_threshold = f32::NAN;
        assert!(extract_factored_midi_events_v3(w_key(), w_key(), w_key(), w_key(), w_ped(), 0.0, 0.02, &nan_ped_ext).is_null());

        assert!(extract_factored_midi_events_v3(w_key(), w_key(), w_key(), w_key(), w_ped(), 0.0, 0.0, std::ptr::null()).is_null());
        assert!(extract_factored_midi_events_v3(w_key(), w_key(), w_key(), w_key(), w_ped(), -0.1, 0.02, std::ptr::null()).is_null());

        // Regression (P1 #1): negative (high-bit u64) strides, dim-product overflow, and byte-span overflow
        let neg_stride_w = MLMultiArrayWrapper3 {
            strides: [u64::MAX, NUM_PIANO_KEYS as u64, 1],
            dims: key_dims,
            data: key_buf.as_ptr() as *const u8,
        };
        assert!(neg_stride_w.try_view::<f16>().is_none());
        assert!(extract_factored_midi_events_v3(neg_stride_w, w_key(), w_key(), w_key(), w_ped(), 0.0, 0.02, std::ptr::null()).is_null());

        let dim_overflow_w = || MLMultiArrayWrapper3 {
            strides: [1, 1, 1],
            dims: [u64::MAX / 2, 4, NUM_PIANO_KEYS as u64],
            data: key_buf.as_ptr() as *const u8,
        };
        assert!(dim_overflow_w().try_view::<f16>().is_none());
        assert!(extract_factored_midi_events_v3(dim_overflow_w(), dim_overflow_w(), dim_overflow_w(), dim_overflow_w(), w_ped(), 0.0, 0.02, std::ptr::null()).is_null());

        let span_overflow_w = MLMultiArrayWrapper3 {
            strides: [(isize::MAX as u64) / 2, NUM_PIANO_KEYS as u64, 1],
            dims: [3, 10, NUM_PIANO_KEYS as u64],
            data: key_buf.as_ptr() as *const u8,
        };
        assert!(span_overflow_w.try_view::<f16>().is_none());
        assert!(extract_midi_events(
            MLMultiArrayWrapper3 {
                strides: [(isize::MAX as u64) / 2, PACKED_HEAD_DIM as u64, 1],
                dims: [3, 10, PACKED_HEAD_DIM as u64],
                data: key_buf.as_ptr() as *const u8,
            },
            0.0,
            0.02,
        ).is_null());

        // Malformed non-null pedal wrapper is rejected cleanly
        let bad_pedal_w = MLMultiArrayWrapper3 {
            strides: [u64::MAX, NUM_PEDAL_CHANNELS as u64, 1],
            dims: pedal_dims,
            data: pedal_buf.as_ptr() as *const u8,
        };
        assert!(extract_factored_midi_events_v3(w_key(), w_key(), w_key(), w_key(), bad_pedal_w, 0.0, 0.02, std::ptr::null()).is_null());

        // Unaligned pointer to free_transcription_result_v3 is safely ignored
        free_transcription_result_v3(1usize as *mut TranscriptionResultV3);
    }

    #[test]
    fn api_version_reports_v3() {
        assert_eq!(modelutil_api_version(), 3);
        assert_eq!(modelutil_api_version(), MODELUTIL_API_VERSION);
    }

    #[test]
    fn extract_factored_v3_null_and_default_config_match_on_f32_boundary_blend() {
        // 2 windows of 10 frames with 5-frame overlap (0.10s @ 0.02s/frame):
        // At overlap frame 2 (blend = 2/5), blending representable f16 values
        // 0.35009765625 and 0.349853515625 produces exact f32 0.3499999940395355 (= 0.35_f32).
        // Both NULL and &default_decode_config_v3() must produce identical results.
        let dpf = 0.02f64;
        let overlap = 0.10f64;
        let num_windows = 2usize;
        let fpw = 10usize;
        let k = 39usize;

        let key_dims = [num_windows as u64, fpw as u64, NUM_PIANO_KEYS as u64];
        let pedal_dims = [num_windows as u64, fpw as u64, NUM_PEDAL_CHANNELS as u64];
        let mut onset_buf = vec![f16::from_f32(0.0); num_windows * fpw * NUM_PIANO_KEYS];
        let offset_buf = vec![f16::from_f32(0.0); num_windows * fpw * NUM_PIANO_KEYS];
        let mut frame_buf = vec![f16::from_f32(0.0); num_windows * fpw * NUM_PIANO_KEYS];
        let mut vel_buf = vec![f16::from_f32(0.0); num_windows * fpw * NUM_PIANO_KEYS];
        let pedal_buf = vec![f16::from_f32(0.0); num_windows * fpw * NUM_PEDAL_CHANNELS];

        // Onset at global frame 2 (window 0, frame 2)
        onset_buf[2 * NUM_PIANO_KEYS + k] = f16::from_f32(0.95);
        for f in 2..fpw {
            frame_buf[f * NUM_PIANO_KEYS + k] = f16::from_f32(0.90);
            vel_buf[f * NUM_PIANO_KEYS + k] = f16::from_f32(0.75);
        }
        // Overlap region is global frames 5..10 (win 0 frames 5..10, win 1 frames 0..5).
        // Put the f16 boundary blend at global frames 6, 7, 8 (win 0 frames 6..8, win 1 frames 1..3)
        // so min_gap_frames=3 triggers if and only if threshold > 0.20_f32!
        let f16_hi = f16::from_f32(0.2000732421875);
        let f16_lo = f16::from_f32(0.199951171875);
        frame_buf[6 * NUM_PIANO_KEYS + k] = f16_hi;
        frame_buf[7 * NUM_PIANO_KEYS + k] = f16_hi;
        frame_buf[8 * NUM_PIANO_KEYS + k] = f16_hi;
        for f in 0..7 {
            frame_buf[(fpw + f) * NUM_PIANO_KEYS + k] = f16::from_f32(0.90);
            vel_buf[(fpw + f) * NUM_PIANO_KEYS + k] = f16::from_f32(0.75);
        }
        frame_buf[(fpw + 1) * NUM_PIANO_KEYS + k] = f16_lo;
        frame_buf[(fpw + 2) * NUM_PIANO_KEYS + k] = f16_lo;
        frame_buf[(fpw + 3) * NUM_PIANO_KEYS + k] = f16_lo;

        let def_cfg = default_decode_config_v3();
        let res_null = extract_factored_midi_events_v3(
            make_wrapper(&onset_buf, key_dims),
            make_wrapper(&offset_buf, key_dims),
            make_wrapper(&frame_buf, key_dims),
            make_wrapper(&vel_buf, key_dims),
            make_wrapper(&pedal_buf, pedal_dims),
            overlap,
            dpf,
            std::ptr::null(),
        );
        let res_def = extract_factored_midi_events_v3(
            make_wrapper(&onset_buf, key_dims),
            make_wrapper(&offset_buf, key_dims),
            make_wrapper(&frame_buf, key_dims),
            make_wrapper(&vel_buf, key_dims),
            make_wrapper(&pedal_buf, pedal_dims),
            overlap,
            dpf,
            &def_cfg as *const CDecodeConfig,
        );
        assert!(!res_null.is_null() && !res_def.is_null());
        unsafe {
            let rn = &*res_null;
            let rd = &*res_def;
            let n_slice = std::slice::from_raw_parts(rn.notes_ptr, rn.notes_length);
            let d_slice = std::slice::from_raw_parts(rd.notes_ptr, rd.notes_length);
            assert_eq!(n_slice, d_slice);
            assert_eq!(n_slice.len(), 1);
            let p_null = std::slice::from_raw_parts(rn.pedals_ptr, rn.pedals_length);
            let p_def = std::slice::from_raw_parts(rd.pedals_ptr, rd.pedals_length);
            assert_eq!(p_null, p_def);
        }
        free_transcription_result_v3(res_null);
        free_transcription_result_v3(res_def);
    }
}
