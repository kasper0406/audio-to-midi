//! C FFI bindings for iOS / CoreML post-processing (C API Version 4).
//!
//! Exports a single unified v4 C API under versioned symbol names so stale v2/v3 clients fail
//! safely at link time rather than misinterpreting ABI layouts:
//! - `modelutil_api_version()` -> `4` (runtime ABI check)
//! - `default_decode_config_v4()` -> `CDecodeConfigV4` initialized with exact `f64` defaults
//! - `extract_factored_midi_events_v4(...)` -> `*mut TranscriptionResultV4` with hop-aligned
//!   stitching, optional `valid_frames` tail trimming, offset-confirmation hysteresis, sustain-pedal
//!   extension, and exact `f64` fractional-second `TimedMidiEventV4` / `TimedPedalEventV4` slices
//! - `free_transcription_result_v4(ptr)` -> releases a `TranscriptionResultV4`

use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};

use half::f16;
use ndarray::{ArrayView, Dim, Ix, ShapeBuilder};

use crate::common::{
    compute_hop_aligned_window_starts, try_stitch_probs_with_starts, DecodeConfig, VelocityReadout,
    NUM_PEDAL_CHANNELS, NUM_PIANO_KEYS,
};

/// Current C FFI ABI version implemented by `modelutil`.
pub const MODELUTIL_API_VERSION: u32 = 4;

/// C ABI velocity readout mode: read velocity directly at the onset peak frame (`vel[t]`).
pub const VELOCITY_READOUT_PEAK: u32 = 0;
/// C ABI velocity readout mode: frame-weighted mean over `[t, min(t+2, end_frame - 1)]`.
pub const VELOCITY_READOUT_ATTACK_WINDOW: u32 = 1;

/// Return the C FFI ABI version implemented by this library (`4`).
#[no_mangle]
pub extern "C" fn modelutil_api_version() -> u32 {
    MODELUTIL_API_VERSION
}

/// Non-owning descriptor for a 3D CoreML `MLMultiArray` buffer of `f16` elements.
///
/// # C Buffer Contract
/// - `dims` are element counts `[num_windows, frames_per_window, channels]`.
/// - `strides` are non-negative element strides (NOT byte strides) for each axis.
/// - Whenever all `dims[i] > 0`, `data` must be non-null, aligned to `alignof(uint16_t)` (2 bytes),
///   and valid for immutable reads across the entire addressed element span
///   `0..=(sum_i (dims[i] - 1) * strides[i])` for the full duration of the FFI call.
#[repr(C)]
pub struct MLMultiArrayWrapper3 {
    pub strides: [u64; 3],
    pub dims: [u64; 3],
    pub data: *const u8,
}

impl MLMultiArrayWrapper3 {
    /// Validate pointer alignment, checked dimension/stride conversion (`usize::try_from`),
    /// checked shape/non-zero-axis products, checked max element offset, and checked byte span
    /// (`<= isize::MAX`) before constructing an `ndarray::ArrayView`.
    ///
    /// # Safety
    /// When all `self.dims[i] > 0`, the caller must guarantee that `self.data` points to a valid,
    /// properly initialized allocation of `T` covering the full strided span for at least `'a`.
    pub unsafe fn try_view<'a, T>(&self) -> Option<ArrayView<'a, T, Dim<[Ix; 3]>>> {
        if self.data.is_null() {
            return None;
        }
        let align = std::mem::align_of::<T>();
        let addr = self.data as usize;
        if align > 1 && addr % align != 0 {
            return None;
        }

        let mut dims = [0usize; 3];
        let mut strides = [0usize; 3];
        let max_isize = isize::MAX as usize;
        for i in 0..3 {
            let d = usize::try_from(self.dims[i]).ok()?;
            let s = usize::try_from(self.strides[i]).ok()?;
            if d > max_isize || s > max_isize {
                return None;
            }
            dims[i] = d;
            strides[i] = s;
        }

        let mut total_elems: usize = 1;
        let mut nonzero_prod: usize = 1;
        for &d in &dims {
            total_elems = total_elems.checked_mul(d)?;
            if d > 0 {
                nonzero_prod = nonzero_prod.checked_mul(d)?;
            }
        }
        if total_elems > max_isize || nonzero_prod > max_isize {
            return None;
        }

        if total_elems == 0 {
            // Empty view: return a safe empty slice without dereferencing `self.data` or relying
            // on arbitrary caller strides.
            return ArrayView::from_shape(Dim(dims), &[]).ok();
        }

        let mut max_offset: usize = 0;
        for i in 0..3 {
            let dim_span = (dims[i] - 1).checked_mul(strides[i])?;
            max_offset = max_offset.checked_add(dim_span)?;
        }
        let elem_span = max_offset.checked_add(1)?;
        let byte_span = elem_span.checked_mul(std::mem::size_of::<T>())?;
        if byte_span > max_isize {
            return None;
        }
        addr.checked_add(byte_span)?;

        let shape = Dim(dims).strides(Dim(strides));
        Some(ArrayView::from_shape_ptr(shape, self.data as *const T))
    }
}

/// Configurable v4 decoder parameters using exact `f64` thresholds matching Python/PyO3.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CDecodeConfigV4 {
    pub onset_threshold: f64,
    pub offset_threshold: f64,
    pub frame_threshold: f64,
    pub pedal_onset_threshold: f64,
    pub pedal_offset_threshold: f64,
    pub pedal_frame_threshold: f64,
    /// Sustain-pedal extension frame threshold in `(0.0, 1.0)`; `<= 0.0` disables pedal extension.
    pub pedal_extend_threshold: f64,
    /// Offset-confirmation frame threshold in `(0.0, 1.0)`; `<= 0.0` disables offset hysteresis.
    pub offset_confirm_frame_threshold: f64,
    /// Optional valid stitched frame count for tail trimming; `0` disables trimming.
    pub valid_frames: u64,
    pub min_gap_frames: u32,
    /// `0` = `VELOCITY_READOUT_PEAK`, `1` = `VELOCITY_READOUT_ATTACK_WINDOW`.
    pub velocity_readout_mode: u32,
    /// Lookahead frames after an offset peak to confirm sustained frame activity; `0` disables hysteresis.
    pub offset_confirm_frames: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedMidiEventV4 {
    pub onset_sec: f64,
    pub offset_sec: f64,
    /// Piano key index in 0..88 (MIDI note = key + 21).
    pub key: u8,
    /// Decoded MIDI velocity in 1..=127.
    pub velocity: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedPedalEventV4 {
    pub onset_sec: f64,
    pub offset_sec: f64,
}

#[repr(C)]
pub struct TranscriptionResultV4 {
    pub notes_ptr: *mut TimedMidiEventV4,
    pub notes_length: usize,
    pub _notes_capacity: usize,
    pub pedals_ptr: *mut TimedPedalEventV4,
    pub pedals_length: usize,
    pub _pedals_capacity: usize,
}

/// Return a `CDecodeConfigV4` initialized with the unified default decoder settings.
#[no_mangle]
pub extern "C" fn default_decode_config_v4() -> CDecodeConfigV4 {
    let d = DecodeConfig::default();
    CDecodeConfigV4 {
        onset_threshold: d.onset_threshold,
        offset_threshold: d.offset_threshold,
        frame_threshold: d.frame_threshold,
        pedal_onset_threshold: d.pedal_onset_threshold,
        pedal_offset_threshold: d.pedal_offset_threshold,
        pedal_frame_threshold: d.pedal_frame_threshold,
        pedal_extend_threshold: d.pedal_extend_threshold.unwrap_or(0.0),
        offset_confirm_frame_threshold: d.offset_confirm_frame_threshold.unwrap_or(0.0),
        valid_frames: 0,
        min_gap_frames: d.min_gap_frames as u32,
        velocity_readout_mode: match d.velocity_readout {
            VelocityReadout::Peak => VELOCITY_READOUT_PEAK,
            VelocityReadout::AttackWindow => VELOCITY_READOUT_ATTACK_WINDOW,
        },
        offset_confirm_frames: d.offset_confirm_frames as u32,
    }
}

fn validate_c_f64_threshold(val: f64) -> Option<f64> {
    if val.is_finite() && val > 0.0 && val < 1.0 {
        Some(val)
    } else {
        None
    }
}

fn validate_optional_c_f64_threshold(val: f64) -> Option<Option<f64>> {
    if !val.is_finite() || val >= 1.0 {
        return None;
    }
    if val <= 0.0 {
        Some(None)
    } else {
        Some(Some(validate_c_f64_threshold(val)?))
    }
}

fn parse_c_decode_config_value(cfg: CDecodeConfigV4) -> Option<(DecodeConfig, Option<usize>)> {
    let velocity_readout = match cfg.velocity_readout_mode {
        VELOCITY_READOUT_PEAK => VelocityReadout::Peak,
        VELOCITY_READOUT_ATTACK_WINDOW => VelocityReadout::AttackWindow,
        _ => return None,
    };
    let pedal_extend_threshold = validate_optional_c_f64_threshold(cfg.pedal_extend_threshold)?;
    let offset_confirm_frame_threshold =
        validate_optional_c_f64_threshold(cfg.offset_confirm_frame_threshold)?;
    let decode_cfg = DecodeConfig {
        onset_threshold: validate_c_f64_threshold(cfg.onset_threshold)?,
        offset_threshold: validate_c_f64_threshold(cfg.offset_threshold)?,
        frame_threshold: validate_c_f64_threshold(cfg.frame_threshold)?,
        pedal_onset_threshold: validate_c_f64_threshold(cfg.pedal_onset_threshold)?,
        pedal_offset_threshold: validate_c_f64_threshold(cfg.pedal_offset_threshold)?,
        pedal_frame_threshold: validate_c_f64_threshold(cfg.pedal_frame_threshold)?,
        min_gap_frames: cfg.min_gap_frames as usize,
        velocity_readout,
        pedal_extend_threshold,
        offset_confirm_frame_threshold,
        offset_confirm_frames: cfg.offset_confirm_frames as usize,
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

unsafe fn parse_c_decode_config(
    config: *const CDecodeConfigV4,
) -> Option<(DecodeConfig, Option<usize>)> {
    if config.is_null() {
        return parse_c_decode_config_value(default_decode_config_v4());
    }
    if (config as usize) % std::mem::align_of::<CDecodeConfigV4>() != 0 {
        return None;
    }
    parse_c_decode_config_value(*config)
}

/// C API v4 entrypoint: decode factored 5-head CoreML outputs (`onset`, `offset`, `frame`,
/// `velocity`, `pedal`), each of shape `(num_windows, frames_per_window, C)` in `f16`
/// (`C = 88` for key heads, `C = 3` for sustain pedal `[onset, offset, frame]`, or
/// `pedal.data == NULL` when omitted).
///
/// Pass `config = NULL` to use `default_decode_config_v4()` without tail trimming.
///
/// # Safety & C Ownership Contract
/// - All non-empty `MLMultiArrayWrapper3` buffers must satisfy the `MLMultiArrayWrapper3` buffer
///   validity contract for the duration of this call.
/// - If `config` is non-null, it must be aligned and point to a valid `CDecodeConfigV4`.
/// - The caller owns the returned `TranscriptionResultV4` pointer and must release it at most once
///   by passing the unmodified original pointer to `free_transcription_result_v4` without mutating
///   its pointer/length/capacity ownership fields.
#[no_mangle]
pub unsafe extern "C" fn extract_factored_midi_events_v4(
    onset: MLMultiArrayWrapper3,
    offset: MLMultiArrayWrapper3,
    frame: MLMultiArrayWrapper3,
    velocity: MLMultiArrayWrapper3,
    pedal: MLMultiArrayWrapper3,
    overlap: f64,
    duration_per_frame: f64,
    config: *const CDecodeConfigV4,
) -> *mut TranscriptionResultV4 {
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
                .map(|n| TimedMidiEventV4 {
                    onset_sec: n.onset_time_frames * duration_per_frame,
                    offset_sec: n.offset_time_frames * duration_per_frame,
                    key: n.key,
                    velocity: n.velocity,
                })
                .collect::<Vec<TimedMidiEventV4>>(),
        );
        let mut pedals = ManuallyDrop::new(
            decoded
                .pedals
                .into_iter()
                .map(|p| TimedPedalEventV4 {
                    onset_sec: p.onset_time_frames * duration_per_frame,
                    offset_sec: p.offset_time_frames * duration_per_frame,
                })
                .collect::<Vec<TimedPedalEventV4>>(),
        );

        Box::into_raw(Box::new(TranscriptionResultV4 {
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

/// Release a `TranscriptionResultV4` returned by `extract_factored_midi_events_v4`.
///
/// # Safety & C Ownership Contract
/// - Pass `NULL` (no-op) or the exact pointer returned by `extract_factored_midi_events_v4`.
/// - Pass each non-null pointer at most once (double-free is undefined behavior).
/// - Do not mutate `notes_ptr`, `notes_length`, `_notes_capacity`, `pedals_ptr`,
///   `pedals_length`, or `_pedals_capacity` before freeing.
#[no_mangle]
pub unsafe extern "C" fn free_transcription_result_v4(ptr: *mut TranscriptionResultV4) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || (ptr as usize) % std::mem::align_of::<TranscriptionResultV4>() != 0 {
            return;
        }
        let res = Box::from_raw(ptr);
        if !res.notes_ptr.is_null()
            && (res.notes_ptr as usize) % std::mem::align_of::<TimedMidiEventV4>() == 0
            && res.notes_length <= res._notes_capacity
        {
            drop(Vec::from_raw_parts(
                res.notes_ptr,
                res.notes_length,
                res._notes_capacity,
            ));
        }
        if !res.pedals_ptr.is_null()
            && (res.pedals_ptr as usize) % std::mem::align_of::<TimedPedalEventV4>() == 0
            && res.pedals_length <= res._pedals_capacity
        {
            drop(Vec::from_raw_parts(
                res.pedals_ptr,
                res.pedals_length,
                res._pedals_capacity,
            ));
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_wrapper(buf: &[f16], dims: [u64; 3]) -> MLMultiArrayWrapper3 {
        let strides = [dims[1] * dims[2], dims[2], 1];
        MLMultiArrayWrapper3 {
            strides,
            dims,
            data: buf.as_ptr() as *const u8,
        }
    }

    #[test]
    fn extract_factored_v4_fractional_timestamps_hysteresis_pedal_extend_and_tail_trim() {
        let dpf = 0.02f64;
        let num_frames = 60usize;
        let key_dims = [1u64, num_frames as u64, NUM_PIANO_KEYS as u64];
        let pedal_dims = [1u64, num_frames as u64, NUM_PEDAL_CHANNELS as u64];

        let mut onset_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut offset_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut frame_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut vel_buf = vec![f16::from_f32(0.0); num_frames * NUM_PIANO_KEYS];
        let mut pedal_buf = vec![f16::from_f32(0.0); num_frames * NUM_PEDAL_CHANNELS];

        let k = 39usize;
        onset_buf[9 * NUM_PIANO_KEYS + k] = f16::from_f32(0.4);
        onset_buf[10 * NUM_PIANO_KEYS + k] = f16::from_f32(0.9);
        onset_buf[11 * NUM_PIANO_KEYS + k] = f16::from_f32(0.7);
        for t in 10..25 {
            frame_buf[t * NUM_PIANO_KEYS + k] = f16::from_f32(0.9);
            vel_buf[t * NUM_PIANO_KEYS + k] = f16::from_f32(0.8);
        }
        frame_buf[10 * NUM_PIANO_KEYS + k] = f16::from_f32(0.2);
        vel_buf[10 * NUM_PIANO_KEYS + k] = f16::from_f32(0.4);
        frame_buf[14 * NUM_PIANO_KEYS + k] = f16::from_f32(0.1);
        frame_buf[15 * NUM_PIANO_KEYS + k] = f16::from_f32(0.1);
        offset_buf[18 * NUM_PIANO_KEYS + k] = f16::from_f32(0.85); // spurious mid-note offset blip

        pedal_buf[8 * NUM_PEDAL_CHANNELS + 0] = f16::from_f32(0.95);
        pedal_buf[40 * NUM_PEDAL_CHANNELS + 1] = f16::from_f32(0.95);
        for t in 8..40 {
            pedal_buf[t * NUM_PEDAL_CHANNELS + 2] = f16::from_f32(0.85);
        }

        let k_tail = 50usize;
        onset_buf[50 * NUM_PIANO_KEYS + k_tail] = f16::from_f32(0.95);
        for t in 50..56 {
            frame_buf[t * NUM_PIANO_KEYS + k_tail] = f16::from_f32(0.95);
            vel_buf[t * NUM_PIANO_KEYS + k_tail] = f16::from_f32(0.7);
        }

        // Verify default_decode_config_v4() matches exact f64 DecodeConfig::default()
        let def_cfg = default_decode_config_v4();
        assert_eq!(def_cfg.onset_threshold, 0.4);
        assert_eq!(def_cfg.offset_threshold, 0.35);
        assert_eq!(def_cfg.frame_threshold, 0.2);
        assert_eq!(def_cfg.min_gap_frames, 3);
        assert_eq!(def_cfg.velocity_readout_mode, VELOCITY_READOUT_PEAK);
        assert_eq!(def_cfg.pedal_extend_threshold, 0.6);
        assert_eq!(def_cfg.offset_confirm_frame_threshold, 0.4);
        assert_eq!(def_cfg.offset_confirm_frames, 3);
        assert_eq!(def_cfg.valid_frames, 0);

        unsafe {
            // 1. NULL config -> unified defaults
            let res_default = extract_factored_midi_events_v4(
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
            let res = &*res_default;
            assert_eq!(res.notes_length, 2);
            let notes = std::slice::from_raw_parts(res.notes_ptr, res.notes_length);
            assert_eq!(notes[0].key, 39);
            assert!(notes[0].onset_sec > 0.20 && notes[0].onset_sec < 0.21);
            assert!((notes[0].offset_sec - 0.80).abs() < 1e-3);
            assert_eq!(notes[0].velocity, 51);
            assert_eq!(notes[1].key, 50);
            free_transcription_result_v4(res_default);

            // 1b. With pedal_extend=0.0, hysteresis suppresses spurious offset at frame 18 -> 0.50s;
            //     disabling hysteresis closes at frame 18 -> 0.36s.
            let mut hyst_noped = default_decode_config_v4();
            hyst_noped.pedal_extend_threshold = 0.0;
            let res_hyst = extract_factored_midi_events_v4(
                make_wrapper(&onset_buf, key_dims),
                make_wrapper(&offset_buf, key_dims),
                make_wrapper(&frame_buf, key_dims),
                make_wrapper(&vel_buf, key_dims),
                make_wrapper(&pedal_buf, pedal_dims),
                0.0,
                dpf,
                &hyst_noped as *const CDecodeConfigV4,
            );
            assert!(!res_hyst.is_null());
            let notes = std::slice::from_raw_parts((*res_hyst).notes_ptr, (*res_hyst).notes_length);
            assert!((notes[0].offset_sec - 0.50).abs() < 1e-4);
            free_transcription_result_v4(res_hyst);

            let mut no_hyst = hyst_noped;
            no_hyst.offset_confirm_frame_threshold = 0.0;
            let res_nohyst = extract_factored_midi_events_v4(
                make_wrapper(&onset_buf, key_dims),
                make_wrapper(&offset_buf, key_dims),
                make_wrapper(&frame_buf, key_dims),
                make_wrapper(&vel_buf, key_dims),
                make_wrapper(&pedal_buf, pedal_dims),
                0.0,
                dpf,
                &no_hyst as *const CDecodeConfigV4,
            );
            assert!(!res_nohyst.is_null());
            let notes =
                std::slice::from_raw_parts((*res_nohyst).notes_ptr, (*res_nohyst).notes_length);
            assert!((notes[0].offset_sec - 0.36).abs() < 1e-4);
            free_transcription_result_v4(res_nohyst);

            // 2. Custom config: attack_window + valid_frames=45 tail trim
            let mut cfg = default_decode_config_v4();
            cfg.velocity_readout_mode = VELOCITY_READOUT_ATTACK_WINDOW;
            cfg.valid_frames = 45;
            let res_custom = extract_factored_midi_events_v4(
                make_wrapper(&onset_buf, key_dims),
                make_wrapper(&offset_buf, key_dims),
                make_wrapper(&frame_buf, key_dims),
                make_wrapper(&vel_buf, key_dims),
                make_wrapper(&pedal_buf, pedal_dims),
                0.0,
                dpf,
                &cfg as *const CDecodeConfigV4,
            );
            assert!(!res_custom.is_null());
            let res = &*res_custom;
            assert_eq!(res.notes_length, 1);
            let notes = std::slice::from_raw_parts(res.notes_ptr, res.notes_length);
            assert_eq!(notes[0].key, 39);
            assert!((notes[0].offset_sec - 0.80).abs() < 1e-3);
            let w0 = f16::from_f32(0.2).to_f32() as f64;
            let v0 = f16::from_f32(0.4).to_f32() as f64;
            let w1 = f16::from_f32(0.9).to_f32() as f64;
            let v1 = f16::from_f32(0.8).to_f32() as f64;
            let expected_vel_norm = ((w0 * v0 + w1 * v1 + w1 * v1) / (w0 + w1 + w1)) as f32;
            assert_eq!(
                notes[0].velocity,
                crate::common::velocity_norm_to_midi(expected_vel_norm)
            );
            assert_eq!(res.pedals_length, 1);
            let pedals = std::slice::from_raw_parts(res.pedals_ptr, res.pedals_length);
            assert!((pedals[0].onset_sec - 0.16).abs() < 1e-3);
            assert!((pedals[0].offset_sec - 0.80).abs() < 1e-3);
            free_transcription_result_v4(res_custom);
        }
    }

    #[test]
    fn extract_factored_v4_rejects_invalid_configs_null_and_zero_axis_overflow() {
        let key_dims = [1u64, 10, NUM_PIANO_KEYS as u64];
        let pedal_dims = [1u64, 10, NUM_PEDAL_CHANNELS as u64];
        let key_buf = vec![f16::from_f32(0.0); 10 * NUM_PIANO_KEYS];
        let pedal_buf = vec![f16::from_f32(0.0); 10 * NUM_PEDAL_CHANNELS];
        let w_key = || make_wrapper(&key_buf, key_dims);
        let w_ped = || make_wrapper(&pedal_buf, pedal_dims);

        unsafe {
            let null_w = MLMultiArrayWrapper3 {
                strides: [10 * NUM_PIANO_KEYS as u64, NUM_PIANO_KEYS as u64, 1],
                dims: key_dims,
                data: std::ptr::null(),
            };
            assert!(extract_factored_midi_events_v4(
                null_w,
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                0.0,
                0.02,
                std::ptr::null()
            )
            .is_null());

            let mut bad_thr = default_decode_config_v4();
            bad_thr.onset_threshold = 0.0;
            assert!(extract_factored_midi_events_v4(
                w_key(),
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                0.0,
                0.02,
                &bad_thr
            )
            .is_null());

            let mut bad_mode = default_decode_config_v4();
            bad_mode.velocity_readout_mode = 99;
            assert!(extract_factored_midi_events_v4(
                w_key(),
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                0.0,
                0.02,
                &bad_mode
            )
            .is_null());

            let mut bad_ped_ext = default_decode_config_v4();
            bad_ped_ext.pedal_extend_threshold = 1.0;
            assert!(extract_factored_midi_events_v4(
                w_key(),
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                0.0,
                0.02,
                &bad_ped_ext
            )
            .is_null());

            let mut nan_ped_ext = default_decode_config_v4();
            nan_ped_ext.pedal_extend_threshold = f64::NAN;
            assert!(extract_factored_midi_events_v4(
                w_key(),
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                0.0,
                0.02,
                &nan_ped_ext
            )
            .is_null());

            let mut bad_confirm = default_decode_config_v4();
            bad_confirm.offset_confirm_frame_threshold = 1.0;
            assert!(extract_factored_midi_events_v4(
                w_key(),
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                0.0,
                0.02,
                &bad_confirm
            )
            .is_null());

            let mut nan_confirm = default_decode_config_v4();
            nan_confirm.offset_confirm_frame_threshold = f64::NAN;
            assert!(extract_factored_midi_events_v4(
                w_key(),
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                0.0,
                0.02,
                &nan_confirm
            )
            .is_null());

            assert!(extract_factored_midi_events_v4(
                w_key(),
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                0.0,
                0.0,
                std::ptr::null()
            )
            .is_null());
            assert!(extract_factored_midi_events_v4(
                w_key(),
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                -0.1,
                0.02,
                std::ptr::null()
            )
            .is_null());

            let neg_stride_w = MLMultiArrayWrapper3 {
                strides: [u64::MAX, NUM_PIANO_KEYS as u64, 1],
                dims: key_dims,
                data: key_buf.as_ptr() as *const u8,
            };
            assert!(neg_stride_w.try_view::<f16>().is_none());
            assert!(extract_factored_midi_events_v4(
                neg_stride_w,
                w_key(),
                w_key(),
                w_key(),
                w_ped(),
                0.0,
                0.02,
                std::ptr::null()
            )
            .is_null());

            let dim_overflow_w = || MLMultiArrayWrapper3 {
                strides: [1, 1, 1],
                dims: [u64::MAX / 2, 4, NUM_PIANO_KEYS as u64],
                data: key_buf.as_ptr() as *const u8,
            };
            assert!(dim_overflow_w().try_view::<f16>().is_none());

            // Zero-length axis with overflowing non-zero product is rejected safely
            let zero_overflow_w = MLMultiArrayWrapper3 {
                strides: [1, 1, 1],
                dims: [0, (isize::MAX as u64) / 2, NUM_PIANO_KEYS as u64],
                data: key_buf.as_ptr() as *const u8,
            };
            assert!(zero_overflow_w.try_view::<f16>().is_none());

            // Valid empty 0-window wrapper returns empty result safely
            let empty_key = || MLMultiArrayWrapper3 {
                strides: [0, NUM_PIANO_KEYS as u64, 1],
                dims: [0, 10, NUM_PIANO_KEYS as u64],
                data: key_buf.as_ptr() as *const u8,
            };
            let empty_ped = MLMultiArrayWrapper3 {
                strides: [0, NUM_PEDAL_CHANNELS as u64, 1],
                dims: [0, 10, NUM_PEDAL_CHANNELS as u64],
                data: pedal_buf.as_ptr() as *const u8,
            };
            let res_empty = extract_factored_midi_events_v4(
                empty_key(),
                empty_key(),
                empty_key(),
                empty_key(),
                empty_ped,
                0.0,
                0.02,
                std::ptr::null(),
            );
            assert!(!res_empty.is_null());
            assert_eq!((*res_empty).notes_length, 0);
            assert_eq!((*res_empty).pedals_length, 0);
            free_transcription_result_v4(res_empty);

            let span_overflow_w = MLMultiArrayWrapper3 {
                strides: [(isize::MAX as u64) / 2, NUM_PIANO_KEYS as u64, 1],
                dims: [3, 10, NUM_PIANO_KEYS as u64],
                data: key_buf.as_ptr() as *const u8,
            };
            assert!(span_overflow_w.try_view::<f16>().is_none());

            let bad_pedal_w = MLMultiArrayWrapper3 {
                strides: [u64::MAX, NUM_PEDAL_CHANNELS as u64, 1],
                dims: pedal_dims,
                data: pedal_buf.as_ptr() as *const u8,
            };
            assert!(extract_factored_midi_events_v4(
                w_key(),
                w_key(),
                w_key(),
                w_key(),
                bad_pedal_w,
                0.0,
                0.02,
                std::ptr::null()
            )
            .is_null());

            free_transcription_result_v4(std::ptr::null_mut());
            free_transcription_result_v4(1usize as *mut TranscriptionResultV4);
        }
    }

    #[test]
    fn api_version_reports_v4() {
        assert_eq!(modelutil_api_version(), 4);
        assert_eq!(modelutil_api_version(), MODELUTIL_API_VERSION);
    }

    #[test]
    fn extract_factored_v4_exact_f64_threshold_boundary_matches_python_and_pyo3() {
        // Blending exact f16 values 0.25 and 0.50 at overlap frame 2/5 produces
        // 0.3499999940395355 (< 0.35_f64, but == 0.35_f32!). With exact f64 thresholds in
        // CDecodeConfigV4, C v4 rejects this sub-0.35 peak identically to Python and PyO3,
        // so the note ends at frame 13 (0.26s) rather than frame 7 (0.14s).
        let dpf = 0.02f64;
        let overlap = 0.10f64;
        let num_windows = 2usize;
        let fpw = 10usize;
        let k = 0usize;

        let key_dims = [num_windows as u64, fpw as u64, NUM_PIANO_KEYS as u64];
        let pedal_dims = [num_windows as u64, fpw as u64, NUM_PEDAL_CHANNELS as u64];
        let mut onset_buf = vec![f16::from_f32(0.0); num_windows * fpw * NUM_PIANO_KEYS];
        let mut offset_buf = vec![f16::from_f32(0.0); num_windows * fpw * NUM_PIANO_KEYS];
        let mut frame_buf = vec![f16::from_f32(0.0); num_windows * fpw * NUM_PIANO_KEYS];
        let vel_buf = vec![f16::from_f32(0.5); num_windows * fpw * NUM_PIANO_KEYS];
        let pedal_buf = vec![f16::from_f32(0.0); num_windows * fpw * NUM_PEDAL_CHANNELS];

        onset_buf[2 * NUM_PIANO_KEYS + k] = f16::from_f32(0.75);
        offset_buf[7 * NUM_PIANO_KEYS + k] = f16::from_f32(0.25);
        offset_buf[(fpw + 2) * NUM_PIANO_KEYS + k] = f16::from_f32(0.50);
        for f in 2..fpw {
            frame_buf[f * NUM_PIANO_KEYS + k] = f16::from_f32(0.30);
        }
        for f in 0..8 {
            frame_buf[(fpw + f) * NUM_PIANO_KEYS + k] = f16::from_f32(0.30);
        }

        let def_cfg = default_decode_config_v4();
        unsafe {
            let res_null = extract_factored_midi_events_v4(
                make_wrapper(&onset_buf, key_dims),
                make_wrapper(&offset_buf, key_dims),
                make_wrapper(&frame_buf, key_dims),
                make_wrapper(&vel_buf, key_dims),
                make_wrapper(&pedal_buf, pedal_dims),
                overlap,
                dpf,
                std::ptr::null(),
            );
            let res_def = extract_factored_midi_events_v4(
                make_wrapper(&onset_buf, key_dims),
                make_wrapper(&offset_buf, key_dims),
                make_wrapper(&frame_buf, key_dims),
                make_wrapper(&vel_buf, key_dims),
                make_wrapper(&pedal_buf, pedal_dims),
                overlap,
                dpf,
                &def_cfg as *const CDecodeConfigV4,
            );
            assert!(!res_null.is_null() && !res_def.is_null());
            let n_null = std::slice::from_raw_parts((*res_null).notes_ptr, (*res_null).notes_length);
            let n_def = std::slice::from_raw_parts((*res_def).notes_ptr, (*res_def).notes_length);
            assert_eq!(n_null, n_def);
            assert_eq!(n_null.len(), 1);
            assert_eq!(n_null[0].onset_sec, 0.04);
            assert_eq!(n_null[0].offset_sec, 0.26);
            free_transcription_result_v4(res_null);
            free_transcription_result_v4(res_def);
        }
    }
}
