//! C FFI bindings for iOS / CoreML post-processing (C API Version 2 — factored heads).
//!
//! # Breaking Changes from C API v1 -> v2 (`modelutil_api_version() == 2`)
//! - **Velocity semantics:** `MidiEvent.velocity` now carries decoded MIDI velocity in `1..=127`
//!   (previously `0..=10` discrete velocity categories, hardcoded to `7`).
//! - **CoreML model outputs:** exported CoreML models now produce 5 named `f16` output tensors:
//!   `onset (W, T, 88)`, `offset (W, T, 88)`, `frame (W, T, 88)`, `velocity (W, T, 88)`, and
//!   `pedal (W, T, 3)` (replacing the legacy 2-output `["logits", "probs"]` `(W, T, 90)` model).
//!   Prefer calling `extract_factored_midi_events(...)` and freeing with `free_transcription_result`.
//! - **Packed compatibility entry point (`extract_midi_events`):** expects packed channel width
//!   `>= 352` (`[onset(88), offset(88), frame(88), velocity(88)]`, or `355` with `[pedal(3)]`).
//!   Narrower inputs — including legacy 90-channel buffers — are safely rejected and return `NULL`.
//! - **Runtime ABI check:** callers can query `modelutil_api_version()` (returns `2`) at startup
//!   to detect ABI mismatches before invoking decoding functions.

use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};

use half::f16;
use ndarray::ArrayView;
use ndarray::Dim;
use ndarray::Ix;
use ndarray::ShapeBuilder;

use crate::common::{DecodeConfig, NUM_PEDAL_CHANNELS, NUM_PIANO_KEYS, PACKED_HEAD_DIM};

/// Current C FFI ABI version implemented by `modelutil`.
pub const MODELUTIL_API_VERSION: u32 = 2;

/// Return the C FFI ABI version implemented by this library (`2` for factored heads).
///
/// See module header comments for layout and velocity semantics introduced in v2.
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
                pub fn view<'a, T>(&self) -> ArrayView<'a, T, Dim<[Ix; $N]>> {
                    let dims: [usize; $N] = self.dims.map(|d| d as usize);
                    let strides: [usize; $N] = self.strides.map(|s| s as usize);
                    let shape = Dim(dims).strides(Dim(strides));
                    unsafe { ArrayView::from_shape_ptr(shape, self.data as *const T) }
                }
            }
        )*
    };
}

pub type MLMultiArrayWrapper1 = MLMultiArrayWrapper<1>;
pub type MLMultiArrayWrapper2 = MLMultiArrayWrapper<2>;
pub type MLMultiArrayWrapper3 = MLMultiArrayWrapper<3>;
define_mlmultiarray_helpers!(1, 2, 3);

fn is_valid_f16_wrapper(w: &MLMultiArrayWrapper3) -> bool {
    !w.data.is_null() && (w.data as usize) % std::mem::align_of::<f16>() == 0
}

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
        if !is_valid_f16_wrapper(&onset)
            || !is_valid_f16_wrapper(&offset)
            || !is_valid_f16_wrapper(&frame)
            || !is_valid_f16_wrapper(&velocity)
        {
            return std::ptr::null_mut();
        }
        if onset.dims[2] as usize != NUM_PIANO_KEYS
            || offset.dims != onset.dims
            || frame.dims != onset.dims
            || velocity.dims != onset.dims
        {
            return std::ptr::null_mut();
        }

        let stitched_onset = crate::common::stitch_probs(&onset.view::<f16>(), overlap, duration_per_frame);
        let stitched_offset = crate::common::stitch_probs(&offset.view::<f16>(), overlap, duration_per_frame);
        let stitched_frame = crate::common::stitch_probs(&frame.view::<f16>(), overlap, duration_per_frame);
        let stitched_velocity = crate::common::stitch_probs(&velocity.view::<f16>(), overlap, duration_per_frame);

        let stitched_pedal = if is_valid_f16_wrapper(&pedal)
            && pedal.dims[0] == onset.dims[0]
            && pedal.dims[1] == onset.dims[1]
            && (pedal.dims[2] as usize) >= NUM_PEDAL_CHANNELS
        {
            Some(crate::common::stitch_probs(&pedal.view::<f16>(), overlap, duration_per_frame))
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
        if !is_valid_f16_wrapper(&data) {
            return std::ptr::null_mut();
        }
        if (data.dims[2] as usize) < 4 * NUM_PIANO_KEYS {
            return std::ptr::null_mut();
        }

        let array_view = data.view::<f16>();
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
            assert_eq!(n_slice[1].duration, 10);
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
    }

    #[test]
    fn api_version_reports_v2() {
        assert_eq!(modelutil_api_version(), 2);
        assert_eq!(modelutil_api_version(), MODELUTIL_API_VERSION);
    }
}
