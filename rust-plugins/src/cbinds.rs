use std::mem::ManuallyDrop;
use std::panic::{catch_unwind, AssertUnwindSafe};

use half::f16;
use ndarray::ArrayView;
use ndarray::ShapeBuilder;
use ndarray::Ix;
use ndarray::Dim;

#[repr(C)]
pub struct MidiEvent {
    attack_time: u64,
    note: u8,
    duration: u64,
    velocity: u8,
}

#[repr(C)]
pub struct MidiEventList {
    ptr: *mut MidiEvent,
    length: usize,
    _capacity: usize,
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

#[no_mangle]
pub extern "C" fn extract_midi_events(data: MLMultiArrayWrapper3, overlap: f64, duration_per_frame: f64) -> *mut MidiEventList {
    catch_unwind(AssertUnwindSafe(|| {
        if data.data.is_null() || (data.data as usize) % std::mem::align_of::<f16>() != 0 {
            return std::ptr::null_mut();
        }

        // Actually the pointer is to a f16 array, but we need to expose the pointer as something cbindgen knows about!
        let array_view = data.view::<f16>();

        let stitched = crate::common::stitch_probs(&array_view, overlap, duration_per_frame);
        let raw_events = crate::common::extract_events(&stitched.view());

        let mut events = Vec::with_capacity(raw_events.len());
        for (attack_time, note, duration, velocity) in raw_events {
            let (attack_time, note, duration, velocity) = (
                attack_time as u64,
                note as u8,
                duration as u64,
                velocity as u8
            );
            events.push(MidiEvent {
                attack_time, note, duration, velocity
            });
        }

        // The caller will be responsible for calling `free_midi_events` on the returned list.
        // Use ManuallyDrop + as_mut_ptr to preserve mutable pointer provenance for Vec::from_raw_parts.
        let mut events = ManuallyDrop::new(events);
        let ptr = events.as_mut_ptr();
        let length = events.len();
        let _capacity = events.capacity();
        Box::into_raw(Box::new(MidiEventList { ptr, length, _capacity }))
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

    fn make_wrapper(buf: &[f16], dims: [u64; 3]) -> MLMultiArrayWrapper3 {
        let strides = [dims[1] * dims[2], dims[2], 1];
        MLMultiArrayWrapper3 {
            strides,
            dims,
            data: buf.as_ptr() as *const u8,
        }
    }

    #[test]
    fn extract_and_free_midi_events_overlap_0_and_0_25() {
        // 2 windows, 20 frames/window, 2 notes; note 0 active across frames 2..10 in window 0
        let dims = [2u64, 20, 2];
        let mut buf = vec![f16::from_f32(0.0); (dims[0] * dims[1] * dims[2]) as usize];
        for frame in 2..10 {
            buf[frame * 2] = f16::from_f32(0.9);
        }

        for overlap in [0.0, 0.25] {
            let wrapper = make_wrapper(&buf, dims);
            let list_ptr = extract_midi_events(wrapper, overlap, 0.02);
            assert!(!list_ptr.is_null());
            unsafe {
                let list = &*list_ptr;
                assert_eq!(list.length, 1);
                let slice = std::slice::from_raw_parts(list.ptr, list.length);
                assert_eq!(slice[0].attack_time, 2);
                assert_eq!(slice[0].note, 0);
                assert_eq!(slice[0].duration, 8);
            }
            free_midi_events(list_ptr);
        }
    }

    #[test]
    fn extract_and_free_empty_events() {
        let dims = [1u64, 10, 2];
        let buf = vec![f16::from_f32(0.0); 20];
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
            strides: [20, 2, 1],
            dims: [1, 10, 2],
            data: std::ptr::null(),
        };
        assert!(extract_midi_events(null_wrapper, 0.0, 0.02).is_null());

        let unaligned_wrapper = MLMultiArrayWrapper3 {
            strides: [20, 2, 1],
            dims: [1, 10, 2],
            data: 1usize as *const u8,
        };
        assert!(extract_midi_events(unaligned_wrapper, 0.0, 0.02).is_null());

        free_midi_events(std::ptr::null_mut());
    }
}
