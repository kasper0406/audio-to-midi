use ndarray::ArrayView2;
use ndarray::ArrayView3;
use ndarray::Array;
use ndarray::Array2;
use num_traits::Zero;

use num_traits::cast::AsPrimitive;

use log::debug;

pub type MidiEvents = Vec<(u32, u32, u32, u32)>;

pub fn stitch_probs<'a, T>(all_probs: &ArrayView3<'a, T>, overlap: f64, duration_per_frame: f64) -> Array2<f32>
where
    T: Zero + Clone + Copy + std::ops::Div<Output = T> + AsPrimitive<f32>
{
    let [num_windows, frames_per_window, event_categories] = *all_probs.shape() else { todo!() };
    if num_windows == 0 || frames_per_window == 0 {
        return Array::zeros((0, event_categories));
    }

    let overlapping_frames = if duration_per_frame > 0.0 && overlap > 0.0 {
        (overlap / duration_per_frame).clamp(0.0, frames_per_window.saturating_sub(1) as f64)
    } else {
        0.0
    };
    debug!("Overlapping frames: {}, overlap: {}, dpf: {}", overlapping_frames, overlap, duration_per_frame);

    let step = (frames_per_window as f64) - overlapping_frames;
    let window_bases: Vec<usize> = (0..num_windows)
        .map(|w| ((w as f64) * step) as usize)
        .collect();
    let output_frames = window_bases[num_windows - 1] + frames_per_window;
    let mut stitched: Array2<f32> = Array::zeros((output_frames, event_categories));

    for window in 0..num_windows {
        let base = window_bases[window];
        let actual_overlap = if window > 0 {
            let prev_end = window_bases[window - 1] + frames_per_window;
            prev_end.saturating_sub(base).min(frames_per_window)
        } else {
            0
        };

        for frame in 0..frames_per_window {
            for event in 0..event_categories {
                let stitched_idx = (base + frame, event);
                let probs_idx = (window, frame, event);

                // Linearly blend strictly within the actual overlapping region [0, actual_overlap)
                if frame < actual_overlap {
                    let blend = (frame as f64) / (actual_overlap as f64); // Strictly in [0.0, 1.0)
                    stitched[stitched_idx] = ((1.0 - blend) * (stitched[stitched_idx] as f64) + blend * (all_probs[probs_idx].as_() as f64)) as f32;
                } else {
                    stitched[stitched_idx] = all_probs[probs_idx].as_();
                }
            }
        }
    }

    stitched
}

pub fn extract_events<T>(probs: &ArrayView2<T>) -> MidiEvents
where
    T: AsPrimitive<f32>,
{
    let reactivation_gap = 0.1 as f32;
    let reactivation_threshold = 0.4 as f32;
    let activation_threshold = 0.5 as f32;
    let deactivation_threshold = 0.1 as f32;

    let mut events: MidiEvents = vec![];
    let [num_frames, num_notes] = *probs.shape() else { todo!("Unsupported probs format") };

    let duration = |end_frame: usize, start_frame: usize| -> u32 {
        ((end_frame as i32) - (start_frame as i32)).max(1) as u32
    };

    let velocity = |_activation_prob: f32| -> u32 {
        // TODO(knielsen): Implement this
        7
    };

    let mut currently_playing: Vec<Option<(usize, f32)>> = vec![None; num_notes];
    for frame in 0..num_frames {
        for key in 0..num_notes {
            let get_activation_prob = || -> f32 {
                let mut activation_prob = probs[(frame, key)].as_();
                let lookahead = 10;
                for i in (frame + 1)..num_frames {
                    if probs[(i, key)].as_() > activation_prob {
                        activation_prob = probs[(i, key)].as_();
                    } else {
                        if i - frame > lookahead {
                            break;
                        }
                    }
                }
                activation_prob
            };

            if let Some((started_at, activation_prob)) = currently_playing[key] {
                if probs[(frame, key)].as_() < deactivation_threshold {
                    // Handle case where a currently playing note stopped playing
                    events.push((started_at as u32, key as u32, duration(frame, started_at), velocity(activation_prob)));
                    currently_playing[key] = None;
                } else {
                    // Handle the case where there may be a re-activation
                    let frames_since_activation = frame - started_at;

                    // The way note re-activation has been implemented during training is quite implicit
                    // We expect the probability of a note to increase (instead of decrease) when a note is re-attacked
                    // We try to figure this out by computing the average probability of the past frames and the next frames
                    let mut should_reactivate = false;
                    let samples = 6;
                    if frames_since_activation >= samples {
                        let mut prev_average = 0.0;
                        for i in (frame - samples)..frame {
                            prev_average += probs[(i, key)].as_();
                        }
                        prev_average /= samples as f32;

                        let next_end = (frame + samples).min(num_frames);
                        let next_count = next_end - frame;
                        let mut next_average: f32 = 0.0;
                        for i in frame..next_end {
                            next_average += probs[(i, key)].as_();
                        }
                        next_average /= next_count as f32;

                        should_reactivate = next_average - prev_average > reactivation_gap;
                    }

                    if frame < num_frames - 1 && probs[(frame, key)].as_() < probs[(frame + 1, key)].as_() {
                        // We handle the re-activation in the next frame where the probability is larger
                        continue;
                    }

                    if probs[(frame, key)].as_() > reactivation_threshold && should_reactivate {
                        events.push((started_at as u32, key as u32, duration(frame - 1, started_at), velocity(activation_prob))); // Close the old event
                        currently_playing[key] = Some((frame, get_activation_prob()));
                    }
                }
            } else {
                if probs[(frame, key)].as_() > activation_threshold {
                    currently_playing[key] = Some((frame, get_activation_prob()));
                }
            }
        }
    }

    // There may be currently playing events we need to meit
    for key in 0..num_notes {
        if let Some((started_at, activation_prob)) = currently_playing[key] {
            events.push((started_at as u32, key as u32, duration(num_frames, started_at), velocity(activation_prob)));
            currently_playing[key] = None;
        }
    }

    events.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Greater));
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn stitch_probs_zero_overlap_no_nan_exact_concat() {
        let mut probs = Array3::<f32>::zeros((3, 10, 4));
        for w in 0..3 {
            for f in 0..10 {
                for e in 0..4 {
                    probs[(w, f, e)] = (w * 100 + f * 10 + e) as f32 * 0.001;
                }
            }
        }
        let stitched = stitch_probs(&probs.view(), 0.0, 0.02);
        assert_eq!(stitched.shape(), &[30, 4]);
        for &v in stitched.iter() {
            assert!(!v.is_nan(), "stitch_probs produced NaN with overlap=0");
        }
        for w in 0..3 {
            for f in 0..10 {
                for e in 0..4 {
                    assert_eq!(stitched[(w * 10 + f, e)], probs[(w, f, e)]);
                }
            }
        }
    }

    #[test]
    fn stitch_probs_fractional_overlap_0_25_stays_in_range_and_preserves_constants() {
        // 5.0s / 250 frames = 0.02s per frame -> overlap=0.25 gives 12.5 overlapping frames
        let dpf = 0.02;
        let overlap = 0.25;

        // Constant 0.8 across 4 windows must remain 0.8 everywhere (no >1.04 extrapolation,
        // no blending against unwritten zeros, no trailing zero frames).
        let const_probs = Array3::<f32>::from_elem((4, 250, 3), 0.8);
        let stitched_const = stitch_probs(&const_probs.view(), overlap, dpf);
        assert_eq!(stitched_const.shape(), &[962, 3]);
        for (idx, &v) in stitched_const.indexed_iter() {
            assert!(
                (v - 0.8).abs() < 1e-5,
                "constant input drifted at {:?}: got {}",
                idx,
                v
            );
        }

        // Step transition: window 0 is 0.0, window 1 is 1.0.
        // Every stitched value must stay strictly within [0.0, 1.0].
        let mut step_probs = Array3::<f32>::zeros((2, 250, 2));
        step_probs.slice_mut(ndarray::s![1, .., ..]).fill(1.0);
        let stitched_step = stitch_probs(&step_probs.view(), overlap, dpf);
        assert_eq!(stitched_step.shape(), &[487, 2]);
        for (idx, &v) in stitched_step.indexed_iter() {
            assert!(
                v.is_finite() && (0.0..=1.0).contains(&v),
                "out-of-range blend weight at {:?}: got {}",
                idx,
                v
            );
        }
        // Before overlap: 0.0; after overlap (frame 13 of window 1 -> index 250): exactly 1.0
        assert_eq!(stitched_step[(236, 0)], 0.0);
        assert_eq!(stitched_step[(237, 0)], 0.0); // blend = 0/13
        assert!(stitched_step[(243, 0)] > 0.4 && stitched_step[(243, 0)] < 0.6);
        assert_eq!(stitched_step[(250, 0)], 1.0);
    }

    #[test]
    fn stitch_probs_partition_of_unity_and_alignment() {
        // Each window holds the global frame index it covers; a correct stitch is a convex
        // combination of identical values at every output frame, so it must reproduce the
        // global index exactly (checks both alignment and that blend weights sum to one).
        let dpf: f64 = 0.02;
        let fpw = 50usize;
        for &overlap in &[0.0f64, 0.01, 0.1, 0.25, 0.33, 0.5, 0.7, 0.98] {
            for &num_windows in &[1usize, 2, 3, 5] {
                let step = fpw as f64 - (overlap / dpf).min((fpw - 1) as f64);
                let mut probs = Array3::<f32>::zeros((num_windows, fpw, 1));
                for w in 0..num_windows {
                    let base = ((w as f64) * step) as usize;
                    for f in 0..fpw {
                        probs[(w, f, 0)] = (base + f) as f32;
                    }
                }
                let stitched = stitch_probs(&probs.view(), overlap, dpf);
                let last_base = (((num_windows - 1) as f64) * step) as usize;
                assert_eq!(stitched.shape(), &[last_base + fpw, 1]);
                for t in 0..stitched.shape()[0] {
                    assert!(
                        (stitched[(t, 0)] - t as f32).abs() < 1e-3,
                        "overlap={} windows={} frame {}: got {}",
                        overlap, num_windows, t, stitched[(t, 0)]
                    );
                }
            }
        }
    }

    #[test]
    fn stitch_probs_integer_overlap_linear_blend() {
        // overlap=0.10, dpf=0.02 -> exactly 5 overlapping frames
        let mut probs = Array3::<f32>::zeros((2, 20, 1));
        probs.slice_mut(ndarray::s![0, .., ..]).fill(0.0);
        probs.slice_mut(ndarray::s![1, .., ..]).fill(1.0);

        let stitched = stitch_probs(&probs.view(), 0.10, 0.02);
        assert_eq!(stitched.shape(), &[35, 1]);
        for f in 0..5 {
            let expected = (f as f32) / 5.0;
            assert!((stitched[(15 + f, 0)] - expected).abs() < 1e-6);
        }
        assert_eq!(stitched[(20, 0)], 1.0);
    }

    #[test]
    fn stitch_probs_empty_and_single_window() {
        let empty = Array3::<f32>::zeros((0, 10, 4));
        assert_eq!(stitch_probs(&empty.view(), 0.25, 0.02).shape(), &[0, 4]);

        let single = Array3::<f32>::from_elem((1, 10, 4), 0.5);
        let out = stitch_probs(&single.view(), 0.25, 0.02);
        assert_eq!(out.shape(), &[10, 4]);
        assert!(out.iter().all(|&v| v == 0.5));
    }

    #[test]
    fn extract_events_reactivation_near_end_of_audio() {
        // Note starts at frame 0 (high), decays to 0.5 at frames 5..10, then re-attacks at frame 11..12
        let mut probs = Array2::<f32>::zeros((13, 1));
        for f in 0..5 {
            probs[(f, 0)] = 0.9;
        }
        for f in 5..11 {
            probs[(f, 0)] = 0.5;
        }
        probs[(11, 0)] = 0.95;
        probs[(12, 0)] = 0.9;

        let events = extract_events(&probs.view());
        assert_eq!(events.len(), 2, "expected re-activation near end of audio, got {:?}", events);
        assert_eq!(events[0].0, 0);
        assert_eq!(events[1].0, 11);
    }
}
