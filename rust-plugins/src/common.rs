use ndarray::{s, Array, Array2, ArrayView2, ArrayView3};
use num_traits::cast::AsPrimitive;
use num_traits::Zero;

use log::debug;

/// Number of piano keys (A0 = MIDI 21 .. C8 = MIDI 108).
pub const NUM_PIANO_KEYS: usize = 88;
pub const MIDI_KEY_MIN: u32 = 21;
pub const MIDI_KEY_MAX: u32 = 108;
pub const SUSTAIN_PEDAL_CC: i32 = 64;

/// Return true if a normalized sustain pedal value in `[0.0, 1.0]` quantizes to MIDI CC64 >= 64,
/// matching Python's exact `floor(value * 127.0 + 0.5) >= 64` rule (e.g. `0.5 -> 64`, sustained).
#[inline]
pub fn pedal_value_is_sustained(value: f64) -> bool {
    value.is_finite() && ((value * 127.0) + 0.5).floor() >= (SUSTAIN_PEDAL_CC as f64)
}

/// Sustain pedal channels: [pedal_onset, pedal_offset, pedal_frame].
pub const NUM_PEDAL_CHANNELS: usize = 3;

/// Packed channel offsets matching `labels.py`.
pub const ONSET_OFFSET: usize = 0;
pub const OFFSET_OFFSET: usize = NUM_PIANO_KEYS;
pub const FRAME_OFFSET: usize = 2 * NUM_PIANO_KEYS;
pub const VELOCITY_OFFSET: usize = 3 * NUM_PIANO_KEYS;
pub const PEDAL_OFFSET: usize = 4 * NUM_PIANO_KEYS;
pub const PEDAL_MASK_INDEX: usize = PEDAL_OFFSET + NUM_PEDAL_CHANNELS;
pub const VELOCITY_MASK_OFFSET: usize = PEDAL_MASK_INDEX + 1;
pub const KEY_OFFSET_OFFSET: usize = VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS;
pub const KEY_FRAME_OFFSET: usize = KEY_OFFSET_OFFSET + NUM_PIANO_KEYS;

/// Model prediction width: 4 * 88 + 3 = 355 (unchanged).
pub const PACKED_HEAD_DIM: usize = PEDAL_MASK_INDEX;
/// Training target width: 356 + 88 (attack-only velocity_mask) = 444.
pub const PACKED_TARGET_DIM: usize = VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS;
/// Extended training target width with auxiliary raw finger-release targets: 444 + 88 (key_offset) + 88 (key_frame) = 620.
pub const PACKED_TARGET_WITH_KEY_RELEASE_DIM: usize = KEY_FRAME_OFFSET + NUM_PIANO_KEYS;

/// Kong et al. (2021) triangular regression radius (50 ms -> J=5 @ 10 ms, J=2.5 @ 20 ms).
pub const DEFAULT_ONSET_RADIUS_SECS: f64 = 0.05;
pub const DEFAULT_OFFSET_RADIUS_SECS: f64 = 0.05;
pub const DEFAULT_PEDAL_RADIUS_SECS: f64 = 0.05;

/// Guard window (in frames) preventing notes started before a pedal hold from being
/// erroneously dragged into a new pedal interval across a legato re-pedal boundary or
/// small onset/offset jitter on a detached note released right as a pedal goes down
/// (1.0 frame = 20 ms at 50 fps). Notes with `onset < ped.onset` whose offset lands within
/// `[ped.onset, ped.onset + REPEDAL_GUARD_FRAMES]` are not extended into `ped`; notes that
/// ring further inside `ped` (legitimate syncopated pedaling) or start at/after `ped.onset`
/// are still extended.
pub const REPEDAL_GUARD_FRAMES: f64 = 1.0;

#[derive(Debug, Clone, PartialEq)]
pub struct NoteEvent {
    pub onset_sec: f64,
    pub offset_sec: f64,
    /// Piano key index in 0..88 (MIDI note = key + 21).
    pub key: u8,
    /// Normalized velocity in [0.0, 1.0].
    pub velocity: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PedalEvent {
    pub onset_sec: f64,
    pub offset_sec: f64,
    /// Normalized CC64 sustain pedal value in [0.0, 1.0].
    pub value: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedTrackEvents {
    pub notes: Vec<NoteEvent>,
    pub pedals: Vec<PedalEvent>,
    /// True when the CSV/MIDI source carried pedal annotations (even if 0 pedal events occurred).
    pub has_pedal: bool,
}

impl ParsedTrackEvents {
    /// Return notes with offsets extended while sustain pedal (CC64 >= 64) is held.
    pub fn sustain_extended_notes(&self) -> Vec<NoteEvent> {
        sustain_extend_notes(&self.notes, &self.pedals)
    }
}

/// Extend note offsets while sustain pedal (CC64 >= 64) is held.
///
/// Matches `maestro_dataset.py::ParsedMidi.sustain_extended_label_notes()`:
/// if a note ends while a sustain pedal interval (`value >= 64/127`) is depressed
#[inline]
fn cmp_f64_py(a: f64, b: f64) -> std::cmp::Ordering {
    // Match Python float comparison where -0.0 == +0.0 so stable sorts preserve input order
    // on signed-zero ties while remaining a total order for slice::sort_by.
    let a = if a == 0.0 { 0.0 } else { a };
    let b = if b == 0.0 { 0.0 } else { b };
    a.total_cmp(&b)
}

/// Extend note offsets when sustain pedal is active at note release.
/// (`ped_start <= note.offset_sec <= ped_end`), its offset is extended to `ped_end`,
/// capped by the next onset of the same pitch (never shortened below the original offset).
pub fn sustain_extend_notes(notes: &[NoteEvent], pedals: &[PedalEvent]) -> Vec<NoteEvent> {
    if notes.is_empty() {
        return Vec::new();
    }

    let mut pedal_intervals: Vec<(f64, f64)> = pedals
        .iter()
        .filter(|p| {
            pedal_value_is_sustained(p.value)
                && p.onset_sec.is_finite()
                && p.offset_sec.is_finite()
                && p.offset_sec >= p.onset_sec
        })
        .map(|p| (p.onset_sec, p.offset_sec))
        .collect();

    if pedal_intervals.is_empty() {
        let mut out = notes.to_vec();
        out.sort_by(|a, b| {
            cmp_f64_py(a.onset_sec, b.onset_sec)
                .then_with(|| a.key.cmp(&b.key))
                .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
        });
        return out;
    }

    pedal_intervals.sort_by(|a, b| cmp_f64_py(a.0, b.0).then_with(|| cmp_f64_py(a.1, b.1)));

    let mut notes_by_key: [Vec<&NoteEvent>; NUM_PIANO_KEYS] =
        std::array::from_fn(|_| Vec::new());
    let mut out_of_range: Vec<NoteEvent> = Vec::new();
    for note in notes {
        let k = note.key as usize;
        if k < NUM_PIANO_KEYS {
            notes_by_key[k].push(note);
        } else {
            out_of_range.push(note.clone());
        }
    }

    let mut extended: Vec<NoteEvent> = Vec::with_capacity(notes.len());
    for key_notes in &mut notes_by_key {
        if key_notes.is_empty() {
            continue;
        }
        key_notes.sort_by(|a, b| cmp_f64_py(a.onset_sec, b.onset_sec));
        for idx in 0..key_notes.len() {
            let note = key_notes[idx];
            let mut new_offset = note.offset_sec;
            for &(ped_start, ped_end) in &pedal_intervals {
                if ped_start <= note.offset_sec && note.offset_sec <= ped_end {
                    if ped_end > new_offset {
                        new_offset = ped_end;
                    }
                    break;
                }
            }
            if idx + 1 < key_notes.len() {
                let next_onset = key_notes[idx + 1].onset_sec;
                if new_offset > next_onset {
                    new_offset = note.offset_sec.max(next_onset);
                }
            }
            extended.push(NoteEvent {
                onset_sec: note.onset_sec,
                offset_sec: new_offset,
                key: note.key,
                velocity: note.velocity,
            });
        }
    }
    extended.extend(out_of_range);

    extended.sort_by(|a, b| {
        cmp_f64_py(a.onset_sec, b.onset_sec)
            .then_with(|| a.key.cmp(&b.key))
            .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
    });
    extended
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedNote {
    pub onset_frame: u32,
    pub offset_frame: u32,
    pub onset_time_frames: f64,
    pub offset_time_frames: f64,
    /// Piano key index in 0..88 (MIDI note = key + 21).
    pub key: u8,
    /// Decoded MIDI velocity in 1..=127.
    pub velocity: u8,
    /// Normalized continuous velocity in [0.0, 1.0].
    pub velocity_norm: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedPedal {
    pub onset_frame: u32,
    pub offset_frame: u32,
    pub onset_time_frames: f64,
    pub offset_time_frames: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedEvents {
    pub notes: Vec<DecodedNote>,
    pub pedals: Vec<DecodedPedal>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VelocityReadout {
    Peak,
    AttackWindow,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeConfig {
    pub onset_threshold: f64,
    pub offset_threshold: f64,
    pub frame_threshold: f64,
    pub pedal_onset_threshold: f64,
    pub pedal_offset_threshold: f64,
    pub pedal_frame_threshold: f64,
    pub min_gap_frames: usize,
    pub velocity_readout: VelocityReadout,
    pub pedal_extend_threshold: Option<f64>,
    /// Optional frame-activity threshold in `(0.0, 1.0)` for offset-peak confirmation hysteresis.
    /// An `offset_peak` at frame `t` is suppressed when every frame in
    /// `(t + 1)..min(num_frames, t + 1 + offset_confirm_frames)` remains finite and `>= thr`.
    /// `None` (or `offset_confirm_frames == 0`) disables offset confirmation hysteresis.
    pub offset_confirm_frame_threshold: Option<f64>,
    /// Lookahead window (in frames) after an `offset_peak` used to suppress spurious mid-note
    /// offset blips while the frame head remains strongly active. `0` disables hysteresis.
    pub offset_confirm_frames: usize,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            onset_threshold: 0.4,
            offset_threshold: 0.35,
            frame_threshold: 0.2,
            pedal_onset_threshold: 0.3,
            pedal_offset_threshold: 0.3,
            pedal_frame_threshold: 0.3,
            min_gap_frames: 3,
            velocity_readout: VelocityReadout::Peak,
            pedal_extend_threshold: Some(0.6),
            offset_confirm_frame_threshold: Some(0.4),
            offset_confirm_frames: 3,
        }
    }
}

/// Maximum allowed value for frame-count decoder parameters (`min_gap_frames`,
/// `offset_confirm_frames`), matching C ABI `u32` and Python validation.
pub const MAX_DECODE_FRAME_WINDOW: usize = u32::MAX as usize;

impl DecodeConfig {
    pub fn validate(&self) -> Result<(), String> {
        let checks = [
            ("onset_threshold", self.onset_threshold),
            ("offset_threshold", self.offset_threshold),
            ("frame_threshold", self.frame_threshold),
            ("pedal_onset_threshold", self.pedal_onset_threshold),
            ("pedal_offset_threshold", self.pedal_offset_threshold),
            ("pedal_frame_threshold", self.pedal_frame_threshold),
        ];
        for (name, val) in checks {
            if !val.is_finite() || !(val > 0.0 && val < 1.0) {
                return Err(format!(
                    "DecodeConfig.{name} must be finite and in (0.0, 1.0), got {val}"
                ));
            }
        }
        if let Some(ext) = self.pedal_extend_threshold {
            if !ext.is_finite() || !(ext > 0.0 && ext < 1.0) {
                return Err(format!(
                    "DecodeConfig.pedal_extend_threshold must be finite and in (0.0, 1.0), got {ext}"
                ));
            }
        }
        if let Some(confirm) = self.offset_confirm_frame_threshold {
            if !confirm.is_finite() || !(confirm > 0.0 && confirm < 1.0) {
                return Err(format!(
                    "DecodeConfig.offset_confirm_frame_threshold must be finite and in (0.0, 1.0), got {confirm}"
                ));
            }
        }
        if self.min_gap_frames > MAX_DECODE_FRAME_WINDOW {
            return Err(format!(
                "DecodeConfig.min_gap_frames must be in 0..={MAX_DECODE_FRAME_WINDOW}, got {}",
                self.min_gap_frames
            ));
        }
        if self.offset_confirm_frames > MAX_DECODE_FRAME_WINDOW {
            return Err(format!(
                "DecodeConfig.offset_confirm_frames must be in 0..={MAX_DECODE_FRAME_WINDOW}, got {}",
                self.offset_confirm_frames
            ));
        }
        Ok(())
    }
}

#[inline]
pub fn normalize_velocity_f64(raw: f64) -> f64 {
    let v = if raw > 1.0 { raw / 127.0 } else { raw };
    v.clamp(0.0, 1.0)
}

#[inline]
pub fn normalize_velocity(raw: f32) -> f32 {
    normalize_velocity_f64(raw as f64) as f32
}

#[inline]
pub fn velocity_norm_to_midi(velocity_norm: f32) -> u8 {
    let scaled = (velocity_norm.clamp(0.0, 1.0) * 127.0 + 0.5).floor();
    scaled.clamp(1.0, 127.0) as u8
}

#[inline]
fn round_half_up(x: f64) -> i32 {
    (x + 0.5).floor() as i32
}

pub fn key_to_piano_index(midi_key: i32) -> Option<u8> {
    if midi_key >= MIDI_KEY_MIN as i32 && midi_key <= MIDI_KEY_MAX as i32 {
        Some((midi_key - MIDI_KEY_MIN as i32) as u8)
    } else {
        None
    }
}

fn split_csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(c);
            }
        } else if c == ',' {
            fields.push(current.trim().to_string());
            current.clear();
        } else if c == '"' && current.trim().is_empty() {
            current.clear();
            in_quotes = true;
        } else {
            current.push(c);
        }
    }
    fields.push(current.trim().to_string());
    fields
}

/// Parse note and optional sustain-pedal events from CSV text.
///
/// Supports:
/// - Legacy 4-column CSV (`time,duration,key,velocity`) -> `has_pedal = false`
/// - Extended 5-column CSV (`time,duration,key,velocity,event_type`) where `event_type` is
///   `note` or `pedal`/`sustain`/`cc64` -> `has_pedal = true`
/// - Optional sidecar pedal CSV text (`time,duration[,value]`) -> `has_pedal = true`
pub fn parse_events_csv_str(csv_contents: &str, pedal_csv_contents: Option<&str>) -> ParsedTrackEvents {
    let mut notes: Vec<NoteEvent> = Vec::new();
    let mut pedals: Vec<PedalEvent> = Vec::new();
    let mut has_pedal = false;

    let lines: Vec<&str> = csv_contents
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('%'))
        .collect();

    if !lines.is_empty() {
        let first_cols: Vec<&str> = lines[0].split(',').map(|c| c.trim()).collect();
        let has_header = first_cols.len() >= 2
            && (first_cols[0].parse::<f64>().is_err() || first_cols[1].parse::<f64>().is_err());

        let start_idx = if has_header {
            if first_cols.len() >= 5 {
                let col4 = first_cols[4].to_ascii_lowercase();
                if col4 == "event_type" || col4 == "type" || col4 == "kind" {
                    has_pedal = true;
                }
            }
            1
        } else {
            0
        };

        for line in &lines[start_idx..] {
            let cols: Vec<&str> = line.split(',').map(|c| c.trim()).collect();
            if cols.len() < 4 {
                continue;
            }
            let Ok(t_start) = cols[0].parse::<f64>() else {
                continue;
            };
            let Ok(duration) = cols[1].parse::<f64>() else {
                continue;
            };
            let Ok(key_f) = cols[2].parse::<f64>() else {
                continue;
            };
            let key_raw = key_f as i32;
            let Ok(vel_raw) = cols[3].parse::<f64>() else {
                continue;
            };
            let event_type = if cols.len() >= 5 {
                cols[4].to_ascii_lowercase()
            } else {
                String::from("note")
            };

            if event_type == "pedal" || event_type == "sustain" || event_type == "cc64" {
                has_pedal = true;
                if key_raw == SUSTAIN_PEDAL_CC || key_raw == -1 || key_raw == 0 {
                    pedals.push(PedalEvent {
                        onset_sec: t_start,
                        offset_sec: t_start + duration.max(0.0),
                        value: normalize_velocity_f64(vel_raw),
                    });
                }
            } else if event_type.is_empty() || event_type == "note" {
                if let Some(key) = key_to_piano_index(key_raw) {
                    notes.push(NoteEvent {
                        onset_sec: t_start,
                        offset_sec: t_start + duration.max(0.0),
                        key,
                        velocity: normalize_velocity_f64(vel_raw) as f32,
                    });
                }
            }
        }
    }

    if let Some(pedal_str) = pedal_csv_contents {
        has_pedal = true;
        let p_lines: Vec<&str> = pedal_str
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty() && !l.starts_with('%'))
            .collect();
        if !p_lines.is_empty() {
            let first_fields = split_csv_fields(p_lines[0]);
            let first_col = first_fields.first().map(String::as_str).unwrap_or("");
            let start_idx = if first_col.parse::<f64>().is_err() { 1 } else { 0 };
            for line in &p_lines[start_idx..] {
                let cols = split_csv_fields(line);
                if cols.len() < 2 {
                    continue;
                }
                let Ok(t_start) = cols[0].parse::<f64>() else {
                    continue;
                };
                let Ok(duration) = cols[1].parse::<f64>() else {
                    continue;
                };
                let value = if cols.len() >= 3 && !cols[2].is_empty() {
                    let Ok(raw_val) = cols[2].parse::<f64>() else {
                        continue;
                    };
                    normalize_velocity_f64(raw_val)
                } else {
                    1.0
                };
                pedals.push(PedalEvent {
                    onset_sec: t_start,
                    offset_sec: t_start + duration.max(0.0),
                    value,
                });
            }
        }
    }

    notes.sort_by(|a, b| {
        cmp_f64_py(a.onset_sec, b.onset_sec)
            .then_with(|| a.key.cmp(&b.key))
            .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
    });
    pedals.sort_by(|a, b| {
        cmp_f64_py(a.onset_sec, b.onset_sec)
            .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
    });

    ParsedTrackEvents {
        notes,
        pedals,
        has_pedal,
    }
}

#[inline]
fn round_half_up_i64(x: f64) -> i64 {
    (x + 0.5).floor() as i64
}

trait TargetRowsMut {
    fn row_mut(&mut self, frame: usize) -> &mut [f32];
}

struct FlatTargetRows<'a> {
    data: &'a mut [f32],
    stride: usize,
}

impl TargetRowsMut for FlatTargetRows<'_> {
    #[inline]
    fn row_mut(&mut self, frame: usize) -> &mut [f32] {
        let base = frame * self.stride;
        &mut self.data[base..base + self.stride]
    }
}

impl TargetRowsMut for [Vec<f32>] {
    #[inline]
    fn row_mut(&mut self, frame: usize) -> &mut [f32] {
        &mut self[frame]
    }
}

#[inline]
fn write_triangular_rows<B: TargetRowsMut + ?Sized>(
    buf: &mut B,
    col: usize,
    center_frame: f64,
    radius_frames: f64,
    valid_frames: usize,
) {
    if valid_frames == 0 {
        return;
    }
    let start_i = (center_frame - radius_frames).ceil() as i64;
    let end_i = ((center_frame + radius_frames).floor() as i64).min((valid_frames as i64) - 1);
    let start = start_i.max(0) as usize;
    if end_i < start as i64 {
        return;
    }
    for f in start..=(end_i as usize) {
        let val = (1.0 - ((f as f64) - center_frame).abs() / radius_frames) as f32;
        let row = buf.row_mut(f);
        if val > row[col] {
            row[col] = val;
        }
    }
}

/// Exact integer-backed sample-window coordinate grid avoiding ULP drift at shifted crop boundaries,
/// generalized with optional `ratio` (`1.0` = unjittered bit-exact identity; `!= 1.0` = resampling
/// pitch-shift ratio where output sample `i` reads source position `start_sample + i * ratio`) and
/// optional `source_end_sample` (enforcing actual source audio EOF for attack membership on short clips).
#[derive(Debug, Clone, Copy)]
pub struct SampleWindowGrid {
    pub start_sample: usize,
    pub sample_rate: u32,
    pub samples_per_window: usize,
    pub num_frames: usize,
    pub ratio: f64,
    pub source_end_sample: Option<usize>,
}

impl SampleWindowGrid {
    #[inline]
    pub const fn new(
        start_sample: usize,
        sample_rate: u32,
        samples_per_window: usize,
        num_frames: usize,
    ) -> Self {
        Self {
            start_sample,
            sample_rate,
            samples_per_window,
            num_frames,
            ratio: 1.0,
            source_end_sample: None,
        }
    }

    #[inline]
    pub const fn with_tuning_jitter(
        mut self,
        ratio: f64,
        source_end_sample: Option<usize>,
    ) -> Self {
        self.ratio = ratio;
        self.source_end_sample = source_end_sample;
        self
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        self.sample_rate > 0
            && self.samples_per_window > 0
            && self.num_frames > 0
            && self.ratio.is_finite()
            && self.ratio > 0.0
    }

    #[inline]
    pub fn time_to_frame_pos(&self, time_sec: f64) -> f64 {
        let num = (time_sec * (self.sample_rate as f64) - (self.start_sample as f64))
            * (self.num_frames as f64);
        let den = if self.ratio == 1.0 {
            self.samples_per_window as f64
        } else {
            (self.samples_per_window as f64) * self.ratio
        };
        num / den
    }

    #[inline]
    pub fn is_at_or_past_source_end(&self, time_sec: f64) -> bool {
        let Some(end_s) = self.source_end_sample else {
            return false;
        };
        let sr_f = self.sample_rate as f64;
        let end_f = end_s as f64;
        time_sec >= (end_f / sr_f) || (time_sec * sr_f) >= (end_f - 1e-9)
    }

    #[inline]
    pub fn contains_attack(&self, onset_sec: f64, valid_frames: usize) -> bool {
        if valid_frames == 0 {
            return false;
        }
        if self.ratio == 1.0 && self.source_end_sample.is_none() {
            let onset_scaled = onset_sec * (self.sample_rate as f64) * (self.num_frames as f64);
            let start_scaled = ((self.start_sample as u128) * (self.num_frames as u128)) as f64;
            let end_scaled = ((self.start_sample as u128) * (self.num_frames as u128)
                + (valid_frames as u128) * (self.samples_per_window as u128))
                as f64;
            return onset_scaled >= start_scaled && onset_scaled < end_scaled;
        }
        if self.is_at_or_past_source_end(onset_sec) {
            return false;
        }
        let onset_samples = onset_sec * (self.sample_rate as f64);
        let onset_scaled = onset_samples * (self.num_frames as f64);
        let start_scaled = ((self.start_sample as u128) * (self.num_frames as u128)) as f64;
        let end_scaled = if self.ratio == 1.0 {
            ((self.start_sample as u128) * (self.num_frames as u128)
                + (valid_frames as u128) * (self.samples_per_window as u128)) as f64
        } else {
            start_scaled
                + (((valid_frames as u128) * (self.samples_per_window as u128)) as f64) * self.ratio
        };
        onset_scaled >= start_scaled && onset_scaled < end_scaled
    }

    #[inline]
    pub fn window_bounds_sec(&self, valid_frames: usize) -> (f64, f64) {
        let start_sec = (self.start_sample as f64) / (self.sample_rate as f64);
        let end_den = ((self.sample_rate as u128) * (self.num_frames as u128)) as f64;
        let end_num = if self.ratio == 1.0 {
            ((self.start_sample as u128) * (self.num_frames as u128)
                + (valid_frames as u128) * (self.samples_per_window as u128)) as f64
        } else {
            (((self.start_sample as u128) * (self.num_frames as u128)) as f64)
                + (((valid_frames as u128) * (self.samples_per_window as u128)) as f64) * self.ratio
        };
        let end_sec = end_num / end_den;
        (start_sec, end_sec)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn rasterize_note_primary<B: TargetRowsMut + ?Sized>(
    buf: &mut B,
    note: &NoteEvent,
    window_start_sec: f64,
    window_end_sec: f64,
    duration_per_frame: f64,
    onset_radius_frames: f64,
    offset_radius_frames: f64,
    valid_frames: usize,
    sample_grid: Option<SampleWindowGrid>,
) {
    let k = note.key as usize;
    if k >= NUM_PIANO_KEYS {
        return;
    }
    if let Some(g) = sample_grid {
        if g.is_valid() && g.is_at_or_past_source_end(note.onset_sec) {
            return;
        }
    }
    let (onset_pos, raw_offset_pos) = match sample_grid {
        Some(g) if g.is_valid() => (
            g.time_to_frame_pos(note.onset_sec),
            g.time_to_frame_pos(note.offset_sec),
        ),
        _ => (
            (note.onset_sec - window_start_sec) / duration_per_frame,
            (note.offset_sec - window_start_sec) / duration_per_frame,
        ),
    };
    let offset_pos = raw_offset_pos.max(onset_pos + 1.0);

    let frame_start = round_half_up_i64(onset_pos);
    let frame_end = round_half_up_i64(offset_pos).max(frame_start + 1);

    write_triangular_rows(buf, ONSET_OFFSET + k, onset_pos, onset_radius_frames, valid_frames);
    write_triangular_rows(buf, OFFSET_OFFSET + k, offset_pos, offset_radius_frames, valid_frames);

    let vel_norm = normalize_velocity(note.velocity);
    let active_start = frame_start.max(0) as usize;
    let active_end = (frame_end.max(0) as usize).min(valid_frames);
    for f in active_start..active_end {
        let row = buf.row_mut(f);
        row[FRAME_OFFSET + k] = 1.0;
        row[VELOCITY_OFFSET + k] = vel_norm;
    }

    let in_window = match sample_grid {
        Some(g) if g.is_valid() => g.contains_attack(note.onset_sec, valid_frames),
        _ => note.onset_sec >= window_start_sec && note.onset_sec < window_end_sec,
    };
    if in_window {
        let onset_idx = frame_start.clamp(0, (valid_frames as i64) - 1) as usize;
        let row = buf.row_mut(onset_idx);
        row[VELOCITY_MASK_OFFSET + k] = 1.0;
        row[VELOCITY_OFFSET + k] = vel_norm;
    }
}

#[inline]
fn rasterize_note_key_release<B: TargetRowsMut + ?Sized>(
    buf: &mut B,
    note: &NoteEvent,
    window_start_sec: f64,
    duration_per_frame: f64,
    offset_radius_frames: f64,
    valid_frames: usize,
    sample_grid: Option<SampleWindowGrid>,
) {
    let k = note.key as usize;
    if k >= NUM_PIANO_KEYS {
        return;
    }
    if let Some(g) = sample_grid {
        if g.is_valid() && g.is_at_or_past_source_end(note.onset_sec) {
            return;
        }
    }
    let (onset_pos, raw_offset_pos) = match sample_grid {
        Some(g) if g.is_valid() => (
            g.time_to_frame_pos(note.onset_sec),
            g.time_to_frame_pos(note.offset_sec),
        ),
        _ => (
            (note.onset_sec - window_start_sec) / duration_per_frame,
            (note.offset_sec - window_start_sec) / duration_per_frame,
        ),
    };
    let offset_pos = raw_offset_pos.max(onset_pos + 1.0);

    let frame_start = round_half_up_i64(onset_pos);
    let frame_end = round_half_up_i64(offset_pos).max(frame_start + 1);

    write_triangular_rows(
        buf,
        KEY_OFFSET_OFFSET + k,
        offset_pos,
        offset_radius_frames,
        valid_frames,
    );

    let active_start = frame_start.max(0) as usize;
    let active_end = (frame_end.max(0) as usize).min(valid_frames);
    for f in active_start..active_end {
        buf.row_mut(f)[KEY_FRAME_OFFSET + k] = 1.0;
    }
}

#[inline]
fn rasterize_pedal<B: TargetRowsMut + ?Sized>(
    buf: &mut B,
    ped: &PedalEvent,
    window_start_sec: f64,
    duration_per_frame: f64,
    pedal_radius_frames: f64,
    valid_frames: usize,
    sample_grid: Option<SampleWindowGrid>,
) {
    if !pedal_value_is_sustained(ped.value) {
        return;
    }
    if let Some(g) = sample_grid {
        if g.is_valid() && g.is_at_or_past_source_end(ped.onset_sec) {
            return;
        }
    }
    let (onset_pos, raw_offset_pos) = match sample_grid {
        Some(g) if g.is_valid() => (
            g.time_to_frame_pos(ped.onset_sec),
            g.time_to_frame_pos(ped.offset_sec),
        ),
        _ => (
            (ped.onset_sec - window_start_sec) / duration_per_frame,
            (ped.offset_sec - window_start_sec) / duration_per_frame,
        ),
    };
    let offset_pos = raw_offset_pos.max(onset_pos + 1.0);

    let frame_start = round_half_up_i64(onset_pos);
    let frame_end = round_half_up_i64(offset_pos).max(frame_start + 1);

    write_triangular_rows(buf, PEDAL_OFFSET, onset_pos, pedal_radius_frames, valid_frames);
    write_triangular_rows(buf, PEDAL_OFFSET + 1, offset_pos, pedal_radius_frames, valid_frames);

    let active_start = frame_start.max(0) as usize;
    let active_end = (frame_end.max(0) as usize).min(valid_frames);
    for f in active_start..active_end {
        buf.row_mut(f)[PEDAL_OFFSET + 2] = 1.0;
    }
}

/// Sorted interval index mirroring `labels.EventIntervalIndex` (prefix_max_end + 64-event block_max_end)
/// for fast zero-allocation O(log N + K) window queries in deterministic sorted order.
const INTERVAL_BLOCK_SIZE: usize = 64;

#[derive(Debug, Clone)]
struct IntervalIndex<T> {
    events: Vec<T>,
    starts: Vec<f64>,
    ends: Vec<f64>,
    prefix_max_end: Vec<f64>,
    block_max_end: Vec<f64>,
}

impl<T> IntervalIndex<T> {
    fn from_sorted<F>(events: Vec<T>, bounds_fn: F) -> Self
    where
        F: Fn(&T) -> (f64, f64),
    {
        let n = events.len();
        let mut starts = Vec::with_capacity(n);
        let mut ends = Vec::with_capacity(n);
        let mut prefix_max_end = Vec::with_capacity(n);
        let mut running_max = f64::NEG_INFINITY;
        for ev in &events {
            let (s, raw_e) = bounds_fn(ev);
            let e = raw_e.max(s);
            starts.push(s);
            ends.push(e);
            if e > running_max {
                running_max = e;
            }
            prefix_max_end.push(running_max);
        }
        let num_blocks = (n + INTERVAL_BLOCK_SIZE - 1) / INTERVAL_BLOCK_SIZE;
        let mut block_max_end = Vec::with_capacity(num_blocks);
        for b in 0..num_blocks {
            let b_start = b * INTERVAL_BLOCK_SIZE;
            let b_end = (b_start + INTERVAL_BLOCK_SIZE).min(n);
            let mut bmax = f64::NEG_INFINITY;
            for &e in &ends[b_start..b_end] {
                if e > bmax {
                    bmax = e;
                }
            }
            block_max_end.push(bmax);
        }
        Self {
            events,
            starts,
            ends,
            prefix_max_end,
            block_max_end,
        }
    }

    #[inline]
    fn visit_overlapping<F>(&self, start_sec: f64, end_sec: f64, mut f: F)
    where
        F: FnMut(&T),
    {
        let n = self.events.len();
        if n == 0 || end_sec < start_sec {
            return;
        }
        // bisect_right(starts, end_sec)
        let hi = self.starts.partition_point(|&s| s <= end_sec);
        if hi == 0 {
            return;
        }
        if self.prefix_max_end[hi - 1] < start_sec {
            return;
        }
        // bisect_left(prefix_max_end[..hi], start_sec)
        let lo = self.prefix_max_end[..hi].partition_point(|&m| m < start_sec);
        // bisect_left(starts[lo..hi], start_sec) + lo
        let mid = lo + self.starts[lo..hi].partition_point(|&s| s < start_sec);

        if lo < mid {
            let mut i = lo;
            while i < mid {
                let b = i / INTERVAL_BLOCK_SIZE;
                let b_end = mid.min((b + 1) * INTERVAL_BLOCK_SIZE);
                if self.block_max_end[b] >= start_sec {
                    for j in i..b_end {
                        if self.ends[j] >= start_sec {
                            f(&self.events[j]);
                        }
                    }
                }
                i = b_end;
            }
        }
        for ev in &self.events[mid..hi] {
            f(ev);
        }
    }
}

/// Extend note offsets using explicit sustain pedal `(start, end)` intervals, matching
/// `maestro_dataset.py::ParsedMidi._get_sustain_extended_label_notes()` bit-for-bit
/// (including O(log P) strictly-sorted-disjoint fast path, linear first-match fallback for
/// unsorted/overlapping intervals, and same-key retrigger cap).
pub fn sustain_extend_notes_with_intervals(
    raw_notes: &[NoteEvent],
    sustain_intervals: &[(f64, f64)],
) -> Vec<NoteEvent> {
    if raw_notes.is_empty() || sustain_intervals.is_empty() {
        let mut out = raw_notes.to_vec();
        out.sort_by(|a, b| {
            cmp_f64_py(a.onset_sec, b.onset_sec)
                .then_with(|| a.key.cmp(&b.key))
                .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
        });
        return out;
    }

    let mut is_strictly_sorted_disjoint = true;
    let mut prev_end = f64::NEG_INFINITY;
    let mut ped_starts = Vec::with_capacity(sustain_intervals.len());
    for &(ps, pe) in sustain_intervals {
        if ps <= prev_end || pe < ps {
            is_strictly_sorted_disjoint = false;
            break;
        }
        ped_starts.push(ps);
        prev_end = pe;
    }

    let mut by_key: Vec<Vec<NoteEvent>> = vec![Vec::new(); NUM_PIANO_KEYS];
    for n in raw_notes {
        let k = n.key as usize;
        if k < NUM_PIANO_KEYS {
            by_key[k].push(n.clone());
        }
    }

    let mut extended = Vec::with_capacity(raw_notes.len());
    for mut key_notes in by_key {
        if key_notes.is_empty() {
            continue;
        }
        key_notes.sort_by(|a, b| cmp_f64_py(a.onset_sec, b.onset_sec));
        let len = key_notes.len();
        for idx in 0..len {
            let note = &key_notes[idx];
            let mut new_offset = note.offset_sec;
            if is_strictly_sorted_disjoint {
                let p_idx = ped_starts.partition_point(|&ps| ps <= note.offset_sec);
                if p_idx > 0 {
                    let (ped_start, ped_end) = sustain_intervals[p_idx - 1];
                    if ped_start <= note.offset_sec && note.offset_sec <= ped_end && ped_end > new_offset {
                        new_offset = ped_end;
                    }
                }
            } else {
                for &(ped_start, ped_end) in sustain_intervals {
                    if ped_start <= note.offset_sec && note.offset_sec <= ped_end {
                        if ped_end > new_offset {
                            new_offset = ped_end;
                        }
                        break;
                    }
                }
            }
            if idx + 1 < len {
                let next_onset = key_notes[idx + 1].onset_sec;
                if new_offset > next_onset {
                    new_offset = note.offset_sec.max(next_onset);
                }
            }
            extended.push(NoteEvent {
                onset_sec: note.onset_sec,
                offset_sec: new_offset,
                key: note.key,
                velocity: note.velocity,
            });
        }
    }

    extended.sort_by(|a, b| {
        cmp_f64_py(a.onset_sec, b.onset_sec)
            .then_with(|| a.key.cmp(&b.key))
            .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
    });
    extended
}

/// Immutable per-piece Rust interval index & single-pass factored target rasterizer.
///
/// Replaces per-window Python `EventIntervalIndex` slicing + double `build_factored_targets`
/// calls in `maestro_dataset.py::ParsedMidi.to_frame_events()`, allocating one contiguous
/// `(num_frames, 444 | 620)` buffer per window and matching Python output bit-for-bit.
#[derive(Debug, Clone)]
pub struct FactoredTargetIndex {
    raw_notes: IntervalIndex<NoteEvent>,
    sustain_notes: Option<IntervalIndex<NoteEvent>>,
    pedals: IntervalIndex<PedalEvent>,
    has_pedal: bool,
    has_sustain_intervals: bool,
}

impl FactoredTargetIndex {
    pub fn new(
        mut raw_notes: Vec<NoteEvent>,
        mut label_pedals: Vec<PedalEvent>,
        sustain_intervals: Vec<(f64, f64)>,
        has_pedal: bool,
        build_sustain_index: bool,
    ) -> Self {
        let has_sustain_intervals = !sustain_intervals.is_empty();
        raw_notes.retain(|n| (n.key as usize) < NUM_PIANO_KEYS);

        // Compute sustain extension from the ORIGINAL raw_notes ordering BEFORE sorting raw_notes
        // by offset_sec, preserving exact Python `ParsedMidi._get_sustain_extended_label_notes()`
        // tie-breaking among equal onsets on the same key.
        let sustain_notes = if build_sustain_index && has_sustain_intervals {
            let ext = sustain_extend_notes_with_intervals(&raw_notes, &sustain_intervals);
            Some(IntervalIndex::from_sorted(ext, |n| (n.onset_sec, n.offset_sec)))
        } else {
            None
        };

        raw_notes.sort_by(|a, b| {
            cmp_f64_py(a.onset_sec, b.onset_sec)
                .then_with(|| a.key.cmp(&b.key))
                .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
        });

        label_pedals.sort_by(|a, b| {
            cmp_f64_py(a.onset_sec, b.onset_sec)
                .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
        });

        Self {
            raw_notes: IntervalIndex::from_sorted(raw_notes, |n| (n.onset_sec, n.offset_sec)),
            sustain_notes,
            pedals: IntervalIndex::from_sorted(label_pedals, |p| (p.onset_sec, p.offset_sec)),
            has_pedal,
            has_sustain_intervals,
        }
    }

    pub fn rasterize_window_flat(
        &self,
        num_frames: usize,
        start_frame: i64,
        duration_per_frame: f64,
        num_frames_with_backing_samples: Option<i64>,
        apply_sustain: bool,
        include_finger_release: bool,
    ) -> (Vec<f32>, usize) {
        let window_start_sec = (start_frame as f64) * duration_per_frame;
        self.rasterize_window_at_sec_flat(
            num_frames,
            window_start_sec,
            duration_per_frame,
            num_frames_with_backing_samples,
            apply_sustain,
            include_finger_release,
        )
    }

    pub fn rasterize_window_at_sec_flat(
        &self,
        num_frames: usize,
        window_start_sec: f64,
        duration_per_frame: f64,
        num_frames_with_backing_samples: Option<i64>,
        apply_sustain: bool,
        include_finger_release: bool,
    ) -> (Vec<f32>, usize) {
        self.rasterize_window_with_grid_flat(
            num_frames,
            window_start_sec,
            duration_per_frame,
            num_frames_with_backing_samples,
            apply_sustain,
            include_finger_release,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rasterize_window_with_grid_flat(
        &self,
        num_frames: usize,
        window_start_sec: f64,
        duration_per_frame: f64,
        num_frames_with_backing_samples: Option<i64>,
        apply_sustain: bool,
        include_finger_release: bool,
        sample_grid: Option<SampleWindowGrid>,
    ) -> (Vec<f32>, usize) {
        let target_dim = if include_finger_release {
            PACKED_TARGET_WITH_KEY_RELEASE_DIM
        } else {
            PACKED_TARGET_DIM
        };
        let mut flat = vec![0.0f32; num_frames.saturating_mul(target_dim)];
        let valid_frames = match num_frames_with_backing_samples {
            None => num_frames,
            Some(v) => v.max(0).min(num_frames as i64) as usize,
        };
        if valid_frames == 0 || duration_per_frame <= 0.0 || !window_start_sec.is_finite() {
            return (flat, target_dim);
        }

        let (eff_start_sec, window_end_sec) = match sample_grid {
            Some(g) if g.is_valid() => g.window_bounds_sec(valid_frames),
            _ => (
                window_start_sec,
                window_start_sec + (valid_frames as f64) * duration_per_frame,
            ),
        };

        let onset_radius_frames = (DEFAULT_ONSET_RADIUS_SECS / duration_per_frame).max(1.0);
        let offset_radius_frames = (DEFAULT_OFFSET_RADIUS_SECS / duration_per_frame).max(1.0);
        let pedal_radius_frames = (DEFAULT_PEDAL_RADIUS_SECS / duration_per_frame).max(1.0);

        let ratio_scale = match sample_grid {
            Some(g) if g.is_valid() => g.ratio,
            _ => 1.0,
        };
        let note_margin_base = (onset_radius_frames.max(offset_radius_frames) + 2.0) * duration_per_frame;
        let pedal_margin_base = (pedal_radius_frames + 2.0) * duration_per_frame;
        let (note_margin, pedal_margin) = if ratio_scale == 1.0 {
            (note_margin_base, pedal_margin_base)
        } else {
            (note_margin_base * ratio_scale, pedal_margin_base * ratio_scale)
        };
        let note_lo = eff_start_sec - note_margin;
        let note_hi = window_end_sec + note_margin;
        let pedal_lo = eff_start_sec - pedal_margin;
        let pedal_hi = window_end_sec + pedal_margin;

        let use_sustain_index = apply_sustain && self.has_sustain_intervals;
        let primary_notes = if use_sustain_index {
            self.sustain_notes.as_ref().unwrap_or(&self.raw_notes)
        } else {
            &self.raw_notes
        };

        {
            let mut rows = FlatTargetRows {
                data: &mut flat,
                stride: target_dim,
            };
            primary_notes.visit_overlapping(note_lo, note_hi, |note| {
                rasterize_note_primary(
                    &mut rows,
                    note,
                    eff_start_sec,
                    window_end_sec,
                    duration_per_frame,
                    onset_radius_frames,
                    offset_radius_frames,
                    valid_frames,
                    sample_grid,
                );
            });

            if self.has_pedal {
                for f in 0..valid_frames {
                    rows.row_mut(f)[PEDAL_MASK_INDEX] = 1.0;
                }
                self.pedals.visit_overlapping(pedal_lo, pedal_hi, |ped| {
                    rasterize_pedal(
                        &mut rows,
                        ped,
                        eff_start_sec,
                        duration_per_frame,
                        pedal_radius_frames,
                        valid_frames,
                        sample_grid,
                    );
                });
            }

            if include_finger_release && use_sustain_index {
                self.raw_notes.visit_overlapping(note_lo, note_hi, |note| {
                    rasterize_note_key_release(
                        &mut rows,
                        note,
                        eff_start_sec,
                        duration_per_frame,
                        offset_radius_frames,
                        valid_frames,
                        sample_grid,
                    );
                });
            }
        }

        if include_finger_release && !use_sustain_index {
            for f in 0..valid_frames {
                let base = f * target_dim;
                flat.copy_within(
                    (base + OFFSET_OFFSET)..(base + OFFSET_OFFSET + NUM_PIANO_KEYS),
                    base + KEY_OFFSET_OFFSET,
                );
                flat.copy_within(
                    (base + FRAME_OFFSET)..(base + FRAME_OFFSET + NUM_PIANO_KEYS),
                    base + KEY_FRAME_OFFSET,
                );
            }
        }

        (flat, target_dim)
    }
}

/// Construct packed `(num_frames, 444)` factored targets with explicit `f64` window bounds
/// `[window_start_sec, window_end_sec)` so adjacent windows form an exact half-open partition.
pub fn build_factored_frame_targets_with_bounds(
    notes: &[NoteEvent],
    pedals: &[PedalEvent],
    has_pedal: bool,
    num_frames: usize,
    window_start_sec: f64,
    window_end_sec: f64,
    duration_per_frame: f64,
    valid_frames: usize,
) -> Vec<Vec<f32>> {
    build_factored_frame_targets_with_bounds_and_grid(
        notes,
        pedals,
        has_pedal,
        num_frames,
        window_start_sec,
        window_end_sec,
        duration_per_frame,
        valid_frames,
        None,
    )
}

/// Construct packed `(num_frames, 444)` factored targets evaluated on an exact `SampleWindowGrid`.
pub fn build_factored_frame_targets_at_sample_grid(
    notes: &[NoteEvent],
    pedals: &[PedalEvent],
    has_pedal: bool,
    duration_per_frame: f64,
    valid_frames: usize,
    grid: SampleWindowGrid,
) -> Vec<Vec<f32>> {
    let valid_clamped = valid_frames.min(grid.num_frames);
    let (start_sec, end_sec) = grid.window_bounds_sec(valid_clamped);
    build_factored_frame_targets_with_bounds_and_grid(
        notes,
        pedals,
        has_pedal,
        grid.num_frames,
        start_sec,
        end_sec,
        duration_per_frame,
        valid_clamped,
        Some(grid),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_factored_frame_targets_with_bounds_and_grid(
    notes: &[NoteEvent],
    pedals: &[PedalEvent],
    has_pedal: bool,
    num_frames: usize,
    window_start_sec: f64,
    window_end_sec: f64,
    duration_per_frame: f64,
    valid_frames: usize,
    sample_grid: Option<SampleWindowGrid>,
) -> Vec<Vec<f32>> {
    let mut frames = vec![vec![0.0f32; PACKED_TARGET_DIM]; num_frames];
    let valid_frames = valid_frames.min(num_frames);
    if duration_per_frame <= 0.0 || valid_frames == 0 {
        return frames;
    }

    let onset_radius_frames = (DEFAULT_ONSET_RADIUS_SECS / duration_per_frame).max(1.0);
    let offset_radius_frames = (DEFAULT_OFFSET_RADIUS_SECS / duration_per_frame).max(1.0);
    let pedal_radius_frames = (DEFAULT_PEDAL_RADIUS_SECS / duration_per_frame).max(1.0);

    let mut sorted_notes = notes.to_vec();
    sorted_notes.sort_by(|a, b| {
        cmp_f64_py(a.onset_sec, b.onset_sec)
            .then_with(|| a.key.cmp(&b.key))
            .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
    });

    let rows: &mut [Vec<f32>] = &mut frames;
    for note in &sorted_notes {
        rasterize_note_primary(
            rows,
            note,
            window_start_sec,
            window_end_sec,
            duration_per_frame,
            onset_radius_frames,
            offset_radius_frames,
            valid_frames,
            sample_grid,
        );
    }

    if has_pedal {
        for f in 0..valid_frames {
            rows[f][PEDAL_MASK_INDEX] = 1.0;
        }
        let mut sorted_pedals = pedals.to_vec();
        sorted_pedals.sort_by(|a, b| {
            cmp_f64_py(a.onset_sec, b.onset_sec)
                .then_with(|| cmp_f64_py(a.offset_sec, b.offset_sec))
        });
        for ped in &sorted_pedals {
            rasterize_pedal(
                rows,
                ped,
                window_start_sec,
                duration_per_frame,
                pedal_radius_frames,
                valid_frames,
                sample_grid,
            );
        }
    }

    frames
}

/// Construct packed `(num_frames, 444)` factored targets matching `labels.build_factored_targets`.
pub fn build_factored_frame_targets(
    notes: &[NoteEvent],
    pedals: &[PedalEvent],
    has_pedal: bool,
    num_frames: usize,
    window_start_sec: f64,
    duration_per_frame: f64,
    valid_frames: usize,
) -> Vec<Vec<f32>> {
    let valid_clamped = valid_frames.min(num_frames);
    let window_end_sec = window_start_sec + (valid_clamped as f64) * duration_per_frame;
    build_factored_frame_targets_with_bounds(
        notes,
        pedals,
        has_pedal,
        num_frames,
        window_start_sec,
        window_end_sec,
        duration_per_frame,
        valid_clamped,
    )
}

/// Compute hop-aligned integer frame start positions for `num_windows` windows,
/// rounding `w * step_frames` half-away-from-zero (`floor(x + 0.5)`) so Python and Rust
/// tie-break identically (e.g. `0.25 s` at `20 ms/frame`) and exact hop-aligned overlaps
/// never drift by 1 frame due to IEEE-754 floating-point representation.
pub fn compute_hop_aligned_window_starts(
    num_windows: usize,
    frames_per_window: usize,
    overlap: f64,
    duration_per_frame: f64,
) -> Vec<usize> {
    if num_windows == 0 || frames_per_window == 0 {
        return Vec::new();
    }
    let overlapping_frames = if duration_per_frame > 0.0 && overlap > 0.0 {
        (overlap / duration_per_frame).clamp(0.0, frames_per_window.saturating_sub(1) as f64)
    } else {
        0.0
    };
    let step = (frames_per_window as f64) - overlapping_frames;
    (0..num_windows)
        .map(|w| (((w as f64) * step) + 0.5).floor().max(0.0) as usize)
        .collect()
}

/// Stitch windowed probabilities using explicit contiguous integer frame start positions,
/// optionally trimming the stitched output to `valid_frames` frames.
///
/// Validates before allocating:
/// - `window_frame_starts.len() == num_windows`
/// - `window_frame_starts[0] == 0` (no uncovered leading gap)
/// - `starts[i - 1] <= starts[i] <= starts[i - 1] + frames_per_window` (no interior gaps)
/// - Checked `output_frames` and checked `final_frames * num_channels * size_of::<f32>() <= isize::MAX`
pub fn try_stitch_probs_with_starts<'a, T>(
    all_probs: &ArrayView3<'a, T>,
    window_frame_starts: &[usize],
    valid_frames: Option<usize>,
) -> Result<Array2<f32>, String>
where
    T: Zero + Clone + Copy + std::ops::Div<Output = T> + AsPrimitive<f32>,
{
    let [num_windows, frames_per_window, event_categories] = *all_probs.shape() else {
        return Err("Expected 3D probs array (num_windows, frames_per_window, channels)".to_string());
    };
    if window_frame_starts.len() != num_windows {
        return Err(format!(
            "window_frame_starts length ({}) != num_windows ({})",
            window_frame_starts.len(),
            num_windows
        ));
    }
    if num_windows == 0 || frames_per_window == 0 {
        return Ok(Array::zeros((0, event_categories)));
    }
    if window_frame_starts[0] != 0 {
        return Err(format!(
            "window_frame_starts[0] must be 0 (no uncovered leading gap), got {}",
            window_frame_starts[0]
        ));
    }
    for w in 1..num_windows {
        if window_frame_starts[w] < window_frame_starts[w - 1] {
            return Err(format!(
                "window_frame_starts must be monotonically non-decreasing: index {} ({}) < index {} ({})",
                w,
                window_frame_starts[w],
                w - 1,
                window_frame_starts[w - 1]
            ));
        }
        let prev_end = window_frame_starts[w - 1]
            .checked_add(frames_per_window)
            .ok_or_else(|| "Stitched window end frame overflow".to_string())?;
        if window_frame_starts[w] > prev_end {
            return Err(format!(
                "window_frame_starts[{w}] ({}) leaves an uncovered gap after previous window end ({prev_end})",
                window_frame_starts[w]
            ));
        }
    }

    let output_frames = window_frame_starts[num_windows - 1]
        .checked_add(frames_per_window)
        .ok_or_else(|| "Stitched frame count overflow".to_string())?;
    let final_frames = match valid_frames {
        Some(v) => output_frames.min(v),
        None => output_frames,
    };
    let total_elems = final_frames
        .checked_mul(event_categories)
        .ok_or_else(|| "Stitched output element count overflow".to_string())?;
    let total_bytes = total_elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "Stitched output byte size overflow".to_string())?;
    if total_bytes > isize::MAX as usize {
        return Err(format!(
            "Stitched output allocation ({total_bytes} bytes) exceeds maximum addressable size"
        ));
    }
    let mut stitched: Array2<f32> = Array::zeros((final_frames, event_categories));
    if final_frames == 0 {
        return Ok(stitched);
    }

    for window in 0..num_windows {
        let base = window_frame_starts[window];
        if base >= final_frames {
            break;
        }
        let actual_overlap = if window > 0 {
            let prev_end = window_frame_starts[window - 1] + frames_per_window;
            prev_end.saturating_sub(base).min(frames_per_window)
        } else {
            0
        };
        let frame_limit = frames_per_window.min(final_frames - base);

        for frame in 0..frame_limit {
            for event in 0..event_categories {
                let stitched_idx = (base + frame, event);
                let probs_idx = (window, frame, event);

                // Linearly blend strictly within the actual overlapping region [0, actual_overlap)
                if frame < actual_overlap {
                    let blend = (frame as f64) / (actual_overlap as f64); // Strictly in [0.0, 1.0)
                    stitched[stitched_idx] = ((1.0 - blend) * (stitched[stitched_idx] as f64)
                        + blend * (all_probs[probs_idx].as_() as f64))
                        as f32;
                } else {
                    stitched[stitched_idx] = all_probs[probs_idx].as_();
                }
            }
        }
    }

    Ok(stitched)
}

/// Stitch windowed probabilities using explicit integer frame starts and optional valid-frame trimming.
///
/// Panics if `window_frame_starts.len() != num_windows` or starts are not monotonically non-decreasing.
pub fn stitch_probs_with_starts<'a, T>(
    all_probs: &ArrayView3<'a, T>,
    window_frame_starts: &[usize],
    valid_frames: Option<usize>,
) -> Array2<f32>
where
    T: Zero + Clone + Copy + std::ops::Div<Output = T> + AsPrimitive<f32>,
{
    try_stitch_probs_with_starts(all_probs, window_frame_starts, valid_frames)
        .expect("Invalid arguments to stitch_probs_with_starts")
}

pub fn stitch_probs<'a, T>(all_probs: &ArrayView3<'a, T>, overlap: f64, duration_per_frame: f64) -> Array2<f32>
where
    T: Zero + Clone + Copy + std::ops::Div<Output = T> + AsPrimitive<f32>,
{
    let [num_windows, frames_per_window, event_categories] = *all_probs.shape() else {
        panic!("Expected 3D probs array (num_windows, frames_per_window, channels)")
    };
    if num_windows == 0 || frames_per_window == 0 {
        return Array::zeros((0, event_categories));
    }

    let overlapping_frames = if duration_per_frame > 0.0 && overlap > 0.0 {
        (overlap / duration_per_frame).clamp(0.0, frames_per_window.saturating_sub(1) as f64)
    } else {
        0.0
    };
    debug!(
        "Overlapping frames: {}, overlap: {}, dpf: {}",
        overlapping_frames, overlap, duration_per_frame
    );

    let step = (frames_per_window as f64) - overlapping_frames;
    let window_bases: Vec<usize> = (0..num_windows)
        .map(|w| ((w as f64) * step) as usize)
        .collect();
    stitch_probs_with_starts(all_probs, &window_bases, None)
}

fn parabolic_shift(series: &[f32], idx: usize) -> f64 {
    let n = series.len();
    if idx == 0 || idx + 1 >= n {
        return 0.0;
    }
    let prev_v = series[idx - 1] as f64;
    let curr_v = series[idx] as f64;
    let next_v = series[idx + 1] as f64;
    if !prev_v.is_finite() || !curr_v.is_finite() || !next_v.is_finite() {
        return 0.0;
    }
    let denom = 2.0 * (2.0 * curr_v - prev_v - next_v);
    if !denom.is_finite() || denom.abs() < 1e-6 {
        return 0.0;
    }
    ((next_v - prev_v) / denom).clamp(-0.5, 0.5)
}

/// True for a peak on the first/last frame whose frame head is inactive there.
///
/// `find_local_peaks` pads with 0 beyond the edges, so the tail of an onset triangle from an
/// event just outside the window (or an onset ramp cut off at the end) looks like a peak and
/// would otherwise decode as a phantom 1-frame note/pedal. Mirrors `labels.py`.
fn is_edge_peak_without_activity(t: usize, num_frames: usize, activity: &[f32], threshold: f64) -> bool {
    (t == 0 || t + 1 == num_frames) && (activity[t] as f64) < threshold
}

/// Precompute per-frame lookahead indices for O(1) offset-peak confirmation hysteresis per peak
/// (O(T) total per key even for `confirm_frames == u32::MAX`).
///
/// Returns `(next_accepted_onset, next_confirm_fail)` of length `num_frames`, where:
/// - `next_accepted_onset[k]` is the smallest index `j >= k` with an accepted same-key onset
///   (`num_frames` if none), capping lookahead so a subsequent re-attack never suppresses release.
/// - `next_confirm_fail[k]` is the smallest index `j >= k` where `frame_col[j]` is non-finite or
///   `< confirm_threshold` (`num_frames` if none).
///
/// Mirrors `labels.py::_precompute_offset_confirm_lookahead` bit-for-bit.
fn precompute_offset_confirm_lookahead(
    frame_col: &[f32],
    onset_peaks: &[bool],
    frame_threshold: f64,
    confirm_threshold: f64,
) -> (Vec<usize>, Vec<usize>) {
    let n = frame_col.len();
    let mut next_onset = vec![n; n];
    let mut next_fail = vec![n; n];
    let mut cur_onset = n;
    let mut cur_fail = n;
    for k in (0..n).rev() {
        if onset_peaks[k] && !is_edge_peak_without_activity(k, n, frame_col, frame_threshold) {
            cur_onset = k;
        }
        let vf = frame_col[k] as f64;
        if !(vf.is_finite() && vf >= confirm_threshold) {
            cur_fail = k;
        }
        next_onset[k] = cur_onset;
        next_fail[k] = cur_fail;
    }
    (next_onset, next_fail)
}

/// Return true if an `offset_peak` at frame `t` is contradicted by sustained frame activity
/// (`>= confirm_threshold`) across every frame in `(t + 1)..end`, where `end` is capped at
/// `min(num_frames, t + 1 + confirm_frames)` AND at `next_accepted_onset[t + 1]`.
#[inline]
fn offset_peak_suppressed_by_lookahead(
    t: usize,
    num_frames: usize,
    confirm_frames: usize,
    lookahead: Option<&(Vec<usize>, Vec<usize>)>,
) -> bool {
    let Some((next_onset, next_fail)) = lookahead else {
        return false;
    };
    if confirm_frames == 0 {
        return false;
    }
    let start = t + 1;
    if start >= num_frames {
        return false;
    }
    let end = num_frames
        .min(start.saturating_add(confirm_frames))
        .min(next_onset[start]);
    start < end && next_fail[start] >= end
}

fn find_local_peaks(series: &[f32], threshold: f64) -> Vec<bool> {
    let n = series.len();
    let mut peaks = vec![false; n];
    for t in 0..n {
        let v = series[t] as f64;
        if v < threshold {
            continue;
        }
        let prev_v = if t > 0 { series[t - 1] as f64 } else { 0.0 };
        let next_v = if t + 1 < n { series[t + 1] as f64 } else { 0.0 };
        if v >= prev_v && v > next_v {
            peaks[t] = true;
        }
    }
    peaks
}

fn readout_velocity(
    vel_col: &[f32],
    frame_col: &[f32],
    start_f: usize,
    end_f: usize,
    mode: VelocityReadout,
) -> f32 {
    match mode {
        VelocityReadout::Peak => vel_col[start_f].clamp(0.0, 1.0),
        VelocityReadout::AttackWindow => {
            let num_frames = vel_col.len();
            let hi = num_frames.min(start_f + 3).min(end_f.max(start_f + 1));
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            for k in start_f..hi {
                let w = (frame_col[k] as f64).max(0.0);
                let v = (vel_col[k] as f64).clamp(0.0, 1.0);
                num += w * v;
                den += w;
            }
            if den > 1e-6 {
                (num / den).clamp(0.0, 1.0) as f32
            } else {
                vel_col[start_f].clamp(0.0, 1.0)
            }
        }
    }
}

fn decode_pedal_intervals(
    p_onset: &[f32],
    p_offset: &[f32],
    p_frame: &[f32],
    onset_threshold: f64,
    offset_threshold: f64,
    frame_threshold: f64,
) -> Vec<DecodedPedal> {
    let num_frames = p_frame.len();
    if num_frames == 0 {
        return Vec::new();
    }

    let p_onset_peaks = find_local_peaks(p_onset, onset_threshold);
    let p_offset_peaks = find_local_peaks(p_offset, offset_threshold);

    let mut pedals: Vec<DecodedPedal> = Vec::new();
    let mut active_pedal: Option<(usize, f64)> = None;
    let mut suppress_frame_reopen = false;

    for t in 0..num_frames {
        let frame_val = p_frame[t] as f64;
        let frame_active = frame_val >= frame_threshold;
        let frame_below = frame_val < frame_threshold;
        if p_onset_peaks[t]
            && !is_edge_peak_without_activity(t, num_frames, p_frame, frame_threshold)
        {
            let mut sub_t = ((t as f64) + parabolic_shift(p_onset, t)).max(0.0);
            if let Some((start_f, start_sub)) = active_pedal {
                let end_sub = sub_t.max(start_sub + 1.0);
                pedals.push(DecodedPedal {
                    onset_frame: start_f as u32,
                    offset_frame: t.max(start_f + 1) as u32,
                    onset_time_frames: start_sub,
                    offset_time_frames: end_sub,
                });
                sub_t = sub_t.max(end_sub);
            } else if let Some(prev) = pedals.last() {
                sub_t = sub_t.max(prev.offset_time_frames);
            }
            active_pedal = Some((t, sub_t));
            suppress_frame_reopen = false;
        } else if active_pedal.is_none() {
            if frame_below {
                suppress_frame_reopen = false;
            } else if frame_active && !suppress_frame_reopen {
                let mut start_sub = t as f64;
                if let Some(prev) = pedals.last() {
                    start_sub = start_sub.max(prev.offset_time_frames);
                }
                active_pedal = Some((t, start_sub));
            }
        } else if let Some((start_f, start_sub)) = active_pedal {
            if t > start_f && (p_offset_peaks[t] || frame_below) {
                let end_sub = if p_offset_peaks[t] {
                    (t as f64) + parabolic_shift(p_offset, t)
                } else {
                    t as f64
                };
                pedals.push(DecodedPedal {
                    onset_frame: start_f as u32,
                    offset_frame: t.max(start_f + 1) as u32,
                    onset_time_frames: start_sub,
                    offset_time_frames: end_sub.max(start_sub + 1.0),
                });
                active_pedal = None;
                suppress_frame_reopen = p_offset_peaks[t] && !frame_below;
            }
        }
    }

    if let Some((start_f, start_sub)) = active_pedal {
        pedals.push(DecodedPedal {
            onset_frame: start_f as u32,
            offset_frame: num_frames.max(start_f + 1) as u32,
            onset_time_frames: start_sub,
            offset_time_frames: (num_frames as f64).max(start_sub + 1.0),
        });
    }

    pedals
}

fn extend_key_notes_with_pedals(
    key_notes: &mut [DecodedNote],
    ext_pedals: &[DecodedPedal],
    num_frames: usize,
) {
    if key_notes.is_empty() || ext_pedals.is_empty() {
        return;
    }
    let n = key_notes.len();
    for idx in 0..n {
        let onset_sub = key_notes[idx].onset_time_frames;
        let orig_end_sub = key_notes[idx].offset_time_frames;
        let mut new_end_sub = orig_end_sub;
        for ped in ext_pedals {
            if orig_end_sub < ped.onset_time_frames {
                break;
            }
            if ped.onset_time_frames <= orig_end_sub && orig_end_sub < ped.offset_time_frames {
                // Prevent re-pedal chaining: if the note started BEFORE this pedal hold began
                // and ended right at the shared boundary or within REPEDAL_GUARD_FRAMES of
                // ped.onset_time_frames, it was cleared by the re-pedal rather than caught by it.
                if onset_sub < ped.onset_time_frames
                    && orig_end_sub <= ped.onset_time_frames + REPEDAL_GUARD_FRAMES
                {
                    break;
                }
                new_end_sub = new_end_sub.max(ped.offset_time_frames);
                break;
            }
        }
        let track_end_sub = (num_frames as f64).max(orig_end_sub);
        if new_end_sub > track_end_sub {
            new_end_sub = track_end_sub;
        }
        if idx + 1 < n {
            let next_onset_sub = key_notes[idx + 1].onset_time_frames;
            if new_end_sub > next_onset_sub {
                new_end_sub = orig_end_sub.max(next_onset_sub);
            }
        }
        if new_end_sub > orig_end_sub {
            key_notes[idx].offset_time_frames = new_end_sub;
            let rounded = round_half_up(new_end_sub).max(0) as u32;
            key_notes[idx].offset_frame = rounded.max(key_notes[idx].onset_frame + 1);
        }
    }
}

/// Decode factored onset/offset/frame/velocity/pedal outputs into note and pedal events.
///
/// Replaces the legacy 6-frame moving-average re-activation state machine with direct
/// onset-peak / offset-peak / frame-activity decoding (Kong et al. 2021 lineage) and
/// real velocity readout (no longer hardcoded to 7). Mirrors `labels.py::decode_factored_heads`.
pub fn decode_factored_events<T>(
    onset: &ArrayView2<T>,
    offset: &ArrayView2<T>,
    frame: &ArrayView2<T>,
    velocity: &ArrayView2<T>,
    pedal: Option<&ArrayView2<T>>,
    config: &DecodeConfig,
) -> DecodedEvents
where
    T: AsPrimitive<f32>,
{
    let [num_frames, num_keys] = *onset.shape() else {
        panic!("Expected 2D onset array")
    };
    let required_gap = config.min_gap_frames.max(1);

    let mut pedals: Vec<DecodedPedal> = Vec::new();
    let mut ext_pedals: Vec<DecodedPedal> = Vec::new();
    if let Some(pedal_view) = pedal {
        if pedal_view.ncols() >= NUM_PEDAL_CHANNELS && pedal_view.nrows() == num_frames {
            let p_onset: Vec<f32> = (0..num_frames).map(|t| pedal_view[(t, 0)].as_()).collect();
            let p_offset: Vec<f32> = (0..num_frames).map(|t| pedal_view[(t, 1)].as_()).collect();
            let p_frame: Vec<f32> = (0..num_frames).map(|t| pedal_view[(t, 2)].as_()).collect();

            pedals = decode_pedal_intervals(
                &p_onset,
                &p_offset,
                &p_frame,
                config.pedal_onset_threshold,
                config.pedal_offset_threshold,
                config.pedal_frame_threshold,
            );
            if let Some(ext_thr) = config.pedal_extend_threshold {
                if ext_thr == config.pedal_frame_threshold {
                    ext_pedals = pedals.clone();
                } else {
                    ext_pedals = decode_pedal_intervals(
                        &p_onset,
                        &p_offset,
                        &p_frame,
                        config.pedal_onset_threshold,
                        config.pedal_offset_threshold,
                        ext_thr,
                    );
                }
            }
        }
    }

    let mut notes: Vec<DecodedNote> = Vec::new();

    for key in 0..num_keys {
        let onset_col: Vec<f32> = (0..num_frames).map(|t| onset[(t, key)].as_()).collect();
        let offset_col: Vec<f32> = (0..num_frames).map(|t| offset[(t, key)].as_()).collect();
        let frame_col: Vec<f32> = (0..num_frames).map(|t| frame[(t, key)].as_()).collect();
        let vel_col: Vec<f32> = (0..num_frames).map(|t| velocity[(t, key)].as_()).collect();

        let onset_peaks = find_local_peaks(&onset_col, config.onset_threshold);
        let offset_peaks = find_local_peaks(&offset_col, config.offset_threshold);
        let offset_confirm_lookahead = match config.offset_confirm_frame_threshold {
            Some(thr) if config.offset_confirm_frames > 0 => Some(
                precompute_offset_confirm_lookahead(
                    &frame_col,
                    &onset_peaks,
                    config.frame_threshold,
                    thr,
                ),
            ),
            _ => None,
        };

        let mut key_notes: Vec<DecodedNote> = Vec::new();
        let mut active: Option<(usize, f64)> = None; // (start_frame, onset_sub)
        let mut low_run: usize = 0;
        let mut low_start: Option<usize> = None;

        for t in 0..num_frames {
            if onset_peaks[t]
                && !is_edge_peak_without_activity(t, num_frames, &frame_col, config.frame_threshold)
            {
                let sub_t = (t as f64) + parabolic_shift(&onset_col, t);
                if let Some((start_f, start_sub)) = active {
                    let end_f = t.max(start_f + 1);
                    let end_sub = sub_t.max(start_sub + 1.0);
                    let vel_norm = readout_velocity(
                        &vel_col,
                        &frame_col,
                        start_f,
                        end_f,
                        config.velocity_readout,
                    );
                    key_notes.push(DecodedNote {
                        onset_frame: start_f as u32,
                        offset_frame: end_f as u32,
                        onset_time_frames: start_sub.max(0.0),
                        offset_time_frames: end_sub,
                        key: key as u8,
                        velocity: velocity_norm_to_midi(vel_norm),
                        velocity_norm: vel_norm,
                    });
                }
                active = Some((t, sub_t));
                low_run = 0;
                low_start = None;
            } else if let Some((start_f, start_sub)) = active {
                if t > start_f {
                    if offset_peaks[t]
                        && !offset_peak_suppressed_by_lookahead(
                            t,
                            num_frames,
                            config.offset_confirm_frames,
                            offset_confirm_lookahead.as_ref(),
                        )
                    {
                        let end_f = t.max(start_f + 1);
                        let end_sub = ((t as f64) + parabolic_shift(&offset_col, t)).max(start_sub + 1.0);
                        let vel_norm = readout_velocity(
                            &vel_col,
                            &frame_col,
                            start_f,
                            end_f,
                            config.velocity_readout,
                        );
                        key_notes.push(DecodedNote {
                            onset_frame: start_f as u32,
                            offset_frame: end_f as u32,
                            onset_time_frames: start_sub.max(0.0),
                            offset_time_frames: end_sub,
                            key: key as u8,
                            velocity: velocity_norm_to_midi(vel_norm),
                            velocity_norm: vel_norm,
                        });
                        active = None;
                        low_run = 0;
                        low_start = None;
                    } else if (frame_col[t] as f64) < config.frame_threshold {
                        if low_run == 0 {
                            low_start = Some(t);
                        }
                        low_run += 1;
                        if low_run >= required_gap {
                            let close_f = low_start.unwrap_or(t);
                            let end_f = close_f.max(start_f + 1);
                            let end_sub = (close_f as f64).max(start_sub + 1.0);
                            let vel_norm = readout_velocity(
                                &vel_col,
                                &frame_col,
                                start_f,
                                end_f,
                                config.velocity_readout,
                            );
                            key_notes.push(DecodedNote {
                                onset_frame: start_f as u32,
                                offset_frame: end_f as u32,
                                onset_time_frames: start_sub.max(0.0),
                                offset_time_frames: end_sub,
                                key: key as u8,
                                velocity: velocity_norm_to_midi(vel_norm),
                                velocity_norm: vel_norm,
                            });
                            active = None;
                            low_run = 0;
                            low_start = None;
                        }
                    } else {
                        low_run = 0;
                        low_start = None;
                    }
                }
            }
        }

        if let Some((start_f, start_sub)) = active {
            let close_f = low_start.unwrap_or(num_frames);
            let end_f = close_f.max(start_f + 1);
            let end_sub = (close_f as f64).max(start_sub + 1.0);
            let vel_norm = readout_velocity(
                &vel_col,
                &frame_col,
                start_f,
                end_f,
                config.velocity_readout,
            );
            key_notes.push(DecodedNote {
                onset_frame: start_f as u32,
                offset_frame: end_f as u32,
                onset_time_frames: start_sub.max(0.0),
                offset_time_frames: end_sub,
                key: key as u8,
                velocity: velocity_norm_to_midi(vel_norm),
                velocity_norm: vel_norm,
            });
        }

        if !ext_pedals.is_empty() {
            extend_key_notes_with_pedals(&mut key_notes, &ext_pedals, num_frames);
        }

        notes.extend(key_notes);
    }

    notes.sort_by(|a, b| {
        a.onset_time_frames
            .total_cmp(&b.onset_time_frames)
            .then_with(|| a.key.cmp(&b.key))
            .then_with(|| a.offset_time_frames.total_cmp(&b.offset_time_frames))
    });

    DecodedEvents { notes, pedals }
}

/// Decode a packed `(T, 352)`, `(T, 355)`, or `(T, 444)` array into factored note and pedal events.
pub fn decode_packed_events<T>(packed: &ArrayView2<T>, config: &DecodeConfig) -> Option<DecodedEvents>
where
    T: AsPrimitive<f32>,
{
    let cols = packed.ncols();
    if !matches!(cols, PEDAL_OFFSET | PACKED_HEAD_DIM | PACKED_TARGET_DIM) {
        return None;
    }
    let onset = packed.slice(s![.., ONSET_OFFSET..OFFSET_OFFSET]);
    let offset = packed.slice(s![.., OFFSET_OFFSET..FRAME_OFFSET]);
    let frame = packed.slice(s![.., FRAME_OFFSET..VELOCITY_OFFSET]);
    let velocity = packed.slice(s![.., VELOCITY_OFFSET..PEDAL_OFFSET]);
    let pedal_opt = if cols >= PACKED_HEAD_DIM {
        Some(packed.slice(s![.., PEDAL_OFFSET..PEDAL_MASK_INDEX]))
    } else {
        None
    };
    Some(decode_factored_events(
        &onset,
        &offset,
        &frame,
        &velocity,
        pedal_opt.as_ref(),
        config,
    ))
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
        let dpf = 0.02;
        let overlap = 0.25;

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
        assert_eq!(stitched_step[(236, 0)], 0.0);
        assert_eq!(stitched_step[(237, 0)], 0.0);
        assert!(stitched_step[(243, 0)] > 0.4 && stitched_step[(243, 0)] < 0.6);
        assert_eq!(stitched_step[(250, 0)], 1.0);
    }

    #[test]
    fn stitch_probs_partition_of_unity_and_alignment() {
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
                        overlap,
                        num_windows,
                        t,
                        stitched[(t, 0)]
                    );
                }
            }
        }
    }

    #[test]
    fn stitch_probs_integer_overlap_linear_blend() {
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

    fn vec2_to_array2(rows: &[Vec<f32>]) -> Array2<f32> {
        let nrows = rows.len();
        let ncols = rows.first().map(|r| r.len()).unwrap_or(0);
        let flat: Vec<f32> = rows.iter().flat_map(|r| r.iter().copied()).collect();
        Array2::from_shape_vec((nrows, ncols), flat).unwrap()
    }

    #[test]
    fn factored_labels_roundtrip_notes_velocities_repeated_and_pedal() {
        let dpf = 0.02f32;
        let num_frames = 200usize;
        let notes = vec![
            // Chord with distinct velocities
            NoteEvent { onset_sec: 0.20, offset_sec: 0.60, key: 39, velocity: 0.25 },
            NoteEvent { onset_sec: 0.20, offset_sec: 0.80, key: 43, velocity: 0.85 },
            // Fast repeated notes only 2 frames (40 ms) apart — impossible for old 6-frame MA heuristic!
            NoteEvent { onset_sec: 1.00, offset_sec: 1.04, key: 50, velocity: 0.40 },
            NoteEvent { onset_sec: 1.04, offset_sec: 1.24, key: 50, velocity: 0.95 },
            // Off-grid fractional timestamp
            NoteEvent { onset_sec: 2.01, offset_sec: 2.31, key: 0, velocity: 0.60 },
            // Top key C8
            NoteEvent { onset_sec: 3.00, offset_sec: 3.40, key: 87, velocity: 0.50 },
        ];
        let pedals = vec![
            PedalEvent { onset_sec: 0.18, offset_sec: 0.90, value: 1.0 },
            PedalEvent { onset_sec: 1.50, offset_sec: 2.50, value: 1.0 },
        ];

        let targets = build_factored_frame_targets(&notes, &pedals, true, num_frames, 0.0, dpf as f64, num_frames);
        let arr = vec2_to_array2(&targets);
        assert_eq!(arr.shape(), &[num_frames, PACKED_TARGET_DIM]);
        assert!(arr.slice(s![.., PEDAL_MASK_INDEX]).iter().all(|&m| m == 1.0));

        // Disable pedal extension for exact raw-note/pedal target roundtrip verification.
        let roundtrip_cfg = DecodeConfig {
            pedal_extend_threshold: None,
            ..DecodeConfig::default()
        };
        let decoded = decode_packed_events(&arr.view(), &roundtrip_cfg).unwrap();
        assert_eq!(decoded.notes.len(), notes.len());
        for (orig, dec) in notes.iter().zip(decoded.notes.iter()) {
            assert_eq!(dec.key, orig.key);
            let dec_onset = dec.onset_time_frames * (dpf as f64);
            let dec_offset = dec.offset_time_frames * (dpf as f64);
            assert!(
                (dec_onset - orig.onset_sec).abs() < 0.015,
                "onset mismatch for key {}: orig={} dec={}",
                orig.key, orig.onset_sec, dec_onset
            );
            assert!(
                (dec_offset - orig.offset_sec).abs() < 0.015,
                "offset mismatch for key {}: orig={} dec={}",
                orig.key, orig.offset_sec, dec_offset
            );
            let expected_vel = velocity_norm_to_midi(orig.velocity);
            assert_eq!(dec.velocity, expected_vel, "velocity mismatch for key {}", orig.key);
            assert_ne!(dec.velocity, 7, "velocity must not be hardcoded to 7");
        }

        assert_eq!(decoded.pedals.len(), pedals.len());
        for (orig, dec) in pedals.iter().zip(decoded.pedals.iter()) {
            let dec_onset = dec.onset_time_frames * (dpf as f64);
            let dec_offset = dec.offset_time_frames * (dpf as f64);
            assert!((dec_onset - orig.onset_sec).abs() < 0.015);
            assert!((dec_offset - orig.offset_sec).abs() < 0.015);
        }
    }

    #[test]
    fn decode_ignores_triangle_tails_of_events_outside_window() {
        let dpf = 0.02f32;
        let num_frames = 250usize;
        let notes = vec![
            // Ended just before the window: only its onset tail (and the 1-frame minimum) reach frame 0.
            NoteEvent { onset_sec: -0.0184, offset_sec: -0.0072, key: 87, velocity: 0.76 },
            // Starts just after the window: only the rising onset tail reaches the last frame.
            NoteEvent { onset_sec: 5.0044, offset_sec: 5.039, key: 35, velocity: 0.50 },
            NoteEvent { onset_sec: 2.0, offset_sec: 2.5, key: 40, velocity: 0.60 },
        ];
        let pedals = vec![PedalEvent { onset_sec: 5.004, offset_sec: 6.0, value: 1.0 }];
        let targets = build_factored_frame_targets(&notes, &pedals, true, num_frames, 0.0, dpf as f64, num_frames);
        let arr = vec2_to_array2(&targets);
        let decoded = decode_packed_events(&arr.view(), &DecodeConfig::default()).unwrap();
        assert!(decoded.notes.iter().all(|n| n.key != 35), "phantom note from onset tail at last frame");
        assert_eq!(decoded.notes.iter().filter(|n| n.key == 40).count(), 1);
        assert!(decoded.pedals.is_empty(), "phantom pedal from onset tail at last frame");
    }

    #[test]
    fn parse_csv_legacy_4col_extended_5col_and_sidecar_pedal() {
        // Legacy 4-column note-only CSV -> has_pedal = false
        let legacy = "time,duration,key,velocity\n0.5,0.4,60,0.75\n1.0,0.2,108,0.5\n1.2,0.2,20,0.5\n";
        let parsed_legacy = parse_events_csv_str(legacy, None);
        assert!(!parsed_legacy.has_pedal);
        assert_eq!(parsed_legacy.notes.len(), 2); // key 20 out of range ignored
        assert!(parsed_legacy.pedals.is_empty());
        assert_eq!(parsed_legacy.notes[0].key, 39); // 60 - 21
        assert!((parsed_legacy.notes[0].velocity - 0.75).abs() < 1e-6);

        // Extended 5-column CSV with sustain pedal -> has_pedal = true
        let ext = "time,duration,key,velocity,event_type\n0.5,0.4,60,0.8,note\n0.48,1.2,64,1.0,pedal\n";
        let parsed_ext = parse_events_csv_str(ext, None);
        assert!(parsed_ext.has_pedal);
        assert_eq!(parsed_ext.notes.len(), 1);
        assert_eq!(parsed_ext.pedals.len(), 1);
        assert!((parsed_ext.pedals[0].onset_sec - 0.48).abs() < 1e-6);
        assert!((parsed_ext.pedals[0].offset_sec - 1.68).abs() < 1e-6);

        // Legacy note CSV + companion pedal CSV -> has_pedal = true
        let sidecar = "time,duration,value\n0.25,0.75,1.0\n";
        let parsed_sidecar = parse_events_csv_str(legacy, Some(sidecar));
        assert!(parsed_sidecar.has_pedal);
        assert_eq!(parsed_sidecar.notes.len(), 2);
        assert_eq!(parsed_sidecar.pedals.len(), 1);
    }

    #[test]
    fn attack_only_velocity_mask_handles_attacks_tails_carryin_repeats_and_padding() {
        let dpf = 0.02f64;
        let num_frames = 100usize;
        let valid_frames = 80usize; // backed window: [1.0, 1.0 + 80*0.02) = [1.0, 2.6)
        let window_start = 1.0f64;
        let notes = vec![
            // Carry-in note (started before window_start)
            NoteEvent { onset_sec: 0.50, offset_sec: 1.40, key: 10, velocity: 0.30 },
            // In-window note with sustain tail (onset at frame 10 = 1.20s, offset at frame 30 = 1.60s)
            NoteEvent { onset_sec: 1.20, offset_sec: 1.60, key: 20, velocity: 0.70 },
            // Repeated attack on same key: first at frame 20 (1.40s), second at frame 25 (1.50s)
            NoteEvent { onset_sec: 1.40, offset_sec: 1.50, key: 30, velocity: 0.40 },
            NoteEvent { onset_sec: 1.50, offset_sec: 1.80, key: 30, velocity: 0.90 },
            // Near end of valid window (2.598s -> onset_pos=79.9 -> round=80 -> clamped to 79)
            NoteEvent { onset_sec: 2.598, offset_sec: 2.80, key: 40, velocity: 0.65 },
            // Note starting in padded region (>= valid_frames * dpf = 2.60s)
            NoteEvent { onset_sec: 2.60, offset_sec: 2.90, key: 50, velocity: 0.80 },
        ];
        let targets = build_factored_frame_targets(
            &notes,
            &[],
            true,
            num_frames,
            window_start,
            dpf,
            valid_frames,
        );
        assert_eq!(targets[0].len(), PACKED_TARGET_DIM);
        assert_eq!(PACKED_HEAD_DIM, 355);
        assert_eq!(PACKED_TARGET_DIM, 444);

        // Carry-in note: frame & velocity populated on [0..20), but velocity_mask == 0 everywhere
        assert_eq!(targets[0][FRAME_OFFSET + 10], 1.0);
        assert!((targets[0][VELOCITY_OFFSET + 10] - 0.30).abs() < 1e-6);
        for f in 0..num_frames {
            assert_eq!(targets[f][VELOCITY_MASK_OFFSET + 10], 0.0);
        }

        // In-window note on key 20: velocity_mask == 1 ONLY at frame 10; 0 on sustain tail 11..30
        for f in 0..num_frames {
            let expected_mask = if f == 10 { 1.0 } else { 0.0 };
            assert_eq!(targets[f][VELOCITY_MASK_OFFSET + 20], expected_mask, "key 20 frame {}", f);
        }
        assert!((targets[10][VELOCITY_OFFSET + 20] - 0.70).abs() < 1e-6);
        assert!((targets[15][VELOCITY_OFFSET + 20] - 0.70).abs() < 1e-6);

        // Repeated attacks on key 30: velocity_mask == 1 at frames 20 and 25 only, with each attack's velocity
        for f in 0..num_frames {
            let expected_mask = if f == 20 || f == 25 { 1.0 } else { 0.0 };
            assert_eq!(targets[f][VELOCITY_MASK_OFFSET + 30], expected_mask, "key 30 frame {}", f);
        }
        assert!((targets[20][VELOCITY_OFFSET + 30] - 0.40).abs() < 1e-6);
        assert!((targets[25][VELOCITY_OFFSET + 30] - 0.90).abs() < 1e-6);

        // Near-end attack clamped to valid_frames - 1 = 79
        assert_eq!(targets[79][VELOCITY_MASK_OFFSET + 40], 1.0);
        assert!((targets[79][VELOCITY_OFFSET + 40] - 0.65).abs() < 1e-6);

        // Padded frames (>= 80): all velocity_mask == 0.0
        for f in valid_frames..num_frames {
            for k in 0..NUM_PIANO_KEYS {
                assert_eq!(targets[f][VELOCITY_MASK_OFFSET + k], 0.0);
            }
        }
    }

    #[test]
    fn exact_window_boundary_attack_is_never_duplicated_across_adjacent_windows() {
        for &num_frames in &[200usize, 250, 300, 313] {
            let dpf = 5.0f64 / (num_frames as f64);
            let notes = vec![NoteEvent {
                onset_sec: 5.0,
                offset_sec: 5.5,
                key: 39,
                velocity: 0.75,
            }];
            let w0_start = 0.0f64;
            let w0_end = (num_frames as f64) * dpf;
            let w1_start = (num_frames as f64) * dpf;
            let w1_end = ((2 * num_frames) as f64) * dpf;

            let win0 = build_factored_frame_targets_with_bounds(
                &notes, &[], true, num_frames, w0_start, w0_end, dpf, num_frames,
            );
            let win1 = build_factored_frame_targets_with_bounds(
                &notes, &[], true, num_frames, w1_start, w1_end, dpf, num_frames,
            );

            // Window 0 must have ZERO velocity_mask on all frames (specifically frame num_frames - 1)
            for f in 0..num_frames {
                assert_eq!(
                    win0[f][VELOCITY_MASK_OFFSET + 39], 0.0,
                    "n={}: boundary note at 5.0s leaked into window 0 frame {}", num_frames, f
                );
            }
            // Window 1 must have velocity_mask == 1.0 strictly at frame 0
            assert_eq!(win1[0][VELOCITY_MASK_OFFSET + 39], 1.0);
            assert!((win1[0][VELOCITY_OFFSET + 39] - 0.75).abs() < 1e-6);
            for f in 1..num_frames {
                assert_eq!(win1[f][VELOCITY_MASK_OFFSET + 39], 0.0);
            }
        }
    }

    #[test]
    fn stitch_probs_with_starts_exact_hop_alignment_and_tail_trimming() {
        // 3 windows of 250 frames with exact hop-aligned starts [0, 225, 450] (overlap=25 frames)
        // Full stitched length = 700, trimmed to valid_frames = 615.
        let mut probs = Array3::<f32>::zeros((3, 250, 2));
        let starts = [0usize, 225, 450];
        for (w, &base) in starts.iter().enumerate() {
            for f in 0..250 {
                probs[(w, f, 0)] = (base + f) as f32;
                probs[(w, f, 1)] = 0.75;
            }
        }
        let stitched = stitch_probs_with_starts(&probs.view(), &starts, Some(615));
        assert_eq!(stitched.shape(), &[615, 2]);
        for t in 0..615 {
            assert!((stitched[(t, 0)] - t as f32).abs() < 1e-3, "frame {t}: got {}", stitched[(t, 0)]);
            assert!((stitched[(t, 1)] - 0.75).abs() < 1e-5);
        }

        // Validation errors on wrong length, non-zero first start, interior gap, non-monotonic, or overflow
        assert!(try_stitch_probs_with_starts(&probs.view(), &[0, 225], None).is_err());
        assert!(try_stitch_probs_with_starts(&probs.view(), &[0, 250, 200], None).is_err());
        assert!(try_stitch_probs_with_starts(&probs.view(), &[1, 225, 450], None).is_err());
        let small = Array3::<f32>::zeros((2, 4, 2));
        // Uncovered interior gap [0, 5] for 4-frame windows must be rejected
        assert!(try_stitch_probs_with_starts(&small.view(), &[0, 5], None).is_err());
        // Adjacent non-overlapping [0, 4] for 4-frame windows is valid (no gap)
        assert_eq!(try_stitch_probs_with_starts(&small.view(), &[0, 4], None).unwrap().shape(), &[8, 2]);
        // Output length overflow rejected before allocation
        assert!(try_stitch_probs_with_starts(&small.view(), &[0, usize::MAX - 2], None).is_err());
    }

    #[test]
    fn compute_hop_aligned_window_starts_half_away_from_zero_tie_break() {
        // 0.25s at 0.02s/frame -> step = 237.5 frames:
        // w=0 -> 0, w=1 -> 237.5 -> 238, w=2 -> 475.0 -> 475, w=3 -> 712.5 -> 713, w=4 -> 950.0 -> 950
        let starts = compute_hop_aligned_window_starts(5, 250, 0.25, 0.02);
        assert_eq!(starts, vec![0, 238, 475, 713, 950]);
    }

    #[test]
    fn f64_threshold_boundary_and_repedal_boundary_guard() {
        // 1. f64 threshold 0.99999999 is valid in f64 (would round to 1.0 in f32!)
        let cfg_hi = DecodeConfig {
            onset_threshold: 0.99999999,
            ..DecodeConfig::default()
        };
        assert!(cfg_hi.validate().is_ok());

        // 2. Adjacent pedal intervals [0, 4) and [4, 8): a note starting at 1 (< 4) and ending
        //    at the shared re-pedal boundary 4 must NOT chain into [4, 8)!
        let mut packed = Array2::<f32>::zeros((14, PACKED_HEAD_DIM));
        let k = 39usize;
        packed[(1, ONSET_OFFSET + k)] = 0.95;
        for t in 1..4 {
            packed[(t, FRAME_OFFSET + k)] = 0.9;
            packed[(t, VELOCITY_OFFSET + k)] = 0.7;
        }
        // Pedal 1: [0, 4) and Pedal 2: [4, 8) (re-pedal at frame 4)
        packed[(0, PEDAL_OFFSET)] = 0.95;
        packed[(4, PEDAL_OFFSET)] = 0.95;
        packed[(8, PEDAL_OFFSET + 1)] = 0.95;
        for t in 0..8 {
            packed[(t, PEDAL_OFFSET + 2)] = 0.85;
        }
        let cfg_ped = DecodeConfig {
            min_gap_frames: 1,
            pedal_extend_threshold: Some(0.60),
            ..DecodeConfig::default()
        };
        let dec = decode_packed_events(&packed.view(), &cfg_ped).unwrap();
        assert_eq!(dec.pedals.len(), 2);
        assert!((dec.pedals[0].onset_time_frames - 0.0).abs() < 1e-6);
        assert!((dec.pedals[0].offset_time_frames - 4.0).abs() < 1e-6);
        assert!((dec.pedals[1].onset_time_frames - 4.0).abs() < 1e-6);
        assert!((dec.pedals[1].offset_time_frames - 8.0).abs() < 1e-6);
        assert_eq!(dec.notes.len(), 1);
        assert!((dec.notes[0].offset_time_frames - 4.0).abs() < 1e-6);
    }

    #[test]
    fn extend_key_notes_repedal_jitter_vs_syncopated_and_in_pedal_notes() {
        let pedals = vec![
            DecodedPedal {
                onset_frame: 0,
                offset_frame: 10,
                onset_time_frames: 0.0,
                offset_time_frames: 10.0,
            },
            DecodedPedal {
                onset_frame: 10,
                offset_frame: 30,
                onset_time_frames: 10.0,
                offset_time_frames: 30.0,
            },
        ];

        let mk_note = |on: f64, off: f64, key: u8| DecodedNote {
            onset_frame: on.round() as u32,
            offset_frame: off.round() as u32,
            onset_time_frames: on,
            offset_time_frames: off,
            key,
            velocity: 80,
            velocity_norm: 0.63,
        };

        // 1. Shared boundary: note [2.0, 10.0] -> must NOT chain into [10.0, 30.0)
        let mut n_shared = vec![mk_note(2.0, 10.0, 39)];
        extend_key_notes_with_pedals(&mut n_shared, &pedals, 40);
        assert!((n_shared[0].offset_time_frames - 10.0).abs() < 1e-9);

        // 2. Small jitter past ped_2.onset (0.5 frames = 10 ms at 50 fps): note [2.0, 10.5] -> must NOT chain
        let mut n_jitter = vec![mk_note(2.0, 10.5, 40)];
        extend_key_notes_with_pedals(&mut n_jitter, &pedals, 40);
        assert!((n_jitter[0].offset_time_frames - 10.5).abs() < 1e-9);

        // 3. Exact guard boundary (1.0 frame = 20 ms): note [2.0, 10.0 + REPEDAL_GUARD_FRAMES] -> must NOT chain
        let mut n_guard = vec![mk_note(2.0, 10.0 + REPEDAL_GUARD_FRAMES, 41)];
        extend_key_notes_with_pedals(&mut n_guard, &pedals, 40);
        assert!((n_guard[0].offset_time_frames - (10.0 + REPEDAL_GUARD_FRAMES)).abs() < 1e-9);

        // 4. Legitimate syncopated pedaling: note [8.0, 14.0] started before ped_2 (10.0)
        //    and rings well inside ped_2 (4 frames > REPEDAL_GUARD_FRAMES) -> MUST extend to 30.0!
        let mut n_sync = vec![mk_note(8.0, 14.0, 42)];
        extend_key_notes_with_pedals(&mut n_sync, &pedals, 40);
        assert!((n_sync[0].offset_time_frames - 30.0).abs() < 1e-9);

        // 5. Short note struck AT ped_2.onset: note [10.0, 10.8] (onset >= ped.onset) -> MUST extend to 30.0!
        let mut n_at_ped = vec![mk_note(10.0, 10.8, 43)];
        extend_key_notes_with_pedals(&mut n_at_ped, &pedals, 40);
        assert!((n_at_ped[0].offset_time_frames - 30.0).abs() < 1e-9);
    }

    #[test]
    fn decode_pedal_intervals_suppresses_phantom_reopen_and_prevents_overlaps() {
        // Part 1: Explicit p_offset_peaks[10] closes pedal while p_frame stays high on frames 10..13,
        // drops below threshold at frame 14, then rises again at frame 16 (and another closes at 20
        // followed by a fresh p_onset_peaks[22] while p_frame never drops).
        let n = 30usize;
        let mut p_on = vec![0.0f32; n];
        let mut p_off = vec![0.0f32; n];
        let mut p_frm = vec![0.0f32; n];

        p_on[2] = 0.9;
        for t in 2..14 {
            p_frm[t] = 0.85;
        }
        p_off[10] = 0.9; // explicit release while p_frame[10..14] stays 0.85 -> no phantom reopen!
        // Frame 14..15 are 0.0 (below threshold -> clears suppression)
        for t in 16..27 {
            p_frm[t] = 0.85;
        }
        p_off[20] = 0.9; // explicit release while p_frame stays high
        p_on[22] = 0.9; // fresh onset peak re-opens immediately without needing frame drop!
        p_off[26] = 0.9;

        let peds = decode_pedal_intervals(&p_on, &p_off, &p_frm, 0.3, 0.3, 0.3);
        assert_eq!(peds.len(), 3, "got pedals: {:?}", peds);
        assert!((peds[0].onset_time_frames - 2.0).abs() < 1e-6);
        assert!((peds[0].offset_time_frames - 10.0).abs() < 1e-6);
        assert!((peds[1].onset_time_frames - 16.0).abs() < 1e-6);
        assert!((peds[1].offset_time_frames - 20.0).abs() < 1e-6);
        assert!((peds[2].onset_time_frames - 22.0).abs() < 1e-6);
        assert!((peds[2].offset_time_frames - 26.0).abs() < 1e-6);

        // Part 2: Monotonic non-overlapping guarantee when frame-only branch opens at t=10
        // and p_onset_peaks[11] has a negative parabolic shift (raw sub_t < 11.0).
        let mut p_on2 = vec![0.0f32; 25];
        let mut p_off2 = vec![0.0f32; 25];
        let mut p_frm2 = vec![0.0f32; 25];
        p_on2[10] = 0.75;
        p_on2[11] = 0.80; // local peak with strong negative shift (~10.65)
        p_on2[12] = 0.30;
        p_off2[20] = 0.95;
        for t in 10..20 {
            p_frm2[t] = 0.85;
        }
        let peds2 = decode_pedal_intervals(&p_on2, &p_off2, &p_frm2, 0.3, 0.3, 0.3);
        assert_eq!(peds2.len(), 2, "got pedals: {:?}", peds2);
        assert!((peds2[0].onset_time_frames - 10.0).abs() < 1e-6);
        assert!((peds2[0].offset_time_frames - 11.0).abs() < 1e-6);
        assert!((peds2[1].onset_time_frames - 11.0).abs() < 1e-6);
        assert!((peds2[1].offset_time_frames - 20.0).abs() < 1e-6);
        assert!(peds2[0].offset_frame <= peds2[1].onset_frame);

        // Part 3: NaN pedal-frame values must neither clear reopen suppression nor close an active pedal.
        let p_on_nan = vec![0.0f32, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p_off_nan = vec![0.0f32, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p_frm_nan = vec![0.0f32, 0.9, 0.9, f32::NAN, 0.9, 0.9, 0.9, 0.0];
        let peds_nan = decode_pedal_intervals(&p_on_nan, &p_off_nan, &p_frm_nan, 0.3, 0.3, 0.3);
        assert_eq!(peds_nan.len(), 1, "NaN bypassed reopen guard: {:?}", peds_nan);
        assert!((peds_nan[0].onset_time_frames - 1.0).abs() < 1e-6);
        assert!((peds_nan[0].offset_time_frames - 2.0).abs() < 1e-6);

        let p_on_nan2 = vec![0.0f32, 0.9, 0.0, 0.0, 0.0, 0.0];
        let p_off_nan2 = vec![0.0f32; 6];
        let p_frm_nan2 = vec![0.0f32, 0.9, 0.9, f32::NAN, 0.9, 0.0];
        let peds_nan2 = decode_pedal_intervals(&p_on_nan2, &p_off_nan2, &p_frm_nan2, 0.3, 0.3, 0.3);
        assert_eq!(peds_nan2.len(), 1, "NaN prematurely closed active pedal: {:?}", peds_nan2);
        assert!((peds_nan2[0].onset_time_frames - 1.0).abs() < 1e-6);
        assert!((peds_nan2[0].offset_time_frames - 5.0).abs() < 1e-6);
    }

    #[test]
    fn decode_min_gap_frames_attack_window_and_pedal_extension() {
        let num_frames = 50usize;
        let mut packed = Array2::<f32>::zeros((num_frames, PACKED_HEAD_DIM));
        let k = 39usize;

        // Note 1: onset at frame 5, frame active [5..20) with 2-frame dip at 10..11,
        // then 3+ low frames starting at 20.
        packed[(5, ONSET_OFFSET + k)] = 0.9;
        for t in 5..20 {
            packed[(t, FRAME_OFFSET + k)] = 0.9;
            packed[(t, VELOCITY_OFFSET + k)] = 0.8;
        }
        packed[(5, FRAME_OFFSET + k)] = 0.2;
        packed[(5, VELOCITY_OFFSET + k)] = 0.3;
        // 2-frame dip at 10..11
        packed[(10, FRAME_OFFSET + k)] = 0.1;
        packed[(11, FRAME_OFFSET + k)] = 0.1;

        // Note 2 on same key at frame 30..36 (should cap pedal extension of note 1 at frame 30!)
        packed[(30, ONSET_OFFSET + k)] = 0.95;
        for t in 30..36 {
            packed[(t, FRAME_OFFSET + k)] = 0.9;
            packed[(t, VELOCITY_OFFSET + k)] = 0.5;
        }

        // High-confidence sustain pedal [4..42)
        packed[(4, PEDAL_OFFSET)] = 0.95;
        packed[(42, PEDAL_OFFSET + 1)] = 0.95;
        for t in 4..42 {
            packed[(t, PEDAL_OFFSET + 2)] = 0.85;
        }

        // Verify unified DecodeConfig::default() values
        let d = DecodeConfig::default();
        assert!((d.onset_threshold - 0.4).abs() < 1e-12);
        assert!((d.offset_threshold - 0.35).abs() < 1e-12);
        assert!((d.frame_threshold - 0.2).abs() < 1e-12);
        assert_eq!(d.min_gap_frames, 3);
        assert_eq!(d.velocity_readout, VelocityReadout::Peak);
        assert_eq!(d.pedal_extend_threshold, Some(0.6));
        assert_eq!(d.offset_confirm_frame_threshold, Some(0.4));
        assert_eq!(d.offset_confirm_frames, 3);

        // Explicit no-gap / no-pedal-extend config: note 1 closes at frame 10, peak vel=0.3
        let cfg_raw = DecodeConfig {
            min_gap_frames: 0,
            pedal_extend_threshold: None,
            ..DecodeConfig::default()
        };
        let raw_dec = decode_packed_events(&packed.view(), &cfg_raw).unwrap();
        assert_eq!(raw_dec.notes.len(), 2);
        assert!((raw_dec.notes[0].offset_time_frames - 10.0).abs() < 1e-6);
        assert!((raw_dec.notes[0].velocity_norm - 0.3).abs() < 1e-6);

        // Upgraded config: min_gap=3 bridges 2-frame dip & closes at 20 (backdated!),
        // attack_window averages frames [5, 6, 7], pedal_extend=0.60 extends note 1 to 30 (capped by note 2)
        // and note 2 to 42 (pedal release).
        let cfg = DecodeConfig {
            min_gap_frames: 3,
            velocity_readout: VelocityReadout::AttackWindow,
            pedal_extend_threshold: Some(0.60),
            ..DecodeConfig::default()
        };
        let dec = decode_packed_events(&packed.view(), &cfg).unwrap();
        assert_eq!(dec.notes.len(), 2);
        assert!((dec.notes[0].offset_time_frames - 30.0).abs() < 1e-6);
        let expected_v0 = ((0.2 * 0.3 + 0.9 * 0.8 + 0.9 * 0.8) / (0.2 + 0.9 + 0.9)) as f32;
        assert!((dec.notes[0].velocity_norm - expected_v0).abs() < 1e-5);
        assert!((dec.notes[1].offset_time_frames - 42.0).abs() < 1e-6);
    }

    #[test]
    fn sustain_extend_notes_matches_maestro_semantics_across_edge_cases() {
        // 1. Notes released while pedal is down, re-articulated same pitch, overlapping same pitch,
        //    pedal held past last note, note released outside pedal, and sub-threshold CC64 < 64.
        let notes = vec![
            // Key 39 (C4): released during pedal 1 -> capped by re-articulated C4 at 1.00
            NoteEvent { onset_sec: 0.20, offset_sec: 0.50, key: 39, velocity: 0.70 },
            // Key 39 (C4): re-articulated during pedal 1 -> extended to pedal 1 release (1.80)
            NoteEvent { onset_sec: 1.00, offset_sec: 1.20, key: 39, velocity: 0.80 },
            // Key 43 (E4): ends BEFORE pedal 1 starts -> untouched (0.15)
            NoteEvent { onset_sec: 0.05, offset_sec: 0.15, key: 43, velocity: 0.60 },
            // Key 43 (E4): ends DURING pedal 1 -> extended past last note to 1.80
            NoteEvent { onset_sec: 0.40, offset_sec: 0.70, key: 43, velocity: 0.65 },
            // Key 48 (A4): overlapping notes on same key during pedal 2 -> never shortened below original offset
            NoteEvent { onset_sec: 2.10, offset_sec: 2.60, key: 48, velocity: 0.50 },
            NoteEvent { onset_sec: 2.40, offset_sec: 2.50, key: 48, velocity: 0.90 },
            // Key 50 (B4): ends during sub-threshold pedal 3 (CC64 = 63 < 64) -> untouched
            NoteEvent { onset_sec: 4.10, offset_sec: 4.30, key: 50, velocity: 0.75 },
            // Key 52 (C#5): ends during exact-threshold pedal 4 (CC64 = 64 -> 0.503937) -> extended to 6.00
            NoteEvent { onset_sec: 5.10, offset_sec: 5.30, key: 52, velocity: 0.85 },
        ];
        let pedals = vec![
            PedalEvent { onset_sec: 0.18, offset_sec: 1.80, value: 1.0 },
            PedalEvent { onset_sec: 2.00, offset_sec: 3.50, value: 0.795275591 }, // CC64=101
            PedalEvent { onset_sec: 4.00, offset_sec: 4.80, value: 63.0 / 127.0 }, // CC64=63 (< 64)
            PedalEvent { onset_sec: 5.00, offset_sec: 6.00, value: 0.503937 }, // CC64=64 (6-dec CSV)
        ];

        let ext = sustain_extend_notes(&notes, &pedals);
        assert_eq!(ext.len(), notes.len());

        let find_note = |onset: f64, key: u8| -> &NoteEvent {
            ext.iter()
                .find(|n| (n.onset_sec - onset).abs() < 1e-9 && n.key == key)
                .unwrap()
        };

        assert!((find_note(0.20, 39).offset_sec - 1.00).abs() < 1e-9); // capped at next C4 onset
        assert!((find_note(1.00, 39).offset_sec - 1.80).abs() < 1e-9); // extended to pedal 1 release
        assert!((find_note(0.05, 43).offset_sec - 0.15).abs() < 1e-9); // outside pedal -> unchanged
        assert!((find_note(0.40, 43).offset_sec - 1.80).abs() < 1e-9); // extended to pedal 1 release
        assert!((find_note(2.10, 48).offset_sec - 2.60).abs() < 1e-9); // overlap: max(2.60, 2.40) = 2.60
        assert!((find_note(2.40, 48).offset_sec - 3.50).abs() < 1e-9); // pedal held past last note
        assert!((find_note(4.10, 50).offset_sec - 4.30).abs() < 1e-9); // sub-threshold CC64 < 64 ignored
        assert!((find_note(5.10, 52).offset_sec - 6.00).abs() < 1e-9); // exact CC64 == 64 extends
    }

    #[test]
    fn sustain_extend_notes_handles_missing_pedal_csv() {
        let csv_str = "time,duration,key,velocity\n0.20,0.30,60,0.80\n0.60,0.20,60,0.50\n";
        let parsed = parse_events_csv_str(csv_str, None);
        assert!(!parsed.has_pedal);
        let ext = parsed.sustain_extended_notes();
        assert_eq!(ext, parsed.notes);
    }

    #[test]
    fn sustain_threshold_and_f64_boundary_precision_match_python() {
        // 1. Normalized pedal value 0.5 -> floor(0.5 * 127 + 0.5) = 64 >= 64 -> IS sustained!
        assert!(pedal_value_is_sustained(0.5));
        assert!(!pedal_value_is_sustained(0.49999999));
        assert!(!pedal_value_is_sustained(63.0 / 127.0));
        assert!(pedal_value_is_sustained(64.0 / 127.0));

        let csv_half = "time,duration,key,velocity\n0.10,0.30,60,0.80\n";
        let ped_half = "time,duration,value\n0.00,1.00,0.5\n";
        let parsed_half = parse_events_csv_str(csv_half, Some(ped_half));
        let ext_half = parsed_half.sustain_extended_notes();
        assert!((ext_half[0].offset_sec - 1.00).abs() < 1e-12);

        // 2. IEEE-754 f64 parity: 0.70 + 0.10 = 0.7999999999999999 < 0.80 (pedal down at 0.80),
        //    so note must NOT be extended to 1.00 (unlike f32 where 0.70f32 + 0.10f32 == 0.80f32).
        let csv_boundary = "time,duration,key,velocity\n0.70,0.10,60,0.80\n";
        let ped_boundary = "time,duration,value\n0.80,0.20,1.0\n";
        let parsed_boundary = parse_events_csv_str(csv_boundary, Some(ped_boundary));
        let ext_boundary = parsed_boundary.sustain_extended_notes();
        assert!((ext_boundary[0].offset_sec - (0.70_f64 + 0.10_f64)).abs() < 1e-12);
        assert!(ext_boundary[0].offset_sec < 0.80);

        // 3. Exact half-frame rounding in f64: 0.01 / 0.02 == 0.5 -> frame 1 (not frame 0 as in f32).
        let csv_half_hop = "time,duration,key,velocity\n0.01,0.04,60,0.80\n";
        let parsed_hh = parse_events_csv_str(csv_half_hop, None);
        let targets = build_factored_frame_targets(&parsed_hh.notes, &[], false, 10, 0.0, 0.02, 10);
        let c4 = 60 - 21;
        assert_eq!(targets[0][FRAME_OFFSET + c4], 0.0);
        assert_eq!(targets[1][FRAME_OFFSET + c4], 1.0);
        assert_eq!(targets[0][VELOCITY_MASK_OFFSET + c4], 0.0);
        assert_eq!(targets[1][VELOCITY_MASK_OFFSET + c4], 1.0);
    }

    #[test]
    fn offset_confirm_hysteresis_suppresses_spurious_blips_preserves_staccato_reattack_nan_and_eof() {
        let cfg_def = DecodeConfig {
            pedal_extend_threshold: None,
            ..DecodeConfig::default()
        };
        let cfg_nohyst = DecodeConfig {
            pedal_extend_threshold: None,
            offset_confirm_frame_threshold: None,
            ..DecodeConfig::default()
        };

        // 1. Spurious mid-note offset peak at t=10 while frame[11..14] stays 0.85 >= 0.40:
        //    suppressed with hysteresis -> note continues to real offset peak at t=24 (frame[25]=0.0).
        let mut p1 = Array2::<f32>::zeros((30, PACKED_HEAD_DIM));
        let k = 39usize;
        p1[(4, ONSET_OFFSET + k)] = 0.90;
        for t in 4..24 {
            p1[(t, FRAME_OFFSET + k)] = 0.85;
            p1[(t, VELOCITY_OFFSET + k)] = 0.70;
        }
        p1[(10, OFFSET_OFFSET + k)] = 0.75; // spurious mid-note offset blip
        p1[(24, OFFSET_OFFSET + k)] = 0.80; // true release (frame[25..]=0.0)

        let dec_hyst = decode_packed_events(&p1.view(), &cfg_def).unwrap();
        assert_eq!(dec_hyst.notes.len(), 1);
        assert!((dec_hyst.notes[0].offset_time_frames - 24.0).abs() < 1e-6);

        let dec_raw = decode_packed_events(&p1.view(), &cfg_nohyst).unwrap();
        assert_eq!(dec_raw.notes.len(), 1);
        assert!((dec_raw.notes[0].offset_time_frames - 10.0).abs() < 1e-6);

        // offset_confirm_frames == 0 also disables hysteresis cleanly
        let dec_zero = decode_packed_events(
            &p1.view(),
            &DecodeConfig {
                offset_confirm_frames: 0,
                ..cfg_def
            },
        )
        .unwrap();
        assert!((dec_zero.notes[0].offset_time_frames - 10.0).abs() < 1e-6);

        // 2. Short staccato note (2 frames: onset=5, offset=7) followed by fast re-attack at t=9:
        //    frame[8] == 0.05 < 0.40 -> hysteresis accepts offset peak at t=7 cleanly on time!
        let mut p2 = Array2::<f32>::zeros((20, PACKED_HEAD_DIM));
        p2[(5, ONSET_OFFSET + k)] = 0.90;
        p2[(5, FRAME_OFFSET + k)] = 0.90;
        p2[(6, FRAME_OFFSET + k)] = 0.90;
        p2[(7, OFFSET_OFFSET + k)] = 0.85;
        p2[(8, FRAME_OFFSET + k)] = 0.05; // 1 low frame confirms staccato release
        p2[(9, ONSET_OFFSET + k)] = 0.92;
        for t in 9..13 {
            p2[(t, FRAME_OFFSET + k)] = 0.90;
            p2[(t, VELOCITY_OFFSET + k)] = 0.75;
        }
        p2[(13, OFFSET_OFFSET + k)] = 0.85;
        let dec_stac = decode_packed_events(&p2.view(), &cfg_def).unwrap();
        assert_eq!(dec_stac.notes.len(), 2);
        assert!((dec_stac.notes[0].onset_time_frames - 5.0).abs() < 1e-6);
        assert!((dec_stac.notes[0].offset_time_frames - 7.0).abs() < 1e-6);
        assert!((dec_stac.notes[1].onset_time_frames - 9.0).abs() < 1e-6);
        assert!((dec_stac.notes[1].offset_time_frames - 13.0).abs() < 1e-6);

        // 3. Re-attack on same key closes previous note immediately even while frame=0.95 & pedal=0.95!
        let mut p3 = Array2::<f32>::zeros((25, PACKED_HEAD_DIM));
        p3[(2, ONSET_OFFSET + k)] = 0.90;
        p3[(8, ONSET_OFFSET + k)] = 0.92;
        for t in 2..16 {
            p3[(t, FRAME_OFFSET + k)] = 0.95;
            p3[(t, VELOCITY_OFFSET + k)] = 0.70;
        }
        p3[(1, PEDAL_OFFSET)] = 0.95;
        p3[(20, PEDAL_OFFSET + 1)] = 0.95;
        for t in 1..20 {
            p3[(t, PEDAL_OFFSET + 2)] = 0.95;
        }
        let dec_reatt = decode_packed_events(&p3.view(), &DecodeConfig::default()).unwrap();
        assert_eq!(dec_reatt.notes.len(), 2);
        assert!((dec_reatt.notes[0].offset_time_frames - 8.0).abs() < 1e-6);
        assert!((dec_reatt.notes[1].onset_time_frames - 8.0).abs() < 1e-6);
        assert!((dec_reatt.notes[1].offset_time_frames - 20.0).abs() < 1e-6);

        // 4. NaN / +inf / -inf in lookahead window never suppress a release
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut p_bad = p1.clone();
            p_bad[(12, FRAME_OFFSET + k)] = bad_val;
            let dec_bad = decode_packed_events(&p_bad.view(), &cfg_def).unwrap();
            assert_eq!(dec_bad.notes.len(), 1);
            assert!(
                (dec_bad.notes[0].offset_time_frames - 10.0).abs() < 1e-6,
                "non-finite lookahead {bad_val:?} should not suppress offset peak"
            );
        }

        // 5. Buffer-end boundary:
        //    - offset peak on final frame (T-1) has empty lookahead -> accepted at T-1
        //    - offset peak at T-2 with active final frame (0.85 >= 0.40) -> suppressed, closes at EOF (T)
        let mut p_eof1 = Array2::<f32>::zeros((10, PACKED_HEAD_DIM));
        p_eof1[(2, ONSET_OFFSET + k)] = 0.90;
        for t in 2..10 {
            p_eof1[(t, FRAME_OFFSET + k)] = 0.85;
            p_eof1[(t, VELOCITY_OFFSET + k)] = 0.70;
        }
        p_eof1[(9, OFFSET_OFFSET + k)] = 0.80;
        let dec_eof1 = decode_packed_events(&p_eof1.view(), &cfg_def).unwrap();
        assert_eq!(dec_eof1.notes.len(), 1);
        assert!((dec_eof1.notes[0].offset_time_frames - 9.0).abs() < 1e-6);

        let mut p_eof2 = Array2::<f32>::zeros((10, PACKED_HEAD_DIM));
        p_eof2[(2, ONSET_OFFSET + k)] = 0.90;
        for t in 2..10 {
            p_eof2[(t, FRAME_OFFSET + k)] = 0.85;
            p_eof2[(t, VELOCITY_OFFSET + k)] = 0.70;
        }
        p_eof2[(8, OFFSET_OFFSET + k)] = 0.80;
        let dec_eof2 = decode_packed_events(&p_eof2.view(), &cfg_def).unwrap();
        assert_eq!(dec_eof2.notes.len(), 1);
        assert!((dec_eof2.notes[0].offset_time_frames - 10.0).abs() < 1e-6);

        // 6. Config validation rejects out-of-range / non-finite offset_confirm_frame_threshold
        for bad in [0.0, -0.1, 1.0, 1.2, f64::NAN, f64::INFINITY] {
            let bad_cfg = DecodeConfig {
                offset_confirm_frame_threshold: Some(bad),
                ..DecodeConfig::default()
            };
            assert!(bad_cfg.validate().is_err(), "should reject {bad}");
        }

        // 7. Re-attack 1 frame after release peak (offset at 7, frame[7]=0.10, new onset at 8 with
        //    frame[8..11]=0.90): lookahead stops at accepted onset 8 -> note 1 closes cleanly at 7!
        let mut p_adj = Array2::<f32>::zeros((16, PACKED_HEAD_DIM));
        p_adj[(4, ONSET_OFFSET + k)] = 0.90;
        for t in 4..7 {
            p_adj[(t, FRAME_OFFSET + k)] = 0.90;
            p_adj[(t, VELOCITY_OFFSET + k)] = 0.70;
        }
        p_adj[(7, OFFSET_OFFSET + k)] = 0.85;
        p_adj[(7, FRAME_OFFSET + k)] = 0.10;
        p_adj[(8, ONSET_OFFSET + k)] = 0.92;
        for t in 8..12 {
            p_adj[(t, FRAME_OFFSET + k)] = 0.90;
            p_adj[(t, VELOCITY_OFFSET + k)] = 0.80;
        }
        p_adj[(12, OFFSET_OFFSET + k)] = 0.85;
        let dec_adj = decode_packed_events(&p_adj.view(), &cfg_def).unwrap();
        assert_eq!(dec_adj.notes.len(), 2);
        assert!((dec_adj.notes[0].offset_time_frames - 7.0).abs() < 1e-6);
        assert!((dec_adj.notes[1].onset_time_frames - 8.0).abs() < 1e-6);
        assert!((dec_adj.notes[1].offset_time_frames - 12.0).abs() < 1e-6);

        // 8. End-to-end hysteresis + re-pedal interaction:
        //    Pedal 1 [1, 9) and Pedal 2 [10, 22).
        //    - Key 39: release peak at 7 with low frame[8] -> closes at 7, extends to 9 (NOT 22).
        //    - Key 41: spurious blip at 7 while finger holds key (frame high 2..13 across re-pedal) ->
        //      blip discarded, fallback close at 13 (> 10 + REPEDAL_GUARD_FRAMES), extends to 22.
        let mut p_rep = Array2::<f32>::zeros((26, PACKED_HEAD_DIM));
        p_rep[(1, PEDAL_OFFSET)] = 0.95;
        p_rep[(9, PEDAL_OFFSET + 1)] = 0.95;
        for t in 1..9 {
            p_rep[(t, PEDAL_OFFSET + 2)] = 0.90;
        }
        p_rep[(10, PEDAL_OFFSET)] = 0.95;
        p_rep[(22, PEDAL_OFFSET + 1)] = 0.95;
        for t in 10..22 {
            p_rep[(t, PEDAL_OFFSET + 2)] = 0.90;
        }
        let k_rel = 39usize;
        p_rep[(2, ONSET_OFFSET + k_rel)] = 0.90;
        for t in 2..7 {
            p_rep[(t, FRAME_OFFSET + k_rel)] = 0.90;
            p_rep[(t, VELOCITY_OFFSET + k_rel)] = 0.70;
        }
        p_rep[(7, OFFSET_OFFSET + k_rel)] = 0.85;
        let k_held = 41usize;
        p_rep[(2, ONSET_OFFSET + k_held)] = 0.90;
        for t in 2..13 {
            p_rep[(t, FRAME_OFFSET + k_held)] = 0.90;
            p_rep[(t, VELOCITY_OFFSET + k_held)] = 0.70;
        }
        p_rep[(7, OFFSET_OFFSET + k_held)] = 0.85;
        let dec_rep = decode_packed_events(&p_rep.view(), &DecodeConfig::default()).unwrap();
        assert_eq!(dec_rep.notes.len(), 2);
        let n_rel = dec_rep.notes.iter().find(|n| n.key == k_rel as u8).unwrap();
        let n_held = dec_rep.notes.iter().find(|n| n.key == k_held as u8).unwrap();
        assert!((n_rel.offset_time_frames - 9.0).abs() < 1e-6);
        assert!((n_held.offset_time_frames - 22.0).abs() < 1e-6);

        // 9. Non-finite neighbor (-inf) next to accepted offset peak -> parabolic_shift falls back to 0.0
        let mut p_inf = Array2::<f32>::zeros((16, PACKED_HEAD_DIM));
        p_inf[(3, ONSET_OFFSET + k)] = 0.90;
        for t in 3..8 {
            p_inf[(t, FRAME_OFFSET + k)] = 0.90;
            p_inf[(t, VELOCITY_OFFSET + k)] = 0.70;
        }
        p_inf[(8, OFFSET_OFFSET + k)] = 0.85;
        p_inf[(9, OFFSET_OFFSET + k)] = f32::NEG_INFINITY;
        let dec_inf = decode_packed_events(&p_inf.view(), &cfg_def).unwrap();
        assert_eq!(dec_inf.notes.len(), 1);
        assert!(dec_inf.notes[0].offset_time_frames.is_finite());
        assert!((dec_inf.notes[0].offset_time_frames - 8.0).abs() < 1e-6);
    }

    #[test]
    fn factored_target_index_matches_bounds_builder_bit_for_bit() {
        let raw_notes = vec![
            NoteEvent { onset_sec: 0.10, offset_sec: 0.30, key: 39, velocity: 0.65 },
            // Same-onset tie on same key (tests stable velocity ordering)
            NoteEvent { onset_sec: 1.00, offset_sec: 1.20, key: 40, velocity: 0.40 },
            NoteEvent { onset_sec: 1.00, offset_sec: 1.45, key: 40, velocity: 0.85 },
            // Note ending inside sustain pedal, capped by retrigger at 2.30
            NoteEvent { onset_sec: 1.80, offset_sec: 2.00, key: 44, velocity: 0.72 },
            NoteEvent { onset_sec: 2.30, offset_sec: 2.50, key: 44, velocity: 0.91 },
            // Note starting right on adjacent window boundary (5.00 s)
            NoteEvent { onset_sec: 5.00, offset_sec: 5.60, key: 50, velocity: 0.55 },
            // Note sustained across window boundary
            NoteEvent { onset_sec: 4.50, offset_sec: 4.80, key: 52, velocity: 0.77 },
        ];
        let sustain_intervals = vec![(1.70, 2.80), (4.60, 5.40)];
        let pedals: Vec<PedalEvent> = sustain_intervals
            .iter()
            .map(|&(s, e)| PedalEvent { onset_sec: s, offset_sec: e, value: 1.0 })
            .collect();

        let idx = FactoredTargetIndex::new(
            raw_notes.clone(),
            pedals.clone(),
            sustain_intervals.clone(),
            true,
            true,
        );
        let sustain_notes = sustain_extend_notes_with_intervals(&raw_notes, &sustain_intervals);

        let dpf = 0.02f64;
        for (start_frame, backing) in [(0i64, None), (250i64, None), (250i64, Some(180i64)), (500i64, None)] {
            let num_frames = 250usize;
            let valid_frames = backing.map(|b| b.max(0).min(num_frames as i64) as usize).unwrap_or(num_frames);
            let win_start = (start_frame as f64) * dpf;
            let win_end = win_start + (valid_frames as f64) * dpf;

            for apply_sustain in [true, false] {
                let active_notes = if apply_sustain { &sustain_notes } else { &raw_notes };
                let ref_primary = build_factored_frame_targets_with_bounds(
                    active_notes, &pedals, true, num_frames, win_start, win_end, dpf, valid_frames,
                );
                let ref_raw = build_factored_frame_targets_with_bounds(
                    &raw_notes, &pedals, true, num_frames, win_start, win_end, dpf, valid_frames,
                );

                // 444-ch bit-exact check
                let (flat_444, dim_444) = idx.rasterize_window_flat(
                    num_frames, start_frame, dpf, backing, apply_sustain, false,
                );
                assert_eq!(dim_444, PACKED_TARGET_DIM);
                for f in 0..num_frames {
                    for c in 0..PACKED_TARGET_DIM {
                        assert_eq!(
                            flat_444[f * dim_444 + c].to_bits(),
                            ref_primary[f][c].to_bits(),
                            "444-ch mismatch at start={start_frame} sustain={apply_sustain} f={f} c={c}"
                        );
                    }
                }

                // 620-ch bit-exact check
                let (flat_620, dim_620) = idx.rasterize_window_flat(
                    num_frames, start_frame, dpf, backing, apply_sustain, true,
                );
                assert_eq!(dim_620, PACKED_TARGET_WITH_KEY_RELEASE_DIM);
                for f in 0..num_frames {
                    for c in 0..PACKED_TARGET_DIM {
                        assert_eq!(
                            flat_620[f * dim_620 + c].to_bits(),
                            ref_primary[f][c].to_bits(),
                        );
                    }
                    for k in 0..NUM_PIANO_KEYS {
                        let exp_ko = if apply_sustain { ref_raw[f][OFFSET_OFFSET + k] } else { ref_primary[f][OFFSET_OFFSET + k] };
                        let exp_kf = if apply_sustain { ref_raw[f][FRAME_OFFSET + k] } else { ref_primary[f][FRAME_OFFSET + k] };
                        assert_eq!(flat_620[f * dim_620 + KEY_OFFSET_OFFSET + k].to_bits(), exp_ko.to_bits());
                        assert_eq!(flat_620[f * dim_620 + KEY_FRAME_OFFSET + k].to_bits(), exp_kf.to_bits());
                    }
                }
            }
        }

        // Explicit same-key, same-onset tie ordering test (including signed-zero -0.0 vs +0.0):
        // Sustain extension must preserve input order among equal onsets so retrigger cap matches Python!
        for second_onset in [0.0f64, -0.0f64] {
            let tie_notes = vec![
                NoteEvent { onset_sec: 0.0, offset_sec: 0.4, key: 39, velocity: 0.9 },
                NoteEvent { onset_sec: second_onset, offset_sec: 0.2, key: 39, velocity: 0.3 },
            ];
            let tie_sustain = vec![(0.0, 1.0)];
            let tie_pedals = vec![PedalEvent { onset_sec: 0.0, offset_sec: 1.0, value: 1.0 }];
            let tie_idx = FactoredTargetIndex::new(tie_notes, tie_pedals, tie_sustain, true, true);
            let (tie_flat, tie_dim) = tie_idx.rasterize_window_flat(60, 0, 0.02, None, true, true);
            assert_eq!(tie_dim, PACKED_TARGET_WITH_KEY_RELEASE_DIM);
            // Note 0 (offset 0.4, vel 0.9) is capped by note 1's onset (0.0/-0.0) -> stays at 0.4 (frame 20);
            // Note 1 (offset 0.2, vel 0.3) extends to pedal end 1.0 (frame 50) -> frames 0 and 30 must have vel 0.3!
            assert_eq!(
                tie_flat[0 * tie_dim + VELOCITY_OFFSET + 39].to_bits(),
                normalize_velocity(0.3).to_bits()
            );
            assert_eq!(
                tie_flat[30 * tie_dim + VELOCITY_OFFSET + 39].to_bits(),
                normalize_velocity(0.3).to_bits()
            );
        }

        // Arbitrary sub-frame non-grid `window_start_sec` parity against `build_factored_frame_targets_with_bounds`.
        for window_start_sec in [0.0085625, 1.373125, 3.9635625] {
            let dpf = 0.02;
            let num_frames = 125usize;
            let window_end_sec = window_start_sec + (num_frames as f64) * dpf;
            for apply_sustain in [false, true] {
                let active = if apply_sustain { &sustain_notes } else { &raw_notes };
                let ref_primary = build_factored_frame_targets_with_bounds(
                    active, &pedals, true, num_frames, window_start_sec, window_end_sec, dpf, num_frames,
                );
                let ref_raw = build_factored_frame_targets_with_bounds(
                    &raw_notes, &pedals, true, num_frames, window_start_sec, window_end_sec, dpf, num_frames,
                );
                let (flat_444, dim_444) = idx.rasterize_window_at_sec_flat(
                    num_frames, window_start_sec, dpf, None, apply_sustain, false,
                );
                assert_eq!(dim_444, PACKED_TARGET_DIM);
                let (flat_620, dim_620) = idx.rasterize_window_at_sec_flat(
                    num_frames, window_start_sec, dpf, None, apply_sustain, true,
                );
                assert_eq!(dim_620, PACKED_TARGET_WITH_KEY_RELEASE_DIM);
                for f in 0..num_frames {
                    for c in 0..PACKED_TARGET_DIM {
                        assert_eq!(flat_444[f * dim_444 + c].to_bits(), ref_primary[f][c].to_bits());
                        assert_eq!(flat_620[f * dim_620 + c].to_bits(), ref_primary[f][c].to_bits());
                    }
                    for k in 0..NUM_PIANO_KEYS {
                        let exp_ko = if apply_sustain { ref_raw[f][OFFSET_OFFSET + k] } else { ref_primary[f][OFFSET_OFFSET + k] };
                        let exp_kf = if apply_sustain { ref_raw[f][FRAME_OFFSET + k] } else { ref_primary[f][FRAME_OFFSET + k] };
                        assert_eq!(flat_620[f * dim_620 + KEY_OFFSET_OFFSET + k].to_bits(), exp_ko.to_bits());
                        assert_eq!(flat_620[f * dim_620 + KEY_FRAME_OFFSET + k].to_bits(), exp_kf.to_bits());
                    }
                }
            }
        }

        // Exact sample-grid boundary & half-frame tie tests (Astra M1 reproducers):
        // 1) start_sample=2192 @ 16kHz (5s=80000 samples, 250 frames): onset at exact exclusive end 5.137s must be excluded!
        let end_boundary_notes = vec![NoteEvent {
            onset_sec: 5.137,
            offset_sec: 5.400,
            key: 39,
            velocity: 0.8,
        }];
        let grid_end = SampleWindowGrid::new(2192, 16_000, 80_000, 250);
        let end_targets = build_factored_frame_targets_at_sample_grid(
            &end_boundary_notes,
            &[],
            false,
            0.02,
            250,
            grid_end,
        );
        for f in 0..250 {
            assert_eq!(end_targets[f][VELOCITY_MASK_OFFSET + 39], 0.0);
        }

        // 2) start_sample=16 @ 16kHz: onset at 0.011s is exact +160 samples = +0.5 frames -> half-up rounds to frame 1!
        let half_tie_notes = vec![NoteEvent {
            onset_sec: 0.011,
            offset_sec: 0.200,
            key: 39,
            velocity: 0.8,
        }];
        let grid_tie = SampleWindowGrid::new(16, 16_000, 80_000, 250);
        let tie_targets = build_factored_frame_targets_at_sample_grid(
            &half_tie_notes,
            &[],
            false,
            0.02,
            250,
            grid_tie,
        );
        assert_eq!(tie_targets[0][VELOCITY_MASK_OFFSET + 39], 0.0);
        assert_eq!(tie_targets[1][VELOCITY_MASK_OFFSET + 39], 1.0);
        assert_eq!(tie_targets[0][FRAME_OFFSET + 39], 0.0);
        assert_eq!(tie_targets[1][FRAME_OFFSET + 39], 1.0);
    }
}
