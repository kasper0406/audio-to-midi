//! Manifest-backed phone-noise distractor bank and post-MixUp mixer.
//!
//! Reads plain PCM WAV (and FLAC via `ffmpeg`) clips listed in `<distractor_dir>/manifest.json`
//! without any RIR peak-trimming, 2-second truncation, or peak normalization. Decoded clips
//! are cached inside a byte-bounded LRU per `(bank_dir, split, sample_rate)` with file
//! fingerprint validation so worker processes stay memory-bounded while preserving 100%
//! bit-identical determinism across Rayon thread counts.

use crate::common::{
    NUM_PIANO_KEYS, PACKED_HEAD_DIM, PEDAL_MASK_INDEX, VELOCITY_MASK_OFFSET,
};

use once_cell::sync::Lazy;
use rand::prelude::*;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::f64::consts::PI;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, RwLock};
use std::time::UNIX_EPOCH;

// ---------------------------------------------------------------------------
// Safety & memory-budget constants
// ---------------------------------------------------------------------------

const MAX_JSON_DEPTH: usize = 32;
const MIN_SAMPLE_RATE_HZ: u32 = 1_000;
const MAX_SAMPLE_RATE_HZ: u32 = 384_000;
const MAX_CLIP_FILE_BYTES: u64 = 128 * 1024 * 1024; // 128 MiB on-disk cap per clip
const MAX_DECODED_CLIP_BYTES: usize = 64 * 1024 * 1024; // 64 MiB decoded f32 cap per clip
const DEFAULT_BANK_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024; // 256 MiB LRU per bank
const MAX_CACHED_BANKS: usize = 8;
const MIN_VALID_SNR_DB: f64 = -60.0;
const MAX_VALID_SNR_DB: f64 = 100.0;
const MAX_NON_SILENT_RETRIES: usize = 4;

// ---------------------------------------------------------------------------
// Minimal RFC-8259 JSON parser (depth-bounded, O(n) UTF-8 string decoding)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(m) => Some(m),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn parse(mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let val = self.parse_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(format!("Unexpected trailing characters at byte {}", self.pos));
        }
        Ok(val)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| "Unexpected end of JSON input".to_string())?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.expect_literal(b"true").map(|()| JsonValue::Bool(true)),
            b'f' => self.expect_literal(b"false").map(|()| JsonValue::Bool(false)),
            b'n' => self.expect_literal(b"null").map(|()| JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(format!(
                "Unexpected byte '{}' at position {}",
                other as char, self.pos
            )),
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("Invalid JSON literal at position {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("Expected '\"' at position {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    // `self.input` is already validated UTF-8, and `chunk_start..self.pos`
                    // starts and ends on ASCII delimiters, so slicing is O(1) and infallible.
                    out.push_str(&self.input[chunk_start..self.pos]);
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    out.push_str(&self.input[chunk_start..self.pos]);
                    self.pos += 1;
                    if self.pos >= self.bytes.len() {
                        return Err("Unterminated escape in JSON string".to_string());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.pos + 2 <= self.bytes.len()
                                    && self.bytes[self.pos] == b'\\'
                                    && self.bytes[self.pos + 1] == b'u'
                                {
                                    self.pos += 2;
                                    let low = self.parse_hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&low) {
                                        let combined = 0x10000
                                            + (((code as u32 - 0xD800) << 10)
                                                | (low as u32 - 0xDC00));
                                        if let Some(ch) = char::from_u32(combined) {
                                            out.push(ch);
                                            chunk_start = self.pos;
                                            continue;
                                        }
                                    }
                                }
                                return Err("Invalid UTF-16 surrogate pair in JSON string".to_string());
                            }
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "Invalid Unicode scalar in JSON string".to_string())?;
                            out.push(ch);
                        }
                        other => {
                            return Err(format!("Invalid escape '\\{}' in JSON string", other as char));
                        }
                    }
                    chunk_start = self.pos;
                }
                0x00..=0x1F => {
                    return Err(format!(
                        "Unescaped control character in JSON string at {}",
                        self.pos
                    ));
                }
                _ => {
                    // Valid UTF-8 continuation/leading bytes never contain ASCII 0x00..0x7F,
                    // so advancing byte-by-byte is strictly O(n) with zero suffix re-validation.
                    self.pos += 1;
                }
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("Truncated \\uXXXX escape in JSON string".to_string());
        }
        let mut val: u16 = 0;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(format!(
                        "Invalid hex byte 0x{:02X} in \\uXXXX escape at position {}",
                        b, self.pos
                    ));
                }
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("Invalid JSON number at position {}", start)),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("Expected digit after decimal point at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("Expected exponent digits at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let num_str = &self.input[start..self.pos];
        let val: f64 = num_str
            .parse()
            .map_err(|_| format!("Failed to parse JSON number '{}'", num_str))?;
        if !val.is_finite() {
            return Err(format!("Non-finite JSON number '{}'", num_str));
        }
        Ok(JsonValue::Number(val))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!(
                "JSON nesting depth exceeded maximum allowed limit ({})",
                MAX_JSON_DEPTH
            ));
        }
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let v = self.parse_value()?;
            items.push(v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("Expected ',' or ']' in JSON array at {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!(
                "JSON nesting depth exceeded maximum allowed limit ({})",
                MAX_JSON_DEPTH
            ));
        }
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("Expected ':' after object key at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(format!("Expected ',' or '}}' in JSON object at {}", self.pos)),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Plain PCM WAV / FLAC reader (NO peak trimming, NO 2 s truncation, NO norm)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) enum ClipAudio {
    Mono(Vec<f32>),
    Stereo(Vec<f32>, Vec<f32>),
}

impl ClipAudio {
    pub(crate) fn len(&self) -> usize {
        match self {
            ClipAudio::Mono(m) => m.len(),
            ClipAudio::Stereo(l, r) => l.len().min(r.len()),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn approx_bytes(&self) -> usize {
        match self {
            ClipAudio::Mono(m) => m.len().saturating_mul(std::mem::size_of::<f32>()),
            ClipAudio::Stereo(l, r) => l
                .len()
                .saturating_add(r.len())
                .saturating_mul(std::mem::size_of::<f32>()),
        }
    }

    #[inline]
    fn sample_pair(&self, idx: usize) -> (f32, f32) {
        match self {
            ClipAudio::Mono(m) => {
                let v = m[idx];
                (v, v)
            }
            ClipAudio::Stereo(l, r) => (l[idx], r[idx]),
        }
    }
}

fn validate_sample_rate(sr: u32, label: &str) -> Result<(), String> {
    if !(MIN_SAMPLE_RATE_HZ..=MAX_SAMPLE_RATE_HZ).contains(&sr) {
        return Err(format!(
            "{} sample_rate {} Hz is outside allowed range [{}..={}] Hz",
            label, sr, MIN_SAMPLE_RATE_HZ, MAX_SAMPLE_RATE_HZ
        ));
    }
    Ok(())
}

/// Resample a 1D signal from `src_sr` to `dst_sr` using a Blackman-windowed sinc anti-aliasing filter.
///
/// The kernel half-width scales with `ceil(src_sr / dst_sr)` (at least 16 taps per side) so
/// downsampling (e.g. 48 kHz -> 16 kHz) achieves strong stopband attenuation (>55 dB) while
/// bounding output allocations against pathological headers.
fn resample_1d_rate(
    input: &[f32],
    src_sr: u32,
    dst_sr: u32,
    max_output_samples: usize,
) -> Result<Vec<f32>, String> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    validate_sample_rate(src_sr, "input")?;
    validate_sample_rate(dst_sr, "target")?;
    if src_sr == dst_sr {
        if input.len() > max_output_samples {
            return Err(format!(
                "Audio clip length {} samples exceeds memory cap {} samples",
                input.len(),
                max_output_samples
            ));
        }
        return Ok(input.to_vec());
    }

    let ratio = (src_sr as f64) / (dst_sr as f64);
    let out_len_f = ((input.len() as f64) / ratio).round();
    if !out_len_f.is_finite() || out_len_f < 1.0 || out_len_f > (max_output_samples as f64) {
        return Err(format!(
            "Resampled audio length ({:.0} samples from {} Hz -> {} Hz) exceeds cap {} samples",
            out_len_f, src_sr, dst_sr, max_output_samples
        ));
    }
    let out_len = out_len_f as usize;

    // Scale kernel half-width with downsampling factor for clean anti-aliasing
    let half_width: isize = ((16.0 * ratio.max(1.0)).ceil() as isize).clamp(16, 128);
    let half_width_f = half_width as f64;
    let cutoff = (1.0 / ratio).min(1.0);
    let n = input.len();
    let mut output = vec![0.0f32; out_len];

    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let center = src_pos.floor() as isize;
        let k_start = (center - half_width + 1).max(0);
        let k_end = (center + half_width).min((n as isize) - 1);
        let mut acc = 0.0f64;
        let mut weight_sum = 0.0f64;
        for k in k_start..=k_end {
            let x = src_pos - (k as f64);
            if x.abs() >= half_width_f {
                continue;
            }
            let sinc_arg = PI * x * cutoff;
            let sinc = if sinc_arg.abs() < 1e-12 {
                cutoff
            } else {
                sinc_arg.sin() / (PI * x)
            };
            // Symmetric Blackman window over [-half_width, +half_width]
            let u = PI * x / half_width_f;
            let window = 0.42 + 0.50 * u.cos() + 0.08 * (2.0 * u).cos();
            let w = sinc * window;
            acc += (input[k as usize] as f64) * w;
            weight_sum += w;
        }
        if weight_sum.abs() > 1e-12 {
            output[i] = (acc / weight_sum) as f32;
        }
    }
    Ok(output)
}

/// Read a plain PCM/IEEE-float RIFF/WAVE file without peak trimming, truncation, or normalization.
pub(crate) fn read_plain_wav(path: &Path, target_sample_rate: u32) -> Result<ClipAudio, String> {
    validate_sample_rate(target_sample_rate, "target")?;
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Failed to stat WAV file '{}': {}", path.display(), e))?;
    if meta.len() > MAX_CLIP_FILE_BYTES {
        return Err(format!(
            "WAV file '{}' ({} bytes) exceeds maximum allowed size ({} bytes)",
            path.display(),
            meta.len(),
            MAX_CLIP_FILE_BYTES
        ));
    }

    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read WAV file '{}': {}", path.display(), e))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("Invalid RIFF/WAVE header in '{}'", path.display()));
    }

    let mut pos = 12usize;
    let mut audio_format: u16 = 0;
    let mut num_channels: u16 = 0;
    let mut file_sr: u32 = 0;
    let mut bits_per_sample: u16 = 0;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(
            bytes[pos + 4..pos + 8]
                .try_into()
                .map_err(|_| "Truncated WAV chunk size".to_string())?,
        ) as usize;
        pos += 8;
        let available = bytes.len().saturating_sub(pos);
        if chunk_size > available {
            return Err(format!(
                "Truncated WAV chunk '{}' in '{}' (declared {} bytes, only {} bytes remaining)",
                String::from_utf8_lossy(chunk_id),
                path.display(),
                chunk_size,
                available
            ));
        }
        let chunk = &bytes[pos..pos + chunk_size];

        if chunk_id == b"fmt " {
            if chunk.len() < 16 {
                return Err(format!("Truncated 'fmt ' chunk in '{}'", path.display()));
            }
            let raw_fmt = u16::from_le_bytes(chunk[0..2].try_into().unwrap());
            num_channels = u16::from_le_bytes(chunk[2..4].try_into().unwrap());
            file_sr = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(chunk[14..16].try_into().unwrap());
            audio_format = if raw_fmt == 0xFFFE {
                if chunk.len() < 40 {
                    return Err(format!(
                        "Truncated WAVE_FORMAT_EXTENSIBLE 'fmt ' chunk in '{}'",
                        path.display()
                    ));
                }
                u16::from_le_bytes(chunk[24..26].try_into().unwrap())
            } else {
                raw_fmt
            };
        } else if chunk_id == b"data" {
            data_slice = Some(chunk);
        }

        pos = pos.saturating_add(chunk_size).saturating_add(chunk_size & 1);
    }

    let data = data_slice.ok_or_else(|| format!("Missing 'data' chunk in '{}'", path.display()))?;
    if num_channels == 0 {
        return Err(format!("Invalid WAV channel count 0 in '{}'", path.display()));
    }
    validate_sample_rate(file_sr, "WAV")?;

    let bytes_per_sample = (bits_per_sample / 8) as usize;
    let frame_bytes = bytes_per_sample
        .checked_mul(num_channels as usize)
        .ok_or_else(|| format!("Overflow computing frame_bytes in '{}'", path.display()))?;
    if bytes_per_sample == 0 || frame_bytes == 0 || bits_per_sample % 8 != 0 {
        return Err(format!(
            "Unsupported bits_per_sample={} in '{}'",
            bits_per_sample,
            path.display()
        ));
    }
    if data.len() % frame_bytes != 0 {
        return Err(format!(
            "Truncated WAV 'data' chunk in '{}': {} bytes is not a multiple of frame size {}",
            path.display(),
            data.len(),
            frame_bytes
        ));
    }

    let decode_sample = |s_bytes: &[u8]| -> Result<f32, String> {
        let v = match (audio_format, bits_per_sample) {
            (1, 8) => (s_bytes[0] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes(s_bytes.try_into().unwrap()) as f32 / 32768.0,
            (1, 24) => {
                let raw = ((s_bytes[0] as i32)
                    | ((s_bytes[1] as i32) << 8)
                    | ((s_bytes[2] as i32) << 16))
                    << 8
                    >> 8;
                raw as f32 / 8388608.0
            }
            (1, 32) => i32::from_le_bytes(s_bytes.try_into().unwrap()) as f32 / 2147483648.0,
            (3, 32) => f32::from_le_bytes(s_bytes.try_into().unwrap()),
            (3, 64) => f64::from_le_bytes(s_bytes.try_into().unwrap()) as f32,
            _ => {
                return Err(format!(
                    "Unsupported WAV format={} bits_per_sample={} in '{}'",
                    audio_format,
                    bits_per_sample,
                    path.display()
                ));
            }
        };
        Ok(if v.is_finite() { v } else { 0.0 })
    };

    let num_frames = data.len() / frame_bytes;
    if num_frames == 0 {
        return Err(format!("Empty audio data in '{}'", path.display()));
    }

    let max_samples_mono = MAX_DECODED_CLIP_BYTES / std::mem::size_of::<f32>();
    let max_samples_stereo = MAX_DECODED_CLIP_BYTES / (2 * std::mem::size_of::<f32>());
    let input_cap_frames = if num_channels == 2 {
        max_samples_stereo
    } else {
        max_samples_mono
    };
    if num_frames > input_cap_frames {
        return Err(format!(
            "WAV file '{}' frame count {} exceeds decoded memory cap {} frames",
            path.display(),
            num_frames,
            input_cap_frames
        ));
    }

    if num_channels == 1 {
        let mut mono = Vec::with_capacity(num_frames);
        for frame in data.chunks_exact(frame_bytes) {
            mono.push(decode_sample(frame)?);
        }
        let mono = resample_1d_rate(&mono, file_sr, target_sample_rate, max_samples_mono)?;
        Ok(ClipAudio::Mono(mono))
    } else {
        let ch_count = num_channels as usize;
        if ch_count == 2 {
            let mut left = Vec::with_capacity(num_frames);
            let mut right = Vec::with_capacity(num_frames);
            for frame in data.chunks_exact(frame_bytes) {
                left.push(decode_sample(&frame[0..bytes_per_sample])?);
                right.push(decode_sample(&frame[bytes_per_sample..2 * bytes_per_sample])?);
            }
            let left = resample_1d_rate(&left, file_sr, target_sample_rate, max_samples_stereo)?;
            let right = resample_1d_rate(&right, file_sr, target_sample_rate, max_samples_stereo)?;
            if left == right {
                Ok(ClipAudio::Mono(left))
            } else {
                Ok(ClipAudio::Stereo(left, right))
            }
        } else {
            let mut mono = Vec::with_capacity(num_frames);
            for frame in data.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for ch in 0..ch_count {
                    sum += decode_sample(&frame[ch * bytes_per_sample..(ch + 1) * bytes_per_sample])?;
                }
                mono.push(sum / (ch_count as f32));
            }
            let mono = resample_1d_rate(&mono, file_sr, target_sample_rate, max_samples_mono)?;
            Ok(ClipAudio::Mono(mono))
        }
    }
}

/// Probe native channel count via `ffprobe` so mono FLAC files decode with exact 0 dB parity
/// (avoiding FFmpeg's -3 dB mono-to-stereo pan attenuation).
pub(crate) fn probe_audio_channels_ffprobe(path: &Path) -> Option<u32> {
    let output = Command::new("ffprobe")
        .arg("-v")
        .arg("error")
        .arg("-select_streams")
        .arg("a:0")
        .arg("-show_entries")
        .arg("stream=channels")
        .arg("-of")
        .arg("default=noprint_wrappers=1:nokey=1")
        .arg(path)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.trim().parse::<u32>().ok().filter(|&c| c > 0)
}

/// Decode a FLAC (or non-WAV) audio clip via `ffmpeg` to plain float32 PCM without normalization,
/// enforcing a strict memory budget on decoded stdout bytes.
fn read_audio_via_ffmpeg(path: &Path, target_sample_rate: u32) -> Result<ClipAudio, String> {
    validate_sample_rate(target_sample_rate, "target")?;
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Failed to stat audio file '{}': {}", path.display(), e))?;
    if meta.len() > MAX_CLIP_FILE_BYTES {
        return Err(format!(
            "Audio file '{}' ({} bytes) exceeds maximum allowed size ({} bytes)",
            path.display(),
            meta.len(),
            MAX_CLIP_FILE_BYTES
        ));
    }

    // Decode mono natively as 1-channel so we duplicate L=R at 0 dB (matching WAV reader)
    let decode_channels: u32 = match probe_audio_channels_ffprobe(path) {
        Some(2) => 2,
        Some(_) => 1,
        None => 1,
    };

    let mut child = Command::new("ffmpeg")
        .arg("-v")
        .arg("error")
        .arg("-i")
        .arg(path)
        .arg("-ac")
        .arg(decode_channels.to_string())
        .arg("-ar")
        .arg(target_sample_rate.to_string())
        .arg("-f")
        .arg("f32le")
        .arg("pipe:1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("Failed to invoke ffmpeg for '{}': {}", path.display(), e))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Failed to capture ffmpeg stdout".to_string())?;
    let mut bytes = Vec::new();
    let mut limited = stdout.by_ref().take((MAX_DECODED_CLIP_BYTES + 1) as u64);
    limited
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Failed reading ffmpeg stdout for '{}': {}", path.display(), e))?;

    if bytes.len() > MAX_DECODED_CLIP_BYTES {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!(
            "Decoded audio from '{}' exceeded memory cap ({} bytes)",
            path.display(),
            MAX_DECODED_CLIP_BYTES
        ));
    }

    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting on ffmpeg for '{}': {}", path.display(), e))?;
    if !status.success() {
        return Err(format!(
            "ffmpeg failed decoding '{}' (status {:?})",
            path.display(),
            status.code()
        ));
    }

    if decode_channels == 1 {
        let count = bytes.len() / 4;
        if count == 0 {
            return Err(format!("Decoded empty audio from '{}'", path.display()));
        }
        let mut mono = Vec::with_capacity(count);
        for chunk in bytes.chunks_exact(4) {
            let s = f32::from_le_bytes(chunk.try_into().unwrap());
            mono.push(if s.is_finite() { s } else { 0.0 });
        }
        Ok(ClipAudio::Mono(mono))
    } else {
        let pair_count = bytes.len() / 8;
        if pair_count == 0 {
            return Err(format!("Decoded empty audio from '{}'", path.display()));
        }
        let mut left = Vec::with_capacity(pair_count);
        let mut right = Vec::with_capacity(pair_count);
        let mut identical = true;
        for chunk in bytes.chunks_exact(8) {
            let l = f32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let r = f32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let l = if l.is_finite() { l } else { 0.0 };
            let r = if r.is_finite() { r } else { 0.0 };
            if l != r {
                identical = false;
            }
            left.push(l);
            right.push(r);
        }
        if identical {
            Ok(ClipAudio::Mono(left))
        } else {
            Ok(ClipAudio::Stereo(left, right))
        }
    }
}

pub(crate) fn read_plain_audio(path: &Path, target_sample_rate: u32) -> Result<ClipAudio, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "wav" => read_plain_wav(path, target_sample_rate),
        "flac" | "ogg" | "aif" | "aiff" | "mp3" | "m4a" | "aac" => {
            read_audio_via_ffmpeg(path, target_sample_rate)
        }
        _ => read_plain_wav(path, target_sample_rate)
            .or_else(|_| read_audio_via_ffmpeg(path, target_sample_rate)),
    }
}

// ---------------------------------------------------------------------------
// Manifest types, defaults, path confinement, and byte-bounded LRU caches
// ---------------------------------------------------------------------------

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub(crate) enum ClipMode {
    Continuous,
    Transient,
    MultiBurst,
}

impl ClipMode {
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "continuous" | "bed" | "background" => Ok(ClipMode::Continuous),
            "transient" | "burst" => Ok(ClipMode::Transient),
            "multi_burst" | "multiburst" | "clicks" => Ok(ClipMode::MultiBurst),
            other => Err(format!(
                "Invalid distractor clip mode '{}'; expected 'continuous', 'transient', 'burst', or 'multi_burst'",
                other
            )),
        }
    }
}

fn default_category_weight(category: &str) -> f64 {
    match category.to_ascii_lowercase().as_str() {
        "speech" | "whispers" | "speech_whispers" => 0.30,
        "room_hum" | "room_tone" | "hvac" | "street" | "ambient" => 0.25,
        "cough_clap" | "applause" | "cough" | "clap" => 0.15,
        "key_clicks" | "pedal_thumps" | "mechanical" => 0.10,
        "handling" | "page_turn" | "rustle" => 0.10,
        "metronome" => 0.05,
        "singing" | "humming" => 0.05,
        _ => 0.10,
    }
}

fn default_category_snr_range(category: &str) -> (f64, f64) {
    match category.to_ascii_lowercase().as_str() {
        "speech" | "whispers" | "speech_whispers" | "ambient" | "cough_clap" | "applause" => {
            (12.0, 28.0)
        }
        "key_clicks" | "pedal_thumps" | "metronome" | "mechanical" | "handling" | "page_turn" => {
            (15.0, 30.0)
        }
        "room_hum" | "room_tone" | "hvac" | "street" => (20.0, 35.0),
        "singing" | "humming" => (18.0, 30.0),
        _ => (15.0, 30.0),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileFingerprint {
    len: u64,
    mtime_nanos: u128,
}

fn file_fingerprint(path: &Path) -> Result<FileFingerprint, String> {
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("Failed to stat '{}': {}", path.display(), e))?;
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Ok(FileFingerprint {
        len: meta.len(),
        mtime_nanos,
    })
}

#[derive(Debug)]
struct CachedClipRecord {
    fingerprint: FileFingerprint,
    audio: Arc<ClipAudio>,
    bytes: usize,
}

#[derive(Debug)]
struct ClipLruCache {
    max_bytes: usize,
    total_bytes: usize,
    map: HashMap<usize, CachedClipRecord>,
    order: VecDeque<usize>,
}

impl ClipLruCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get(&mut self, idx: usize, fp: &FileFingerprint) -> Option<Arc<ClipAudio>> {
        let hit = match self.map.get(&idx) {
            Some(rec) if &rec.fingerprint == fp => Some(Arc::clone(&rec.audio)),
            _ => None,
        };
        if hit.is_some() {
            if let Some(pos) = self.order.iter().position(|&k| k == idx) {
                self.order.remove(pos);
            }
            self.order.push_back(idx);
        }
        hit
    }

    fn insert(&mut self, idx: usize, fp: FileFingerprint, audio: Arc<ClipAudio>) {
        let bytes = audio.approx_bytes();
        if let Some(old) = self.map.remove(&idx) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
            if let Some(pos) = self.order.iter().position(|&k| k == idx) {
                self.order.remove(pos);
            }
        }
        if bytes > self.max_bytes {
            // Clip alone exceeds cache budget; serve without pinning in RAM
            return;
        }
        while self.total_bytes.saturating_add(bytes) > self.max_bytes {
            let Some(evict_idx) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.map.remove(&evict_idx) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.bytes);
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(bytes);
        self.map.insert(
            idx,
            CachedClipRecord {
                fingerprint: fp,
                audio,
                bytes,
            },
        );
        self.order.push_back(idx);
    }
}

#[derive(Debug)]
pub(crate) struct DistractorEntry {
    pub(crate) rel_path: String,
    pub(crate) category: String,
    pub(crate) mode: ClipMode,
    pub(crate) snr_min_db: f64,
    pub(crate) snr_max_db: f64,
    pub(crate) weight: f64,
}

#[derive(Debug)]
struct CategoryBucket {
    entry_indices: Vec<usize>,
    entry_cumulative_weights: Vec<f64>,
    entry_weight_total: f64,
}

#[derive(Debug)]
pub(crate) struct DistractorBank {
    canonical_dir: PathBuf,
    entries: Vec<DistractorEntry>,
    categories: Vec<CategoryBucket>,
    category_cumulative_weights: Vec<f64>,
    category_weight_total: f64,
    clip_cache: Mutex<ClipLruCache>,
}

struct CachedBankEntry {
    fingerprint: FileFingerprint,
    bank: Arc<DistractorBank>,
}

struct BankCacheState {
    map: HashMap<(PathBuf, String, u32), CachedBankEntry>,
    order: VecDeque<(PathBuf, String, u32)>,
}

static DISTRACTOR_BANK_CACHE: Lazy<RwLock<BankCacheState>> = Lazy::new(|| {
    RwLock::new(BankCacheState {
        map: HashMap::new(),
        order: VecDeque::new(),
    })
});

fn resolve_confined_path(canonical_base: &Path, rel: &str) -> Result<PathBuf, String> {
    let rel_path = Path::new(rel);
    if rel.is_empty() || rel_path.is_absolute() {
        return Err(format!(
            "Distractor manifest path '{}' must be a non-empty relative path",
            rel
        ));
    }
    for comp in rel_path.components() {
        if matches!(
            comp,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(format!(
                "Distractor manifest path '{}' must not traverse outside distractor_dir",
                rel
            ));
        }
    }
    let joined = canonical_base.join(rel_path);
    let canonical_target = std::fs::canonicalize(&joined).map_err(|e| {
        format!(
            "Distractor audio file '{}' referenced in manifest could not be resolved: {}",
            joined.display(),
            e
        )
    })?;
    if !canonical_target.starts_with(canonical_base) {
        return Err(format!(
            "Distractor audio path '{}' resolves outside distractor_dir '{}'",
            rel,
            canonical_base.display()
        ));
    }
    if !canonical_target.is_file() {
        return Err(format!(
            "Distractor audio path '{}' is not a regular file",
            rel
        ));
    }
    Ok(canonical_target)
}

impl DistractorBank {
    pub(crate) fn load_cached(
        distractor_dir: &str,
        split: &str,
        target_sample_rate: u32,
    ) -> Result<Arc<DistractorBank>, String> {
        validate_sample_rate(target_sample_rate, "target")?;
        let dir_path = PathBuf::from(distractor_dir);
        let canonical_dir = std::fs::canonicalize(&dir_path).map_err(|e| {
            format!(
                "Failed to resolve distractor_dir '{}': {}",
                dir_path.display(),
                e
            )
        })?;
        if !canonical_dir.is_dir() {
            return Err(format!(
                "distractor_dir '{}' is not a directory",
                canonical_dir.display()
            ));
        }
        let manifest_path = canonical_dir.join("manifest.json");
        let fp = file_fingerprint(&manifest_path)?;
        let cache_key = (canonical_dir.clone(), split.to_string(), target_sample_rate);

        if let Ok(guard) = DISTRACTOR_BANK_CACHE.read() {
            if let Some(cached) = guard.map.get(&cache_key) {
                if cached.fingerprint == fp {
                    return Ok(Arc::clone(&cached.bank));
                }
            }
        }

        let bank = Arc::new(Self::load_from_disk(
            &canonical_dir,
            &manifest_path,
            split,
            target_sample_rate,
            DEFAULT_BANK_CACHE_MAX_BYTES,
        )?);

        if let Ok(mut guard) = DISTRACTOR_BANK_CACHE.write() {
            if let Some(pos) = guard.order.iter().position(|k| k == &cache_key) {
                guard.order.remove(pos);
            }
            guard.map.insert(
                cache_key.clone(),
                CachedBankEntry {
                    fingerprint: fp,
                    bank: Arc::clone(&bank),
                },
            );
            guard.order.push_back(cache_key);
            while guard.order.len() > MAX_CACHED_BANKS {
                if let Some(oldest) = guard.order.pop_front() {
                    guard.map.remove(&oldest);
                }
            }
        }
        Ok(bank)
    }

    fn load_from_disk(
        canonical_dir: &Path,
        manifest_path: &Path,
        split: &str,
        target_sample_rate: u32,
        cache_max_bytes: usize,
    ) -> Result<Self, String> {
        validate_sample_rate(target_sample_rate, "target")?;
        let raw = std::fs::read_to_string(manifest_path).map_err(|e| {
            format!(
                "Failed to read distractor manifest '{}': {}",
                manifest_path.display(),
                e
            )
        })?;
        let root = JsonParser::new(&raw)
            .parse()
            .map_err(|e| format!("Failed to parse '{}': {}", manifest_path.display(), e))?;
        let obj = root.as_object().ok_or_else(|| {
            format!(
                "Manifest '{}' root must be a JSON object",
                manifest_path.display()
            )
        })?;

        // Validate manifest version == 1
        let version = obj
            .get("version")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| {
                format!(
                    "Manifest '{}' missing numeric 'version' field (expected 1)",
                    manifest_path.display()
                )
            })?;
        if (version - 1.0).abs() > 1e-9 {
            return Err(format!(
                "Unsupported distractor manifest version {} in '{}' (expected 1)",
                version,
                manifest_path.display()
            ));
        }

        let mut custom_cat_weights: BTreeMap<String, f64> = BTreeMap::new();
        if let Some(cw_val) = obj.get("category_weights") {
            let cw_obj = cw_val.as_object().ok_or_else(|| {
                "Manifest 'category_weights' must be a JSON object mapping category -> weight"
                    .to_string()
            })?;
            for (k, v) in cw_obj {
                let w = v.as_f64().ok_or_else(|| {
                    format!("Manifest category_weights['{}'] must be a finite number", k)
                })?;
                if !w.is_finite() || w < 0.0 {
                    return Err(format!(
                        "Manifest category_weights['{}'] must be finite and >= 0, got {}",
                        k, w
                    ));
                }
                custom_cat_weights.insert(k.clone(), w);
            }
        }

        let entries_val = obj
            .get("entries")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                format!(
                    "Manifest '{}' must contain an 'entries' array",
                    manifest_path.display()
                )
            })?;

        let mut entries: Vec<DistractorEntry> = Vec::new();
        for (i, item) in entries_val.iter().enumerate() {
            let item_obj = item
                .as_object()
                .ok_or_else(|| format!("Manifest entries[{}] must be an object", i))?;

            let entry_split = match item_obj.get("split") {
                None => "train",
                Some(v) => v.as_str().ok_or_else(|| {
                    format!("Manifest entries[{}].split must be a string", i)
                })?,
            };
            if entry_split != split {
                continue;
            }

            let rel_path = item_obj
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("Manifest entries[{}] missing string 'path'", i))?
                .to_string();
            let _resolved_path = resolve_confined_path(canonical_dir, &rel_path)?;

            let category = item_obj
                .get("category")
                .and_then(|v| v.as_str())
                .ok_or_else(|| format!("Manifest entries[{}] missing string 'category'", i))?
                .to_string();
            if category.is_empty() {
                return Err(format!("Manifest entries[{}] has empty 'category'", i));
            }

            let mode = match item_obj.get("mode") {
                None | Some(JsonValue::Null) => ClipMode::Continuous,
                Some(v) => {
                    let s = v.as_str().ok_or_else(|| {
                        format!("Manifest entries[{}].mode must be a string", i)
                    })?;
                    ClipMode::from_str(s)?
                }
            };

            let (def_min, def_max) = default_category_snr_range(&category);
            let snr_min_db = match item_obj.get("snr_min_db") {
                Some(v) if !matches!(v, JsonValue::Null) => v
                    .as_f64()
                    .ok_or_else(|| format!("Manifest entries[{}].snr_min_db must be a number", i))?,
                _ => def_min,
            };
            let snr_max_db = match item_obj.get("snr_max_db") {
                Some(v) if !matches!(v, JsonValue::Null) => v
                    .as_f64()
                    .ok_or_else(|| format!("Manifest entries[{}].snr_max_db must be a number", i))?,
                _ => def_max,
            };
            if !snr_min_db.is_finite()
                || !snr_max_db.is_finite()
                || snr_min_db < MIN_VALID_SNR_DB
                || snr_max_db > MAX_VALID_SNR_DB
                || snr_min_db > snr_max_db
            {
                return Err(format!(
                    "Manifest entries[{}] has invalid SNR range [{}, {}] (expected finite within [{}, {}] with min <= max)",
                    i, snr_min_db, snr_max_db, MIN_VALID_SNR_DB, MAX_VALID_SNR_DB
                ));
            }

            let weight = match item_obj.get("weight") {
                Some(v) if !matches!(v, JsonValue::Null) => v
                    .as_f64()
                    .ok_or_else(|| format!("Manifest entries[{}].weight must be a number", i))?,
                _ => 1.0,
            };
            if !weight.is_finite() || weight <= 0.0 {
                return Err(format!(
                    "Manifest entries[{}].weight must be finite and > 0, got {}",
                    i, weight
                ));
            }

            entries.push(DistractorEntry {
                rel_path,
                category,
                mode,
                snr_min_db,
                snr_max_db,
                weight,
            });
        }

        if entries.is_empty() {
            return Err(format!(
                "Distractor manifest '{}' contains 0 entries for split '{}'",
                manifest_path.display(),
                split
            ));
        }

        // Deterministic sort by (category, rel_path)
        entries.sort_by(|a, b| {
            a.category
                .cmp(&b.category)
                .then_with(|| a.rel_path.cmp(&b.rel_path))
        });

        let mut by_cat: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, e) in entries.iter().enumerate() {
            by_cat.entry(e.category.clone()).or_default().push(idx);
        }

        let mut categories = Vec::new();
        let mut category_cumulative_weights = Vec::new();
        let mut cat_total = 0.0f64;

        for (cat_name, idxs) in by_cat {
            let cat_weight = custom_cat_weights
                .get(&cat_name)
                .copied()
                .unwrap_or_else(|| default_category_weight(&cat_name));
            if cat_weight <= 0.0 {
                continue;
            }
            let mut cum = Vec::with_capacity(idxs.len());
            let mut total = 0.0f64;
            for &idx in &idxs {
                total += entries[idx].weight;
                if !total.is_finite() {
                    return Err(format!(
                        "Entry weight sum overflowed to non-finite in category '{}'",
                        cat_name
                    ));
                }
                cum.push(total);
            }
            cat_total += cat_weight;
            if !cat_total.is_finite() {
                return Err("Category weight sum overflowed to non-finite".to_string());
            }
            category_cumulative_weights.push(cat_total);
            categories.push(CategoryBucket {
                entry_indices: idxs,
                entry_cumulative_weights: cum,
                entry_weight_total: total,
            });
        }

        if categories.is_empty() || !cat_total.is_finite() || cat_total <= 0.0 {
            return Err(format!(
                "Distractor manifest '{}' has zero total positive category weight for split '{}'",
                manifest_path.display(),
                split
            ));
        }

        Ok(Self {
            canonical_dir: canonical_dir.to_path_buf(),
            entries,
            categories,
            category_cumulative_weights,
            category_weight_total: cat_total,
            clip_cache: Mutex::new(ClipLruCache::new(cache_max_bytes)),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    fn get_or_load_clip(&self, entry_idx: usize, sample_rate: u32) -> Result<Arc<ClipAudio>, String> {
        let entry = &self.entries[entry_idx];
        // Re-verify confinement and check current file fingerprint so on-disk edits invalidate cache
        let resolved = resolve_confined_path(&self.canonical_dir, &entry.rel_path)?;
        let fp = file_fingerprint(&resolved)?;

        if let Ok(mut cache) = self.clip_cache.lock() {
            if let Some(hit) = cache.get(entry_idx, &fp) {
                return Ok(hit);
            }
        }

        let decoded = Arc::new(read_plain_audio(&resolved, sample_rate)?);
        if let Ok(mut cache) = self.clip_cache.lock() {
            cache.insert(entry_idx, fp, Arc::clone(&decoded));
        }
        Ok(decoded)
    }

    fn sample_entry_index(&self, rng: &mut impl Rng) -> usize {
        let u_cat = rng.gen::<f64>() * self.category_weight_total;
        let cat_idx = match self
            .category_cumulative_weights
            .binary_search_by(|w| w.partial_cmp(&u_cat).unwrap_or(std::cmp::Ordering::Less))
        {
            Ok(i) => i.min(self.categories.len() - 1),
            Err(i) => i.min(self.categories.len() - 1),
        };
        let bucket = &self.categories[cat_idx];
        let u_entry = rng.gen::<f64>() * bucket.entry_weight_total;
        let local_idx = match bucket
            .entry_cumulative_weights
            .binary_search_by(|w| w.partial_cmp(&u_entry).unwrap_or(std::cmp::Ordering::Less))
        {
            Ok(i) => i.min(bucket.entry_indices.len() - 1),
            Err(i) => i.min(bucket.entry_indices.len() - 1),
        };
        bucket.entry_indices[local_idx]
    }
}

// ---------------------------------------------------------------------------
// Signal extraction, raised-cosine envelopes, and exact mono-downmix SNR mixing
// ---------------------------------------------------------------------------

const PIANO_RMS_FLOOR: f64 = 1e-5;
const DISTRACTOR_SILENCE_FLOOR: f64 = 1e-7;

fn mono_downmix_rms_slice(left: &[f32], right: &[f32]) -> f64 {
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

fn mono_downmix_rms_intervals(
    left: &[f32],
    right: &[f32],
    intervals: &[(usize, usize)],
) -> f64 {
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    let n = left.len().min(right.len());
    for &(start, end) in intervals {
        let s = start.min(n);
        let e = end.min(n);
        for i in s..e {
            let m = 0.5 * ((left[i] as f64) + (right[i] as f64));
            sum_sq += m * m;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / (count as f64)).sqrt()
    }
}

fn mono_downmix_rms_mask(left: &[f32], right: &[f32], mask: &[bool]) -> f64 {
    let n = left.len().min(right.len()).min(mask.len());
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for i in 0..n {
        if mask[i] {
            let m = 0.5 * ((left[i] as f64) + (right[i] as f64));
            sum_sq += m * m;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum_sq / (count as f64)).sqrt()
    }
}

/// Extract a crop of exact length `target_len` from `clip`, tiling with short crossfade if shorter.
fn extract_crop(
    clip: &ClipAudio,
    target_len: usize,
    sample_rate: u32,
    rng: &mut impl Rng,
) -> (Vec<f32>, Vec<f32>) {
    let clip_len = clip.len();
    if target_len == 0 || clip_len == 0 {
        return (vec![0.0; target_len], vec![0.0; target_len]);
    }

    if clip_len >= target_len {
        let max_start = clip_len - target_len;
        let attempts = if max_start == 0 { 1 } else { 4 };
        let mut best_start = 0usize;
        let mut best_rms = -1.0f64;
        for attempt in 0..attempts {
            let start = if max_start == 0 {
                0
            } else {
                rng.gen_range(0..=max_start)
            };
            let mut sum_sq = 0.0f64;
            for i in 0..target_len {
                let (l, r) = clip.sample_pair(start + i);
                let m = 0.5 * ((l as f64) + (r as f64));
                sum_sq += m * m;
            }
            let rms = (sum_sq / (target_len as f64)).sqrt();
            if rms > best_rms {
                best_rms = rms;
                best_start = start;
            }
            if attempt == 0 && rms > 1e-4 {
                break;
            }
        }
        let mut out_l = Vec::with_capacity(target_len);
        let mut out_r = Vec::with_capacity(target_len);
        for i in 0..target_len {
            let (l, r) = clip.sample_pair(best_start + i);
            out_l.push(l);
            out_r.push(r);
        }
        return (out_l, out_r);
    }

    let start_offset = rng.gen_range(0..clip_len);
    let fade_len = ((0.02 * sample_rate as f64).round() as usize)
        .min(clip_len / 4)
        .max(1);
    let mut out_l = vec![0.0f32; target_len];
    let mut out_r = vec![0.0f32; target_len];
    for i in 0..target_len {
        let pos = (start_offset + i) % clip_len;
        let (mut l, mut r) = clip.sample_pair(pos);
        if i >= clip_len - start_offset && fade_len > 1 {
            let dist_from_start = pos;
            let dist_to_end = clip_len - 1 - pos;
            if dist_from_start < fade_len {
                let g = 0.5 * (1.0 - (PI * (dist_from_start as f64) / (fade_len as f64)).cos());
                l *= g as f32;
                r *= g as f32;
            } else if dist_to_end < fade_len {
                let g = 0.5 * (1.0 - (PI * (dist_to_end as f64) / (fade_len as f64)).cos());
                l *= g as f32;
                r *= g as f32;
            }
        }
        out_l[i] = l;
        out_r[i] = r;
    }
    (out_l, out_r)
}

/// Apply raised-cosine fade-in and fade-out of `ramp_samples` in place.
fn apply_raised_cosine_ramps(left: &mut [f32], right: &mut [f32], ramp_samples: usize) {
    let n = left.len().min(right.len());
    let ramp = ramp_samples.min(n / 4);
    if ramp == 0 {
        return;
    }
    let denom = ramp as f64;
    for i in 0..ramp {
        let gain = (0.5 * (1.0 - (PI * (i as f64) / denom).cos())) as f32;
        left[i] *= gain;
        right[i] *= gain;
        let tail = n - 1 - i;
        left[tail] *= gain;
        right[tail] *= gain;
    }
}

/// Render a distractor clip into a full-window buffer `(left, right)` and return active intervals.
fn render_distractor_window(
    clip: &ClipAudio,
    mode: ClipMode,
    window_len: usize,
    sample_rate: u32,
    rng: &mut impl Rng,
) -> (Vec<f32>, Vec<f32>, Vec<(usize, usize)>) {
    let sr = sample_rate.max(1) as f64;
    if window_len == 0 || clip.is_empty() {
        return (vec![0.0; window_len], vec![0.0; window_len], vec![]);
    }

    match mode {
        ClipMode::Continuous => {
            let (dl, dr) = extract_crop(clip, window_len, sample_rate, rng);
            (dl, dr, vec![(0, window_len)])
        }
        ClipMode::Transient => {
            let min_burst = ((0.3 * sr).round() as usize).max(1).min(window_len);
            let max_burst = ((3.0 * sr).round() as usize)
                .min(window_len)
                .min(clip.len().max(min_burst))
                .max(min_burst);
            let burst_len = if min_burst == max_burst {
                min_burst
            } else {
                rng.gen_range(min_burst..=max_burst)
            };
            let (mut bl, mut br) = extract_crop(clip, burst_len, sample_rate, rng);
            let ramp_secs = rng.gen_range(0.010..=0.030);
            let ramp_samples = (ramp_secs * sr).round() as usize;
            apply_raised_cosine_ramps(&mut bl, &mut br, ramp_samples);

            let max_pos = window_len.saturating_sub(burst_len);
            let start = if max_pos == 0 {
                0
            } else {
                rng.gen_range(0..=max_pos)
            };
            let end = start + burst_len;

            let mut out_l = vec![0.0f32; window_len];
            let mut out_r = vec![0.0f32; window_len];
            out_l[start..end].copy_from_slice(&bl);
            out_r[start..end].copy_from_slice(&br);
            (out_l, out_r, vec![(start, end)])
        }
        ClipMode::MultiBurst => {
            let min_seg = ((0.15 * sr).round() as usize).max(1).min(window_len);
            let max_bursts = (window_len / min_seg.max(1)).clamp(1, 4);
            let num_bursts = if max_bursts <= 1 {
                1
            } else {
                rng.gen_range(2..=max_bursts)
            };
            let slot_len = window_len / num_bursts;
            let mut out_l = vec![0.0f32; window_len];
            let mut out_r = vec![0.0f32; window_len];
            let mut intervals = Vec::with_capacity(num_bursts);

            for b in 0..num_bursts {
                let slot_start = b * slot_len;
                let slot_end = if b + 1 == num_bursts {
                    window_len
                } else {
                    (b + 1) * slot_len
                };
                let avail = slot_end.saturating_sub(slot_start);
                if avail == 0 {
                    continue;
                }
                let lo = ((0.15 * sr).round() as usize).max(1).min(avail);
                let hi = ((1.0 * sr).round() as usize)
                    .min(avail)
                    .min(clip.len().max(lo))
                    .max(lo);
                let burst_len = if lo == hi { lo } else { rng.gen_range(lo..=hi) };
                let (mut bl, mut br) = extract_crop(clip, burst_len, sample_rate, rng);
                let ramp_secs = rng.gen_range(0.010..=0.025);
                let ramp_samples = (ramp_secs * sr).round() as usize;
                apply_raised_cosine_ramps(&mut bl, &mut br, ramp_samples);

                let jitter_max = avail.saturating_sub(burst_len);
                let pos = slot_start
                    + if jitter_max == 0 {
                        0
                    } else {
                        rng.gen_range(0..=jitter_max)
                    };
                let end = pos + burst_len;
                for i in 0..burst_len {
                    out_l[pos + i] += bl[i];
                    out_r[pos + i] += br[i];
                }
                intervals.push((pos, end));
            }
            (out_l, out_r, intervals)
        }
    }
}

/// Mix a positive piano window with a sampled distractor at exact mono-downmix SNR over active interval(s).
///
/// Returns `Ok(true)` when a non-silent distractor was mixed, or `Ok(false)` when no non-silent
/// distractor could be drawn after retries (allowing the caller to fall back to the legacy path).
/// Preserves MIDI targets, velocity, and masks completely untouched.
pub(crate) fn mix_positive_distractor_sample(
    sample: &mut (Vec<f32>, Vec<f32>),
    bank: &DistractorBank,
    sample_rate: u32,
    rng: &mut impl Rng,
) -> Result<bool, String> {
    let window_len = sample.0.len().min(sample.1.len());
    if window_len == 0 {
        return Ok(false);
    }

    for _attempt in 0..MAX_NON_SILENT_RETRIES {
        let entry_idx = bank.sample_entry_index(rng);
        let entry = &bank.entries[entry_idx];
        let clip = bank.get_or_load_clip(entry_idx, sample_rate)?;
        let (dl, dr, active_intervals) =
            render_distractor_window(&clip, entry.mode, window_len, sample_rate, rng);

        let distractor_rms = mono_downmix_rms_intervals(&dl, &dr, &active_intervals);
        if !distractor_rms.is_finite() || distractor_rms < DISTRACTOR_SILENCE_FLOOR {
            continue;
        }

        let mut piano_rms = mono_downmix_rms_intervals(&sample.0, &sample.1, &active_intervals);
        if !piano_rms.is_finite() || piano_rms < PIANO_RMS_FLOOR {
            let full_rms = mono_downmix_rms_slice(&sample.0, &sample.1);
            if full_rms.is_finite() && full_rms > piano_rms {
                piano_rms = full_rms;
            }
        }
        let ref_piano_rms = piano_rms.max(PIANO_RMS_FLOOR);

        let snr_db = if (entry.snr_max_db - entry.snr_min_db).abs() < 1e-12 {
            entry.snr_min_db
        } else {
            rng.gen_range(entry.snr_min_db..=entry.snr_max_db)
        };
        let scale = (ref_piano_rms / distractor_rms) * 10.0f64.powf(-snr_db / 20.0);
        let scale_f32 = scale as f32;
        if !scale.is_finite() || !scale_f32.is_finite() || scale_f32 <= 0.0 {
            continue;
        }

        for &(start, end) in &active_intervals {
            let s = start.min(window_len);
            let e = end.min(window_len);
            for i in s..e {
                let nl = sample.0[i] + dl[i] * scale_f32;
                let nr = sample.1[i] + dr[i] * scale_f32;
                if nl.is_finite() {
                    sample.0[i] = nl;
                }
                if nr.is_finite() {
                    sample.1[i] = nr;
                }
            }
        }
        return Ok(true);
    }
    Ok(false)
}

/// Replace a window with a pure-distractor negative example and hard-zero MIDI targets.
///
/// Returns `Ok(true)` if a non-silent distractor negative was applied (caller MUST bypass label
/// smoothing), or `Ok(false)` if no non-silent distractor could be drawn after retries (leaving
/// the piano audio and targets untouched so labels are never erased for digital silence).
pub(crate) fn replace_with_negative_distractor_sample(
    sample: &mut (Vec<f32>, Vec<f32>),
    events: &mut [Vec<f32>],
    bank: &DistractorBank,
    sample_rate: u32,
    rng: &mut impl Rng,
) -> Result<bool, String> {
    let window_len = sample.0.len().min(sample.1.len());
    if window_len == 0 {
        return Ok(false);
    }

    let mut primary: Option<(Vec<f32>, Vec<f32>, Vec<(usize, usize)>, f64)> = None;
    for _attempt in 0..MAX_NON_SILENT_RETRIES {
        let entry_idx = bank.sample_entry_index(rng);
        let mode = bank.entries[entry_idx].mode;
        let clip = bank.get_or_load_clip(entry_idx, sample_rate)?;
        let (dl, dr, active) = render_distractor_window(&clip, mode, window_len, sample_rate, rng);
        let rms = mono_downmix_rms_intervals(&dl, &dr, &active);
        if rms.is_finite() && rms >= DISTRACTOR_SILENCE_FLOOR {
            primary = Some((dl, dr, active, rms));
            break;
        }
    }

    let Some((mut out_l, mut out_r, active_a, rms_a)) = primary else {
        return Ok(false);
    };

    let mut active_mask = vec![false; window_len];
    for &(s, e) in &active_a {
        for flag in &mut active_mask[s.min(window_len)..e.min(window_len)] {
            *flag = true;
        }
    }

    // 25% chance to layer a second distractor for realistic multi-source room negatives
    if bank.len() >= 2 && rng.gen::<f64>() < 0.25 {
        let entry_b_idx = bank.sample_entry_index(rng);
        let mode_b = bank.entries[entry_b_idx].mode;
        let clip_b = bank.get_or_load_clip(entry_b_idx, sample_rate)?;
        let (bl, br, active_b) =
            render_distractor_window(&clip_b, mode_b, window_len, sample_rate, rng);
        let rms_b = mono_downmix_rms_intervals(&bl, &br, &active_b);
        if rms_b.is_finite() && rms_b >= DISTRACTOR_SILENCE_FLOOR {
            let rel_db = rng.gen_range(-12.0f64..=3.0f64);
            let rel_gain = ((rms_a / rms_b) * 10.0f64.powf(rel_db / 20.0)) as f32;
            if rel_gain.is_finite() && rel_gain > 0.0 {
                for i in 0..window_len {
                    out_l[i] += bl[i] * rel_gain;
                    out_r[i] += br[i] * rel_gain;
                }
                for &(s, e) in &active_b {
                    for flag in &mut active_mask[s.min(window_len)..e.min(window_len)] {
                        *flag = true;
                    }
                }
            }
        }
    }

    // Measure combined buffer RMS once over the deduplicated union mask of active samples
    let cur_rms = {
        let masked_rms = mono_downmix_rms_mask(&out_l, &out_r, &active_mask);
        if masked_rms.is_finite() && masked_rms >= DISTRACTOR_SILENCE_FLOOR {
            masked_rms
        } else {
            mono_downmix_rms_slice(&out_l, &out_r)
        }
    };
    if !cur_rms.is_finite() || cur_rms < DISTRACTOR_SILENCE_FLOOR {
        return Ok(false);
    }

    let log_lo = 0.05f64.ln();
    let log_hi = 1.20f64.ln();
    let target_rms = (log_lo + rng.gen::<f64>() * (log_hi - log_lo)).exp();
    let mut scale = (target_rms / cur_rms) as f32;
    if !scale.is_finite() || scale <= 0.0 {
        return Ok(false);
    }
    let peak = out_l
        .iter()
        .chain(out_r.iter())
        .fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let max_peak = 6.0f32;
    if peak * scale > max_peak && peak > 0.0 {
        scale = max_peak / peak;
    }
    for i in 0..window_len {
        let l = out_l[i] * scale;
        let r = out_r[i] * scale;
        out_l[i] = if l.is_finite() { l } else { 0.0 };
        out_r[i] = if r.is_finite() { r } else { 0.0 };
    }

    sample.0 = out_l;
    sample.1 = out_r;

    // Write fresh hard-zero targets:
    // - All onset/offset/frame/velocity/pedal targets = 0.0
    // - pedal_mask (col 355) = 1.0 when present (356-col or 444-col targets)
    // - velocity_mask (cols 356..444) = 0.0 when present (444-col targets)
    for frame in events.iter_mut() {
        let num_cols = frame.len();
        frame.fill(0.0);
        if num_cols > PEDAL_MASK_INDEX && num_cols >= PACKED_HEAD_DIM {
            frame[PEDAL_MASK_INDEX] = 1.0;
        }
        if num_cols >= VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS {
            for col in VELOCITY_MASK_OFFSET..(VELOCITY_MASK_OFFSET + NUM_PIANO_KEYS) {
                frame[col] = 0.0;
            }
        }
    }

    Ok(true)
}

/// Derive a domain-separated per-sample RNG from `post_seed` without disturbing legacy RNG draws.
#[inline]
pub(crate) fn derive_distractor_rng(post_seed: u64) -> StdRng {
    let mixed = post_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(27)
        ^ 0xD157_AC70_5EED_0001;
    StdRng::seed_from_u64(mixed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn write_test_wav_pcm16(path: &Path, sample_rate: u32, samples: &[f32]) {
        let mut pcm = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            pcm.extend_from_slice(&clamped.to_le_bytes());
        }
        let data_bytes = pcm.len() as u32;
        let mut wav = Vec::with_capacity(44 + pcm.len());
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        wav.extend_from_slice(&pcm);
        std::fs::write(path, wav).unwrap();
    }

    #[test]
    fn plain_wav_reader_preserves_full_length_and_amplitude_without_rir_trimming() {
        let tmp_dir = std::env::temp_dir().join(format!("a2m_distractor_wav_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let wav_path = tmp_dir.join("long_clip.wav");

        let sr = 16000u32;
        let n = (sr * 4) as usize;
        let mut sig = vec![0.0f32; n];
        for i in (sr as usize / 2)..n {
            sig[i] = 0.25 * (2.0 * PI * 300.0 * (i as f64) / (sr as f64)).sin() as f32;
        }
        write_test_wav_pcm16(&wav_path, sr, &sig);

        let decoded = read_plain_wav(&wav_path, sr).unwrap();
        assert_eq!(decoded.len(), n, "must NOT truncate at 2 seconds");
        match decoded {
            ClipAudio::Mono(m) => {
                assert!(m[0..4000].iter().all(|&x| x.abs() < 1e-4));
                let peak = m.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                assert!((peak - 0.25).abs() < 1e-3, "expected peak ~0.25, got {}", peak);
            }
            _ => panic!("expected Mono clip"),
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn plain_wav_rejects_truncated_data_and_antialias_downsampling_attenuates_12khz() {
        let tmp_dir = std::env::temp_dir().join(format!("a2m_wav_aa_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();

        // 1. Truncated WAV data chunk must be rejected
        let trunc_path = tmp_dir.join("trunc.wav");
        write_test_wav_pcm16(&trunc_path, 16000, &[0.1; 100]);
        let mut bytes = std::fs::read(&trunc_path).unwrap();
        bytes.pop(); // drop 1 byte so data chunk is truncated
        std::fs::write(&trunc_path, bytes).unwrap();
        assert!(read_plain_wav(&trunc_path, 16000).is_err());

        // 2. 12 kHz tone at 48 kHz downsampled to 16 kHz must be strongly attenuated (> 40 dB)
        let sr_in = 48000u32;
        let n_in = sr_in as usize;
        let tone_12k: Vec<f32> = (0..n_in)
            .map(|i| 0.5 * (2.0 * PI * 12000.0 * (i as f64) / (sr_in as f64)).sin() as f32)
            .collect();
        let hi_path = tmp_dir.join("tone_12k_48k.wav");
        write_test_wav_pcm16(&hi_path, sr_in, &tone_12k);
        let decoded = read_plain_wav(&hi_path, 16000).unwrap();
        let ClipAudio::Mono(m) = decoded else {
            panic!("expected mono");
        };
        // Ignore short edge transient (first/last 200 samples)
        let mid = &m[200..m.len() - 200];
        let out_rms = (mid.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (mid.len() as f64)).sqrt();
        let in_rms = 0.5 / 2.0f64.sqrt();
        let atten_db = 20.0 * (in_rms / out_rms.max(1e-12)).log10();
        assert!(
            atten_db > 45.0,
            "expected >45 dB anti-aliasing attenuation for 12 kHz @ 48->16 kHz, got {:.1} dB",
            atten_db
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn json_parser_handles_manifest_structures_depth_limit_and_utf8() {
        let raw = r#"{
            "version": 1,
            "sample_rate": 16000,
            "category_weights": {"speech": 0.5, "room_hum": 0.5},
            "entries": [
                {
                    "path": "audio/train/clip_1.wav",
                    "category": "speech",
                    "mode": "continuous",
                    "split": "train",
                    "duration_s": 5.25,
                    "snr_min_db": 12.0,
                    "snr_max_db": 28.0,
                    "license": "CC-BY \"4.0\" \u0041 café 🎹"
                }
            ]
        }"#;
        let parsed = JsonParser::new(raw).parse().unwrap();
        let obj = parsed.as_object().unwrap();
        assert_eq!(obj["version"].as_f64(), Some(1.0));
        let entries = obj["entries"].as_array().unwrap();
        assert_eq!(entries.len(), 1);
        let e0 = entries[0].as_object().unwrap();
        assert_eq!(e0["license"].as_str(), Some("CC-BY \"4.0\" A café 🎹"));

        // Deeply nested JSON must fail cleanly (no stack overflow)
        let deep = format!("{}{}", "[".repeat(MAX_JSON_DEPTH + 4), "]".repeat(MAX_JSON_DEPTH + 4));
        assert!(JsonParser::new(&deep).parse().is_err());
    }

    #[test]
    fn bank_rejects_traversal_symlink_escape_bad_version_bad_snr_and_empty_split() {
        let tmp_dir = std::env::temp_dir().join(format!("a2m_bank_err_{}", Uuid::new_v4()));
        let outside_dir = std::env::temp_dir().join(format!("a2m_bank_out_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        write_test_wav_pcm16(&tmp_dir.join("ok.wav"), 16000, &[0.1; 1600]);
        write_test_wav_pcm16(&outside_dir.join("secret.wav"), 16000, &[0.1; 1600]);

        // Path traversal rejected
        std::fs::write(
            tmp_dir.join("manifest.json"),
            r#"{"version":1,"entries":[{"path":"../escape.wav","category":"speech","mode":"continuous","split":"train"}]}"#,
        )
        .unwrap();
        assert!(DistractorBank::load_cached(&tmp_dir.to_string_lossy(), "train", 16000).is_err());

        // Symlink escaping distractor_dir MUST be rejected
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                outside_dir.join("secret.wav"),
                tmp_dir.join("escape_link.wav"),
            )
            .unwrap();
            std::fs::write(
                tmp_dir.join("manifest.json"),
                r#"{"version":1,"entries":[{"path":"escape_link.wav","category":"speech","mode":"continuous","split":"train"}]}"#,
            )
            .unwrap();
            assert!(
                DistractorBank::load_cached(&tmp_dir.to_string_lossy(), "train", 16000).is_err(),
                "symlink escaping distractor_dir must be rejected"
            );
        }

        // Unsupported manifest version rejected
        std::fs::write(
            tmp_dir.join("manifest.json"),
            r#"{"version":2,"entries":[{"path":"ok.wav","category":"speech","mode":"continuous","split":"train"}]}"#,
        )
        .unwrap();
        assert!(DistractorBank::load_cached(&tmp_dir.to_string_lossy(), "train", 16000).is_err());

        // Non-string split rejected
        std::fs::write(
            tmp_dir.join("manifest.json"),
            r#"{"version":1,"entries":[{"path":"ok.wav","category":"speech","mode":"continuous","split":123}]}"#,
        )
        .unwrap();
        assert!(DistractorBank::load_cached(&tmp_dir.to_string_lossy(), "train", 16000).is_err());

        // Extreme SNR range rejected (prevents rand overflow & f32 scale overflow)
        std::fs::write(
            tmp_dir.join("manifest.json"),
            r#"{"version":1,"entries":[{"path":"ok.wav","category":"speech","mode":"continuous","split":"train","snr_min_db":-1e308,"snr_max_db":1e308}]}"#,
        )
        .unwrap();
        assert!(DistractorBank::load_cached(&tmp_dir.to_string_lossy(), "train", 16000).is_err());

        // Empty split rejected
        std::fs::write(
            tmp_dir.join("manifest.json"),
            r#"{"version":1,"entries":[{"path":"ok.wav","category":"speech","mode":"continuous","split":"val"}]}"#,
        )
        .unwrap();
        assert!(DistractorBank::load_cached(&tmp_dir.to_string_lossy(), "train", 16000).is_err());
        assert!(DistractorBank::load_cached(&tmp_dir.to_string_lossy(), "val", 16000).is_ok());

        let _ = std::fs::remove_dir_all(&tmp_dir);
        let _ = std::fs::remove_dir_all(&outside_dir);
    }

    #[test]
    fn lru_clip_cache_respects_byte_budget_and_reloads_modified_files() {
        let tmp_dir = std::env::temp_dir().join(format!("a2m_bank_lru_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        write_test_wav_pcm16(&tmp_dir.join("a.wav"), 16000, &[0.2; 4000]); // 16 KB mono f32
        write_test_wav_pcm16(&tmp_dir.join("b.wav"), 16000, &[0.4; 4000]); // 16 KB mono f32
        let manifest_path = tmp_dir.join("manifest.json");
        std::fs::write(
            &manifest_path,
            r#"{"version":1,"entries":[
                {"path":"a.wav","category":"speech","mode":"continuous","split":"train"},
                {"path":"b.wav","category":"speech","mode":"continuous","split":"train"}
            ]}"#,
        )
        .unwrap();
        let canonical = std::fs::canonicalize(&tmp_dir).unwrap();
        // Budget = 20 KB -> holds only 1 clip at a time
        let bank = DistractorBank::load_from_disk(&canonical, &manifest_path, "train", 16000, 20_000).unwrap();
        let c0 = bank.get_or_load_clip(0, 16000).unwrap();
        assert_eq!(bank.clip_cache.lock().unwrap().map.len(), 1);
        let _c1 = bank.get_or_load_clip(1, 16000).unwrap();
        assert_eq!(bank.clip_cache.lock().unwrap().map.len(), 1);
        assert!(bank.clip_cache.lock().unwrap().total_bytes <= 20_000);

        // Overwrite a.wav with different length -> cache invalidates automatically on fingerprint change
        write_test_wav_pcm16(&tmp_dir.join("a.wav"), 16000, &[0.6; 4100]);
        let c0_new = bank.get_or_load_clip(0, 16000).unwrap();
        assert_ne!(c0.len(), c0_new.len());
        assert_eq!(c0_new.len(), 4100);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn silent_distractor_falls_back_cleanly_without_erasing_piano_labels() {
        let tmp_dir = std::env::temp_dir().join(format!("a2m_bank_sil_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        write_test_wav_pcm16(&tmp_dir.join("silent.wav"), 16000, &[0.0; 16000]);
        let manifest_path = tmp_dir.join("manifest.json");
        std::fs::write(
            &manifest_path,
            r#"{"version":1,"entries":[{"path":"silent.wav","category":"speech","mode":"continuous","split":"train"}]}"#,
        )
        .unwrap();
        let canonical = std::fs::canonicalize(&tmp_dir).unwrap();
        let bank = DistractorBank::load_from_disk(&canonical, &manifest_path, "train", 16000, DEFAULT_BANK_CACHE_MAX_BYTES).unwrap();

        let mut rng = StdRng::seed_from_u64(42);
        let mut sample = (vec![0.5f32; 4000], vec![0.5f32; 4000]);
        let mut events = vec![vec![1.0f32; 444]; 10];
        let orig_sample = sample.clone();
        let orig_events = events.clone();

        let pos_applied = mix_positive_distractor_sample(&mut sample, &bank, 16000, &mut rng).unwrap();
        assert!(!pos_applied);
        assert_eq!(sample, orig_sample);

        let neg_applied = replace_with_negative_distractor_sample(&mut sample, &mut events, &bank, 16000, &mut rng).unwrap();
        assert!(!neg_applied);
        assert_eq!(sample, orig_sample);
        assert_eq!(events, orig_events);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn raw_mono_wav_and_mono_flac_decode_at_exact_zero_db_parity() {
        let tmp_dir = std::env::temp_dir().join(format!("a2m_wav_flac_0db_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let sr = 16000u32;
        let samples: Vec<f32> = (0..sr as usize)
            .map(|i| 0.35 * (2.0 * PI * 440.0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let wav_path = tmp_dir.join("mono.wav");
        let flac_path = tmp_dir.join("mono.flac");
        write_test_wav_pcm16(&wav_path, sr, &samples);

        let status = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-i"])
            .arg(&wav_path)
            .arg(&flac_path)
            .status()
            .expect("ffmpeg must be available");
        assert!(status.success());

        let wav_clip = read_plain_audio(&wav_path, sr).unwrap();
        let flac_clip = read_plain_audio(&flac_path, sr).unwrap();
        assert_eq!(wav_clip.len(), flac_clip.len());
        let (ClipAudio::Mono(w), ClipAudio::Mono(f)) = (wav_clip, flac_clip) else {
            panic!("expected both WAV and FLAC to decode as Mono");
        };
        let max_diff = w
            .iter()
            .zip(f.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "mono WAV and mono FLAC must decode at exact 0 dB parity (no -3 dB pan); max_diff={}",
            max_diff
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn json_parser_rejects_malformed_unicode_escape_before_multibyte_utf8_without_panic() {
        // Malformed \u followed immediately by a 4-byte emoji + ASCII must return Err, never panic
        let malformed = "\"\\u\u{1F3B9}ab\"";
        assert!(JsonParser::new(malformed).parse().is_err());
        let malformed_mid = "\"\\u12\u{00E9}\"";
        assert!(JsonParser::new(malformed_mid).parse().is_err());
    }

    #[test]
    fn plain_wav_rejects_oversized_frame_count_before_allocation() {
        let tmp_dir = std::env::temp_dir().join(format!("a2m_wav_cap_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let wav_path = tmp_dir.join("huge_8bit.wav");
        // 8-bit mono PCM with 17M frames (~17 MB on disk, < 128 MiB file cap,
        // but 17M * 4 bytes = 68 MiB decoded f32 > 64 MiB decoded cap)
        let num_frames: u32 = (MAX_DECODED_CLIP_BYTES / std::mem::size_of::<f32>() + 1024) as u32;
        let mut wav = Vec::with_capacity(44 + num_frames as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + num_frames).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&16000u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&8u16.to_le_bytes()); // 8-bit
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&num_frames.to_le_bytes());
        wav.resize(44 + num_frames as usize, 128u8);
        std::fs::write(&wav_path, &wav).unwrap();

        let err = read_plain_wav(&wav_path, 16000).unwrap_err();
        assert!(err.contains("exceeds decoded memory cap"), "unexpected err: {}", err);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
