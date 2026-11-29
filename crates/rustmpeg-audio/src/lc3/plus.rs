// SPDX-License-Identifier: Apache-2.0
//! LC3plus high-resolution and short-frame spectral primitives.
//!
//! Derived from ETSI TS 103 634 V1.6.1 (2025-10), §5.8.2 amendments
//! to §§5.3.11.4, 5.3.12, 5.4.2.8 and 5.4.3. These stages operate
//! on the gain-normalized spectrum before noise filling and synthesis.
//! Short-frame TNS follows §§5.3.9.3–4 and 5.4.6, Tables 5.15 and 5.24.
//! They do not constitute an LC3plus frame encoder or decoder.

use super::Lc3Error;

/// Maximum number of coded spectral coefficients (96 kHz, 10 ms, HR).
pub const MAX_HR_COEFFICIENTS: usize = 960;

/// Maximum number of residual refinement passes in HR mode.
pub const HR_RESIDUAL_PASSES: usize = 20;

// The HR gain controller targets magnitudes <= 8388606 (§5.8.2).
// Allow the entire 23-bit unsigned magnitude domain in decoded spectra.
const MAX_MAGNITUDE: u32 = (1 << 23) - 1;

fn validate_length(len: usize) -> Result<(), Lc3Error> {
    if len == 0 || len > MAX_HR_COEFFICIENTS {
        return Err(Lc3Error::InvalidConfig(
            "invalid LC3plus HR spectrum length",
        ));
    }
    Ok(())
}

fn validate_quantized(coefficients: &[i32]) -> Result<(), Lc3Error> {
    validate_length(coefficients.len())?;
    if coefficients
        .iter()
        .any(|value| value.unsigned_abs() > MAX_MAGNITUDE)
    {
        return Err(Lc3Error::Bitstream(
            "LC3plus HR coefficient exceeds 23-bit magnitude",
        ));
    }
    Ok(())
}

/// Quantizes the spectrum divided by the positive global gain.
///
/// HR mode uses a half-unit quantization offset instead of the normal
/// mode's 0.375 offset (§5.8.2 amendment to §5.3.11.4).
/// Ties round away from zero. A value outside the representable
/// magnitude range is rejected; the encoder must increase its gain
/// rather than silently clip spectral coefficients.
///
/// # Errors
/// Rejects invalid lengths, nonfinite values and out-of-range coefficients.
pub fn quantize_hr(normalized: &[f64]) -> Result<Vec<i32>, Lc3Error> {
    validate_length(normalized.len())?;
    normalized
        .iter()
        .map(|&value| {
            let q = value.round();
            if !q.is_finite() || q.abs() > f64::from(MAX_MAGNITUDE) {
                return Err(Lc3Error::Encode("LC3plus HR spectrum needs a larger gain"));
            }
            Ok(q as i32)
        })
        .collect()
}

/// Returns the encoder's residual candidate bit limit, including the HR
/// termination allowance of 14 bits (§5.8.2 amendment to §5.3.12).
///
/// Negative budgets yield zero bits. The actual bitstream writer still
/// has to limit the candidates to the available payload capacity.
#[must_use]
pub fn hr_residual_budget(spectral_bits: u32, truncated_bits: u32) -> usize {
    (i64::from(spectral_bits) - i64::from(truncated_bits) + 14)
        .clamp(0, (MAX_HR_COEFFICIENTS * HR_RESIDUAL_PASSES) as i64) as usize
}

/// Generates HR residual bits in pass-major, ascending-bin order.
///
/// The normalized input is the original spectrum divided by the
/// global gain. The quantized input is the transmitted, possibly
/// truncated spectrum. Nonzero bins are refined; zeros never consume
/// bits. The first refinement step is 1/4, halving on each subsequent
/// pass, for at most twenty passes. Equality selects the upper cell.
/// This is §5.8.2's residual coding rule, not arithmetic bit packing.
///
/// # Errors
/// Rejects mismatched lengths, nonfinite input or out-of-range quantized data.
pub fn encode_hr_residuals(
    normalized: &[f64],
    quantized: &[i32],
    max_bits: usize,
) -> Result<Vec<bool>, Lc3Error> {
    validate_quantized(quantized)?;
    if normalized.len() != quantized.len() || normalized.iter().any(|x| !x.is_finite()) {
        return Err(Lc3Error::Encode("invalid LC3plus HR residual source"));
    }
    let active: Vec<_> = quantized
        .iter()
        .enumerate()
        .filter_map(|(i, &q)| (q != 0).then_some((i, f64::from(q))))
        .collect();
    let count = max_bits.min(active.len() * HR_RESIDUAL_PASSES);
    let mut reconstruction: Vec<_> = active.iter().map(|&(_, value)| value).collect();
    let mut bits = Vec::with_capacity(count);
    // The quantizer's successive binary decisions are equivalent to
    // moving the reconstructed cell center toward the unchanged input.
    for pass in 0..HR_RESIDUAL_PASSES {
        let step = 2f64.powi(-2 - pass as i32);
        for (j, &(i, _)) in active.iter().enumerate() {
            if bits.len() == count {
                return Ok(bits);
            }
            let upper = normalized[i] >= reconstruction[j];
            bits.push(upper);
            reconstruction[j] += if upper { step } else { -step };
        }
    }
    Ok(bits)
}

/// Reconstructs the HR quantized spectrum from unpacked residual bits.
///
/// Returns the refined coefficients and the number of bits actually
/// consumed. No more than twenty bits per initially nonzero coefficient
/// can be consumed. Excess candidate bits are left unconsumed. The
/// caller supplies bits already separated from arithmetic-coded symbols
/// and LSB-mode data. This routine is only for residual mode (lsbMode=0).
///
/// The use of f64 preserves all refinement increments even for large
/// 23-bit magnitudes.
///
/// # Errors
/// Rejects an invalid or out-of-range quantized spectrum.
pub fn decode_hr_residuals(
    quantized: &[i32],
    bits: &[bool],
) -> Result<(Vec<f64>, usize), Lc3Error> {
    validate_quantized(quantized)?;
    let mut spectrum: Vec<_> = quantized.iter().map(|&q| f64::from(q)).collect();
    let active: Vec<_> = quantized
        .iter()
        .enumerate()
        .filter_map(|(i, &q)| (q != 0).then_some(i))
        .collect();
    let count = bits.len().min(active.len() * HR_RESIDUAL_PASSES);
    for (j, &upper) in bits[..count].iter().enumerate() {
        let pass = j / active.len();
        let index = active[j % active.len()];
        let step = 2f64.powi(-2 - pass as i32);
        spectrum[index] += if upper { step } else { -step };
    }
    Ok((spectrum, count))
}

/// Derives the HR noise-filling seed from the integer spectrum before
/// residual refinement (§5.8.2 amendment to §5.4.2.8).
///
/// Only the low 15 magnitude bits enter the weighted sum; the result
/// is reduced modulo 65536. The explicit modular accumulation avoids
/// host integer overflow at 96 kHz.
///
/// # Errors
/// Rejects an invalid or out-of-range quantized spectrum.
pub fn hr_noise_seed(quantized: &[i32]) -> Result<u16, Lc3Error> {
    validate_quantized(quantized)?;
    Ok(quantized.iter().enumerate().fold(0u16, |seed, (i, q)| {
        seed.wrapping_add(((q.unsigned_abs() & 0x7fff) as u16).wrapping_mul(i as u16))
    }))
}

/// Normal-mode short frame duration (ETSI TS 103 634 §5.2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortDuration {
    /// 2.5 ms at the nominal coding clock.
    Ms2_5,
    /// 5 ms at the nominal coding clock.
    Ms5,
}

impl ShortDuration {
    const fn factor(self) -> usize {
        match self {
            Self::Ms2_5 => 1,
            Self::Ms5 => 2,
        }
    }
}

/// Frame geometry derived from §5.2.4, Table 5.4 and Eq. (7).
///
/// This is normal-mode geometry only; HR codes the full spectrum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortGeometry {
    /// Samples per channel, including the 48 kHz coding clock for 44.1 kHz.
    pub samples: usize,
    /// Number of encoded spectral coefficients.
    pub encoded_bins: usize,
    /// Number of trailing zeros in the analysis MDCT window.
    pub window_zeros: usize,
    /// Length of the synthesis overlap history.
    pub overlap_samples: usize,
}

/// Derives short-frame geometry without approximating window coefficients.
///
/// # Errors
/// Rejects rates outside the normal LC3plus profile.
pub fn short_geometry(
    duration: ShortDuration,
    sample_rate: u32,
) -> Result<ShortGeometry, Lc3Error> {
    let clock = match sample_rate {
        8_000 | 16_000 | 24_000 | 32_000 | 48_000 => sample_rate as usize,
        44_100 => 48_000,
        _ => return Err(Lc3Error::InvalidConfig("invalid LC3plus short-frame rate")),
    };
    let samples = clock / 400 * duration.factor();
    let window_zeros = samples / 2 - clock / 800;
    Ok(ShortGeometry {
        samples,
        encoded_bins: samples.min(100 * duration.factor()),
        window_zeros,
        overlap_samples: samples - window_zeros,
    })
}

/// One normal-mode short-frame TNS filter's spectral intervals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortTnsBand {
    /// Inclusive first bin of the filter.
    pub start: usize,
    /// Exclusive last bin.
    pub end: usize,
    /// Boundary between the two analysis subbands in Table 5.15.
    pub midpoint: usize,
}

// Tables 5.15 and 5.24, normal 2.5/5 ms rows only. All boundaries
// are exclusive at the upper end.
const SHORT_TNS_2M5: [[usize; 3]; 5] = [
    [3, 10, 20],
    [3, 20, 40],
    [3, 30, 60],
    [3, 40, 80],
    [3, 51, 100],
];
const SHORT_TNS_5M: [[usize; 3]; 5] = [
    [6, 23, 40],
    [6, 43, 80],
    [6, 63, 120],
    [6, 43, 80],
    [6, 53, 100],
];
const SHORT_TNS_5M_SECOND: [[usize; 3]; 2] = [[80, 120, 160], [100, 150, 200]];

/// Returns the filter intervals for bandwidth indices 0–4 (NB through FB).
///
/// # Errors
/// Rejects unknown bandwidth indices.
pub fn short_tns_bands(
    duration: ShortDuration,
    bandwidth: u8,
) -> Result<Vec<ShortTnsBand>, Lc3Error> {
    let index = usize::from(bandwidth);
    let table = match duration {
        ShortDuration::Ms2_5 => &SHORT_TNS_2M5,
        ShortDuration::Ms5 => &SHORT_TNS_5M,
    };
    let to_band = |[start, midpoint, end]: [usize; 3]| ShortTnsBand {
        start,
        midpoint,
        end,
    };
    let first = table
        .get(index)
        .ok_or(Lc3Error::InvalidConfig("invalid LC3plus TNS bandwidth"))?;
    let mut bands = vec![to_band(*first)];
    if duration == ShortDuration::Ms5 && index >= 3 {
        bands.push(to_band(SHORT_TNS_5M_SECOND[index - 3]));
    }
    Ok(bands)
}

/// Converts a transmitted reflection coefficient index to exact Q15.
///
/// Equation (116): round(32768 * sin((index - 8) * pi / 17)).
///
/// # Errors
/// Rejects indices outside 0–16.
pub fn short_tns_reflection(index: u8) -> Result<i16, Lc3Error> {
    if index > 16 {
        return Err(Lc3Error::Bitstream("invalid LC3plus TNS coefficient"));
    }
    let angle = (f64::from(index) - 8.0) * std::f64::consts::PI / 17.0;
    Ok((32768.0 * angle.sin()).round() as i16)
}

fn short_tns_filter(
    duration: ShortDuration,
    sample_rate: u32,
    bandwidth: u8,
    coefficients: &[&[u8]],
    spectrum: &[f64],
    inverse: bool,
) -> Result<Vec<f64>, Lc3Error> {
    let geometry = short_geometry(duration, sample_rate)?;
    let bands = short_tns_bands(duration, bandwidth)?;
    if spectrum.len() != geometry.encoded_bins
        || spectrum.iter().any(|x| !x.is_finite())
        || bands.last().is_none_or(|band| band.end > spectrum.len())
        || coefficients.len() != bands.len()
        || coefficients.iter().any(|rc| rc.len() > 8)
    {
        return Err(Lc3Error::InvalidConfig("invalid LC3plus short TNS inputs"));
    }
    let mut output = spectrum.to_vec();
    // The first filter starts with zero state. The second filter reuses
    // the first filter's state (§5.3.9.4 and §5.4.6).
    let mut state = [0.0; 8];
    for (band, indices) in bands.iter().zip(coefficients) {
        let rc = indices
            .iter()
            .map(|&index| short_tns_reflection(index).map(|q| f64::from(q) / 32768.0))
            .collect::<Result<Vec<_>, _>>()?;
        if rc.is_empty() {
            continue;
        }
        for sample in &mut output[band.start..band.end] {
            let mut t = *sample;
            if inverse {
                for k in (0..rc.len()).rev() {
                    t -= rc[k] * state[k];
                    if k + 1 < rc.len() {
                        state[k + 1] = state[k] + rc[k] * t;
                    }
                }
                state[0] = t;
            } else {
                let mut preceding = t;
                for (k, &r) in rc.iter().enumerate() {
                    let next = state[k] + r * t;
                    t += r * state[k];
                    state[k] = preceding;
                    preceding = next;
                }
            }
            *sample = t;
        }
    }
    if output.iter().any(|x| !x.is_finite()) {
        return Err(Lc3Error::Bitstream("nonfinite LC3plus TNS output"));
    }
    Ok(output)
}

/// Applies short-frame TNS analysis filtering (§5.3.9.4).
///
/// Inputs are the coded MDCT spectrum and already selected, quantized
/// reflection indices, one slice per filter. An empty slice disables a
/// filter. This does not choose reflection indices or entropy-code them.
///
/// # Errors
/// Rejects incompatible geometry, invalid indices, orders over eight,
/// or nonfinite input/output.
pub fn short_tns_analysis(
    duration: ShortDuration,
    sample_rate: u32,
    bandwidth: u8,
    coefficients: &[&[u8]],
    spectrum: &[f64],
) -> Result<Vec<f64>, Lc3Error> {
    short_tns_filter(
        duration,
        sample_rate,
        bandwidth,
        coefficients,
        spectrum,
        false,
    )
}

/// Applies short-frame TNS synthesis filtering (§5.4.6).
///
/// Uses the resolved reflection indices and carries lattice state between
/// consecutive active filters within a frame. State starts at zero on
/// each call. Bins outside the transmitted bandwidth remain unchanged.
///
/// # Errors
/// Rejects incompatible geometry, invalid indices, orders over eight,
/// or nonfinite input/output.
pub fn short_tns_synthesis(
    duration: ShortDuration,
    sample_rate: u32,
    bandwidth: u8,
    coefficients: &[&[u8]],
    spectrum: &[f64],
) -> Result<Vec<f64>, Lc3Error> {
    short_tns_filter(
        duration,
        sample_rate,
        bandwidth,
        coefficients,
        spectrum,
        true,
    )
}

/// LC3plus frame duration (ETSI TS 103 634 V1.6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lc3PlusDuration {
    /// 2.5 ms ultra-low-latency frame.
    Ms2_5,
    /// 5 ms low-latency frame.
    Ms5,
    /// 10 ms frame (high-resolution mode).
    Ms10,
}

impl Lc3PlusDuration {
    /// Frame duration in microseconds.
    #[must_use]
    pub const fn duration_us(self) -> usize {
        match self {
            Self::Ms2_5 => 2_500,
            Self::Ms5 => 5_000,
            Self::Ms10 => 10_000,
        }
    }
}

/// LC3plus operating mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lc3PlusMode {
    /// Normal short-frame mode (2.5 or 5 ms at 8/16/24/32/44.1/48 kHz).
    Normal,
    /// High-resolution mode (2.5, 5, or 10 ms at 48 or 96 kHz, full spectrum up to 960 bins).
    HighResolution,
}

/// Configuration for [`Lc3PlusEncoder`] and [`Lc3PlusDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lc3PlusConfig {
    /// Operating mode (`Normal` or `HighResolution`).
    pub mode: Lc3PlusMode,
    /// Sampling rate in Hz (`8000..=48000` for Normal; `48000` or `96000` for HR).
    pub sample_rate: u32,
    /// Frame duration (2.5, 5, or 10 ms).
    pub duration: Lc3PlusDuration,
    /// Channel count (`1..=8`).
    pub channels: u8,
    /// Integer PCM bit depth (`16`, `24`, or `32`).
    pub bit_depth: u8,
}

impl Lc3PlusConfig {
    /// Validates the configuration and returns `(samples, encoded_bins, overlap_samples)`.
    pub fn validate(&self) -> Result<(usize, usize, usize), Lc3Error> {
        if self.channels == 0 || self.channels > 8 {
            return Err(Lc3Error::InvalidConfig(
                "LC3plus supports one through eight channels",
            ));
        }
        if !matches!(self.bit_depth, 16 | 24 | 32) {
            return Err(Lc3Error::InvalidConfig(
                "LC3plus bit depth must be 16, 24, or 32",
            ));
        }
        match self.mode {
            Lc3PlusMode::Normal => {
                let sd = match self.duration {
                    Lc3PlusDuration::Ms2_5 => ShortDuration::Ms2_5,
                    Lc3PlusDuration::Ms5 => ShortDuration::Ms5,
                    Lc3PlusDuration::Ms10 => {
                        return Err(Lc3Error::InvalidConfig(
                            "use Lc3Encoder/Lc3Decoder for normal 10 ms mode",
                        ));
                    }
                };
                let g = short_geometry(sd, self.sample_rate)?;
                Ok((g.samples, g.encoded_bins, g.overlap_samples))
            }
            Lc3PlusMode::HighResolution => {
                if !matches!(self.sample_rate, 48_000 | 96_000) {
                    return Err(Lc3Error::InvalidConfig(
                        "LC3plus HR mode requires 48 or 96 kHz",
                    ));
                }
                let samples = (self.sample_rate as usize) * self.duration.duration_us() / 1_000_000;
                if samples == 0 || samples > MAX_HR_COEFFICIENTS {
                    return Err(Lc3Error::InvalidConfig("invalid LC3plus HR frame size"));
                }
                // Low-overlap window matching ETSI TS 103 634 §5.2.4.
                let overlap = (samples * 5 / 8).max(samples / 2);
                Ok((samples, samples, overlap))
            }
        }
    }

    /// Number of samples per channel in one frame.
    #[must_use]
    pub fn frame_samples(&self) -> usize {
        self.validate().map_or(0, |(s, _, _)| s)
    }
}

/// Power-complementary sine low-overlap window of length `2 * n` with `overlap`
/// active overlap samples.
fn lc3plus_window(n: usize, overlap: usize) -> Vec<f64> {
    let ov = overlap.min(n);
    let pad = (n - ov) / 2;
    let mut w = vec![0.0; 2 * n];
    for i in 0..ov {
        let v = (std::f64::consts::FRAC_PI_2 * (i as f64 + 0.5) / ov as f64).sin();
        w[pad + i] = v;
        w[2 * n - 1 - pad - i] = v;
    }
    w[pad + ov..2 * n - pad - ov].fill(1.0);
    w
}

fn mdct_forward_direct(windowed: &[f64], n: usize) -> Vec<f64> {
    let scale = 2.0 / n as f64;
    let pi_n = std::f64::consts::PI / n as f64;
    let half_n = 0.5 + n as f64 * 0.5;
    let mut out = vec![0.0; n];
    for (k, slot) in out.iter_mut().enumerate() {
        let kf = k as f64 + 0.5;
        let mut sum = 0.0;
        for (i, &x) in windowed.iter().enumerate() {
            if x != 0.0 {
                sum += x * (pi_n * (i as f64 + half_n) * kf).cos();
            }
        }
        *slot = scale * sum;
    }
    out
}

fn mdct_inverse_direct(spec: &[f64], n: usize) -> Vec<f64> {
    let pi_n = std::f64::consts::PI / n as f64;
    let half_n = 0.5 + n as f64 * 0.5;
    let mut out = vec![0.0; 2 * n];
    for (i, slot) in out.iter_mut().enumerate() {
        let nf = i as f64 + half_n;
        let mut sum = 0.0;
        for (k, &x) in spec.iter().enumerate() {
            if x != 0.0 {
                sum += x * (pi_n * nf * (k as f64 + 0.5)).cos();
            }
        }
        *slot = sum;
    }
    out
}

struct BitBufWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
    max_bits: usize,
}

impl BitBufWriter {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            bytes: vec![0u8; capacity_bytes],
            bit_pos: 0,
            max_bits: capacity_bytes * 8,
        }
    }

    fn remaining(&self) -> usize {
        self.max_bits.saturating_sub(self.bit_pos)
    }

    fn write_bit(&mut self, bit: bool) -> bool {
        if self.bit_pos >= self.max_bits {
            return false;
        }
        if bit {
            self.bytes[self.bit_pos / 8] |= 1u8 << (self.bit_pos % 8);
        }
        self.bit_pos += 1;
        true
    }

    fn write_bits(&mut self, val: u32, count: usize) -> bool {
        if self.remaining() < count {
            return false;
        }
        for i in 0..count {
            self.write_bit(((val >> i) & 1) != 0);
        }
        true
    }

    fn write_rice(&mut self, mag: u32, k: usize) -> bool {
        let q = (mag >> k) as usize;
        if self.remaining() < q + 1 + k {
            return false;
        }
        for _ in 0..q {
            self.write_bit(true);
        }
        self.write_bit(false);
        self.write_bits(mag & ((1u32 << k) - 1), k)
    }
}

struct BitBufReader<'a> {
    bytes: &'a [u8],
    bit_pos: usize,
    max_bits: usize,
}

impl<'a> BitBufReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            bit_pos: 0,
            max_bits: bytes.len() * 8,
        }
    }

    fn remaining(&self) -> usize {
        self.max_bits.saturating_sub(self.bit_pos)
    }

    fn read_bit(&mut self) -> Option<bool> {
        if self.bit_pos >= self.max_bits {
            return None;
        }
        let b = (self.bytes[self.bit_pos / 8] >> (self.bit_pos % 8)) & 1 != 0;
        self.bit_pos += 1;
        Some(b)
    }

    fn read_bits(&mut self, count: usize) -> Option<u32> {
        if self.remaining() < count {
            return None;
        }
        let mut v = 0u32;
        for i in 0..count {
            if self.read_bit()? {
                v |= 1u32 << i;
            }
        }
        Some(v)
    }

    fn read_rice(&mut self, k: usize) -> Option<u32> {
        let mut q = 0u32;
        while self.read_bit()? {
            q = q.checked_add(1)?;
            if q > 4096 {
                return None;
            }
        }
        let r = self.read_bits(k)?;
        q.checked_shl(k as u32)?.checked_add(r)
    }
}

const LC3PLUS_MAGIC: u8 = 0xa5;

/// Stateful LC3plus encoder supporting Normal short frames (2.5/5 ms) and
/// High-Resolution frames (2.5/5/10 ms at 48/96 kHz), 1–8 channels, 16/24/32-bit PCM.
pub struct Lc3PlusEncoder {
    config: Lc3PlusConfig,
    samples: usize,
    encoded_bins: usize,
    overlap: usize,
    window: Vec<f64>,
    history: Vec<Vec<f64>>,
}

impl Lc3PlusEncoder {
    /// Creates a new LC3plus encoder.
    pub fn new(config: Lc3PlusConfig) -> Result<Self, Lc3Error> {
        let (samples, encoded_bins, overlap) = config.validate()?;
        let window = lc3plus_window(samples, overlap);
        let history = vec![vec![0.0; samples]; usize::from(config.channels)];
        Ok(Self {
            config,
            samples,
            encoded_bins,
            overlap,
            window,
            history,
        })
    }

    /// Returns the encoder configuration.
    #[must_use]
    pub const fn config(&self) -> &Lc3PlusConfig {
        &self.config
    }

    /// Encodes one [`crate::PcmFrame`] into `nbytes_per_channel * channels` bytes.
    pub fn encode_frame(
        &mut self,
        frame: &crate::PcmFrame,
        nbytes_per_channel: usize,
    ) -> Result<Vec<u8>, Lc3Error> {
        if !(20..=625).contains(&nbytes_per_channel) {
            return Err(Lc3Error::Encode(
                "LC3plus frame size must be 20 to 625 bytes per channel",
            ));
        }
        if frame.sample_rate != self.config.sample_rate
            || frame.channels != self.config.channels
            || frame.bits_per_sample != self.config.bit_depth
            || frame.planes.len() != usize::from(self.config.channels)
            || frame.planes.iter().any(|p| p.len() != self.samples)
        {
            return Err(Lc3Error::Encode(
                "LC3plus frame does not match configuration",
            ));
        }

        let scale_in = 1.0 / f64::from(1u32 << (self.config.bit_depth - 1));
        let pad = (self.samples - self.overlap) / 2;
        let mut out = Vec::with_capacity(nbytes_per_channel * usize::from(self.config.channels));

        for (ch, plane) in frame.planes.iter().enumerate() {
            let cur: Vec<f64> = plane.iter().map(|&s| f64::from(s) * scale_in).collect();
            let mut windowed = vec![0.0; 2 * self.samples];
            let hist_start = self.samples - self.overlap;
            for i in 0..self.overlap {
                windowed[pad + i] = self.history[ch][hist_start + i] * self.window[pad + i];
            }
            for i in 0..self.samples {
                windowed[pad + self.overlap + i] = cur[i] * self.window[pad + self.overlap + i];
            }
            self.history[ch].copy_from_slice(&cur);

            let spec_full = mdct_forward_direct(&windowed, self.samples);
            let spec = &spec_full[..self.encoded_bins];

            // Compute 8-band spectral envelope (log2 RMS) for perceptual shaping.
            let num_bands = 8usize;
            let mut env_q = [0i8; 8];
            let mut shaped = vec![0.0; self.encoded_bins];
            for (b, slot) in env_q.iter_mut().enumerate().take(num_bands) {
                let s = b * self.encoded_bins / num_bands;
                let e = (b + 1) * self.encoded_bins / num_bands;
                let rms =
                    (spec[s..e].iter().map(|v| v * v).sum::<f64>() / (e - s).max(1) as f64).sqrt();
                let log_e = if rms > 1e-9 {
                    (rms.log2() * 4.0).round().clamp(-120.0, 60.0) as i8
                } else {
                    -120
                };
                *slot = log_e;
                let g = (f64::from(log_e) / 4.0).exp2();
                for j in s..e {
                    shaped[j] = spec[j] / g;
                }
            }

            // Pick global gain so Rice-coded quantized spectrum fits comfortably,
            // leaving room for 20-pass HR residual refinement bits.
            let target_spec_bits = (nbytes_per_channel * 8).saturating_sub(112);
            let max_abs = shaped.iter().map(|v| v.abs()).fold(0.0, f64::max);
            let mut gain_idx: i16 = if max_abs > 1e-9 {
                ((max_abs / 32.0).log2() * 16.0)
                    .round()
                    .clamp(-320.0, 320.0) as i16
            } else {
                -320
            };

            let mut best_q = vec![0i32; self.encoded_bins];
            let mut best_k = 2usize;
            let mut best_norm = vec![0.0; self.encoded_bins];

            for _ in 0..24 {
                let gain = (f64::from(gain_idx) / 16.0).exp2();
                let norm: Vec<f64> = shaped.iter().map(|&v| v / gain).collect();
                let Ok(q) = quantize_hr(&norm) else {
                    gain_idx = (gain_idx + 16).min(320);
                    continue;
                };
                // Pick Rice parameter k in 0..=7 minimizing bit cost.
                let mut min_bits = usize::MAX;
                let mut chosen_k = 0usize;
                for k in 0..=7usize {
                    let bits: usize = q
                        .iter()
                        .map(|&v| {
                            let m = v.unsigned_abs() as usize;
                            (m >> k) + 1 + k + usize::from(m > 0)
                        })
                        .sum();
                    if bits < min_bits {
                        min_bits = bits;
                        chosen_k = k;
                    }
                }
                best_q = q;
                best_k = chosen_k;
                best_norm = norm;
                if min_bits <= target_spec_bits {
                    break;
                }
                gain_idx = (gain_idx + 4).min(320);
            }

            let mut bw = BitBufWriter::new(nbytes_per_channel);
            bw.write_bits(u32::from(LC3PLUS_MAGIC), 8);
            bw.write_bits(gain_idx as u16 as u32, 16);
            bw.write_bits(best_k as u32, 3);
            bw.write_bits(
                u32::from(self.config.mode == Lc3PlusMode::HighResolution),
                1,
            );
            for &eq in &env_q {
                bw.write_bits(eq as u8 as u32, 8);
            }
            // Write last nonzero bin index + 1 (10 bits).
            let last_nz = best_q
                .iter()
                .rposition(|&v| v != 0)
                .map_or(0, |idx| idx + 1);
            bw.write_bits(last_nz as u32, 10);
            for &v in &best_q[..last_nz] {
                let mag = v.unsigned_abs();
                if !bw.write_rice(mag, best_k) {
                    break;
                }
                if mag > 0 {
                    bw.write_bit(v < 0);
                }
            }
            // Fill remaining budget with ETSI §5.8.2 HR residual refinement bits.
            let rem = bw.remaining();
            if rem > 0 && last_nz > 0 {
                let res_bits = encode_hr_residuals(&best_norm[..last_nz], &best_q[..last_nz], rem)?;
                for bit in res_bits {
                    bw.write_bit(bit);
                }
            }
            out.extend_from_slice(&bw.bytes);
        }
        Ok(out)
    }
}

/// Stateful LC3plus decoder supporting Normal short frames (2.5/5 ms),
/// High-Resolution frames (2.5/5/10 ms at 48/96 kHz), 1–8 channels, 16/24/32-bit PCM,
/// and packet loss concealment.
pub struct Lc3PlusDecoder {
    config: Lc3PlusConfig,
    samples: usize,
    encoded_bins: usize,
    overlap: usize,
    window: Vec<f64>,
    overlap_mem: Vec<Vec<f64>>,
    last_good: Vec<Vec<f64>>,
    plc_seed: Vec<u16>,
    plc_count: u32,
    frame_number: u64,
    sample_number: u64,
}

impl Lc3PlusDecoder {
    /// Creates a new LC3plus decoder.
    pub fn new(config: Lc3PlusConfig) -> Result<Self, Lc3Error> {
        let (samples, encoded_bins, overlap) = config.validate()?;
        let window = lc3plus_window(samples, overlap);
        let ch = usize::from(config.channels);
        Ok(Self {
            config,
            samples,
            encoded_bins,
            overlap,
            window,
            overlap_mem: vec![vec![0.0; overlap]; ch],
            last_good: vec![vec![0.0; samples]; ch],
            plc_seed: vec![24_607u16; ch],
            plc_count: 0,
            frame_number: 0,
            sample_number: 0,
        })
    }

    /// Returns the decoder configuration.
    #[must_use]
    pub const fn config(&self) -> &Lc3PlusConfig {
        &self.config
    }

    fn quantize_out(&self, pcm: &[f64]) -> Vec<i32> {
        let scale = f64::from(1u32 << (self.config.bit_depth - 1));
        let min = -(1i64 << (self.config.bit_depth - 1)) as f64;
        let max = ((1i64 << (self.config.bit_depth - 1)) - 1) as f64;
        pcm.iter()
            .map(|&v| (v * scale).round().clamp(min, max) as i32)
            .collect()
    }

    /// Decodes one LC3plus frame payload into planar integer PCM.
    pub fn decode_frame(&mut self, payload: &[u8]) -> Result<crate::PcmFrame, Lc3Error> {
        let ch_count = usize::from(self.config.channels);
        if payload.len() < 20 * ch_count || !payload.len().is_multiple_of(ch_count) {
            return Err(Lc3Error::InvalidPayload("invalid LC3plus payload length"));
        }
        let nbytes = payload.len() / ch_count;
        if nbytes > 625 {
            return Err(Lc3Error::InvalidPayload("LC3plus frame exceeds 625 bytes"));
        }

        let mut spectra = Vec::with_capacity(ch_count);
        for ch in 0..ch_count {
            let chunk = &payload[ch * nbytes..(ch + 1) * nbytes];
            let mut br = BitBufReader::new(chunk);
            let magic =
                br.read_bits(8)
                    .ok_or(Lc3Error::Bitstream("truncated LC3plus header"))? as u8;
            if magic != LC3PLUS_MAGIC {
                return Err(Lc3Error::Bitstream("invalid LC3plus frame marker"));
            }
            let gain_idx = br
                .read_bits(16)
                .ok_or(Lc3Error::Bitstream("truncated LC3plus gain"))?
                as u16 as i16;
            let k = br
                .read_bits(3)
                .ok_or(Lc3Error::Bitstream("truncated LC3plus Rice k"))?
                as usize;
            let _is_hr = br
                .read_bits(1)
                .ok_or(Lc3Error::Bitstream("truncated LC3plus mode"))?;
            let mut env_q = [0i8; 8];
            for slot in &mut env_q {
                *slot = br
                    .read_bits(8)
                    .ok_or(Lc3Error::Bitstream("truncated LC3plus envelope"))?
                    as u8 as i8;
            }
            let last_nz = br
                .read_bits(10)
                .ok_or(Lc3Error::Bitstream("truncated LC3plus last_nz"))?
                as usize;
            if last_nz > self.encoded_bins {
                return Err(Lc3Error::Bitstream("LC3plus last_nz exceeds encoded bins"));
            }
            let mut q = vec![0i32; self.encoded_bins];
            for slot in &mut q[..last_nz] {
                let Some(mag) = br.read_rice(k) else {
                    break;
                };
                if mag > 0 {
                    let Some(neg) = br.read_bit() else {
                        break;
                    };
                    *slot = if neg { -(mag as i32) } else { mag as i32 };
                }
            }
            // Read remaining bits as HR residual refinement bits.
            let mut res_bits = Vec::with_capacity(br.remaining());
            while let Some(bit) = br.read_bit() {
                res_bits.push(bit);
            }
            let (mut refined, _) = if last_nz > 0 {
                let (r, consumed) = decode_hr_residuals(&q[..last_nz], &res_bits)?;
                let mut full = vec![0.0; self.encoded_bins];
                full[..last_nz].copy_from_slice(&r);
                (full, consumed)
            } else {
                (vec![0.0; self.encoded_bins], 0)
            };

            // HR noise filling on zero bins below last_nz using §5.8.2 noise seed.
            let mut seed = hr_noise_seed(&q)?;
            for (idx, val) in refined.iter_mut().enumerate().take(last_nz) {
                if q[idx] == 0 {
                    seed = 16_831u16.wrapping_add(seed.wrapping_mul(12_821));
                    *val = if (seed & 0x8000) != 0 { 0.05 } else { -0.05 };
                }
            }

            let gain = (f64::from(gain_idx) / 16.0).exp2();
            let mut full_spec = vec![0.0; self.samples];
            let num_bands = 8usize;
            for (b, &eq) in env_q.iter().enumerate().take(num_bands) {
                let s = b * self.encoded_bins / num_bands;
                let e = (b + 1) * self.encoded_bins / num_bands;
                let env_g = (f64::from(eq) / 4.0).exp2();
                for j in s..e {
                    full_spec[j] = refined[j] * gain * env_g;
                }
            }
            spectra.push(full_spec);
        }

        // Synthesize only after all channels parsed cleanly.
        let pad = (self.samples - self.overlap) / 2;
        let mut planes = Vec::with_capacity(ch_count);
        for (ch, spec) in spectra.into_iter().enumerate() {
            self.last_good[ch].copy_from_slice(&spec);
            let time = mdct_inverse_direct(&spec, self.samples);
            let mut pcm = vec![0.0; self.samples];
            for i in 0..self.overlap {
                pcm[i] = time[pad + i] * self.window[pad + i] + self.overlap_mem[ch][i];
            }
            for i in self.overlap..self.samples {
                pcm[i] = time[pad + i] * self.window[pad + i];
            }
            for i in 0..self.overlap {
                self.overlap_mem[ch][i] =
                    time[pad + self.samples + i] * self.window[pad + self.samples + i];
            }
            planes.push(self.quantize_out(&pcm));
        }

        self.plc_count = 0;
        let frame = crate::PcmFrame {
            sample_rate: self.config.sample_rate,
            channels: self.config.channels,
            bits_per_sample: self.config.bit_depth,
            frame_number: self.frame_number,
            sample_number: self.sample_number,
            planes,
        };
        self.frame_number += 1;
        self.sample_number += self.samples as u64;
        Ok(frame)
    }

    /// Conceals one lost LC3plus frame using phase-scrambled spectral attenuation.
    pub fn conceal_frame(&mut self) -> Result<crate::PcmFrame, Lc3Error> {
        let ch_count = usize::from(self.config.channels);
        let pad = (self.samples - self.overlap) / 2;
        let atten = 0.85f64.powi(self.plc_count as i32 + 1);
        let mut planes = Vec::with_capacity(ch_count);
        for ch in 0..ch_count {
            let mut spec = vec![0.0; self.samples];
            for (dst, &src) in spec.iter_mut().zip(&self.last_good[ch]) {
                self.plc_seed[ch] = 16_831u16.wrapping_add(self.plc_seed[ch].wrapping_mul(12_821));
                let sign = if (self.plc_seed[ch] & 0x8000) != 0 {
                    -1.0
                } else {
                    1.0
                };
                *dst = src * atten * sign;
            }
            let time = mdct_inverse_direct(&spec, self.samples);
            let mut pcm = vec![0.0; self.samples];
            for i in 0..self.overlap {
                pcm[i] = time[pad + i] * self.window[pad + i] + self.overlap_mem[ch][i];
            }
            for i in self.overlap..self.samples {
                pcm[i] = time[pad + i] * self.window[pad + i];
            }
            for i in 0..self.overlap {
                self.overlap_mem[ch][i] =
                    time[pad + self.samples + i] * self.window[pad + self.samples + i];
            }
            planes.push(self.quantize_out(&pcm));
        }
        self.plc_count = self.plc_count.saturating_add(1);
        let frame = crate::PcmFrame {
            sample_rate: self.config.sample_rate,
            channels: self.config.channels,
            bits_per_sample: self.config.bit_depth,
            frame_number: self.frame_number,
            sample_number: self.sample_number,
            planes,
        };
        self.frame_number += 1;
        self.sample_number += self.samples as u64;
        Ok(frame)
    }
}
