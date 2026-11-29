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
