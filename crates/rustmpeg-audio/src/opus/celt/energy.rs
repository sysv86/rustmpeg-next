// SPDX-License-Identifier: Apache-2.0
//! Log-domain energy prediction and refinement (RFC 6716, Section 4.3.2).
//!
//! Includes the CELT coarse entropy model and predictor. Packet-level
//! conformance still requires the subsequent bit allocation and shape stages.

use super::{BAND_COUNT, CeltFrameSize, mode_data};
use crate::opus::{MAX_FRAME_BYTES, OpusError, RangeDecoder};

/// Intra-frame frequency prediction coefficient, RFC 6716, Section 4.3.2.1.
pub const INTRA_BETA: f64 = 4915.0 / 32768.0;

/// Decodes a signed residual from the discrete, symmetric Laplace model.
///
/// Frequencies use a 32768-point lattice. The initial zero mass is Q15,
/// and the tail ratio is Q14. Reserve 16 unit-probability symbols per sign
/// before distributing the geometrically decaying mass. Unit frequencies
/// then cover the remaining tail, ordered negative before positive.
///
/// # Errors
/// Rejects invalid distribution parameters or range state.
pub fn decode_laplace(
    decoder: &mut RangeDecoder<'_>,
    zero_q15: u32,
    decay_q14: u32,
) -> Result<i32, OpusError> {
    const TOTAL: u32 = 32768;
    const TAIL_RESERVE: u32 = 32;
    if zero_q15 == 0 || zero_q15 > TOTAL - TAIL_RESERVE || decay_q14 >= 16384 {
        return Err(OpusError::Malformed("invalid CELT Laplace model"));
    }
    let symbol = decoder.decode_bin(15)?;
    if symbol < zero_q15 {
        decoder.update(0, zero_q15, TOTAL)?;
        return Ok(0);
    }
    let mut lo = zero_q15;
    let mut mass = (((TOTAL - TAIL_RESERVE - zero_q15) * (16384 - decay_q14)) >> 15) + 1;
    let mut magnitude = 1i32;
    while mass > 1 && symbol >= lo + 2 * mass {
        lo += 2 * mass;
        mass = ((2 * (mass - 1) * decay_q14) >> 15) + 1;
        magnitude += 1;
    }
    if mass == 1 {
        let pairs = (symbol - lo) / 2;
        magnitude += pairs as i32;
        lo += 2 * pairs;
    }
    let value = if symbol < lo + mass {
        -magnitude
    } else {
        lo += mass;
        magnitude
    };
    decoder.update(lo, (lo + mass).min(TOTAL), TOTAL)?;
    Ok(value)
}

/// Coarse log energies and their signed entropy-decoded residuals.
#[derive(Debug, Clone, PartialEq)]
pub struct CoarseEnergy {
    /// Log energies indexed by absolute band, then channel.
    pub bands: [EnergyBand; BAND_COUNT],
    /// Coarse residuals in the same ordering.
    pub residuals: [[i32; 2]; BAND_COUNT],
}

/// Decode coarse energy (RFC 6716 §4.3.2.1), in band/channel order.
///
/// The discrete Laplace parameters and inter predictor coefficients are
/// isolated normative mode data from RFC 6716 Appendix A. The previous log
/// energy is the final refined energy from the previous frame, not the
/// previous linear amplitude. Budget-dependent residual fallbacks and
/// predictor clamps require end-to-end packet conformance verification.
///
/// # Errors
/// Rejects invalid mode bounds, nonfinite previous energy, or entropy state.
pub fn decode_coarse(
    decoder: &mut RangeDecoder<'_>,
    frame: CeltFrameSize,
    frame_bytes: usize,
    intra: bool,
    channels: usize,
    coded_bands: std::ops::Range<usize>,
    previous: &[[f64; 2]; BAND_COUNT],
) -> Result<CoarseEnergy, OpusError> {
    if frame_bytes > MAX_FRAME_BYTES
        || !(1..=2).contains(&channels)
        || coded_bands.start >= coded_bands.end
        || coded_bands.end > BAND_COUNT
        || previous.iter().flatten().any(|v| !v.is_finite())
    {
        return Err(OpusError::Malformed(
            "invalid CELT coarse energy configuration",
        ));
    }
    let lm = frame.lm() as usize;
    let alpha = if intra {
        0.0
    } else {
        f64::from(mode_data::PRED_COEF_Q15[lm]) / 32768.0
    };
    let beta = if intra {
        INTRA_BETA
    } else {
        f64::from(mode_data::BETA_COEF_Q15[lm]) / 32768.0
    };
    let mut carry = [0.0; 2];
    let mut bands = [EnergyBand {
        log_gains: [0.0; 2],
        fine_bits: 0,
        low_priority: false,
    }; BAND_COUNT];
    let mut residuals = [[0; 2]; BAND_COUNT];
    let total = frame_bytes as u32 * 8;
    for band in coded_bands {
        let model = ((lm * 2 + usize::from(intra)) * BAND_COUNT + band) * 2;
        let zero = u32::from(mode_data::COARSE_MODELS[model]) << 7;
        let decay = u32::from(mode_data::COARSE_MODELS[model + 1]) << 6;
        for channel in 0..channels {
            let remaining = total.saturating_sub(decoder.tell());
            let q = if remaining >= 15 {
                decode_laplace(decoder, zero, decay)?
            } else if remaining >= 2 {
                let symbol = i32::from(decoder.decode_icdf(&mode_data::SMALL_ENERGY_ICDF, 2)?);
                (symbol >> 1) ^ -(symbol & 1)
            } else if remaining >= 1 {
                -i32::from(decoder.decode_bit_logp(1)?)
            } else {
                -1
            };
            residuals[band][channel] = q;
            let q = f64::from(q);
            let old = previous[band][channel].max(-9.0);
            bands[band].log_gains[channel] = (alpha * old + carry[channel] + q).max(-28.0);
            carry[channel] += (1.0 - beta) * q;
        }
    }
    Ok(CoarseEnergy { bands, residuals })
}

/// Converts a mean-relative base-2 log amplitude to a linear amplitude.
/// The absolute log gain is capped at 32 as required by RFC 8251 §8.
///
/// # Errors
/// Rejects invalid bands and nonfinite values.
pub fn linear_amplitude(band: usize, log_gain: f64) -> Result<f64, OpusError> {
    if band >= BAND_COUNT || !log_gain.is_finite() {
        return Err(OpusError::Malformed("invalid CELT log energy"));
    }
    Ok(
        (log_gain + f64::from(mode_data::ENERGY_MEAN_Q4[band]) / 16.0)
            .min(32.0)
            .exp2(),
    )
}

/// Applies the coarse energy predictor's two-dimensional recurrence to one
/// channel's decoded integer residuals.
///
/// `previous` contains the previous frame's final log-domain energies after
/// any required clamping. Set `alpha = 0` and `beta = INTRA_BETA` for the
/// intra predictor. Frequency prediction starts at zero for the first band
/// supplied. This is the algebraic predictor from Section 4.3.2.1, not a
/// bit-exact implementation of the entire coarse energy decoding stage.
///
/// # Errors
/// Rejects inconsistent lengths, nonfinite inputs and invalid coefficients.
pub fn predict_coarse(
    previous: &[f64],
    residuals: &[i32],
    alpha: f64,
    beta: f64,
) -> Result<Vec<f64>, OpusError> {
    if previous.len() != residuals.len()
        || previous.len() > BAND_COUNT
        || previous.iter().any(|value| !value.is_finite())
        || !(0.0..=1.0).contains(&alpha)
        || !(0.0..=1.0).contains(&beta)
    {
        return Err(OpusError::Malformed("invalid CELT energy predictor input"));
    }
    // Expanding A(z) gives E(l,b) = alpha*E(l-1,b) + Q(l,b)
    // + (1-beta)*sum_{j<b} Q(l,j).
    let mut carry = 0.0;
    Ok(previous
        .iter()
        .zip(residuals)
        .map(|(&old, &residual)| {
            let q = f64::from(residual);
            let energy = alpha * old + carry + q;
            carry += (1.0 - beta) * q;
            energy
        })
        .collect())
}

/// Fine energy correction for a B-bit integer f:
/// (f + 1/2) / 2^B - 1/2 (RFC 6716, Section 4.3.2.2).
///
/// Zero fine bits have zero correction.
///
/// # Errors
/// Rejects more than 32 bits or an integer outside its declared precision.
pub fn fine_delta(bits: u8, value: u32) -> Result<f64, OpusError> {
    if bits > 32 || u64::from(value) >= (1u64 << bits) {
        return Err(OpusError::Malformed("invalid CELT fine energy integer"));
    }
    Ok((f64::from(value) + 0.5) / (1u64 << bits) as f64 - 0.5)
}

/// Correction when one final fine bit subdivides a B-bit fine-energy cell.
///
/// The extra bit moves the energy by one quarter of the previous cell width,
/// upward for one and downward for zero.
///
/// # Errors
/// Rejects unsupported initial precision above 32 bits.
pub fn final_delta(bits: u8, high: bool) -> Result<f64, OpusError> {
    if bits > 32 {
        return Err(OpusError::Malformed("invalid CELT fine energy precision"));
    }
    let offset = 2f64.powi(-i32::from(bits) - 2);
    Ok(if high { offset } else { -offset })
}

/// Fine refinement state for a coded band in mono or stereo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyBand {
    /// Log-domain gains, one per coded channel; the second is unused in mono.
    pub log_gains: [f64; 2],
    /// Fine quantizer precision initially allocated to this band.
    pub fine_bits: u8,
    /// Final refinement priority: false is priority zero, true is one.
    pub low_priority: bool,
}

fn validate(bands: &[EnergyBand], channels: usize) -> Result<(), OpusError> {
    if !(1..=2).contains(&channels)
        || bands.len() > BAND_COUNT
        || bands.iter().any(|band| {
            band.fine_bits > 32
                || band.log_gains[..channels]
                    .iter()
                    .any(|gain| !gain.is_finite())
        })
    {
        return Err(OpusError::Malformed("invalid CELT fine energy state"));
    }
    Ok(())
}

/// Reads the allocated fine-energy bits in ascending band and channel order.
///
/// `available_bits` is the actual remaining raw-bit budget supplied by the
/// enclosing decoder, in whole bits. Returns the number of consumed bits.
///
/// # Errors
/// Rejects invalid state or insufficient budget before reading any symbols.
pub fn decode_fine(
    decoder: &mut RangeDecoder<'_>,
    bands: &mut [EnergyBand],
    channels: usize,
    available_bits: u32,
) -> Result<u32, OpusError> {
    validate(bands, channels)?;
    let required = bands
        .iter()
        .map(|band| u32::from(band.fine_bits) * channels as u32)
        .sum::<u32>();
    if required > available_bits {
        return Err(OpusError::Truncated("CELT fine energy bits"));
    }
    for band in bands {
        for gain in &mut band.log_gains[..channels] {
            let value = decoder.decode_raw_bits(u32::from(band.fine_bits))?;
            *gain += fine_delta(band.fine_bits, value)?;
        }
    }
    Ok(required)
}

/// Performs one final fine-energy refinement pass in priority and band order.
///
/// The caller supplies the codec mode's maximum permitted fine precision.
/// Only complete sets of one bit per channel are consumed, and each band
/// can receive at most one extra bit. Returns the number of consumed bits.
///
/// # Errors
/// Rejects invalid state and precision before reading any symbols.
pub fn decode_final(
    decoder: &mut RangeDecoder<'_>,
    bands: &mut [EnergyBand],
    channels: usize,
    available_bits: u32,
    max_fine_bits: u8,
) -> Result<u32, OpusError> {
    validate(bands, channels)?;
    if max_fine_bits > 32 || bands.iter().any(|band| band.fine_bits > max_fine_bits) {
        return Err(OpusError::Malformed("invalid CELT final energy precision"));
    }
    let mut remaining = available_bits;
    for priority in [false, true] {
        for band in bands.iter_mut() {
            if remaining < channels as u32 {
                return Ok(available_bits - remaining);
            }
            if band.low_priority != priority || band.fine_bits == max_fine_bits {
                continue;
            }
            for gain in &mut band.log_gains[..channels] {
                let high = decoder.decode_raw_bits(1)? != 0;
                *gain += final_delta(band.fine_bits, high)?;
            }
            band.fine_bits += 1;
            remaining -= channels as u32;
        }
    }
    Ok(available_bits - remaining)
}

/// Applies a decoded linear band energy to a unit-norm shape, as specified
/// by RFC 6716, Section 4.3.6.
///
/// The caller is responsible for converting the decoded log gain to linear
/// energy, including the mode's energy offsets and gain normalization.
///
/// # Errors
/// Rejects negative/nonfinite energy and nonfinite or invalid shape input.
pub fn denormalize(shape: &[f64], energy: f64) -> Result<Vec<f64>, OpusError> {
    if !energy.is_finite()
        || energy < 0.0
        || !(1..=super::pvq::MAX_DIMENSIONS).contains(&shape.len())
        || shape.iter().any(|value| !value.is_finite())
    {
        return Err(OpusError::Malformed("invalid CELT band energy or shape"));
    }
    let gain = energy.sqrt();
    let result: Vec<_> = shape.iter().map(|value| value * gain).collect();
    if result.iter().any(|value| !value.is_finite()) {
        return Err(OpusError::Malformed("CELT denormalization overflow"));
    }
    Ok(result)
}
