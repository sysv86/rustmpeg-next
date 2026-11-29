// SPDX-License-Identifier: Apache-2.0
//! Log-domain energy prediction and refinement (RFC 6716, Section 4.3.2).
//!
//! Coarse residual entropy models, the frame-size-dependent predictor
//! coefficients and fixed-point clamping are not supplied by this module.

use super::BAND_COUNT;
use crate::opus::{OpusError, RangeDecoder};

/// Intra-frame frequency prediction coefficient, RFC 6716, Section 4.3.2.1.
pub const INTRA_BETA: f64 = 4915.0 / 32768.0;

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
