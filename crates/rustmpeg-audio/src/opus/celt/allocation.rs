// SPDX-License-Identifier: Apache-2.0
//! CELT allocation arithmetic specified in RFC 6716, Sections 4.3.3 and
//! 4.3.4.1. All budgets are in eighth-bits unless explicitly documented.
//!
//! These primitives do not implement the full bit allocation procedure.
//! The caller must provide mode-specific allocation rows, caps, admissible
//! pulse counts and the remaining syntax-dependent allocation decisions.

use super::{BAND_COUNT, CeltFrameSize, band_width, pvq};
use crate::opus::{MAX_FRAME_BYTES, OpusError};

fn validate_channels(channels: u8) -> Result<(), OpusError> {
    if !(1..=2).contains(&channels) {
        return Err(OpusError::Malformed("invalid CELT channel count"));
    }
    Ok(())
}

/// Static per-band allocation from one mode-table value in 1/32 bit/bin.
///
/// Evaluates channels * base_width * table_value * 2^LM / 4, rounded down.
/// This excludes trim, boosts, caps, minimums, and fine-energy allocation.
///
/// # Errors
/// Rejects invalid band or channel indices.
pub fn static_band(
    frame: CeltFrameSize,
    band: usize,
    channels: u8,
    table_value: u8,
) -> Result<u32, OpusError> {
    validate_channels(channels)?;
    let width =
        band_width(frame, band).ok_or(OpusError::Malformed("invalid CELT band index"))? as u32;
    Ok(u32::from(channels) * width * u32::from(table_value) / 4)
}

/// Interpolates between two nondecreasing allocation values in steps of 1/64.
///
/// # Errors
/// Rejects decreasing endpoints or an interpolation step greater than 64.
pub fn interpolate(low: u32, high: u32, step: u8) -> Result<u32, OpusError> {
    if low > high || step > 64 {
        return Err(OpusError::Malformed(
            "invalid CELT allocation interpolation",
        ));
    }
    let delta = u64::from(high - low) * u64::from(step) / 64;
    Ok(low + delta as u32)
}

/// Minimum useful shape allocation for one band:
/// max(8 * channels, floor(24 * width / 16)).
///
/// # Errors
/// Rejects invalid band or channel indices.
pub fn shape_threshold(frame: CeltFrameSize, band: usize, channels: u8) -> Result<u32, OpusError> {
    validate_channels(channels)?;
    let width =
        band_width(frame, band).ok_or(OpusError::Malformed("invalid CELT band index"))? as u32;
    Ok((8 * u32::from(channels)).max(24 * width / 16))
}

/// Boost quantum min(8*N, max(48,N)) from Section 4.3.3.
///
/// `coded_bins` is N in the boost formula, supplied by the allocation caller.
///
/// # Errors
/// Rejects an empty band or a size beyond two maximum-width CELT bands.
pub fn boost_quantum(coded_bins: usize) -> Result<u32, OpusError> {
    if !(1..=2 * pvq::MAX_DIMENSIONS).contains(&coded_bins) {
        return Err(OpusError::Malformed("invalid CELT boost width"));
    }
    let n = coded_bins as u32;
    Ok((8 * n).min(48.max(n)))
}

/// Computes the per-band trim adjustment from the arithmetic described in
/// Section 4.3.3. Signed division rounds toward negative infinity.
///
/// `end` is the exclusive coded-band boundary. One additional bit per
/// channel is subtracted for single-bin bands.
///
/// # Errors
/// Rejects an invalid trim, band boundary, or channel count.
pub fn trim_offset(
    frame: CeltFrameSize,
    band: usize,
    end: usize,
    channels: u8,
    trim: u8,
) -> Result<i32, OpusError> {
    validate_channels(channels)?;
    if trim > 10 || band >= end || end > BAND_COUNT {
        return Err(OpusError::Malformed("invalid CELT allocation trim"));
    }
    let width =
        band_width(frame, band).ok_or(OpusError::Malformed("invalid CELT band index"))? as i32;
    let channels = i32::from(channels);
    let bias = i32::from(trim) - 5 - frame.lm() as i32;
    let numerator = bias * channels * width * (end - band - 1) as i32 * 8;
    Ok(numerator.div_euclid(64) - if width == 1 { 8 * channels } else { 0 })
}

/// Reserved flags and remaining capacity before per-band allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reservations {
    /// Anti-collapse flag reservation.
    pub anti_collapse: u32,
    /// Final skip flag reservation.
    pub skip: u32,
    /// Intensity stereo symbol reservation.
    pub intensity: u32,
    /// Dual stereo flag reservation.
    pub dual_stereo: u32,
    /// Unreserved capacity.
    pub remaining: u32,
}

/// Computes the initial allocation flag reservations from Section 4.3.3.
///
/// `tell_frac` is the range decoder's current cost in eighth-bits.
/// `intensity_choices` is the number of legal intensity stereo symbol
/// values supplied by the enclosing allocation procedure, or None for mono.
/// The intensity reservation uses the exact conservative uniform symbol cost.
/// This does not redistribute unused reservations or decode skip decisions.
///
/// # Errors
/// Rejects invalid frame length or number of intensity choices.
pub fn reserve_flags(
    frame: CeltFrameSize,
    frame_bytes: usize,
    tell_frac: u32,
    transient: bool,
    intensity_choices: Option<u32>,
) -> Result<Reservations, OpusError> {
    if frame_bytes > MAX_FRAME_BYTES
        || intensity_choices.is_some_and(|count| !(1..=BAND_COUNT as u32 + 1).contains(&count))
    {
        return Err(OpusError::Malformed("invalid CELT allocation budget"));
    }
    let mut remaining = (frame_bytes as u32 * 64)
        .saturating_sub(tell_frac)
        .saturating_sub(1);
    let anti_collapse = if transient && frame.lm() > 1 && remaining >= (frame.lm() + 2) * 8 {
        8
    } else {
        0
    };
    remaining -= anti_collapse;
    let skip = if remaining > 8 { 8 } else { 0 };
    remaining -= skip;
    let mut intensity = 0;
    let mut dual_stereo = 0;
    if let Some(choices) = intensity_choices {
        let cost = pvq::uniform_cost(choices)?;
        if cost <= remaining {
            intensity = cost;
            remaining -= cost;
            if remaining > 8 {
                dual_stereo = 8;
                remaining -= dual_stereo;
            }
        }
    }
    Ok(Reservations {
        anti_collapse,
        skip,
        intensity,
        dual_stereo,
        remaining,
    })
}

/// Chooses the permitted unsplit pulse count whose conservative uniform
/// codebook cost is closest to the target, subject to the available budget.
///
/// `candidates` must be increasing, starting with zero. Equal distances
/// prefer the smaller pulse count. This is a mathematical search primitive;
/// the mode-specific allowed counts and reference pulse-cache costs are not
/// derived from it.
///
/// # Errors
/// Rejects invalid candidates or unsplittable codebooks.
pub fn choose_pulses(
    dimensions: usize,
    candidates: &[u32],
    target: u32,
    available: u32,
) -> Result<u32, OpusError> {
    if candidates.first() != Some(&0)
        || candidates.len() > 256
        || candidates.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(OpusError::Malformed("invalid CELT pulse candidates"));
    }
    let mut best = 0;
    let mut distance = target;
    for &pulses in candidates {
        let cost = pvq::uniform_cost(pvq::codebook_size(dimensions, pulses)?)?;
        if cost <= available && cost.abs_diff(target) < distance {
            best = pulses;
            distance = cost.abs_diff(target);
        }
    }
    Ok(best)
}
