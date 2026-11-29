// SPDX-License-Identifier: Apache-2.0
//! CELT allocation arithmetic specified in RFC 6716, Sections 4.3.3 and
//! 4.3.4.1. All budgets are in eighth-bits unless explicitly documented.
//!
//! The static allocation, caps, boost and trim use normative mode data.
//! Static allocation and caller-resolved budget accounting are independent
//! primitives. Exact skip and fine-energy partition decisions still require
//! full-packet verification.

use super::{BAND_COUNT, CeltFrameSize, band_width, mode_data, pvq};
use crate::opus::{MAX_FRAME_BYTES, OpusError, RangeDecoder};
use std::ops::Range;

// RFC 6716, Table 57. Rows are frequency bands and columns quality levels.
const STATIC_ALLOC: [[u8; 11]; BAND_COUNT] = [
    [0, 90, 110, 118, 126, 134, 144, 152, 162, 172, 200],
    [0, 80, 100, 110, 119, 127, 137, 145, 155, 165, 200],
    [0, 75, 90, 103, 112, 120, 130, 138, 148, 158, 200],
    [0, 69, 84, 93, 104, 114, 124, 132, 142, 152, 200],
    [0, 63, 78, 86, 95, 103, 113, 123, 133, 143, 200],
    [0, 56, 71, 80, 89, 97, 107, 117, 127, 137, 200],
    [0, 49, 65, 75, 83, 91, 101, 111, 121, 131, 200],
    [0, 40, 58, 70, 78, 85, 95, 105, 115, 125, 200],
    [0, 34, 51, 65, 72, 78, 88, 98, 108, 118, 198],
    [0, 29, 45, 59, 66, 72, 82, 92, 102, 112, 193],
    [0, 20, 39, 53, 60, 66, 76, 86, 96, 106, 188],
    [0, 18, 32, 47, 54, 60, 70, 80, 90, 100, 183],
    [0, 10, 26, 40, 47, 54, 64, 74, 84, 94, 178],
    [0, 0, 20, 31, 39, 47, 57, 67, 77, 87, 173],
    [0, 0, 12, 23, 32, 41, 51, 61, 71, 81, 168],
    [0, 0, 0, 15, 25, 35, 45, 55, 65, 75, 163],
    [0, 0, 0, 4, 17, 29, 39, 49, 59, 69, 158],
    [0, 0, 0, 0, 12, 23, 33, 43, 53, 63, 153],
    [0, 0, 0, 0, 1, 16, 26, 36, 46, 56, 148],
    [0, 0, 0, 0, 0, 10, 15, 20, 30, 45, 129],
    [0, 0, 0, 0, 0, 1, 1, 1, 1, 20, 104],
];

/// Coded-band bounds and mode parameters for a CELT allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationMode {
    /// Transform size.
    pub frame: CeltFrameSize,
    /// Number of coded channels.
    pub channels: u8,
    /// Absolute start/end bands (end exclusive).
    pub bands: Range<usize>,
}

impl AllocationMode {
    fn validate(&self) -> Result<(), OpusError> {
        validate_channels(self.channels)?;
        if self.bands.start >= self.bands.end || self.bands.end > BAND_COUNT {
            return Err(OpusError::Malformed("invalid CELT allocation bands"));
        }
        Ok(())
    }
}

/// Per-band maximum allocation in eighth-bits for the standard CELT mode.
///
/// # Errors
/// Rejects unsupported channel count or coded-band bounds.
pub fn mode_caps(mode: &AllocationMode) -> Result<[u32; BAND_COUNT], OpusError> {
    mode.validate()?;
    let row = BAND_COUNT * (2 * mode.frame.lm() as usize + usize::from(mode.channels - 1));
    let mut caps = [0; BAND_COUNT];
    for band in mode.bands.clone() {
        let width = band_width(mode.frame, band).expect("validated band") as u32;
        caps[band] =
            (u32::from(mode_data::CAPS[row + band]) + 64) * u32::from(mode.channels) * width / 4;
    }
    Ok(caps)
}

/// Dynamic allocation controls (RFC 6716 §4.3.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllocationControls {
    /// Per-band boosts in eighth-bits.
    pub boosts: [u32; BAND_COUNT],
    /// Allocation trim, 0 through 10.
    pub trim: u8,
}

/// Decodes the band boosts and allocation trim, immediately after spreading.
///
/// # Errors
/// Rejects invalid mode, packet size or entropy state.
pub fn decode_controls(
    decoder: &mut RangeDecoder<'_>,
    mode: &AllocationMode,
    frame_bytes: usize,
) -> Result<AllocationControls, OpusError> {
    mode.validate()?;
    if frame_bytes > MAX_FRAME_BYTES {
        return Err(OpusError::Malformed("invalid CELT allocation frame size"));
    }
    let caps = mode_caps(mode)?;
    let mut total = frame_bytes as u32 * 64;
    let mut boosts = [0; BAND_COUNT];
    let mut logp = 6;
    for band in mode.bands.clone() {
        let width =
            band_width(mode.frame, band).expect("validated band") * usize::from(mode.channels);
        let quantum = boost_quantum(width)?;
        let mut current_logp = logp;
        // A granted boost reserves part of the capacity for the band, so
        // subsequent flags cannot spend that part of the budget.
        while decoder.tell_frac() + 8 * current_logp < total && boosts[band] < caps[band] {
            if !decoder.decode_bit_logp(current_logp)? {
                break;
            }
            boosts[band] += quantum;
            total = total.saturating_sub(quantum);
            current_logp = 1;
        }
        if boosts[band] != 0 {
            logp = (logp - 1).max(2);
        }
    }
    // RFC 6716, Table 58, inverse cumulative frequencies.
    let trim = if decoder.tell_frac() + 48 <= total {
        decoder.decode_icdf(&[126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0], 7)?
    } else {
        5
    };
    Ok(AllocationControls { boosts, trim })
}

/// Selected static interpolation point, before skip and fine-energy splitting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticAllocation {
    /// Per-band provisional bit budgets in eighth-bits.
    pub bits: [u32; BAND_COUNT],
    /// Remaining eighth-bits after the static allocation.
    pub remaining: u32,
    /// Interpolated quality, in sixty-fourths of a row.
    pub quality_q6: u16,
}

/// Search the static allocation table subject to trim, boosts, caps and
/// shape thresholds, using the 1/64 interpolation grid of RFC 6716 §4.3.3.
///
/// This is the pre-skip allocation stage; the result must not be fed directly
/// to the PVQ decoder. The final allocation depends on the skip/stereo
/// symbols and fine-energy partition.
///
/// # Errors
/// Rejects invalid mode, trim, boosts or insufficient initial capacity.
pub fn search_static(
    mode: &AllocationMode,
    controls: &AllocationControls,
    available: u32,
) -> Result<StaticAllocation, OpusError> {
    let caps = mode_caps(mode)?;
    let floor = 8 * u32::from(mode.channels);
    if controls.trim > 10
        || available > MAX_FRAME_BYTES as u32 * 64
        || controls
            .boosts
            .iter()
            .zip(caps)
            .any(|(&boost, cap)| boost > cap + 8 * pvq::MAX_DIMENSIONS as u32)
    {
        return Err(OpusError::Malformed("invalid CELT allocation controls"));
    }
    let mut thresholds = [0; BAND_COUNT];
    let mut rows = [[0; BAND_COUNT]; 12];
    for band in mode.bands.clone() {
        let trim = trim_offset(
            mode.frame,
            band,
            mode.bands.end,
            mode.channels,
            controls.trim,
        )?;
        thresholds[band] = shape_threshold(mode.frame, band, mode.channels)?;
        for (row, values) in rows.iter_mut().take(11).enumerate() {
            let base = static_band(mode.frame, band, mode.channels, STATIC_ALLOC[band][row])?;
            let adjusted = if base == 0 {
                0
            } else {
                (base as i32 + trim).max(0) as u32
            };
            values[band] = adjusted + if row == 0 { 0 } else { controls.boosts[band] };
        }
        rows[11][band] = caps[band].max(rows[10][band]);
    }
    let at = |quality: u16| {
        let low = (quality / 64) as usize;
        let fraction = u32::from(quality % 64);
        let mut bits = [0; BAND_COUNT];
        let mut found_shape = false;
        for band in mode.bands.clone().rev() {
            let lower = rows[low][band];
            let upper = rows[(low + 1).min(11)][band].max(lower);
            let value = lower + (upper - lower) * fraction / 64;
            found_shape |= value >= thresholds[band];
            bits[band] = if found_shape {
                value.min(caps[band])
            } else if value >= floor {
                floor.min(caps[band])
            } else {
                0
            };
        }
        (bits, bits.iter().sum::<u32>())
    };
    let mut low = 0u16;
    let mut high = 11 * 64u16;
    while low < high {
        let middle = low + (high - low).div_ceil(2);
        if at(middle).1 <= available {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    let (bits, used) = at(low);
    Ok(StaticAllocation {
        bits,
        remaining: available - used,
        quality_q6: low,
    })
}

/// Shape and gain budgets after allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BandAllocation {
    /// Shape allocation in eighth-bits.
    pub shape_bits: u32,
    /// Number of raw fine-energy bits per channel.
    pub fine_bits: u8,
    /// Final fine-energy refinement priority (true is priority one).
    pub low_priority: bool,
}

/// Resolved allocation including stereo syntax.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameAllocation {
    /// Band allocations, indexed by absolute band.
    pub bands: [BandAllocation; BAND_COUNT],
    /// Exclusive end of shape-coded bands.
    pub coded_end: usize,
    /// First intensity-stereo band (zero for mono).
    pub intensity: usize,
    /// Independently coded stereo shapes below the intensity boundary.
    pub dual_stereo: bool,
    /// True if a raw anti-collapse bit is reserved after the shapes.
    pub anti_collapse_reserved: bool,
    /// Unallocated eighth-bits to carry into shape reconstruction.
    pub balance: u32,
}

/// Maximum number of fine-energy bits per channel.
pub const MAX_FINE_BITS: u8 = 8;

fn intensity_cost(choices: usize) -> u32 {
    u32::from(mode_data::LOG2_FRAC[choices - 1])
}

/// Caller-resolved skip, stereo and fine-energy decisions.
///
/// RFC 6716 §4.3.3 does not specify all the integer operations that resolve
/// these decisions. The packet decoder must supply independently verified
/// decisions, rather than consuming speculative skip or stereo symbols.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedAllocation {
    /// Total eighth-bit budget of each band, including its fine energy.
    pub band_bits: [u32; BAND_COUNT],
    /// Fine-energy precision per channel, independently resolved.
    pub fine_bits: [u8; BAND_COUNT],
    /// Final fine refinement priorities.
    pub low_priority: [bool; BAND_COUNT],
    /// Exclusive end of the shape-coded bands.
    pub coded_end: usize,
    /// First intensity-stereo band (zero for mono).
    pub intensity: usize,
    /// Dual stereo flag.
    pub dual_stereo: bool,
    /// Whether an anti-collapse bit is reserved.
    pub anti_collapse_reserved: bool,
}

/// Partition an explicitly resolved allocation into shape and fine energy.
///
/// This does not decode skip flags, determine the intensity boundary, or
/// choose fine precision. It verifies that the resolved budgets are bounded,
/// then deducts the raw fine bits exactly (eight eighth-bits per bit/channel).
/// `available` excludes the capacity reserved for flags.
///
/// # Errors
/// Rejects inconsistent band bounds, stereo flags, precision or budgets.
pub fn partition_resolved(
    mode: &AllocationMode,
    resolved: &ResolvedAllocation,
    available: u32,
) -> Result<FrameAllocation, OpusError> {
    let caps = mode_caps(mode)?;
    let start = mode.bands.start;
    let end = mode.bands.end;
    let channels = u32::from(mode.channels);
    if resolved.coded_end <= start
        || resolved.coded_end > end
        || available > MAX_FRAME_BYTES as u32 * 64
        || (channels == 1 && (resolved.intensity != 0 || resolved.dual_stereo))
        || (channels == 2 && !(start..=resolved.coded_end).contains(&resolved.intensity))
        || (resolved.dual_stereo && resolved.intensity <= start)
    {
        return Err(OpusError::Malformed("invalid resolved CELT allocation"));
    }
    let mut bands = [BandAllocation::default(); BAND_COUNT];
    let mut used = 0u32;
    for band in 0..BAND_COUNT {
        let total = resolved.band_bits[band];
        let fine = resolved.fine_bits[band];
        if !(start..end).contains(&band) && (total != 0 || fine != 0) || fine > MAX_FINE_BITS {
            return Err(OpusError::Malformed("invalid resolved CELT band"));
        }
        let raw = u32::from(fine) * channels * 8;
        let shape_bits = total
            .checked_sub(raw)
            .ok_or(OpusError::Malformed("CELT fine energy exceeds band budget"))?;
        if (band >= resolved.coded_end && shape_bits != 0) || shape_bits > caps[band] {
            return Err(OpusError::Malformed("invalid CELT shape budget"));
        }
        used = used
            .checked_add(total)
            .filter(|&bits| bits <= available)
            .ok_or(OpusError::Malformed("CELT allocation exceeds frame budget"))?;
        bands[band] = BandAllocation {
            shape_bits,
            fine_bits: fine,
            low_priority: resolved.low_priority[band],
        };
    }
    Ok(FrameAllocation {
        bands,
        coded_end: resolved.coded_end,
        intensity: resolved.intensity,
        dual_stereo: resolved.dual_stereo,
        anti_collapse_reserved: resolved.anti_collapse_reserved,
        balance: available - used,
    })
}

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
        let cost = intensity_cost(choices as usize);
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

/// Signed shape-budget carry between bands (RFC 6716 §4.3.4.1).
///
/// This is the prose-level balance rule, not a complete CELT band decoder.
/// The enclosing decoder must supply the actual shape allocation and actual
/// entropy cost, both in eighth-bits. The allowed pulse counts, their cached
/// costs, recursive split syntax and exact final-bit guards are separate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ShapeBalance {
    balance: i64,
}

impl ShapeBalance {
    /// Unspent (positive) or overspent (negative) allocation in eighth-bits.
    #[must_use]
    pub const fn remaining(self) -> i64 {
        self.balance
    }

    /// Apply a third of the carry, half for the penultimate band, or all
    /// for the last. Signed integer division truncates toward zero.
    ///
    /// The result is bounded by the caller's remaining capacity, which
    /// must exclude independently reserved syntax.
    ///
    /// # Errors
    /// Rejects an empty remaining-band count or an out-of-range bit budget.
    pub fn target(
        self,
        allocated: u32,
        bands_remaining: usize,
        available: u32,
    ) -> Result<u32, OpusError> {
        if !(1..=BAND_COUNT).contains(&bands_remaining)
            || allocated > MAX_FRAME_BYTES as u32 * 64
            || available > MAX_FRAME_BYTES as u32 * 64
        {
            return Err(OpusError::Malformed("invalid CELT shape budget"));
        }
        let divisor = bands_remaining.min(3) as i64;
        Ok((i64::from(allocated) + self.balance / divisor).clamp(0, i64::from(available)) as u32)
    }

    /// Account for the difference between the original allocation and the
    /// observed entropy cost. Use the original allocation, not the
    /// carry-adjusted target, so the carry is not counted twice.
    ///
    /// # Errors
    /// Rejects invalid costs or a carry outside the maximum frame budget.
    pub fn account(&mut self, allocated: u32, actual: u32) -> Result<(), OpusError> {
        let limit = i64::from(MAX_FRAME_BYTES as u32 * 64);
        if i64::from(allocated) > limit || i64::from(actual) > limit {
            return Err(OpusError::Malformed("invalid CELT shape cost"));
        }
        let balance = self.balance + i64::from(allocated) - i64::from(actual);
        if !(-limit..=limit).contains(&balance) {
            return Err(OpusError::Malformed(
                "CELT shape balance exceeds frame capacity",
            ));
        }
        self.balance = balance;
        Ok(())
    }
}
