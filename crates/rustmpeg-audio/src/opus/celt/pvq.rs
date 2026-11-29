// SPDX-License-Identifier: Apache-2.0
//! Signed pyramid vector codebooks and exact uniform index decoding.
//!
//! RFC 6716, Sections 4.3.4.1 and 4.3.4.2. This module handles a single
//! unsplit codebook; shape folding, spreading, stereo and recursive splitting
//! are separate operations.

use crate::opus::{OpusError, RangeDecoder};

/// Largest single-channel CELT band in the standard Opus mode (Table 55).
pub const MAX_DIMENSIONS: usize = 176;

// A sentinel strictly greater than every range-codable codebook size.
const LIMIT: u64 = u32::MAX as u64 + 1;

// Evaluate a binomial coefficient without allocating a pulse-count-sized
// table. Values beyond the representable codebook size can be saturated:
// all terms in the counting formula are nonnegative.
fn binomial_capped(n: u32, k: u32) -> u64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut result = 1u64;
    for i in 1..=k {
        result = result * u64::from(n - k + i) / u64::from(i);
        if result >= LIMIT {
            return LIMIT;
        }
    }
    result
}

// Count vectors by the number j of nonzero coordinates:
// choose j coordinates, assign j signs, then distribute K positive pulses
// among those coordinates. This is equivalent to the recurrence V(N,K)
// in Section 4.3.4.2, including its base cases.
fn count_capped(n: usize, k: u32) -> u64 {
    if k == 0 {
        return 1;
    }
    if n == 0 {
        return 0;
    }
    let mut result = 0u64;
    let mut signs = 1u64;
    for j in 1..=n.min(k as usize) as u32 {
        signs = (signs * 2).min(LIMIT);
        let coordinates = binomial_capped(n as u32, j);
        let compositions = binomial_capped(k - 1, j - 1);
        let term = signs
            .saturating_mul(coordinates)
            .saturating_mul(compositions)
            .min(LIMIT);
        result = (result + term).min(LIMIT);
        if result == LIMIT {
            break;
        }
    }
    result
}

/// Counts signed integer vectors with N coordinates and L1 norm K.
///
/// The result is the exclusive upper bound for the uniformly coded index
/// defined by RFC 6716, Section 4.3.4.2.
///
/// # Errors
/// Rejects unsupported dimensions, pulse magnitudes outside signed 32-bit
/// range, and codebooks too large for a 32-bit uniform range symbol. The
/// latter must be split by the enclosing CELT shape decoder.
pub fn codebook_size(dimensions: usize, pulses: u32) -> Result<u32, OpusError> {
    if !(1..=MAX_DIMENSIONS).contains(&dimensions) || pulses > i32::MAX as u32 {
        return Err(OpusError::Malformed(
            "invalid CELT PVQ dimensions or pulse count",
        ));
    }
    u32::try_from(count_capped(dimensions, pulses))
        .map_err(|_| OpusError::Malformed("CELT PVQ codebook requires splitting"))
}

// Number of vectors before the zero-magnitude branch for the leading
// coordinate, when the remaining pulse count is k.
fn positive_prefix(n: usize, k: u32) -> u64 {
    if k == 0 {
        return 0;
    }
    (count_capped(n, k) - count_capped(n - 1, k)) / 2
}

/// Recovers the signed integer pulse vector from its RFC 6716 codeword index.
///
/// The search implements the ordering in Section 4.3.4.2. Binary search of
/// the cumulative counts avoids a loop proportional to the pulse magnitude.
///
/// # Errors
/// Rejects invalid or oversized codebooks and indices outside the codebook.
pub fn unrank(dimensions: usize, pulses: u32, index: u32) -> Result<Vec<i32>, OpusError> {
    let size = codebook_size(dimensions, pulses)?;
    if index >= size {
        return Err(OpusError::RangeValue {
            value: index,
            ft: size,
        });
    }
    let mut result = vec![0; dimensions];
    let mut k = pulses;
    let mut index = u64::from(index);
    for (j, value) in result.iter_mut().enumerate() {
        if k == 0 {
            break;
        }
        let n = dimensions - j;
        let first_negative = positive_prefix(n, k) + count_capped(n - 1, k);
        let negative = index >= first_negative;
        if negative {
            index -= first_negative;
        }

        // Prefix(m) is sum_{t=0}^{m-1} V(n-1,t). Find the largest
        // remaining pulse count m whose prefix does not exceed the index.
        let mut low = 0u32;
        let mut high = k;
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            if positive_prefix(n, middle) <= index {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        index -= positive_prefix(n, low);
        let magnitude = (k - low) as i32;
        *value = if negative { -magnitude } else { magnitude };
        k = low;
    }
    if k != 0 || index != 0 {
        return Err(OpusError::Malformed("invalid CELT PVQ codeword"));
    }
    Ok(result)
}

/// Computes the RFC 6716 Section 4.3.4.2 codeword index for a signed pulse
/// vector of L1 norm `pulses`.
///
/// Inverse of [`unrank`].
pub fn rank(vector: &[i32]) -> Result<(u32, u32), OpusError> {
    let dimensions = vector.len();
    let pulses: u64 = vector.iter().map(|&v| u64::from(v.unsigned_abs())).sum();
    let pulses =
        u32::try_from(pulses).map_err(|_| OpusError::Malformed("CELT PVQ pulse count overflow"))?;
    let size = codebook_size(dimensions, pulses)?;
    let mut k = pulses;
    let mut index = 0u64;
    for (j, &value) in vector.iter().enumerate() {
        if k == 0 {
            break;
        }
        let n = dimensions - j;
        let mag = value.unsigned_abs();
        let rem = k - mag;
        if value < 0 {
            index += positive_prefix(n, k) + count_capped(n - 1, k);
        }
        index += positive_prefix(n, rem);
        k = rem;
    }
    Ok((index as u32, size))
}

/// Quantizes a normalized floating-point vector onto the signed L1 sphere of
/// radius `pulses` using greedy cosine-similarity search.
pub fn quantize_vector(values: &[f64], pulses: u32) -> Result<Vec<i32>, OpusError> {
    let n = values.len();
    if !(1..=MAX_DIMENSIONS).contains(&n) || pulses == 0 {
        return Err(OpusError::Malformed("invalid CELT PVQ quantization input"));
    }
    let mut iy = vec![0i32; n];
    let abs_x: Vec<f64> = values.iter().map(|v| v.abs()).collect();
    let mut xy = 0.0f64;
    let mut yy = 0.0f64;
    let mut pulses_left = pulses;

    // Initial projection when K is large.
    let l1: f64 = abs_x.iter().sum();
    if l1 > 1e-12 && pulses > 1 {
        let scale = f64::from(pulses - 1) / l1;
        let mut used = 0u32;
        for i in 0..n {
            let p = (abs_x[i] * scale).floor() as u32;
            if p > 0 {
                let pf = f64::from(p);
                iy[i] = p as i32;
                xy += abs_x[i] * pf;
                yy += pf * pf;
                used += p;
            }
        }
        pulses_left -= used;
    }

    for _ in 0..pulses_left {
        let mut best_idx = 0usize;
        let mut best_score = -1.0f64;
        for i in 0..n {
            let new_xy = xy + abs_x[i];
            let new_yy = yy + 2.0 * f64::from(iy[i]) + 1.0;
            let score = (new_xy * new_xy) / new_yy;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        xy += abs_x[best_idx];
        yy += 2.0 * f64::from(iy[best_idx]) + 1.0;
        iy[best_idx] += 1;
    }

    for (dst, &src) in iy.iter_mut().zip(values) {
        if src < 0.0 {
            *dst = -*dst;
        }
    }
    Ok(iy)
}

/// Decodes a single uniform PVQ codeword and recovers its signed pulse vector.
///
/// A zero-pulse codebook contains only the zero vector and consumes no bits.
/// This primitive does not select when a CELT band instead uses a raw sign,
/// folding or a recursive split.
///
/// # Errors
/// Propagates invalid codebook and range decoder errors.
pub fn decode_pulses(
    decoder: &mut RangeDecoder<'_>,
    dimensions: usize,
    pulses: u32,
) -> Result<Vec<i32>, OpusError> {
    let size = codebook_size(dimensions, pulses)?;
    let index = if size == 1 {
        0
    } else {
        decoder.decode_uint(size)?
    };
    unrank(dimensions, pulses, index)
}

/// Scales a nonzero signed pulse vector to unit L2 norm.
///
/// # Errors
/// Rejects an empty, oversized or zero-norm vector. Zero-pulse bands need
/// separate folding or noise handling in the shape decoder.
pub fn normalize(vector: &[i32]) -> Result<Vec<f64>, OpusError> {
    if !(1..=MAX_DIMENSIONS).contains(&vector.len()) {
        return Err(OpusError::Malformed("invalid CELT PVQ vector length"));
    }
    let norm = vector
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    if norm == 0.0 {
        return Err(OpusError::Malformed(
            "cannot normalize a zero CELT PVQ vector",
        ));
    }
    Ok(vector.iter().map(|&x| f64::from(x) / norm).collect())
}

/// Returns the nonempty time-block mask of a block-major pulse vector.
///
/// Bit b is set exactly when at least one integer pulse is present in
/// block b. This must be evaluated before spreading, which can move
/// coefficients within a block (RFC 6716, Sections 4.3.4.3 and 4.3.5).
///
/// # Errors
/// Rejects invalid CELT dimensions or block geometry.
pub fn collapse_mask(vector: &[i32], blocks: usize) -> Result<u8, OpusError> {
    if !(1..=MAX_DIMENSIONS).contains(&vector.len())
        || !(1..=8).contains(&blocks)
        || !blocks.is_power_of_two()
        || !vector.len().is_multiple_of(blocks)
    {
        return Err(OpusError::Malformed("invalid CELT PVQ block geometry"));
    }
    let width = vector.len() / blocks;
    let mut mask = 0u8;
    for (block, values) in vector.chunks_exact(width).enumerate() {
        if values.iter().any(|&pulse| pulse != 0) {
            mask |= 1 << block;
        }
    }
    Ok(mask)
}

/// Exact mathematical upper bound on the cost of a uniform codebook, in
/// eighth-bits: ceil(8 * log2(size)).
///
/// Evaluating the integer bit length of size^8 avoids floating-point rounding
/// at power-of-two boundaries. This is not a replacement for the normative
/// mode-specific CELT pulse cache.
///
/// # Errors
/// Rejects an empty codebook.
pub fn uniform_cost(size: u32) -> Result<u32, OpusError> {
    if size == 0 {
        return Err(OpusError::Malformed("empty CELT PVQ codebook"));
    }
    let mut power = [0u32; 8];
    power[0] = 1;
    for _ in 0..8 {
        let mut carry = 0u64;
        for word in &mut power {
            let product = u64::from(*word) * u64::from(size) + carry;
            *word = product as u32;
            carry = product >> 32;
        }
    }
    let highest = power.iter().rposition(|&word| word != 0).unwrap_or(0);
    let bit_length = highest as u32 * 32 + 32 - power[highest].leading_zeros();
    let is_power_of_two = power.iter().map(|word| word.count_ones()).sum::<u32>() == 1;
    Ok(bit_length - u32::from(is_power_of_two))
}
