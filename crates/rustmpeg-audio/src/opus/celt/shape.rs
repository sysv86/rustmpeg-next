// SPDX-License-Identifier: Apache-2.0
//! CELT shape reconstruction primitives (RFC 6716 §§4.3.4–4.3.6).
//!
//! The RFC prose defines PVQ indexing, spreading and TF choices, but not
//! the complete reference partition entropy syntax or folding/noise policy.
//! Functions taking resolved parameters do not decode that missing syntax.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4};
use std::ops::Range;

use super::{CeltFrameSize, pvq};
use crate::opus::{OpusError, RangeDecoder};

fn validate_geometry(dimensions: usize, blocks: usize) -> Result<(), OpusError> {
    if !(1..=pvq::MAX_DIMENSIONS).contains(&dimensions)
        || !(1..=8).contains(&blocks)
        || !blocks.is_power_of_two()
        || !dimensions.is_multiple_of(blocks)
    {
        return Err(OpusError::Malformed("invalid CELT shape geometry"));
    }
    Ok(())
}

fn all_blocks(blocks: usize) -> u8 {
    ((1u16 << blocks) - 1) as u8
}

fn validate_values(values: &[f64]) -> Result<(), OpusError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(OpusError::Malformed("nonfinite CELT shape"));
    }
    Ok(())
}

// Scaling by the largest coefficient first avoids underflow and overflow
// when a caller supplies very small or very large finite linear amplitudes.
fn normalize_shape(values: &mut [f64]) -> Result<(), OpusError> {
    validate_values(values)?;
    let max = values.iter().map(|x| x.abs()).fold(0.0, f64::max);
    if max == 0.0 {
        return Err(OpusError::Malformed("zero-norm CELT shape"));
    }
    let norm = values.iter().map(|x| (x / max).powi(2)).sum::<f64>().sqrt();
    for value in values {
        *value = (*value / max) / norm;
    }
    Ok(())
}

/// A shape in contiguous time-block order with its pulse occupancy mask.
///
/// A mask is metadata from entropy reconstruction, not a floating-point
/// test for nonzero coefficients after transforms. A resolved zero shape is
/// allowed for a band whose enclosing decoder chooses not to reconstruct it.
#[derive(Debug, Clone, PartialEq)]
pub struct Shape {
    coefficients: Vec<f64>,
    blocks: usize,
    mask: u8,
}

impl Shape {
    /// Constructs a shape from already resolved coefficients and a mask.
    ///
    /// The caller is responsible for the gain convention and mask provenance.
    pub fn from_resolved(
        coefficients: Vec<f64>,
        blocks: usize,
        mask: u8,
    ) -> Result<Self, OpusError> {
        validate_geometry(coefficients.len(), blocks)?;
        validate_values(&coefficients)?;
        if mask & !all_blocks(blocks) != 0 {
            return Err(OpusError::Malformed(
                "CELT collapse mask exceeds block count",
            ));
        }
        Ok(Self {
            coefficients,
            blocks,
            mask,
        })
    }

    /// Spectral shape in block-major order.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// Number of contiguous time blocks.
    #[must_use]
    pub const fn blocks(&self) -> usize {
        self.blocks
    }

    /// Pulse occupancy mask, one bit per time block.
    #[must_use]
    pub const fn mask(&self) -> u8 {
        self.mask
    }

    /// Consumes the shape and returns the coefficients.
    #[must_use]
    pub fn into_coefficients(self) -> Vec<f64> {
        self.coefficients
    }
}

/// Spreading factor selected by the CELT spread symbol (RFC 6716 Table 59).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Spread {
    /// No rotation.
    None,
    /// Rotation factor 15.
    Light,
    /// Rotation factor 10.
    Normal,
    /// Rotation factor 5.
    Aggressive,
}

impl TryFrom<u8> for Spread {
    type Error = OpusError;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::None),
            1 => Ok(Self::Light),
            2 => Ok(Self::Normal),
            3 => Ok(Self::Aggressive),
            _ => Err(OpusError::Malformed("invalid CELT spread symbol")),
        }
    }
}

// The sequence of rotations in Section 4.3.4.3: forward adjacent pairs,
// then the reverse sequence excluding the turning-point pair. A strided
// sequence uses the same operation on the selected subsequence.
fn rotate_chain(values: &mut [f64], start: usize, stride: usize, count: usize, angle: f64) {
    if count < 2 {
        return;
    }
    let (sin, cos) = angle.sin_cos();
    let mut rotate = |index: usize| {
        let i = start + index * stride;
        let j = i + stride;
        let (a, b) = (values[i], values[j]);
        values[i] = cos * a + sin * b;
        values[j] = -sin * a + cos * b;
    };
    for i in 0..count - 1 {
        rotate(i);
    }
    for i in (0..count - 2).rev() {
        rotate(i);
    }
}

/// Applies the spreading rotations described in RFC 6716 §4.3.4.3.
///
/// The input is block-major, and the gain uses the full vector dimension N
/// and pulse count K. The second, strided rotation is applied before the
/// adjacent rotation for blocks at least eight samples wide. This is the
/// prose-defined mathematical rotation, not a claim of fixed-point reference
/// equivalence or of mode-specific spreading decisions absent from the prose.
///
/// # Errors
/// Rejects invalid geometry, zero-pulse input and nonfinite values.
pub fn spread_block_major(
    values: &mut [f64],
    blocks: usize,
    pulses: u32,
    spread: Spread,
) -> Result<(), OpusError> {
    validate_geometry(values.len(), blocks)?;
    validate_values(values)?;
    if pulses == 0 {
        return Err(OpusError::Malformed(
            "spreading requires a nonzero pulse count",
        ));
    }
    let factor = match spread {
        Spread::None => return Ok(()),
        Spread::Light => 15.0,
        Spread::Normal => 10.0,
        Spread::Aggressive => 5.0,
    };
    let n = values.len() as f64;
    let gain = n / (n + factor * f64::from(pulses));
    let theta = FRAC_PI_4 * gain * gain;
    let width = values.len() / blocks;
    // Work on a local copy so nonfinite output cannot corrupt the input.
    let mut output = values.to_vec();
    for block in output.chunks_exact_mut(width) {
        if width >= 8 {
            let stride = (width as f64).sqrt().round() as usize;
            for offset in 0..stride {
                let count = (width - offset).div_ceil(stride);
                rotate_chain(block, offset, stride, count, FRAC_PI_2 - theta);
            }
        }
        rotate_chain(block, 0, 1, width, theta);
    }
    validate_values(&output)?;
    values.copy_from_slice(&output);
    Ok(())
}

/// Decodes one nonzero unsplit PVQ leaf and normalizes its pulse vector.
///
/// The collapse mask is computed before spreading. The caller selects K,
/// block geometry, spread and the appropriate entropy budget. Single-bin
/// special syntax and zero-pulse folding are not selected by this routine.
pub fn decode_pvq_leaf(
    decoder: &mut RangeDecoder<'_>,
    dimensions: usize,
    blocks: usize,
    pulses: u32,
    spread: Spread,
) -> Result<Shape, OpusError> {
    validate_geometry(dimensions, blocks)?;
    if dimensions < 2 || pulses == 0 {
        return Err(OpusError::Malformed(
            "CELT leaf requires resolved nonzero PVQ syntax",
        ));
    }
    let vector = pvq::decode_pulses(decoder, dimensions, pulses)?;
    let mask = pvq::collapse_mask(&vector, blocks)?;
    let mut coefficients = pvq::normalize(&vector)?;
    spread_block_major(&mut coefficients, blocks, pulses, spread)?;
    Shape::from_resolved(coefficients, blocks, mask)
}

/// Resolved gains for a shape split or normalized-domain stereo pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitGains {
    first: f64,
    second: f64,
}

impl SplitGains {
    /// Validates nonnegative gains whose squared sum is one.
    ///
    /// Small floating-point rounding error is accepted; the angle entropy
    /// model and fixed-point quantization must be resolved by the caller.
    pub fn new(first: f64, second: f64) -> Result<Self, OpusError> {
        if !(0.0..=1.0).contains(&first)
            || !(0.0..=1.0).contains(&second)
            || (first * first + second * second - 1.0).abs() > 1e-9
        {
            return Err(OpusError::Malformed("invalid CELT split gains"));
        }
        Ok(Self { first, second })
    }

    /// Converts a resolved angle in radians in the closed first quadrant
    /// into complementary gains. Endpoint gains are exactly zero or one.
    pub fn from_angle(angle: f64) -> Result<Self, OpusError> {
        if !(0.0..=FRAC_PI_2).contains(&angle) {
            return Err(OpusError::Malformed("invalid CELT split angle"));
        }
        if angle == 0.0 {
            return Self::new(1.0, 0.0);
        }
        if angle == FRAC_PI_2 {
            return Self::new(0.0, 1.0);
        }
        let (sin, cos) = angle.sin_cos();
        Self::new(cos, sin)
    }
}

/// Concatenates two equally sized decoded sub-vectors using resolved gains.
///
/// For one time block both halves belong to that block. With multiple
/// time blocks, each half contains half of the parent's contiguous blocks.
/// Unit-norm children and complementary gains give a unit-norm parent.
pub fn combine_split(
    first: Shape,
    second: Shape,
    gains: SplitGains,
    blocks: usize,
) -> Result<Shape, OpusError> {
    let dimensions = first.coefficients.len() + second.coefficients.len();
    validate_geometry(dimensions, blocks)?;
    let child_blocks = (blocks / 2).max(1);
    if first.coefficients.len() != second.coefficients.len()
        || first.blocks != child_blocks
        || second.blocks != child_blocks
    {
        return Err(OpusError::Malformed("inconsistent CELT partition children"));
    }
    let a = if gains.first == 0.0 { 0 } else { first.mask };
    let b = if gains.second == 0.0 { 0 } else { second.mask };
    let mask = if blocks == 1 {
        a | b
    } else {
        a | (b << child_blocks)
    };
    let coefficients = first
        .coefficients
        .into_iter()
        .map(|x| x * gains.first)
        .chain(second.coefficients.into_iter().map(|x| x * gains.second))
        .collect();
    Shape::from_resolved(coefficients, blocks, mask)
}

/// Geometry of a node in a recursive partition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartitionNode {
    /// Number of coefficients.
    pub dimensions: usize,
    /// Number of contiguous time blocks.
    pub blocks: usize,
    /// Remaining permitted recursive split levels.
    pub splits_left: u32,
    /// Coefficient offset in the original partition.
    pub offset: usize,
}

/// A partition decision supplied by the entropy/allocation layer.
#[derive(Debug, Clone)]
pub enum PartitionDecision {
    /// Decode a nonzero, unsplit PVQ codebook.
    Pulses {
        /// Pulse count K.
        pulses: u32,
        /// Resolved spreading mode.
        spread: Spread,
    },
    /// A shape already reconstructed by the caller, e.g. a folded band
    /// or a single-bin sign decoded with the proper syntax.
    Resolved(Shape),
    /// Split in half, using gains and entropy visitation order that have
    /// already been resolved by the caller.
    Split {
        /// Complementary gains.
        gains: SplitGains,
        /// Decode the second half first if true.
        second_first: bool,
    },
}

/// Drives recursive shape decoding with a caller-supplied allocation policy.
///
/// The callback is invoked at each node with the live range decoder; it can
/// decode the split angle and choose the next leaf based on remaining bits.
/// This routine owns bounded recursion, PVQ leaf decoding and reconstruction,
/// not the missing reference-exact split angle, budget and folding syntax.
/// The maximum recursion depth is LM+1 (RFC 6716 §4.3.4.4).
pub fn decode_partition<F>(
    decoder: &mut RangeDecoder<'_>,
    frame: CeltFrameSize,
    dimensions: usize,
    blocks: usize,
    mut decide: F,
) -> Result<Shape, OpusError>
where
    F: FnMut(&mut RangeDecoder<'_>, PartitionNode) -> Result<PartitionDecision, OpusError>,
{
    validate_geometry(dimensions, blocks)?;
    fn visit<F>(
        decoder: &mut RangeDecoder<'_>,
        node: PartitionNode,
        decide: &mut F,
    ) -> Result<Shape, OpusError>
    where
        F: FnMut(&mut RangeDecoder<'_>, PartitionNode) -> Result<PartitionDecision, OpusError>,
    {
        match decide(decoder, node)? {
            PartitionDecision::Pulses { pulses, spread } => {
                decode_pvq_leaf(decoder, node.dimensions, node.blocks, pulses, spread)
            }
            PartitionDecision::Resolved(shape) => {
                if shape.blocks != node.blocks || shape.coefficients.len() != node.dimensions {
                    return Err(OpusError::Malformed(
                        "resolved CELT partition has wrong geometry",
                    ));
                }
                Ok(shape)
            }
            PartitionDecision::Split {
                gains,
                second_first,
            } => {
                if node.splits_left == 0 || node.dimensions < 2 || node.dimensions % 2 != 0 {
                    return Err(OpusError::Malformed("invalid CELT recursive split"));
                }
                let first = PartitionNode {
                    dimensions: node.dimensions / 2,
                    blocks: (node.blocks / 2).max(1),
                    splits_left: node.splits_left - 1,
                    offset: node.offset,
                };
                let second = PartitionNode {
                    offset: node.offset + first.dimensions,
                    ..first
                };
                let (a, b) = if second_first {
                    let b = visit(decoder, second, decide)?;
                    let a = visit(decoder, first, decide)?;
                    (a, b)
                } else {
                    (
                        visit(decoder, first, decide)?,
                        visit(decoder, second, decide)?,
                    )
                };
                combine_split(a, b, gains, node.blocks)
            }
        }
    }
    visit(
        decoder,
        PartitionNode {
            dimensions,
            blocks,
            splits_left: frame.lm() + 1,
            offset: 0,
        },
        &mut decide,
    )
}

/// Reconstructs normalized left and right shapes from resolved mid and side
/// shapes (RFC 6716 §§4.3 and 5.3.5).
///
/// The caller supplies the decoded gains and handles special stereo
/// degenerate cases or angle entropy decisions. Exact cancellation of a
/// channel returns an error rather than inventing a fallback shape.
pub fn couple_stereo(
    mid: &Shape,
    side: &Shape,
    gains: SplitGains,
) -> Result<[Shape; 2], OpusError> {
    if mid.blocks != side.blocks || mid.coefficients.len() != side.coefficients.len() {
        return Err(OpusError::Malformed("inconsistent CELT stereo shapes"));
    }
    let mut left = Vec::with_capacity(mid.coefficients.len());
    let mut right = Vec::with_capacity(mid.coefficients.len());
    for (&m, &s) in mid.coefficients.iter().zip(&side.coefficients) {
        left.push(gains.first * m + gains.second * s);
        right.push(gains.first * m - gains.second * s);
    }
    normalize_shape(&mut left)?;
    normalize_shape(&mut right)?;
    let mask = (if gains.first == 0.0 { 0 } else { mid.mask })
        | (if gains.second == 0.0 { 0 } else { side.mask });
    Ok([
        Shape::from_resolved(left, mid.blocks, mask)?,
        Shape::from_resolved(right, mid.blocks, mask)?,
    ])
}

/// Copies a resolved intensity-stereo shape to both channels.
///
/// RFC 8251 §10 permits suppressing the optional 180-degree phase shift
/// when downmixing to mono. The caller chooses that output policy explicitly.
#[must_use]
pub fn intensity_stereo(shape: &Shape, inverted: bool, suppress_inversion: bool) -> [Shape; 2] {
    let mut right = shape.clone();
    if inverted && !suppress_inversion {
        for value in &mut right.coefficients {
            *value = -*value;
        }
    }
    [shape.clone(), right]
}

/// Signed TF adjustment from RFC 6716 Tables 60–63.
#[must_use]
pub const fn tf_adjustment(
    frame: CeltFrameSize,
    transient: bool,
    select: bool,
    choice: bool,
) -> i8 {
    let lm = frame.lm() as usize;
    // The four table columns are the two choices for each select value.
    const LONG: [[i8; 4]; 4] = [
        [0, -1, 0, -1],
        [0, -1, 0, -2],
        [0, -2, 0, -3],
        [0, -2, 0, -3],
    ];
    const SHORT: [[i8; 4]; 4] = [[0, -1, 0, -1], [1, 0, 1, -1], [2, 0, 1, -1], [3, 0, 1, -1]];
    let column = select as usize * 2 + choice as usize;
    if transient {
        SHORT[lm][column]
    } else {
        LONG[lm][column]
    }
}

/// Ordering of coefficients entering an inverse normalized Hadamard transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HadamardOrder {
    /// Natural Sylvester matrix row order.
    Natural,
    /// Increasing number of sign changes (sequency order).
    Sequency,
}

/// Applies the inverse orthonormal Hadamard transform to strided groups.
///
/// For a group of 2^levels values, stride is the separation between
/// neighboring values in that group. Groups are repeated across each
/// contiguous span of stride * 2^levels coefficients. This implements
/// the mathematical transform in RFC 6716 §4.3.4.5; the enclosing decoder
/// supplies the layout and direction-specific TF permutation.
pub fn inverse_hadamard(
    values: &mut [f64],
    levels: u32,
    stride: usize,
    order: HadamardOrder,
) -> Result<(), OpusError> {
    validate_geometry(values.len(), 1)?;
    validate_values(values)?;
    if levels > 3 || stride == 0 {
        return Err(OpusError::Malformed("invalid CELT Hadamard geometry"));
    }
    let size = 1usize << levels;
    let span = stride
        .checked_mul(size)
        .filter(|&span| values.len().is_multiple_of(span))
        .ok_or(OpusError::Malformed("invalid CELT Hadamard stride"))?;
    let mut output = values.to_vec();
    let mut work = [0.0; 8];
    for group in output.chunks_exact_mut(span) {
        for offset in 0..stride {
            for i in 0..size {
                let index = if levels == 0 || order == HadamardOrder::Natural {
                    i
                } else {
                    let gray = i ^ (i >> 1);
                    gray.reverse_bits() >> (usize::BITS - levels)
                };
                work[index] = group[offset + i * stride];
            }
            for level in 0..levels {
                let half = 1usize << level;
                for pair in work[..size].chunks_exact_mut(2 * half) {
                    let (a, b) = pair.split_at_mut(half);
                    for (x, y) in a.iter_mut().zip(b) {
                        let (u, v) = (*x * FRAC_1_SQRT_2, *y * FRAC_1_SQRT_2);
                        *x = u + v;
                        *y = u - v;
                    }
                }
            }
            for i in 0..size {
                group[offset + i * stride] = work[i];
            }
        }
    }
    validate_values(&output)?;
    values.copy_from_slice(&output);
    Ok(())
}

/// Converts a frequency-major interleaved vector into contiguous time blocks.
pub fn deinterleave(values: &[f64], blocks: usize) -> Result<Vec<f64>, OpusError> {
    validate_geometry(values.len(), blocks)?;
    validate_values(values)?;
    let width = values.len() / blocks;
    Ok((0..blocks)
        .flat_map(|b| (0..width).map(move |i| values[i * blocks + b]))
        .collect())
}

/// Converts contiguous time blocks to frequency-major interleaved order.
pub fn interleave(values: &[f64], blocks: usize) -> Result<Vec<f64>, OpusError> {
    validate_geometry(values.len(), blocks)?;
    validate_values(values)?;
    let width = values.len() / blocks;
    Ok((0..width)
        .flat_map(|i| (0..blocks).map(move |b| values[b * width + i]))
        .collect())
}

/// Extends resolved first-band folding history by repeating a selected part.
///
/// RFC 8251 §9 requires repetition rather than falling back to noise when
/// the first hybrid band is too narrow for the second. The folding source
/// range and history offsets are deliberately supplied by the caller.
pub fn extend_fold_history(first: &[f64], repeat: Range<usize>) -> Result<Vec<f64>, OpusError> {
    validate_geometry(first.len(), 1)?;
    validate_values(first)?;
    let repeated = first
        .get(repeat)
        .ok_or(OpusError::Malformed("invalid CELT folding repeat range"))?;
    validate_geometry(first.len() + repeated.len(), 1)?;
    let mut output = first.to_vec();
    output.extend_from_slice(repeated);
    Ok(output)
}

/// Reconstructs a normalized folded shape from a resolved history slice and
/// caller-supplied perturbation, preserving the resolved occupancy mask.
///
/// This is the reconstruction operation, not the mode-dependent source-band
/// selection, mask propagation policy or noise generation algorithm.
pub fn fold_shape(
    source: &[f64],
    perturbation: &[f64],
    blocks: usize,
    mask: u8,
) -> Result<Shape, OpusError> {
    validate_geometry(source.len(), blocks)?;
    if source.len() != perturbation.len() || mask & !all_blocks(blocks) != 0 {
        return Err(OpusError::Malformed("invalid CELT folding parameters"));
    }
    validate_values(source)?;
    validate_values(perturbation)?;
    let mut coefficients: Vec<_> = source
        .iter()
        .zip(perturbation)
        .map(|(a, b)| a + b)
        .collect();
    // A collapsed block has no fold source. Do not manufacture a nonzero
    // occupancy mask from the perturbation.
    if mask == 0 {
        coefficients.fill(0.0);
    } else {
        let width = coefficients.len() / blocks;
        for (i, block) in coefficients.chunks_exact_mut(width).enumerate() {
            if mask & (1 << i) == 0 {
                block.fill(0.0);
            }
        }
        normalize_shape(&mut coefficients)?;
    }
    Shape::from_resolved(coefficients, blocks, mask)
}

/// Inserts resolved noise into collapsed blocks and renormalizes the band.
///
/// RFC 6716 §4.3.5 specifies insertion based on the minimum energy of the
/// previous two frames, followed by normalization. The caller supplies
/// noise already scaled to the band's normalized amplitude convention.
/// The exact generator, amplitude cap and state updates are not defined
/// here. The original entropy occupancy mask is preserved for the caller.
pub fn fill_collapsed(shape: &mut Shape, noise: &[f64]) -> Result<(), OpusError> {
    if noise.len() != shape.coefficients.len() {
        return Err(OpusError::Malformed(
            "invalid CELT anti-collapse noise length",
        ));
    }
    validate_values(noise)?;
    if shape.mask == all_blocks(shape.blocks) {
        return Ok(());
    }
    let width = shape.coefficients.len() / shape.blocks;
    let mut output = shape.coefficients.clone();
    for (index, block) in output.chunks_exact_mut(width).enumerate() {
        if shape.mask & (1 << index) == 0 {
            block.copy_from_slice(&noise[index * width..(index + 1) * width]);
        }
    }
    normalize_shape(&mut output)?;
    shape.coefficients = output;
    Ok(())
}
