// SPDX-License-Identifier: Apache-2.0
//! Mathematical and entropy-stream checks of the CELT shape primitives.

use rustmpeg_audio::opus::celt::{
    CeltFrameSize, pvq,
    shape::{self, HadamardOrder, PartitionDecision, Shape, SplitGains, Spread},
};
use rustmpeg_audio::opus::{RangeDecoder, RangeEncoder};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

fn assert_near(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() <= 2e-14, "coefficient {i}: {a} != {b}");
    }
}

fn energy(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
}

#[test]
fn pvq_leaf_entropy_and_block_mask_are_exact() {
    let mut encoder = RangeEncoder::new(16).unwrap();
    // RFC 6716 §4.3.4.2, N=4/K=1 order:
    // +e0, +e1, +e2, +e3, -e3, -e2, -e1, -e0.
    encoder.encode_uint(5, 8).unwrap();
    let expected_range = encoder.range();
    let data = encoder.finish().unwrap();
    let mut decoder = RangeDecoder::new(&data);
    let leaf = shape::decode_pvq_leaf(&mut decoder, 4, 2, 1, Spread::None).unwrap();
    assert_eq!(leaf.coefficients(), &[0.0, 0.0, -1.0, 0.0]);
    assert_eq!(leaf.mask(), 0b10);
    assert_eq!(decoder.range(), expected_range);

    let mut decoder = RangeDecoder::new(&data);
    let spread = shape::decode_pvq_leaf(&mut decoder, 4, 2, 1, Spread::Normal).unwrap();
    assert_eq!(spread.mask(), 0b10);
    assert_eq!(&spread.coefficients()[..2], &[0.0, 0.0]);
    assert!((energy(spread.coefficients()) - 1.0).abs() < 1e-14);
    assert_eq!(decoder.range(), expected_range);
    let range = decoder.range();
    assert!(shape::decode_pvq_leaf(&mut decoder, 4, 3, 1, Spread::None).is_err());
    assert!(shape::decode_pvq_leaf(&mut decoder, 4, 2, 0, Spread::None).is_err());
    assert_eq!(decoder.range(), range);
    assert_eq!(pvq::collapse_mask(&[0; 8], 8).unwrap(), 0);
    assert_eq!(
        pvq::collapse_mask(&[1, 0, -3, 0, 2, 0, 0, -1], 8).unwrap(),
        0b1001_0101
    );
    assert_eq!(pvq::collapse_mask(&[0, 1, 0, 0, 0, -1], 2).unwrap(), 3);
    assert!(pvq::collapse_mask(&[0; 5], 2).is_err());
}

#[test]
fn recursive_partition_preserves_entropy_order_gains_and_mask() {
    let mut encoder = RangeEncoder::new(16).unwrap();
    encoder.encode_bit_logp(true, 1).unwrap(); // Root visitation order.
    encoder.encode_bit_logp(false, 1).unwrap(); // Right child visitation order.
    encoder.encode_uint(2, 4).unwrap(); // Right child's first leaf: -e1.
    encoder.encode_uint(0, 4).unwrap(); // Right child's second leaf: +e0.
    encoder.encode_uint(0, 8).unwrap(); // Left root child: +e0.
    let expected_range = encoder.range();
    let expected_tell = encoder.tell();
    let data = encoder.finish().unwrap();
    let mut decoder = RangeDecoder::new(&data);
    let mut nodes = Vec::new();
    let actual = shape::decode_partition(
        &mut decoder,
        CeltFrameSize::Samples480,
        8,
        4,
        |range, node| {
            nodes.push((node.offset, node.dimensions, node.blocks));
            if node.dimensions == 8 || (node.offset == 4 && node.dimensions == 4) {
                Ok(PartitionDecision::Split {
                    gains: SplitGains::from_angle(FRAC_PI_4)?,
                    second_first: range.decode_bit_logp(1)?,
                })
            } else {
                Ok(PartitionDecision::Pulses {
                    pulses: 1,
                    spread: Spread::None,
                })
            }
        },
    )
    .unwrap();
    assert_eq!(
        nodes,
        [(0, 8, 4), (4, 4, 2), (4, 2, 1), (6, 2, 1), (0, 4, 2)]
    );
    assert_near(
        actual.coefficients(),
        &[FRAC_1_SQRT_2, 0.0, 0.0, 0.0, 0.0, -0.5, 0.5, 0.0],
    );
    assert_eq!(actual.mask(), 0b1101);
    assert_eq!(actual.blocks(), 4);
    assert!((energy(actual.coefficients()) - 1.0).abs() < 1e-14);
    assert_eq!(decoder.range(), expected_range);
    assert_eq!(decoder.tell() as usize, expected_tell);
}

#[test]
fn split_bounds_and_zero_gain_masks() {
    let first = Shape::from_resolved(vec![1.0, 0.0], 1, 1).unwrap();
    let second = Shape::from_resolved(vec![0.0, -1.0], 1, 1).unwrap();
    let right_only = shape::combine_split(
        first.clone(),
        second.clone(),
        SplitGains::from_angle(FRAC_PI_2).unwrap(),
        2,
    )
    .unwrap();
    assert_eq!(right_only.coefficients(), &[0.0, 0.0, 0.0, -1.0]);
    assert_eq!(right_only.mask(), 2);
    let same_block =
        shape::combine_split(first, second, SplitGains::new(0.6, 0.8).unwrap(), 1).unwrap();
    assert_eq!(same_block.mask(), 1);
    assert_near(same_block.coefficients(), &[0.6, 0.0, 0.0, -0.8]);
    assert!(SplitGains::new(1.0, 1.0).is_err());
    assert!(SplitGains::from_angle(f64::NAN).is_err());
    let mut decoder = RangeDecoder::new(&[]);
    let mut calls = 0;
    let error = shape::decode_partition(&mut decoder, CeltFrameSize::Samples120, 16, 1, |_, _| {
        calls += 1;
        Ok(PartitionDecision::Split {
            gains: SplitGains::new(0.6, 0.8)?,
            second_first: false,
        })
    });
    assert!(error.is_err());
    assert_eq!(calls, 2);
    assert!(
        shape::decode_partition(&mut decoder, CeltFrameSize::Samples120, 3, 1, |_, _| Ok(
            PartitionDecision::Split {
                gains: SplitGains::new(0.6, 0.8)?,
                second_first: false
            }
        ))
        .is_err()
    );
    assert!(
        shape::decode_partition(&mut decoder, CeltFrameSize::Samples120, 4, 1, |_, _| Ok(
            PartitionDecision::Resolved(Shape::from_resolved(vec![1.0], 1, 1)?)
        ))
        .is_err()
    );
}

#[test]
fn spreading_matches_two_bin_closed_form() {
    for (mode, factor) in [
        (Spread::Light, 15.0),
        (Spread::Normal, 10.0),
        (Spread::Aggressive, 5.0),
    ] {
        let mut x = [1.0, 0.0];
        let angle = PI / 4.0 * (2.0f64 / (2.0 + factor)).powi(2);
        shape::spread_block_major(&mut x, 1, 1, mode).unwrap();
        assert_near(&x, &[angle.cos(), -angle.sin()]);
    }
    let mut x = [1.0, -2.0];
    shape::spread_block_major(&mut x, 1, 1, Spread::None).unwrap();
    assert_eq!(x, [1.0, -2.0]);
    assert!(shape::spread_block_major(&mut x, 1, 0, Spread::Normal).is_err());
    assert!(Spread::try_from(4).is_err());
}

// Independently compose the explicitly specified plane-rotation matrices
// (RFC 6716 §4.3.4.3), then multiply by the original coefficient vector.
fn spread_matrix(width: usize, n: usize, k: u32, factor: f64, input: &[f64]) -> Vec<f64> {
    let mut matrix = vec![vec![0.0; width]; width];
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let theta = FRAC_PI_4 * (n as f64 / (n as f64 + factor * f64::from(k))).powi(2);
    let mut apply = |indices: &[usize], angle: f64| {
        let pairs: Vec<_> = indices.windows(2).collect();
        for pair in pairs.iter().chain(pairs.iter().rev().skip(1)) {
            let i = pair[0];
            let j = pair[1];
            let old = matrix[i].clone();
            let other = matrix[j].clone();
            for c in 0..width {
                matrix[i][c] = angle.cos() * old[c] + angle.sin() * other[c];
                matrix[j][c] = -angle.sin() * old[c] + angle.cos() * other[c];
            }
        }
    };
    if width >= 8 {
        let stride = (1..=width)
            .min_by_key(|&s| (s * s).abs_diff(width))
            .unwrap();
        for k in 0..stride {
            let indices: Vec<_> = (k..width).step_by(stride).collect();
            apply(&indices, FRAC_PI_2 - theta);
        }
    }
    apply(&(0..width).collect::<Vec<_>>(), theta);
    matrix
        .iter()
        .map(|row| row.iter().zip(input).map(|(a, b)| a * b).sum())
        .collect()
}

#[test]
fn spreading_preserves_energy_and_block_isolation() {
    for width in [2, 3, 7, 8, 9, 10, 18, 22] {
        for blocks in [1, 2, 4, 8] {
            let n = width * blocks;
            let input: Vec<_> = (0..n)
                .map(|i| {
                    if i < width {
                        ((i as f64 + 0.2) * 0.7).sin()
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut output = input.clone();
            shape::spread_block_major(&mut output, blocks, 3, Spread::Aggressive).unwrap();
            let expected = spread_matrix(width, n, 3, 5.0, &input[..width]);
            assert_near(&output[..width], &expected);
            assert!(output[width..].iter().all(|&value| value == 0.0));
            assert!((energy(&output) - energy(&input)).abs() < 1e-13);
        }
    }
}

#[test]
fn tf_adjustment_tables_are_exact() {
    use CeltFrameSize::*;
    let frames = [Samples120, Samples240, Samples480, Samples960];
    // Tables 60, 61, 62 and 63 respectively.
    let expected = [
        [[0, -1], [0, -1], [0, -2], [0, -2]],
        [[0, -1], [0, -2], [0, -3], [0, -3]],
        [[0, -1], [1, 0], [2, 0], [3, 0]],
        [[0, -1], [1, -1], [1, -1], [1, -1]],
    ];
    for transient in [false, true] {
        for select in [false, true] {
            for (i, frame) in frames.into_iter().enumerate() {
                for choice in [false, true] {
                    assert_eq!(
                        shape::tf_adjustment(frame, transient, select, choice),
                        expected[usize::from(transient) * 2 + usize::from(select)][i]
                            [usize::from(choice)]
                    );
                }
            }
        }
    }
}

#[test]
fn normalized_hadamard_matches_direct_matrix_in_both_orders() {
    for levels in 0..=3 {
        let n = 1usize << levels;
        let sign = |row: usize, col: usize| {
            if (row & col).count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            }
        };
        for order in [HadamardOrder::Natural, HadamardOrder::Sequency] {
            let mut rows: Vec<_> = (0..n).collect();
            if order == HadamardOrder::Sequency {
                rows.sort_by_key(|&row| {
                    (1..n)
                        .filter(|&col| sign(row, col) != sign(row, col - 1))
                        .count()
                });
            }
            for stride in [1, 2, 3, 4] {
                let source: Vec<_> = (0..n * stride * 2)
                    .map(|i| (i as f64 * 0.37 + 1.0).cos())
                    .collect();
                let mut expected = vec![0.0; source.len()];
                for base in (0..source.len()).step_by(n * stride) {
                    for offset in 0..stride {
                        for out in 0..n {
                            expected[base + out * stride + offset] = (0..n)
                                .map(|k| sign(rows[k], out) * source[base + k * stride + offset])
                                .sum::<f64>()
                                / (n as f64).sqrt();
                        }
                    }
                }
                let mut actual = source.clone();
                shape::inverse_hadamard(&mut actual, levels, stride, order).unwrap();
                assert_near(&actual, &expected);
                assert!((energy(&actual) - energy(&source)).abs() < 1e-13);
            }
        }
    }
    let mut invalid = [1.0; 4];
    assert!(shape::inverse_hadamard(&mut invalid, 3, 1, HadamardOrder::Natural).is_err());
    assert!(shape::inverse_hadamard(&mut invalid, 1, usize::MAX, HadamardOrder::Natural).is_err());
    assert_eq!(invalid, [1.0; 4]);
    let interleaved = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let blocks = shape::deinterleave(&interleaved, 2).unwrap();
    assert_eq!(blocks, [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
    assert_eq!(shape::interleave(&blocks, 2).unwrap(), interleaved);
}

#[test]
fn stereo_and_optional_intensity_inversion_are_energy_preserving() {
    let mid = Shape::from_resolved(vec![1.0, 0.0], 2, 1).unwrap();
    let side = Shape::from_resolved(vec![0.0, 1.0], 2, 2).unwrap();
    let [left, right] =
        shape::couple_stereo(&mid, &side, SplitGains::new(0.6, 0.8).unwrap()).unwrap();
    assert_near(left.coefficients(), &[0.6, 0.8]);
    assert_near(right.coefficients(), &[0.6, -0.8]);
    assert_eq!(left.mask(), 3);
    assert_eq!(right.mask(), 3);
    assert!((energy(left.coefficients()) - 1.0).abs() < 1e-14);
    assert!((energy(right.coefficients()) - 1.0).abs() < 1e-14);
    let [a, b] = shape::intensity_stereo(&left, true, false);
    assert_near(a.coefficients(), &[0.6, 0.8]);
    assert_near(b.coefficients(), &[-0.6, -0.8]);
    let [a, b] = shape::intensity_stereo(&left, true, true);
    assert_eq!(a, b);
    assert!(
        shape::couple_stereo(
            &mid,
            &mid,
            SplitGains::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2).unwrap()
        )
        .is_err()
    );
}

#[test]
fn folding_and_anti_collapse_use_resolved_sources_and_preserve_mask() {
    let history = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(
        shape::extend_fold_history(&history, 2..4).unwrap(),
        [1.0, 2.0, 3.0, 4.0, 3.0, 4.0]
    );
    assert!(shape::extend_fold_history(&history, 3..5).is_err());
    let mut folded = shape::fold_shape(&[3.0, 4.0, 9.0, 9.0], &[0.0; 4], 2, 1).unwrap();
    assert_near(folded.coefficients(), &[0.6, 0.8, 0.0, 0.0]);
    shape::fill_collapsed(&mut folded, &[9.0, 9.0, 0.3, -0.4]).unwrap();
    let scale = 1.25f64.sqrt();
    assert_near(
        folded.coefficients(),
        &[0.6 / scale, 0.8 / scale, 0.3 / scale, -0.4 / scale],
    );
    assert_eq!(folded.mask(), 1);
    assert!((energy(folded.coefficients()) - 1.0).abs() < 1e-14);
    let before = folded.clone();
    assert!(shape::fill_collapsed(&mut folded, &[0.0, 0.0, f64::NAN, 0.0]).is_err());
    assert_eq!(folded, before);
    let zero = shape::fold_shape(&[1.0; 4], &[0.0; 4], 2, 0).unwrap();
    assert_eq!(zero.coefficients(), &[0.0; 4]);
    assert!(shape::fold_shape(&[0.0; 4], &[0.0; 4], 2, 1).is_err());
    assert!(Shape::from_resolved(vec![0.0; 4], 2, 4).is_err());
    // Normalization must remain finite for the full finite f64 domain.
    let tiny = shape::fold_shape(&[f64::MIN_POSITIVE; 2], &[0.0; 2], 1, 1).unwrap();
    let huge = shape::fold_shape(&[f64::MAX; 2], &[0.0; 2], 1, 1).unwrap();
    assert_near(tiny.coefficients(), &[FRAC_1_SQRT_2; 2]);
    assert_near(huge.coefficients(), &[FRAC_1_SQRT_2; 2]);
}
