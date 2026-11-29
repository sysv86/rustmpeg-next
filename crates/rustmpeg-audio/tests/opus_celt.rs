// SPDX-License-Identifier: Apache-2.0
//! Independent mathematical and range-stream checks of the CELT primitives.

#[path = "support/range_encoder.rs"]
mod range_encoder;

use range_encoder::RangeEncoder;
use rustmpeg_audio::RangeDecoder;
use rustmpeg_audio::opus::celt::{
    BAND_COUNT, CeltFrameSize, allocation, band_width, energy, mdct, pvq,
};
use std::f64::consts::PI;

const FRAMES: [CeltFrameSize; 4] = [
    CeltFrameSize::Samples120,
    CeltFrameSize::Samples240,
    CeltFrameSize::Samples480,
    CeltFrameSize::Samples960,
];

#[test]
fn band_geometry_matches_frequency_boundaries() {
    // Table 55 frequency edges, expressed as 200 Hz bin indices.
    let boundaries = [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
    ];
    for frame in FRAMES {
        let multiplier = frame.samples() / 120;
        let mut sum = 0;
        for (band, edge) in boundaries.windows(2).enumerate() {
            let width = band_width(frame, band).unwrap();
            assert_eq!(width, (edge[1] - edge[0]) * multiplier);
            sum += width;
        }
        assert_eq!(sum, 100 * multiplier);
        assert_eq!(band_width(frame, BAND_COUNT), None);
    }
}

// Independent enumeration of the signed L1 sphere. Positive leading
// coordinates descend to zero, followed by negative coordinates in the
// same descending magnitude order, with the remaining coordinates nested.
fn enumerate_vectors(n: usize, k: i32) -> Vec<Vec<i32>> {
    if n == 0 {
        return if k == 0 { vec![vec![]] } else { vec![] };
    }
    let mut result = Vec::new();
    for first in (0..=k).rev().chain((1..=k).rev().map(|m| -m)) {
        for rest in enumerate_vectors(n - 1, k - first.abs()) {
            let mut vector = vec![first];
            vector.extend(rest);
            result.push(vector);
        }
    }
    result
}

#[test]
fn pvq_exhaustively_matches_enumerated_small_codebooks() {
    for n in 1..=5 {
        for k in 0..=6 {
            let expected = enumerate_vectors(n, k);
            let count = pvq::codebook_size(n, k as u32).unwrap();
            assert_eq!(count as usize, expected.len());
            for (index, vector) in expected.iter().enumerate() {
                assert_eq!(pvq::unrank(n, k as u32, index as u32).unwrap(), *vector);
            }
            assert!(pvq::unrank(n, k as u32, count).is_err());
        }
    }
}

#[test]
fn pvq_counts_match_rfc_recurrence_and_reject_oversized_codebooks() {
    const K: usize = 64;
    const N: usize = pvq::MAX_DIMENSIONS;
    const CAP: u64 = 1u64 << 32;
    let mut counts = vec![[0u64; K + 1]; N + 1];
    for row in &mut counts {
        row[0] = 1;
    }
    for n in 1..=N {
        for k in 1..=K {
            counts[n][k] = (counts[n - 1][k] + counts[n][k - 1] + counts[n - 1][k - 1]).min(CAP);
        }
        for (k, expected) in counts[n].iter().copied().enumerate() {
            let actual = pvq::codebook_size(n, k as u32);
            if expected == CAP {
                assert!(actual.is_err(), "N={n}, K={k}");
            } else {
                assert_eq!(actual.unwrap(), expected as u32, "N={n}, K={k}");
                for index in [0, expected / 2, expected - 1] {
                    // Direct RFC 6716 §4.3.4.2 recurrence and linear
                    // residual-pulse search, independent of the production
                    // combinatorial count and binary search.
                    let mut i = index;
                    let mut pulses = k;
                    let mut vector = vec![0; n];
                    for (j, value) in vector.iter_mut().enumerate() {
                        if pulses == 0 {
                            break;
                        }
                        let dims = n - j;
                        let mut p = (counts[dims - 1][pulses] + counts[dims][pulses]) / 2;
                        let sign = if i < p {
                            1
                        } else {
                            i -= p;
                            -1
                        };
                        let initial = pulses;
                        p -= counts[dims - 1][pulses];
                        while p > i {
                            pulses -= 1;
                            p -= counts[dims - 1][pulses];
                        }
                        *value = sign * (initial - pulses) as i32;
                        i -= p;
                    }
                    assert_eq!(i, 0);
                    assert_eq!(pulses, 0);
                    assert_eq!(
                        pvq::unrank(n, k as u32, index as u32).unwrap(),
                        vector,
                        "N={n}, K={k}, index={index}"
                    );
                }
            }
        }
    }
    assert!(pvq::codebook_size(0, 1).is_err());
    assert!(pvq::codebook_size(N + 1, 1).is_err());
    assert!(pvq::codebook_size(1, u32::MAX).is_err());
    assert_eq!(pvq::unrank(1, i32::MAX as u32, 1).unwrap(), vec![-i32::MAX]);
    assert_eq!(pvq::codebook_size(2, 1_073_741_823).unwrap(), 4_294_967_292);
    assert!(pvq::codebook_size(2, 1_073_741_824).is_err());
    let count = pvq::codebook_size(N, 4).unwrap();
    for index in [0, count / 3, count / 2, count - 1] {
        let decoded = pvq::unrank(N, 4, index).unwrap();
        assert_eq!(decoded.iter().map(|x| x.unsigned_abs()).sum::<u32>(), 4);
    }
}

#[test]
fn pvq_uniform_symbols_share_range_and_raw_stream() {
    let cases = [(2, 1, 3), (5, 6, 37), (176, 4, 1_234_567), (2, 0, 0)];
    let mut encoder = RangeEncoder::new();
    encoder.encode_bit_logp(3, false);
    encoder.encode_icdf(&[2, 0], 2, 1);
    for (n, k, index) in cases {
        let size = pvq::codebook_size(n, k).unwrap();
        if size != 1 {
            encoder.encode_uint(size, index);
        }
    }
    encoder.write_raw_bits(5, 0b10011);
    let expected_range = encoder.range();
    let expected_tell = encoder.tell();
    let data = encoder.finish();
    let mut decoder = RangeDecoder::new(&data);
    assert!(!decoder.decode_bit_logp(3).unwrap());
    assert_eq!(decoder.decode_icdf(&[2, 0], 2).unwrap(), 1);
    for (n, k, index) in cases {
        assert_eq!(
            pvq::decode_pulses(&mut decoder, n, k).unwrap(),
            pvq::unrank(n, k, index).unwrap()
        );
    }
    assert_eq!(decoder.decode_raw_bits(5).unwrap(), 0b10011);
    assert_eq!(decoder.range(), expected_range);
    assert_eq!(decoder.tell(), expected_tell);
}

#[test]
fn pvq_norm_and_codebook_cost_have_exact_boundaries() {
    assert_eq!(pvq::normalize(&[3, -4]).unwrap(), vec![0.6, -0.8]);
    assert!(pvq::normalize(&[0, 0]).is_err());
    assert!(pvq::normalize(&[]).is_err());
    assert!(pvq::uniform_cost(0).is_err());
    for exp in 0..32 {
        let size = 1u32 << exp;
        assert_eq!(pvq::uniform_cost(size).unwrap(), 8 * exp);
        if exp > 0 {
            // Values just above a power of two must never round down.
            assert!(pvq::uniform_cost(size + 1).unwrap() > 8 * exp);
        }
    }
    for (size, cost) in [(3, 13), (5, 19), (7, 23), (12, 29), (u32::MAX, 256)] {
        assert_eq!(pvq::uniform_cost(size).unwrap(), cost);
    }
}

#[test]
fn energy_predictor_and_fine_cells_match_closed_forms() {
    let result = energy::predict_coarse(&[4.0, -2.0, 1.0], &[2, -1, 3], 0.5, 0.25).unwrap();
    assert_eq!(result, vec![4.0, -0.5, 4.25]);
    let intra = energy::predict_coarse(&[99.0, 12.0], &[1, 0], 0.0, energy::INTRA_BETA).unwrap();
    assert_eq!(intra, vec![1.0, 27853.0 / 32768.0]);
    assert!(energy::predict_coarse(&[], &[0], 0.0, 0.0).is_err());
    assert!(energy::predict_coarse(&[0.0], &[0], f64::NAN, 0.0).is_err());
    for bits in 0..=10 {
        for value in 0..1u32 << bits {
            let coarse = energy::fine_delta(bits, value).unwrap();
            for high in [false, true] {
                let refined = energy::fine_delta(bits + 1, 2 * value + u32::from(high)).unwrap();
                assert_eq!(coarse + energy::final_delta(bits, high).unwrap(), refined);
            }
        }
    }
    assert_eq!(energy::fine_delta(0, 0).unwrap(), 0.0);
    assert!(energy::fine_delta(2, 4).is_err());
    assert!(energy::fine_delta(33, 0).is_err());
    assert_eq!(
        energy::denormalize(&[0.6, -0.8], 25.0).unwrap(),
        vec![3.0, -4.0]
    );
    assert!(energy::denormalize(&[1.0], -1.0).is_err());
}

#[test]
fn fine_energy_decoding_preserves_priority_and_channel_order() {
    // 2-bit/1-bit/0-bit/2-bit bands; then four final bits, two for
    // each of the first two eligible priority-zero bands.
    let mut encoder = RangeEncoder::new();
    for (bits, value) in [(2, 0), (2, 3), (1, 1), (1, 0), (2, 1), (2, 2)] {
        encoder.write_raw_bits(bits, value);
    }
    for value in [0, 1, 1, 0] {
        encoder.write_raw_bits(1, value);
    }
    let data = encoder.finish();
    let mut decoder = RangeDecoder::new(&data);
    let mut bands = [
        energy::EnergyBand {
            log_gains: [0.0; 2],
            fine_bits: 2,
            low_priority: true,
        },
        energy::EnergyBand {
            log_gains: [0.0; 2],
            fine_bits: 1,
            low_priority: false,
        },
        energy::EnergyBand {
            log_gains: [0.0; 2],
            fine_bits: 0,
            low_priority: false,
        },
        energy::EnergyBand {
            log_gains: [0.0; 2],
            fine_bits: 2,
            low_priority: false,
        },
    ];
    let initial = bands;
    let before = decoder.tell();
    assert!(energy::decode_fine(&mut decoder, &mut bands, 2, 9).is_err());
    assert_eq!(bands, initial);
    assert_eq!(decoder.tell(), before);
    assert_eq!(
        energy::decode_fine(&mut decoder, &mut bands, 2, 10).unwrap(),
        10
    );
    assert_eq!(
        bands.map(|b| b.log_gains),
        [[-0.375, 0.375], [0.25, -0.25], [0.0, 0.0], [-0.125, 0.125]]
    );
    assert_eq!(
        energy::decode_final(&mut decoder, &mut bands, 2, 5, 2).unwrap(),
        4
    );
    assert_eq!(
        bands.map(|b| b.log_gains),
        [
            [-0.375, 0.375],
            [0.125, -0.125],
            [0.25, -0.25],
            [-0.125, 0.125]
        ]
    );
    assert_eq!(bands.map(|b| b.fine_bits), [2, 2, 1, 2]);
    assert_eq!(decoder.tell(), before + 14);

    // Priority zero comes before an earlier priority-one band.
    let mut decoder = RangeDecoder::new(&[0, 0, 0, 0b10]);
    let mut bands = [
        energy::EnergyBand {
            log_gains: [0.0; 2],
            fine_bits: 0,
            low_priority: true,
        },
        energy::EnergyBand {
            log_gains: [0.0; 2],
            fine_bits: 0,
            low_priority: false,
        },
    ];
    assert_eq!(
        energy::decode_final(&mut decoder, &mut bands, 1, 2, 8).unwrap(),
        2
    );
    assert_eq!(bands[0].log_gains, [0.25, 0.0]);
    assert_eq!(bands[1].log_gains, [-0.25, 0.0]);
}

#[test]
fn allocation_arithmetic_and_reservation_boundaries() {
    use CeltFrameSize::{Samples120, Samples480, Samples960};
    assert_eq!(allocation::static_band(Samples480, 8, 2, 200).unwrap(), 800);
    assert_eq!(allocation::interpolate(12, 35, 32).unwrap(), 23);
    assert_eq!(allocation::interpolate(12, 35, 64).unwrap(), 35);
    assert!(allocation::interpolate(35, 12, 1).is_err());
    assert_eq!(allocation::shape_threshold(Samples120, 0, 2).unwrap(), 16);
    assert_eq!(allocation::shape_threshold(Samples960, 20, 2).unwrap(), 264);
    for (width, expected) in [(1, 8), (5, 40), (6, 48), (48, 48), (176, 176)] {
        assert_eq!(allocation::boost_quantum(width).unwrap(), expected);
    }
    assert_eq!(
        allocation::trim_offset(Samples120, 0, 21, 1, 4).unwrap(),
        -11
    );
    assert_eq!(
        allocation::trim_offset(Samples480, 8, 21, 2, 10).unwrap(),
        72
    );
    assert_eq!(
        allocation::reserve_flags(Samples480, 2, 63, true, Some(4)).unwrap(),
        allocation::Reservations {
            anti_collapse: 8,
            skip: 8,
            intensity: 16,
            dual_stereo: 8,
            remaining: 24
        }
    );
    assert_eq!(
        allocation::reserve_flags(Samples120, 1, 55, false, None).unwrap(),
        allocation::Reservations {
            anti_collapse: 0,
            skip: 0,
            intensity: 0,
            dual_stereo: 0,
            remaining: 8
        }
    );
    assert_eq!(
        allocation::reserve_flags(Samples480, 1, 1000, true, Some(22))
            .unwrap()
            .remaining,
        0
    );
    assert_eq!(
        allocation::choose_pulses(2, &[0, 1, 2, 3], 20, 30).unwrap(),
        1
    );
    assert_eq!(
        allocation::choose_pulses(2, &[0, 1, 2, 3], 24, 20).unwrap(),
        1
    );
    assert_eq!(
        allocation::choose_pulses(2, &[0, 1, 2, 3], 24, 24).unwrap(),
        2
    );
    assert!(allocation::choose_pulses(2, &[1, 0], 24, 24).is_err());
}

#[test]
fn low_overlap_windows_are_symmetric_and_power_complementary() {
    for frame in FRAMES {
        let n = frame.samples();
        let pad = (n - mdct::OVERLAP) / 2;
        let window = mdct::low_overlap_window(frame);
        assert_eq!(window.len(), 2 * n);
        assert!(window[..pad].iter().all(|&x| x == 0.0));
        assert!(
            window[pad + mdct::OVERLAP..n + pad]
                .iter()
                .all(|&x| x == 1.0)
        );
        for i in 0..n {
            assert_eq!(window[i], window[2 * n - 1 - i]);
            assert!((window[i].powi(2) + window[i + n].powi(2) - 1.0).abs() < 8e-16);
        }
    }
    assert_eq!(mdct::overlap_window(120), None);
}

#[test]
fn imdct_single_coefficient_matches_analytic_waveform() {
    for frame in FRAMES {
        let n = frame.samples();
        let mut coefficients = vec![0.0; n];
        coefficients[0] = 4.0;
        let output = mdct::inverse(frame, &coefficients, 0.5).unwrap();
        for (i, sample) in output.iter().enumerate() {
            let phase = PI / 4.0 + PI * (i as f64 + 0.5) / (2.0 * n as f64);
            assert!((sample - 2.0 * phase.cos()).abs() < 2e-15);
        }
    }
}

#[test]
fn mixed_radix_imdct_matches_direct_cosine_sum() {
    for frame in FRAMES {
        let n = frame.samples();
        let mut state = 0x31ae_725du32;
        let coefficients: Vec<_> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                f64::from(state as i32) / f64::from(i32::MAX)
            })
            .collect();
        for scale in [0.5, 2.0 / n as f64] {
            let expected = mdct::inverse(frame, &coefficients, scale).unwrap();
            let actual = mdct::inverse_fast(frame, &coefficients, scale).unwrap();
            assert_eq!(actual.len(), 2 * n);
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 2e-10, "{frame:?}: {a} != {b}");
            }
        }
        assert!(mdct::inverse_fast(frame, &coefficients[..n - 1], 1.0).is_err());
    }
}

#[test]
fn transient_synthesis_matches_independent_short_transforms() {
    let mut direct = mdct::LowOverlap::default();
    let mut fast = mdct::LowOverlap::default();
    for frame in [
        CeltFrameSize::Samples960,
        CeltFrameSize::Samples240,
        CeltFrameSize::Samples480,
    ] {
        let blocks = frame.samples() / 120;
        let coefficients: Vec<_> = (0..frame.samples())
            .map(|i| (i as f64 * 0.27).cos())
            .collect();
        let actual = fast.synthesize(frame, &coefficients, true, 0.5).unwrap();
        let mut expected = Vec::new();
        for block in 0..blocks {
            let short: Vec<_> = (0..120).map(|k| coefficients[k * blocks + block]).collect();
            let time = mdct::inverse(CeltFrameSize::Samples120, &short, 0.5).unwrap();
            expected.extend(direct.add(CeltFrameSize::Samples120, &time).unwrap());
        }
        assert_eq!(actual.len(), frame.samples());
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 2e-10)
        );
    }
    let mut control = fast.clone();
    let mut invalid = vec![0.0; 240];
    invalid[1] = f64::NAN;
    assert!(
        fast.synthesize(CeltFrameSize::Samples240, &invalid, true, 0.5)
            .is_err()
    );
    assert_eq!(
        fast.synthesize(CeltFrameSize::Samples120, &[0.0; 120], false, 0.5)
            .unwrap(),
        control
            .synthesize(CeltFrameSize::Samples120, &[0.0; 120], false, 0.5)
            .unwrap()
    );
}

// Independent unscaled analysis transform and a continuous test signal.
// The TDAC identity must reconstruct the signal after the initial overlap.
fn signal(t: i64) -> f64 {
    let t = t as f64;
    0.4 * (0.039 * t).sin() + 0.2 * (0.217 * t).cos() + 0.1 * (0.71 * t).sin()
}

fn analysis(frame: CeltFrameSize, offset: i64) -> Vec<f64> {
    let n = frame.samples();
    let pad = (n - 120) / 2;
    let input: Vec<_> = (0..2 * n)
        .map(|i| {
            let edge = i.min(2 * n - 1 - i);
            let weight = if edge < pad {
                0.0
            } else if edge >= pad + 120 {
                1.0
            } else {
                // Derive the window from sin^2(t) = (1-cos(2t))/2,
                // independently of the implementation.
                let t = PI * (edge - pad) as f64 / 120.0 + PI / 240.0;
                (PI / 4.0 * (1.0 - t.cos())).sin()
            };
            signal(offset + i as i64 - pad as i64) * weight
        })
        .collect();
    (0..n)
        .map(|k| {
            input
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    let angle = PI * (2 * i + 1 + n) as f64 * (2 * k + 1) as f64 / (4 * n) as f64;
                    x * angle.cos()
                })
                .sum()
        })
        .collect()
}

#[test]
fn windowed_imdct_reconstructs_across_all_transform_sizes() {
    let mut overlap = mdct::LowOverlap::default();
    let mut offset = 0i64;
    for frame in [
        CeltFrameSize::Samples120,
        CeltFrameSize::Samples960,
        CeltFrameSize::Samples240,
        CeltFrameSize::Samples480,
        CeltFrameSize::Samples120,
        CeltFrameSize::Samples480,
    ] {
        let n = frame.samples();
        let spectrum = analysis(frame, offset);
        let time = mdct::inverse(frame, &spectrum, 2.0 / n as f64).unwrap();
        let output = overlap.add(frame, &time).unwrap();
        assert_eq!(output.len(), n);
        for (i, &sample) in output.iter().enumerate() {
            if offset + i as i64 >= 120 {
                let expected = signal(offset + i as i64);
                assert!(
                    (sample - expected).abs() < 4e-12,
                    "frame {frame:?}, sample {i}, got {sample}, expected {expected}"
                );
            }
        }
        offset += n as i64;
    }
}

#[test]
fn synthesis_state_is_preserved_after_invalid_input() {
    let mut deemphasis = mdct::Deemphasis::default();
    let alpha = 27853.0 / 32768.0;
    assert_eq!(deemphasis.process(&[1.0, 0.0]).unwrap(), vec![1.0, alpha]);
    assert!(deemphasis.process(&[4.0, f64::NAN]).is_err());
    assert_eq!(deemphasis.process(&[0.0]).unwrap(), vec![alpha * alpha]);
    deemphasis.reset();
    assert_eq!(deemphasis.process(&[0.0]).unwrap(), vec![0.0]);

    let frame = CeltFrameSize::Samples120;
    let mut overlap = mdct::LowOverlap::default();
    overlap.add(frame, &[1.0; 240]).unwrap();
    let mut reference = overlap.clone();
    assert!(overlap.add(frame, &[f64::NAN; 240]).is_err());
    assert!(overlap.add(frame, &[0.0; 239]).is_err());
    assert_eq!(
        overlap.add(frame, &[0.0; 240]).unwrap(),
        reference.add(frame, &[0.0; 240]).unwrap()
    );
}
