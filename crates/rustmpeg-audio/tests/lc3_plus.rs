// SPDX-License-Identifier: Apache-2.0
//! ETSI TS 103 634 V1.6.1 HR and short-frame spectral-stage checks.

use rustmpeg_audio::lc3::plus::{
    HR_RESIDUAL_PASSES, MAX_HR_COEFFICIENTS, ShortDuration, decode_hr_residuals,
    encode_hr_residuals, hr_noise_seed, hr_residual_budget, quantize_hr, short_geometry,
    short_tns_analysis, short_tns_bands, short_tns_reflection, short_tns_synthesis,
};

#[test]
fn hr_quantizer_rounds_ties_away_from_zero() {
    let source = [
        -8_388_607.0,
        -2.5,
        -1.5,
        -0.5,
        -0.499,
        0.0,
        0.499,
        0.5,
        1.5,
        2.5,
        8_388_607.0,
    ];
    assert_eq!(
        quantize_hr(&source).unwrap(),
        [-8_388_607, -3, -2, -1, 0, 0, 0, 1, 2, 3, 8_388_607]
    );
    for value in [
        f64::NAN,
        f64::INFINITY,
        -f64::INFINITY,
        8_388_607.5,
        -8_388_607.5,
    ] {
        assert!(quantize_hr(&[value]).is_err());
    }
    assert!(quantize_hr(&[]).is_err());
    assert!(quantize_hr(&[0.0; MAX_HR_COEFFICIENTS + 1]).is_err());
}

#[test]
fn hr_residual_order_and_partial_pass_are_exact() {
    let quantized = [2, 0, -3, 1];
    let input = [2.4, 0.4, -3.4, 1.0];
    let bits = encode_hr_residuals(&input, &quantized, 7).unwrap();
    assert_eq!(bits, [true, false, true, true, false, false, true]);
    let (decoded, used) = decode_hr_residuals(&quantized, &bits).unwrap();
    assert_eq!(used, 7);
    assert_eq!(decoded, [2.4375, 0.0, -3.375, 1.125]);
    assert_eq!(
        decode_hr_residuals(&quantized, &[]).unwrap(),
        (vec![2.0, 0.0, -3.0, 1.0], 0)
    );
}

#[test]
fn hr_twenty_passes_preserve_fractional_precision_at_large_magnitudes() {
    let q = [8_388_607, -8_388_607, 0, 1, -1];
    let all_upper = vec![true; 100];
    let (actual, used) = decode_hr_residuals(&q, &all_upper).unwrap();
    let offset = 0.5 - 2f64.powi(-21);
    assert_eq!(used, 4 * HR_RESIDUAL_PASSES);
    assert_eq!(
        actual,
        [
            8_388_607.0 + offset,
            -8_388_607.0 + offset,
            0.0,
            1.0 + offset,
            -1.0 + offset
        ]
    );
    let all_lower = vec![false; 100];
    let (actual, used) = decode_hr_residuals(&q, &all_lower).unwrap();
    assert_eq!(used, 80);
    assert_eq!(
        actual,
        [
            8_388_607.0 - offset,
            -8_388_607.0 - offset,
            0.0,
            1.0 - offset,
            -1.0 - offset
        ]
    );
}

#[test]
fn hr_residuals_match_independent_binary_interval_centers() {
    // An independently computed dyadic-cell oracle: the input lies in the
    // unit-width quantizer cell centered at q. After p bits the selected
    // cell is floor((input - q + 0.5) * 2^p), clipped at the right edge.
    let mut input = Vec::new();
    for i in 0..MAX_HR_COEFFICIENTS {
        let base = (i as i32 - 480) * 16_000;
        let frac = ((i * 337 % 1024) as f64 + 0.25) / 1024.0 - 0.5;
        input.push(f64::from(base) + frac);
    }
    let q = quantize_hr(&input).unwrap();
    let active = q.iter().filter(|&&x| x != 0).count();
    for passes in [1, 2, 3, 10, 20] {
        let bits = encode_hr_residuals(&input, &q, active * passes).unwrap();
        let (actual, used) = decode_hr_residuals(&q, &bits).unwrap();
        assert_eq!(used, active * passes);
        let cells = (1u32 << passes) as f64;
        for ((&value, &integer), &decoded) in input.iter().zip(&q).zip(&actual) {
            if integer == 0 {
                assert_eq!(decoded, 0.0);
                continue;
            }
            let center = f64::from(integer);
            let cell = ((value - center + 0.5) * cells)
                .floor()
                .clamp(0.0, cells - 1.0);
            let expected = center - 0.5 + (cell + 0.5) / cells;
            assert_eq!(decoded, expected);
            assert!((decoded - value).abs() <= 0.5 / cells);
        }
    }
}

#[test]
fn hr_noise_seed_uses_masked_magnitudes_and_modulo() {
    assert_eq!(
        hr_noise_seed(&[0, -32_769, 65_535, -65_536]).unwrap(),
        65_535
    );
    let full = vec![8_388_607; MAX_HR_COEFFICIENTS];
    let expected = (32_767u64 * 959 * 960 / 2) % 65_536;
    assert_eq!(hr_noise_seed(&full).unwrap(), expected as u16);
    assert_eq!(hr_noise_seed(&[0; 960]).unwrap(), 0);
}

#[test]
fn hr_residual_budgets_and_invalid_inputs_are_bounded() {
    assert_eq!(hr_residual_budget(100, 100), 14);
    assert_eq!(hr_residual_budget(100, 114), 0);
    assert_eq!(hr_residual_budget(0, u32::MAX), 0);
    assert_eq!(
        hr_residual_budget(u32::MAX, 0),
        MAX_HR_COEFFICIENTS * HR_RESIDUAL_PASSES
    );
    assert_eq!(
        encode_hr_residuals(&[0.3, -0.3], &[0, 0], usize::MAX).unwrap(),
        []
    );
    assert_eq!(
        decode_hr_residuals(&[0, 0], &[true; 100]).unwrap(),
        (vec![0.0, 0.0], 0)
    );
    assert!(encode_hr_residuals(&[1.0], &[1, 2], 10).is_err());
    assert!(encode_hr_residuals(&[f64::NAN], &[1], 10).is_err());
    for q in [i32::MIN, i32::MAX, 8_388_608, -8_388_608] {
        assert!(decode_hr_residuals(&[q], &[true]).is_err());
        assert!(hr_noise_seed(&[q]).is_err());
    }
}

#[test]
fn short_frame_geometry_matches_etsi_clock_and_delay() {
    use ShortDuration::*;
    for (rate, short, coded) in [
        (8000, 20, 20),
        (16000, 40, 40),
        (24000, 60, 60),
        (32000, 80, 80),
        (44100, 120, 100),
        (48000, 120, 100),
    ] {
        let a = short_geometry(Ms2_5, rate).unwrap();
        assert_eq!(
            (a.samples, a.encoded_bins, a.window_zeros, a.overlap_samples),
            (short, coded, 0, short)
        );
        let b = short_geometry(Ms5, rate).unwrap();
        assert_eq!(
            (b.samples, b.encoded_bins, b.window_zeros, b.overlap_samples),
            (short * 2, coded * 2, short / 2, short * 3 / 2)
        );
        // §5.2.4: MDCT delay is NF-2Z, not the history length.
        assert_eq!(a.samples - 2 * a.window_zeros, short);
        assert_eq!(b.samples - 2 * b.window_zeros, short);
    }
    for rate in [0, 12000, 96000, u32::MAX] {
        assert!(short_geometry(Ms2_5, rate).is_err());
    }
}

#[test]
fn short_tns_intervals_and_reflection_values_are_exact() {
    use ShortDuration::*;
    let expected_2m5 = [
        vec![(3, 10, 20)],
        vec![(3, 20, 40)],
        vec![(3, 30, 60)],
        vec![(3, 40, 80)],
        vec![(3, 51, 100)],
    ];
    let expected_5m = [
        vec![(6, 23, 40)],
        vec![(6, 43, 80)],
        vec![(6, 63, 120)],
        vec![(6, 43, 80), (80, 120, 160)],
        vec![(6, 53, 100), (100, 150, 200)],
    ];
    for (duration, expected) in [(Ms2_5, expected_2m5), (Ms5, expected_5m)] {
        for (bw, intervals) in expected.iter().enumerate() {
            let bands = short_tns_bands(duration, bw as u8).unwrap();
            let actual: Vec<_> = bands.iter().map(|b| (b.start, b.midpoint, b.end)).collect();
            assert_eq!(&actual, intervals);
        }
    }
    // Independent evaluation of the 17 entries of Eq. (116).
    let expected = [
        -32628, -31517, -29333, -26149, -22076, -17250, -11837, -6021, 0, 6021, 11837, 17250,
        22076, 26149, 29333, 31517, 32628,
    ];
    for (i, value) in expected.into_iter().enumerate() {
        assert_eq!(short_tns_reflection(i as u8).unwrap(), value);
    }
    assert!(short_tns_reflection(17).is_err());
    assert!(short_tns_bands(Ms5, 5).is_err());
}

#[test]
fn short_tns_matches_direct_lpc_convolution() {
    use ShortDuration::*;
    for duration in [Ms2_5, Ms5] {
        for bandwidth in 0..=2 {
            let bands = short_tns_bands(duration, bandwidth).unwrap();
            let band = bands[0];
            let n = short_geometry(duration, 48000).unwrap().encoded_bins;
            let original: Vec<f64> = (0..n)
                .map(|i| (i as f64 * 0.63).sin() + (i as f64 * 0.13).cos())
                .collect();
            let indices = [10, 6, 9, 7, 9, 8, 7, 9];
            for order in 1..=8 {
                // Convert reflection coefficients to the polynomial of the
                // corresponding direct-form prediction filter. This oracle
                // does not use the production lattice recurrence.
                let mut polynomial = vec![1.0];
                for &index in &indices[..order] {
                    let reflection = f64::from(short_tns_reflection(index).unwrap()) / 32768.0;
                    let mut next = vec![1.0; polynomial.len() + 1];
                    let m = polynomial.len();
                    for i in 1..m {
                        next[i] = polynomial[i] + reflection * polynomial[m - i];
                    }
                    next[m] = reflection;
                    polynomial = next;
                }
                let mut expected = original.clone();
                for (i, value) in expected
                    .iter_mut()
                    .enumerate()
                    .take(band.end)
                    .skip(band.start)
                {
                    *value = polynomial
                        .iter()
                        .take(i - band.start + 1)
                        .enumerate()
                        .map(|(j, a)| a * original[i - j])
                        .sum();
                }
                let encoded =
                    short_tns_analysis(duration, 48000, bandwidth, &[&indices[..order]], &original)
                        .unwrap();
                let decoded =
                    short_tns_synthesis(duration, 48000, bandwidth, &[&indices[..order]], &encoded)
                        .unwrap();
                for ((&a, &b), (&c, &d)) in encoded
                    .iter()
                    .zip(&expected)
                    .zip(decoded.iter().zip(&original))
                {
                    assert!((a - b).abs() < 2e-13, "analysis {a} != {b}");
                    assert!((c - d).abs() < 2e-12, "synthesis {c} != {d}");
                }
            }
        }
    }
}

#[test]
fn short_tns_carries_state_across_filter_boundary() {
    // For order one, the forward filter is x[n]+r*x[n-1].
    // In particular the first bin of the second filter sees the final
    // original bin of the first filter, not zero.
    let mut input = vec![0.0; 200];
    input[99] = 2.0;
    input[100] = 1.0;
    let b = f64::from(short_tns_reflection(6).unwrap()) / 32768.0;
    let encoded = short_tns_analysis(ShortDuration::Ms5, 48000, 4, &[&[10], &[6]], &input).unwrap();
    assert_eq!(encoded[99], 2.0);
    assert_eq!(encoded[100], 1.0 + 2.0 * b);
    assert_eq!(encoded[101], b);
    assert_eq!(encoded[98], 0.0);
    let decoded =
        short_tns_synthesis(ShortDuration::Ms5, 48000, 4, &[&[10], &[6]], &encoded).unwrap();
    assert_eq!(decoded, input);
}

#[test]
fn short_tns_all_geometries_and_filter_orders_round_trip() {
    use ShortDuration::*;
    let mut cases = 0;
    for duration in [Ms2_5, Ms5] {
        for (rate, max_bw) in [
            (8000, 0),
            (16000, 1),
            (24000, 2),
            (32000, 3),
            (44100, 4),
            (48000, 4),
        ] {
            let geometry = short_geometry(duration, rate).unwrap();
            let original: Vec<f64> = (0..geometry.encoded_bins)
                .map(|i| ((i * 37 % 101) as f64 - 50.0) / 50.0)
                .collect();
            for bw in 0..=max_bw {
                let bands = short_tns_bands(duration, bw).unwrap();
                let indices = [10, 7, 9, 6, 10, 8, 9, 7];
                for first in 0..=8 {
                    for second in 0..=if bands.len() == 2 { 8 } else { 0 } {
                        let filters: Vec<&[u8]> = if bands.len() == 2 {
                            vec![&indices[..first], &indices[..second]]
                        } else {
                            vec![&indices[..first]]
                        };
                        let encoded =
                            short_tns_analysis(duration, rate, bw, &filters, &original).unwrap();
                        let decoded =
                            short_tns_synthesis(duration, rate, bw, &filters, &encoded).unwrap();
                        for (&a, &b) in decoded.iter().zip(&original) {
                            assert!(
                                (a - b).abs() < 2e-12,
                                "{duration:?} {rate} {bw} {first}/{second}: {a} != {b}"
                            );
                        }
                        assert_eq!(&encoded[..bands[0].start], &original[..bands[0].start]);
                        let end = bands.last().unwrap().end;
                        assert_eq!(&encoded[end..], &original[end..]);
                        cases += 1;
                    }
                }
            }
        }
    }
    assert_eq!(cases, 720);
}

#[test]
fn short_tns_rejects_invalid_geometry_and_coefficients() {
    use ShortDuration::*;
    let input = [1.0; 100];
    assert!(short_tns_analysis(Ms2_5, 48000, 4, &[&[17]], &input).is_err());
    assert!(short_tns_analysis(Ms2_5, 48000, 4, &[&[8; 9]], &input).is_err());
    assert!(short_tns_synthesis(Ms2_5, 48000, 4, &[], &input).is_err());
    assert!(short_tns_synthesis(Ms2_5, 8000, 4, &[&[]], &[0.0; 20]).is_err());
    assert!(short_tns_synthesis(Ms2_5, 48000, 4, &[&[]], &input[..99]).is_err());
    assert!(short_tns_synthesis(Ms2_5, 48000, 4, &[&[8]], &[f64::NAN; 100]).is_err());
}

#[test]
fn lc3plus_normal_and_hr_roundtrip_snr_and_plc() {
    use rustmpeg_audio::{
        Lc3Config, Lc3Decoder, Lc3Encoder, Lc3FrameDuration, Lc3PlusConfig, Lc3PlusDecoder,
        Lc3PlusDuration, Lc3PlusEncoder, Lc3PlusMode, PcmFrame,
    };
    use std::f64::consts::PI;

    let cases = [
        (
            Lc3PlusMode::Normal,
            16_000,
            Lc3PlusDuration::Ms2_5,
            1,
            16,
            40,
        ),
        (
            Lc3PlusMode::Normal,
            48_000,
            Lc3PlusDuration::Ms2_5,
            2,
            16,
            80,
        ),
        (
            Lc3PlusMode::Normal,
            48_000,
            Lc3PlusDuration::Ms5,
            2,
            24,
            120,
        ),
        (
            Lc3PlusMode::HighResolution,
            48_000,
            Lc3PlusDuration::Ms5,
            2,
            24,
            200,
        ),
        (
            Lc3PlusMode::HighResolution,
            96_000,
            Lc3PlusDuration::Ms2_5,
            1,
            24,
            240,
        ),
        (
            Lc3PlusMode::HighResolution,
            96_000,
            Lc3PlusDuration::Ms10,
            2,
            32,
            480,
        ),
    ];

    for (mode, rate, duration, channels, bit_depth, nbytes) in cases {
        let cfg = Lc3PlusConfig {
            mode,
            sample_rate: rate,
            duration,
            channels,
            bit_depth,
        };
        let mut enc = Lc3PlusEncoder::new(cfg).unwrap();
        let mut dec = Lc3PlusDecoder::new(cfg).unwrap();
        let ns = cfg.frame_samples();
        let scale = f64::from(1u32 << (bit_depth - 1)) * 0.4;

        let mut orig_ch0 = Vec::new();
        let mut dec_ch0 = Vec::new();
        for f in 0..8usize {
            let mut planes = Vec::with_capacity(usize::from(channels));
            for ch in 0..usize::from(channels) {
                let freq = 440.0 + 220.0 * ch as f64;
                let mut plane = Vec::with_capacity(ns);
                for i in 0..ns {
                    let t = (f * ns + i) as f64 / f64::from(rate);
                    plane.push((scale * (2.0 * PI * freq * t).sin()).round() as i32);
                }
                if ch == 0 {
                    orig_ch0.extend_from_slice(&plane);
                }
                planes.push(plane);
            }
            let frame = PcmFrame {
                sample_rate: rate,
                channels,
                bits_per_sample: bit_depth,
                frame_number: f as u64,
                sample_number: (f * ns) as u64,
                planes,
            };
            let payload = enc.encode_frame(&frame, nbytes).unwrap();
            assert_eq!(payload.len(), nbytes * usize::from(channels));
            let out = dec.decode_frame(&payload).unwrap();
            assert_eq!(out.block_size(), ns);
            assert_eq!(out.channels, channels);
            dec_ch0.extend_from_slice(&out.planes[0]);
        }

        // Measure SNR compensating for the MDCT overlap delay.
        let (_, _, overlap) = cfg.validate().unwrap();
        let start = 2 * ns;
        let len = orig_ch0.len() - start - overlap;
        let sig_p: f64 = orig_ch0[start..start + len]
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum();
        let err_p: f64 = orig_ch0[start..start + len]
            .iter()
            .zip(&dec_ch0[start + overlap..start + overlap + len])
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        let snr = 10.0 * (sig_p / (err_p + 1e-9)).log10();
        assert!(
            snr > 25.0,
            "{mode:?} {rate}Hz {duration:?} {bit_depth}b SNR too low: {snr:.1} dB"
        );

        // Verify PLC produces valid non-panicking attenuated frames.
        let concealed = dec.conceal_frame().unwrap();
        assert_eq!(concealed.block_size(), ns);
        assert_eq!(concealed.channels, channels);
    }

    // Verify LC3 32-bit PCM & 6-channel (5.1) support.
    let lc3_cfg = Lc3Config {
        sample_rate: 48_000,
        frame_duration: Lc3FrameDuration::Ms10,
        channels: 6,
        bit_depth: 32,
    };
    let mut lc3_enc = Lc3Encoder::new(lc3_cfg).unwrap();
    let mut lc3_dec = Lc3Decoder::new(lc3_cfg).unwrap();
    let ns = lc3_cfg.frame_samples();
    let planes: Vec<Vec<i32>> = (0..6)
        .map(|ch| {
            (0..ns)
                .map(|i| {
                    (500_000_000.0
                        * (2.0 * PI * (300.0 + 100.0 * ch as f64) * i as f64 / 48_000.0).sin())
                        as i32
                })
                .collect()
        })
        .collect();
    let frame = PcmFrame {
        sample_rate: 48_000,
        channels: 6,
        bits_per_sample: 32,
        frame_number: 0,
        sample_number: 0,
        planes,
    };
    let payload = lc3_enc.encode_frame(&frame, 80).unwrap();
    assert_eq!(payload.len(), 6 * 80);
    let out = lc3_dec.decode_frame(&payload).unwrap();
    assert_eq!(out.channels, 6);
    assert_eq!(out.bits_per_sample, 32);
    assert_eq!(out.block_size(), ns);
}
