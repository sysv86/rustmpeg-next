// SPDX-License-Identifier: Apache-2.0
//! CELT entropy primitives and bounded packet-level evidence.
//!
//! The optional oracle tests do not establish full CELT conformance:
//! shape/partition decoding is not implemented by these primitives.

use rustmpeg_audio::opus::{
    RangeDecoder, RangeEncoder,
    celt::{BAND_COUNT, CeltFrameSize, allocation, energy, header},
};
use rustmpeg_audio::{OpusBandwidth, OpusMode, OpusPacket};

#[test]
fn laplace_intervals_and_range_match() {
    // Hand-calculated symmetric Q15 distribution: zero mass 8192;
    // geometric Q14 decay 8192; 32 terminal unit frequencies.
    // The first pair has mass 6137, the second pair 3069.
    let symbols = [
        (0, 0, 8192),
        (-1, 8192, 14329),
        (1, 14329, 20466),
        (-2, 20466, 23535),
        (2, 23535, 26604),
    ];
    let mut encoder = RangeEncoder::new(32).unwrap();
    for (_, lo, hi) in symbols {
        encoder.encode_interval(lo, hi, 32768).unwrap();
    }
    let expected = encoder.range();
    let payload = encoder.finish().unwrap();
    let mut decoder = RangeDecoder::new(&payload);
    for (symbol, _, _) in symbols {
        assert_eq!(
            energy::decode_laplace(&mut decoder, 8192, 8192).unwrap(),
            symbol
        );
    }
    assert_eq!(decoder.range(), expected);
    assert!(energy::decode_laplace(&mut decoder, 0, 8192).is_err());
    assert!(energy::decode_laplace(&mut decoder, 8192, 16384).is_err());
}

#[test]
fn header_and_tf_symbols_match_independently_encoded_intervals() {
    let mut enc = RangeEncoder::new(32).unwrap();
    enc.encode_bit_logp(false, 15).unwrap();
    enc.encode_bit_logp(true, 1).unwrap();
    enc.encode_uint(2, 6).unwrap();
    enc.encode_raw_bits(11, 6).unwrap();
    enc.encode_raw_bits(4, 3).unwrap();
    enc.encode_interval(3, 4, 4).unwrap(); // tapset 2
    enc.encode_bit_logp(true, 3).unwrap();
    enc.encode_bit_logp(true, 3).unwrap();
    enc.encode_bit_logp(false, 2).unwrap();
    enc.encode_bit_logp(true, 4).unwrap();
    enc.encode_bit_logp(false, 4).unwrap();
    enc.encode_bit_logp(true, 1).unwrap(); // TF selection affects resolution.
    enc.encode_interval(9, 30, 32).unwrap(); // spread 2
    let range = enc.range();
    let data = enc.finish().unwrap();
    let mut dec = RangeDecoder::new(&data);
    let flags = header::decode_header(&mut dec, CeltFrameSize::Samples480, data.len(), 0).unwrap();
    assert_eq!(
        flags,
        header::CeltHeader {
            silence: false,
            transient: true,
            intra: true,
            postfilter: Some(header::PostFilter {
                period: 74,
                gain: 15.0 / 32.0,
                tapset: 2
            }),
        }
    );
    let tf =
        header::decode_tf_and_spread(&mut dec, CeltFrameSize::Samples480, data.len(), 0, 3, true)
            .unwrap();
    assert_eq!(&tf.changes[..3], &[1, -1, -1]);
    assert_eq!(tf.spread, 2);
    assert_eq!(dec.range(), range);
}

#[test]
fn mode_caps_and_boost_trim_syntax() {
    let mode = allocation::AllocationMode {
        frame: CeltFrameSize::Samples120,
        channels: 1,
        bands: 0..3,
    };
    assert_eq!(
        &allocation::mode_caps(&mode).unwrap()[..4],
        &[72, 72, 72, 0]
    );
    let mut enc = RangeEncoder::new(16).unwrap();
    enc.encode_bit_logp(true, 6).unwrap();
    enc.encode_bit_logp(true, 1).unwrap();
    enc.encode_bit_logp(false, 1).unwrap();
    enc.encode_bit_logp(false, 5).unwrap();
    enc.encode_bit_logp(true, 5).unwrap();
    enc.encode_bit_logp(false, 1).unwrap();
    enc.encode_interval(87, 109, 128).unwrap(); // trim 6
    let range = enc.range();
    let bytes = enc.finish().unwrap();
    let mut decoder = RangeDecoder::new(&bytes);
    let controls = allocation::decode_controls(&mut decoder, &mode, bytes.len()).unwrap();
    assert_eq!(&controls.boosts[..4], &[16, 0, 8, 0]);
    assert_eq!(controls.trim, 6);
    assert_eq!(decoder.range(), range);
    for budget in 0..512 {
        let result = allocation::search_static(&mode, &controls, budget).unwrap();
        assert_eq!(result.bits.iter().sum::<u32>() + result.remaining, budget);
        assert!(
            result
                .bits
                .iter()
                .zip(allocation::mode_caps(&mode).unwrap())
                .all(|(&b, c)| b <= c)
        );
    }
}

#[test]
fn caller_resolved_allocation_rejects_inconsistent_budgets() {
    let mode = allocation::AllocationMode {
        frame: CeltFrameSize::Samples480,
        channels: 2,
        bands: 0..3,
    };
    let mut resolved = allocation::ResolvedAllocation {
        band_bits: [0; BAND_COUNT],
        fine_bits: [0; BAND_COUNT],
        low_priority: [false; BAND_COUNT],
        coded_end: 2,
        intensity: 2,
        dual_stereo: false,
        anti_collapse_reserved: true,
    };
    resolved.band_bits[..3].copy_from_slice(&[48, 64, 16]);
    resolved.fine_bits[..3].copy_from_slice(&[1, 2, 1]);
    let result = allocation::partition_resolved(&mode, &resolved, 140).unwrap();
    assert_eq!(result.bands[0].shape_bits, 32);
    assert_eq!(result.bands[1].shape_bits, 32);
    assert_eq!(result.bands[2].shape_bits, 0);
    assert_eq!(result.balance, 12);
    resolved.band_bits[2] += 1;
    assert!(allocation::partition_resolved(&mode, &resolved, 140).is_err());
    assert_eq!(energy::linear_amplitude(0, 1000.0).unwrap(), 4294967296.0);
}

#[test]
fn shape_balance_uses_actual_entropy_cost_without_double_counting() {
    let mut balance = allocation::ShapeBalance::default();
    assert_eq!(balance.target(40, 4, 100).unwrap(), 40);
    balance.account(40, 19).unwrap();
    assert_eq!(balance.remaining(), 21);
    assert_eq!(balance.target(40, 3, 100).unwrap(), 47);
    assert_eq!(balance.target(40, 2, 100).unwrap(), 50);
    assert_eq!(balance.target(40, 1, 100).unwrap(), 61);
    balance.account(40, 47).unwrap();
    assert_eq!(balance.remaining(), 14);
    balance.account(40, 61).unwrap();
    assert_eq!(balance.remaining(), -7);
    assert_eq!(balance.target(40, 3, 100).unwrap(), 38);
    assert_eq!(balance.target(40, 2, 100).unwrap(), 37);
    assert_eq!(balance.target(40, 1, 100).unwrap(), 33);
    assert_eq!(balance.target(40, 1, 9).unwrap(), 9);
    assert_eq!(balance.target(3, 1, 100).unwrap(), 0);
    assert!(balance.target(40, 0, 100).is_err());
    assert!(balance.account(u32::MAX, 0).is_err());
    assert_eq!(balance.remaining(), -7);
}

fn config(packet: &OpusPacket<'_>) -> (CeltFrameSize, usize, usize) {
    let info = packet.info();
    assert_eq!(info.mode, OpusMode::Celt);
    let frame = match info.frame_duration_us {
        2500 => CeltFrameSize::Samples120,
        5000 => CeltFrameSize::Samples240,
        10000 => CeltFrameSize::Samples480,
        20000 => CeltFrameSize::Samples960,
        _ => panic!("unexpected CELT frame duration"),
    };
    let end = match info.bandwidth {
        OpusBandwidth::Narrowband => 13,
        OpusBandwidth::Wideband => 17,
        OpusBandwidth::SuperWideband => 19,
        OpusBandwidth::Fullband => 21,
        _ => panic!("unexpected CELT bandwidth"),
    };
    (frame, end, usize::from(info.stereo) + 1)
}

fn records(bytes: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    let mut remaining = bytes;
    std::iter::from_fn(move || {
        if remaining.is_empty() {
            return None;
        }
        let (head, rest) = remaining.split_at(8);
        let len = u32::from_be_bytes(head[..4].try_into().unwrap()) as usize;
        let range = u32::from_be_bytes(head[4..].try_into().unwrap());
        let (packet, rest) = rest.split_at(len);
        remaining = rest;
        Some((range, packet))
    })
}

fn entropy_prefix(packet: &OpusPacket<'_>, payload: &[u8]) -> (bool, u32, u32) {
    let (frame, end, channels) = config(packet);
    let mut decoder = RangeDecoder::new(payload);
    let flags = header::decode_header(&mut decoder, frame, payload.len(), 0).unwrap();
    if !flags.silence {
        let coarse = energy::decode_coarse(
            &mut decoder,
            frame,
            payload.len(),
            flags.intra,
            channels,
            0..end,
            &[[0.0; 2]; BAND_COUNT],
        )
        .unwrap();
        assert!(
            coarse
                .bands
                .iter()
                .flat_map(|b| b.log_gains)
                .all(f64::is_finite)
        );
        header::decode_tf_and_spread(&mut decoder, frame, payload.len(), 0, end, flags.transient)
            .unwrap();
        let mode = allocation::AllocationMode {
            frame,
            channels: channels as u8,
            bands: 0..end,
        };
        let controls = allocation::decode_controls(&mut decoder, &mode, payload.len()).unwrap();
        let reserve = allocation::reserve_flags(
            frame,
            payload.len(),
            decoder.tell_frac(),
            flags.transient,
            (channels == 2).then_some(end as u32 + 1),
        )
        .unwrap();
        let provisional = allocation::search_static(&mode, &controls, reserve.remaining).unwrap();
        assert_eq!(
            provisional.bits.iter().sum::<u32>() + provisional.remaining,
            reserve.remaining
        );
    }
    (flags.silence, decoder.range(), decoder.tell())
}

/// Run with RUSTMPEG_OPUS_VECTORS pointing to the extracted RFC 8251 vectors.
#[test]
#[ignore = "requires the external RFC 8251 test vectors"]
fn official_celt_prefix_and_silence_ranges() {
    let dir = std::path::PathBuf::from(std::env::var_os("RUSTMPEG_OPUS_VECTORS").unwrap());
    let mut silent = 0;
    let mut non_silent = 0;
    for vector in [1, 7, 8, 9, 10, 11] {
        let bytes = std::fs::read(dir.join(format!("testvector{vector:02}.bit"))).unwrap();
        for (expected, data) in records(&bytes) {
            if data.is_empty() {
                continue;
            }
            let packet = OpusPacket::parse(data).unwrap();
            if packet.info().mode != OpusMode::Celt {
                continue;
            }
            let frames = packet.info().frame_count as usize;
            for (index, payload) in packet.frames().enumerate() {
                if payload.len() < 2 {
                    continue;
                }
                let (silence, range, _tell) = entropy_prefix(&packet, payload);
                if silence && index + 1 == frames {
                    assert_eq!(range, expected, "silent vector {vector:02}");
                    silent += 1;
                } else if !silence {
                    non_silent += 1;
                }
            }
        }
    }
    println!(
        "Official CELT silence final ranges: {silent}; non-silent prefixes (no final-range claim): {non_silent}"
    );
    assert!(silent > 0 && non_silent > 0);
}

/// Run against the independent opus_demo encoder. These 2-byte payloads
/// have no budget for additional range-coded shape symbols.
#[test]
#[ignore = "requires the independent opus_demo executable"]
fn generated_tiny_celt_ranges() {
    use std::{fs, process::Command};

    let oracle = std::env::var_os("RUSTMPEG_OPUS_DEMO").unwrap();
    let dir = std::env::temp_dir().join(format!("rustmpeg-celt-entropy-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let input = dir.join("input.raw");
    let output = dir.join("output.bit");
    let mut silent_count = 0;
    let mut active_count = 0;
    let mut active_matches = 0;
    for tone in [false, true] {
        let mut pcm = Vec::with_capacity(96000);
        for i in 0..48000 {
            let sample = if tone {
                (1000.0 * (std::f64::consts::TAU * 220.0 * f64::from(i) / 48000.0).sin()).round()
                    as i16
            } else {
                0
            };
            pcm.extend_from_slice(&sample.to_le_bytes());
        }
        fs::write(&input, pcm).unwrap();
        let result = Command::new(&oracle)
            .args([
                "-e",
                "restricted-celt",
                "48000",
                "1",
                "8000",
                "-bandwidth",
                "NB",
                "-framesize",
                "2.5",
                "-cbr",
            ])
            .arg(&input)
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        for (expected, data) in records(&fs::read(&output).unwrap()) {
            let packet = OpusPacket::parse(data).unwrap();
            assert_eq!(packet.info().frame_count, 1);
            let payload = packet.frames().next().unwrap();
            assert_eq!(payload.len(), 2);
            let (silence, range, tell) = entropy_prefix(&packet, payload);
            if silence {
                assert_eq!(range, expected);
                silent_count += 1;
            } else {
                active_count += 1;
                if range == expected && tell >= 15 {
                    active_matches += 1;
                }
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
    println!(
        "Generated tiny CELT ranges: silent {silent_count}, active {active_matches}/{active_count}"
    );
    assert!(silent_count > 0 && active_count > 0);
    assert_eq!(active_matches, active_count);
}
