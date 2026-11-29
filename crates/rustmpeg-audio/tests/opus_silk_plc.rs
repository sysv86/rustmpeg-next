// SPDX-License-Identifier: Apache-2.0
//! Explicit SILK erasure handling and independently generated PLC checks.

#[path = "support/ogg.rs"]
#[allow(dead_code)]
mod ogg;

use rustmpeg_audio::opus::silk::SilkDecoder;
use rustmpeg_audio::{OpusBandwidth, OpusMode, OpusPacket};

#[test]
fn cold_loss_and_invalid_arguments() {
    for rate in [8000, 12000, 16000, 24000, 48000] {
        for channels in [1, 2] {
            let mut decoder = SilkDecoder::new(rate, channels).unwrap();
            for bandwidth in [
                OpusBandwidth::Narrowband,
                OpusBandwidth::Mediumband,
                OpusBandwidth::Wideband,
            ] {
                for duration in [10_000, 20_000, 40_000, 60_000] {
                    let count = rate as usize * duration as usize / 1_000_000;
                    let mut pcm = vec![123; count * channels + 1];
                    assert_eq!(
                        decoder
                            .conceal_frame(bandwidth, duration, true, &mut pcm)
                            .unwrap(),
                        count
                    );
                    assert!(pcm[..count * channels].iter().all(|&v| v == 0));
                    assert_eq!(pcm[count * channels], 123);
                    assert_eq!(decoder.last_range(), 0);
                }
            }
            let mut short = [123; 1];
            assert!(
                decoder
                    .conceal_frame(OpusBandwidth::Wideband, 20_000, false, &mut short)
                    .is_err()
            );
            assert!(
                decoder
                    .conceal_frame(OpusBandwidth::Wideband, 15_000, false, &mut short)
                    .is_err()
            );
            assert!(
                decoder
                    .conceal_frame(OpusBandwidth::Fullband, 20_000, false, &mut short)
                    .is_err()
            );
            assert_eq!(short, [123]);
        }
    }
}

#[test]
fn warm_loss_fades_and_recovers_with_exact_range() {
    let input = include_bytes!("data/opus/mono_voip_20ms_8k.opus");
    let stream = ogg::read_stream(input).unwrap();
    let mut decoder = SilkDecoder::new(8000, 1).unwrap();
    let mut pcm = [0; 160];
    let mut last_range = 0;
    let mut recovery_packet = None;
    for entry in stream.packets.iter().skip(2) {
        let packet = OpusPacket::parse(&entry.data).unwrap();
        let info = packet.info();
        let frame = packet.frames().next().unwrap();
        if last_range != 0 {
            recovery_packet = Some(entry.data.clone());
            break;
        }
        decoder
            .decode_frame(
                frame,
                info.bandwidth,
                info.frame_duration_us,
                info.stereo,
                &mut pcm,
            )
            .unwrap();
        if pcm.iter().any(|v| v.unsigned_abs() > 500) {
            last_range = decoder.last_range();
        }
    }
    let recovery_packet = recovery_packet.expect("active frame and following packet");
    let mut clean = decoder.clone();
    // A rejected erasure must not modify the state.
    assert!(
        decoder
            .conceal_frame(OpusBandwidth::Narrowband, 20_000, false, &mut [])
            .is_err()
    );
    assert_eq!(decoder.last_range(), last_range);
    decoder
        .conceal_frame(OpusBandwidth::Narrowband, 20_000, false, &mut pcm)
        .unwrap();
    assert_eq!(decoder.last_range(), 0);
    assert!(pcm.iter().any(|&v| v != 0));
    for _ in 0..12 {
        decoder
            .conceal_frame(OpusBandwidth::Narrowband, 20_000, false, &mut pcm)
            .unwrap();
    }
    assert!(pcm.iter().all(|&v| v == 0));
    let packet = OpusPacket::parse(&recovery_packet).unwrap();
    let info = packet.info();
    let frame = packet.frames().next().unwrap();
    decoder
        .decode_frame(
            frame,
            info.bandwidth,
            info.frame_duration_us,
            info.stereo,
            &mut pcm,
        )
        .unwrap();
    let mut reference = [0; 160];
    clean
        .decode_frame(
            frame,
            info.bandwidth,
            info.frame_duration_us,
            info.stereo,
            &mut reference,
        )
        .unwrap();
    assert_eq!(decoder.last_range(), clean.last_range());
    assert!(pcm.iter().any(|&v| v != 0));
}

fn decode_vector(bytes: &[u8], rate: u32, channels: usize, bandwidth: OpusBandwidth) -> Vec<i16> {
    let mut decoder = SilkDecoder::new(rate, channels).unwrap();
    let mut remaining = bytes;
    let mut output = Vec::new();
    let mut pcm = vec![0; rate as usize / 50 * channels];
    let mut stereo = channels == 2;
    while !remaining.is_empty() {
        let (header, rest) = remaining.split_at(8);
        let len = u32::from_be_bytes(header[..4].try_into().unwrap()) as usize;
        let expected = u32::from_be_bytes(header[4..].try_into().unwrap());
        let (data, rest) = rest.split_at(len);
        remaining = rest;
        if data.is_empty() {
            assert_eq!(
                decoder
                    .conceal_frame(bandwidth, 20_000, stereo, &mut pcm)
                    .unwrap(),
                rate as usize / 50
            );
        } else {
            let packet = OpusPacket::parse(data).unwrap();
            let info = packet.info();
            assert_eq!(info.mode, OpusMode::Silk);
            assert_eq!(info.bandwidth, bandwidth);
            assert_eq!(info.frame_duration_us, 20_000);
            assert_eq!(info.frame_count, 1);
            stereo = info.stereo;
            assert_eq!(
                decoder
                    .decode_frame(
                        packet.frames().next().unwrap(),
                        bandwidth,
                        20_000,
                        stereo,
                        &mut pcm
                    )
                    .unwrap(),
                rate as usize / 50
            );
        }
        assert_eq!(decoder.last_range(), expected);
        output.extend_from_slice(&pcm);
    }
    output
}

fn rms(samples: &[i16]) -> f64 {
    (samples.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / samples.len() as f64).sqrt()
}

fn relative_error(actual: &[i16], expected: &[i16]) -> f64 {
    let error = actual
        .iter()
        .zip(expected)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum::<f64>();
    let energy = expected.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    (error / energy.max(1.0)).sqrt()
}

/// Run with:
/// RUSTMPEG_OPUS_DEMO=/path/to/opus_demo cargo test -p rustmpeg-audio --test opus_silk_plc --release -- --ignored --nocapture
#[test]
#[ignore = "requires an independently built opus_demo executable"]
fn generated_loss_bursts_against_external_decoder() {
    use std::{fs, process::Command};
    let oracle = std::env::var_os("RUSTMPEG_OPUS_DEMO").expect("RUSTMPEG_OPUS_DEMO");
    let dir = std::env::temp_dir().join(format!("rustmpeg-silk-plc-test-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let invoke = |args: &[&str]| {
        let result = Command::new(&oracle).args(args).output().unwrap();
        assert!(
            result.status.success(),
            "{:?}: {}",
            args,
            String::from_utf8_lossy(&result.stderr)
        );
    };
    for (rate, bandwidth, bw) in [
        (8000, OpusBandwidth::Narrowband, "NB"),
        (12000, OpusBandwidth::Mediumband, "MB"),
        (16000, OpusBandwidth::Wideband, "WB"),
    ] {
        for channels in [1, 2] {
            let mut raw = Vec::new();
            for k in 0..rate * 3 {
                let t = f64::from(k) / f64::from(rate);
                let sin = |f: f64| (std::f64::consts::TAU * f * t).sin();
                let mid = 6000.0 * sin(180.0) + 2500.0 * sin(360.0) + 1000.0 * sin(720.0);
                raw.extend_from_slice(&(mid.round() as i16).to_le_bytes());
                if channels == 2 {
                    raw.extend_from_slice(
                        &((0.65 * mid + 2200.0 * sin(270.0)).round() as i16).to_le_bytes(),
                    );
                }
            }
            let path = |name: &str| {
                dir.join(format!("{bw}-{channels}-{name}"))
                    .to_str()
                    .unwrap()
                    .to_owned()
            };
            let input = path("input.raw");
            let bit = path("clean.bit");
            let loss = path("loss.bit");
            let clean_ref = path("clean.ref");
            let loss_ref = path("loss.ref");
            fs::write(&input, raw).unwrap();
            let rate_arg = rate.to_string();
            let channel_arg = channels.to_string();
            invoke(&[
                "-e",
                "restricted-silk",
                &rate_arg,
                &channel_arg,
                if channels == 1 { "32000" } else { "48000" },
                "-bandwidth",
                bw,
                "-framesize",
                "20",
                &input,
                &bit,
            ]);
            let clean_bits = fs::read(&bit).unwrap();
            let mut remaining = clean_bits.as_slice();
            let mut erased = Vec::new();
            let mut packet_index = 0;
            while !remaining.is_empty() {
                let len = u32::from_be_bytes(remaining[..4].try_into().unwrap()) as usize;
                let (record, rest) = remaining.split_at(8 + len);
                if matches!(packet_index, 20 | 40..=42 | 70..=79) {
                    erased.extend_from_slice(&[0; 8]);
                } else {
                    erased.extend_from_slice(record);
                }
                remaining = rest;
                packet_index += 1;
            }
            assert!(packet_index > 100);
            fs::write(&loss, &erased).unwrap();
            invoke(&["-d", &rate_arg, &channel_arg, &bit, &clean_ref]);
            invoke(&["-d", &rate_arg, &channel_arg, &loss, &loss_ref]);
            let read_pcm = |path: &str| {
                fs::read(path)
                    .unwrap()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&b| i16::from_le_bytes(b))
                    .collect::<Vec<_>>()
            };
            let reference_clean = read_pcm(&clean_ref);
            let reference_loss = read_pcm(&loss_ref);
            let own_clean = decode_vector(&clean_bits, rate, channels, bandwidth);
            let own_loss = decode_vector(&erased, rate, channels, bandwidth);
            assert_eq!(own_clean.len(), reference_clean.len());
            assert_eq!(own_loss.len(), reference_loss.len());
            let frame = rate as usize / 50 * channels;
            let window = |from: usize, to: usize| from * frame..to * frame;
            assert_eq!(own_clean[..20 * frame], own_loss[..20 * frame]);
            for start in [20, 40, 70] {
                let block = window(start, start + 1);
                let before = window(start - 1, start);
                let own_ratio = rms(&own_loss[block.clone()]) / rms(&own_loss[before.clone()]);
                let oracle_ratio = rms(&reference_loss[block]) / rms(&reference_loss[before]);
                assert!(
                    (0.05..=2.0).contains(&own_ratio),
                    "{bw}/{channels} first-loss RMS ratio {own_ratio}"
                );
                assert!(oracle_ratio.is_finite() && oracle_ratio > 0.0);
                println!(
                    "{bw}/{channels} first erasure {start}: RMS ratios own={own_ratio:.3}, oracle={oracle_ratio:.3}"
                );
            }
            assert!(
                rms(&own_loss[window(78, 80)]) < 1.0,
                "{bw}/{channels} long loss must fade"
            );
            for start in [21, 43, 80] {
                let recovered = window(start + 4, start + 8);
                let own_error =
                    relative_error(&own_loss[recovered.clone()], &own_clean[recovered.clone()]);
                let oracle_error = relative_error(
                    &reference_loss[recovered.clone()],
                    &reference_clean[recovered],
                );
                println!(
                    "{bw}/{channels} recovery {start}: relative RMS errors own={own_error:.5}, oracle={oracle_error:.5}"
                );
                assert!(
                    own_error < 0.25,
                    "{bw}/{channels} recovery error {own_error}"
                );
            }
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
