// SPDX-License-Identifier: Apache-2.0
//! Independent raw PCM comparison against an external FFmpeg executable.

use std::io::Write;
use std::process::{Command, Stdio};

use rustmpeg_audio::{PcmData, PcmFormat, PcmParams, decode_pcm, encode_pcm};

fn oracle(input: &[u8], format: &str, rate: u32, channels: u8) -> Vec<u8> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            format,
            "-ar",
            &rate.to_string(),
            "-ac",
            &channels.to_string(),
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-c:a",
            "pcm_f64le",
            "-f",
            "f64le",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("external ffmpeg executable is required for this oracle test");
    child.stdin.take().unwrap().write_all(input).unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    result.stdout
}

fn input_bytes(format: PcmFormat, channels: u8) -> Vec<u8> {
    let mut input = Vec::new();
    for frame in 0..31 {
        for channel in 0..usize::from(channels) {
            let index = (frame * 3 + channel * 5) % 11;
            if format.is_float() {
                let value = [
                    -2.0, -1.0, -0.75, -0.125, -0.0, 0.0, 0.125, 0.5, 0.75, 1.0, 2.0,
                ][index];
                if format == PcmFormat::F32Le {
                    input.extend_from_slice(&(value as f32).to_le_bytes());
                } else {
                    input.extend_from_slice(&f64::to_le_bytes(value));
                }
            } else {
                let scale = 1i64 << (format.bits_per_sample() - 1);
                let value = [
                    -scale,
                    -scale + 1,
                    -scale / 2,
                    -103,
                    -1,
                    0,
                    1,
                    97,
                    scale / 2,
                    scale - 2,
                    scale - 1,
                ][index] as i32;
                if format.is_big_endian() {
                    input.extend_from_slice(&value.to_be_bytes()[4 - format.bytes_per_sample()..]);
                } else {
                    input.extend_from_slice(&value.to_le_bytes()[..format.bytes_per_sample()]);
                }
            }
        }
    }
    input
}

#[test]
#[ignore = "requires the external ffmpeg executable; run explicitly for conformance"]
fn all_raw_formats_match_ffmpeg() {
    let formats = [
        (PcmFormat::S16Le, "s16le"),
        (PcmFormat::S24Le, "s24le"),
        (PcmFormat::S32Le, "s32le"),
        (PcmFormat::S16Be, "s16be"),
        (PcmFormat::S24Be, "s24be"),
        (PcmFormat::S32Be, "s32be"),
        (PcmFormat::F32Le, "f32le"),
        (PcmFormat::F64Le, "f64le"),
    ];
    for (format, ffmpeg_format) in formats {
        for channels in 1..=8 {
            for rate in [8_000, 192_000] {
                let input = input_bytes(format, channels);
                let params = PcmParams {
                    format,
                    sample_rate: rate,
                    channels,
                };
                let decoded = decode_pcm(&input, &params).unwrap();
                assert_eq!(decoded.channels(), channels);
                assert_eq!(decoded.sample_rate(), rate);
                assert_eq!(decoded.block_size(), 31);
                let actual = encode_pcm(&decoded, format).unwrap();
                assert_eq!(actual, input, "{format:?}, {channels} channels, {rate} Hz");
                let float = match decoded {
                    PcmData::Integer(frame) => PcmData::Float(frame.to_float().unwrap()),
                    PcmData::Float(frame) => PcmData::Float(frame),
                };
                let actual = encode_pcm(&float, PcmFormat::F64Le).unwrap();
                let expected = oracle(&input, ffmpeg_format, rate, channels);
                assert_eq!(
                    actual, expected,
                    "{format:?}, {channels} channels, {rate} Hz"
                );
            }
        }
    }
}
