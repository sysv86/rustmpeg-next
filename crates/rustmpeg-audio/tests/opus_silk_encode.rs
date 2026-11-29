// SPDX-License-Identifier: Apache-2.0
//! Experimental SILK NB encoder regression checks.

use rustmpeg_audio::opus::silk::SilkDecoder;
use rustmpeg_audio::opus::silk::encoder::{FRAME_SAMPLES, SilkNbEncoder};
use rustmpeg_audio::{OpusBandwidth, OpusMode, OpusPacket};
use std::f64::consts::TAU;

fn tone(frame: usize) -> [i16; FRAME_SAMPLES] {
    std::array::from_fn(|i| {
        let t = (frame * FRAME_SAMPLES + i) as f64 / 8000.0;
        (9000.0 * (TAU * 440.0 * t).sin() + 3000.0 * (TAU * 1100.0 * t).sin()) as i16
    })
}

#[test]
fn non_silent_pcm_reconstructs_with_matching_entropy_range() {
    let mut encoder = SilkNbEncoder::default();
    let mut decoder = SilkDecoder::new(8000, 1).unwrap();
    let mut source = Vec::new();
    let mut output = Vec::new();
    let mut packets = Vec::new();
    for index in 0..16 {
        let pcm = tone(index);
        source.extend(pcm);
        let encoded = encoder.encode(&pcm, 60).unwrap();
        assert_eq!(encoded.data.len(), 60);
        let packet = OpusPacket::parse(&encoded.data).unwrap();
        let info = packet.info();
        assert_eq!(info.mode, OpusMode::Silk);
        assert_eq!(info.bandwidth, OpusBandwidth::Narrowband);
        assert_eq!(info.frame_duration_us, 20_000);
        assert_eq!(info.frame_count, 1);
        assert!(!info.stereo);
        let mut samples = [0i16; FRAME_SAMPLES];
        assert_eq!(
            decoder
                .decode_frame(
                    packet.frames().next().unwrap(),
                    info.bandwidth,
                    info.frame_duration_us,
                    false,
                    &mut samples
                )
                .unwrap(),
            FRAME_SAMPLES
        );
        assert_eq!(decoder.last_range(), encoded.final_range);
        output.extend(samples);
        packets.push(encoded.data);
    }
    assert!(packets.windows(2).any(|pair| pair[0] != pair[1]));
    let best_snr = (0..=16)
        .map(|delay| {
            let (power, error) =
                source
                    .iter()
                    .zip(&output[delay..])
                    .fold((0.0, 0.0), |(p, e), (&a, &b)| {
                        (
                            p + f64::from(a).powi(2),
                            e + (f64::from(a) - f64::from(b)).powi(2),
                        )
                    });
            10.0 * (power / error).log10()
        })
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(best_snr > 25.0, "tone SNR {best_snr} dB");
}

#[test]
fn silence_and_large_packet_padding_remain_valid() {
    for budget in [20, 60, 255, 256, 512, 1276] {
        let mut encoder = SilkNbEncoder::default();
        let mut decoder = SilkDecoder::new(8000, 1).unwrap();
        let encoded = encoder.encode(&[0; FRAME_SAMPLES], budget).unwrap();
        assert_eq!(encoded.data.len(), budget);
        let packet = OpusPacket::parse(&encoded.data).unwrap();
        let frame = packet.frames().next().unwrap();
        if budget >= 60 {
            assert!(frame.len() < budget - 2);
            assert_eq!(encoded.data[0] & 3, 3);
        }
        let mut samples = [1; FRAME_SAMPLES];
        decoder
            .decode_frame(
                frame,
                OpusBandwidth::Narrowband,
                20_000,
                false,
                &mut samples,
            )
            .unwrap();
        assert_eq!(decoder.last_range(), encoded.final_range);
        assert_eq!(samples, [0; FRAME_SAMPLES]);
    }
}

#[test]
fn failure_does_not_advance_encoder_state() {
    let mut encoder = SilkNbEncoder::default();
    encoder.encode(&tone(0), 60).unwrap();
    let mut reference = encoder.clone();
    assert!(encoder.encode(&tone(1), 2).is_err());
    assert!(encoder.encode(&tone(1)[..159], 60).is_err());
    assert!(encoder.encode(&tone(1), 1277).is_err());
    let a = encoder.encode(&tone(1), 60).unwrap();
    let b = reference.encode(&tone(1), 60).unwrap();
    assert_eq!(a.data, b.data);
    assert_eq!(a.final_range, b.final_range);
}
