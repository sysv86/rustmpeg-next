// SPDX-License-Identifier: Apache-2.0
//! Packet-level SILK decoding and transactional failures.

use rustmpeg_audio::opus::silk::encoder::SilkNbEncoder;
use rustmpeg_audio::{OpusError, OpusMode, OpusPacket, SilkPacketDecoder};

#[test]
fn two_frame_packet_matches_separate_packets() {
    let mut encoder = SilkNbEncoder::default();
    let source = |offset: usize| {
        std::array::from_fn::<_, 160, _>(|i| {
            (6000.0 * (std::f64::consts::TAU * 440.0 * (i + offset) as f64 / 8000.0).sin()) as i16
        })
    };
    let a = encoder.encode(&source(0), 100).unwrap();
    let b = encoder.encode(&source(160), 100).unwrap();
    let p = OpusPacket::parse(&a.data).unwrap();
    let q = OpusPacket::parse(&b.data).unwrap();
    let first = p.frames().next().unwrap();
    let second = q.frames().next().unwrap();
    assert!(first.len() < 252);
    let mut joined = vec![0x0a, first.len() as u8];
    joined.extend_from_slice(first);
    joined.extend_from_slice(second);
    let mut separate = SilkPacketDecoder::new(8000, 1).unwrap();
    let mut expected = [0; 320];
    separate
        .decode_packet(&a.data, &mut expected[..160])
        .unwrap();
    separate
        .decode_packet(&b.data, &mut expected[160..])
        .unwrap();
    let mut combined = SilkPacketDecoder::new(8000, 1).unwrap();
    let mut actual = [0; 320];
    assert_eq!(combined.decode_packet(&joined, &mut actual).unwrap(), 320);
    assert_eq!(actual, expected);
    assert_eq!(combined.last_range(), b.final_range);
}

#[test]
fn unsupported_modes_and_short_buffers_preserve_state_and_output() {
    let mut decoder = SilkPacketDecoder::new(8000, 1).unwrap();
    let mut output = [123; 320];
    assert!(decoder.conceal_last_packet(&mut output).is_err());
    assert!(matches!(
        decoder.decode_packet(&[0xf8], &mut output),
        Err(OpusError::UnsupportedMode(OpusMode::Celt))
    ));
    assert!(matches!(
        decoder.decode_packet(&[0x08], &mut output[..159]),
        Err(OpusError::OutputTooSmall { .. })
    ));
    assert_eq!(output, [123; 320]);
    assert!(decoder.conceal_last_packet(&mut output).is_err());
    assert_eq!(decoder.decode_packet(&[0x09], &mut output).unwrap(), 320);
    assert_eq!(output, [0; 320]);
    assert_eq!(decoder.last_range(), 0);
    assert_eq!(decoder.conceal_last_packet(&mut output).unwrap(), 320);
    assert_eq!(output, [0; 320]);
}
