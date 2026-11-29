// SPDX-License-Identifier: Apache-2.0
//! Tests for the RFC 6716 range encoder primitive, not an audio encoder.

use rustmpeg_audio::opus::{RangeDecoder, RangeEncoder};

#[test]
fn fixed_budget_known_binary_and_raw_vectors() {
    let mut encoder = RangeEncoder::new(1).unwrap();
    encoder.encode_bit_logp(true, 1).unwrap();
    encoder.encode_raw_bits(0b101011, 6).unwrap();
    assert_eq!(encoder.tell(), 8);
    assert_eq!(encoder.finish().unwrap(), [0xab]);

    let mut encoder = RangeEncoder::new(1).unwrap();
    encoder.encode_bit_logp(false, 1).unwrap();
    encoder.encode_raw_bits(0b101011, 6).unwrap();
    assert_eq!(encoder.finish().unwrap(), [0x2b]);

    let mut encoder = RangeEncoder::new(3).unwrap();
    encoder.encode_raw_bits(0x1234, 16).unwrap();
    assert_eq!(encoder.finish().unwrap(), [0, 0x12, 0x34]);
}

#[test]
fn exhaustive_short_intervals_and_tail_merging() {
    for total in 2..=31 {
        for lo in 0..total {
            for hi in lo + 1..=total {
                let mut encoder = RangeEncoder::new(2).unwrap();
                encoder.encode_interval(lo, hi, total).unwrap();
                let bits = (16 - encoder.tell()) as u32;
                let raw = (1u32 << bits) - 1;
                encoder.encode_raw_bits(raw, bits).unwrap();
                let range = encoder.range();
                let payload = encoder.finish().unwrap();
                let mut decoder = RangeDecoder::new(&payload);
                let value = decoder.decode_cumulative(total).unwrap();
                assert!((lo..hi).contains(&value), "{lo} {hi} {total} {payload:?}");
                decoder.update(lo, hi, total).unwrap();
                assert_eq!(decoder.range(), range);
                assert_eq!(decoder.decode_raw_bits(bits).unwrap(), raw);
            }
        }
    }
}

#[test]
fn mixed_symbols_match_decoder_and_range_at_each_step() {
    let mut random = 0xabcde123u32;
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random
    };
    for _ in 0..100 {
        let mut encoder = RangeEncoder::new(512).unwrap();
        let mut recorded = Vec::new();
        for _ in 0..200 {
            let kind = next() % 4;
            let total = match kind {
                0 => 1 + next() % 16,
                1 => 1 + next() % 65_535,
                2 => 1 + next() % (u32::MAX - 1),
                _ => next() % 33,
            };
            let value = match kind {
                0 => next() % 2,
                3 => next() & ((1u64 << total) - 1) as u32,
                _ => next() % total,
            };
            let result = match kind {
                0 => encoder.encode_bit_logp(value != 0, total),
                1 => encoder.encode_interval(value, value + 1, total),
                2 => encoder.encode_uint(value, total),
                _ => encoder.encode_raw_bits(value, total),
            };
            if result.is_err() {
                break;
            }
            recorded.push((kind, value, total, encoder.range(), encoder.tell()));
        }
        let payload = encoder.finish().unwrap();
        let mut decoder = RangeDecoder::new(&payload);
        for (kind, value, total, range, tell) in recorded {
            let actual = match kind {
                0 => u32::from(decoder.decode_bit_logp(total).unwrap()),
                1 => {
                    let actual = decoder.decode_cumulative(total).unwrap();
                    decoder.update(actual, actual + 1, total).unwrap();
                    actual
                }
                2 => decoder.decode_uint(total).unwrap(),
                _ => decoder.decode_raw_bits(total).unwrap(),
            };
            assert_eq!(actual, value);
            assert_eq!(decoder.range(), range);
            assert_eq!(decoder.tell() as usize, tell);
        }
    }
}

#[test]
fn failed_encoding_is_transactional() {
    let mut encoder = RangeEncoder::new(1).unwrap();
    assert!(encoder.encode_uint(65_535, 65_536).is_err());
    assert!(encoder.encode_interval(0, 0, 0).is_err());
    assert!(encoder.encode_raw_bits(2, 1).is_err());
    assert!(encoder.encode_icdf(0, &[128, 192, 0], 8).is_err());
    assert_eq!(encoder.tell(), 1);
    assert_eq!(encoder.range(), 1 << 31);
    encoder.encode_icdf(1, &[128, 0, 200, 0], 8).unwrap();
    assert_eq!(encoder.finish().unwrap(), [0x80]);
    assert!(RangeEncoder::new(0).is_err());
    assert!(RangeEncoder::new(1276).is_err());
}
