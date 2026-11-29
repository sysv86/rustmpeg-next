// SPDX-License-Identifier: Apache-2.0
//! Decode any RFC 8251 Opus test vector (SILK, CELT, Hybrid, mode transitions)
//! and verify packet final ranges.
//! Usage: opus_vectors INPUT.bit OUTPUT.s16le RATE CHANNELS
use rustmpeg_audio::OpusDecoder;
use std::io::{BufWriter, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err("usage: opus_vectors INPUT.bit OUTPUT.s16le RATE CHANNELS".into());
    }
    let rate: u32 = args[3].parse()?;
    let channels: usize = args[4].parse()?;
    let mut decoder = OpusDecoder::new(rate, channels)?;
    let input = std::fs::read(&args[1])?;
    let mut output = BufWriter::new(std::fs::File::create(&args[2])?);
    let mut remaining = input.as_slice();
    let mut pcm = vec![0i16; rate as usize * 120 / 1000 * channels];
    let mut count = 0;
    let mut mismatches = 0;
    while !remaining.is_empty() {
        let (header, rest) = remaining
            .split_at_checked(8)
            .ok_or("truncated vector header")?;
        let size = u32::from_be_bytes(header[..4].try_into()?) as usize;
        let expected = u32::from_be_bytes(header[4..].try_into()?);
        let (data, rest) = rest
            .split_at_checked(size)
            .ok_or("truncated vector packet")?;
        remaining = rest;
        let written = if size == 0 {
            decoder
                .conceal_last_packet(&mut pcm)
                .map_err(|error| format!("packet {count} (PLC): {error}"))?
        } else {
            decoder
                .decode_packet(data, &mut pcm)
                .map_err(|error| format!("packet {count}: {error}"))?
        };
        for sample in &pcm[..written * channels] {
            output.write_all(&sample.to_le_bytes())?;
        }
        if decoder.last_range() != expected {
            if mismatches < 10 {
                eprintln!(
                    "packet {count}: range expected {expected:08x}, got {:08x}",
                    decoder.last_range()
                );
            }
            mismatches += 1;
        }
        count += 1;
    }
    output.flush()?;
    println!("{count} packets, {mismatches} final-range mismatches");
    if mismatches != 0 {
        return Err("vector final range mismatch".into());
    }
    Ok(())
}
