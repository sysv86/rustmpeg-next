// SPDX-License-Identifier: Apache-2.0
//! Decodes an LC3 binary file (liblc3 `lc3bin` format) to interleaved s16le or s24le.
//!
//! Usage: `cargo run -p rustmpeg-audio --example lc3_decode -- in.lc3 out.pcm [16|24]`

use std::env;
use std::fs::File;
use std::io::{BufWriter, Read, Write};

use rustmpeg_audio::{Lc3Config, Lc3Decoder, Lc3FrameDuration};

fn read_u16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let input = args
        .next()
        .ok_or("usage: lc3_decode <input.lc3> <output.pcm> [16|24]")?;
    let output = args
        .next()
        .ok_or("usage: lc3_decode <input.lc3> <output.pcm> [16|24]")?;
    let bit_depth: u8 = args.next().map_or(Ok(16), |value| value.parse())?;
    if args.next().is_some() {
        return Err("unexpected LC3 decoder argument".into());
    }
    let mut data = Vec::new();
    File::open(&input)?.read_to_end(&mut data)?;

    if data.len() < 18 || read_u16(&data, 0) != 0xcc1c {
        return Err("not an LC3 binary file".into());
    }
    let header_size = usize::from(read_u16(&data, 2));
    if !(18..=data.len()).contains(&header_size) || read_u16(&data, 12) != 0 {
        return Err("invalid or unsupported LC3 binary header".into());
    }
    let sample_rate = u32::from(read_u16(&data, 4)) * 100;
    let channels = u8::try_from(read_u16(&data, 8))?;
    let frame_us = u32::from(read_u16(&data, 10)) * 10;
    let duration = match frame_us {
        7500 => Lc3FrameDuration::Ms7_5,
        10000 => Lc3FrameDuration::Ms10,
        other => return Err(format!("unsupported LC3 frame duration {other} us").into()),
    };
    let config = Lc3Config {
        sample_rate,
        frame_duration: duration,
        channels,
        bit_depth,
    };
    let mut decoder = Lc3Decoder::new(config)?;
    let mut pos = header_size;
    let mut out = BufWriter::new(File::create(&output)?);
    let mut frames = 0usize;
    while pos < data.len() {
        if data.len() - pos < 2 {
            return Err("truncated LC3 frame size".into());
        }
        let nbytes = usize::from(read_u16(&data, pos));
        pos += 2;
        if pos + nbytes > data.len() {
            return Err("truncated LC3 frame".into());
        }
        let frame = decoder.decode_frame(&data[pos..pos + nbytes])?;
        pos += nbytes;
        for index in 0..frame.block_size() {
            for plane in &frame.planes {
                out.write_all(&plane[index].to_le_bytes()[..usize::from(bit_depth / 8)])?;
            }
        }
        frames += 1;
    }
    out.flush()?;
    println!("decoded {frames} LC3 frames, {sample_rate} Hz, {channels} ch, {duration:?}");
    Ok(())
}
