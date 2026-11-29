// SPDX-License-Identifier: Apache-2.0
//! Encode 48 kHz interleaved s16le PCM to RFC 8251 .bit format using CeltEncoder.
//! Usage: opus_celt_encode INPUT.s16le OUTPUT.bit CHANNELS FRAME_SAMPLES PACKET_BYTES
use rustmpeg_audio::{CeltEncoder, CeltFrameSize, OpusBandwidth};
use std::io::{BufWriter, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 6 {
        return Err(
            "usage: opus_celt_encode INPUT.s16le OUTPUT.bit CHANNELS FRAME_SAMPLES PACKET_BYTES"
                .into(),
        );
    }
    let channels: usize = args[3].parse()?;
    let frame_samples: usize = args[4].parse()?;
    let packet_bytes: usize = args[5].parse()?;
    let frame_size = match frame_samples {
        120 => CeltFrameSize::Samples120,
        240 => CeltFrameSize::Samples240,
        480 => CeltFrameSize::Samples480,
        960 => CeltFrameSize::Samples960,
        _ => return Err("frame_samples must be 120, 240, 480, or 960".into()),
    };
    let raw = std::fs::read(&args[1])?;
    if raw.len() % 2 != 0 {
        return Err("odd input byte count".into());
    }
    let samples: Vec<i16> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| i16::from_le_bytes(b))
        .collect();
    let stride = frame_samples * channels;
    let mut enc = CeltEncoder::new(channels, frame_size, OpusBandwidth::Fullband)?;
    let mut out = BufWriter::new(std::fs::File::create(&args[2])?);
    for chunk in samples.chunks_exact(stride) {
        let pkt = enc.encode_packet(chunk, packet_bytes)?;
        out.write_all(&(pkt.len() as u32).to_be_bytes())?;
        out.write_all(&enc.last_range().to_be_bytes())?;
        out.write_all(&pkt)?;
    }
    out.flush()?;
    Ok(())
}
