// SPDX-License-Identifier: Apache-2.0
//! Encode 8 kHz mono s16le to opus_demo's length/final-range packet format.
use rustmpeg_audio::opus::silk::encoder::{FRAME_SAMPLES, SilkNbEncoder};
use std::io::{BufWriter, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("usage: opus_silk_encode INPUT.s16le OUTPUT.bit PACKET_BYTES".into());
    }
    let budget = args[3].parse::<usize>()?;
    let source = std::fs::read(&args[1])?;
    if source.is_empty() || source.len() % (FRAME_SAMPLES * 2) != 0 {
        return Err("input must contain complete 160-sample mono PCM frames".into());
    }
    let mut encoder = SilkNbEncoder::default();
    let mut output = BufWriter::new(std::fs::File::create(&args[2])?);
    for bytes in source.as_chunks::<{ FRAME_SAMPLES * 2 }>().0 {
        let pcm: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| i16::from_le_bytes([x[0], x[1]]))
            .collect();
        let packet = encoder.encode(&pcm, budget)?;
        output.write_all(&(packet.data.len() as u32).to_be_bytes())?;
        output.write_all(&packet.final_range.to_be_bytes())?;
        output.write_all(&packet.data)?;
    }
    output.flush()?;
    Ok(())
}
