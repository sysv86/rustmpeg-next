// SPDX-License-Identifier: Apache-2.0
//! Minimal AV2 decoder example: IVF -> Y4M.
//!
//! Usage: `cargo run -p rustmpeg-video --example av2_decode -- in.ivf out.y4m [bit_depth] [grain 0|1] [--frames-dir]`
//!
//! `grain 0` disables output-side film grain synthesis, matching `dav2d
//! --filmgrain 0`; the default is enabled.
//! With `--frames-dir`, the output path must be a new directory. Each decoded
//! picture is written as a separate Y4M file with its own geometry.

use std::env;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::Path;

use rustmpeg_video::Av2Decoder;
use rustmpeg_video::av2::container::{IvfReader, Y4mHeader, Y4mWriter};
use rustmpeg_video::av2::dec::DecodedFrame;
use rustmpeg_video::av2::pixel::Pixel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = env::args().nth(1).unwrap_or_else(|| {
        env::temp_dir()
            .join("av2-example.ivf")
            .display()
            .to_string()
    });
    let output = env::args().nth(2).unwrap_or_else(|| {
        env::temp_dir()
            .join("av2-decoded.y4m")
            .display()
            .to_string()
    });

    let ivf = IvfReader::new(BufReader::new(File::open(&input)?))?;
    let bit_depth: u8 = env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let apply_grain: bool = env::args().nth(4).is_none_or(|s| s != "0");
    let frames_dir = match env::args().nth(5).as_deref() {
        None => false,
        Some("--frames-dir") => true,
        Some(_) => return Err("expected --frames-dir as fifth argument".into()),
    };
    if frames_dir {
        fs::create_dir(&output)?;
    }
    if bit_depth > 8 {
        let mut decoder = Av2Decoder::<u16>::new();
        decoder.set_apply_grain(apply_grain);
        decode(
            ivf,
            Path::new(&output),
            frames_dir,
            &mut decoder,
            Av2Decoder::<u16>::decode_packet_frames,
        )
    } else {
        let mut decoder = Av2Decoder::<u8>::new();
        decoder.set_apply_grain(apply_grain);
        decode(
            ivf,
            Path::new(&output),
            frames_dir,
            &mut decoder,
            Av2Decoder::<u8>::decode_packet_frames,
        )
    }
}

fn decode<P: Pixel>(
    mut ivf: IvfReader<BufReader<File>>,
    output: &Path,
    frames_dir: bool,
    decoder: &mut Av2Decoder<P>,
    mut decode_packet: impl FnMut(
        &mut Av2Decoder<P>,
        &[u8],
    ) -> rustmpeg_video::av2::error::Result<Vec<DecodedFrame<P>>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut writer: Option<Y4mWriter<BufWriter<File>>> = None;
    let mut count = 0usize;

    let mut write_picture = |decoded: DecodedFrame<P>| -> Result<(), Box<dyn std::error::Error>> {
        let header = Y4mHeader {
            width: decoded.frame.width,
            height: decoded.frame.height,
            bit_depth: decoded.frame.bit_depth,
            layout: decoded.frame.layout,
            ..Y4mHeader::default()
        };
        if frames_dir {
            let path = output.join(format!("{count:08}.y4m"));
            let mut picture = Y4mWriter::new(BufWriter::new(File::create_new(path)?), header)?;
            picture.write_frame(&decoded.frame)?;
            picture.flush()?;
        } else {
            if writer.is_none() {
                writer = Some(Y4mWriter::new(
                    BufWriter::new(File::create(output)?),
                    header,
                )?);
            }
            writer.as_mut().unwrap().write_frame(&decoded.frame)?;
        }
        count += 1;
        eprintln!(
            "frame {count}: {:?}, poc {}, q {}",
            decoded.frame_type, decoded.poc, decoded.qidx
        );
        Ok(())
    };
    while let Some(packet) = ivf.read_packet()? {
        for decoded in decode_packet(decoder, &packet.data)? {
            write_picture(decoded)?;
        }
    }
    for decoded in decoder.flush_frames() {
        write_picture(decoded)?;
    }
    if count == 0 {
        return Err("input contained no coded frames".into());
    }
    if let Some(mut w) = writer {
        w.flush()?;
    }
    println!("decoded {count} frames to {}", output.display());
    Ok(())
}
