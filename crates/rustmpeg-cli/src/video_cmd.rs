// SPDX-License-Identifier: Apache-2.0
//! Video codec subcommands (`video info`, `video decode`, `video encode`) for
//! H.266/VVC (`.vvc`/`.h266`), AV2 (`.ivf`), and APV (`.apv`).

use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::path::Path;

use rustmpeg_video::apv::{ApvChromaFormat, ApvConfig, ApvDecoder, ApvEncoder, ApvFrame};
use rustmpeg_video::av2::container::{
    IvfReader, IvfWriter, RawFrame, Y4mHeader, Y4mReader, Y4mWriter,
};
use rustmpeg_video::av2::headers::PixelLayout;
use rustmpeg_video::vvc::{
    ChromaFormatIdc, VvcDecoder, VvcEncoder, VvcEncoderConfig, VvcFrame, VvcNalType,
    parse_annexb_nals,
};
use rustmpeg_video::{Av2Decoder, Av2Encoder, Av2EncoderConfig};

pub fn cmd_video(args: &[String]) -> Result<(), String> {
    let subcommand = args
        .first()
        .ok_or("usage: rustmpeg-core video <info|decode|encode> ...")?;
    match subcommand.as_str() {
        "info" => cmd_video_info(&args[1..]),
        "decode" => cmd_video_decode(&args[1..]),
        "encode" => cmd_video_encode(&args[1..]),
        other => Err(format!("unknown video subcommand '{other}'")),
    }
}

fn extension_lower(path: &str) -> String {
    Path::new(path)
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

fn split_vvc_access_units(data: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    let nals = parse_annexb_nals(data).map_err(|e| format!("VVC Annex-B parse failed: {e}"))?;
    let mut aus: Vec<Vec<u8>> = Vec::new();
    let mut cur_au: Vec<u8> = Vec::new();
    let mut seen_vcl_in_au = false;

    for nal in nals {
        let is_vcl = nal.nal_type.code() <= 11;
        let embedded_ph = is_vcl && nal.rbsp.first().is_some_and(|byte| byte & 0x80 != 0);
        let starts_new_au = nal.nal_type == VvcNalType::Aud
            || (seen_vcl_in_au && embedded_ph)
            || (seen_vcl_in_au
                && !is_vcl
                && nal.nal_type != VvcNalType::SuffixAps
                && nal.nal_type != VvcNalType::SuffixSei);
        if starts_new_au && !cur_au.is_empty() {
            aus.push(std::mem::take(&mut cur_au));
            seen_vcl_in_au = false;
        }
        cur_au.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        cur_au.extend_from_slice(&nal.raw);
        if is_vcl {
            seen_vcl_in_au = true;
        }
    }
    if !cur_au.is_empty() {
        aus.push(cur_au);
    }
    Ok(aus)
}

fn layout_from_vvc(cf: ChromaFormatIdc) -> PixelLayout {
    match cf {
        ChromaFormatIdc::Mono400 => PixelLayout::I400,
        ChromaFormatIdc::Chroma422 => PixelLayout::I422,
        ChromaFormatIdc::Chroma444 => PixelLayout::I444,
        ChromaFormatIdc::Chroma420 => PixelLayout::I420,
    }
}

fn decode_av2_ivf(path: &str) -> Result<Vec<RawFrame<u16>>, String> {
    let try_u8 = || -> Result<Vec<RawFrame<u16>>, String> {
        let file = File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
        let mut ivf = IvfReader::new(BufReader::new(file))
            .map_err(|e| format!("IVF header parse failed: {e}"))?;
        let mut dec = Av2Decoder::<u8>::new();
        let mut out = Vec::new();
        while let Some(pkt) = ivf
            .read_packet()
            .map_err(|e| format!("IVF read failed: {e}"))?
        {
            for pic in dec
                .decode_packet_frames(&pkt.data)
                .map_err(|e| format!("AV2 decode failed: {e}"))?
            {
                let mut f = RawFrame::<u16>::new(
                    pic.frame.width,
                    pic.frame.height,
                    pic.frame.bit_depth,
                    pic.frame.layout,
                );
                for (d, &s) in f.y.iter_mut().zip(pic.frame.y.iter()) {
                    *d = u16::from(s);
                }
                for (d, &s) in f.u.iter_mut().zip(pic.frame.u.iter()) {
                    *d = u16::from(s);
                }
                for (d, &s) in f.v.iter_mut().zip(pic.frame.v.iter()) {
                    *d = u16::from(s);
                }
                out.push(f);
            }
        }
        for pic in dec.flush_frames() {
            let mut f = RawFrame::<u16>::new(
                pic.frame.width,
                pic.frame.height,
                pic.frame.bit_depth,
                pic.frame.layout,
            );
            for (d, &s) in f.y.iter_mut().zip(pic.frame.y.iter()) {
                *d = u16::from(s);
            }
            for (d, &s) in f.u.iter_mut().zip(pic.frame.u.iter()) {
                *d = u16::from(s);
            }
            for (d, &s) in f.v.iter_mut().zip(pic.frame.v.iter()) {
                *d = u16::from(s);
            }
            out.push(f);
        }
        Ok(out)
    };
    match try_u8() {
        Ok(frames) => Ok(frames),
        Err(err) if err.contains("bit") || err.contains("depth") => {
            let file = File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
            let mut ivf = IvfReader::new(BufReader::new(file))
                .map_err(|e| format!("IVF header parse failed: {e}"))?;
            let mut dec = Av2Decoder::<u16>::new();
            let mut out = Vec::new();
            while let Some(pkt) = ivf
                .read_packet()
                .map_err(|e| format!("IVF read failed: {e}"))?
            {
                for pic in dec
                    .decode_packet_frames(&pkt.data)
                    .map_err(|e| format!("AV2 decode failed: {e}"))?
                {
                    out.push(pic.frame);
                }
            }
            for pic in dec.flush_frames() {
                out.push(pic.frame);
            }
            Ok(out)
        }
        Err(err) => Err(err),
    }
}

fn cmd_video_info(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or("usage: rustmpeg-core video info <FILE.vvc|h266|ivf|apv>")?;
    match extension_lower(path).as_str() {
        "vvc" | "h266" | "266" => {
            let data = fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
            let aus = split_vvc_access_units(&data)?;
            let refs: Vec<&[u8]> = aus.iter().map(Vec::as_slice).collect();
            let mut dec = VvcDecoder::new();
            let frames = dec
                .decode_annexb_stream_vvc_frames(&refs)
                .map_err(|e| format!("VVC decode failed: {e}"))?;
            let first = frames.first().ok_or("VVC stream produced no frames")?;
            println!("codec vvc");
            println!("width {}", first.width);
            println!("height {}", first.height);
            println!("bit_depth {}", first.bit_depth);
            println!("chroma_format {:?}", first.chroma_format);
            println!("frames {}", frames.len());
            Ok(())
        }
        "ivf" => {
            let frames = decode_av2_ivf(path)?;
            let first = frames.first().ok_or("AV2 IVF stream produced no frames")?;
            println!("codec av2");
            println!("width {}", first.width);
            println!("height {}", first.height);
            println!("bit_depth {}", first.bit_depth);
            println!("layout {:?}", first.layout);
            println!("frames {}", frames.len());
            Ok(())
        }
        "apv" => {
            let data = fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
            let frames = ApvDecoder::new()
                .decode_raw_bitstream(&data)
                .map_err(|e| format!("APV decode failed: {e}"))?;
            let first = frames.first().ok_or("APV stream produced no frames")?;
            println!("codec apv");
            println!("width {}", first.width);
            println!("height {}", first.height);
            println!("bit_depth {}", first.bit_depth);
            println!("chroma_format {}", first.chroma_format);
            println!("frames {}", frames.len());
            Ok(())
        }
        ext => Err(format!(
            "unsupported video extension '.{ext}' (expected vvc, h266, ivf, apv)"
        )),
    }
}

fn cmd_video_decode(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("usage: rustmpeg-core video decode <IN.vvc|h266|ivf|apv> <OUT.y4m>".into());
    }
    let input = &args[0];
    let output = &args[1];
    match extension_lower(input).as_str() {
        "vvc" | "h266" | "266" => {
            let data = fs::read(input).map_err(|e| format!("cannot read {input}: {e}"))?;
            let aus = split_vvc_access_units(&data)?;
            let refs: Vec<&[u8]> = aus.iter().map(Vec::as_slice).collect();
            let mut dec = VvcDecoder::new();
            let frames = dec
                .decode_annexb_stream_vvc_frames(&refs)
                .map_err(|e| format!("VVC decode failed: {e}"))?;
            let first = frames.first().ok_or("VVC stream produced no frames")?;
            let layout = layout_from_vvc(first.chroma_format);
            let header = Y4mHeader {
                width: first.width as usize,
                height: first.height as usize,
                bit_depth: first.bit_depth,
                layout,
                ..Y4mHeader::default()
            };
            let out_file =
                File::create(output).map_err(|e| format!("cannot create {output}: {e}"))?;
            let mut writer = Y4mWriter::new(BufWriter::new(out_file), header)
                .map_err(|e| format!("Y4M writer init failed: {e}"))?;
            for frame in &frames {
                let mut raw = RawFrame::<u16>::new(
                    frame.width as usize,
                    frame.height as usize,
                    frame.bit_depth,
                    layout_from_vvc(frame.chroma_format),
                );
                raw.y.copy_from_slice(&frame.y.data);
                if frame.chroma_format.is_chroma_enabled() {
                    raw.u.copy_from_slice(&frame.u.data);
                    raw.v.copy_from_slice(&frame.v.data);
                }
                writer
                    .write_frame(&raw)
                    .map_err(|e| format!("Y4M write failed: {e}"))?;
            }
            writer
                .flush()
                .map_err(|e| format!("Y4M flush failed: {e}"))?;
            println!(
                "decoded {} VVC frame(s) ({}x{}, {}-bit) to {output}",
                frames.len(),
                first.width,
                first.height,
                first.bit_depth
            );
            Ok(())
        }
        "ivf" => {
            let frames = decode_av2_ivf(input)?;
            let first = frames.first().ok_or("AV2 IVF stream produced no frames")?;
            let header = Y4mHeader {
                width: first.width,
                height: first.height,
                bit_depth: first.bit_depth,
                layout: first.layout,
                ..Y4mHeader::default()
            };
            let out_file =
                File::create(output).map_err(|e| format!("cannot create {output}: {e}"))?;
            let mut writer = Y4mWriter::new(BufWriter::new(out_file), header)
                .map_err(|e| format!("Y4M writer init failed: {e}"))?;
            for frame in &frames {
                writer
                    .write_frame(frame)
                    .map_err(|e| format!("Y4M write failed: {e}"))?;
            }
            writer
                .flush()
                .map_err(|e| format!("Y4M flush failed: {e}"))?;
            println!(
                "decoded {} AV2 frame(s) ({}x{}, {}-bit) to {output}",
                frames.len(),
                first.width,
                first.height,
                first.bit_depth
            );
            Ok(())
        }
        "apv" => {
            let data = fs::read(input).map_err(|e| format!("cannot read {input}: {e}"))?;
            let frames = ApvDecoder::new()
                .decode_raw_bitstream(&data)
                .map_err(|e| format!("APV decode failed: {e}"))?;
            let first = frames.first().ok_or("APV stream produced no frames")?;
            let layout = match first.chroma_format {
                ApvChromaFormat::Mono => PixelLayout::I400,
                ApvChromaFormat::Yuv422 => PixelLayout::I422,
                ApvChromaFormat::Yuv444 | ApvChromaFormat::Yuv4444 => PixelLayout::I444,
            };
            let header = Y4mHeader {
                width: first.width as usize,
                height: first.height as usize,
                bit_depth: first.bit_depth,
                layout,
                ..Y4mHeader::default()
            };
            let out_file =
                File::create(output).map_err(|e| format!("cannot create {output}: {e}"))?;
            let mut writer = Y4mWriter::new(BufWriter::new(out_file), header)
                .map_err(|e| format!("Y4M writer init failed: {e}"))?;
            for frame in &frames {
                let mut raw = RawFrame::<u16>::new(
                    frame.width as usize,
                    frame.height as usize,
                    frame.bit_depth,
                    layout,
                );
                raw.y.copy_from_slice(&frame.planes[0]);
                if frame.planes.len() >= 3 {
                    raw.u.copy_from_slice(&frame.planes[1]);
                    raw.v.copy_from_slice(&frame.planes[2]);
                }
                writer
                    .write_frame(&raw)
                    .map_err(|e| format!("Y4M write failed: {e}"))?;
            }
            writer
                .flush()
                .map_err(|e| format!("Y4M flush failed: {e}"))?;
            println!(
                "decoded {} APV frame(s) ({}x{}, {}-bit) to {output}",
                frames.len(),
                first.width,
                first.height,
                first.bit_depth
            );
            Ok(())
        }
        ext => Err(format!(
            "unsupported video extension '.{ext}' (expected vvc, h266, ivf, apv)"
        )),
    }
}

fn cmd_video_encode(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: rustmpeg-core video encode <IN.y4m> <OUT.vvc|h266|ivf|apv> [--qp N]".into(),
        );
    }
    let input = &args[0];
    let output = &args[1];
    let mut qp: Option<u8> = None;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--qp" => {
                let val = args.get(i + 1).ok_or("--qp needs a value")?;
                qp = Some(val.parse().map_err(|_| format!("invalid qp: {val}"))?);
                i += 2;
            }
            other => return Err(format!("unknown video encode option '{other}'")),
        }
    }

    let in_file = File::open(input).map_err(|e| format!("cannot open {input}: {e}"))?;
    let mut reader =
        Y4mReader::new(BufReader::new(in_file)).map_err(|e| format!("Y4M read failed: {e}"))?;
    let hdr = reader.header.clone();
    let mut frames = Vec::new();
    while let Some(f) = reader
        .read_frame::<u16>()
        .map_err(|e| format!("Y4M frame read failed: {e}"))?
    {
        frames.push(f);
    }
    if frames.is_empty() {
        return Err("Y4M input contains no frames".into());
    }

    match extension_lower(output).as_str() {
        "vvc" | "h266" | "266" => {
            if hdr.layout != PixelLayout::I420 || hdr.bit_depth != 8 {
                return Err("VVC CLI encoder currently accepts 8-bit 4:2:0 Y4M".into());
            }
            let cfg = VvcEncoderConfig {
                width: hdr.width as u32,
                height: hdr.height as u32,
                qp: qp.unwrap_or(28),
            };
            let mut enc =
                VvcEncoder::new(cfg).map_err(|e| format!("VVC encoder init failed: {e}"))?;
            let mut out = Vec::new();
            for frame in &frames {
                let mut vf = VvcFrame::new(
                    hdr.width as u32,
                    hdr.height as u32,
                    8,
                    ChromaFormatIdc::Chroma420,
                );
                vf.y.data.copy_from_slice(&frame.y);
                vf.u.data.copy_from_slice(&frame.u);
                vf.v.data.copy_from_slice(&frame.v);
                let pkt = enc
                    .encode_vvc_frame(&vf)
                    .map_err(|e| format!("VVC encode failed: {e}"))?;
                out.extend_from_slice(&pkt.data);
            }
            fs::write(output, &out).map_err(|e| format!("cannot write {output}: {e}"))?;
            println!(
                "encoded {} frame(s) to VVC {output} ({} bytes)",
                frames.len(),
                out.len()
            );
            Ok(())
        }
        "ivf" => {
            let cfg = Av2EncoderConfig {
                width: hdr.width,
                height: hdr.height,
                bit_depth: hdr.bit_depth,
                layout: hdr.layout,
                base_qidx: u16::from(qp.unwrap_or(28)),
                ..Av2EncoderConfig::default()
            };
            let out_file =
                File::create(output).map_err(|e| format!("cannot create {output}: {e}"))?;
            let mut ivf = IvfWriter::new(
                BufWriter::new(out_file),
                hdr.width as u16,
                hdr.height as u16,
                hdr.framerate_num,
                hdr.framerate_den,
                frames.len() as u32,
            )
            .map_err(|e| format!("IVF writer init failed: {e}"))?;
            let mut packets = 0usize;
            if hdr.bit_depth <= 8 {
                let mut enc = Av2Encoder::<u8>::new(cfg)
                    .map_err(|e| format!("AV2 encoder init failed: {e}"))?;
                for (pts, frame) in frames.iter().enumerate() {
                    let mut f8 = RawFrame::<u8>::new(
                        frame.width,
                        frame.height,
                        frame.bit_depth,
                        frame.layout,
                    );
                    for (d, &s) in f8.y.iter_mut().zip(frame.y.iter()) {
                        *d = s.min(255) as u8;
                    }
                    for (d, &s) in f8.u.iter_mut().zip(frame.u.iter()) {
                        *d = s.min(255) as u8;
                    }
                    for (d, &s) in f8.v.iter_mut().zip(frame.v.iter()) {
                        *d = s.min(255) as u8;
                    }
                    let pkt = enc
                        .encode_raw_frame(&f8)
                        .map_err(|e| format!("AV2 encode failed: {e}"))?;
                    ivf.write_packet(pts as u64, &pkt.data)
                        .map_err(|e| format!("IVF write failed: {e}"))?;
                    packets += 1;
                }
            } else {
                let mut enc = Av2Encoder::<u16>::new(cfg)
                    .map_err(|e| format!("AV2 encoder init failed: {e}"))?;
                for (pts, frame) in frames.iter().enumerate() {
                    let pkt = enc
                        .encode_raw_frame(frame)
                        .map_err(|e| format!("AV2 encode failed: {e}"))?;
                    ivf.write_packet(pts as u64, &pkt.data)
                        .map_err(|e| format!("IVF write failed: {e}"))?;
                    packets += 1;
                }
            }
            ivf.flush().map_err(|e| format!("IVF flush failed: {e}"))?;
            println!(
                "encoded {} frame(s) ({packets} packet(s)) to AV2 IVF {output}",
                frames.len()
            );
            Ok(())
        }
        "apv" => {
            let chroma = match hdr.layout {
                PixelLayout::I400 => ApvChromaFormat::Mono,
                PixelLayout::I422 => ApvChromaFormat::Yuv422,
                PixelLayout::I444 => ApvChromaFormat::Yuv444,
                PixelLayout::I420 => {
                    return Err("APV supports 4:0:0, 4:2:2, and 4:4:4 (not 4:2:0)".into());
                }
            };
            let cfg = ApvConfig {
                qp: qp.unwrap_or(18),
                ..ApvConfig::default()
            };
            let enc = ApvEncoder::new(cfg).map_err(|e| format!("APV encoder init failed: {e}"))?;
            let mut out = Vec::new();
            for frame in &frames {
                let mut af =
                    ApvFrame::new(chroma, hdr.bit_depth, hdr.width as u32, hdr.height as u32)
                        .map_err(|e| format!("APV frame alloc failed: {e}"))?;
                af.planes[0].copy_from_slice(&frame.y);
                if af.planes.len() >= 3 {
                    af.planes[1].copy_from_slice(&frame.u);
                    af.planes[2].copy_from_slice(&frame.v);
                }
                let encoded = enc
                    .encode_raw_bitstream(&af)
                    .map_err(|e| format!("APV encode failed: {e}"))?;
                out.extend_from_slice(&encoded);
            }
            fs::write(output, &out).map_err(|e| format!("cannot write {output}: {e}"))?;
            println!(
                "encoded {} frame(s) to APV {output} ({} bytes)",
                frames.len(),
                out.len()
            );
            Ok(())
        }
        ext => Err(format!(
            "unsupported video extension '.{ext}' (expected vvc, h266, ivf, apv)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_cli_roundtrips_av2_and_vvc_through_y4m() {
        let dir = std::env::temp_dir().join(format!("rustmpeg-cli-video-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("temp dir");
        let y4m_in = dir.join("in.y4m");
        {
            let f = File::create(&y4m_in).expect("create y4m");
            let hdr = Y4mHeader {
                width: 64,
                height: 64,
                bit_depth: 8,
                layout: PixelLayout::I420,
                ..Y4mHeader::default()
            };
            let mut w = Y4mWriter::new(BufWriter::new(f), hdr).expect("y4m writer");
            let mut frame = RawFrame::<u16>::new(64, 64, 8, PixelLayout::I420);
            for (i, v) in frame.y.iter_mut().enumerate() {
                *v = ((i * 3) % 220 + 16) as u16;
            }
            frame.u.fill(128);
            frame.v.fill(128);
            w.write_frame(&frame).expect("write frame");
            w.flush().expect("flush");
        }

        // AV2 encode -> info -> decode
        let ivf = dir.join("out.ivf");
        let av2_y4m = dir.join("av2_dec.y4m");
        cmd_video(&[
            "encode".into(),
            y4m_in.display().to_string(),
            ivf.display().to_string(),
            "--qp".into(),
            "24".into(),
        ])
        .expect("av2 encode");
        cmd_video(&["info".into(), ivf.display().to_string()]).expect("av2 info");
        cmd_video(&[
            "decode".into(),
            ivf.display().to_string(),
            av2_y4m.display().to_string(),
        ])
        .expect("av2 decode");
        assert!(av2_y4m.metadata().expect("av2 y4m").len() > 0);

        // VVC encode -> info -> decode
        let vvc = dir.join("out.vvc");
        let vvc_y4m = dir.join("vvc_dec.y4m");
        cmd_video(&[
            "encode".into(),
            y4m_in.display().to_string(),
            vvc.display().to_string(),
            "--qp".into(),
            "24".into(),
        ])
        .expect("vvc encode");
        cmd_video(&["info".into(), vvc.display().to_string()]).expect("vvc info");
        cmd_video(&[
            "decode".into(),
            vvc.display().to_string(),
            vvc_y4m.display().to_string(),
        ])
        .expect("vvc decode");
        assert!(vvc_y4m.metadata().expect("vvc y4m").len() > 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
