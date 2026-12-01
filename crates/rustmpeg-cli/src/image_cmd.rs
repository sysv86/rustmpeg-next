// SPDX-License-Identifier: Apache-2.0
//! Image codec CLI commands (`image info|encode|decode`) powered by `rustmpeg-image`.

use std::fs;
use std::path::Path;

use rustmpeg_image::{
    ExrCompression, ExrConfig, ExrDecoder, ExrEncoder, JxlConfig, JxlDecoder, JxlEncoder,
    PnmFormat, PnmImage, RenderConfig, ToneMapOperator, decode_pnm, encode_pnm,
    encode_pnm_with_format, render_exr_to_pnm,
};

pub fn cmd_image(args: &[String]) -> Result<(), String> {
    let sub = args
        .first()
        .ok_or("usage: rustmpeg-core image <info|encode|decode> ...")?;
    match sub.as_str() {
        "info" => cmd_info(&args[1..]),
        "encode" => cmd_encode(&args[1..]),
        "decode" => cmd_decode(&args[1..]),
        other => Err(format!(
            "unknown image subcommand '{other}'; expected info, encode, or decode"
        )),
    }
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or("usage: rustmpeg-core image info <file.jxl|file.exr|file.ppm|file.pgm|file.pam>")?;
    let data = fs::read(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    match detect_kind(path, &data) {
        Some("jxl") => {
            let (container, header) = JxlDecoder::new()
                .probe(&data)
                .map_err(|e| format!("JXL probe failed: {e}"))?;
            println!("format jxl");
            println!("container {:?}", container.kind);
            println!("width {}", header.width_with_orientation());
            println!("height {}", header.height_with_orientation());
            println!("xyb_encoded {}", header.metadata.xyb_encoded);
            println!("extra_channels {}", header.metadata.ec_info.len());
            Ok(())
        }
        Some("exr") => {
            let headers = ExrDecoder::new(ExrConfig::default())
                .decode_headers(&data)
                .map_err(|e| format!("EXR probe failed: {e}"))?;
            println!("format exr");
            println!("parts {}", headers.parts.len());
            if let Some(p0) = headers.parts.first() {
                println!("width {}", p0.data_window.width());
                println!("height {}", p0.data_window.height());
                println!("compression {:?}", p0.compression);
                println!("channels {}", p0.channels.len());
            }
            Ok(())
        }
        Some("pnm") => {
            let img = decode_pnm(&data).map_err(|e| format!("PNM probe failed: {e}"))?;
            println!("format {:?}", img.canonical_format());
            println!("width {}", img.width);
            println!("height {}", img.height);
            println!("layout {:?}", img.layout);
            println!("maxval {}", img.maxval);
            Ok(())
        }
        _ => Err(format!("unrecognized image format for '{path}'")),
    }
}

fn cmd_encode(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: rustmpeg-core image encode <in.ppm|in.pgm|in.pam|in.exr|in.jxl> <out.jxl|out.exr> [--quality 90|--lossless] [--compression zip|piz|dwaa|dwab|htj2k256|htj2k32|zstd] [--exposure 0.0] [--tonemap aces|reinhard|clip] [--16bit]".into(),
        );
    }
    let input_path = &args[0];
    let output_path = &args[1];
    let mut quality: Option<f32> = None;
    let mut lossless = false;
    let mut compression = ExrCompression::Zip;
    let mut render_cfg = RenderConfig::default();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--lossless" => {
                lossless = true;
                i += 1;
            }
            "--16bit" => {
                render_cfg.output_16bit = true;
                i += 1;
            }
            "--quality" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--quality requires a value in 1..=100")?;
                quality = Some(
                    v.parse::<f32>()
                        .map_err(|_| format!("invalid --quality '{v}'"))?,
                );
                i += 2;
            }
            "--compression" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--compression requires a codec name")?;
                compression = parse_exr_compression(v)?;
                i += 2;
            }
            "--exposure" => {
                let v = args.get(i + 1).ok_or("--exposure requires stops value")?;
                render_cfg.exposure_stops = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --exposure '{v}'"))?;
                i += 2;
            }
            "--tonemap" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--tonemap requires aces|reinhard|clip")?;
                render_cfg.tone_map = parse_tonemap(v)?;
                i += 2;
            }
            other => return Err(format!("unknown image encode option '{other}'")),
        }
    }

    let in_bytes =
        fs::read(input_path).map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let pnm = load_as_pnm(input_path, &in_bytes, &render_cfg)?;

    let out_ext = ext_lower(output_path);
    let encoded = match out_ext.as_str() {
        "jxl" => {
            let jxl_img = pnm
                .to_jxl_image()
                .map_err(|e| format!("failed to convert input to JXL frame: {e}"))?;
            let cfg = if lossless || quality.is_none() {
                JxlConfig::lossless_v2()
            } else {
                JxlConfig::lossy_v2(quality.unwrap_or(90.0))
            };
            JxlEncoder::new(cfg)
                .encode(&jxl_img)
                .map_err(|e| format!("JXL encode failed: {e}"))?
        }
        "exr" => {
            let exr = pnm
                .to_exr_image(compression)
                .map_err(|e| format!("failed to convert input to OpenEXR: {e}"))?;
            ExrEncoder::new(ExrConfig::with_compression(compression))
                .encode(&exr)
                .map_err(|e| format!("OpenEXR encode failed: {e}"))?
        }
        _ => {
            return Err(format!(
                "unsupported output extension '.{out_ext}'; expected .jxl or .exr"
            ));
        }
    };

    fs::write(output_path, &encoded)
        .map_err(|e| format!("failed to write '{output_path}': {e}"))?;
    println!(
        "encoded {}x{} {:?} -> {} ({} bytes)",
        pnm.width,
        pnm.height,
        pnm.layout,
        output_path,
        encoded.len()
    );
    Ok(())
}

fn cmd_decode(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: rustmpeg-core image decode <in.jxl|in.exr> <out.ppm|out.pgm|out.pam> [--exposure 0.0] [--tonemap aces|reinhard|clip] [--16bit]".into(),
        );
    }
    let input_path = &args[0];
    let output_path = &args[1];
    let mut render_cfg = RenderConfig::default();

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--16bit" => {
                render_cfg.output_16bit = true;
                i += 1;
            }
            "--exposure" => {
                let v = args.get(i + 1).ok_or("--exposure requires stops value")?;
                render_cfg.exposure_stops = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --exposure '{v}'"))?;
                i += 2;
            }
            "--tonemap" => {
                let v = args
                    .get(i + 1)
                    .ok_or("--tonemap requires aces|reinhard|clip")?;
                render_cfg.tone_map = parse_tonemap(v)?;
                i += 2;
            }
            other => return Err(format!("unknown image decode option '{other}'")),
        }
    }

    let in_bytes =
        fs::read(input_path).map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let pnm = load_as_pnm(input_path, &in_bytes, &render_cfg)?;
    let out_bytes = match ext_lower(output_path).as_str() {
        "pgm" => encode_pnm_with_format(&pnm, PnmFormat::Pgm),
        "ppm" => encode_pnm_with_format(&pnm, PnmFormat::Ppm),
        "pam" => encode_pnm_with_format(&pnm, PnmFormat::Pam),
        _ => encode_pnm(&pnm),
    }
    .map_err(|e| format!("PNM encode failed: {e}"))?;

    fs::write(output_path, &out_bytes)
        .map_err(|e| format!("failed to write '{output_path}': {e}"))?;
    println!(
        "decoded {}x{} {:?} (maxval={}) -> {} ({} bytes)",
        pnm.width,
        pnm.height,
        pnm.layout,
        pnm.maxval,
        output_path,
        out_bytes.len()
    );
    Ok(())
}

fn load_as_pnm(path: &str, data: &[u8], render_cfg: &RenderConfig) -> Result<PnmImage, String> {
    match detect_kind(path, data) {
        Some("jxl") => {
            let decoded = JxlDecoder::new()
                .decode(data)
                .map_err(|e| format!("JXL decode failed: {e}"))?;
            let frame = decoded
                .frames
                .first()
                .ok_or("decoded JXL contains no frames")?;
            PnmImage::from_jxl_frame(frame).map_err(|e| format!("JXL->PNM conversion failed: {e}"))
        }
        Some("exr") => {
            let exr = ExrDecoder::new(ExrConfig::default())
                .decode(data)
                .map_err(|e| format!("OpenEXR decode failed: {e}"))?;
            render_exr_to_pnm(&exr, render_cfg).map_err(|e| format!("OpenEXR render failed: {e}"))
        }
        Some("pnm") => decode_pnm(data).map_err(|e| format!("PNM decode failed: {e}")),
        _ => Err(format!("unrecognized image format for '{path}'")),
    }
}

fn detect_kind(path: &str, data: &[u8]) -> Option<&'static str> {
    if data.starts_with(&[0xFF, 0x0A])
        || (data.len() >= 12 && &data[0..12] == b"\x00\x00\x00\x0CJXL \x0D\x0A\x87\x0A")
    {
        return Some("jxl");
    }
    if data.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
        return Some("exr");
    }
    if data.len() >= 2 && data[0] == b'P' && matches!(data[1], b'5'..=b'7') {
        return Some("pnm");
    }
    match ext_lower(path).as_str() {
        "jxl" => Some("jxl"),
        "exr" => Some("exr"),
        "ppm" | "pgm" | "pam" | "pnm" => Some("pnm"),
        _ => None,
    }
}

fn ext_lower(path: &str) -> String {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

fn parse_tonemap(s: &str) -> Result<ToneMapOperator, String> {
    match s.to_ascii_lowercase().as_str() {
        "aces" | "aces-filmic" => Ok(ToneMapOperator::AcesFilmic),
        "reinhard" => Ok(ToneMapOperator::Reinhard),
        "clip" => Ok(ToneMapOperator::Clip),
        other => Err(format!("unknown tonemap operator '{other}'")),
    }
}

fn parse_exr_compression(s: &str) -> Result<ExrCompression, String> {
    match s.to_ascii_lowercase().as_str() {
        "none" => Ok(ExrCompression::None),
        "rle" => Ok(ExrCompression::Rle),
        "zips" => Ok(ExrCompression::Zips),
        "zip" => Ok(ExrCompression::Zip),
        "piz" => Ok(ExrCompression::Piz),
        "pxr24" => Ok(ExrCompression::Pxr24),
        "b44" => Ok(ExrCompression::B44),
        "b44a" => Ok(ExrCompression::B44a),
        "dwaa" => Ok(ExrCompression::Dwaa),
        "dwab" => Ok(ExrCompression::Dwab),
        "htj2k256" => Ok(ExrCompression::Htj2k256),
        "htj2k32" => Ok(ExrCompression::Htj2k32),
        "zstd" => Ok(ExrCompression::Zstd),
        other => Err(format!("unknown OpenEXR compression '{other}'")),
    }
}
