// SPDX-License-Identifier: Apache-2.0

//! Example: probe and decode a JPEG XL file (or an in-memory test bitstream)
//! into a `JxlImage` and a `rustmpeg_core::VideoFrame`.

use rustmpeg_image::jxl::{BitDepthHeader, ExtraChannelType, ImageHeader};
use rustmpeg_image::{
    JxlColorEncoding, JxlConfig, JxlDecoder, JxlEncoder, JxlError, JxlFrame, JxlImage,
    JxlPixelLayout,
};
use std::io::{self, Write};

fn depth_fields(depth: BitDepthHeader) -> (u32, u32) {
    match depth {
        BitDepthHeader::IntegerSample { bits_per_sample } => (bits_per_sample, 0),
        BitDepthHeader::FloatSample {
            bits_per_sample,
            exp_bits,
        } => (bits_per_sample, exp_bits),
    }
}

fn extra_type(ty: ExtraChannelType) -> &'static str {
    match ty {
        ExtraChannelType::Alpha { .. } => "Alpha",
        ExtraChannelType::Depth => "Depth",
        ExtraChannelType::SpotColour { .. } => "SpotColor",
        ExtraChannelType::SelectionMask => "SelectionMask",
        ExtraChannelType::Black => "Black",
        ExtraChannelType::Cfa { .. } => "CFA",
        ExtraChannelType::Thermal => "Thermal",
        ExtraChannelType::NonOptional => "NonOptional",
        ExtraChannelType::Optional => "Optional",
    }
}

fn write_manifest_metadata(
    dir: &std::path::Path,
    header: &ImageHeader,
    image: &JxlImage,
) -> io::Result<()> {
    let mut file = std::fs::File::create(dir.join("manifest.tsv"))?;
    let tone = &header.metadata.tone_mapping;
    writeln!(
        file,
        "tone\t{}\t{}\t{}\t{}",
        tone.intensity_target,
        tone.min_nits,
        u8::from(tone.relative_to_max_display),
        tone.linear_below
    )?;
    let (bits, exponent) = depth_fields(header.metadata.bit_depth);
    writeln!(file, "color\t{bits}\t{exponent}")?;
    for extra in &image.extra_channel_info {
        let (bits, exponent) = depth_fields(extra.bit_depth);
        writeln!(file, "extra\t{}\t{bits}\t{exponent}", extra_type(extra.ty))?;
    }
    if let Some(animation) = &image.animation {
        writeln!(
            file,
            "ticks\t{}\t{}",
            animation.tps_numerator, animation.tps_denominator
        )?;
    }
    for frame in &image.frames {
        write!(file, "frame\t{}\t", frame.duration_ticks)?;
        for byte in frame.name.as_bytes() {
            write!(file, "{byte:02x}")?;
        }
        writeln!(file)?;
    }
    Ok(())
}

fn main() -> Result<(), JxlError> {
    let mut args = std::env::args().skip(1).peekable();
    let mut native = false;
    let mut float_output = false;
    let mut render_spot_colors = true;
    while let Some(arg) = args.peek() {
        match arg.as_str() {
            "--native" => native = true,
            "--float" => float_output = true,
            "--no-spot" => render_spot_colors = false,
            _ => break,
        }
        args.next();
    }
    let input_bytes = if let Some(path) = args.next() {
        std::fs::read(&path)
            .map_err(|_| JxlError::InvalidConfig("failed to read input JXL file"))?
    } else {
        let width = 32u32;
        let height = 32u32;
        let mut rgb = Vec::with_capacity((width * height * 3) as usize);
        for y in 0..height {
            for x in 0..width {
                rgb.push((x * 8) as u8);
                rgb.push((y * 8) as u8);
                rgb.push(((x ^ y) * 8) as u8);
            }
        }
        let frame = JxlFrame::new_u8(width, height, JxlPixelLayout::Rgb, rgb)?;
        let image = JxlImage::from_single_frame(frame);
        JxlEncoder::new(JxlConfig::lossless()).encode(&image)?
    };

    let decoder = JxlDecoder::new()
        .with_apply_icc(!native)
        .with_float_output(float_output)
        .with_render_spot_colors(render_spot_colors);
    let (container, header) = decoder.probe(&input_bytes)?;
    println!(
        "Probed JXL: {:?}, {}x{}, xyb_encoded={}, extra_channels={}",
        container.kind,
        header.width_with_orientation(),
        header.height_with_orientation(),
        header.metadata.xyb_encoded,
        header.metadata.ec_info.len(),
    );

    let decoded = decoder.decode(&input_bytes)?;
    if let Some(raw_out) = args.next() {
        std::fs::write(&raw_out, &decoded.frames[0].data)
            .map_err(|_| JxlError::InvalidConfig("failed to write raw pixels"))?;
    }
    // Optional metadata directory for independent container comparisons.
    if let Some(dir) = args.next() {
        let dir = std::path::Path::new(&dir);
        std::fs::create_dir_all(dir)
            .map_err(|_| JxlError::InvalidConfig("failed to create metadata directory"))?;
        for (name, payload) in [("exif.bin", &decoded.exif), ("xmp.xml", &decoded.xmp)] {
            if let Some(payload) = payload {
                std::fs::write(dir.join(name), payload)
                    .map_err(|_| JxlError::InvalidConfig("failed to write metadata"))?;
            }
        }
        if let JxlColorEncoding::Icc(profile) = &decoded.color_encoding {
            std::fs::write(dir.join("profile.icc"), profile)
                .map_err(|_| JxlError::InvalidConfig("failed to write ICC profile"))?;
        }
        write_manifest_metadata(dir, &header, &decoded)
            .map_err(|_| JxlError::InvalidConfig("failed to write manifest metadata"))?;
    }
    // Export every visible frame independently for animation oracle comparisons.
    if let Some(dir) = args.next() {
        let dir = std::path::Path::new(&dir);
        std::fs::create_dir_all(dir)
            .map_err(|_| JxlError::InvalidConfig("failed to create frame directory"))?;
        for (index, frame) in decoded.frames.iter().enumerate() {
            std::fs::write(dir.join(format!("frame-{index}.raw")), &frame.data)
                .map_err(|_| JxlError::InvalidConfig("failed to write frame pixels"))?;
            if native || float_output {
                for (channel, data) in frame.extra_channels.iter().enumerate() {
                    std::fs::write(dir.join(format!("extra-{index}-{channel}.raw")), data)
                        .map_err(|_| JxlError::InvalidConfig("failed to write extra channel"))?;
                }
            }
        }
    }
    if native {
        println!(
            "Decoded {} native frame(s); ICC retained when present",
            decoded.frames.len()
        );
        return Ok(());
    }
    let video_frame = decoded.frames[0].to_video_frame()?;
    println!(
        "Decoded {} frame(s); frame[0] -> VideoFrame {:?} {}x{} ({} bytes in plane 0)",
        decoded.frames.len(),
        video_frame.format,
        video_frame.width,
        video_frame.height,
        video_frame.planes[0].data.len(),
    );

    Ok(())
}
