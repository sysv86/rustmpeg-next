// SPDX-License-Identifier: Apache-2.0

//! Regression coverage for extra planes, frame timecodes and high-precision samples.

use rustmpeg_image::jxl::bits::BitWriter;
use rustmpeg_image::jxl::headers::{
    BlendingInfo, ColourEncoding, EnumColourEncoding, FrameEncoding, FrameFlags, FrameHeader,
    FrameType, ImageHeader, ImageMetadata, Passes, RestorationFilter, SizeHeader, Toc,
};
use rustmpeg_image::jxl::modular::{ModularEncodeOptions, ModularGrid, encode_modular_subimage_v2};
use rustmpeg_image::jxl::vardct::LfChannelDequantization;
use rustmpeg_image::jxl::{
    AnimationHeader, BitDepthHeader, ExtraChannelInfo, ExtraChannelType, JxlBitDepth,
    JxlColorEncoding, JxlConfig, JxlDecoder, JxlEncoder, JxlError, JxlFrame, JxlImage,
    JxlPixelLayout,
};

fn float_plane(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn spot_rendering_and_float_output_are_independent() {
    let bd = BitDepthHeader::IntegerSample { bits_per_sample: 8 };
    let header = ImageHeader {
        size: SizeHeader {
            width: 2,
            height: 1,
        },
        metadata: ImageMetadata {
            xyb_encoded: false,
            colour_encoding: ColourEncoding::Enum(EnumColourEncoding::srgb()),
            bit_depth: bd,
            ec_info: vec![ExtraChannelInfo {
                ty: ExtraChannelType::SpotColour {
                    red: 1.0,
                    green: 0.0,
                    blue: 0.0,
                    solidity: 0.5,
                },
                ..ExtraChannelInfo::default()
            }],
            ..ImageMetadata::default()
        },
    };
    let frame = FrameHeader {
        frame_type: FrameType::RegularFrame,
        encoding: FrameEncoding::Modular,
        flags: FrameFlags(FrameFlags::SKIP_ADAPTIVE_LF_SMOOTHING),
        do_ycbcr: false,
        jpeg_upsampling: [0; 3],
        upsampling: 1,
        ec_upsampling: vec![1],
        group_size_shift: 1,
        x_qm_scale: 2,
        b_qm_scale: 2,
        passes: Passes::default(),
        lf_level: 0,
        have_crop: false,
        x0: 0,
        y0: 0,
        width: 2,
        height: 1,
        blending_info: BlendingInfo::default(),
        ec_blending_info: vec![BlendingInfo::default()],
        duration: 0,
        timecode: 0,
        is_last: true,
        save_as_reference: 0,
        save_before_ct: false,
        name: String::new(),
        restoration_filter: RestorationFilter::disabled(),
        encoded_color_channels: 3,
        bit_depth: bd,
    };
    let grids = [[20, 40], [60, 80], [100, 120], [0, 255]].map(|values| {
        let mut grid = ModularGrid::new(2, 1);
        grid.data.copy_from_slice(&values);
        grid
    });
    let mut payload = BitWriter::new();
    LfChannelDequantization::default()
        .write(&mut payload)
        .unwrap();
    payload.write_bool(false);
    encode_modular_subimage_v2(
        &mut payload,
        &grids,
        &ModularEncodeOptions {
            use_rct_ycocg: false,
            ..ModularEncodeOptions::default()
        },
    )
    .unwrap();
    let payload = payload.into_bytes();
    let mut bw = BitWriter::new();
    header.write(&mut bw).unwrap();
    frame.write(&mut bw, &header).unwrap();
    Toc::write(&mut bw, &[payload.len() as u32]).unwrap();
    bw.write_aligned_bytes(&payload);
    let data = bw.into_bytes();

    let rendered = JxlDecoder::new().decode(&data).unwrap();
    let native = JxlDecoder::new()
        .with_render_spot_colors(false)
        .decode(&data)
        .unwrap();
    assert_eq!(rendered.frames[0].data, [20, 60, 100, 148, 40, 60]);
    assert_eq!(native.frames[0].data, [20, 60, 100, 40, 80, 120]);
    for render in [false, true] {
        let float = JxlDecoder::new()
            .with_float_output(true)
            .with_render_spot_colors(render)
            .decode(&data)
            .unwrap();
        assert_eq!(float.bit_depth, JxlBitDepth::Float32);
        assert_eq!(float.frames[0].bit_depth, JxlBitDepth::Float32);
        assert_eq!(
            float.frames[0].extra_channels,
            native.frames[0].extra_channels
        );
        let mut expected = [
            20.0 / 255.0,
            60.0 / 255.0,
            100.0 / 255.0,
            40.0 / 255.0,
            80.0 / 255.0,
            120.0 / 255.0,
        ];
        if render {
            expected[3] = 0.5 + 0.5 * expected[3];
            expected[4] *= 0.5;
            expected[5] *= 0.5;
        }
        let (samples, remainder) = float.frames[0].data.as_chunks::<4>();
        assert!(remainder.is_empty());
        assert_eq!(samples.len(), expected.len());
        for (&bytes, expected) in samples.iter().zip(expected) {
            let actual = f32::from_le_bytes(bytes);
            assert!((actual - expected).abs() < 1e-7);
        }
    }
}

#[test]
fn float_output_does_not_silently_lose_high_integer_precision() {
    let frame =
        JxlFrame::new_u32(2, 1, JxlPixelLayout::Gray, 31, &[2147483646, 2147483647]).unwrap();
    let image = JxlImage::from_single_frame(frame);
    let data = JxlEncoder::new(JxlConfig::lossless_v2())
        .encode(&image)
        .unwrap();
    assert!(matches!(
        JxlDecoder::new().with_float_output(true).decode(&data),
        Err(JxlError::Unsupported(_))
    ));
    assert_eq!(
        JxlDecoder::new().decode(&data).unwrap().frames[0].data,
        image.frames[0].data
    );
}

#[test]
fn additional_planes_associated_alpha_and_timecodes_roundtrip() {
    let mut frame = JxlFrame::new_u8(
        2,
        2,
        JxlPixelLayout::GrayAlpha,
        vec![0, 0, 5, 17, 32, 128, 200, 255],
    )
    .unwrap();
    frame.duration_ticks = 7;
    frame.timecode = Some(0x01020304);
    frame.extra_channels = vec![
        float_plane(&[0.0, 1.0, 512.0 / 1023.0, 1.0 / 1023.0]),
        float_plane(&[0.0, 17.0 / 255.0, 128.0 / 255.0, 1.0]),
        float_plane(&[0.0, 0.5, -0.25, 2.0]),
    ];
    let mut image = JxlImage::from_single_frame(frame.clone());
    frame.timecode = Some(0x01020305);
    image.frames.push(frame);
    image.animation = Some(AnimationHeader {
        tps_numerator: 1000,
        tps_denominator: 1,
        num_loops: 2,
        have_timecodes: true,
    });
    image.extra_channel_info = vec![
        ExtraChannelInfo {
            ty: ExtraChannelType::Depth,
            bit_depth: BitDepthHeader::IntegerSample {
                bits_per_sample: 10,
            },
            dim_shift: 0,
            name: "Depth".into(),
        },
        ExtraChannelInfo {
            ty: ExtraChannelType::Alpha {
                alpha_associated: true,
            },
            name: "Premultiplied".into(),
            ..ExtraChannelInfo::default()
        },
        ExtraChannelInfo {
            ty: ExtraChannelType::Thermal,
            bit_depth: BitDepthHeader::FloatSample {
                bits_per_sample: 32,
                exp_bits: 8,
            },
            dim_shift: 0,
            name: "Thermal".into(),
        },
    ];
    let encoder = JxlEncoder::new(JxlConfig::lossless_v2());
    let decoded = JxlDecoder::new()
        .decode(&encoder.encode(&image).unwrap())
        .unwrap();
    assert_eq!(decoded.extra_channel_info, image.extra_channel_info);
    assert_eq!(decoded.animation, image.animation);
    assert_eq!(decoded.frames, image.frames);
    let again = JxlDecoder::new()
        .decode(&encoder.encode(&decoded).unwrap())
        .unwrap();
    assert_eq!(again, decoded);

    image.frames[0].data[1] = 1;
    assert!(matches!(
        encoder.encode(&image),
        Err(JxlError::InvalidConfig(_))
    ));
    image.frames[0].data[1] = 0;
    image.frames[0].timecode = None;
    assert!(matches!(
        encoder.encode(&image),
        Err(JxlError::InvalidConfig(_))
    ));
}

#[test]
fn finite_binary32_extremes_are_preserved() {
    let values = [
        0.0f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1.0,
        -1.0,
        100.0,
        -100.0,
        f32::MAX,
        -f32::MAX,
    ];
    let mut frame = JxlFrame::new_u8(
        values.len() as u32,
        1,
        JxlPixelLayout::Gray,
        vec![0; values.len()],
    )
    .unwrap();
    frame.bit_depth = JxlBitDepth::Float32;
    frame.data = float_plane(&values);
    let mut image = JxlImage::from_single_frame(frame);
    image.color_encoding = JxlColorEncoding::LinearGray;
    for config in [JxlConfig::lossless(), JxlConfig::lossless_v2()] {
        let encoder = JxlEncoder::new(config);
        let decoded = JxlDecoder::new()
            .decode(&encoder.encode(&image).unwrap())
            .unwrap();
        assert_eq!(decoded.frames[0].data, image.frames[0].data);
    }
    image.frames[0].data[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert!(matches!(
        JxlEncoder::new(JxlConfig::lossless()).encode(&image),
        Err(JxlError::InvalidConfig(_))
    ));
}

fn generated_modular_fixture(bits: u32, dim_shift: u32, factor: u32, constant: bool) -> Vec<u8> {
    let width = 65;
    let height = 33;
    let bd = BitDepthHeader::IntegerSample {
        bits_per_sample: bits,
    };
    let header = ImageHeader {
        size: SizeHeader { width, height },
        metadata: ImageMetadata {
            xyb_encoded: false,
            colour_encoding: ColourEncoding::Enum(EnumColourEncoding::gray_srgb()),
            bit_depth: bd,
            modular_16bit_buffers: bits <= 14,
            ec_info: vec![ExtraChannelInfo {
                dim_shift,
                ..ExtraChannelInfo::default()
            }],
            ..ImageMetadata::default()
        },
    };
    let frame = FrameHeader {
        frame_type: FrameType::RegularFrame,
        encoding: FrameEncoding::Modular,
        flags: FrameFlags(FrameFlags::SKIP_ADAPTIVE_LF_SMOOTHING),
        do_ycbcr: false,
        jpeg_upsampling: [0; 3],
        upsampling: 1,
        ec_upsampling: vec![factor],
        group_size_shift: 1,
        x_qm_scale: 2,
        b_qm_scale: 2,
        passes: Passes::default(),
        lf_level: 0,
        have_crop: false,
        x0: 0,
        y0: 0,
        width,
        height,
        blending_info: BlendingInfo::default(),
        ec_blending_info: vec![BlendingInfo::default()],
        duration: 0,
        timecode: 0,
        is_last: true,
        save_as_reference: 0,
        save_before_ct: false,
        name: String::new(),
        restoration_filter: RestorationFilter::disabled(),
        encoded_color_channels: 1,
        bit_depth: bd,
    };
    let mut color = ModularGrid::new(width as usize, height as usize);
    color.data.fill(37);
    let mut alpha = ModularGrid::new(
        width.div_ceil(factor) as usize,
        height.div_ceil(factor) as usize,
    );
    for (i, a) in alpha.data.iter_mut().enumerate() {
        *a = if constant { 137 } else { (i as i32 * 31) % 256 };
    }
    let mut payload = BitWriter::new();
    LfChannelDequantization::default()
        .write(&mut payload)
        .unwrap();
    payload.write_bool(false);
    encode_modular_subimage_v2(
        &mut payload,
        &[color, alpha],
        &ModularEncodeOptions {
            use_rct_ycocg: false,
            ..ModularEncodeOptions::default()
        },
    )
    .unwrap();
    let payload = payload.into_bytes();
    let mut bw = BitWriter::new();
    header.write(&mut bw).unwrap();
    frame.write(&mut bw, &header).unwrap();
    Toc::write(&mut bw, &[payload.len() as u32]).unwrap();
    bw.write_aligned_bytes(&payload);
    bw.into_bytes()
}

#[test]
fn cumulative_extra_channel_factors_fail_closed() {
    for (dim_shift, factor) in [(1, 16), (2, 32), (3, 64), (6, 64)] {
        let fixture = generated_modular_fixture(8, dim_shift, factor, true);
        let image = JxlDecoder::new().decode(&fixture).unwrap();
        assert_eq!(image.extra_channel_info[0].dim_shift, dim_shift);
        assert_eq!(image.frames[0].data, [37, 137].repeat(65 * 33));
        assert_eq!(
            image.frames[0].extra_channels[0],
            float_plane(&vec![137.0 / 255.0; 65 * 33])
        );
        assert!(matches!(
            JxlEncoder::new(JxlConfig::lossless()).encode(&image),
            Err(JxlError::Unsupported(_))
        ));
        let nonconstant = generated_modular_fixture(8, dim_shift, factor, false);
        assert!(matches!(
            JxlDecoder::new().decode(&nonconstant),
            Err(JxlError::Unsupported(_))
        ));
    }
    let fixture = generated_modular_fixture(25, 0, 1, true);
    let decoded = JxlDecoder::new().decode(&fixture).unwrap();
    assert_eq!(decoded.bit_depth, JxlBitDepth::Uint32(25));
    let alpha = ((137u64 * ((1u64 << 25) - 1) + 127) / 255) as u32;
    assert_eq!(
        decoded.frames[0].data,
        integer_plane(&[37, alpha].repeat(65 * 33))
    );
    assert!(matches!(
        JxlDecoder::new().decode(&generated_modular_fixture(25, 1, 2, true)),
        Err(JxlError::Unsupported(_))
    ));
}

fn integer_plane(samples: &[u32]) -> Vec<u8> {
    samples.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn high_integer_nominal_samples_are_bit_exact() {
    use rustmpeg_image::jxl::container::parse_container;

    for bits in 17..=31 {
        let max = (1u32 << bits) - 1;
        let samples = [
            0,
            1,
            2,
            max / 2 - 1,
            max / 2,
            max / 2 + 1,
            max - 2,
            max - 1,
            max,
        ];
        for layout in [
            JxlPixelLayout::Gray,
            JxlPixelLayout::Rgb,
            JxlPixelLayout::Rgba,
        ] {
            let pixels: Vec<u32> = (0..17 * 3 * layout.channels())
                .map(|i| samples[i % samples.len()])
                .collect();
            let frame = JxlFrame::new_u32(17, 3, layout, bits, &pixels).unwrap();
            let image = JxlImage::from_single_frame(frame);
            for config in [JxlConfig::lossless(), JxlConfig::lossless_v2()] {
                let encoder = JxlEncoder::new(config);
                let bytes = encoder.encode(&image).unwrap();
                assert_eq!(parse_container(&bytes).unwrap().level, Some(10));
                let decoded = JxlDecoder::new().decode(&bytes).unwrap();
                assert_eq!(decoded.bit_depth, JxlBitDepth::Uint32(bits));
                assert_eq!(decoded.frames[0].data, integer_plane(&pixels));
                if layout.has_alpha() {
                    let alpha = pixels
                        .chunks_exact(layout.channels())
                        .map(|px| px[layout.channels() - 1])
                        .collect::<Vec<_>>();
                    assert_eq!(decoded.frames[0].extra_channels[0], integer_plane(&alpha));
                }
                let again = JxlDecoder::new()
                    .decode(&encoder.encode(&decoded).unwrap())
                    .unwrap();
                assert_eq!(again, decoded);
            }
        }
    }
}

#[test]
fn high_integer_multigroup_and_extra_planes() {
    let max = (1u32 << 31) - 1;
    let mut state = 0x6d2b79f5u32;
    let samples: Vec<u32> = (0..257 * 19)
        .map(|i| {
            if i % 2 == 0 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223) & max;
                state
            } else {
                state.saturating_add(1).min(max)
            }
        })
        .collect();
    let frame = JxlFrame::new_u32(257, 19, JxlPixelLayout::Gray, 31, &samples).unwrap();
    let encoder = JxlEncoder::new(JxlConfig::lossless_v2());
    let mut image = JxlImage::from_single_frame(frame);
    image.extra_channel_info.push(ExtraChannelInfo {
        ty: ExtraChannelType::Depth,
        bit_depth: BitDepthHeader::IntegerSample {
            bits_per_sample: 31,
        },
        dim_shift: 0,
        name: "Exact depth".into(),
    });
    image.frames[0].extra_channels.push(integer_plane(&samples));
    let decoded = JxlDecoder::new()
        .decode(&encoder.encode(&image).unwrap())
        .unwrap();
    assert_eq!(decoded.frames, image.frames);
    assert_eq!(decoded.extra_channel_info, image.extra_channel_info);
    let mut low = JxlImage::from_single_frame(
        JxlFrame::new_u8(257, 19, JxlPixelLayout::Gray, vec![37; samples.len()]).unwrap(),
    );
    low.extra_channel_info = image.extra_channel_info.clone();
    low.frames[0].extra_channels = image.frames[0].extra_channels.clone();
    let decoded = JxlDecoder::new()
        .decode(&encoder.encode(&low).unwrap())
        .unwrap();
    assert_eq!(decoded.bit_depth, JxlBitDepth::Uint8(8));
    assert_eq!(decoded.frames, low.frames);
    assert_eq!(decoded.extra_channel_info, low.extra_channel_info);

    image.frames[0].data[..4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        encoder.encode(&image),
        Err(JxlError::InvalidConfig(_))
    ));
    assert!(JxlFrame::new_u32(1, 1, JxlPixelLayout::Gray, 31, &[1 << 31]).is_err());
    assert!(JxlFrame::new_u32(1, 1, JxlPixelLayout::Gray, 32, &[0]).is_err());
}

#[test]
fn high_integer_mixed_alpha_and_display_conversion() {
    let max = (1u32 << 31) - 1;
    let a = ((17u64 * u64::from(max) + 127) / 255) as u32;
    let mut frame = JxlFrame::new_u32(
        3,
        1,
        JxlPixelLayout::GrayAlpha,
        31,
        &[0, 0, max / 2, a, max, max],
    )
    .unwrap();
    frame
        .extra_channels
        .push(float_plane(&[0.0, 17.0 / 255.0, 1.0]));
    let mut image = JxlImage::from_single_frame(frame);
    image.extra_channel_info.push(ExtraChannelInfo::default());
    let encoder = JxlEncoder::new(JxlConfig::lossless());
    let decoded = JxlDecoder::new()
        .decode(&encoder.encode(&image).unwrap())
        .unwrap();
    assert_eq!(decoded.frames, image.frames);
    assert_eq!(
        decoded.frames[0].to_rgba8(),
        vec![0, 0, 0, 0, 127, 127, 127, 17, 255, 255, 255, 255]
    );
    image.frames[0].data[12..16].copy_from_slice(&(a + 1).to_le_bytes());
    assert!(matches!(
        encoder.encode(&image),
        Err(JxlError::InvalidConfig(_))
    ));
}

#[test]
fn high_integer_rct_multigroup_rgb() {
    let max = (1u32 << 31) - 1;
    let (width, height) = (513, 257);
    let mut samples = Vec::with_capacity(width as usize * height as usize * 3);
    let mut state = 0x7255a3ddu32;
    for y in 0..height {
        for x in 0..width {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223) & max;
            let v = state;
            let rgb = match (x + y) % 5 {
                0 => [0, max, 0],
                1 => [max, 0, max],
                2 => [max, max - 1, max - 2],
                3 => [v, v.saturating_add(1).min(max), v.saturating_sub(1)],
                _ => [v, max - v, v / 2],
            };
            samples.extend_from_slice(&rgb);
        }
    }
    let image = JxlImage::from_single_frame(
        JxlFrame::new_u32(width, height, JxlPixelLayout::Rgb, 31, &samples).unwrap(),
    );
    let encoder = JxlEncoder::new(JxlConfig {
        use_rct: true,
        ..JxlConfig::lossless_v2()
    });
    let encoded = encoder.encode(&image).unwrap();
    let decoded = JxlDecoder::new().decode(&encoded).unwrap();
    assert_eq!(decoded.bit_depth, JxlBitDepth::Uint32(31));
    assert_eq!(decoded.frames[0].data, integer_plane(&samples));
    // Inspect the first pass-group stream to ensure RCT is actually signaled.
    let container = rustmpeg_image::jxl::container::parse_container(&encoded).unwrap();
    let mut br = rustmpeg_image::jxl::bits::BitReader::new(&container.codestream);
    let header = ImageHeader::parse(&mut br).unwrap();
    br.zero_pad_to_byte().unwrap();
    let frame = FrameHeader::parse(&mut br, &header).unwrap();
    let toc = Toc::parse(&mut br, &frame).unwrap();
    let payload = &container.codestream[br.bytes_read()..];
    let group = toc
        .section_bytes(
            payload,
            rustmpeg_image::jxl::headers::TocGroupKind::GroupPass {
                pass_idx: 0,
                group_idx: 0,
            },
        )
        .unwrap();
    let mh = rustmpeg_image::jxl::modular::ModularHeader::parse(
        &mut rustmpeg_image::jxl::bits::BitReader::new(group),
    )
    .unwrap();
    assert!(
        matches!(mh.transform.as_slice(), [rustmpeg_image::jxl::modular::TransformInfo::Rct(rct)] if rct.rct_type == 6)
    );
}

fn exact_transform_fixture(
    bits: u8,
    palette: bool,
    width: u32,
    height: u32,
) -> (JxlImage, JxlConfig) {
    let max = if !palette && bits == 31 {
        (1u32 << 27) - 1
    } else {
        (1u32 << bits) - 1
    };
    let mut samples = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let v = if palette {
                [0, 1, max / 2, max / 2 + 1, max - 1, max][((x + y) % 6) as usize]
            } else {
                // Odd edge samples and monotonic regions exercise the tendency formula.
                let scale = u64::from(max);
                let v = ((u64::from(x) * scale) / u64::from(width - 1)) as u32;
                if (y / 5) % 2 == 0 { v } else { max - v }
            };
            samples.extend_from_slice(&[v, max - v, v.saturating_add(1).min(max)]);
        }
    }
    let image = JxlImage::from_single_frame(
        JxlFrame::new_u32(width, height, JxlPixelLayout::Rgb, bits, &samples).unwrap(),
    );
    let config = JxlConfig {
        use_rct: false,
        enable_palette: palette,
        enable_squeeze: !palette,
        ..JxlConfig::lossless_v2()
    };
    (image, config)
}

fn first_modular_header(encoded: &[u8]) -> rustmpeg_image::jxl::modular::ModularHeader {
    use rustmpeg_image::jxl::{
        bits::BitReader, container::parse_container, headers::TocGroupKind, modular::ModularHeader,
    };
    let container = parse_container(encoded).unwrap();
    let mut br = BitReader::new(&container.codestream);
    let header = ImageHeader::parse(&mut br).unwrap();
    br.zero_pad_to_byte().unwrap();
    let frame = FrameHeader::parse(&mut br, &header).unwrap();
    let toc = Toc::parse(&mut br, &frame).unwrap();
    let payload = &container.codestream[br.bytes_read()..];
    if frame.num_groups() == 1 {
        let section = toc.section_bytes(payload, TocGroupKind::LfGlobal).unwrap();
        let mut reader = BitReader::new(section);
        LfChannelDequantization::parse(&mut reader).unwrap();
        assert!(!reader.read_bool().unwrap());
        ModularHeader::parse(&mut reader).unwrap()
    } else {
        let group = toc
            .section_bytes(
                payload,
                TocGroupKind::GroupPass {
                    pass_idx: 0,
                    group_idx: 0,
                },
            )
            .unwrap();
        ModularHeader::parse(&mut BitReader::new(group)).unwrap()
    }
}

#[test]
fn high_integer_explicit_palette_and_checked_squeeze_roundtrip() {
    use rustmpeg_image::jxl::modular::TransformInfo;
    for bits in [17, 24, 31] {
        for palette in [true, false] {
            for (width, height) in [(67, 33), (513, 257)] {
                let (image, config) = exact_transform_fixture(bits, palette, width, height);
                let encoder = JxlEncoder::new(config);
                let encoded = encoder.encode(&image).unwrap();
                let header = first_modular_header(&encoded);
                if palette {
                    assert!(
                        matches!(header.transform.as_slice(), [TransformInfo::Palette(p)] if p.nb_deltas == 0)
                    );
                } else {
                    assert!(
                        matches!(header.transform.as_slice(), [TransformInfo::Squeeze(s)] if s.sp.len() == 2)
                    );
                }
                let decoded = JxlDecoder::new().decode(&encoded).unwrap();
                assert_eq!(decoded.bit_depth, image.bit_depth);
                assert_eq!(decoded.frames[0].data, image.frames[0].data);
            }
        }
    }
}

#[test]
fn high_integer_squeeze_overflow_falls_back_without_precision_loss() {
    let max = (1u32 << 31) - 1;
    let (width, height) = (67, 33);
    let mut samples = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let v = ((u64::from(x) * u64::from(max)) / u64::from(width - 1)) as u32;
            samples.push(if (y / 5) % 2 == 0 { v } else { max - v });
        }
    }
    let image = JxlImage::from_single_frame(
        JxlFrame::new_u32(width, height, JxlPixelLayout::Gray, 31, &samples).unwrap(),
    );
    let encoder = JxlEncoder::new(JxlConfig {
        enable_palette: false,
        enable_squeeze: true,
        use_rct: false,
        ..JxlConfig::lossless_v2()
    });
    let bytes = encoder.encode(&image).unwrap();
    assert!(first_modular_header(&bytes).transform.is_empty());
    assert_eq!(
        JxlDecoder::new().decode(&bytes).unwrap().frames[0].data,
        image.frames[0].data
    );
}

#[test]
fn high_integer_palette_preserves_mixed_channel_depths() {
    let max = (1u32 << 31) - 1;
    let values = [0, 1, max / 2, max / 2 + 1, max - 1, max];
    let mut pixels = Vec::new();
    let mut alpha = Vec::new();
    let mut depth = Vec::new();
    for i in 0..(67 * 33) {
        let a = [0u32, 1, 255][i % 3];
        let d = [0u32, (1 << 17) - 1, (1 << 17) - 2][i % 3];
        let v = values[i % 6];
        let scaled = ((u64::from(a) * u64::from(max) + 127) / 255) as u32;
        pixels.extend_from_slice(&[v, scaled]);
        alpha.push(a as f32 / 255.0);
        depth.push(d);
    }
    let mut image = JxlImage::from_single_frame(
        JxlFrame::new_u32(67, 33, JxlPixelLayout::GrayAlpha, 31, &pixels).unwrap(),
    );
    image.extra_channel_info = vec![
        ExtraChannelInfo::default(),
        ExtraChannelInfo {
            ty: ExtraChannelType::Depth,
            bit_depth: BitDepthHeader::IntegerSample {
                bits_per_sample: 17,
            },
            dim_shift: 0,
            name: "Depth".into(),
        },
    ];
    image.frames[0].extra_channels = vec![float_plane(&alpha), integer_plane(&depth)];
    let encoder = JxlEncoder::new(JxlConfig::lossless_v2());
    let bytes = encoder.encode(&image).unwrap();
    assert!(matches!(
        first_modular_header(&bytes).transform.as_slice(),
        [rustmpeg_image::jxl::modular::TransformInfo::Palette(_)]
    ));
    let decoded = JxlDecoder::new().decode(&bytes).unwrap();
    assert_eq!(decoded.frames, image.frames);
    assert_eq!(decoded.extra_channel_info, image.extra_channel_info);
}

#[test]
fn vardct_associated_alpha_roundtrip() {
    let w = 32usize;
    let h = 24usize;
    let mut rgba = Vec::with_capacity(w * h * 4);
    let mut alpha_f = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let a = ((x * 8 + y * 4) % 256) as u8;
            let af = f32::from(a) / 255.0;
            let r = (200.0 * af).round() as u8;
            let g = (120.0 * af).round() as u8;
            let b = (60.0 * af).round() as u8;
            rgba.extend_from_slice(&[r, g, b, a]);
            alpha_f.push(af);
        }
    }
    let mut frame = JxlFrame::new_u8(w as u32, h as u32, JxlPixelLayout::Rgba, rgba).unwrap();
    frame.extra_channels = vec![float_plane(&alpha_f)];
    let mut image = JxlImage::from_single_frame(frame);
    image.extra_channel_info = vec![ExtraChannelInfo {
        ty: ExtraChannelType::Alpha {
            alpha_associated: true,
        },
        bit_depth: BitDepthHeader::IntegerSample { bits_per_sample: 8 },
        dim_shift: 0,
        name: "Alpha".into(),
    }];

    let encoded = JxlEncoder::new(JxlConfig::lossy_v2(90.0))
        .encode(&image)
        .unwrap();
    let decoded = JxlDecoder::new().decode(&encoded).unwrap();
    assert_eq!(decoded.extra_channel_info[0].alpha_associated(), Some(true));
    // Alpha plane is coded losslessly in VarDCT mode.
    assert_eq!(decoded.frames[0].extra_channels[0], float_plane(&alpha_f));
}

#[test]
fn modular_near_lossless_with_explicit_extra_channels() {
    let w = 24usize;
    let h = 16usize;
    let mut rgba = Vec::with_capacity(w * h * 4);
    let mut alpha_f = Vec::with_capacity(w * h);
    let mut depth_f = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let r = ((x * 11 + y * 5) % 256) as u8;
            let g = ((x * 7 + y * 13) % 256) as u8;
            let b = ((x * 3 + y * 17) % 256) as u8;
            let a = ((x * 9 + y * 6) % 256) as u8;
            let d = ((x * 5 + y * 11) % 256) as u8;
            rgba.extend_from_slice(&[r, g, b, a]);
            alpha_f.push(f32::from(a) / 255.0);
            depth_f.push(f32::from(d) / 255.0);
        }
    }
    let mut frame =
        JxlFrame::new_u8(w as u32, h as u32, JxlPixelLayout::Rgba, rgba.clone()).unwrap();
    frame.extra_channels = vec![float_plane(&alpha_f), float_plane(&depth_f)];
    let mut image = JxlImage::from_single_frame(frame);
    image.extra_channel_info = vec![
        ExtraChannelInfo::default(),
        ExtraChannelInfo {
            ty: ExtraChannelType::Depth,
            bit_depth: BitDepthHeader::IntegerSample { bits_per_sample: 8 },
            dim_shift: 0,
            name: "Depth".into(),
        },
    ];

    let cfg = JxlConfig {
        modular_max_error: 2,
        ..JxlConfig::lossless_v2()
    };
    let encoded = JxlEncoder::new(cfg).encode(&image).unwrap();
    let decoded = JxlDecoder::new().decode(&encoded).unwrap();
    assert_eq!(decoded.frames[0].extra_channels.len(), 2);
    for (orig, dec) in rgba.iter().zip(&decoded.frames[0].data) {
        assert!(orig.abs_diff(*dec) <= 3);
    }
}

#[test]
fn spot_color_extra_plane_roundtrip() {
    let w = 20usize;
    let h = 16usize;
    let mut rgb = Vec::with_capacity(w * h * 3);
    let mut spot = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            rgb.extend_from_slice(&[(x * 12) as u8, (y * 15) as u8, 80]);
            let s = if (6..14).contains(&x) && (4..12).contains(&y) {
                1.0f32
            } else {
                0.0f32
            };
            spot.push(s);
        }
    }
    let mut frame = JxlFrame::new_u8(w as u32, h as u32, JxlPixelLayout::Rgb, rgb.clone()).unwrap();
    frame.extra_channels = vec![float_plane(&spot)];
    let mut image = JxlImage::from_single_frame(frame);
    image.extra_channel_info = vec![ExtraChannelInfo {
        ty: ExtraChannelType::SpotColour {
            red: 0.9,
            green: 0.2,
            blue: 0.1,
            solidity: 0.8,
        },
        bit_depth: BitDepthHeader::IntegerSample { bits_per_sample: 8 },
        dim_shift: 0,
        name: "SpotRed".into(),
    }];

    let encoded = JxlEncoder::new(JxlConfig::lossless_v2())
        .encode(&image)
        .unwrap();
    let unrendered = JxlDecoder::new()
        .with_render_spot_colors(false)
        .decode(&encoded)
        .unwrap();
    assert_eq!(unrendered.frames[0].data, rgb);
    assert_eq!(unrendered.frames[0].extra_channels[0], float_plane(&spot));
    let rendered = JxlDecoder::new().decode(&encoded).unwrap();
    assert_ne!(rendered.frames[0].data, rgb);
}

#[test]
fn vardct_high_depth_uint32_roundtrip() {
    let w = 24usize;
    let h = 24usize;
    let bits = 20u8;
    let max = (1u32 << bits) - 1;
    let mut samples = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            samples.push(((x as u64 * u64::from(max)) / (w as u64 - 1)) as u32);
            samples.push(((y as u64 * u64::from(max)) / (h as u64 - 1)) as u32);
            samples.push(max / 2);
        }
    }
    let frame = JxlFrame::new_u32(w as u32, h as u32, JxlPixelLayout::Rgb, bits, &samples).unwrap();
    let image = JxlImage::from_single_frame(frame);
    let encoded = JxlEncoder::new(JxlConfig::lossy_v2(90.0))
        .encode(&image)
        .unwrap();
    let decoded = JxlDecoder::new().decode(&encoded).unwrap();
    assert_eq!(decoded.bit_depth, JxlBitDepth::Uint32(bits));
    let dec_samples: Vec<u32> = decoded.frames[0]
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    assert_eq!(dec_samples.len(), samples.len());
    let mae = samples
        .iter()
        .zip(&dec_samples)
        .map(|(&a, &b)| f64::from(a.abs_diff(b)))
        .sum::<f64>()
        / (samples.len() as f64 * f64::from(max));
    assert!(mae < 0.02, "normalized MAE {mae} too large for {bits}-bit");
}
