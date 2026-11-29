// SPDX-License-Identifier: Apache-2.0

//! Generated EC upsampling syntax and supported-factor regressions.

use rustmpeg_image::jxl::bits::{BitReader, BitWriter};
use rustmpeg_image::jxl::headers::{
    BlendMode, BlendingInfo, ColourEncoding, EnumColourEncoding, FrameEncoding, FrameFlags,
    FrameHeader, FrameType, ImageHeader, ImageMetadata, Passes, RestorationFilter, SizeHeader, Toc,
};
use rustmpeg_image::jxl::modular::{ModularEncodeOptions, ModularGrid, encode_modular_subimage_v2};
use rustmpeg_image::jxl::vardct::LfChannelDequantization;
use rustmpeg_image::jxl::{
    BitDepthHeader, ExtraChannelInfo, ExtraChannelType, JxlDecoder, JxlError,
};

fn headers(
    dim_shift: u32,
    factor: u32,
    color_factor: u32,
    depth: bool,
) -> (ImageHeader, FrameHeader) {
    let bits = 8;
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
                ty: if depth {
                    ExtraChannelType::Depth
                } else {
                    ExtraChannelInfo::default().ty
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
        upsampling: color_factor,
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
    (header, frame)
}
fn fixture(dim_shift: u32, factor: u32, color_factor: u32, depth: bool) -> Vec<u8> {
    let (header, frame) = headers(dim_shift, factor, color_factor, depth);
    let (width, height) = (frame.width, frame.height);
    let mut color = ModularGrid::new(
        width.div_ceil(color_factor) as usize,
        height.div_ceil(color_factor) as usize,
    );
    color.data.fill(37);
    let mut alpha = ModularGrid::new(
        width.div_ceil(factor) as usize,
        height.div_ceil(factor) as usize,
    );
    alpha.data.fill(137);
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
            enable_palette: false,
            enable_squeeze: false,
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
fn accepted_ec_factor_matrix_decodes_constant_samples() {
    // These 60 combinations were also accepted by djxl 0.13.0 with jxll=10.
    for shift in 0..=3 {
        for raw in [1, 2, 4, 8] {
            let factor = raw << shift;
            if factor > 8 {
                continue;
            }
            for color_factor in [1, 2, 4, 8] {
                if color_factor > factor {
                    continue;
                }
                for depth in [false, true] {
                    let image = JxlDecoder::new().decode(&fixture(shift, factor, color_factor, depth))
                        .unwrap_or_else(|err| panic!("shift={shift} factor={factor} color={color_factor} depth={depth}: {err}"));
                    assert_eq!(image.extra_channel_info[0].dim_shift, shift);
                    let expected = if depth {
                        vec![37; 65 * 33]
                    } else {
                        [37, 137].repeat(65 * 33)
                    };
                    assert_eq!(image.frames[0].data, expected);
                    let expected_plane = (137.0f32 / 255.0).to_le_bytes().repeat(65 * 33);
                    assert_eq!(image.frames[0].extra_channels[0], expected_plane);
                }
            }
        }
    }
}

#[test]
fn frame_header_writer_rejects_ignored_or_truncated_fields() {
    let (header, frame) = headers(0, 1, 1, false);
    let mut invalid = frame.clone();
    invalid.have_crop = true;
    assert!(matches!(
        invalid.write(&mut BitWriter::new(), &header),
        Err(JxlError::Unsupported(_))
    ));
    invalid = frame.clone();
    invalid.passes.num_passes = 2;
    assert!(matches!(
        invalid.write(&mut BitWriter::new(), &header),
        Err(JxlError::Unsupported(_))
    ));
    invalid = frame.clone();
    invalid.ec_blending_info[0].mode = BlendMode::Add;
    assert!(matches!(
        invalid.write(&mut BitWriter::new(), &header),
        Err(JxlError::Unsupported(_))
    ));
    invalid = frame.clone();
    invalid.group_size_shift = 4;
    assert!(matches!(
        invalid.write(&mut BitWriter::new(), &header),
        Err(JxlError::InvalidConfig(_))
    ));
    invalid = frame.clone();
    invalid.ec_upsampling.clear();
    assert!(matches!(
        invalid.write(&mut BitWriter::new(), &header),
        Err(JxlError::InvalidConfig(_))
    ));
    invalid = frame.clone();
    invalid.flags = FrameFlags(FrameFlags::USE_LF_FRAME);
    invalid.upsampling = 2;
    assert!(matches!(
        invalid.write(&mut BitWriter::new(), &header),
        Err(JxlError::InvalidConfig(_))
    ));
    let mut writer = BitWriter::new();
    frame.write(&mut writer, &header).unwrap();
    let data = writer.into_bytes();
    let mut reader = BitReader::new(&data);
    assert_eq!(FrameHeader::parse(&mut reader, &header).unwrap(), frame);
    let mut bad_header = header.clone();
    bad_header.metadata.ec_info[0].dim_shift = 32;
    assert!(FrameHeader::parse(&mut BitReader::new(&data), &bad_header).is_err());
    assert!(
        bad_header.metadata.ec_info[0]
            .write(&mut BitWriter::new())
            .is_err()
    );
}
