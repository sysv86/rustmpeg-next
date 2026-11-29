// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
// Copyright (c) Wonwoo Choi (jxl-oxide, MIT OR Apache-2.0)
// Copyright (c) the JPEG XL Project Authors (libjxl, BSD-3-Clause)
// Copyright 2026 The rustmpeg-next Contributors
// Portions derived from jxl-oxide (Apache-2.0) and libjxl (BSD-3-Clause); see THIRD_PARTY.md.

//! JPEG XL v2 image and animation decoder (ISO/IEC 18181-1 & 18181-2).

use std::num::Wrapping;

use rustmpeg_core::{
    Buffer, ColorDescription, ColorPrimaries, ColorRange, MatrixCoefficients, PixelFormat, Plane,
    TransferFunction, VideoFrame,
};

use crate::cms::{CmsProfile, CmsRenderingIntent, CmsTransform};

use super::bits::{BitReader, unpack_signed};
use super::container::{ParsedContainer, parse_container};
use super::entropy::EntropyDecoder;
use super::headers::{
    BitDepthHeader, BlendMode, ColourEncoding, ColourSpace, EdgePreservingFilter, ExtraChannelInfo,
    ExtraChannelType, FrameEncoding, FrameHeader, FrameType, GaborFilter, ImageHeader,
    ImageMetadata, Primaries, RenderingIntent, Toc, TocGroupKind, TransferFunctionHeader,
    WhitePoint, read_icc,
};
use super::modular::{ChannelShift, GlobalModularState, ModularChannelInfo, ModularGrid};
use super::vardct::{
    DecodedLfGroup, FloatGrid, HfBlockContext, HfGlobal, LfChannelCorrelation,
    LfChannelDequantization, Quantizer, apply_epf, apply_gaborish, decode_hf_pass_group,
    reconstruct_vardct_xyb_with_lf_frame, xyb_to_target_rgb,
};
use super::{JxlBitDepth, JxlColorEncoding, JxlError, JxlFrame, JxlImage, JxlPixelLayout};

/// Maximum number of frames decoded from a single JXL codestream.
const MAX_JXL_FRAMES: usize = 65_536;

/// Maximum total float sample count (`width * height * channels`) per canvas or frame.
const MAX_PIXEL_SAMPLE_BUDGET: u64 = 256 * 1024 * 1024;

/// Maximum retained pixel buffer size across visible animation frames.
const MAX_OUTPUT_BYTES: usize = 512 * 1024 * 1024;

/// Small alpha floor used when unpremultiplying associated alpha before CMS transforms.
const SMALL_ALPHA: f32 = 1.0 / ((1u32 << 26) as f32);

/// Per-slot reference frame storage (`channels` holds 3 color channels + extra channels).
#[derive(Debug, Clone)]
struct RefFrame {
    channels: Vec<FloatGrid>,
    is_in_xyb: bool,
}

/// JPEG XL v2 decoder supporting both bare codestreams and ISO/IEC 18181-2 containers,
/// Modular (lossless/XYB/YCbCr) and VarDCT (lossy) frames, `Patches`, `Splines`, `Noise`,
/// hierarchical `LfFrame`s, 8/16/32-bit depths, extra channels, ICCv4 color management via
/// `moxcms`, and multi-frame animations.
#[derive(Debug, Clone)]
pub struct JxlDecoder {
    /// Whether to apply embedded ICC profiles via `moxcms` when converting to sRGB output.
    pub apply_icc: bool,
    /// Whether to composite spot colors onto the output color channels.
    pub render_spot_colors: bool,
    /// Whether to retain reconstructed color and alpha samples as Float32 instead of quantizing.
    pub float_output: bool,
}

impl Default for JxlDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl JxlDecoder {
    /// Creates a decoder with ICC and spot rendering enabled and native sample storage.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            apply_icc: true,
            render_spot_colors: true,
            float_output: false,
        }
    }

    /// Configures whether embedded ICC profiles should be applied using `moxcms`.
    #[must_use]
    pub const fn with_apply_icc(mut self, apply_icc: bool) -> Self {
        self.apply_icc = apply_icc;
        self
    }

    /// Configures spot color rendering. Disabling it preserves the uncomposited
    /// color samples and the separate spot planes for further processing.
    #[must_use]
    pub const fn with_render_spot_colors(mut self, render: bool) -> Self {
        self.render_spot_colors = render;
        self
    }

    /// Configures unquantized Float32 output, including values outside [0, 1].
    /// Streams requiring exact integer storage above 16 bits are rejected in this
    /// mode; use the default storage to preserve their nominal samples.
    #[must_use]
    pub const fn with_float_output(mut self, enabled: bool) -> Self {
        self.float_output = enabled;
        self
    }

    /// Parses only the container and [`ImageHeader`] without decoding frame pixel data.
    pub fn probe<'a>(
        &self,
        data: &'a [u8],
    ) -> Result<(ParsedContainer<'a>, ImageHeader), JxlError> {
        let parsed = parse_container(data)?;
        let mut br = BitReader::new(&parsed.codestream);
        let header = ImageHeader::parse(&mut br)?;
        Ok((parsed, header))
    }

    /// Decodes a complete JPEG XL image or animation from `data`.
    pub fn decode(&self, data: &[u8]) -> Result<JxlImage, JxlError> {
        let parsed = parse_container(data)?;
        let codestream = &parsed.codestream;
        let mut br = BitReader::new(codestream);
        let image_header = ImageHeader::parse(&mut br)?;

        let icc_profile = if image_header.metadata.colour_encoding.want_icc() {
            Some(read_icc(&mut br)?)
        } else {
            None
        };

        let width = image_header.width_with_orientation();
        let height = image_header.height_with_orientation();
        let unoriented_w = image_header.size.width as usize;
        let unoriented_h = image_header.size.height as usize;

        let is_gray = image_header.metadata.grayscale();
        let has_alpha = image_header.metadata.ec_info.iter().any(|ec| ec.is_alpha());
        let alpha_ec_idx = image_header
            .metadata
            .ec_info
            .iter()
            .position(|ec| ec.is_alpha());
        let alpha_associated = alpha_ec_idx
            .and_then(|idx| image_header.metadata.ec_info[idx].alpha_associated())
            .unwrap_or(false);

        let mut cmyk_black = None;
        let cms_profile = if (self.apply_icc || image_header.metadata.xyb_encoded)
            && let Some(ref bytes) = icc_profile
        {
            let profile = CmsProfile::from_icc(bytes)?;
            if profile.channels() == 4 && !is_gray {
                let mut black_channels = image_header
                    .metadata
                    .ec_info
                    .iter()
                    .enumerate()
                    .filter(|(_, ec)| matches!(ec.ty, ExtraChannelType::Black));
                let (index, _) = black_channels.next().ok_or(JxlError::InvalidBitstream(
                    "CMYK ICC profile requires a Black extra channel",
                ))?;
                if black_channels.next().is_some() {
                    return Err(JxlError::InvalidBitstream(
                        "ambiguous CMYK Black extra channels",
                    ));
                }
                if image_header.metadata.xyb_encoded
                    || alpha_associated
                    || image_header
                        .metadata
                        .ec_info
                        .iter()
                        .any(|ec| matches!(ec.ty, ExtraChannelType::SpotColour { .. }))
                {
                    return Err(JxlError::Unsupported(
                        "CMYK ICC rendering with XYB, associated alpha or spot colors",
                    ));
                }
                cmyk_black = Some(index);
            } else if profile.channels() != if is_gray { 1 } else { 3 } {
                return Err(JxlError::InvalidBitstream(
                    "ICC profile color channel count mismatch",
                ));
            }
            Some(profile)
        } else {
            None
        };

        let total_ch = 3usize
            .checked_add(image_header.metadata.ec_info.len())
            .ok_or(JxlError::LimitExceeded("channel count overflow"))?;
        validate_sample_budget(unoriented_w, unoriented_h, total_ch)?;

        let exact_integer = requires_exact_integer(&image_header.metadata);
        if exact_integer && self.float_output {
            return Err(JxlError::Unsupported(
                "Float32 output for high-depth integer channels",
            ));
        }
        if exact_integer && (cms_profile.is_some() || image_header.metadata.preview.is_some()) {
            return Err(JxlError::Unsupported(
                "high-depth integer ICC conversion or preview",
            ));
        }

        let mut visible_frames_num = 0usize;
        let mut invisible_frames_num = 0usize;

        // Preview frame (if present) precedes regular frames and is byte-aligned.
        if let Some(ref preview) = image_header.metadata.preview {
            br.zero_pad_to_byte()?;
            let mut preview_header = image_header.clone();
            preview_header.size.width = preview.width;
            preview_header.size.height = preview.height;
            preview_header.metadata.preview = None;
            validate_sample_budget(preview.width as usize, preview.height as usize, total_ch)?;
            let mut preview_refs: [Option<RefFrame>; 4] = [None, None, None, None];
            let mut preview_lfs: [Option<[FloatGrid; 3]>; 4] = [None, None, None, None];
            let _ = decode_one_frame_internal(
                &mut br,
                codestream,
                &preview_header,
                &mut preview_refs,
                &mut preview_lfs,
                &mut visible_frames_num,
                &mut invisible_frames_num,
                true,
            )?;
        }

        let layout = match (is_gray, has_alpha) {
            (true, false) => JxlPixelLayout::Gray,
            (true, true) => JxlPixelLayout::GrayAlpha,
            (false, false) => JxlPixelLayout::Rgb,
            (false, true) => JxlPixelLayout::Rgba,
        };

        let alpha_depth = alpha_ec_idx.map(|i| image_header.metadata.ec_info[i].bit_depth);
        let color_depth = image_header.metadata.bit_depth;
        let bits = if exact_integer {
            let BitDepthHeader::IntegerSample { bits_per_sample } = color_depth else {
                return Err(JxlError::Unsupported(
                    "high-depth integer extra channels with floating color",
                ));
            };
            if image_header
                .metadata
                .ec_info
                .iter()
                .any(|ec| matches!(ec.bit_depth, BitDepthHeader::FloatSample { .. }))
                || alpha_depth.is_some_and(|d| d.bits_per_sample() > bits_per_sample)
            {
                return Err(JxlError::Unsupported(
                    "high-depth integer channels with floating or higher-depth interleaved alpha",
                ));
            }
            bits_per_sample
        } else {
            alpha_depth.map_or(color_depth.bits_per_sample(), |d| {
                d.bits_per_sample().max(color_depth.bits_per_sample())
            })
        };
        let is_float = [Some(color_depth), alpha_depth]
            .into_iter()
            .flatten()
            .any(|d| matches!(d, BitDepthHeader::FloatSample { .. }));
        let bit_depth = if is_float || self.float_output {
            JxlBitDepth::Float32
        } else if bits > 16 {
            JxlBitDepth::Uint32(bits as u8)
        } else if bits > 8 {
            JxlBitDepth::Uint16(bits as u8)
        } else {
            JxlBitDepth::Uint8(bits as u8)
        };

        let mut ref_frames: [Option<RefFrame>; 4] = [None, None, None, None];
        let mut lf_frames: [Option<[FloatGrid; 3]>; 4] = [None, None, None, None];
        let mut frames = Vec::new();
        let mut decoded_frame_count = 0usize;
        let mut icc_applied = false;
        let mut output_bytes = 0usize;
        let frame_bytes = unoriented_w
            .checked_mul(unoriented_h)
            .and_then(|n| {
                n.checked_mul(
                    layout.channels() * bit_depth.bytes_per_sample()
                        + 4 * image_header.metadata.ec_info.len(),
                )
            })
            .ok_or(JxlError::LimitExceeded("output frame size overflow"))?;
        if frame_bytes > MAX_OUTPUT_BYTES {
            return Err(JxlError::LimitExceeded(
                "output frame memory budget exceeded",
            ));
        }

        loop {
            br.zero_pad_to_byte()?;
            if br.bytes_read() >= codestream.len() {
                return Err(JxlError::UnexpectedEof);
            }
            decoded_frame_count += 1;
            if decoded_frame_count > MAX_JXL_FRAMES {
                return Err(JxlError::LimitExceeded(
                    "maximum frame count exceeded in JXL stream",
                ));
            }

            let decoded_frame = decode_one_frame_internal(
                &mut br,
                codestream,
                &image_header,
                &mut ref_frames,
                &mut lf_frames,
                &mut visible_frames_num,
                &mut invisible_frames_num,
                false,
            )?;
            let is_last = decoded_frame.header.is_last;

            let visible = decoded_frame.header.frame_type.is_normal_frame()
                && (decoded_frame.header.duration > 0 || decoded_frame.header.is_last);

            if visible && decoded_frame.header.frame_type.is_normal_frame() {
                output_bytes = output_bytes
                    .checked_add(frame_bytes)
                    .filter(|&n| n <= MAX_OUTPUT_BYTES)
                    .ok_or(JxlError::LimitExceeded(
                        "animation output memory budget exceeded",
                    ))?;
                let (packed, extra_channels) = if let Some(grids) = decoded_frame.exact_grids {
                    pack_exact_integer_frame(&grids, &image_header, bit_depth, alpha_ec_idx)?
                } else {
                    let mut canvas_chs = decoded_frame.channels;
                    if canvas_chs.len() != total_ch {
                        return Err(JxlError::InvalidBitstream(
                            "decoded frame missing color channels",
                        ));
                    }

                    // Composite SpotColour extra channels onto RGB after blending and reference save.
                    if !is_gray && self.render_spot_colors {
                        apply_spot_colors(&mut canvas_chs, &image_header.metadata.ec_info);
                    }

                    if let Some(profile) = &cms_profile {
                        if let Some(black_index) = cmyk_black {
                            convert_cmyk_output(&mut canvas_chs, profile, black_index)?;
                        } else {
                            convert_icc_output(
                                &mut canvas_chs,
                                profile,
                                image_header.metadata.xyb_encoded,
                                self.apply_icc,
                                is_gray,
                                alpha_ec_idx.filter(|_| alpha_associated),
                            )?;
                        }
                        icc_applied = self.apply_icc;
                    }

                    let mut out_channels = if is_gray {
                        vec![canvas_chs[0].clone()]
                    } else {
                        vec![
                            canvas_chs[0].clone(),
                            canvas_chs[1].clone(),
                            canvas_chs[2].clone(),
                        ]
                    };
                    if let Some(a_idx) = alpha_ec_idx {
                        out_channels.push(
                            canvas_chs
                                .get(3 + a_idx)
                                .ok_or(JxlError::InvalidBitstream(
                                    "decoded frame missing alpha channel",
                                ))?
                                .clone(),
                        );
                    }

                    // Apply orientation `1..=8`.
                    let oriented: Vec<FloatGrid> = out_channels
                        .into_iter()
                        .map(|g| apply_orientation(&g, image_header.metadata.orientation))
                        .collect();

                    let packed =
                        pack_float_channels(&oriented, bit_depth, color_depth, alpha_depth)?;
                    let extra_channels = canvas_chs[3..]
                        .iter()
                        .map(|g| {
                            let grid = apply_orientation(g, image_header.metadata.orientation);
                            if grid.width != width as usize || grid.height != height as usize {
                                return Err(JxlError::InvalidBitstream(
                                    "extra channel canvas size mismatch",
                                ));
                            }
                            Ok(grid.data.iter().flat_map(|v| v.to_le_bytes()).collect())
                        })
                        .collect::<Result<Vec<Vec<u8>>, JxlError>>()?;
                    (packed, extra_channels)
                };
                frames.push(JxlFrame {
                    width,
                    height,
                    layout,
                    bit_depth,
                    duration_ticks: decoded_frame.header.duration,
                    timecode: image_header
                        .metadata
                        .animation
                        .filter(|a| a.have_timecodes)
                        .map(|_| decoded_frame.header.timecode),
                    extra_channels,
                    name: decoded_frame.header.name.clone(),
                    data: packed,
                });
            }

            if is_last {
                break;
            }
        }

        if frames.is_empty() {
            return Err(JxlError::InvalidBitstream(
                "no visible frames decoded from JXL stream",
            ));
        }

        let color_encoding = if icc_applied {
            if is_gray {
                JxlColorEncoding::GraySrgb
            } else {
                JxlColorEncoding::Srgb
            }
        } else if let Some(icc) = icc_profile {
            JxlColorEncoding::Icc(icc)
        } else {
            match &image_header.metadata.colour_encoding {
                ColourEncoding::Enum(e) => match (
                    e.colour_space,
                    e.white_point,
                    e.primaries,
                    e.tf,
                    e.rendering_intent,
                ) {
                    (
                        ColourSpace::Grey,
                        WhitePoint::D65,
                        Primaries::Srgb,
                        TransferFunctionHeader::Linear,
                        RenderingIntent::Relative,
                    ) => JxlColorEncoding::LinearGray,
                    (
                        ColourSpace::Grey,
                        WhitePoint::D65,
                        Primaries::Srgb,
                        TransferFunctionHeader::Srgb,
                        RenderingIntent::Relative,
                    ) => JxlColorEncoding::GraySrgb,
                    (
                        ColourSpace::Rgb,
                        WhitePoint::D65,
                        Primaries::P3,
                        TransferFunctionHeader::Srgb,
                        RenderingIntent::Relative,
                    ) => JxlColorEncoding::DisplayP3,
                    (
                        ColourSpace::Rgb,
                        WhitePoint::D65,
                        Primaries::Bt2100,
                        TransferFunctionHeader::Pq,
                        RenderingIntent::Relative,
                    ) => JxlColorEncoding::Bt2020Pq,
                    (
                        ColourSpace::Rgb,
                        WhitePoint::D65,
                        Primaries::Bt2100,
                        TransferFunctionHeader::Hlg,
                        RenderingIntent::Relative,
                    ) => JxlColorEncoding::Bt2020Hlg,
                    (
                        ColourSpace::Rgb,
                        WhitePoint::D65,
                        Primaries::Srgb,
                        TransferFunctionHeader::Linear,
                        RenderingIntent::Relative,
                    ) => JxlColorEncoding::LinearSrgb,
                    (
                        ColourSpace::Rgb,
                        WhitePoint::D65,
                        Primaries::Srgb,
                        TransferFunctionHeader::Srgb,
                        RenderingIntent::Relative,
                    ) => JxlColorEncoding::Srgb,
                    _ => JxlColorEncoding::Enumerated(*e),
                },
                ColourEncoding::IccProfile(_) => JxlColorEncoding::Srgb,
            }
        };

        Ok(JxlImage {
            width,
            height,
            layout,
            bit_depth,
            color_encoding,
            container_kind: parsed.kind,
            exif: parsed.exif,
            xmp: parsed.xmp,
            animation: image_header.metadata.animation,
            extra_channel_info: image_header.metadata.ec_info,
            frames,
        })
    }

    /// Decodes the first visible frame of `data` into full-range RGBA8.
    /// Higher precision samples are quantized because core packed RGB supports only 8 bits.
    /// Use `decode` to retain storage precision, and disable ICC application to retain the profile.
    pub fn decode_video_frame(&self, data: &[u8]) -> Result<VideoFrame, JxlError> {
        let img = self.decode(data)?;
        if let JxlColorEncoding::Icc(ref bytes) = img.color_encoding
            && img
                .extra_channel_info
                .iter()
                .any(|ec| matches!(ec.ty, ExtraChannelType::Black))
            && CmsProfile::from_icc(bytes)?.channels() == 4
        {
            return Err(JxlError::Unsupported(
                "native CMYK samples cannot be packed as display RGBA",
            ));
        }
        let mut frame = img.frames[0].to_video_frame()?;
        (frame.color.primaries, frame.color.transfer) = match img.color_encoding {
            JxlColorEncoding::Srgb | JxlColorEncoding::GraySrgb => {
                (ColorPrimaries::Bt709, TransferFunction::Srgb)
            }
            JxlColorEncoding::LinearSrgb | JxlColorEncoding::LinearGray => {
                (ColorPrimaries::Bt709, TransferFunction::Linear)
            }
            JxlColorEncoding::DisplayP3 => (ColorPrimaries::DisplayP3, TransferFunction::Srgb),
            JxlColorEncoding::Bt2020Pq => (ColorPrimaries::Bt2020, TransferFunction::Pq),
            JxlColorEncoding::Bt2020Hlg => (ColorPrimaries::Bt2020, TransferFunction::Hlg),
            JxlColorEncoding::Enumerated(e) => {
                let primaries = match (e.white_point, e.primaries) {
                    (WhitePoint::D65, Primaries::Srgb) => ColorPrimaries::Bt709,
                    (WhitePoint::D65, Primaries::Bt2100) => ColorPrimaries::Bt2020,
                    (WhitePoint::D65, Primaries::P3) => ColorPrimaries::DisplayP3,
                    _ => ColorPrimaries::Unknown,
                };
                let transfer = match e.tf {
                    TransferFunctionHeader::Bt709 => TransferFunction::Sdr,
                    TransferFunctionHeader::Linear => TransferFunction::Linear,
                    TransferFunctionHeader::Srgb => TransferFunction::Srgb,
                    TransferFunctionHeader::Pq => TransferFunction::Pq,
                    TransferFunctionHeader::Hlg => TransferFunction::Hlg,
                    _ => TransferFunction::Unknown,
                };
                (primaries, transfer)
            }
            JxlColorEncoding::Icc(_) => (ColorPrimaries::Unknown, TransferFunction::Unknown),
        };
        Ok(frame)
    }
}

/// Converts native CMY and the separate Black plane through the embedded CMYK
/// profile, retaining the original auxiliary planes in the decoded image.
fn convert_cmyk_output(
    channels: &mut [FloatGrid],
    profile: &CmsProfile,
    black_index: usize,
) -> Result<(), JxlError> {
    let black = channels
        .get(3 + black_index)
        .ok_or(JxlError::InvalidBitstream("missing CMYK Black plane"))?;
    let mut planes: Vec<Vec<f32>> = channels[..3].iter().map(|ch| ch.data.clone()).collect();
    planes.push(black.data.clone());
    if planes.iter().any(|plane| plane.len() != planes[0].len()) {
        return Err(JxlError::InvalidBitstream("CMYK color plane size mismatch"));
    }
    CmsTransform::new(
        profile,
        &CmsProfile::new_srgb(),
        CmsRenderingIntent::Perceptual,
    )?
    .transform_planar(&mut planes)?;
    for (channel, plane) in channels[..3].iter_mut().zip(planes) {
        channel.data = plane;
    }
    Ok(())
}

/// Converts the final canvas to the requested ICC or sRGB output space.
fn convert_icc_output(
    channels: &mut [FloatGrid],
    profile: &CmsProfile,
    xyb: bool,
    apply_icc: bool,
    gray: bool,
    associated_alpha: Option<usize>,
) -> Result<(), JxlError> {
    use super::vardct::{apply_forward_tf, srgb_to_linear_f32};

    let (color, extra) = channels.split_at_mut(3);
    let mut planes: Vec<Vec<f32>> = color.iter().map(|ch| ch.data.clone()).collect();
    let pixels = planes[0].len();
    if planes.iter().any(|p| p.len() != pixels) {
        return Err(JxlError::InvalidBitstream("ICC color plane size mismatch"));
    }
    let alpha = associated_alpha
        .map(|idx| {
            extra.get(idx).ok_or(JxlError::InvalidBitstream(
                "missing associated alpha channel",
            ))
        })
        .transpose()?;
    if let Some(alpha) = alpha {
        if alpha.data.len() != pixels {
            return Err(JxlError::InvalidBitstream("ICC alpha plane size mismatch"));
        }
        for plane in &mut planes {
            for (v, a) in plane.iter_mut().zip(&alpha.data) {
                *v /= a.max(SMALL_ALPHA);
            }
        }
    }

    let srgb = CmsProfile::new_srgb();
    if xyb {
        // The XYB inverse transform yields linear sRGB for an embedded ICC profile.
        for plane in &mut planes {
            for v in plane {
                *v = apply_forward_tf(*v, TransferFunctionHeader::Srgb, 255.0);
            }
        }
        if !apply_icc {
            CmsTransform::new(&srgb, profile, CmsRenderingIntent::Perceptual)?
                .transform_planar(&mut planes)?;
        }
    } else {
        CmsTransform::new(profile, &srgb, CmsRenderingIntent::Perceptual)?
            .transform_planar(&mut planes)?;
    }

    if gray && apply_icc {
        // Preserve the grayscale layout using luminance in linear sRGB, followed by its OETF.
        for i in 0..pixels {
            let luma = 0.2126 * srgb_to_linear_f32(planes[0][i])
                + 0.7152 * srgb_to_linear_f32(planes[1][i])
                + 0.0722 * srgb_to_linear_f32(planes[2][i]);
            planes[0][i] = apply_forward_tf(luma, TransferFunctionHeader::Srgb, 255.0);
        }
    }
    for (ch, mut plane) in color.iter_mut().zip(planes).take(if gray { 1 } else { 3 }) {
        if let Some(alpha) = alpha {
            for (v, a) in plane.iter_mut().zip(&alpha.data) {
                *v *= a.max(SMALL_ALPHA);
            }
        }
        ch.data = plane;
    }
    Ok(())
}

fn validate_sample_budget(width: usize, height: usize, channels: usize) -> Result<(), JxlError> {
    let total = (width as u64)
        .checked_mul(height as u64)
        .and_then(|px| px.checked_mul(channels as u64))
        .ok_or(JxlError::LimitExceeded("image sample count overflow"))?;
    if total > MAX_PIXEL_SAMPLE_BUDGET {
        return Err(JxlError::LimitExceeded(
            "image pixel memory budget exceeded",
        ));
    }
    Ok(())
}

struct InternalDecodedFrame {
    header: FrameHeader,
    channels: Vec<FloatGrid>,
    exact_grids: Option<Vec<ModularGrid>>,
}

fn requires_exact_integer(meta: &ImageMetadata) -> bool {
    !meta.xyb_encoded
        && std::iter::once(meta.bit_depth)
            .chain(meta.ec_info.iter().map(|ec| ec.bit_depth))
            .any(|d| {
                matches!(
                    d,
                    BitDepthHeader::IntegerSample {
                        bits_per_sample: 17..=31
                    }
                )
            })
}

fn validate_exact_integer_frame(header: &FrameHeader, image: &ImageHeader) -> Result<(), JxlError> {
    if header.encoding != FrameEncoding::Modular
        || header.frame_type != FrameType::RegularFrame
        || !header.is_keyframe()
        || image.metadata.xyb_encoded
        || header.do_ycbcr
        || header.flags.patches()
        || header.flags.splines()
        || header.flags.noise()
        || header.flags.use_lf_frame()
        || header.upsampling != 1
        || header.ec_upsampling.iter().any(|&u| u != 1)
        || header.restoration_filter != super::headers::RestorationFilter::disabled()
        || header.have_crop
        || header.width != image.size.width
        || header.height != image.size.height
        || header.blending_info.mode != BlendMode::Replace
        || header
            .ec_blending_info
            .iter()
            .any(|b| b.mode != BlendMode::Replace)
        || image
            .metadata
            .ec_info
            .iter()
            .any(|ec| matches!(ec.ty, ExtraChannelType::SpotColour { .. }))
    {
        return Err(JxlError::Unsupported(
            "high-depth integer frame requires full-canvas unrendered Modular replacement",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_one_frame_internal(
    br: &mut BitReader<'_>,
    codestream: &[u8],
    image_header: &ImageHeader,
    ref_frames: &mut [Option<RefFrame>; 4],
    lf_frames: &mut [Option<[FloatGrid; 3]>; 4],
    visible_frames_num: &mut usize,
    invisible_frames_num: &mut usize,
    is_preview: bool,
) -> Result<InternalDecodedFrame, JxlError> {
    let frame_header = FrameHeader::parse(br, image_header)?;
    let ext_lf =
        if frame_header.encoding == FrameEncoding::VarDct && frame_header.flags.use_lf_frame() {
            let reference = lf_frames
                .get(frame_header.lf_level as usize)
                .and_then(Option::as_ref)
                .ok_or(JxlError::InvalidBitstream("missing LF reference frame"))?;
            let width = frame_header.color_sample_width().div_ceil(8) as usize;
            let height = frame_header.color_sample_height().div_ceil(8) as usize;
            if reference
                .iter()
                .any(|p| p.width < width || p.height < height)
            {
                return Err(JxlError::InvalidBitstream(
                    "LF reference frame is too small",
                ));
            }
            Some(reference)
        } else {
            None
        };
    let exact_integer = requires_exact_integer(&image_header.metadata);
    if exact_integer {
        validate_exact_integer_frame(&frame_header, image_header)?;
    }
    let total_ch = 3usize
        .checked_add(image_header.metadata.ec_info.len())
        .ok_or(JxlError::LimitExceeded("channel count overflow"))?;
    validate_sample_budget(
        frame_header.width as usize,
        frame_header.height as usize,
        total_ch,
    )?;

    // Update visible/invisible frame counters before noise synthesis per ISO/IEC 18181-1.
    if is_preview {
        *invisible_frames_num += 1;
    } else {
        let visible = frame_header.frame_type.is_normal_frame()
            && (frame_header.duration > 0 || frame_header.is_last);
        if visible {
            *visible_frames_num += 1;
            *invisible_frames_num = 0;
        } else {
            *invisible_frames_num += 1;
        }
    }

    let toc = Toc::parse(br, &frame_header)?;

    let payload_start = br.bytes_read();
    let payload_end = payload_start
        .checked_add(toc.total_size)
        .ok_or(JxlError::LimitExceeded("TOC total byte size overflow"))?;
    let frame_payload = codestream
        .get(payload_start..payload_end)
        .ok_or(JxlError::UnexpectedEof)?;
    let total_bits = toc
        .total_size
        .checked_mul(8)
        .ok_or(JxlError::LimitExceeded("TOC total bit size overflow"))?;
    br.skip_bits(total_bits)?;

    let single_section = toc.is_single_entry();
    let mut single_br = BitReader::new(if single_section {
        toc.section_bytes(frame_payload, TocGroupKind::All)?
    } else {
        &[]
    });
    let mut lf_global_sec_br;
    let lf_global_br: &mut BitReader<'_> = if single_section {
        &mut single_br
    } else {
        lf_global_sec_br =
            BitReader::new(toc.section_bytes(frame_payload, TocGroupKind::LfGlobal)?);
        &mut lf_global_sec_br
    };

    // Parse optional `Patches`, `Splines`, `NoiseParameters` in `LfGlobal`.
    let patches = if frame_header.flags.patches() {
        Some(parse_patches(
            lf_global_br,
            image_header,
            &frame_header,
            ref_frames,
        )?)
    } else {
        None
    };
    let splines = if frame_header.flags.splines() {
        Some(parse_splines(lf_global_br, &frame_header)?)
    } else {
        None
    };
    let noise = if frame_header.flags.noise() {
        Some(parse_noise(lf_global_br)?)
    } else {
        None
    };

    let lf_dequant = LfChannelDequantization::parse(lf_global_br)?;
    let vardct_global = if frame_header.encoding == FrameEncoding::VarDct {
        let q = Quantizer::parse(lf_global_br)?;
        let ctx = HfBlockContext::parse(lf_global_br)?;
        let corr = LfChannelCorrelation::parse(lf_global_br)?;
        Some((q, ctx, corr))
    } else {
        None
    };
    let base_correlations_xb = vardct_global
        .as_ref()
        .map(|(_, _, corr)| (corr.base_correlation_x, corr.base_correlation_b));

    // Build initial `ModularChannelInfo` list for `GlobalModular`.
    let color_w = frame_header.color_sample_width();
    let color_h = frame_header.color_sample_height();
    let mut mod_channels = Vec::new();
    if frame_header.encoding == FrameEncoding::Modular {
        if frame_header.do_ycbcr {
            for idx in 0..3 {
                mod_channels.push(ModularChannelInfo::new(
                    color_w,
                    color_h,
                    ChannelShift::from_jpeg_upsampling(frame_header.jpeg_upsampling, idx),
                ));
            }
        } else {
            let n_col = frame_header.encoded_color_channels;
            for _ in 0..n_col {
                mod_channels.push(ModularChannelInfo::new(
                    color_w,
                    color_h,
                    ChannelShift::from_shift(0),
                ));
            }
        }
    }
    let extra_channel_from = mod_channels.len();
    let color_up_shift = frame_header.upsampling.trailing_zeros();
    for &ec_up in &frame_header.ec_upsampling {
        // FrameHeader already includes dim_shift in the effective upsampling factor.
        let actual_shift = ec_up.trailing_zeros().checked_sub(color_up_shift).ok_or(
            JxlError::InvalidBitstream("extra channel upsampling below color upsampling"),
        )?;
        mod_channels.push(ModularChannelInfo::new(
            color_w,
            color_h,
            ChannelShift::from_shift(actual_shift),
        ));
    }

    let pass_shifts = frame_header.pass_shifts();
    let mut gmodular = GlobalModularState::parse_with_policy(
        lf_global_br,
        mod_channels,
        extra_channel_from,
        frame_header.group_dim(),
        image_header.metadata.bit_depth.bits_per_sample(),
        // Group indices in the TOC are defined in coded sample coordinates,
        // including color resampling and hierarchical LF-frame downsampling.
        color_w,
        color_h,
        &pass_shifts,
        exact_integer,
    )?;

    let num_lf_groups = frame_header.num_lf_groups();
    let num_groups = frame_header.num_groups();
    let num_passes = frame_header.passes.num_passes;

    // Decode pre-color-transform color `[FloatGrid; 3]` and extra channel `Vec<FloatGrid>`.
    let (mut color_floats, mut ec_floats): ([FloatGrid; 3], Vec<FloatGrid>) = match frame_header
        .encoding
    {
        FrameEncoding::Modular => {
            for lf_idx in 0..num_lf_groups {
                let mut lfg_br;
                let active_br: &mut BitReader<'_> = if single_section {
                    lf_global_br
                } else {
                    lfg_br = BitReader::new(
                        toc.section_bytes(frame_payload, TocGroupKind::LfGroup(lf_idx))?,
                    );
                    &mut lfg_br
                };
                gmodular.decode_lf_group_with_policy(
                    active_br,
                    lf_idx,
                    num_lf_groups,
                    exact_integer,
                )?;
            }

            if !single_section {
                for pass_idx in 0..num_passes {
                    for group_idx in 0..num_groups {
                        let mut pg_br = BitReader::new(toc.section_bytes(
                            frame_payload,
                            TocGroupKind::GroupPass {
                                pass_idx,
                                group_idx,
                            },
                        )?);
                        gmodular.decode_pass_group_with_policy(
                            &mut pg_br,
                            pass_idx,
                            group_idx,
                            num_lf_groups,
                            num_groups,
                            exact_integer,
                        )?;
                    }
                }
            } else {
                for pass_idx in 0..num_passes {
                    for group_idx in 0..num_groups {
                        gmodular.decode_pass_group_with_policy(
                            lf_global_br,
                            pass_idx,
                            group_idx,
                            num_lf_groups,
                            num_groups,
                            exact_integer,
                        )?;
                    }
                }
            }

            if exact_integer {
                let mod_grids = gmodular.finish_exact()?;
                return Ok(InternalDecodedFrame {
                    header: frame_header,
                    channels: Vec::new(),
                    exact_grids: Some(mod_grids),
                });
            }
            let mod_grids = gmodular.finish();
            extract_modular_color_and_ec_floats(
                &mod_grids,
                image_header,
                &frame_header,
                &lf_dequant,
            )?
        }
        FrameEncoding::VarDct => {
            let (quantizer, hf_block_ctx, lf_chan_corr) =
                vardct_global.ok_or(JxlError::InvalidBitstream("missing VarDCT global headers"))?;
            let global_ma = gmodular.global_ma_config.clone();

            let mut lf_groups = Vec::with_capacity((num_lf_groups as usize).min(4096));
            for lf_idx in 0..num_lf_groups {
                let mut lfg_br;
                let active_br: &mut BitReader<'_> = if single_section {
                    lf_global_br
                } else {
                    lfg_br = BitReader::new(
                        toc.section_bytes(frame_payload, TocGroupKind::LfGroup(lf_idx))?,
                    );
                    &mut lfg_br
                };
                lf_groups.push(DecodedLfGroup::parse(
                    active_br,
                    &frame_header,
                    &quantizer,
                    global_ma.as_ref(),
                    &mut gmodular,
                    lf_idx,
                )?);
            }

            let mut hfg_br;
            let active_hfg_br: &mut BitReader<'_> = if single_section {
                lf_global_br
            } else {
                hfg_br = BitReader::new(toc.section_bytes(frame_payload, TocGroupKind::HfGlobal)?);
                &mut hfg_br
            };
            let hf_global = HfGlobal::parse(
                active_hfg_br,
                image_header.metadata.bit_depth.bits_per_sample(),
                &frame_header,
                global_ma.as_ref(),
                &hf_block_ctx,
            )?;

            let mut bw_total = (color_w as usize).div_ceil(8);
            let mut bh_total = (color_h as usize).div_ceil(8);
            if frame_header
                .jpeg_upsampling
                .into_iter()
                .any(|j| j == 1 || j == 2)
            {
                bw_total = bw_total.div_ceil(2) * 2;
            }
            if frame_header
                .jpeg_upsampling
                .into_iter()
                .any(|j| j == 1 || j == 3)
            {
                bh_total = bh_total.div_ceil(2) * 2;
            }
            let shifts: [ChannelShift; 3] = std::array::from_fn(|idx| {
                ChannelShift::from_jpeg_upsampling(frame_header.jpeg_upsampling, idx)
            });
            let mut hf_coeff_grid: [ModularGrid; 3] = std::array::from_fn(|c| {
                let (sw, sh) = shifts[c].shift_size((bw_total as u32, bh_total as u32));
                ModularGrid::new(sw as usize * 8, sh as usize * 8)
            });

            let groups_per_row = frame_header.groups_per_row().max(1);
            let lf_groups_per_row = frame_header.lf_groups_per_row().max(1);

            for pass_idx in 0..num_passes {
                for group_idx in 0..num_groups {
                    let mut pg_br;
                    let active_pg_br: &mut BitReader<'_> = if single_section {
                        lf_global_br
                    } else {
                        pg_br = BitReader::new(toc.section_bytes(
                            frame_payload,
                            TocGroupKind::GroupPass {
                                pass_idx,
                                group_idx,
                            },
                        )?);
                        &mut pg_br
                    };
                    let gx = group_idx % groups_per_row;
                    let gy = group_idx / groups_per_row;
                    let lf_idx = ((gy / 8) * lf_groups_per_row + (gx / 8)) as usize;
                    let lf_group = lf_groups
                        .get(lf_idx)
                        .ok_or(JxlError::InvalidBitstream("LF group index out of bounds"))?;
                    decode_hf_pass_group(
                        active_pg_br,
                        &frame_header,
                        &hf_block_ctx,
                        &hf_global,
                        lf_group,
                        pass_idx,
                        group_idx,
                        &mut hf_coeff_grid,
                    )?;
                    gmodular.decode_pass_group(
                        active_pg_br,
                        pass_idx,
                        group_idx,
                        num_lf_groups,
                        num_groups,
                    )?;
                }
            }

            let mut xyb = reconstruct_vardct_xyb_with_lf_frame(
                image_header,
                &frame_header,
                &lf_dequant,
                &quantizer,
                &lf_chan_corr,
                &hf_global,
                &lf_groups,
                &hf_coeff_grid,
                ext_lf,
            );

            // Upsample subsampled YCbCr chroma planes if needed before restoration filters.
            if frame_header.do_ycbcr {
                let cw = color_w as usize;
                let ch = color_h as usize;
                for plane in &mut xyb {
                    if plane.width != cw || plane.height != ch {
                        *plane = upsample_chroma_plane(plane, cw, ch);
                    }
                }
            }

            if let GaborFilter::Enabled(weights) = frame_header.restoration_filter.gab {
                apply_gaborish(&mut xyb, weights);
            }
            if let EdgePreservingFilter::Enabled(ref epf_params) =
                frame_header.restoration_filter.epf
            {
                apply_epf(&mut xyb, &frame_header, epf_params, Some(&lf_groups));
            }

            let ec_grids = gmodular.finish();
            let mut ecs = Vec::with_capacity(ec_grids.len());
            for (ec_idx, ec_grid) in ec_grids.into_iter().enumerate() {
                let ec_bd = image_header
                    .metadata
                    .ec_info
                    .get(ec_idx)
                    .map(|e| e.bit_depth)
                    .unwrap_or(image_header.metadata.bit_depth);
                ecs.push(modular_grid_to_float_grid(&ec_grid, ec_bd));
            }
            (xyb, ecs)
        }
    };

    // Render pipeline stages in ISO/IEC 18181-1 / libjxl `dec_cache.cc:186-290` order:
    let target_w = frame_header.width as usize;
    let target_h = frame_header.height as usize;

    // Stage (1): Early EC upsampling (only if any EC has `ec_upsampling != frame_header.upsampling`).
    let mut late_ec_upsample = frame_header.upsampling != 1;
    for &ec_up in &frame_header.ec_upsampling {
        if ec_up != frame_header.upsampling {
            late_ec_upsample = false;
        }
    }
    if !late_ec_upsample {
        for (ec_idx, ch) in ec_floats.iter_mut().enumerate() {
            let ec_up = frame_header.ec_upsampling.get(ec_idx).copied().unwrap_or(1);
            if ec_up > 8 {
                if frame_header.frame_type == FrameType::LfFrame {
                    return Err(JxlError::Unsupported(
                        "LF frame extra-channel upsampling greater than 8",
                    ));
                }
                // F.2 permits cumulative factors through 64. The available K.2 kernels
                // define factors through 8; the extension to nonconstant planes has
                // not been independently verified. Constant finite planes are invariant
                // under any normalized, min/max-clamped interpolation kernel.
                let value = ch
                    .data
                    .first()
                    .copied()
                    .ok_or(JxlError::InvalidBitstream("empty subsampled extra channel"))?;
                if !value.is_finite() || ch.data.iter().any(|v| v.to_bits() != value.to_bits()) {
                    return Err(JxlError::Unsupported(
                        "nonconstant extra-channel upsampling greater than 8",
                    ));
                }
                let mut grid = FloatGrid::new(target_w, target_h);
                grid.data.fill(value);
                *ch = grid;
            } else if ec_up > 1 {
                *ch = upsample_5x5_grid(ch, ec_up, target_w, target_h, &image_header.metadata);
            }
            if frame_header.frame_type != FrameType::LfFrame
                && (ch.width != target_w || ch.height != target_h)
            {
                *ch = upsample_to_target(ch, target_w, target_h, &image_header.metadata);
            }
        }
    } else {
        // When late_ec_upsample is true, ensure any dim_shift ECs match (color_w, color_h) before patches.
        let cw = color_w as usize;
        let ch_h = color_h as usize;
        for ch in &mut ec_floats {
            if ch.width != cw || ch.height != ch_h {
                *ch = upsample_to_target(ch, cw, ch_h, &image_header.metadata);
            }
        }
    }

    // Stage (2): Patches (pre-CT, before color upsampling).
    if let Some(ref patch_list) = patches {
        if frame_header.upsampling != 1
            && frame_header
                .ec_upsampling
                .iter()
                .any(|&u| u != frame_header.upsampling)
        {
            return Err(JxlError::InvalidBitstream(
                "patches not allowed when ec_upsampling differs from color upsampling",
            ));
        }
        let mut pre_up_channels = vec![
            color_floats[0].clone(),
            color_floats[1].clone(),
            color_floats[2].clone(),
        ];
        pre_up_channels.extend(ec_floats);
        apply_patches(
            &mut pre_up_channels,
            patch_list,
            ref_frames,
            &image_header.metadata.ec_info,
        )?;
        let mut it = pre_up_channels.into_iter();
        color_floats = [it.next().unwrap(), it.next().unwrap(), it.next().unwrap()];
        ec_floats = it.collect();
    }

    // Stage (3): Splines (pre-CT, before color upsampling).
    if let Some(ref spline_data) = splines {
        render_splines(&mut color_floats, spline_data, base_correlations_xb);
    }

    // Stage (4): Color upsampling (+ late EC upsampling when `ec_upsampling == upsampling`).
    if frame_header.upsampling > 1 {
        for ch in &mut color_floats {
            if ch.width != target_w || ch.height != target_h {
                *ch = upsample_5x5_grid(
                    ch,
                    frame_header.upsampling,
                    target_w,
                    target_h,
                    &image_header.metadata,
                );
            }
        }
        if late_ec_upsample {
            for ch in &mut ec_floats {
                if ch.width != target_w || ch.height != target_h {
                    *ch = upsample_5x5_grid(
                        ch,
                        frame_header.upsampling,
                        target_w,
                        target_h,
                        &image_header.metadata,
                    );
                }
            }
        }
    }

    // Stage (5): Noise (upsampled pre-CT space).
    if let Some(ref noise_params) = noise {
        render_noise(
            &frame_header,
            *visible_frames_num,
            *invisible_frames_num,
            base_correlations_xb,
            &mut color_floats,
            noise_params,
        );
    }

    // Stage (6): Save `LfFrame` (`dc_level`).
    if frame_header.frame_type == FrameType::LfFrame && (1..=4).contains(&frame_header.lf_level) {
        lf_frames[(frame_header.lf_level - 1) as usize] = Some(color_floats.clone());
    }

    // Stage (7): Save reference slot if `can_reference() && save_before_ct`.
    let can_ref =
        frame_header.can_reference() || frame_header.frame_type == FrameType::ReferenceOnly;
    if can_ref && frame_header.save_before_ct && (frame_header.save_as_reference as usize) < 4 {
        let mut pre_ct_chs = vec![
            color_floats[0].clone(),
            color_floats[1].clone(),
            color_floats[2].clone(),
        ];
        pre_ct_chs.extend(ec_floats.iter().cloned());
        ref_frames[frame_header.save_as_reference as usize] = Some(RefFrame {
            channels: pre_ct_chs,
            is_in_xyb: true,
        });
    }

    // Early exit for LfFrame or pre-CT ReferenceOnly frames (no CT or blending needed).
    if frame_header.frame_type == FrameType::LfFrame
        || (frame_header.frame_type == FrameType::ReferenceOnly && frame_header.save_before_ct)
    {
        let mut chs = vec![
            color_floats[0].clone(),
            color_floats[1].clone(),
            color_floats[2].clone(),
        ];
        chs.extend(ec_floats);
        return Ok(InternalDecodedFrame {
            header: frame_header,
            channels: chs,
            exact_grids: None,
        });
    }

    // Stage (8): Color Transform (YCbCr or XYB->target; never skipped on visible frames).
    if frame_header.do_ycbcr {
        ycbcr_grids_to_rgb(&mut color_floats);
    } else if image_header.metadata.xyb_encoded {
        xyb_to_target_rgb(
            &mut color_floats,
            &image_header.metadata.opsin_inverse_matrix,
            image_header.metadata.tone_mapping.intensity_target,
            &image_header.metadata.colour_encoding,
        );
    }

    let mut frame_channels = vec![
        color_floats[0].clone(),
        color_floats[1].clone(),
        color_floats[2].clone(),
    ];
    frame_channels.extend(ec_floats);

    // Stage (9): Blend onto per-slot reference canvas for normal frames.
    let final_channels = if frame_header.frame_type.is_normal_frame() {
        let canvas_w = image_header.size.width as usize;
        let canvas_h = image_header.size.height as usize;
        let replace_all = frame_header.blending_info.mode == BlendMode::Replace
            && frame_header
                .ec_blending_info
                .iter()
                .all(|b| b.mode == BlendMode::Replace);
        let full_replace = !frame_header.have_crop
            && replace_all
            && frame_header.width as usize == canvas_w
            && frame_header.height as usize == canvas_h
            && frame_channels
                .iter()
                .all(|g| g.width == canvas_w && g.height == canvas_h);

        if full_replace {
            frame_channels
        } else {
            let mut blended = build_blending_background(
                ref_frames,
                &frame_header,
                canvas_w,
                canvas_h,
                image_header.metadata.ec_info.len(),
            )?;
            blend_onto_canvas(&mut blended, &frame_channels, &frame_header, image_header)?;
            blended
        }
    } else {
        frame_channels
    };

    // Stage (10): Save reference slot if `can_reference() && !save_before_ct` (post-blended canvas).
    if can_ref && !frame_header.save_before_ct && (frame_header.save_as_reference as usize) < 4 {
        ref_frames[frame_header.save_as_reference as usize] = Some(RefFrame {
            channels: final_channels.clone(),
            is_in_xyb: false,
        });
    }

    Ok(InternalDecodedFrame {
        header: frame_header,
        channels: final_channels,
        exact_grids: None,
    })
}

/// Pack reconstructed nominal integer samples without passing through a float grid.
fn pack_exact_integer_frame(
    grids: &[ModularGrid],
    image: &ImageHeader,
    storage: JxlBitDepth,
    alpha: Option<usize>,
) -> Result<(Vec<u8>, Vec<Vec<u8>>), JxlError> {
    let color_count = if image.metadata.grayscale() { 1 } else { 3 };
    let w = image.size.width as usize;
    let h = image.size.height as usize;
    let n = w
        .checked_mul(h)
        .ok_or(JxlError::LimitExceeded("integer canvas overflow"))?;
    let depths = std::iter::repeat_n(image.metadata.bit_depth, color_count)
        .chain(image.metadata.ec_info.iter().map(|ec| ec.bit_depth))
        .collect::<Vec<_>>();
    if grids.len() != depths.len()
        || grids
            .iter()
            .any(|g| g.width != w || g.height != h || g.data.len() != n)
    {
        return Err(JxlError::InvalidBitstream(
            "high-depth integer channel geometry mismatch",
        ));
    }
    let maxes = depths
        .iter()
        .map(|d| match *d {
            BitDepthHeader::IntegerSample {
                bits_per_sample: b @ 1..=31,
            } => Ok((1u64 << b) - 1),
            _ => Err(JxlError::Unsupported(
                "mixed high-depth and floating-point channels",
            )),
        })
        .collect::<Result<Vec<_>, _>>()?;
    for (g, &max) in grids.iter().zip(&maxes) {
        if g.data.iter().any(|&s| s < 0 || s as u64 > max) {
            return Err(JxlError::InvalidBitstream(
                "integer sample outside nominal range",
            ));
        }
    }
    let (ow, oh) = (
        image.width_with_orientation() as usize,
        image.height_with_orientation() as usize,
    );
    let out_max = match storage {
        JxlBitDepth::Uint8(_) => 255,
        JxlBitDepth::Uint16(_) => 65535,
        JxlBitDepth::Uint32(b) => (1u64 << b) - 1,
        JxlBitDepth::Float32 => {
            return Err(JxlError::Unsupported("floating exact integer storage"));
        }
    };
    let mut packed = Vec::with_capacity(
        n * (color_count + usize::from(alpha.is_some())) * storage.bytes_per_sample(),
    );
    let mut extras: Vec<Vec<u8>> = (0..image.metadata.ec_info.len())
        .map(|_| Vec::with_capacity(n * 4))
        .collect();
    for y in 0..oh {
        for x in 0..ow {
            let (sx, sy) = match image.metadata.orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                8 => (w - 1 - y, x),
                _ => (x, y),
            };
            let i = sy * w + sx;
            for c in (0..color_count).chain(alpha.map(|a| color_count + a)) {
                let sample = grids[c].data[i] as u64;
                let scaled = (sample * out_max + maxes[c] / 2) / maxes[c];
                packed.extend_from_slice(&scaled.to_le_bytes()[..storage.bytes_per_sample()]);
            }
            for (ec, out) in extras.iter_mut().enumerate() {
                let c = color_count + ec;
                let value = grids[c].data[i] as u32;
                if depths[c].bits_per_sample() > 16 {
                    out.extend_from_slice(&value.to_le_bytes());
                } else {
                    out.extend_from_slice(&(value as f32 / maxes[c] as f32).to_le_bytes());
                }
            }
        }
    }
    Ok((packed, extras))
}

fn modular_grid_to_float_grid(grid: &ModularGrid, bit_depth: BitDepthHeader) -> FloatGrid {
    let mut out = FloatGrid::new(grid.width, grid.height);
    for (o, &s) in out.data.iter_mut().zip(&grid.data) {
        *o = bit_depth.parse_integer_sample(s);
    }
    out
}

fn extract_modular_color_and_ec_floats(
    grids: &[ModularGrid],
    image_header: &ImageHeader,
    frame_header: &FrameHeader,
    lf_dequant: &LfChannelDequantization,
) -> Result<([FloatGrid; 3], Vec<FloatGrid>), JxlError> {
    let n_color = frame_header.encoded_color_channels;
    let bd = image_header.metadata.bit_depth;
    let w = frame_header.color_sample_width() as usize;
    let h = frame_header.color_sample_height() as usize;

    let mut color_floats: [FloatGrid; 3] = if n_color == 1 {
        let g0 = grids
            .first()
            .map(|g| modular_grid_to_float_grid(g, bd))
            .unwrap_or_else(|| FloatGrid::new(w, h));
        [g0.clone(), g0.clone(), g0]
    } else if image_header.metadata.xyb_encoded && grids.len() >= 3 {
        // Modular XYB stores `[Y, X, B - Y]`.
        let y_mod = &grids[0];
        let x_mod = &grids[1];
        let b_mod = &grids[2];
        if y_mod.data.len() != x_mod.data.len() || y_mod.data.len() != b_mod.data.len() {
            return Err(JxlError::InvalidBitstream(
                "Modular XYB channel dimensions mismatch",
            ));
        }
        let mut x_f = FloatGrid::new(x_mod.width, x_mod.height);
        let mut y_f = FloatGrid::new(y_mod.width, y_mod.height);
        let mut b_f = FloatGrid::new(b_mod.width, b_mod.height);
        let mx = lf_dequant.m_x_lf / 128.0;
        let my = lf_dequant.m_y_lf / 128.0;
        let mb = lf_dequant.m_b_lf / 128.0;
        for i in 0..y_mod.data.len() {
            let yv = y_mod.data[i];
            let xv = x_mod.data[i];
            let bv = b_mod.data[i].saturating_add(yv);
            x_f.data[i] = xv as f32 * mx;
            y_f.data[i] = yv as f32 * my;
            b_f.data[i] = bv as f32 * mb;
        }
        [x_f, y_f, b_f]
    } else {
        std::array::from_fn(|c| {
            let g = grids
                .get(c)
                .map(|m| modular_grid_to_float_grid(m, bd))
                .unwrap_or_else(|| FloatGrid::new(w, h));
            if g.width != w || g.height != h {
                upsample_chroma_plane(&g, w, h)
            } else {
                g
            }
        })
    };

    // Apply Gaborish and EPF if enabled on Modular frame.
    if let GaborFilter::Enabled(weights) = frame_header.restoration_filter.gab {
        apply_gaborish(&mut color_floats, weights);
    }
    if let EdgePreservingFilter::Enabled(ref epf_params) = frame_header.restoration_filter.epf {
        apply_epf(&mut color_floats, frame_header, epf_params, None);
    }

    let mut ecs = Vec::with_capacity(grids.len().saturating_sub(n_color));
    for (ec_idx, ec_grid) in grids.iter().skip(n_color).enumerate() {
        let ec_bd = image_header
            .metadata
            .ec_info
            .get(ec_idx)
            .map(|e| e.bit_depth)
            .unwrap_or(bd);
        ecs.push(modular_grid_to_float_grid(ec_grid, ec_bd));
    }
    Ok((color_floats, ecs))
}

fn ycbcr_grids_to_rgb(cbycr: &mut [FloatGrid; 3]) {
    let len = cbycr[0]
        .data
        .len()
        .min(cbycr[1].data.len())
        .min(cbycr[2].data.len());
    for i in 0..len {
        let cb = cbycr[0].data[i];
        let y = cbycr[1].data[i] + 128.0 / 255.0;
        let cr = cbycr[2].data[i];
        let r = cr.mul_add(1.402, y);
        let g = cb.mul_add(
            -0.114 * 1.772 / 0.587,
            cr.mul_add(-0.299 * 1.402 / 0.587, y),
        );
        let b = cb.mul_add(1.772, y);
        cbycr[0].data[i] = r;
        cbycr[1].data[i] = g;
        cbycr[2].data[i] = b;
    }
}

// ============================================================================
// Normative YCbCr Chroma Upsampling (`stage_chroma_upsampling.cc`)
// ============================================================================

/// Normative 2x horizontal chroma upsampling with `[0.25, 0.75]` / `[0.75, 0.25]`
/// mirrored-border filter per ISO/IEC 18181-1.
fn upsample_chroma_h(src: &FloatGrid, dst_w: usize) -> FloatGrid {
    if src.width == 0 || src.height == 0 || dst_w == 0 {
        return FloatGrid::new(dst_w, src.height);
    }
    let mut out = FloatGrid::new(dst_w, src.height);
    for y in 0..src.height {
        let src_row = src.row(y);
        let dst_row = out.row_mut(y);
        for x in 0..src.width {
            let prev = src_row[mirror_idx(x as isize - 1, src.width)];
            let cur = src_row[x];
            let next = src_row[mirror_idx(x as isize + 1, src.width)];
            let cur_scaled = cur * 0.75;
            let ox = x * 2;
            if ox < dst_w {
                dst_row[ox] = prev.mul_add(0.25, cur_scaled);
            }
            if ox + 1 < dst_w {
                dst_row[ox + 1] = next.mul_add(0.25, cur_scaled);
            }
        }
    }
    out
}

/// Normative 2x vertical chroma upsampling with `[0.25, 0.75]` / `[0.75, 0.25]`
/// mirrored-border filter per ISO/IEC 18181-1.
fn upsample_chroma_v(src: &FloatGrid, dst_h: usize) -> FloatGrid {
    if src.width == 0 || src.height == 0 || dst_h == 0 {
        return FloatGrid::new(src.width, dst_h);
    }
    let mut out = FloatGrid::new(src.width, dst_h);
    for y in 0..src.height {
        let top = src.row(mirror_idx(y as isize - 1, src.height));
        let mid = src.row(y);
        let bot = src.row(mirror_idx(y as isize + 1, src.height));
        let oy = y * 2;
        if oy < dst_h {
            let dst0 = out.row_mut(oy);
            for x in 0..src.width {
                dst0[x] = top[x].mul_add(0.25, mid[x] * 0.75);
            }
        }
        if oy + 1 < dst_h {
            let dst1 = out.row_mut(oy + 1);
            for x in 0..src.width {
                dst1[x] = bot[x].mul_add(0.25, mid[x] * 0.75);
            }
        }
    }
    out
}

fn crop_float_grid(src: &FloatGrid, dst_w: usize, dst_h: usize) -> FloatGrid {
    let mut out = FloatGrid::new(dst_w, dst_h);
    let copy_w = src.width.min(dst_w);
    let copy_h = src.height.min(dst_h);
    for y in 0..copy_h {
        out.row_mut(y)[..copy_w].copy_from_slice(&src.row(y)[..copy_w]);
    }
    out
}

fn upsample_chroma_plane(src: &FloatGrid, dst_w: usize, dst_h: usize) -> FloatGrid {
    let mut cur = src.clone();
    while cur.width < dst_w && cur.width > 0 {
        let next_w = (cur.width * 2).min(dst_w);
        cur = upsample_chroma_h(&cur, next_w);
    }
    while cur.height < dst_h && cur.height > 0 {
        let next_h = (cur.height * 2).min(dst_h);
        cur = upsample_chroma_v(&cur, next_h);
    }
    if cur.width != dst_w || cur.height != dst_h {
        crop_float_grid(&cur, dst_w, dst_h)
    } else {
        cur
    }
}

// ============================================================================
// Normative ISO/IEC 18181-1 5x5 Upsampling (`stage_upsampling.cc`)
// ============================================================================

/// Normative 5x5 upsampling for factor `2`, `4`, or `8` using `ImageMetadata` weights,
/// symmetric 4-quadrant kernel expansion, mirrored border=2, and 5x5 min/max clamping.
fn upsample_5x5_grid(
    src: &FloatGrid,
    factor: u32,
    dst_w: usize,
    dst_h: usize,
    metadata: &ImageMetadata,
) -> FloatGrid {
    if src.width == 0 || src.height == 0 || dst_w == 0 || dst_h == 0 {
        return FloatGrid::new(dst_w, dst_h);
    }
    let weights: &[f32] = match factor {
        2 => &metadata.upsampling2_weights,
        4 => &metadata.upsampling4_weights,
        8 => &metadata.upsampling8_weights,
        _ => return crop_float_grid(src, dst_w, dst_h),
    };

    let n = factor as usize;
    let h = n / 2;
    let mut kernel = vec![0.0f32; n * n * 25];
    for ky in 0..h {
        for kx in 0..h {
            let offset0 = (ky * n + kx) * 25;
            let offset1 = (ky * n + (n - 1 - kx)) * 25;
            let offset2 = ((n - 1 - ky) * n + kx) * 25;
            let offset3 = ((n - 1 - ky) * n + (n - 1 - kx)) * 25;
            for py in 0..5 {
                for px in 0..5 {
                    let j = 5 * ky + py;
                    let i = 5 * kx + px;
                    let my = i.min(j);
                    let mx = i.max(j);
                    let tri = if my == 0 { 0 } else { my * (my - 1) / 2 };
                    let w = weights[5 * h * my - tri + mx - my];
                    kernel[offset0 + py * 5 + px] = w;
                    kernel[offset1 + py * 5 + (4 - px)] = w;
                    kernel[offset2 + (4 - py) * 5 + px] = w;
                    kernel[offset3 + (4 - py) * 5 + (4 - px)] = w;
                }
            }
        }
    }

    let mut out = FloatGrid::new(dst_w, dst_h);
    let mut nb = [0.0f32; 25];
    for y in 0..src.height {
        let row_indices: [usize; 5] =
            std::array::from_fn(|dy| mirror_idx(y as isize + dy as isize - 2, src.height));
        for x in 0..src.width {
            let col_indices: [usize; 5] =
                std::array::from_fn(|dx| mirror_idx(x as isize + dx as isize - 2, src.width));
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for (py, &sy) in row_indices.iter().enumerate() {
                let srow = src.row(sy);
                for (px, &sx) in col_indices.iter().enumerate() {
                    let v = srow[sx];
                    nb[py * 5 + px] = v;
                    if v < min_v {
                        min_v = v;
                    }
                    if v > max_v {
                        max_v = v;
                    }
                }
            }

            let base_y = y * n;
            let base_x = x * n;
            for oy in 0..n {
                let dst_y = base_y + oy;
                if dst_y >= dst_h {
                    break;
                }
                let dst_row = out.row_mut(dst_y);
                for ox in 0..n {
                    let dst_x = base_x + ox;
                    if dst_x >= dst_w {
                        break;
                    }
                    let k = (oy * n + ox) * 25;
                    let mut sum = 0.0f32;
                    for i in 0..25 {
                        sum = nb[i].mul_add(kernel[k + i], sum);
                    }
                    // All-NaN floating-point neighborhoods have no ordered extrema.
                    dst_row[dst_x] = if min_v <= max_v {
                        sum.clamp(min_v, max_v)
                    } else {
                        sum
                    };
                }
            }
        }
    }
    out
}

/// Repeatedly applies normative 5x5 upsampling (`8x`, `4x`, `2x`) until reaching `(dst_w, dst_h)`.
fn upsample_to_target(
    src: &FloatGrid,
    dst_w: usize,
    dst_h: usize,
    metadata: &ImageMetadata,
) -> FloatGrid {
    if src.width == 0 || src.height == 0 || dst_w == 0 || dst_h == 0 {
        return FloatGrid::new(dst_w, dst_h);
    }
    let mut cur = src.clone();
    while cur.width < dst_w || cur.height < dst_h {
        let ratio_x = dst_w.div_ceil(cur.width);
        let ratio_y = dst_h.div_ceil(cur.height);
        let max_ratio = ratio_x.max(ratio_y);
        let factor = if max_ratio >= 8 {
            8
        } else if max_ratio >= 4 {
            4
        } else {
            2
        };
        let next_w = (cur.width * factor as usize).min(dst_w);
        let next_h = (cur.height * factor as usize).min(dst_h);
        cur = upsample_5x5_grid(&cur, factor, next_w, next_h, metadata);
    }
    if cur.width != dst_w || cur.height != dst_h {
        crop_float_grid(&cur, dst_w, dst_h)
    } else {
        cur
    }
}

// ============================================================================
// ISO/IEC 18181-1 Annex J.1: Splines Decoding & Centripetal Catmull-Rom Rendering
// ============================================================================

const SPLINE_POS_LIMIT: i64 = 1i64 << 23;
const SPLINE_DELTA_LIMIT: i64 = 1i64 << 30;

#[derive(Debug, Clone)]
struct QuantSpline {
    quant_points: Vec<(i64, i64)>,
    xyb_dct: [[i32; 32]; 3],
    sigma_dct: [i32; 32],
}

#[derive(Debug, Clone)]
struct ParsedSplines {
    quant_splines: Vec<QuantSpline>,
    quant_adjust: i32,
}

#[inline]
fn validate_spline_pos(x: i64, y: i64) -> Result<(), JxlError> {
    if x >= SPLINE_POS_LIMIT
        || x <= -SPLINE_POS_LIMIT
        || y >= SPLINE_POS_LIMIT
        || y <= -SPLINE_POS_LIMIT
    {
        return Err(JxlError::InvalidBitstream(
            "spline control point out of bounds",
        ));
    }
    Ok(())
}

#[inline]
fn ceil_log2_nonzero_u64(x: u64) -> u64 {
    if x <= 1 {
        0
    } else {
        u64::from(64 - (x - 1).leading_zeros())
    }
}

fn parse_splines(
    br: &mut BitReader<'_>,
    frame_header: &FrameHeader,
) -> Result<ParsedSplines, JxlError> {
    const MAX_NUM_SPLINES: usize = 1 << 24;
    const MAX_NUM_CONTROL_POINTS: usize = 1 << 20;

    let mut dec = EntropyDecoder::parse(br, 6)?;
    dec.begin(br)?;

    let num_splines_minus1 = dec.read_varint(br, 2)? as usize;
    let num_pixels = (frame_header.color_sample_width() as usize)
        .saturating_mul(frame_header.color_sample_height() as usize);
    let max_num_points = MAX_NUM_CONTROL_POINTS.min((num_pixels / 2).max(1));
    let max_num_splines = MAX_NUM_SPLINES.min((num_pixels / 2).max(1));
    if num_splines_minus1 >= max_num_splines || num_splines_minus1 >= max_num_points {
        return Err(JxlError::LimitExceeded("too many splines"));
    }
    let num_splines = num_splines_minus1 + 1;

    let mut start_points = Vec::with_capacity(num_splines.min(4096));
    let mut prev_point = (
        i64::from(dec.read_varint(br, 1)?),
        i64::from(dec.read_varint(br, 1)?),
    );
    validate_spline_pos(prev_point.0, prev_point.1)?;
    start_points.push(prev_point);
    for _ in 1..num_splines {
        let dx = i64::from(unpack_signed(dec.read_varint(br, 1)?));
        let dy = i64::from(unpack_signed(dec.read_varint(br, 1)?));
        prev_point.0 = prev_point
            .0
            .checked_add(dx)
            .ok_or(JxlError::InvalidBitstream("spline start point overflow"))?;
        prev_point.1 = prev_point
            .1
            .checked_add(dy)
            .ok_or(JxlError::InvalidBitstream("spline start point overflow"))?;
        validate_spline_pos(prev_point.0, prev_point.1)?;
        start_points.push(prev_point);
    }

    let quant_adjust = unpack_signed(dec.read_varint(br, 0)?);
    let qa = quant_adjust as f32;
    let inv_quant = if qa >= 0.0 {
        1.0 / (1.0 + qa / 8.0)
    } else {
        1.0 - qa / 8.0
    };
    let area_limit = (1024u64
        .saturating_mul(num_pixels as u64)
        .saturating_add(1u64 << 32))
    .min(1u64 << 42);

    let mut quant_splines = Vec::with_capacity(num_splines.min(4096));
    let mut acc_control_points = num_splines;
    let mut total_estimated_area_reached = 0u64;

    for start_point in start_points {
        let num_points = dec.read_varint(br, 3)? as usize;
        acc_control_points = acc_control_points
            .checked_add(num_points)
            .ok_or(JxlError::LimitExceeded("spline control points overflow"))?;
        if acc_control_points > max_num_points {
            return Err(JxlError::LimitExceeded("too many spline control points"));
        }
        let mut quant_points = Vec::with_capacity(num_points.saturating_add(1).min(4096));
        let mut cur_value = start_point;
        let mut cur_delta = (0i64, 0i64);
        let mut manhattan_distance = 0u64;
        quant_points.push(cur_value);
        for _ in 0..num_points {
            let prev_value = cur_value;
            let delta_x = i64::from(unpack_signed(dec.read_varint(br, 4)?));
            let delta_y = i64::from(unpack_signed(dec.read_varint(br, 4)?));
            if delta_x >= SPLINE_DELTA_LIMIT
                || delta_x <= -SPLINE_DELTA_LIMIT
                || delta_y >= SPLINE_DELTA_LIMIT
                || delta_y <= -SPLINE_DELTA_LIMIT
            {
                return Err(JxlError::InvalidBitstream(
                    "spline delta-delta out of bounds",
                ));
            }
            cur_delta.0 = cur_delta
                .0
                .checked_add(delta_x)
                .ok_or(JxlError::InvalidBitstream("spline delta overflow"))?;
            cur_delta.1 = cur_delta
                .1
                .checked_add(delta_y)
                .ok_or(JxlError::InvalidBitstream("spline delta overflow"))?;
            validate_spline_pos(cur_delta.0, cur_delta.1)?;
            manhattan_distance = manhattan_distance
                .saturating_add(cur_delta.0.unsigned_abs())
                .saturating_add(cur_delta.1.unsigned_abs());
            if manhattan_distance > area_limit {
                return Err(JxlError::LimitExceeded(
                    "spline manhattan distance exceeded",
                ));
            }
            cur_value.0 = cur_value
                .0
                .checked_add(cur_delta.0)
                .ok_or(JxlError::InvalidBitstream("spline control point overflow"))?;
            cur_value.1 = cur_value
                .1
                .checked_add(cur_delta.1)
                .ok_or(JxlError::InvalidBitstream("spline control point overflow"))?;
            validate_spline_pos(cur_value.0, cur_value.1)?;
            if cur_value == prev_value {
                return Err(JxlError::InvalidBitstream(
                    "duplicate consecutive spline control points",
                ));
            }
            quant_points.push(cur_value);
        }

        let mut xyb_dct = [[0i32; 32]; 3];
        for ch_dct in &mut xyb_dct {
            for coeff in ch_dct {
                let v = unpack_signed(dec.read_varint(br, 5)?);
                if v == i32::MIN {
                    return Err(JxlError::InvalidBitstream("invalid spline DCT coefficient"));
                }
                *coeff = v;
            }
        }
        let mut sigma_dct = [0i32; 32];
        for coeff in &mut sigma_dct {
            let v = unpack_signed(dec.read_varint(br, 5)?);
            if v == i32::MIN {
                return Err(JxlError::InvalidBitstream("invalid spline sigma DCT"));
            }
            *coeff = v;
        }

        // Area budget validation per libjxl `QuantizedSpline::Dequantize`.
        let mut color_sum = [0u64; 3];
        for c in 0..3 {
            for &q in &xyb_dct[c] {
                color_sum[c] = color_sum[c]
                    .saturating_add((inv_quant * (q.unsigned_abs() as f32)).ceil() as u64);
            }
        }
        let max_color = color_sum[0].max(color_sum[1]).max(color_sum[2]);
        let logcolor = ceil_log2_nonzero_u64(1u64.saturating_add(max_color)).max(1);
        let weight_limit = ((area_limit as f32 / logcolor as f32)
            / (manhattan_distance.max(1) as f32))
            .sqrt()
            .ceil();
        let mut width_estimate = 0u64;
        for &sq in &sigma_dct {
            let wf = (inv_quant * (sq.unsigned_abs() as f32)).ceil();
            let w = wf.max(1.0).min(weight_limit) as u64;
            width_estimate =
                width_estimate.saturating_add(w.saturating_mul(w).saturating_mul(logcolor));
        }
        total_estimated_area_reached = total_estimated_area_reached
            .saturating_add(width_estimate.saturating_mul(manhattan_distance));
        if total_estimated_area_reached > area_limit {
            return Err(JxlError::LimitExceeded(
                "spline estimated rendering area exceeded",
            ));
        }

        quant_splines.push(QuantSpline {
            quant_points,
            xyb_dct,
            sigma_dct,
        });
    }

    dec.finalize()?;
    Ok(ParsedSplines {
        quant_splines,
        quant_adjust,
    })
}

#[derive(Debug, Default, Clone, Copy)]
struct SplinePoint {
    x: f32,
    y: f32,
}

impl SplinePoint {
    #[inline]
    fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    fn mirror(self, center: Self) -> Self {
        Self {
            x: center.x + center.x - self.x,
            y: center.y + center.y - self.y,
        }
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }

    #[inline]
    fn mul(self, s: f32) -> Self {
        Self {
            x: self.x * s,
            y: self.y * s,
        }
    }

    #[inline]
    fn norm(self) -> f32 {
        self.x.hypot(self.y)
    }
}

struct SplineArc {
    point: SplinePoint,
    length: f32,
}

fn upsample_centripetal_catmull_rom(points: &[SplinePoint]) -> Vec<SplinePoint> {
    if points.len() <= 1 {
        return points.to_vec();
    }
    let mut ext = Vec::with_capacity(points.len() + 2);
    ext.push(points[1].mirror(points[0]));
    ext.extend_from_slice(points);
    ext.push(points[points.len() - 2].mirror(points[points.len() - 1]));

    let mut upsampled = Vec::with_capacity(16 * (ext.len() - 3) + 1);
    for i in 0..(ext.len() - 3) {
        let p = [ext[i], ext[i + 1], ext[i + 2], ext[i + 3]];
        upsampled.push(p[1]);
        let mut t = [0.0f32; 4];
        for k in 1..4 {
            let diff = p[k].sub(p[k - 1]);
            t[k] = t[k - 1] + diff.x.hypot(diff.y).sqrt();
        }
        let dt1 = t[2] - t[1];
        if dt1 <= 0.0 || !dt1.is_finite() {
            continue;
        }
        for step in 1..16 {
            let knot = t[1] + (step as f32 / 16.0) * dt1;
            let mut a = [SplinePoint::default(); 3];
            for k in 0..3 {
                let denom = t[k + 1] - t[k];
                let ratio = if denom > 0.0 {
                    (knot - t[k]) / denom
                } else {
                    0.0
                };
                a[k] = p[k].add(p[k + 1].sub(p[k]).mul(ratio));
            }
            let mut b = [SplinePoint::default(); 2];
            for k in 0..2 {
                let denom = t[k + 2] - t[k];
                let ratio = if denom > 0.0 {
                    (knot - t[k]) / denom
                } else {
                    0.0
                };
                b[k] = a[k].add(a[k + 1].sub(a[k]).mul(ratio));
            }
            upsampled.push(b[0].add(b[1].sub(b[0]).mul((knot - t[1]) / dt1)));
        }
    }
    upsampled.push(points[points.len() - 1]);
    upsampled
}

fn sample_spline_arcs(points: &[SplinePoint]) -> Vec<SplineArc> {
    let upsampled = upsample_centripetal_catmull_rom(points);
    if upsampled.is_empty() {
        return Vec::new();
    }
    let mut current = upsampled[0];
    let mut next_idx = 0usize;
    let mut all_samples = vec![SplineArc {
        point: current,
        length: 1.0,
    }];

    while next_idx < upsampled.len() {
        let mut prev = current;
        let mut arclength = 0.0f32;
        loop {
            if next_idx >= upsampled.len() {
                all_samples.push(SplineArc {
                    point: prev,
                    length: arclength,
                });
                break;
            }
            let next = upsampled[next_idx];
            let d = next.sub(prev).norm();
            if d > 0.0 && arclength + d >= 1.0 {
                current = prev.add(next.sub(prev).mul((1.0 - arclength) / d));
                all_samples.push(SplineArc {
                    point: current,
                    length: 1.0,
                });
                break;
            }
            arclength += d;
            prev = next;
            next_idx += 1;
        }
    }
    all_samples
}

#[inline]
fn continuous_idct(dct: &[f32; 32], t: f32) -> f32 {
    let mut res = dct[0];
    for (i, &c) in dct.iter().enumerate().skip(1) {
        let theta = (i as f32) * (std::f32::consts::PI / 32.0) * (t + 0.5);
        res += std::f32::consts::SQRT_2 * c * theta.cos();
    }
    res
}

#[allow(clippy::excessive_precision)]
#[inline]
fn erf_approx(x: f32) -> f32 {
    let ax = x.abs();
    let d1 = ax * 7.77394369e-02 + 2.05260015e-04;
    let d2 = d1 * ax + 2.32120216e-01;
    let d3 = d2 * ax + 2.77820801e-01;
    let d4 = d3 * ax + 1.0;
    let d5 = d4 * d4;
    let inv_d5 = 1.0 / d5;
    let result = -inv_d5 * inv_d5 + 1.0;
    if x < 0.0 { -result } else { result }
}

fn render_splines(
    color_floats: &mut [FloatGrid; 3],
    splines: &ParsedSplines,
    base_correlations_xb: Option<(f32, f32)>,
) {
    const CHANNEL_WEIGHTS: [f32; 4] = [0.0042, 0.075, 0.07, 0.3333];
    let grid_w = color_floats[0].width as i32;
    let grid_h = color_floats[0].height as i32;
    let qa = splines.quant_adjust as f32;
    let inverted_qa = if qa >= 0.0 {
        1.0 / (1.0 + qa / 8.0)
    } else {
        1.0 - qa / 8.0
    };
    let (corr_x, corr_b) = base_correlations_xb.unwrap_or((0.0, 1.0));

    for qs in &splines.quant_splines {
        let points: Vec<SplinePoint> = qs
            .quant_points
            .iter()
            .map(|&(x, y)| SplinePoint::new(x as f32, y as f32))
            .collect();
        let mut xyb_dct = [[0.0f32; 32]; 3];
        for c in 0..3 {
            for i in 0..32 {
                xyb_dct[c][i] = (qs.xyb_dct[c][i] as f32) * CHANNEL_WEIGHTS[c] * inverted_qa;
            }
        }
        for i in 0..32 {
            let y_val = xyb_dct[1][i];
            xyb_dct[0][i] += corr_x * y_val;
            xyb_dct[2][i] += corr_b * y_val;
        }
        let mut sigma_dct = [0.0f32; 32];
        for (dst, &q) in sigma_dct.iter_mut().zip(&qs.sigma_dct) {
            *dst = (q as f32) * CHANNEL_WEIGHTS[3] * inverted_qa;
        }

        let all_samples = sample_spline_arcs(&points);
        if all_samples.is_empty() {
            continue;
        }
        let arclength = (all_samples.len() as f32) - 2.0 + all_samples.last().unwrap().length;
        for (i, arc) in all_samples.iter().enumerate() {
            let arclength_from_start = if arclength <= 0.0 {
                0.0
            } else {
                ((i as f32) / arclength).min(1.0)
            };
            let t = 31.0 * arclength_from_start;
            let sigma = continuous_idct(&sigma_dct, t);
            if !(sigma.is_finite() && sigma.abs() >= 1e-7 && (1.0 / sigma).is_finite()) {
                continue;
            }
            let inv_sigma = 1.0 / sigma;
            let values = [
                continuous_idct(&xyb_dct[0], t) * arc.length,
                continuous_idct(&xyb_dct[1], t) * arc.length,
                continuous_idct(&xyb_dct[2], t) * arc.length,
            ];
            let max_color = 0.01f32
                .max(values[0].abs())
                .max(values[1].abs())
                .max(values[2].abs());
            let max_distance = (-2.0 * sigma * sigma * (0.1f32.ln() * 3.0 - max_color.ln()))
                .max(0.0)
                .sqrt();

            let xbegin = 0.max((arc.point.x - max_distance + 0.5).floor() as i32) as usize;
            let xend = grid_w
                .min((arc.point.x + max_distance + 1.5).floor() as i32)
                .max(0) as usize;
            let ybegin = 0.max((arc.point.y - max_distance + 0.5).floor() as i32) as usize;
            let yend = grid_h
                .min((arc.point.y + max_distance + 1.5).floor() as i32)
                .max(0) as usize;

            for (ch, grid) in color_floats.iter_mut().enumerate() {
                let x_lim = xend.min(grid.width);
                let y_lim = yend.min(grid.height);
                for y in ybegin..y_lim {
                    let dy = (y as f32) - arc.point.y;
                    let row = grid.row_mut(y);
                    for (x, sample) in row.iter_mut().enumerate().take(x_lim).skip(xbegin) {
                        let dx = (x as f32) - arc.point.x;
                        let distance = dx.hypot(dy);
                        const SQRT_0125: f32 = 0.353_553_38;
                        let factor = erf_approx((0.5 * distance + SQRT_0125) * inv_sigma)
                            - erf_approx((0.5 * distance - SQRT_0125) * inv_sigma);
                        *sample += 0.25 * values[ch] * sigma * factor * factor;
                    }
                }
            }
        }
    }
}

// ============================================================================
// ISO/IEC 18181-1 Annex J.3: Noise Synthesis (`XorShift128Plus` + 5x5 Kernel)
// ============================================================================

#[derive(Debug, Clone)]
struct NoiseParameters {
    lut: [f32; 8],
}

fn parse_noise(br: &mut BitReader<'_>) -> Result<NoiseParameters, JxlError> {
    let mut lut = [0.0f32; 8];
    for slot in &mut lut {
        *slot = (br.read_bits(10)? as f32) / 1024.0;
    }
    Ok(NoiseParameters { lut })
}

struct XorShift128Plus {
    s0: [Wrapping<u64>; 8],
    s1: [Wrapping<u64>; 8],
}

impl XorShift128Plus {
    fn new(seed0: u64, seed1: u64) -> Self {
        let seed0 = Wrapping(seed0);
        let seed1 = Wrapping(seed1);
        let mut s0 = [Wrapping(0u64); 8];
        let mut s1 = [Wrapping(0u64); 8];
        s0[0] = split_mix_64(seed0 + Wrapping(0x9E37_79B9_7F4A_7C15));
        s1[0] = split_mix_64(seed1 + Wrapping(0x9E37_79B9_7F4A_7C15));
        for i in 1..8 {
            s0[i] = split_mix_64(s0[i - 1]);
            s1[i] = split_mix_64(s1[i - 1]);
        }
        Self { s0, s1 }
    }

    #[inline]
    fn get_u32_bits(&mut self) -> [u32; 16] {
        let mut out = [0u32; 16];
        for i in 0..8 {
            let mut s1 = self.s0[i];
            let s0 = self.s1[i];
            let ret = (s1 + s0).0;
            self.s0[i] = s0;
            s1 ^= s1 << 23;
            self.s1[i] = s1 ^ (s0 ^ (s1 >> 18) ^ (s0 >> 5));
            out[2 * i] = (ret & 0xffff_ffff) as u32;
            out[2 * i + 1] = (ret >> 32) as u32;
        }
        out
    }
}

#[inline]
fn split_mix_64(z: Wrapping<u64>) -> Wrapping<u64> {
    let z = (z ^ (z >> 30)) * Wrapping(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)) * Wrapping(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn render_noise(
    frame_header: &FrameHeader,
    visible_frames_num: usize,
    invisible_frames_num: usize,
    base_correlations_xb: Option<(f32, f32)>,
    color_floats: &mut [FloatGrid; 3],
    params: &NoiseParameters,
) {
    let width = (frame_header.width as usize)
        .min(color_floats[0].width)
        .min(color_floats[1].width)
        .min(color_floats[2].width);
    let height = (frame_header.height as usize)
        .min(color_floats[0].height)
        .min(color_floats[1].height)
        .min(color_floats[2].height);
    if width == 0 || height == 0 {
        return;
    }
    let group_dim = frame_header.group_dim() as usize;
    let groups_per_row = width.div_ceil(group_dim);
    let num_groups = groups_per_row * height.div_ceil(group_dim);
    let seed0 = ((visible_frames_num as u64) << 32) + (invisible_frames_num as u64);

    let mut raw_noise = [
        FloatGrid::new(width, height),
        FloatGrid::new(width, height),
        FloatGrid::new(width, height),
    ];

    for g_idx in 0..num_groups {
        let gx = g_idx % groups_per_row;
        let gy = g_idx / groups_per_row;
        let x0 = gx * group_dim;
        let y0 = gy * group_dim;
        let gw = group_dim.min(width - x0);
        let gh = group_dim.min(height - y0);
        let seed1 = ((x0 as u64) << 32) + (y0 as u64);
        let width_n2 = gw.div_ceil(16);
        let mut rng = XorShift128Plus::new(seed0, seed1);

        for c in &mut raw_noise {
            for y in 0..gh {
                for bx in 0..width_n2 {
                    let bits = rng.get_u32_bits();
                    for (k, &b) in bits.iter().enumerate() {
                        let dx = bx * 16 + k;
                        if dx < gw {
                            let f = f32::from_bits((b >> 9) | 0x3f80_0000);
                            c.set(x0 + dx, y0 + y, f);
                        }
                    }
                }
            }
        }
    }

    let mut convolved = [
        FloatGrid::new(width, height),
        FloatGrid::new(width, height),
        FloatGrid::new(width, height),
    ];
    for (src, dst) in raw_noise.iter().zip(convolved.iter_mut()) {
        for y in 0..height {
            for x in 0..width {
                let mut sum = 0.0f32;
                for dy in -2isize..=2 {
                    let sy = mirror_idx(y as isize + dy, height);
                    let row = src.row(sy);
                    for dx in -2isize..=2 {
                        let sx = mirror_idx(x as isize + dx, width);
                        sum += row[sx] * 0.16;
                    }
                }
                dst.set(x, y, sum - src.get(x, y) * 4.0);
            }
        }
    }

    let (corr_x, corr_b) = base_correlations_xb.unwrap_or((0.0, 1.0));
    let mut lut = [0.0f32; 9];
    lut[..8].copy_from_slice(&params.lut);
    lut[8] = params.lut[7];

    for y in 0..height {
        for x in 0..width {
            let gx = color_floats[0].get(x, y);
            let gy = color_floats[1].get(x, y);
            let nx_raw = convolved[0].get(x, y);
            let ny_raw = convolved[1].get(x, y);
            let nb_raw = convolved[2].get(x, y);

            let in_scaled_x = ((gx + gy) * 3.0).max(0.0);
            let in_scaled_y = ((gy - gx) * 3.0).max(0.0);
            let ix = (in_scaled_x as usize).min(7);
            let fx = in_scaled_x - (ix as f32);
            let iy = (in_scaled_y as usize).min(7);
            let fy = in_scaled_y - (iy as f32);

            let sx = (lut[ix + 1] - lut[ix]) * fx + lut[ix];
            let sy = (lut[iy + 1] - lut[iy]) * fy + lut[iy];
            let nx = 0.22 * sx * (0.0078125 * nx_raw + 0.9921875 * nb_raw);
            let ny = 0.22 * sy * (0.0078125 * ny_raw + 0.9921875 * nb_raw);

            color_floats[0].set(x, y, gx + corr_x * (nx + ny) + nx - ny);
            color_floats[1].set(x, y, gy + nx + ny);
            color_floats[2].set(x, y, color_floats[2].get(x, y) + corr_b * (nx + ny));
        }
    }
}

#[inline]
fn mirror_idx(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if idx < 0 {
        idx = -(idx + 1);
    }
    if (idx as usize) >= len {
        idx = (2 * len as isize - 1 - idx).max(0);
    }
    (idx as usize).min(len - 1)
}

// ============================================================================
// ISO/IEC 18181-1 Annex J.4: Patches & Frame Blending (Shared Blending Math)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatchBlendMode {
    None = 0,
    Replace = 1,
    Add = 2,
    Mul = 3,
    BlendAbove = 4,
    BlendBelow = 5,
    AlphaWeightedAddAbove = 6,
    AlphaWeightedAddBelow = 7,
}

impl PatchBlendMode {
    fn from_u32(v: u32) -> Result<Self, JxlError> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Replace),
            2 => Ok(Self::Add),
            3 => Ok(Self::Mul),
            4 => Ok(Self::BlendAbove),
            5 => Ok(Self::BlendBelow),
            6 => Ok(Self::AlphaWeightedAddAbove),
            7 => Ok(Self::AlphaWeightedAddBelow),
            _ => Err(JxlError::InvalidBitstream("invalid PatchBlendMode")),
        }
    }

    const fn from_frame_blend_mode(m: BlendMode) -> Self {
        match m {
            BlendMode::Replace => Self::Replace,
            BlendMode::Add => Self::Add,
            BlendMode::Mul => Self::Mul,
            BlendMode::Blend => Self::BlendAbove,
            BlendMode::MulAdd => Self::AlphaWeightedAddAbove,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ChannelBlendOp {
    mode: PatchBlendMode,
    alpha_channel: usize,
    clamp: bool,
}

/// Blends a single pixel `(bg[..], fg[..])` into `out[..]` without in-place alpha corruption,
/// matching `libjxl/blending.cc` and `libjxl/alpha.cc`.
#[inline]
fn blend_pixel(
    bg: &[f32],
    fg: &[f32],
    out: &mut [f32],
    color_op: ChannelBlendOp,
    ec_ops: &[ChannelBlendOp],
    ec_info: &[ExtraChannelInfo],
) {
    let num_ec = ec_info.len();
    let has_alpha = ec_info.iter().any(|e| e.is_alpha());

    // Blend extra channels first using pre-blending alpha values from `bg` and `fg`.
    for (i, &op) in ec_ops.iter().enumerate().take(num_ec) {
        let ch = 3 + i;
        if ch >= out.len() || ch >= bg.len() || ch >= fg.len() {
            break;
        }
        let bg_v = bg[ch];
        let fg_v = fg[ch];
        out[ch] = match op.mode {
            PatchBlendMode::None => bg_v,
            PatchBlendMode::Replace => fg_v,
            PatchBlendMode::Add => bg_v + fg_v,
            PatchBlendMode::Mul => {
                let sv = if op.clamp { fg_v.clamp(0.0, 1.0) } else { fg_v };
                bg_v * sv
            }
            PatchBlendMode::BlendAbove => {
                let a_ch = 3 + op.alpha_channel;
                let bga = bg.get(a_ch).copied().unwrap_or(1.0);
                let fga_raw = fg.get(a_ch).copied().unwrap_or(1.0);
                let fga = if op.clamp {
                    fga_raw.clamp(0.0, 1.0)
                } else {
                    fga_raw
                };
                if ch == a_ch {
                    1.0 - (1.0 - fga) * (1.0 - bga)
                } else {
                    let premul = ec_info
                        .get(op.alpha_channel)
                        .and_then(|e| e.alpha_associated())
                        .unwrap_or(false);
                    if premul {
                        fg_v + bg_v * (1.0 - fga)
                    } else {
                        let new_a = 1.0 - (1.0 - fga) * (1.0 - bga);
                        let rnew_a = if new_a > 0.0 { 1.0 / new_a } else { 0.0 };
                        (fg_v * fga + bg_v * bga * (1.0 - fga)) * rnew_a
                    }
                }
            }
            PatchBlendMode::BlendBelow => {
                let a_ch = 3 + op.alpha_channel;
                let fga = fg.get(a_ch).copied().unwrap_or(1.0);
                let bga_raw = bg.get(a_ch).copied().unwrap_or(1.0);
                let bga = if op.clamp {
                    bga_raw.clamp(0.0, 1.0)
                } else {
                    bga_raw
                };
                if ch == a_ch {
                    1.0 - (1.0 - bga) * (1.0 - fga)
                } else {
                    let premul = ec_info
                        .get(op.alpha_channel)
                        .and_then(|e| e.alpha_associated())
                        .unwrap_or(false);
                    if premul {
                        bg_v + fg_v * (1.0 - bga)
                    } else {
                        let new_a = 1.0 - (1.0 - bga) * (1.0 - fga);
                        let rnew_a = if new_a > 0.0 { 1.0 / new_a } else { 0.0 };
                        (bg_v * bga + fg_v * fga * (1.0 - bga)) * rnew_a
                    }
                }
            }
            PatchBlendMode::AlphaWeightedAddAbove => {
                let a_ch = 3 + op.alpha_channel;
                if ch == a_ch {
                    bg_v
                } else {
                    let fga_raw = fg.get(a_ch).copied().unwrap_or(1.0);
                    let fga = if op.clamp {
                        fga_raw.clamp(0.0, 1.0)
                    } else {
                        fga_raw
                    };
                    bg_v + fg_v * fga
                }
            }
            PatchBlendMode::AlphaWeightedAddBelow => {
                let a_ch = 3 + op.alpha_channel;
                if ch == a_ch {
                    fg_v
                } else {
                    let bga_raw = bg.get(a_ch).copied().unwrap_or(1.0);
                    let bga = if op.clamp {
                        bga_raw.clamp(0.0, 1.0)
                    } else {
                        bga_raw
                    };
                    fg_v + bg_v * bga
                }
            }
        };
    }

    // Blend color channels `0..3`.
    match color_op.mode {
        PatchBlendMode::None => {
            out[0] = bg[0];
            out[1] = bg[1];
            out[2] = bg[2];
        }
        PatchBlendMode::Replace => {
            out[0] = fg[0];
            out[1] = fg[1];
            out[2] = fg[2];
        }
        PatchBlendMode::Add => {
            out[0] = bg[0] + fg[0];
            out[1] = bg[1] + fg[1];
            out[2] = bg[2] + fg[2];
        }
        PatchBlendMode::Mul => {
            for c in 0..3 {
                let sv = if color_op.clamp {
                    fg[c].clamp(0.0, 1.0)
                } else {
                    fg[c]
                };
                out[c] = bg[c] * sv;
            }
        }
        PatchBlendMode::BlendAbove => {
            if !has_alpha {
                out[0] = fg[0];
                out[1] = fg[1];
                out[2] = fg[2];
            } else {
                let a_ch = 3 + color_op.alpha_channel;
                let bga = bg.get(a_ch).copied().unwrap_or(1.0);
                let fga_raw = fg.get(a_ch).copied().unwrap_or(1.0);
                let fga = if color_op.clamp {
                    fga_raw.clamp(0.0, 1.0)
                } else {
                    fga_raw
                };
                let new_a = 1.0 - (1.0 - fga) * (1.0 - bga);
                let premul = ec_info
                    .get(color_op.alpha_channel)
                    .and_then(|e| e.alpha_associated())
                    .unwrap_or(false);
                if premul {
                    for c in 0..3 {
                        out[c] = fg[c] + bg[c] * (1.0 - fga);
                    }
                } else {
                    let rnew_a = if new_a > 0.0 { 1.0 / new_a } else { 0.0 };
                    for c in 0..3 {
                        out[c] = (fg[c] * fga + bg[c] * bga * (1.0 - fga)) * rnew_a;
                    }
                }
                if a_ch < out.len() {
                    out[a_ch] = new_a;
                }
            }
        }
        PatchBlendMode::BlendBelow => {
            if !has_alpha {
                out[0] = fg[0];
                out[1] = fg[1];
                out[2] = fg[2];
            } else {
                let a_ch = 3 + color_op.alpha_channel;
                let fga = fg.get(a_ch).copied().unwrap_or(1.0);
                let bga_raw = bg.get(a_ch).copied().unwrap_or(1.0);
                let bga = if color_op.clamp {
                    bga_raw.clamp(0.0, 1.0)
                } else {
                    bga_raw
                };
                let new_a = 1.0 - (1.0 - bga) * (1.0 - fga);
                let premul = ec_info
                    .get(color_op.alpha_channel)
                    .and_then(|e| e.alpha_associated())
                    .unwrap_or(false);
                if premul {
                    for c in 0..3 {
                        out[c] = bg[c] + fg[c] * (1.0 - bga);
                    }
                } else {
                    let rnew_a = if new_a > 0.0 { 1.0 / new_a } else { 0.0 };
                    for c in 0..3 {
                        out[c] = (bg[c] * bga + fg[c] * fga * (1.0 - bga)) * rnew_a;
                    }
                }
                if a_ch < out.len() {
                    out[a_ch] = new_a;
                }
            }
        }
        PatchBlendMode::AlphaWeightedAddAbove => {
            if !has_alpha {
                out[0] = bg[0] + fg[0];
                out[1] = bg[1] + fg[1];
                out[2] = bg[2] + fg[2];
            } else {
                let a_ch = 3 + color_op.alpha_channel;
                let fga_raw = fg.get(a_ch).copied().unwrap_or(1.0);
                let fga = if color_op.clamp {
                    fga_raw.clamp(0.0, 1.0)
                } else {
                    fga_raw
                };
                for c in 0..3 {
                    out[c] = bg[c] + fg[c] * fga;
                }
            }
        }
        PatchBlendMode::AlphaWeightedAddBelow => {
            if !has_alpha {
                out[0] = bg[0] + fg[0];
                out[1] = bg[1] + fg[1];
                out[2] = bg[2] + fg[2];
            } else {
                let a_ch = 3 + color_op.alpha_channel;
                let bga_raw = bg.get(a_ch).copied().unwrap_or(1.0);
                let bga = if color_op.clamp {
                    bga_raw.clamp(0.0, 1.0)
                } else {
                    bga_raw
                };
                for c in 0..3 {
                    out[c] = fg[c] + bg[c] * bga;
                }
            }
        }
    }
}

#[derive(Debug)]
struct ParsedPatchTarget {
    x: usize,
    y: usize,
    modes: Vec<ChannelBlendOp>,
}

#[derive(Debug)]
struct ParsedPatchRef {
    ref_idx: usize,
    x0: usize,
    y0: usize,
    width: usize,
    height: usize,
    targets: Vec<ParsedPatchTarget>,
}

fn parse_patches(
    br: &mut BitReader<'_>,
    image_header: &ImageHeader,
    frame_header: &FrameHeader,
    ref_frames: &[Option<RefFrame>; 4],
) -> Result<Vec<ParsedPatchRef>, JxlError> {
    let num_extra = image_header.metadata.ec_info.len();
    let blendings_stride = num_extra + 1;

    let mut dec = EntropyDecoder::parse(br, 10)?;
    dec.begin(br)?;

    let frame_w = frame_header.color_sample_width() as usize;
    let frame_h = frame_header.color_sample_height() as usize;
    let num_pixels = (frame_w as u64).saturating_mul(frame_h as u64);
    let max_ref_patches = (1024u64 + num_pixels / 4).min(1u64 << 24) as usize;
    let max_patches = max_ref_patches.saturating_mul(4);
    let max_blending_infos = max_patches.saturating_mul(4);

    let num_refs = dec.read_varint(br, 0)? as usize;
    if num_refs > max_ref_patches {
        return Err(JxlError::LimitExceeded("too many patch references"));
    }

    let mut refs = Vec::with_capacity(num_refs.min(1024));
    let mut total_patches = 0usize;
    for _ in 0..num_refs {
        let ref_idx = dec.read_varint(br, 1)? as usize;
        if ref_idx >= 4 {
            return Err(JxlError::InvalidBitstream("patch ref_idx >= 4"));
        }
        let Some(ref rf) = ref_frames[ref_idx] else {
            return Err(JxlError::InvalidBitstream("patch references empty slot"));
        };
        if !rf.is_in_xyb {
            return Err(JxlError::InvalidBitstream(
                "patches cannot use reference frames saved after color transform",
            ));
        }
        if rf.channels.len() < 3 + num_extra {
            return Err(JxlError::InvalidBitstream(
                "patch reference frame missing channels",
            ));
        }
        let ref_w = rf.channels[0].width;
        let ref_h = rf.channels[0].height;

        let x0 = dec.read_varint(br, 3)? as usize;
        let y0 = dec.read_varint(br, 3)? as usize;
        let width = (dec.read_varint(br, 2)? as usize)
            .checked_add(1)
            .ok_or(JxlError::InvalidBitstream("patch width overflow"))?;
        let height = (dec.read_varint(br, 2)? as usize)
            .checked_add(1)
            .ok_or(JxlError::InvalidBitstream("patch height overflow"))?;
        if width > ref_w || height > ref_h || x0 > ref_w - width || y0 > ref_h - height {
            return Err(JxlError::InvalidBitstream(
                "patch source rectangle out of reference frame bounds",
            ));
        }
        if width > frame_w || height > frame_h {
            return Err(JxlError::InvalidBitstream(
                "patch dimensions exceed target frame bounds",
            ));
        }

        let count = (dec.read_varint(br, 7)? as usize)
            .checked_add(1)
            .ok_or(JxlError::LimitExceeded("patch count overflow"))?;
        total_patches = total_patches
            .checked_add(count)
            .ok_or(JxlError::LimitExceeded("total patches overflow"))?;
        if total_patches > max_patches
            || total_patches
                .checked_mul(blendings_stride)
                .is_none_or(|n| n > max_blending_infos)
        {
            return Err(JxlError::LimitExceeded("too many total patches"));
        }

        let mut prev_xy: Option<(usize, usize)> = None;
        let mut targets = Vec::with_capacity(count.min(1024));
        for _ in 0..count {
            let (x, y) = if let Some((px, py)) = prev_xy {
                let dx = i64::from(unpack_signed(dec.read_varint(br, 6)?));
                let dy = i64::from(unpack_signed(dec.read_varint(br, 6)?));
                let nx = (px as i64)
                    .checked_add(dx)
                    .ok_or(JxlError::InvalidBitstream("patch x overflow"))?;
                let ny = (py as i64)
                    .checked_add(dy)
                    .ok_or(JxlError::InvalidBitstream("patch y overflow"))?;
                if nx < 0 || ny < 0 {
                    return Err(JxlError::InvalidBitstream(
                        "negative patch target coordinates",
                    ));
                }
                (nx as usize, ny as usize)
            } else {
                (
                    dec.read_varint(br, 4)? as usize,
                    dec.read_varint(br, 4)? as usize,
                )
            };
            if x > frame_w - width || y > frame_h - height {
                return Err(JxlError::InvalidBitstream(
                    "patch target rectangle out of frame bounds",
                ));
            }
            prev_xy = Some((x, y));

            let mut modes = Vec::with_capacity(blendings_stride);
            for _ in 0..blendings_stride {
                let raw_mode = dec.read_varint(br, 5)?;
                let mode = PatchBlendMode::from_u32(raw_mode)?;
                let alpha_channel = if raw_mode >= 4 && num_extra > 1 {
                    let a = dec.read_varint(br, 8)? as usize;
                    if a >= num_extra {
                        return Err(JxlError::InvalidBitstream(
                            "patch alpha_channel out of range",
                        ));
                    }
                    a
                } else {
                    0
                };
                let clamp = if raw_mode >= 3 {
                    dec.read_varint(br, 9)? != 0
                } else {
                    false
                };
                modes.push(ChannelBlendOp {
                    mode,
                    alpha_channel,
                    clamp,
                });
            }
            targets.push(ParsedPatchTarget { x, y, modes });
        }
        refs.push(ParsedPatchRef {
            ref_idx,
            x0,
            y0,
            width,
            height,
            targets,
        });
    }
    dec.finalize()?;
    Ok(refs)
}

fn apply_patches(
    channels: &mut [FloatGrid],
    patches: &[ParsedPatchRef],
    ref_frames: &[Option<RefFrame>; 4],
    ec_info: &[ExtraChannelInfo],
) -> Result<(), JxlError> {
    let total_ch = channels.len();
    if total_ch < 3 + ec_info.len() {
        return Err(JxlError::InvalidBitstream(
            "insufficient channels for patch application",
        ));
    }
    let mut bg_buf = vec![0.0f32; total_ch];
    let mut fg_buf = vec![0.0f32; total_ch];
    let mut out_buf = vec![0.0f32; total_ch];

    for pref in patches {
        let Some(ref rf) = ref_frames[pref.ref_idx] else {
            return Err(JxlError::InvalidBitstream("patch references empty slot"));
        };
        if !rf.is_in_xyb || rf.channels.len() < total_ch {
            return Err(JxlError::InvalidBitstream("invalid patch reference frame"));
        }
        for target in &pref.targets {
            if target.modes.len() < 1 + ec_info.len() {
                continue;
            }
            let color_op = target.modes[0];
            let ec_ops = &target.modes[1..1 + ec_info.len()];
            for dy in 0..pref.height {
                let Some(sy) = pref.y0.checked_add(dy) else {
                    continue;
                };
                let Some(ty) = target.y.checked_add(dy) else {
                    continue;
                };
                if sy >= rf.channels[0].height || ty >= channels[0].height {
                    continue;
                }
                for dx in 0..pref.width {
                    let Some(sx) = pref.x0.checked_add(dx) else {
                        continue;
                    };
                    let Some(tx) = target.x.checked_add(dx) else {
                        continue;
                    };
                    if sx >= rf.channels[0].width || tx >= channels[0].width {
                        continue;
                    }
                    for c in 0..total_ch {
                        if ty < channels[c].height && tx < channels[c].width {
                            bg_buf[c] = channels[c].get(tx, ty);
                        } else {
                            bg_buf[c] = 0.0;
                        }
                        if sy < rf.channels[c].height && sx < rf.channels[c].width {
                            fg_buf[c] = rf.channels[c].get(sx, sy);
                        } else {
                            fg_buf[c] = 0.0;
                        }
                    }
                    blend_pixel(&bg_buf, &fg_buf, &mut out_buf, color_op, ec_ops, ec_info);
                    for c in 0..total_ch {
                        if ty < channels[c].height && tx < channels[c].width {
                            channels[c].set(tx, ty, out_buf[c]);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Builds the full-canvas background for Stage (9) blending by copying each channel from
/// its configured `ref_frames[source]` slot (or zeroes if empty), validating `!is_in_xyb`.
fn build_blending_background(
    ref_frames: &[Option<RefFrame>; 4],
    frame_header: &FrameHeader,
    canvas_w: usize,
    canvas_h: usize,
    num_ec: usize,
) -> Result<Vec<FloatGrid>, JxlError> {
    let total_ch = 3 + num_ec;
    let mut bg = Vec::with_capacity(total_ch);

    let color_src = frame_header.blending_info.source as usize;
    if color_src >= 4 {
        return Err(JxlError::InvalidBitstream("blending source >= 4"));
    }
    if let Some(ref rf) = ref_frames[color_src] {
        if rf.is_in_xyb {
            return Err(JxlError::InvalidBitstream(
                "cannot blend with reference frame saved before color transform",
            ));
        }
        if rf.channels.len() < 3 {
            return Err(JxlError::InvalidBitstream(
                "reference frame missing color channels",
            ));
        }
        for ch_grid in rf.channels.iter().take(3) {
            if ch_grid.width < canvas_w || ch_grid.height < canvas_h {
                return Err(JxlError::InvalidBitstream(
                    "cannot use cropped reference frame as blending background",
                ));
            }
            bg.push(if ch_grid.width == canvas_w && ch_grid.height == canvas_h {
                ch_grid.clone()
            } else {
                crop_float_grid(ch_grid, canvas_w, canvas_h)
            });
        }
    } else {
        for _ in 0..3 {
            bg.push(FloatGrid::new(canvas_w, canvas_h));
        }
    }

    for ec in 0..num_ec {
        let ec_b = frame_header
            .ec_blending_info
            .get(ec)
            .unwrap_or(&frame_header.blending_info);
        let ec_src = ec_b.source as usize;
        if ec_src >= 4 {
            return Err(JxlError::InvalidBitstream("EC blending source >= 4"));
        }
        if let Some(ref rf) = ref_frames[ec_src] {
            if rf.is_in_xyb {
                return Err(JxlError::InvalidBitstream(
                    "cannot blend EC with reference frame saved before color transform",
                ));
            }
            if let Some(ch) = rf.channels.get(3 + ec) {
                if ch.width < canvas_w || ch.height < canvas_h {
                    return Err(JxlError::InvalidBitstream(
                        "cannot use cropped EC reference frame as blending background",
                    ));
                }
                bg.push(if ch.width == canvas_w && ch.height == canvas_h {
                    ch.clone()
                } else {
                    crop_float_grid(ch, canvas_w, canvas_h)
                });
            } else {
                bg.push(FloatGrid::new(canvas_w, canvas_h));
            }
        } else {
            bg.push(FloatGrid::new(canvas_w, canvas_h));
        }
    }

    Ok(bg)
}

fn blend_onto_canvas(
    canvas: &mut [FloatGrid],
    frame_chs: &[FloatGrid],
    frame_header: &FrameHeader,
    image_header: &ImageHeader,
) -> Result<(), JxlError> {
    let ec_info = &image_header.metadata.ec_info;
    let num_ec = ec_info.len();
    let total_ch = 3 + num_ec;
    if canvas.len() < total_ch || frame_chs.len() < total_ch {
        return Err(JxlError::InvalidBitstream(
            "channel count mismatch during canvas blending",
        ));
    }

    let color_op = ChannelBlendOp {
        mode: PatchBlendMode::from_frame_blend_mode(frame_header.blending_info.mode),
        alpha_channel: frame_header.blending_info.alpha_channel as usize,
        clamp: frame_header.blending_info.clamp,
    };
    let ec_ops: Vec<ChannelBlendOp> = (0..num_ec)
        .map(|ec| {
            let b = frame_header
                .ec_blending_info
                .get(ec)
                .unwrap_or(&frame_header.blending_info);
            ChannelBlendOp {
                mode: PatchBlendMode::from_frame_blend_mode(b.mode),
                alpha_channel: b.alpha_channel as usize,
                clamp: b.clamp,
            }
        })
        .collect();

    let src_w = frame_chs[0].width;
    let src_h = frame_chs[0].height;
    let dst_w = canvas[0].width as i64;
    let dst_h = canvas[0].height as i64;
    let x0 = i64::from(frame_header.x0);
    let y0 = i64::from(frame_header.y0);

    let mut bg_buf = vec![0.0f32; total_ch];
    let mut fg_buf = vec![0.0f32; total_ch];
    let mut out_buf = vec![0.0f32; total_ch];

    for sy in 0..src_h {
        let Some(dy_i64) = y0.checked_add(sy as i64) else {
            continue;
        };
        if dy_i64 < 0 || dy_i64 >= dst_h {
            continue;
        }
        let dy = dy_i64 as usize;
        for sx in 0..src_w {
            let Some(dx_i64) = x0.checked_add(sx as i64) else {
                continue;
            };
            if dx_i64 < 0 || dx_i64 >= dst_w {
                continue;
            }
            let dx = dx_i64 as usize;
            for c in 0..total_ch {
                bg_buf[c] = canvas[c].get(dx, dy);
                fg_buf[c] = if sy < frame_chs[c].height && sx < frame_chs[c].width {
                    frame_chs[c].get(sx, sy)
                } else {
                    0.0
                };
            }
            blend_pixel(&bg_buf, &fg_buf, &mut out_buf, color_op, &ec_ops, ec_info);
            for c in 0..total_ch {
                canvas[c].set(dx, dy, out_buf[c]);
            }
        }
    }
    Ok(())
}

/// Composites all `ExtraChannelType::SpotColour` channels onto RGB channels `0..3`
/// per `libjxl/render_pipeline/stage_spot.cc`.
fn apply_spot_colors(channels: &mut [FloatGrid], ec_info: &[ExtraChannelInfo]) {
    if channels.len() < 3 {
        return;
    }
    for (ec_idx, info) in ec_info.iter().enumerate() {
        let ExtraChannelType::SpotColour {
            red,
            green,
            blue,
            solidity,
        } = info.ty
        else {
            continue;
        };
        let spot_ch = 3 + ec_idx;
        if spot_ch >= channels.len() {
            continue;
        }
        let tint = [red, green, blue];
        let (color_part, ec_part) = channels.split_at_mut(3);
        let spot_data = &ec_part[ec_idx].data;
        for (c, &tc) in tint.iter().enumerate() {
            let dst = &mut color_part[c].data;
            let len = dst.len().min(spot_data.len());
            for i in 0..len {
                let mix = solidity * spot_data[i];
                dst[i] = mix * tc + (1.0 - mix) * dst[i];
            }
        }
    }
}

fn apply_orientation(grid: &FloatGrid, orientation: u32) -> FloatGrid {
    let w = grid.width;
    let h = grid.height;
    match orientation {
        1 => grid.clone(),
        2 => {
            let mut out = FloatGrid::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    out.set(w - 1 - x, y, grid.get(x, y));
                }
            }
            out
        }
        3 => {
            let mut out = FloatGrid::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    out.set(w - 1 - x, h - 1 - y, grid.get(x, y));
                }
            }
            out
        }
        4 => {
            let mut out = FloatGrid::new(w, h);
            for y in 0..h {
                for x in 0..w {
                    out.set(x, h - 1 - y, grid.get(x, y));
                }
            }
            out
        }
        5 => {
            let mut out = FloatGrid::new(h, w);
            for y in 0..h {
                for x in 0..w {
                    out.set(y, x, grid.get(x, y));
                }
            }
            out
        }
        6 => {
            let mut out = FloatGrid::new(h, w);
            for y in 0..h {
                for x in 0..w {
                    out.set(h - 1 - y, x, grid.get(x, y));
                }
            }
            out
        }
        7 => {
            let mut out = FloatGrid::new(h, w);
            for y in 0..h {
                for x in 0..w {
                    out.set(h - 1 - y, w - 1 - x, grid.get(x, y));
                }
            }
            out
        }
        8 => {
            let mut out = FloatGrid::new(h, w);
            for y in 0..h {
                for x in 0..w {
                    out.set(y, w - 1 - x, grid.get(x, y));
                }
            }
            out
        }
        _ => grid.clone(),
    }
}

fn pack_float_channels(
    channels: &[FloatGrid],
    bit_depth: JxlBitDepth,
    color_depth: BitDepthHeader,
    alpha_depth: Option<BitDepthHeader>,
) -> Result<Vec<u8>, JxlError> {
    if channels.is_empty() {
        return Ok(Vec::new());
    }
    let num_px = channels[0].data.len();
    for ch in &channels[1..] {
        if ch.data.len() != num_px {
            return Err(JxlError::InvalidBitstream(
                "output channel dimensions mismatch",
            ));
        }
    }
    let n_ch = channels.len();
    let nominal_max = |c: usize| {
        let depth = if c + 1 == n_ch {
            alpha_depth.unwrap_or(color_depth)
        } else {
            color_depth
        };
        (1u32 << depth.bits_per_sample()) - 1
    };
    let total_bytes = num_px
        .checked_mul(n_ch)
        .and_then(|n| n.checked_mul(bit_depth.bytes_per_sample()))
        .ok_or(JxlError::LimitExceeded("output pixel buffer overflow"))?;

    match bit_depth {
        JxlBitDepth::Uint32(bits) => {
            let storage_max = (1u64 << bits) - 1;
            let mut out = Vec::with_capacity(total_bytes);
            for i in 0..num_px {
                for (c, ch) in channels.iter().enumerate() {
                    let max_v = u64::from(nominal_max(c));
                    let raw = (f64::from(ch.data[i].clamp(0.0, 1.0)) * max_v as f64).round() as u64;
                    let v32 = ((raw * storage_max + max_v / 2) / max_v).min(storage_max) as u32;
                    out.extend_from_slice(&v32.to_le_bytes());
                }
            }
            Ok(out)
        }
        JxlBitDepth::Uint8(_) => {
            let mut out = Vec::with_capacity(total_bytes);
            for i in 0..num_px {
                for (c, ch) in channels.iter().enumerate() {
                    let max_v = nominal_max(c);
                    let raw = (ch.data[i].clamp(0.0, 1.0) * max_v as f32).round() as u32;
                    let v8 = ((raw * 255 + max_v / 2) / max_v) as u8;
                    out.push(v8);
                }
            }
            Ok(out)
        }
        JxlBitDepth::Uint16(_) => {
            let mut out = Vec::with_capacity(total_bytes);
            for i in 0..num_px {
                for (c, ch) in channels.iter().enumerate() {
                    let max_v = nominal_max(c);
                    let raw = (ch.data[i].clamp(0.0, 1.0) * max_v as f32).round() as u32;
                    let v16 = ((raw * 65535 + max_v / 2) / max_v) as u16;
                    out.extend_from_slice(&v16.to_le_bytes());
                }
            }
            Ok(out)
        }
        JxlBitDepth::Float32 => {
            let mut out = Vec::with_capacity(total_bytes);
            for i in 0..num_px {
                for ch in channels {
                    out.extend_from_slice(&ch.data[i].to_le_bytes());
                }
            }
            Ok(out)
        }
    }
}

impl JxlFrame {
    /// Converts this `JxlFrame` into full-range 8-bit `Rgba8`, quantizing higher bit depths.
    /// The frame alone has no color encoding metadata; use `JxlDecoder::decode_video_frame`
    /// to transfer the image-level color description when available.
    pub fn to_video_frame(&self) -> Result<VideoFrame, JxlError> {
        let stride = (self.width as usize)
            .checked_mul(4)
            .ok_or(JxlError::LimitExceeded("RGBA8 stride overflow"))?;
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(self.layout.channels()))
            .and_then(|n| n.checked_mul(self.bit_depth.bytes_per_sample()))
            .ok_or(JxlError::LimitExceeded("pixel buffer size overflow"))?;
        if expected != self.data.len() {
            return Err(JxlError::InvalidConfig("frame pixel buffer size mismatch"));
        }
        let rgba8 = self.to_rgba8();
        let frame = VideoFrame::from_planes(
            PixelFormat::Rgba8,
            8,
            self.width,
            self.height,
            ColorDescription {
                range: ColorRange::Full,
                matrix: MatrixCoefficients::Identity,
                primaries: ColorPrimaries::Unknown,
                transfer: TransferFunction::Unknown,
                ..ColorDescription::default()
            },
            [
                Plane::new(Buffer::from_vec(rgba8), stride, self.width, self.height),
                Plane::empty(),
                Plane::empty(),
            ],
        )?;
        Ok(frame)
    }

    /// Converts the frame's pixel buffer into 8-bit interleaved RGBA (`width * height * 4` bytes).
    /// Returns an empty buffer for inconsistent dimensions or pixel data length.
    #[must_use]
    pub fn to_rgba8(&self) -> Vec<u8> {
        let Some(num_px) = (self.width as usize).checked_mul(self.height as usize) else {
            return Vec::new();
        };
        let n_ch = self.layout.channels();
        let Some(out_len) = num_px.checked_mul(4) else {
            return Vec::new();
        };
        let Some(expected_bytes) = num_px
            .checked_mul(n_ch)
            .and_then(|n| n.checked_mul(self.bit_depth.bytes_per_sample()))
        else {
            return Vec::new();
        };
        if self.data.len() != expected_bytes {
            return Vec::new();
        }

        let mut out = Vec::with_capacity(out_len);
        for i in 0..num_px {
            let mut ch_u8 = [0u8, 0, 0, 255];
            for (c, dst) in ch_u8.iter_mut().enumerate().take(n_ch) {
                let idx = i * n_ch + c;
                *dst = match self.bit_depth {
                    JxlBitDepth::Uint8(_) => self.data[idx],
                    JxlBitDepth::Uint16(_) => {
                        let lo = self.data[idx * 2];
                        let hi = self.data[idx * 2 + 1];
                        ((u32::from(u16::from_le_bytes([lo, hi])) * 255 + 32767) / 65535) as u8
                    }
                    JxlBitDepth::Uint32(bits) => {
                        if !(17..=31).contains(&bits) {
                            return Vec::new();
                        }
                        let value = u64::from(u32::from_le_bytes(
                            self.data[idx * 4..idx * 4 + 4].try_into().unwrap(),
                        ));
                        let max = (1u64 << bits) - 1;
                        if value > max {
                            return Vec::new();
                        }
                        ((value * 255 + max / 2) / max) as u8
                    }
                    JxlBitDepth::Float32 => {
                        let b = &self.data[idx * 4..idx * 4 + 4];
                        let f = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        (f.clamp(0.0, 1.0) * 255.0).round() as u8
                    }
                };
            }
            match self.layout {
                JxlPixelLayout::Gray => {
                    let g = ch_u8[0];
                    out.extend_from_slice(&[g, g, g, 255]);
                }
                JxlPixelLayout::GrayAlpha => {
                    let g = ch_u8[0];
                    let a = ch_u8[1];
                    out.extend_from_slice(&[g, g, g, a]);
                }
                JxlPixelLayout::Rgb => {
                    out.extend_from_slice(&[ch_u8[0], ch_u8[1], ch_u8[2], 255]);
                }
                JxlPixelLayout::Rgba => {
                    out.extend_from_slice(&ch_u8);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jxl::bits::BitWriter;
    use crate::jxl::headers::FrameFlags;
    use crate::jxl::{AnimationHeader, JxlConfig, JxlEncoder};

    #[test]
    fn vardct_requires_a_complete_lf_reference() {
        let frame = JxlFrame::new_u8(17, 17, JxlPixelLayout::Rgb, vec![128; 17 * 17 * 3]).unwrap();
        let image = JxlImage::from_single_frame(frame);
        let data = JxlEncoder::new(JxlConfig::lossy_v2(90.0))
            .encode(&image)
            .unwrap();
        let parsed = parse_container(&data).unwrap();
        let mut reader = BitReader::new(&parsed.codestream);
        let image_header = ImageHeader::parse(&mut reader).unwrap();
        reader.zero_pad_to_byte().unwrap();
        let mut frame_header = FrameHeader::parse(&mut reader, &image_header).unwrap();
        frame_header.flags.0 |= FrameFlags::USE_LF_FRAME;
        let mut writer = BitWriter::new();
        frame_header.write(&mut writer, &image_header).unwrap();
        let header_bytes = writer.into_bytes();
        for (reference, expected) in [
            (None, "missing LF reference frame"),
            (
                Some(std::array::from_fn(|_| FloatGrid::new(3, 2))),
                "LF reference frame is too small",
            ),
        ] {
            let mut lf_frames = [reference, None, None, None];
            let result = decode_one_frame_internal(
                &mut BitReader::new(&header_bytes),
                &header_bytes,
                &image_header,
                &mut [None, None, None, None],
                &mut lf_frames,
                &mut 0,
                &mut 0,
                false,
            );
            assert!(
                matches!(result, Err(JxlError::InvalidBitstream(message)) if message == expected)
            );
        }
    }

    #[test]
    fn rejects_animation_truncated_at_complete_nonfinal_frame() {
        let mut frame = JxlFrame::new_u8(2, 2, JxlPixelLayout::Gray, vec![12, 30, 50, 80]).unwrap();
        frame.duration_ticks = 10;
        let mut image = JxlImage::from_single_frame(frame.clone());
        image.frames.push(frame);
        image.animation = Some(AnimationHeader {
            tps_numerator: 1000,
            tps_denominator: 1,
            num_loops: 0,
            have_timecodes: false,
        });
        let data = JxlEncoder::new(JxlConfig::lossless_v2())
            .encode(&image)
            .unwrap();
        let parsed = parse_container(&data).unwrap();
        let mut reader = BitReader::new(&parsed.codestream);
        let header = ImageHeader::parse(&mut reader).unwrap();
        reader.zero_pad_to_byte().unwrap();
        let first = FrameHeader::parse(&mut reader, &header).unwrap();
        assert!(!first.is_last);
        let toc = Toc::parse(&mut reader, &first).unwrap();
        let end = reader.bytes_read() + toc.total_size;
        assert_eq!(JxlDecoder::new().decode(&data).unwrap().frames.len(), 2);
        assert!(matches!(
            JxlDecoder::new().decode(&parsed.codestream[..end]),
            Err(JxlError::UnexpectedEof)
        ));
    }

    #[test]
    fn mixed_nominal_depths_preserve_full_storage_range() {
        let mut gray = FloatGrid::new(1, 1);
        gray.data[0] = 4095.0 / 8191.0;
        let mut alpha = FloatGrid::new(1, 1);
        alpha.data[0] = 12345.0 / 65535.0;
        let packed = pack_float_channels(
            &[gray, alpha],
            JxlBitDepth::Uint16(16),
            BitDepthHeader::IntegerSample {
                bits_per_sample: 13,
            },
            Some(BitDepthHeader::IntegerSample {
                bits_per_sample: 16,
            }),
        )
        .unwrap();
        assert_eq!(u16::from_le_bytes([packed[0], packed[1]]), 32763);
        assert_eq!(u16::from_le_bytes([packed[2], packed[3]]), 12345);
    }

    #[test]
    fn nan_only_upsampling_neighborhood_does_not_panic() {
        let mut src = FloatGrid::new(1, 1);
        src.data[0] = f32::NAN;
        let out = upsample_5x5_grid(&src, 2, 2, 2, &ImageMetadata::default());
        assert!(out.data.iter().all(|v| v.is_nan()));
    }
}
