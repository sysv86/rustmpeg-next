// SPDX-License-Identifier: Apache-2.0

//! JPEG XL v2 encoder (ISO/IEC 18181-1 & 18181-2).
//!
//! Safe Rust JPEG XL v2 encoder. Supports:
//! - Lossless and near-lossless Modular encoding with 14 spatial predictors, `SelfCorrecting`
//!   weighted predictor, 4-context adaptive `MaConfig` trees, `YCoCg` RCT (`rct_type = 6`),
//!   automatic lossless `Palette` extraction, and Haar-like `Squeeze` transforms;
//! - Lossy XYB VarDCT encoding with `extra_precision` DC, Chroma-from-Luma (`CfL`) estimation,
//!   adaptive `Dct16`/`Dct8` varblock selection, activity-masked per-block `hf_mul` quantization,
//!   inverse-Gaborish pre-sharpening, and Edge-Preserving Filter (`EPF`) sharpness maps;
//! - Both `Prefix` and 12-bit `rANS` (`Ans`) entropy backends plus `2D LZ77` match finding;
//! - Wide-gamut & HDR color encodings (`Srgb`, `LinearSrgb`, `DisplayP3`, `Bt2020Pq`, `Bt2020Hlg`,
//!   and embedded `Icc` profiles via Annex E `write_icc`);
//! - Bare codestream and ISO/IEC 18181-2 container output (`Exif`, `xml `) and multi-frame animations.

use rustmpeg_core::{
    ColorPrimaries, ColorRange, MatrixCoefficients, PixelFormat, TransferFunction, VideoFrame,
};

use crate::cms::{CmsProfile, CmsRenderingIntent, CmsTransform};

use super::bits::BitWriter;
use super::container::{JxlContainerKind, write_container};
use super::headers::{
    AnimationHeader, BitDepthHeader, BlendingInfo, ColourEncoding, ColourSpace,
    EdgePreservingFilter, EnumColourEncoding, EpfParams, ExtraChannelInfo, ExtraChannelType,
    FrameEncoding, FrameFlags, FrameHeader, FrameType, GaborFilter, ImageHeader, ImageMetadata,
    OpsinInverseMatrix, Passes, Primaries, RenderingIntent, RestorationFilter, SizeHeader, Toc,
    ToneMapping, TransferFunctionHeader, WhitePoint, write_icc,
};
use super::modular::{
    ModularEncodeOptions, ModularGrid, ModularHeader, Predictor, WpHeader,
    encode_modular_subimage_v2_with_policy,
};
use super::vardct::{
    FloatGrid, LfChannelDequantization, VarDctEncodeOptions, apply_inverse_gaborish,
    apply_inverse_tf, encode_vardct_frame_sections_v2, linear_srgb_to_xyb_pixel,
    target_to_srgb_gamut_matrix,
};
use super::{
    JxlBitDepth, JxlColorEncoding, JxlConfig, JxlEncodingMode, JxlError, JxlFrame, JxlImage,
    JxlPixelLayout,
};

/// JPEG XL v2 encoder.
#[derive(Debug, Clone, Default)]
pub struct JxlEncoder {
    config: JxlConfig,
}

impl JxlEncoder {
    /// Creates a new `JxlEncoder` with the given [`JxlConfig`].
    #[must_use]
    pub const fn new(config: JxlConfig) -> Self {
        Self { config }
    }

    /// Returns a reference to the encoder configuration.
    #[must_use]
    pub const fn config(&self) -> &JxlConfig {
        &self.config
    }

    /// Encodes a [`JxlImage`] into a JPEG XL byte vector (bare codestream or ISO/IEC 18181-2 container).
    pub fn encode(&self, image: &JxlImage) -> Result<Vec<u8>, JxlError> {
        if image.width == 0 || image.height == 0 {
            return Err(JxlError::InvalidConfig(
                "image width and height must be non-zero",
            ));
        }
        if image.frames.is_empty() {
            return Err(JxlError::InvalidConfig(
                "image must contain at least one frame",
            ));
        }
        if image.frames.len() > 65_536 {
            return Err(JxlError::LimitExceeded("maximum frame count exceeded"));
        }
        let pixel_count = (image.width as usize)
            .checked_mul(image.height as usize)
            .ok_or(JxlError::LimitExceeded("image pixel count overflow"))?;
        let sample_count = pixel_count
            .checked_mul(image.layout.channels())
            .ok_or(JxlError::LimitExceeded("image sample count overflow"))?;
        if pixel_count
            .checked_mul(3 + usize::from(image.layout.has_alpha()))
            .is_none_or(|count| count > 256 * 1024 * 1024)
        {
            return Err(JxlError::LimitExceeded("image sample budget exceeded"));
        }
        let expected_bytes = sample_count
            .checked_mul(image.bit_depth.bytes_per_sample())
            .ok_or(JxlError::LimitExceeded("image byte size overflow"))?;
        if expected_bytes
            .checked_mul(image.frames.len())
            .is_none_or(|count| count > 512 * 1024 * 1024)
        {
            return Err(JxlError::LimitExceeded(
                "animation output memory budget exceeded",
            ));
        }
        for frame in &image.frames {
            if frame.width != image.width || frame.height != image.height {
                return Err(JxlError::InvalidConfig(
                    "frame dimensions must match image dimensions",
                ));
            }
            if frame.layout != image.layout || frame.bit_depth != image.bit_depth {
                return Err(JxlError::InvalidConfig(
                    "frame layout and bit depth must match image metadata",
                ));
            }
            if frame.data.len() != expected_bytes {
                return Err(JxlError::InvalidConfig(
                    "frame data length does not match image geometry",
                ));
            }
        }

        let is_vardct = matches!(self.config.mode, JxlEncodingMode::VarDctLossy { .. });
        let is_gray = matches!(
            image.layout,
            JxlPixelLayout::Gray | JxlPixelLayout::GrayAlpha
        );
        let has_alpha = image.layout.has_alpha();
        if let JxlEncodingMode::VarDctLossy { quality } = self.config.mode {
            if !quality.is_finite() || !(1.0..=100.0).contains(&quality) {
                return Err(JxlError::InvalidConfig(
                    "VarDCT quality must be finite and in 1..=100",
                ));
            }
            if self.config.epf_iters > 3 {
                return Err(JxlError::InvalidConfig("EPF iterations must be in 0..=3"));
            }
            if self.config.modular_max_error != 0 {
                return Err(JxlError::InvalidConfig(
                    "Modular error bound requires Modular mode",
                ));
            }
        }
        if image.bit_depth == JxlBitDepth::Float32 && self.config.modular_max_error != 0 {
            return Err(JxlError::InvalidConfig(
                "near-lossless Modular requires integer samples",
            ));
        }
        match &image.color_encoding {
            JxlColorEncoding::GraySrgb | JxlColorEncoding::LinearGray if !is_gray => {
                return Err(JxlError::InvalidConfig(
                    "grayscale color encoding requires grayscale pixels",
                ));
            }
            JxlColorEncoding::DisplayP3
            | JxlColorEncoding::Bt2020Pq
            | JxlColorEncoding::Bt2020Hlg
                if is_gray =>
            {
                return Err(JxlError::InvalidConfig(
                    "RGB color encoding requires RGB pixels",
                ));
            }
            JxlColorEncoding::Icc(icc) if icc.is_empty() => {
                return Err(JxlError::InvalidConfig("ICC profile is empty"));
            }
            JxlColorEncoding::Enumerated(c) => {
                let expected = if is_gray {
                    ColourSpace::Grey
                } else {
                    ColourSpace::Rgb
                };
                if c.colour_space != expected || (is_gray && c.primaries != Primaries::Srgb) {
                    return Err(JxlError::InvalidConfig(
                        "enumerated color encoding does not match pixel layout",
                    ));
                }
                if c.tf == TransferFunctionHeader::Unknown
                    || matches!(c.tf, TransferFunctionHeader::Gamma(g) if g == 0 || g > 10_000_000 || u64::from(g) * 8192 < 10_000_000)
                {
                    return Err(JxlError::InvalidConfig(
                        "invalid enumerated transfer function",
                    ));
                }
            }
            _ => {}
        }
        if let Some(animation) = image.animation {
            if animation.tps_numerator == 0 || animation.tps_denominator == 0 {
                return Err(JxlError::InvalidConfig(
                    "animation tick rate must be positive",
                ));
            }
            if image
                .frames
                .iter()
                .any(|f| f.timecode.is_some() != animation.have_timecodes)
            {
                return Err(JxlError::InvalidConfig(
                    "frame timecode presence must match animation header",
                ));
            }
            if image
                .frames
                .iter()
                .take(image.frames.len() - 1)
                .any(|frame| frame.duration_ticks == 0)
            {
                return Err(JxlError::InvalidConfig(
                    "non-final visible animation frames must have positive duration",
                ));
            }
        }

        if image.animation.is_none() && image.frames.iter().any(|f| f.timecode.is_some()) {
            return Err(JxlError::InvalidConfig(
                "timecodes require an animation header",
            ));
        }
        let bit_depth_header = match image.bit_depth {
            JxlBitDepth::Uint8(bits) => {
                if bits == 0 || bits > 8 {
                    return Err(JxlError::InvalidConfig("Uint8 bit depth must be in 1..=8"));
                }
                BitDepthHeader::IntegerSample {
                    bits_per_sample: u32::from(bits),
                }
            }
            JxlBitDepth::Uint16(bits) => {
                if !(9..=16).contains(&bits) {
                    return Err(JxlError::InvalidConfig(
                        "Uint16 bit depth must be in 9..=16",
                    ));
                }
                BitDepthHeader::IntegerSample {
                    bits_per_sample: u32::from(bits),
                }
            }
            JxlBitDepth::Uint32(bits) => {
                if !(17..=31).contains(&bits) {
                    return Err(JxlError::InvalidConfig(
                        "Uint32 bit depth must be in 17..=31",
                    ));
                }
                BitDepthHeader::IntegerSample {
                    bits_per_sample: u32::from(bits),
                }
            }
            JxlBitDepth::Float32 => BitDepthHeader::FloatSample {
                bits_per_sample: 32,
                exp_bits: 8,
            },
        };

        let mut ec_info = image.extra_channel_info.clone();
        if ec_info.is_empty() && has_alpha {
            ec_info.push(ExtraChannelInfo {
                ty: ExtraChannelType::Alpha {
                    alpha_associated: false,
                },
                bit_depth: bit_depth_header,
                dim_shift: 0,
                name: String::new(),
            });
        }

        if ec_info.len() > 256 {
            return Err(JxlError::LimitExceeded("too many extra channels"));
        }
        let high_integer = matches!(image.bit_depth, JxlBitDepth::Uint32(_))
            || ec_info.iter().any(|ec| {
                matches!(
                    ec.bit_depth,
                    BitDepthHeader::IntegerSample {
                        bits_per_sample: 17..=31
                    }
                )
            });
        if high_integer {
            if !is_vardct && self.config.modular_max_error != 0 {
                return Err(JxlError::Unsupported(
                    "high-depth integer Modular encoding requires lossless mode",
                ));
            }
            if !is_vardct
                && (image.bit_depth == JxlBitDepth::Float32
                    || ec_info
                        .iter()
                        .any(|ec| matches!(ec.bit_depth, BitDepthHeader::FloatSample { .. }))
                    || ec_info.iter().find(|ec| ec.is_alpha()).is_some_and(|ec| {
                        ec.bit_depth.bits_per_sample() > bit_depth_header.bits_per_sample()
                    }))
            {
                return Err(JxlError::Unsupported(
                    "high-depth integer channels with floating or higher-depth interleaved alpha",
                ));
            }
        }
        let explicit_ec = !image.extra_channel_info.is_empty();
        if ec_info.iter().any(ExtraChannelInfo::is_alpha) != has_alpha {
            return Err(JxlError::InvalidConfig(
                "extra-channel alpha metadata does not match frame layout",
            ));
        }
        if explicit_ec {
            if self.config.modular_max_error != 0
                && ec_info
                    .iter()
                    .any(|ec| matches!(ec.bit_depth, BitDepthHeader::FloatSample { .. }))
            {
                return Err(JxlError::Unsupported(
                    "near-lossless encoding with floating extra-channel planes",
                ));
            }
            if ec_info.iter().any(|ec| ec.dim_shift != 0) {
                return Err(JxlError::Unsupported(
                    "encoding subsampled extra-channel planes",
                ));
            }
            for ec in &ec_info {
                match ec.bit_depth {
                    BitDepthHeader::IntegerSample {
                        bits_per_sample: 1..=31,
                    }
                    | BitDepthHeader::FloatSample {
                        bits_per_sample: 32,
                        exp_bits: 8,
                    } => {}
                    _ => return Err(JxlError::Unsupported("extra-channel encoding bit depth")),
                }
            }
            let extra_bytes = pixel_count
                .checked_mul(4)
                .and_then(|v| v.checked_mul(ec_info.len()))
                .and_then(|v| v.checked_add(expected_bytes))
                .and_then(|v| v.checked_mul(image.frames.len()))
                .ok_or(JxlError::LimitExceeded(
                    "extra-channel buffer size overflow",
                ))?;
            if extra_bytes > 512 * 1024 * 1024 {
                return Err(JxlError::LimitExceeded(
                    "animation output memory budget exceeded",
                ));
            }
            for frame in &image.frames {
                if frame.extra_channels.len() != ec_info.len()
                    || frame
                        .extra_channels
                        .iter()
                        .any(|plane| plane.len() != pixel_count * 4)
                {
                    return Err(JxlError::InvalidConfig(
                        "extra-channel plane count or dimensions mismatch",
                    ));
                }
            }
        } else if image.frames.iter().any(|f| !f.extra_channels.is_empty()) {
            return Err(JxlError::InvalidConfig(
                "extra-channel planes require metadata",
            ));
        }
        if pixel_count
            .checked_mul(3 + ec_info.len())
            .is_none_or(|n| n > 256 * 1024 * 1024)
        {
            return Err(JxlError::LimitExceeded(
                "extra-channel sample budget exceeded",
            ));
        }

        let (colour_encoding, icc_bytes_opt) = match &image.color_encoding {
            JxlColorEncoding::Icc(icc) if !icc.is_empty() => {
                let cs = if is_gray {
                    ColourSpace::Grey
                } else {
                    ColourSpace::Rgb
                };
                (ColourEncoding::IccProfile(cs), Some(icc.as_slice()))
            }
            JxlColorEncoding::Srgb | JxlColorEncoding::Icc(_) => {
                if is_gray {
                    (ColourEncoding::Enum(EnumColourEncoding::gray_srgb()), None)
                } else {
                    (ColourEncoding::Enum(EnumColourEncoding::srgb()), None)
                }
            }
            JxlColorEncoding::LinearSrgb => {
                let cs = if is_gray {
                    ColourSpace::Grey
                } else {
                    ColourSpace::Rgb
                };
                (
                    ColourEncoding::Enum(EnumColourEncoding {
                        colour_space: cs,
                        white_point: WhitePoint::D65,
                        primaries: Primaries::Srgb,
                        tf: TransferFunctionHeader::Linear,
                        rendering_intent: RenderingIntent::Relative,
                    }),
                    None,
                )
            }
            JxlColorEncoding::GraySrgb => {
                (ColourEncoding::Enum(EnumColourEncoding::gray_srgb()), None)
            }
            JxlColorEncoding::LinearGray => (
                ColourEncoding::Enum(EnumColourEncoding {
                    colour_space: ColourSpace::Grey,
                    white_point: WhitePoint::D65,
                    primaries: Primaries::Srgb,
                    tf: TransferFunctionHeader::Linear,
                    rendering_intent: RenderingIntent::Relative,
                }),
                None,
            ),
            JxlColorEncoding::DisplayP3 => (
                ColourEncoding::Enum(EnumColourEncoding {
                    colour_space: ColourSpace::Rgb,
                    white_point: WhitePoint::D65,
                    primaries: Primaries::P3,
                    tf: TransferFunctionHeader::Srgb,
                    rendering_intent: RenderingIntent::Relative,
                }),
                None,
            ),
            JxlColorEncoding::Bt2020Pq => (
                ColourEncoding::Enum(EnumColourEncoding {
                    colour_space: ColourSpace::Rgb,
                    white_point: WhitePoint::D65,
                    primaries: Primaries::Bt2100,
                    tf: TransferFunctionHeader::Pq,
                    rendering_intent: RenderingIntent::Relative,
                }),
                None,
            ),
            JxlColorEncoding::Bt2020Hlg => (
                ColourEncoding::Enum(EnumColourEncoding {
                    colour_space: ColourSpace::Rgb,
                    white_point: WhitePoint::D65,
                    primaries: Primaries::Bt2100,
                    tf: TransferFunctionHeader::Hlg,
                    rendering_intent: RenderingIntent::Relative,
                }),
                None,
            ),
            JxlColorEncoding::Enumerated(c) => (ColourEncoding::Enum(*c), None),
        };

        let synthesized_animation = image.animation.is_none() && image.frames.len() > 1;
        let animation = if synthesized_animation {
            Some(AnimationHeader {
                tps_numerator: 1,
                tps_denominator: 1,
                num_loops: 0,
                have_timecodes: false,
            })
        } else {
            image.animation
        };

        let modular_16bit_buffers = matches!(
            image.bit_depth,
            JxlBitDepth::Uint8(b) | JxlBitDepth::Uint16(b) if b <= 14
        ) && ec_info.iter().all(|ec| {
            matches!(
                ec.bit_depth,
                BitDepthHeader::IntegerSample {
                    bits_per_sample: 1..=14
                }
            )
        });

        let image_header = ImageHeader {
            size: SizeHeader {
                width: image.width,
                height: image.height,
            },
            metadata: ImageMetadata {
                orientation: 1,
                intrinsic_size: None,
                preview: None,
                animation,
                bit_depth: bit_depth_header,
                modular_16bit_buffers,
                ec_info,
                xyb_encoded: is_vardct,
                colour_encoding,
                tone_mapping: ToneMapping::default(),
                opsin_inverse_matrix: OpsinInverseMatrix::default(),
                ..ImageMetadata::default()
            },
        };

        let mut bw = BitWriter::new();
        image_header.write(&mut bw)?;
        if let Some(icc) = icc_bytes_opt {
            write_icc(&mut bw, icc)?;
        }

        let num_frames = image.frames.len();
        for (idx, frame) in image.frames.iter().enumerate() {
            let is_last = idx + 1 == num_frames;
            let duration_ticks = if synthesized_animation && !is_last && frame.duration_ticks == 0 {
                1
            } else {
                frame.duration_ticks
            };
            bw.zero_pad_to_byte();
            match self.config.mode {
                JxlEncodingMode::ModularLossless { predictor } => {
                    encode_modular_frame(
                        &mut bw,
                        &image_header,
                        frame,
                        predictor,
                        &self.config,
                        duration_ticks,
                        is_last,
                    )?;
                }
                JxlEncodingMode::VarDctLossy { quality } => {
                    encode_vardct_frame(
                        &mut bw,
                        &image_header,
                        frame,
                        quality,
                        &self.config,
                        icc_bytes_opt,
                        duration_ticks,
                        is_last,
                    )?;
                }
            }
        }

        let codestream = bw.into_bytes();
        let need_container = high_integer
            || self.config.force_container
            || image.container_kind == JxlContainerKind::Container
            || image.exif.is_some()
            || image.xmp.is_some();

        if need_container {
            write_container(
                &codestream,
                high_integer.then_some(10),
                image.exif.as_deref(),
                image.xmp.as_deref(),
            )
        } else {
            Ok(codestream)
        }
    }

    /// Encodes a single `rustmpeg_core::VideoFrame` into a JPEG XL byte vector.
    pub fn encode_video_frame(&self, video_frame: &VideoFrame) -> Result<Vec<u8>, JxlError> {
        let jxl_frame = JxlFrame::from_video_frame(video_frame)?;
        let mut img = JxlImage::from_single_frame(jxl_frame);
        let color = video_frame.color;
        let grey = img.layout == JxlPixelLayout::Gray;
        let primaries = match color.primaries {
            _ if grey => Primaries::Srgb,
            ColorPrimaries::Bt709 => Primaries::Srgb,
            ColorPrimaries::Bt2020 => Primaries::Bt2100,
            ColorPrimaries::DisplayP3 => Primaries::P3,
            ColorPrimaries::Unknown => {
                return Err(JxlError::Unsupported("unknown VideoFrame color primaries"));
            }
        };
        let tf = match color.transfer {
            TransferFunction::Sdr => TransferFunctionHeader::Bt709,
            TransferFunction::Srgb => TransferFunctionHeader::Srgb,
            TransferFunction::Linear => TransferFunctionHeader::Linear,
            TransferFunction::Pq => TransferFunctionHeader::Pq,
            TransferFunction::Hlg => TransferFunctionHeader::Hlg,
            TransferFunction::Unknown => {
                return Err(JxlError::Unsupported(
                    "unknown VideoFrame transfer function",
                ));
            }
        };
        img.color_encoding = JxlColorEncoding::Enumerated(EnumColourEncoding {
            colour_space: if grey {
                ColourSpace::Grey
            } else {
                ColourSpace::Rgb
            },
            primaries,
            tf,
            white_point: WhitePoint::D65,
            rendering_intent: RenderingIntent::Relative,
        });
        self.encode(&img)
    }
}

fn unpack_frame_to_modular_grids(frame: &JxlFrame) -> Result<Vec<ModularGrid>, JxlError> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let num_px = w
        .checked_mul(h)
        .ok_or(JxlError::InvalidConfig("frame pixel count overflow"))?;
    let n_ch = frame.layout.channels();
    let expected_bytes = num_px
        .checked_mul(n_ch)
        .and_then(|n| n.checked_mul(frame.bit_depth.bytes_per_sample()))
        .ok_or(JxlError::InvalidConfig("frame byte size overflow"))?;
    if frame.data.len() < expected_bytes {
        return Err(JxlError::InvalidConfig("frame data buffer is too short"));
    }

    let mut grids = (0..n_ch)
        .map(|_| ModularGrid::try_new(w, h))
        .collect::<Result<Vec<_>, _>>()?;
    match frame.bit_depth {
        JxlBitDepth::Uint8(bits) => {
            for i in 0..num_px {
                for (c, g) in grids.iter_mut().enumerate() {
                    g.data[i] =
                        storage_to_nominal(u32::from(frame.data[i * n_ch + c]), bits, 255) as i32;
                }
            }
        }
        JxlBitDepth::Uint16(bits) => {
            for i in 0..num_px {
                for (c, g) in grids.iter_mut().enumerate() {
                    let off = (i * n_ch + c) * 2;
                    let v16 = u16::from_le_bytes([frame.data[off], frame.data[off + 1]]);
                    g.data[i] = storage_to_nominal(u32::from(v16), bits, 65535) as i32;
                }
            }
        }
        JxlBitDepth::Uint32(bits) => {
            let max = (1u32 << bits) - 1;
            for (pixel, samples) in frame.data.as_chunks::<4>().0.chunks_exact(n_ch).enumerate() {
                for (grid, bytes) in grids.iter_mut().zip(samples) {
                    let value = u32::from_le_bytes(*bytes);
                    if value > max {
                        return Err(JxlError::InvalidConfig(
                            "Uint32 sample outside nominal range",
                        ));
                    }
                    grid.data[pixel] = value as i32;
                }
            }
        }
        JxlBitDepth::Float32 => {
            for i in 0..num_px {
                for (c, g) in grids.iter_mut().enumerate() {
                    let off = (i * n_ch + c) * 4;
                    let f = f32::from_le_bytes([
                        frame.data[off],
                        frame.data[off + 1],
                        frame.data[off + 2],
                        frame.data[off + 3],
                    ]);
                    if !f.is_finite() {
                        return Err(JxlError::InvalidConfig("non-finite floating-point sample"));
                    }
                    g.data[i] = f.to_bits() as i32;
                }
            }
        }
    }
    Ok(grids)
}

/// Creates the actual coded extra-channel grids in metadata order.
fn unpack_extra_channels(
    frame: &JxlFrame,
    info: &[ExtraChannelInfo],
) -> Result<Vec<ModularGrid>, JxlError> {
    if frame.extra_channels.is_empty() {
        if !frame.layout.has_alpha() {
            return Ok(Vec::new());
        }
        let mut grids = unpack_frame_to_modular_grids(frame)?;
        return Ok(vec![
            grids
                .pop()
                .ok_or(JxlError::InvalidConfig("missing alpha"))?,
        ]);
    }
    let w = frame.width as usize;
    let h = frame.height as usize;
    let first_alpha = info.iter().position(ExtraChannelInfo::is_alpha);
    let n_ch = frame.layout.channels();
    let mut grids = Vec::with_capacity(info.len());
    for (index, (ec, plane)) in info.iter().zip(&frame.extra_channels).enumerate() {
        let mut grid = ModularGrid::try_new(w, h)?;
        for (i, (value, bytes)) in grid
            .data
            .iter_mut()
            .zip(plane.as_chunks::<4>().0)
            .enumerate()
        {
            *value = match ec.bit_depth {
                BitDepthHeader::IntegerSample {
                    bits_per_sample: bits @ 17..=31,
                } => {
                    let raw = u32::from_le_bytes(*bytes);
                    if raw > (1u32 << bits) - 1 {
                        return Err(JxlError::InvalidConfig(
                            "extra-channel integer sample outside nominal range",
                        ));
                    }
                    raw as i32
                }
                BitDepthHeader::IntegerSample { bits_per_sample } => {
                    let sample = f32::from_le_bytes(*bytes);
                    if !(0.0..=1.0).contains(&sample) {
                        return Err(JxlError::InvalidConfig(
                            "integer extra-channel sample out of range",
                        ));
                    }
                    (f64::from(sample) * f64::from((1u32 << bits_per_sample) - 1)).round() as i32
                }
                BitDepthHeader::FloatSample { .. } => {
                    let sample = f32::from_le_bytes(*bytes);
                    if !sample.is_finite() {
                        return Err(JxlError::InvalidConfig("non-finite extra-channel sample"));
                    }
                    sample.to_bits() as i32
                }
            };
            if Some(index) == first_alpha {
                let offset = (i * n_ch + n_ch - 1) * frame.bit_depth.bytes_per_sample();
                let nominal = ec.bit_depth.parse_integer_sample(*value);
                if matches!(ec.bit_depth, BitDepthHeader::FloatSample { .. })
                    && frame.bit_depth != JxlBitDepth::Float32
                {
                    return Err(JxlError::InvalidConfig(
                        "floating alpha requires Float32 interleaved storage",
                    ));
                }
                let matches = match frame.bit_depth {
                    JxlBitDepth::Uint8(_) => {
                        let max = (1u32 << ec.bit_depth.bits_per_sample()) - 1;
                        let expected = ((u64::from(*value as u32) * 255 + u64::from(max / 2))
                            / u64::from(max)) as u8;
                        frame.data[offset] == expected
                    }
                    JxlBitDepth::Uint16(_) => {
                        let max = (1u32 << ec.bit_depth.bits_per_sample()) - 1;
                        let expected = ((u64::from(*value as u32) * 65535 + u64::from(max / 2))
                            / u64::from(max)) as u16;
                        u16::from_le_bytes([frame.data[offset], frame.data[offset + 1]]) == expected
                    }
                    JxlBitDepth::Uint32(bits) => {
                        let max = (1u64 << ec.bit_depth.bits_per_sample()) - 1;
                        let storage_max = (1u64 << bits) - 1;
                        let expected =
                            ((u64::from(*value as u32) * storage_max + max / 2) / max) as u32;
                        frame.data[offset..offset + 4] == expected.to_le_bytes()
                    }
                    JxlBitDepth::Float32 => frame.data[offset..offset + 4] == nominal.to_le_bytes(),
                };
                if !matches {
                    return Err(JxlError::InvalidConfig(
                        "interleaved alpha disagrees with extra-channel alpha plane",
                    ));
                }
            }
        }
        grids.push(grid);
    }
    Ok(grids)
}

fn storage_to_nominal(value: u32, bits: u8, storage_max: u32) -> u32 {
    (value * ((1u32 << bits) - 1) + storage_max / 2) / storage_max
}

fn nominal_to_storage(value: u16, bits: u8) -> u16 {
    let max = (1u32 << bits) - 1;
    ((u32::from(value).min(max) * 65535 + max / 2) / max) as u16
}

// ITU-R BT.709 and BT.2020 non-constant-luminance inverse matrix and digital ranges.
fn luma_from_code(value: u16, bits: u8, range: ColorRange) -> f64 {
    let scale = f64::from(1u16 << (bits - 8));
    match range {
        ColorRange::Limited => (f64::from(value) - 16.0 * scale) / (219.0 * scale),
        ColorRange::Full => f64::from(value) / f64::from((1u32 << bits) - 1),
    }
}

fn yuv_to_rgb_codes(
    y: u16,
    u: u16,
    v: u16,
    bits: u8,
    range: ColorRange,
    kr: f64,
    kb: f64,
) -> [u16; 3] {
    let max = f64::from((1u32 << bits) - 1);
    let mid = f64::from(1u32 << (bits - 1));
    let chroma_scale = match range {
        ColorRange::Full => max,
        ColorRange::Limited => 224.0 * f64::from(1u16 << (bits - 8)),
    };
    let y = luma_from_code(y, bits, range);
    let cb = (f64::from(u) - mid) / chroma_scale;
    let cr = (f64::from(v) - mid) / chroma_scale;
    let r = y + 2.0 * (1.0 - kr) * cr;
    let b = y + 2.0 * (1.0 - kb) * cb;
    let g = (y - kr * r - kb * b) / (1.0 - kr - kb);
    [r, g, b].map(|s| (s.clamp(0.0, 1.0) * max).round() as u16)
}

fn extract_frame_rgb_f32(frame: &JxlFrame) -> Result<[Vec<f32>; 3], JxlError> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let num_px = w
        .checked_mul(h)
        .ok_or(JxlError::InvalidConfig("frame pixel count overflow"))?;
    let n_ch = frame.layout.channels();
    let expected_bytes = num_px
        .checked_mul(n_ch)
        .and_then(|n| n.checked_mul(frame.bit_depth.bytes_per_sample()))
        .ok_or(JxlError::InvalidConfig("frame byte size overflow"))?;
    if frame.data.len() < expected_bytes {
        return Err(JxlError::InvalidConfig("frame data buffer is too short"));
    }

    let is_gray = matches!(
        frame.layout,
        JxlPixelLayout::Gray | JxlPixelLayout::GrayAlpha
    );
    let mut r = Vec::with_capacity(num_px);
    let mut g = Vec::with_capacity(num_px);
    let mut b = Vec::with_capacity(num_px);

    match frame.bit_depth {
        JxlBitDepth::Uint8(bits) => {
            let inv_max = 1.0 / (((1u32 << bits) - 1).max(1) as f32);
            for i in 0..num_px {
                let base = i * n_ch;
                if is_gray {
                    let v =
                        storage_to_nominal(u32::from(frame.data[base]), bits, 255) as f32 * inv_max;
                    r.push(v);
                    g.push(v);
                    b.push(v);
                } else {
                    r.push(
                        storage_to_nominal(u32::from(frame.data[base]), bits, 255) as f32 * inv_max,
                    );
                    g.push(
                        storage_to_nominal(u32::from(frame.data[base + 1]), bits, 255) as f32
                            * inv_max,
                    );
                    b.push(
                        storage_to_nominal(u32::from(frame.data[base + 2]), bits, 255) as f32
                            * inv_max,
                    );
                }
            }
        }
        JxlBitDepth::Uint16(bits) => {
            let inv_max = 1.0 / (((1u32 << bits) - 1).max(1) as f32);
            for i in 0..num_px {
                let base = i * n_ch;
                let read16 = |ch: usize| -> f32 {
                    let off = (base + ch) * 2;
                    let v16 = u16::from_le_bytes([frame.data[off], frame.data[off + 1]]);
                    storage_to_nominal(u32::from(v16), bits, 65535) as f32 * inv_max
                };
                if is_gray {
                    let v = read16(0);
                    r.push(v);
                    g.push(v);
                    b.push(v);
                } else {
                    r.push(read16(0));
                    g.push(read16(1));
                    b.push(read16(2));
                }
            }
        }
        JxlBitDepth::Uint32(bits) => {
            let max = (1u32 << bits) - 1;
            let inv_max = 1.0 / (f64::from(max).max(1.0));
            for i in 0..num_px {
                let base = i * n_ch;
                let read32 = |ch: usize| -> Result<f32, JxlError> {
                    let off = (base + ch) * 4;
                    let v = u32::from_le_bytes([
                        frame.data[off],
                        frame.data[off + 1],
                        frame.data[off + 2],
                        frame.data[off + 3],
                    ]);
                    if v > max {
                        return Err(JxlError::InvalidConfig(
                            "Uint32 sample outside nominal range",
                        ));
                    }
                    Ok((f64::from(v) * inv_max) as f32)
                };
                if is_gray {
                    let v = read32(0)?;
                    r.push(v);
                    g.push(v);
                    b.push(v);
                } else {
                    r.push(read32(0)?);
                    g.push(read32(1)?);
                    b.push(read32(2)?);
                }
            }
        }
        JxlBitDepth::Float32 => {
            for i in 0..num_px {
                let base = i * n_ch;
                let readf = |ch: usize| -> f32 {
                    let off = (base + ch) * 4;
                    f32::from_le_bytes([
                        frame.data[off],
                        frame.data[off + 1],
                        frame.data[off + 2],
                        frame.data[off + 3],
                    ])
                };
                if is_gray {
                    let v = readf(0);
                    r.push(v);
                    g.push(v);
                    b.push(v);
                } else {
                    r.push(readf(0));
                    g.push(readf(1));
                    b.push(readf(2));
                }
            }
        }
    }

    Ok([r, g, b])
}

#[allow(clippy::too_many_arguments)]
fn encode_modular_frame(
    bw: &mut BitWriter,
    image_header: &ImageHeader,
    frame: &JxlFrame,
    predictor: Predictor,
    config: &JxlConfig,
    duration: u32,
    is_last: bool,
) -> Result<(), JxlError> {
    let ec_count = image_header.metadata.ec_info.len();
    let encoded_color_channels = if image_header.metadata.grayscale() {
        1
    } else {
        3
    };
    let frame_header = FrameHeader {
        frame_type: FrameType::RegularFrame,
        encoding: FrameEncoding::Modular,
        flags: FrameFlags(FrameFlags::SKIP_ADAPTIVE_LF_SMOOTHING),
        do_ycbcr: false,
        jpeg_upsampling: [0, 0, 0],
        upsampling: 1,
        ec_upsampling: vec![1; ec_count],
        group_size_shift: 1,
        x_qm_scale: 2,
        b_qm_scale: 2,
        passes: Passes::default(),
        lf_level: 0,
        have_crop: false,
        x0: 0,
        y0: 0,
        width: frame.width,
        height: frame.height,
        blending_info: BlendingInfo::default(),
        ec_blending_info: vec![BlendingInfo::default(); ec_count],
        duration,
        timecode: frame.timecode.unwrap_or(0),
        is_last,
        save_as_reference: 0,
        save_before_ct: false,
        name: frame.name.clone(),
        restoration_filter: RestorationFilter::disabled(),
        encoded_color_channels,
        bit_depth: image_header.metadata.bit_depth,
    };
    frame_header.write(bw, image_header)?;

    let mut grids = unpack_frame_to_modular_grids(frame)?;
    grids.truncate(encoded_color_channels);
    grids.extend(unpack_extra_channels(
        frame,
        &image_header.metadata.ec_info,
    )?);

    let is_float = frame.bit_depth == JxlBitDepth::Float32
        || image_header
            .metadata
            .ec_info
            .iter()
            .any(|ec| matches!(ec.bit_depth, BitDepthHeader::FloatSample { .. }));
    let high_integer = matches!(frame.bit_depth, JxlBitDepth::Uint32(_))
        || image_header.metadata.ec_info.iter().any(|ec| {
            matches!(
                ec.bit_depth,
                BitDepthHeader::IntegerSample {
                    bits_per_sample: 17..=31
                }
            )
        });
    let mod_opts = ModularEncodeOptions {
        predictor: if high_integer {
            Predictor::Zero
        } else {
            predictor
        },
        use_rct_ycocg: config.use_rct && !is_float && encoded_color_channels == 3,
        enable_palette: config.enable_palette && !is_float,
        enable_squeeze: config.enable_squeeze && !is_float,
        adaptive_tree: config.modular_ma_tree && !high_integer,
        entropy_mode: config.entropy_mode,
        lz77: config.lz77 && !high_integer,
        residual_multiplier: if is_float {
            1
        } else {
            u32::from(config.modular_max_error) + 1
        },
    };

    let group_dim = frame_header.group_dim() as usize;
    let num_groups = frame_header.num_groups() as usize;
    let num_lf_groups = frame_header.num_lf_groups() as usize;

    let sections = if num_groups == 1 {
        let mut sec_bw = BitWriter::new();
        LfChannelDequantization::default().write(&mut sec_bw)?;
        sec_bw.write_bool(false); // GlobalModular: has_global_tree = false
        encode_modular_subimage_v2_with_policy(&mut sec_bw, &grids, &mod_opts, high_integer)?;
        vec![sec_bw.into_bytes()]
    } else {
        // Multi-group Modular: GlobalModular has 0 channels <= group_dim, so write only
        // has_global_tree = false + ModularHeader (no dummy MaConfig or EntropyEncoder).
        let mut lf_global_bw = BitWriter::new();
        LfChannelDequantization::default().write(&mut lf_global_bw)?;
        lf_global_bw.write_bool(false); // has_global_tree = false
        let mod_header = ModularHeader {
            use_global_tree: false,
            wp_params: WpHeader::default(),
            transform: Vec::new(),
        };
        mod_header.write(&mut lf_global_bw)?;

        let mut secs = Vec::with_capacity(2 + num_lf_groups + num_groups);
        secs.push(lf_global_bw.into_bytes());
        for _ in 0..num_lf_groups {
            secs.push(Vec::new());
        }
        secs.push(Vec::new()); // HfGlobal (empty for Modular)

        let num_cols = frame_header.groups_per_row() as usize;
        for g_idx in 0..num_groups {
            let gx = g_idx % num_cols;
            let gy = g_idx / num_cols;
            let x0 = gx * group_dim;
            let y0 = gy * group_dim;
            let tile_grids: Vec<ModularGrid> = grids
                .iter()
                .map(|g| g.extract_rect(x0, y0, group_dim, group_dim))
                .collect();
            let mut pg_bw = BitWriter::new();
            encode_modular_subimage_v2_with_policy(
                &mut pg_bw,
                &tile_grids,
                &mod_opts,
                high_integer,
            )?;
            secs.push(pg_bw.into_bytes());
        }
        secs
    };

    let section_sizes: Vec<u32> = sections
        .iter()
        .map(|s| {
            u32::try_from(s.len())
                .map_err(|_| JxlError::LimitExceeded("TOC section size exceeds u32"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Toc::write(bw, &section_sizes)?;
    for sec in sections {
        bw.write_aligned_bytes(&sec);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_vardct_frame(
    bw: &mut BitWriter,
    image_header: &ImageHeader,
    frame: &JxlFrame,
    quality: f32,
    config: &JxlConfig,
    icc_bytes_opt: Option<&[u8]>,
    duration: u32,
    is_last: bool,
) -> Result<(), JxlError> {
    let ec_count = image_header.metadata.ec_info.len();
    let gab = if config.gaborish {
        GaborFilter::default()
    } else {
        GaborFilter::Disabled
    };
    let epf = if config.epf_iters == 0 {
        EdgePreservingFilter::Disabled
    } else {
        EdgePreservingFilter::Enabled(EpfParams {
            iters: u32::from(config.epf_iters.clamp(1, 3)),
            ..EpfParams::default()
        })
    };
    let restoration_filter = RestorationFilter { gab, epf };

    let frame_header = FrameHeader {
        frame_type: FrameType::RegularFrame,
        encoding: FrameEncoding::VarDct,
        flags: FrameFlags(FrameFlags::SKIP_ADAPTIVE_LF_SMOOTHING),
        do_ycbcr: false,
        jpeg_upsampling: [0, 0, 0],
        upsampling: 1,
        ec_upsampling: vec![1; ec_count],
        group_size_shift: 1,
        x_qm_scale: 2,
        b_qm_scale: 2,
        passes: Passes::default(),
        lf_level: 0,
        have_crop: false,
        x0: 0,
        y0: 0,
        width: frame.width,
        height: frame.height,
        blending_info: BlendingInfo::default(),
        ec_blending_info: vec![BlendingInfo::default(); ec_count],
        duration,
        timecode: frame.timecode.unwrap_or(0),
        is_last,
        save_as_reference: 0,
        save_before_ct: false,
        name: frame.name.clone(),
        restoration_filter,
        encoded_color_channels: 3,
        bit_depth: image_header.metadata.bit_depth,
    };
    frame_header.write(bw, image_header)?;

    let w = frame.width as usize;
    let h = frame.height as usize;
    let mut rgb_planes = extract_frame_rgb_f32(frame)?;
    let num_px = rgb_planes[0].len();

    // If an ICC profile is present, convert source ICC -> sRGB via `moxcms` before XYB encoding.
    if let Some(icc_bytes) = icc_bytes_opt {
        let src_prof = CmsProfile::from_icc(icc_bytes)?;
        let expected = if matches!(
            frame.layout,
            JxlPixelLayout::Gray | JxlPixelLayout::GrayAlpha
        ) {
            1
        } else {
            3
        };
        if src_prof.channels() != expected {
            return Err(JxlError::InvalidConfig(
                "ICC profile color space does not match frame layout",
            ));
        }
        let dst_prof = CmsProfile::new_srgb();
        let xform = CmsTransform::new(&src_prof, &dst_prof, CmsRenderingIntent::Relative)?;
        xform.transform_planar(&mut rgb_planes)?;
    }
    if rgb_planes.iter().flatten().any(|v| !v.is_finite()) {
        return Err(JxlError::InvalidConfig(
            "VarDCT requires finite color samples",
        ));
    }

    let mut xyb = [
        FloatGrid::new(w, h),
        FloatGrid::new(w, h),
        FloatGrid::new(w, h),
    ];

    let (tf, to_srgb_mat) = match &image_header.metadata.colour_encoding {
        ColourEncoding::Enum(e) => (
            e.tf,
            target_to_srgb_gamut_matrix(e.primaries, e.white_point),
        ),
        ColourEncoding::IccProfile(_) => (
            TransferFunctionHeader::Srgb,
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ),
    };
    let is_identity_gamut = to_srgb_mat == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let intensity_target = image_header.metadata.tone_mapping.intensity_target;

    for i in 0..num_px {
        let rf = rgb_planes[0][i];
        let gf = rgb_planes[1][i];
        let bf = rgb_planes[2][i];
        let mut rl = apply_inverse_tf(rf, tf, intensity_target);
        let mut gl = apply_inverse_tf(gf, tf, intensity_target);
        let mut bl = apply_inverse_tf(bf, tf, intensity_target);
        if !is_identity_gamut {
            let r_s = to_srgb_mat[0] * rl + to_srgb_mat[1] * gl + to_srgb_mat[2] * bl;
            let g_s = to_srgb_mat[3] * rl + to_srgb_mat[4] * gl + to_srgb_mat[5] * bl;
            let b_s = to_srgb_mat[6] * rl + to_srgb_mat[7] * gl + to_srgb_mat[8] * bl;
            rl = r_s;
            gl = g_s;
            bl = b_s;
        }
        let [x, y, b] = linear_srgb_to_xyb_pixel(rl, gl, bl);
        xyb[0].data[i] = x;
        xyb[1].data[i] = y;
        xyb[2].data[i] = b;
    }

    if let GaborFilter::Enabled(weights) = restoration_filter.gab {
        apply_inverse_gaborish(&mut xyb, weights);
    }

    let extra_channels = unpack_extra_channels(frame, &image_header.metadata.ec_info)?;

    let vardct_opts = VarDctEncodeOptions {
        quality,
        enable_cfl: config.enable_cfl,
        enable_adaptive_quant: config.enable_adaptive_quant,
        enable_adaptive_dct: config.enable_adaptive_dct,
        entropy_mode: config.entropy_mode,
        lz77: config.lz77,
    };
    let sections =
        encode_vardct_frame_sections_v2(&xyb, &extra_channels, &frame_header, &vardct_opts)?;
    let section_sizes: Vec<u32> = sections
        .iter()
        .map(|s| {
            u32::try_from(s.len())
                .map_err(|_| JxlError::LimitExceeded("TOC section size exceeds u32"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Toc::write(bw, &section_sizes)?;
    for sec in sections {
        bw.write_aligned_bytes(&sec);
    }
    Ok(())
}

fn validate_plane_bounds(
    stride: usize,
    data_len: usize,
    row_bytes: usize,
    rows: usize,
) -> Result<(), JxlError> {
    if rows == 0 || row_bytes == 0 {
        return Ok(());
    }
    if stride < row_bytes {
        return Err(JxlError::InvalidConfig(
            "VideoFrame plane stride smaller than row bytes",
        ));
    }
    let needed = (rows - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(row_bytes))
        .ok_or(JxlError::InvalidConfig("VideoFrame plane size overflow"))?;
    if data_len < needed {
        return Err(JxlError::InvalidConfig(
            "VideoFrame plane buffer is too short",
        ));
    }
    Ok(())
}

impl JxlFrame {
    /// Creates a `JxlFrame` from a `rustmpeg_core::VideoFrame`.
    pub fn from_video_frame(frame: &VideoFrame) -> Result<Self, JxlError> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w == 0 || h == 0 {
            return Err(JxlError::InvalidConfig("VideoFrame has zero dimensions"));
        }
        if frame.bit_depth < 8 || frame.bit_depth > 16 {
            return Err(JxlError::InvalidConfig(
                "VideoFrame bit_depth must be in 8..=16",
            ));
        }
        if frame.format.is_packed() && frame.bit_depth != 8 {
            return Err(JxlError::InvalidConfig(
                "packed RGB formats require 8-bit samples",
            ));
        }

        let (layout, bit_depth, data) = match frame.format {
            PixelFormat::Rgb8 => {
                let plane = &frame.planes[0];
                let row_bytes = w
                    .checked_mul(3)
                    .ok_or(JxlError::InvalidConfig("Rgb8 row size overflow"))?;
                let slice = plane.data.as_slice();
                validate_plane_bounds(plane.stride, slice.len(), row_bytes, h)?;
                let mut out = Vec::with_capacity(
                    row_bytes
                        .checked_mul(h)
                        .ok_or(JxlError::InvalidConfig("Rgb8 buffer overflow"))?,
                );
                for y in 0..h {
                    let start = y * plane.stride;
                    out.extend_from_slice(&slice[start..start + row_bytes]);
                }
                (JxlPixelLayout::Rgb, JxlBitDepth::Uint8(8), out)
            }
            PixelFormat::Rgba8 => {
                let plane = &frame.planes[0];
                let row_bytes = w
                    .checked_mul(4)
                    .ok_or(JxlError::InvalidConfig("Rgba8 row size overflow"))?;
                let slice = plane.data.as_slice();
                validate_plane_bounds(plane.stride, slice.len(), row_bytes, h)?;
                let mut out = Vec::with_capacity(
                    row_bytes
                        .checked_mul(h)
                        .ok_or(JxlError::InvalidConfig("Rgba8 buffer overflow"))?,
                );
                for y in 0..h {
                    let start = y * plane.stride;
                    out.extend_from_slice(&slice[start..start + row_bytes]);
                }
                (JxlPixelLayout::Rgba, JxlBitDepth::Uint8(8), out)
            }
            PixelFormat::Bgra8 => {
                let plane = &frame.planes[0];
                let row_bytes = w
                    .checked_mul(4)
                    .ok_or(JxlError::InvalidConfig("Bgra8 row size overflow"))?;
                let slice = plane.data.as_slice();
                validate_plane_bounds(plane.stride, slice.len(), row_bytes, h)?;
                let mut out = Vec::with_capacity(
                    row_bytes
                        .checked_mul(h)
                        .ok_or(JxlError::InvalidConfig("Bgra8 buffer overflow"))?,
                );
                for y in 0..h {
                    let start = y * plane.stride;
                    let row = &slice[start..start + row_bytes];
                    for px in row.as_chunks::<4>().0 {
                        out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
                    }
                }
                (JxlPixelLayout::Rgba, JxlBitDepth::Uint8(8), out)
            }
            PixelFormat::I400 => {
                let plane = &frame.planes[0];
                let slice = plane.data.as_slice();
                if frame.bit_depth == 8 {
                    validate_plane_bounds(plane.stride, slice.len(), w, h)?;
                    let mut out = Vec::with_capacity(
                        w.checked_mul(h)
                            .ok_or(JxlError::InvalidConfig("I400 buffer overflow"))?,
                    );
                    for y in 0..h {
                        let start = y * plane.stride;
                        out.extend(slice[start..start + w].iter().map(|&v| {
                            (luma_from_code(u16::from(v), 8, frame.color.range).clamp(0.0, 1.0)
                                * 255.0)
                                .round() as u8
                        }));
                    }
                    (JxlPixelLayout::Gray, JxlBitDepth::Uint8(8), out)
                } else {
                    let row_bytes = w
                        .checked_mul(2)
                        .ok_or(JxlError::InvalidConfig("I400 row size overflow"))?;
                    validate_plane_bounds(plane.stride, slice.len(), row_bytes, h)?;
                    let mut out = Vec::with_capacity(
                        row_bytes
                            .checked_mul(h)
                            .ok_or(JxlError::InvalidConfig("I400 buffer overflow"))?,
                    );
                    for y in 0..h {
                        let start = y * plane.stride;
                        for x in 0..w {
                            let off = start + x * 2;
                            let v16 = u16::from_le_bytes([slice[off], slice[off + 1]]);
                            let max = f64::from((1u32 << frame.bit_depth) - 1);
                            let nominal = (luma_from_code(v16, frame.bit_depth, frame.color.range)
                                .clamp(0.0, 1.0)
                                * max)
                                .round() as u16;
                            out.extend_from_slice(
                                &nominal_to_storage(nominal, frame.bit_depth).to_le_bytes(),
                            );
                        }
                    }
                    (
                        JxlPixelLayout::Gray,
                        JxlBitDepth::Uint16(frame.bit_depth),
                        out,
                    )
                }
            }
            PixelFormat::I420 | PixelFormat::I422 | PixelFormat::I444 => {
                let (kr, kb) = match frame.color.matrix {
                    MatrixCoefficients::Bt709 => (0.2126, 0.0722),
                    MatrixCoefficients::Bt2020NonConstant => (0.2627, 0.0593),
                    _ => return Err(JxlError::Unsupported("unsupported VideoFrame YUV matrix")),
                };
                let py = &frame.planes[0];
                let pu = &frame.planes[1];
                let pv = &frame.planes[2];
                let (sub_x, sub_y) = frame.format.subsampling();
                let sx = 1usize << sub_x;
                let sy = 1usize << sub_y;
                let cw = w.div_ceil(sx);
                let ch = h.div_ceil(sy);
                let y_slice = py.data.as_slice();
                let u_slice = pu.data.as_slice();
                let v_slice = pv.data.as_slice();

                let bpp = if frame.bit_depth == 8 { 1usize } else { 2usize };
                let y_row = w
                    .checked_mul(bpp)
                    .ok_or(JxlError::InvalidConfig("YUV Y row size overflow"))?;
                let c_row = cw
                    .checked_mul(bpp)
                    .ok_or(JxlError::InvalidConfig("YUV chroma row size overflow"))?;
                validate_plane_bounds(py.stride, y_slice.len(), y_row, h)?;
                validate_plane_bounds(pu.stride, u_slice.len(), c_row, ch)?;
                validate_plane_bounds(pv.stride, v_slice.len(), c_row, ch)?;

                let num_px = w
                    .checked_mul(h)
                    .ok_or(JxlError::InvalidConfig("YUV pixel count overflow"))?;

                if frame.bit_depth == 8 {
                    let mut out = Vec::with_capacity(
                        num_px
                            .checked_mul(3)
                            .ok_or(JxlError::InvalidConfig("RGB8 buffer overflow"))?,
                    );
                    for y in 0..h {
                        let cy = y / sy;
                        for x in 0..w {
                            let cx = x / sx;
                            let rgb = yuv_to_rgb_codes(
                                u16::from(y_slice[y * py.stride + x]),
                                u16::from(u_slice[cy * pu.stride + cx]),
                                u16::from(v_slice[cy * pv.stride + cx]),
                                8,
                                frame.color.range,
                                kr,
                                kb,
                            );
                            out.extend(rgb.map(|v| v as u8));
                        }
                    }
                    (JxlPixelLayout::Rgb, JxlBitDepth::Uint8(8), out)
                } else {
                    let mut out = Vec::with_capacity(
                        num_px
                            .checked_mul(6)
                            .ok_or(JxlError::InvalidConfig("RGB16 buffer overflow"))?,
                    );
                    for y in 0..h {
                        let cy = y / sy;
                        for x in 0..w {
                            let cx = x / sx;
                            let yo = y * py.stride + x * 2;
                            let uo = cy * pu.stride + cx * 2;
                            let vo = cy * pv.stride + cx * 2;
                            let rgb = yuv_to_rgb_codes(
                                u16::from_le_bytes([y_slice[yo], y_slice[yo + 1]]),
                                u16::from_le_bytes([u_slice[uo], u_slice[uo + 1]]),
                                u16::from_le_bytes([v_slice[vo], v_slice[vo + 1]]),
                                frame.bit_depth,
                                frame.color.range,
                                kr,
                                kb,
                            );
                            for v in rgb {
                                out.extend_from_slice(
                                    &nominal_to_storage(v, frame.bit_depth).to_le_bytes(),
                                );
                            }
                        }
                    }
                    (
                        JxlPixelLayout::Rgb,
                        JxlBitDepth::Uint16(frame.bit_depth),
                        out,
                    )
                }
            }
        };

        Ok(Self {
            width: frame.width,
            height: frame.height,
            layout,
            bit_depth,
            duration_ticks: 0,
            timecode: None,
            extra_channels: Vec::new(),
            name: String::new(),
            data,
        })
    }
}
