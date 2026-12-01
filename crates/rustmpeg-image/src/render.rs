// SPDX-License-Identifier: Apache-2.0
//! HDR-to-SDR photographic rendering pipeline for OpenEXR -> PNM / JPEG XL.

use crate::exr::{ExrError, ExrImage, ExrPart};
use crate::jxl::{JxlImage, JxlPixelLayout};
use crate::pnm::PnmImage;

/// Tone-mapping operator used when rendering linear-light HDR OpenEXR scenes
/// to display-referred SDR (`[0, 1]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToneMapOperator {
    /// Hard clamp to `[0, 1]` without highlight roll-off.
    Clip,
    /// Global Reinhard operator `x / (1 + x)`.
    Reinhard,
    /// Narkowicz ACES Filmic approximation (default for photographic rendering).
    #[default]
    AcesFilmic,
}

impl ToneMapOperator {
    /// Applies this tone-mapping curve to a non-negative linear-light sample.
    #[inline]
    #[must_use]
    pub fn map(self, v: f32) -> f32 {
        if !v.is_finite() || v <= 0.0 {
            return 0.0;
        }
        match self {
            Self::Clip => v.min(1.0),
            Self::Reinhard => v / (1.0 + v),
            Self::AcesFilmic => {
                const A: f32 = 2.51;
                const B: f32 = 0.03;
                const C: f32 = 2.43;
                const D: f32 = 0.59;
                const E: f32 = 0.14;
                ((v * (A * v + B)) / (v * (C * v + D) + E)).clamp(0.0, 1.0)
            }
        }
    }
}

/// Configuration for HDR-to-SDR OpenEXR photographic rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderConfig {
    /// Exposure compensation in photographic stops (`gain = 2^exposure_stops`).
    pub exposure_stops: f32,
    /// Tone-mapping curve applied after exposure scaling.
    pub tone_map: ToneMapOperator,
    /// Encode output with the IEC 61966-2-1 sRGB OETF (`true` by default).
    pub encode_srgb: bool,
    /// Emit 16-bit integer samples (`maxval = 65535`) instead of 8-bit (`255`).
    pub output_16bit: bool,
    /// Part index in a multi-part OpenEXR file (`0` by default).
    pub part_index: usize,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            exposure_stops: 0.0,
            tone_map: ToneMapOperator::AcesFilmic,
            encode_srgb: true,
            output_16bit: false,
            part_index: 0,
        }
    }
}

/// IEC 61966-2-1 sRGB OETF (linear `[0, 1]` -> encoded sRGB `[0, 1]`).
#[inline]
#[must_use]
pub fn linear_to_srgb_f32(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Renders an [`ExrImage`] part into a display-referred [`PnmImage`] (`8-bit` or
/// `16-bit`, preserving alpha when an `A` channel is present).
pub fn render_exr_to_pnm(image: &ExrImage, config: &RenderConfig) -> Result<PnmImage, ExrError> {
    let part = image
        .parts
        .get(config.part_index)
        .ok_or(ExrError::InvalidHeader(
            "requested OpenEXR part index out of range",
        ))?;
    render_exr_part_to_pnm(part, config)
}

/// Renders a single flat [`ExrPart`] into a display-referred [`PnmImage`].
pub fn render_exr_part_to_pnm(part: &ExrPart, config: &RenderConfig) -> Result<PnmImage, ExrError> {
    if part.header.part_type.is_deep() {
        return Err(ExrError::InvalidHeader(
            "cannot render deep OpenEXR part directly to flat PNM",
        ));
    }
    let w = part.header.data_window.width();
    let h = part.header.data_window.height();
    let px_count = (w as usize) * (h as usize);
    let gain = 2.0_f32.powf(config.exposure_stops);
    let map_sample = |linear: f32| -> f32 {
        let mapped = config.tone_map.map(linear * gain);
        if config.encode_srgb {
            linear_to_srgb_f32(mapped)
        } else {
            mapped
        }
    };

    let a_ch = part.channel_by_name("A");
    if let Some(rgb) = part.reconstruct_rgb_f32()? {
        if let Some(a) = a_ch {
            if config.output_16bit {
                let mut out = Vec::with_capacity(px_count * 4);
                for i in 0..px_count {
                    out.push(quantize_u16(map_sample(rgb.r[i])));
                    out.push(quantize_u16(map_sample(rgb.g[i])));
                    out.push(quantize_u16(map_sample(rgb.b[i])));
                    out.push(quantize_u16(a.sample_as_f32(i).clamp(0.0, 1.0)));
                }
                return PnmImage::new_u16(w, h, JxlPixelLayout::Rgba, out)
                    .map_err(|_| ExrError::DimensionsTooLarge);
            }
            let mut out = Vec::with_capacity(px_count * 4);
            for i in 0..px_count {
                out.push(quantize_u8(map_sample(rgb.r[i])));
                out.push(quantize_u8(map_sample(rgb.g[i])));
                out.push(quantize_u8(map_sample(rgb.b[i])));
                out.push(quantize_u8(a.sample_as_f32(i).clamp(0.0, 1.0)));
            }
            return PnmImage::new_u8(w, h, JxlPixelLayout::Rgba, out)
                .map_err(|_| ExrError::DimensionsTooLarge);
        }
        if config.output_16bit {
            let mut out = Vec::with_capacity(px_count * 3);
            for i in 0..px_count {
                out.push(quantize_u16(map_sample(rgb.r[i])));
                out.push(quantize_u16(map_sample(rgb.g[i])));
                out.push(quantize_u16(map_sample(rgb.b[i])));
            }
            return PnmImage::new_u16(w, h, JxlPixelLayout::Rgb, out)
                .map_err(|_| ExrError::DimensionsTooLarge);
        }
        let mut out = Vec::with_capacity(px_count * 3);
        for i in 0..px_count {
            out.push(quantize_u8(map_sample(rgb.r[i])));
            out.push(quantize_u8(map_sample(rgb.g[i])));
            out.push(quantize_u8(map_sample(rgb.b[i])));
        }
        return PnmImage::new_u8(w, h, JxlPixelLayout::Rgb, out)
            .map_err(|_| ExrError::DimensionsTooLarge);
    }

    let first = part
        .channels
        .first()
        .ok_or(ExrError::InvalidHeader("OpenEXR part has no channels"))?;
    if config.output_16bit {
        let mut out = Vec::with_capacity(px_count);
        for i in 0..px_count {
            out.push(quantize_u16(map_sample(first.sample_as_f32(i))));
        }
        PnmImage::new_u16(w, h, JxlPixelLayout::Gray, out).map_err(|_| ExrError::DimensionsTooLarge)
    } else {
        let mut out = Vec::with_capacity(px_count);
        for i in 0..px_count {
            out.push(quantize_u8(map_sample(first.sample_as_f32(i))));
        }
        PnmImage::new_u8(w, h, JxlPixelLayout::Gray, out).map_err(|_| ExrError::DimensionsTooLarge)
    }
}

/// Renders an [`ExrImage`] into a display-referred [`JxlImage`] ready for [`crate::JxlEncoder`].
pub fn render_exr_to_jxl_image(
    image: &ExrImage,
    config: &RenderConfig,
) -> Result<JxlImage, ExrError> {
    let pnm = render_exr_to_pnm(image, config)?;
    pnm.to_jxl_image()
        .map_err(|_| ExrError::InvalidHeader("failed to build JxlImage from rendered EXR"))
}

#[inline]
fn quantize_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn quantize_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exr::ExrCompression;
    use crate::jxl::{JxlConfig, JxlDecoder, JxlEncoder};

    #[test]
    fn hdr_exr_renders_through_aces_reinhard_clip_into_jxl_and_pnm() {
        let src = PnmImage::new_u8(
            16,
            16,
            JxlPixelLayout::Rgb,
            (0..16 * 16 * 3).map(|i| (i % 256) as u8).collect(),
        )
        .unwrap();
        let exr = src.to_exr_image(ExrCompression::Zip).unwrap();
        for op in [
            ToneMapOperator::Clip,
            ToneMapOperator::Reinhard,
            ToneMapOperator::AcesFilmic,
        ] {
            let cfg = RenderConfig {
                tone_map: op,
                ..RenderConfig::default()
            };
            let pnm = render_exr_to_pnm(&exr, &cfg).unwrap();
            assert_eq!(pnm.width, 16);
            assert_eq!(pnm.height, 16);
            assert_eq!(pnm.layout, JxlPixelLayout::Rgb);

            let jxl_img = render_exr_to_jxl_image(&exr, &cfg).unwrap();
            let encoded = JxlEncoder::new(JxlConfig::lossless_v2())
                .encode(&jxl_img)
                .unwrap();
            let decoded = JxlDecoder::new().decode(&encoded).unwrap();
            let back = PnmImage::from_jxl_frame(&decoded.frames[0]).unwrap();
            assert_eq!(back, pnm);
        }
    }
}
