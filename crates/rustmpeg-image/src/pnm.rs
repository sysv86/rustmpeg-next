// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Netpbm (`P5` PGM, `P6` PPM, `P7` PAM) image reader and writer.
//!
//! Provides zero-dependency 8-bit and 16-bit interchange I/O for [`JxlImage`],
//! [`JxlFrame`], and [`ExrImage`] so photographic assets can be loaded, encoded,
//! decoded, rendered, and inspected without external image crates.

use thiserror::Error;

use crate::exr::{
    ExrChannelData, ExrChannelDesc, ExrChannelPlane, ExrCompression, ExrError, ExrImage, ExrPart,
    ExrSampleType, f32_to_f16,
};
use crate::jxl::{JxlBitDepth, JxlError, JxlFrame, JxlImage, JxlPixelLayout};

/// Maximum image dimension accepted by the PNM decoder (`65536`).
pub const MAX_PNM_DIMENSION: u32 = 65_536;

/// Maximum decoded pixel buffer size accepted by the PNM decoder (`512 MiB`).
pub const MAX_PNM_BYTES: usize = 512 * 1024 * 1024;

/// Errors produced while decoding or encoding PNM (`PGM`/`PPM`/`PAM`) images.
#[derive(Debug, Error)]
pub enum PnmError {
    /// Missing or unsupported Netpbm magic header (`P5`, `P6`, or `P7`).
    #[error("unsupported or invalid PNM magic header")]
    InvalidMagic,
    /// Malformed header syntax, unsupported tuple type, or invalid field value.
    #[error("invalid PNM header: {0}")]
    InvalidHeader(&'static str),
    /// Dimensions exceed safety limits or overflow buffer arithmetic.
    #[error("PNM dimensions exceed safety bounds")]
    DimensionsTooLarge,
    /// Input stream ended before all sample bytes were read.
    #[error("unexpected end of PNM pixel data")]
    UnexpectedEof,
    /// Sample buffer length does not match `width * height * channels`.
    #[error("PNM sample buffer length mismatch")]
    LengthMismatch,
    /// Underlying JPEG XL conversion error.
    #[error("JXL conversion error: {0}")]
    Jxl(#[from] JxlError),
    /// Underlying OpenEXR conversion error.
    #[error("OpenEXR conversion error: {0}")]
    Exr(#[from] ExrError),
}

/// Netpbm file subformat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PnmFormat {
    /// Binary grayscale (`P5`, 1 channel).
    Pgm,
    /// Binary RGB (`P6`, 3 channels).
    Ppm,
    /// Arbitrary map (`P7`, 1–4 channels: Gray, GrayAlpha, RGB, RGBA).
    Pam,
}

/// Decoded or input PNM pixel samples (host-native integers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PnmSamples {
    /// 8-bit unsigned samples (`maxval <= 255`).
    U8(Vec<u8>),
    /// 16-bit unsigned samples (`256..=65535`).
    U16(Vec<u16>),
}

impl PnmSamples {
    /// Returns the number of scalar samples in the buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
        }
    }

    /// Returns `true` when no samples are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// In-memory Netpbm image (`P5` PGM, `P6` PPM, or `P7` PAM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PnmImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Channel layout (`Gray`, `GrayAlpha`, `Rgb`, or `Rgba`).
    pub layout: JxlPixelLayout,
    /// Maximum sample value (`1..=65535`; typically `255` or `65535`).
    pub maxval: u16,
    /// Interleaved pixel samples in row-major order.
    pub samples: PnmSamples,
}

impl PnmImage {
    /// Creates a new 8-bit PNM image (`maxval = 255`).
    pub fn new_u8(
        width: u32,
        height: u32,
        layout: JxlPixelLayout,
        data: Vec<u8>,
    ) -> Result<Self, PnmError> {
        let expected = checked_sample_count(width, height, layout.channels())?;
        if data.len() != expected {
            return Err(PnmError::LengthMismatch);
        }
        Ok(Self {
            width,
            height,
            layout,
            maxval: 255,
            samples: PnmSamples::U8(data),
        })
    }

    /// Creates a new 16-bit PNM image (`maxval = 65535`).
    pub fn new_u16(
        width: u32,
        height: u32,
        layout: JxlPixelLayout,
        data: Vec<u16>,
    ) -> Result<Self, PnmError> {
        let expected = checked_sample_count(width, height, layout.channels())?;
        if data.len() != expected {
            return Err(PnmError::LengthMismatch);
        }
        Ok(Self {
            width,
            height,
            layout,
            maxval: 65535,
            samples: PnmSamples::U16(data),
        })
    }

    /// Chooses the canonical Netpbm format for this image's layout (`P5` for
    /// `Gray`, `P6` for `Rgb`, `P7` PAM for alpha layouts).
    #[must_use]
    pub fn canonical_format(&self) -> PnmFormat {
        match self.layout {
            JxlPixelLayout::Gray => PnmFormat::Pgm,
            JxlPixelLayout::Rgb => PnmFormat::Ppm,
            JxlPixelLayout::GrayAlpha | JxlPixelLayout::Rgba => PnmFormat::Pam,
        }
    }

    /// Converts a decoded [`JxlFrame`] into a [`PnmImage`] (`U8` for 8-bit,
    /// `U16` for 16-bit/32-bit/float frames).
    pub fn from_jxl_frame(frame: &JxlFrame) -> Result<Self, PnmError> {
        let expected = checked_sample_count(frame.width, frame.height, frame.layout.channels())?;
        match frame.bit_depth {
            JxlBitDepth::Uint8(_) => {
                if frame.data.len() != expected {
                    return Err(PnmError::LengthMismatch);
                }
                Self::new_u8(frame.width, frame.height, frame.layout, frame.data.clone())
            }
            JxlBitDepth::Uint16(_) => {
                if frame.data.len() != expected * 2 {
                    return Err(PnmError::LengthMismatch);
                }
                let mut out = Vec::with_capacity(expected);
                for &chunk in frame.data.as_chunks::<2>().0 {
                    out.push(u16::from_le_bytes(chunk));
                }
                Self::new_u16(frame.width, frame.height, frame.layout, out)
            }
            JxlBitDepth::Uint32(bits) => {
                if frame.data.len() != expected * 4 {
                    return Err(PnmError::LengthMismatch);
                }
                let max_src = if bits > 0 && bits < 32 {
                    ((1u64 << bits) - 1) as f64
                } else {
                    f64::from(u32::MAX)
                };
                let mut out = Vec::with_capacity(expected);
                for &chunk in frame.data.as_chunks::<4>().0 {
                    let v = u32::from_le_bytes(chunk);
                    let scaled =
                        ((f64::from(v) / max_src).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    out.push(scaled);
                }
                Self::new_u16(frame.width, frame.height, frame.layout, out)
            }
            JxlBitDepth::Float32 => {
                if frame.data.len() != expected * 4 {
                    return Err(PnmError::LengthMismatch);
                }
                let mut out = Vec::with_capacity(expected);
                for &chunk in frame.data.as_chunks::<4>().0 {
                    let v = f32::from_le_bytes(chunk);
                    let scaled = (v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    out.push(scaled);
                }
                Self::new_u16(frame.width, frame.height, frame.layout, out)
            }
        }
    }

    /// Converts this [`PnmImage`] into a [`JxlFrame`] ready for [`crate::JxlEncoder`].
    pub fn to_jxl_frame(&self) -> Result<JxlFrame, PnmError> {
        let maxf = f64::from(self.maxval.max(1));
        match &self.samples {
            PnmSamples::U8(v) => {
                let data = if self.maxval == 255 {
                    v.clone()
                } else {
                    v.iter()
                        .map(|&s| ((f64::from(s) / maxf).clamp(0.0, 1.0) * 255.0).round() as u8)
                        .collect()
                };
                Ok(JxlFrame::new_u8(
                    self.width,
                    self.height,
                    self.layout,
                    data,
                )?)
            }
            PnmSamples::U16(v) => {
                let norm: Vec<u16> = if self.maxval == 65535 {
                    v.clone()
                } else {
                    v.iter()
                        .map(|&s| ((f64::from(s) / maxf).clamp(0.0, 1.0) * 65535.0).round() as u16)
                        .collect()
                };
                Ok(JxlFrame::new_u16(
                    self.width,
                    self.height,
                    self.layout,
                    16,
                    &norm,
                )?)
            }
        }
    }

    /// Wraps this [`PnmImage`] into a single-frame [`JxlImage`].
    pub fn to_jxl_image(&self) -> Result<JxlImage, PnmError> {
        Ok(JxlImage::from_single_frame(self.to_jxl_frame()?))
    }

    /// Converts this sRGB [`PnmImage`] into a linear-light `HALF` [`ExrImage`]
    /// using the IEC 61966-2-1 sRGB EOTF (alpha kept linear).
    pub fn to_exr_image(&self, compression: ExrCompression) -> Result<ExrImage, PnmError> {
        let px_count = checked_sample_count(self.width, self.height, 1)?;
        let ch_count = self.layout.channels();
        let maxf = f32::from(self.maxval.max(1));
        let sample_f32 = |idx: usize| -> f32 {
            match &self.samples {
                PnmSamples::U8(v) => f32::from(v[idx]) / maxf,
                PnmSamples::U16(v) => f32::from(v[idx]) / maxf,
            }
        };

        let mut planes = Vec::with_capacity(ch_count);
        match self.layout {
            JxlPixelLayout::Gray => {
                let mut y = Vec::with_capacity(px_count);
                for i in 0..px_count {
                    y.push(f32_to_f16(srgb_to_linear(sample_f32(i))));
                }
                planes.push(ExrChannelPlane {
                    desc: ExrChannelDesc::new("Y", ExrSampleType::Half),
                    width: self.width,
                    height: self.height,
                    data: ExrChannelData::Half(y),
                });
            }
            JxlPixelLayout::GrayAlpha => {
                let mut a = Vec::with_capacity(px_count);
                let mut y = Vec::with_capacity(px_count);
                for i in 0..px_count {
                    y.push(f32_to_f16(srgb_to_linear(sample_f32(i * 2))));
                    a.push(f32_to_f16(sample_f32(i * 2 + 1)));
                }
                planes.push(ExrChannelPlane {
                    desc: ExrChannelDesc::new("A", ExrSampleType::Half),
                    width: self.width,
                    height: self.height,
                    data: ExrChannelData::Half(a),
                });
                planes.push(ExrChannelPlane {
                    desc: ExrChannelDesc::new("Y", ExrSampleType::Half),
                    width: self.width,
                    height: self.height,
                    data: ExrChannelData::Half(y),
                });
            }
            JxlPixelLayout::Rgb => {
                let mut b = Vec::with_capacity(px_count);
                let mut g = Vec::with_capacity(px_count);
                let mut r = Vec::with_capacity(px_count);
                for i in 0..px_count {
                    r.push(f32_to_f16(srgb_to_linear(sample_f32(i * 3))));
                    g.push(f32_to_f16(srgb_to_linear(sample_f32(i * 3 + 1))));
                    b.push(f32_to_f16(srgb_to_linear(sample_f32(i * 3 + 2))));
                }
                for (name, data) in [("B", b), ("G", g), ("R", r)] {
                    planes.push(ExrChannelPlane {
                        desc: ExrChannelDesc::new(name, ExrSampleType::Half),
                        width: self.width,
                        height: self.height,
                        data: ExrChannelData::Half(data),
                    });
                }
            }
            JxlPixelLayout::Rgba => {
                let mut a = Vec::with_capacity(px_count);
                let mut b = Vec::with_capacity(px_count);
                let mut g = Vec::with_capacity(px_count);
                let mut r = Vec::with_capacity(px_count);
                for i in 0..px_count {
                    r.push(f32_to_f16(srgb_to_linear(sample_f32(i * 4))));
                    g.push(f32_to_f16(srgb_to_linear(sample_f32(i * 4 + 1))));
                    b.push(f32_to_f16(srgb_to_linear(sample_f32(i * 4 + 2))));
                    a.push(f32_to_f16(sample_f32(i * 4 + 3)));
                }
                for (name, data) in [("A", a), ("B", b), ("G", g), ("R", r)] {
                    planes.push(ExrChannelPlane {
                        desc: ExrChannelDesc::new(name, ExrSampleType::Half),
                        width: self.width,
                        height: self.height,
                        data: ExrChannelData::Half(data),
                    });
                }
            }
        }
        let part = ExrPart::from_planar_channels(self.width, self.height, compression, planes)?;
        Ok(ExrImage::from_single_part(part))
    }
}

/// Decodes a binary `P5` (PGM), `P6` (PPM), or `P7` (PAM) image.
pub fn decode_pnm(bytes: &[u8]) -> Result<PnmImage, PnmError> {
    if bytes.len() < 3 || bytes[0] != b'P' {
        return Err(PnmError::InvalidMagic);
    }
    match bytes[1] {
        b'5' => decode_pgmpnm(bytes, JxlPixelLayout::Gray),
        b'6' => decode_pgmpnm(bytes, JxlPixelLayout::Rgb),
        b'7' => decode_pam(bytes),
        _ => Err(PnmError::InvalidMagic),
    }
}

/// Encodes a [`PnmImage`] in its canonical format (`P5` for `Gray`, `P6` for
/// `Rgb`, `P7` PAM for `GrayAlpha`/`Rgba`).
pub fn encode_pnm(image: &PnmImage) -> Result<Vec<u8>, PnmError> {
    encode_pnm_with_format(image, image.canonical_format())
}

/// Encodes a [`PnmImage`] using an explicit [`PnmFormat`].
pub fn encode_pnm_with_format(image: &PnmImage, format: PnmFormat) -> Result<Vec<u8>, PnmError> {
    if image.width == 0 || image.height == 0 || image.maxval == 0 {
        return Err(PnmError::InvalidHeader(
            "PNM width, height, and maxval must be nonzero",
        ));
    }
    let expected = checked_sample_count(image.width, image.height, image.layout.channels())?;
    if image.samples.len() != expected {
        return Err(PnmError::LengthMismatch);
    }
    let header = match format {
        PnmFormat::Pgm => {
            if image.layout != JxlPixelLayout::Gray {
                return Err(PnmError::InvalidHeader("P5 PGM requires Gray layout"));
            }
            format!("P5\n{} {}\n{}\n", image.width, image.height, image.maxval)
        }
        PnmFormat::Ppm => {
            if image.layout != JxlPixelLayout::Rgb {
                return Err(PnmError::InvalidHeader("P6 PPM requires Rgb layout"));
            }
            format!("P6\n{} {}\n{}\n", image.width, image.height, image.maxval)
        }
        PnmFormat::Pam => {
            let (depth, tuple) = match image.layout {
                JxlPixelLayout::Gray => (1, "GRAYSCALE"),
                JxlPixelLayout::GrayAlpha => (2, "GRAYSCALE_ALPHA"),
                JxlPixelLayout::Rgb => (3, "RGB"),
                JxlPixelLayout::Rgba => (4, "RGB_ALPHA"),
            };
            format!(
                "P7\nWIDTH {}\nHEIGHT {}\nDEPTH {}\nMAXVAL {}\nTUPLTYPE {}\nENDHDR\n",
                image.width, image.height, depth, image.maxval, tuple
            )
        }
    };

    let bytes_per_sample = if image.maxval > 255 { 2 } else { 1 };
    let mut out = Vec::with_capacity(header.len() + expected * bytes_per_sample);
    out.extend_from_slice(header.as_bytes());
    match (&image.samples, bytes_per_sample) {
        (PnmSamples::U8(v), 1) => out.extend_from_slice(v),
        (PnmSamples::U8(v), 2) => {
            for &s in v {
                out.extend_from_slice(&u16::from(s).to_be_bytes());
            }
        }
        (PnmSamples::U16(v), 2) => {
            for &s in v {
                out.extend_from_slice(&s.to_be_bytes());
            }
        }
        (PnmSamples::U16(v), 1) => {
            for &s in v {
                out.push(s.min(255) as u8);
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

fn checked_sample_count(width: u32, height: u32, channels: usize) -> Result<usize, PnmError> {
    if width == 0 || height == 0 || width > MAX_PNM_DIMENSION || height > MAX_PNM_DIMENSION {
        return Err(PnmError::DimensionsTooLarge);
    }
    let samples = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or(PnmError::DimensionsTooLarge)?;
    if samples.saturating_mul(2) > MAX_PNM_BYTES {
        return Err(PnmError::DimensionsTooLarge);
    }
    Ok(samples)
}

fn decode_pgmpnm(bytes: &[u8], layout: JxlPixelLayout) -> Result<PnmImage, PnmError> {
    let mut pos = 2usize;
    let width = read_pnm_u32(bytes, &mut pos)?;
    let height = read_pnm_u32(bytes, &mut pos)?;
    let maxval_u32 = read_pnm_u32(bytes, &mut pos)?;
    if maxval_u32 == 0 || maxval_u32 > 65535 {
        return Err(PnmError::InvalidHeader("maxval must be in 1..=65535"));
    }
    if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
        return Err(PnmError::InvalidHeader(
            "expected whitespace after PNM maxval",
        ));
    }
    pos += 1;
    decode_payload(&bytes[pos..], width, height, layout, maxval_u32 as u16)
}

fn decode_pam(bytes: &[u8]) -> Result<PnmImage, PnmError> {
    let mut pos = 2usize;
    if pos >= bytes.len() || !matches!(bytes[pos], b'\n' | b'\r') {
        return Err(PnmError::InvalidHeader("P7 magic must end with newline"));
    }
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut depth: Option<u32> = None;
    let mut maxval: Option<u16> = None;
    let mut tupltype: Option<String> = None;
    let mut saw_endhdr = false;

    while pos < bytes.len() {
        let line_end = bytes[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|off| pos + off)
            .ok_or(PnmError::InvalidHeader("unterminated PAM header line"))?;
        let line = std::str::from_utf8(&bytes[pos..line_end])
            .map_err(|_| PnmError::InvalidHeader("non-UTF-8 PAM header"))?
            .trim();
        pos = line_end + 1;
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "ENDHDR" {
            saw_endhdr = true;
            break;
        }
        let mut parts = line.split_whitespace();
        let key = parts
            .next()
            .ok_or(PnmError::InvalidHeader("empty PAM directive"))?;
        let val = parts
            .next()
            .ok_or(PnmError::InvalidHeader("missing PAM directive value"))?;
        match key {
            "WIDTH" => {
                width = Some(
                    val.parse::<u32>()
                        .map_err(|_| PnmError::InvalidHeader("invalid PAM WIDTH"))?,
                );
            }
            "HEIGHT" => {
                height = Some(
                    val.parse::<u32>()
                        .map_err(|_| PnmError::InvalidHeader("invalid PAM HEIGHT"))?,
                );
            }
            "DEPTH" => {
                depth = Some(
                    val.parse::<u32>()
                        .map_err(|_| PnmError::InvalidHeader("invalid PAM DEPTH"))?,
                );
            }
            "MAXVAL" => {
                let mv = val
                    .parse::<u32>()
                    .map_err(|_| PnmError::InvalidHeader("invalid PAM MAXVAL"))?;
                if mv == 0 || mv > 65535 {
                    return Err(PnmError::InvalidHeader("PAM MAXVAL must be in 1..=65535"));
                }
                maxval = Some(mv as u16);
            }
            "TUPLTYPE" => {
                tupltype = Some(val.to_string());
            }
            _ => {}
        }
    }

    if !saw_endhdr {
        return Err(PnmError::InvalidHeader("missing PAM ENDHDR"));
    }
    let width = width.ok_or(PnmError::InvalidHeader("missing PAM WIDTH"))?;
    let height = height.ok_or(PnmError::InvalidHeader("missing PAM HEIGHT"))?;
    let depth = depth.ok_or(PnmError::InvalidHeader("missing PAM DEPTH"))?;
    let maxval = maxval.ok_or(PnmError::InvalidHeader("missing PAM MAXVAL"))?;
    let layout = match (depth, tupltype.as_deref()) {
        (1, None | Some("GRAYSCALE") | Some("BLACKANDWHITE")) => JxlPixelLayout::Gray,
        (2, None | Some("GRAYSCALE_ALPHA") | Some("BLACKANDWHITE_ALPHA")) => {
            JxlPixelLayout::GrayAlpha
        }
        (3, None | Some("RGB")) => JxlPixelLayout::Rgb,
        (4, None | Some("RGB_ALPHA")) => JxlPixelLayout::Rgba,
        _ => {
            return Err(PnmError::InvalidHeader(
                "unsupported PAM DEPTH/TUPLTYPE combination",
            ));
        }
    };
    decode_payload(&bytes[pos..], width, height, layout, maxval)
}

fn decode_payload(
    payload: &[u8],
    width: u32,
    height: u32,
    layout: JxlPixelLayout,
    maxval: u16,
) -> Result<PnmImage, PnmError> {
    let sample_count = checked_sample_count(width, height, layout.channels())?;
    let samples = if maxval <= 255 {
        if payload.len() < sample_count {
            return Err(PnmError::UnexpectedEof);
        }
        PnmSamples::U8(payload[..sample_count].to_vec())
    } else {
        let byte_len = sample_count
            .checked_mul(2)
            .ok_or(PnmError::DimensionsTooLarge)?;
        if payload.len() < byte_len {
            return Err(PnmError::UnexpectedEof);
        }
        let mut out = Vec::with_capacity(sample_count);
        for &chunk in payload[..byte_len].as_chunks::<2>().0 {
            out.push(u16::from_be_bytes(chunk));
        }
        PnmSamples::U16(out)
    };
    Ok(PnmImage {
        width,
        height,
        layout,
        maxval,
        samples,
    })
}

fn read_pnm_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, PnmError> {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b.is_ascii_whitespace() {
            *pos += 1;
        } else if b == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        *pos += 1;
    }
    if *pos == start {
        return Err(PnmError::InvalidHeader(
            "expected decimal integer in PNM header",
        ));
    }
    std::str::from_utf8(&bytes[start..*pos])
        .map_err(|_| PnmError::InvalidHeader("non-UTF-8 integer"))?
        .parse::<u32>()
        .map_err(|_| PnmError::InvalidHeader("integer overflow in PNM header"))
}

/// IEC 61966-2-1 sRGB EOTF (encoded sRGB `[0, 1]` -> linear light `[0, 1]`).
#[inline]
pub(crate) fn srgb_to_linear(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppm_pgm_pam_8bit_and_16bit_roundtrip() {
        let rgb = PnmImage::new_u8(
            2,
            2,
            JxlPixelLayout::Rgb,
            vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120],
        )
        .unwrap();
        let enc = encode_pnm(&rgb).unwrap();
        assert!(enc.starts_with(b"P6\n"));
        assert_eq!(decode_pnm(&enc).unwrap(), rgb);

        let gray16 = PnmImage::new_u16(2, 1, JxlPixelLayout::Gray, vec![0, 65535]).unwrap();
        let enc16 = encode_pnm(&gray16).unwrap();
        assert!(enc16.starts_with(b"P5\n"));
        assert_eq!(decode_pnm(&enc16).unwrap(), gray16);

        let rgba = PnmImage::new_u8(
            2,
            1,
            JxlPixelLayout::Rgba,
            vec![255, 0, 128, 200, 10, 20, 30, 40],
        )
        .unwrap();
        let enc_pam = encode_pnm(&rgba).unwrap();
        assert!(enc_pam.starts_with(b"P7\n"));
        assert_eq!(decode_pnm(&enc_pam).unwrap(), rgba);
    }

    #[test]
    fn pnm_comments_and_truncation_handled_safely() {
        let with_comment = b"P6\n# generated photo\n2 1\n255\n\x01\x02\x03\x04\x05\x06";
        let img = decode_pnm(with_comment).unwrap();
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 1);
        assert_eq!(img.samples, PnmSamples::U8(vec![1, 2, 3, 4, 5, 6]));

        assert!(matches!(
            decode_pnm(b"P6\n2 2\n255\n\x01\x02"),
            Err(PnmError::UnexpectedEof)
        ));
    }
}
