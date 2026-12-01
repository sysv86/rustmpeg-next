// SPDX-License-Identifier: Apache-2.0
//! JPEG XL and OpenEXR image pipeline with pure-Rust color management for `rustmpeg-next`.
//!
//! This crate implements the image and texture subsystem defined in `docs/CONCEPT.md`:
//!
//! * [`jxl`] — ISO/IEC 18181-1 (core codestream) and ISO/IEC 18181-2 (file format)
//!   JPEG XL v2 decoder and encoder (Modular lossless/near-lossless and VarDCT lossy);
//! * [`exr`] — OpenEXR v2/v3 decoder and encoder (OpenEXRCore-derived algorithms and
//!   tables, BSD-3-Clause; clean-room Apache-2.0 ITU-T T.814 HTJ2K module) supporting
//!   single-part and multi-part scanline, tiled (`OneLevel`, `MipmapLevels`,
//!   `RipmapLevels`), deep scanline, and deep tiled images across `None`, `Rle`,
//!   `Zips`, `Zip`, `Piz`, `Pxr24`, `B44`, `B44a`, `Dwaa`, `Dwab`, `Htj2k256`,
//!   `Htj2k32`, and `Zstd` codecs;
//! * [`cms`] — pure-Rust ICCv4 and CICP color management built on `moxcms`.
//!
//! Legacy formats (JPEG/JFIF, PNG, GIF, WebP, HEIC, AVIF) and legacy JPEG bitstream
//! reconstruction (`jbrd`) are excluded by architecture policy.

#![forbid(unsafe_code)]
#![feature(portable_simd)]

pub mod cms;
pub mod exr;
pub mod jxl;
pub mod pnm;
pub mod render;

pub use cms::{CmsError, CmsProfile, CmsRenderingIntent, CmsTransform};
pub use exr::{
    ExrAttribute, ExrAttributeValue, ExrBox2f, ExrBox2i, ExrChannelData, ExrChannelDesc,
    ExrChannelPlane, ExrChromaticities, ExrCompression, ExrConfig, ExrDecoder, ExrDeepSamples,
    ExrEncoder, ExrError, ExrFileHeader, ExrImage, ExrLevelImage, ExrLevelMode,
    ExrLevelRoundingMode, ExrLineOrder, ExrPart, ExrPartHeader, ExrPartType, ExrPreview,
    ExrSampleType, ExrTileDesc,
};
pub use jxl::{
    JxlBitDepth, JxlColorEncoding, JxlConfig, JxlContainerKind, JxlDecoder, JxlEncoder,
    JxlEncodingMode, JxlEntropyMode, JxlError, JxlFrame, JxlImage, JxlPixelLayout,
};
pub use pnm::{
    PnmError, PnmFormat, PnmImage, PnmSamples, decode_pnm, encode_pnm, encode_pnm_with_format,
};
pub use render::{
    RenderConfig, ToneMapOperator, linear_to_srgb_f32, render_exr_part_to_pnm,
    render_exr_to_jxl_image, render_exr_to_pnm,
};
