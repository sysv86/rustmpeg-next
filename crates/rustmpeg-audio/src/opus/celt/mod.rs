// SPDX-License-Identifier: Apache-2.0
//! CELT decoding primitives derived from RFC 6716, Section 4.3.
//!
//! This module is not a CELT packet decoder. The primitives are independently
//! testable building blocks for the eventual bit-exact decoding pipeline.

pub mod allocation;
pub mod energy;
pub mod header;
pub mod mdct;
mod mode_data;
pub mod pvq;
pub mod shape;

/// CELT has 21 frequency bands (RFC 6716, Table 55).
pub const BAND_COUNT: usize = 21;

/// CELT transform sizes at the internal 48 kHz sampling rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CeltFrameSize {
    /// 2.5 ms, 120 spectral coefficients.
    Samples120,
    /// 5 ms, 240 spectral coefficients.
    Samples240,
    /// 10 ms, 480 spectral coefficients.
    Samples480,
    /// 20 ms, 960 spectral coefficients.
    Samples960,
}

impl CeltFrameSize {
    /// Frame-size exponent LM from RFC 6716, Section 4.3.3.
    #[must_use]
    pub const fn lm(self) -> u32 {
        match self {
            Self::Samples120 => 0,
            Self::Samples240 => 1,
            Self::Samples480 => 2,
            Self::Samples960 => 3,
        }
    }

    /// Number of frequency-domain coefficients and output samples per frame.
    #[must_use]
    pub const fn samples(self) -> usize {
        120 << self.lm()
    }
}

/// Number of spectral coefficients in one channel of a CELT band.
///
/// The frequency-band boundaries are those defined by RFC 6716, Table 55.
/// Returns None for an invalid band number.
#[must_use]
pub const fn band_width(frame: CeltFrameSize, band: usize) -> Option<usize> {
    let base = match band {
        0..=7 => 1,
        8..=11 => 2,
        12..=14 => 4,
        15..=16 => 6,
        17 => 8,
        18 => 12,
        19 => 18,
        20 => 22,
        _ => return None,
    };
    Some(base << frame.lm())
}
