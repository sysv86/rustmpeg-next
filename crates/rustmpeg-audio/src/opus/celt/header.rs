// SPDX-License-Identifier: Apache-2.0
//! CELT frame flags and time-frequency syntax (RFC 6716, Table 56,
//! Sections 4.3.1 and 4.3.7.1).

use super::{BAND_COUNT, CeltFrameSize, mode_data::TF_SELECT};
use crate::opus::{MAX_FRAME_BYTES, OpusError, RangeDecoder};

/// Pitch post-filter parameters, in 48 kHz samples and linear gain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostFilter {
    /// Pitch delay in samples.
    pub period: usize,
    /// Linear filter gain.
    pub gain: f64,
    /// Three-way tapset index.
    pub tapset: u8,
}

/// Leading CELT symbols, preceding coarse energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeltHeader {
    /// A silent frame has no subsequent CELT symbols.
    pub silence: bool,
    /// Optional pitch post-filter configuration.
    pub postfilter: Option<PostFilter>,
    /// Short-transform flag.
    pub transient: bool,
    /// Disable inter-frame coarse-energy prediction.
    pub intra: bool,
}

fn budget(frame_bytes: usize) -> Result<u32, OpusError> {
    if frame_bytes > MAX_FRAME_BYTES {
        return Err(OpusError::Malformed("invalid CELT frame length"));
    }
    Ok(frame_bytes as u32 * 8)
}

/// Decodes the leading flags in Table 56 order.
///
/// The range decoder must be positioned at the start of the CELT portion;
/// `frame_bytes` is the complete entropy payload size. The post-filter is
/// available only when the coded band start is zero. Budget gating is
/// conservative; tiny non-silent frame interoperability remains subject to
/// end-to-end conformance testing.
///
/// # Errors
/// Rejects invalid bounds or entropy states.
pub fn decode_header(
    decoder: &mut RangeDecoder<'_>,
    frame: CeltFrameSize,
    frame_bytes: usize,
    start: usize,
) -> Result<CeltHeader, OpusError> {
    let total = budget(frame_bytes)?;
    if start >= BAND_COUNT {
        return Err(OpusError::Malformed("invalid CELT band start"));
    }
    let silence =
        decoder.tell() >= total || (decoder.tell() == 1 && decoder.decode_bit_logp(15)?);
    if silence {
        return Ok(CeltHeader {
            silence: true,
            postfilter: None,
            transient: false,
            intra: false,
        });
    }
    let postfilter = if start == 0 && decoder.tell() + 16 <= total && decoder.decode_bit_logp(1)? {
        let octave = decoder.decode_uint(6)?;
        let pitch = decoder.decode_raw_bits(4 + octave)?;
        let period = ((16 << octave) + pitch - 1) as usize;
        let gain = 3.0 * f64::from(decoder.decode_raw_bits(3)? + 1) / 32.0;
        let tapset = if decoder.tell() + 2 <= total {
            decoder.decode_icdf(&[2, 1, 0], 2)?
        } else {
            0
        };
        Some(PostFilter {
            period,
            gain,
            tapset,
        })
    } else {
        None
    };
    let transient = frame.lm() != 0 && decoder.tell() + 3 <= total && decoder.decode_bit_logp(3)?;
    let intra = decoder.tell() + 3 <= total && decoder.decode_bit_logp(3)?;
    Ok(CeltHeader {
        silence,
        postfilter,
        transient,
        intra,
    })
}

/// Per-band time-frequency adjustments and spectral spreading selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TfSpread {
    /// Resolution change indexed by absolute band.
    pub changes: [i8; BAND_COUNT],
    /// Spread index from the four-symbol PDF in Table 56.
    pub spread: u8,
}

/// Decodes time-frequency flags, then the spreading selector, after coarse
/// energy and before dynamic allocation. The mapping data is the isolated
/// RFC 6716 Appendix A `tf_select_table`.
///
/// # Errors
/// Rejects invalid band bounds or entropy states.
pub fn decode_tf_and_spread(
    decoder: &mut RangeDecoder<'_>,
    frame: CeltFrameSize,
    frame_bytes: usize,
    start: usize,
    end: usize,
    transient: bool,
) -> Result<TfSpread, OpusError> {
    let total = budget(frame_bytes)?;
    if start >= end || end > BAND_COUNT || (transient && frame.lm() == 0) {
        return Err(OpusError::Malformed("invalid CELT TF configuration"));
    }
    let mut changes = [0; BAND_COUNT];
    let mut logp = if transient { 2 } else { 4 };
    let reserve = frame.lm() != 0 && decoder.tell() + logp < total;
    let tf_budget = total - u32::from(reserve);
    let mut current = false;
    let mut any = false;
    for change in &mut changes[start..end] {
        if decoder.tell() + logp <= tf_budget {
            current ^= decoder.decode_bit_logp(logp)?;
        }
        *change = i8::from(current);
        any |= current;
        logp = if transient { 4 } else { 5 };
    }
    let row = frame.lm() as usize * 8 + usize::from(transient) * 4;
    let select = reserve
        && TF_SELECT[row + usize::from(any)] != TF_SELECT[row + 2 + usize::from(any)]
        && decoder.decode_bit_logp(1)?;
    for change in &mut changes[start..end] {
        *change = TF_SELECT[row + 2 * usize::from(select) + *change as usize];
    }
    // Table 56 PDF: {7,2,21,2}/32; default is normal spreading.
    let spread = if decoder.tell() + 4 <= total {
        decoder.decode_icdf(&[25, 23, 2, 0], 5)?
    } else {
        2
    };
    Ok(TfSpread { changes, spread })
}
