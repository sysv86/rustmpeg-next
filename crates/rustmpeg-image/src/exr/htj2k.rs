// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust OpenEXR High-Throughput JPEG 2000 (`HTJ2K256` / `HTJ2K32`) codec.
//!
//! Implements the OpenEXR HTJ2K chunk wrapper (`"HT"` magic, big-endian `PLEN`,
//! `NCH`, and strict permutation `channel_map`) and the lossless ISO/IEC 15444-15
//! (Rec. ITU-T T.814) HTJ2K codestream profile:
//!
//! * Main/tile-part markers: `SOC`, `SIZ`, `CAP`, `COD`, `COC`, `QCD`, `QCC`, `NLT` (Type 3), `COM`, `TLM`, `SOT`, `SOD`, `EOC`.
//! * ITU-T T.800 Annex B.10 packet headers (bit-stuffing, tag-trees, pass count, `Lblock`, segment lengths, all five progression orders).
//! * ITU-T T.814 §7.3 HT Cleanup Pass decoder and encoder (`MEL`, `CxtVLC`, `U-VLC`, `MagSgn`, 12-bit `Scup` trailer).
//! * ITU-T T.800 Annex F.3.8 reversible 5/3 DWT and Annex G.2 reversible colour transform (`RCT`).

use super::ExrError;
use super::header::{ExrChannelDesc, ExrSampleType};
use super::htj2k_tables::vlc_tables;

const HT_CHUNK_MAGIC: [u8; 2] = *b"HT";
const MEL_EXP: [u8; 13] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5];

/// Maximum supported codestream width or height per chunk (prevents OOM DoS).
const MAX_CHUNK_DIM: usize = 65_536;
/// Maximum supported code-block area (1024 samples per ITU-T T.800 Table A.18,
/// relaxed slightly to 4096 for safety).
const MAX_CB_SAMPLES: usize = 4096;

/// Decompresses an OpenEXR `HTJ2K256` or `HTJ2K32` chunk payload into the
/// standard OpenEXR scanline-interleaved byte layout.
pub fn htj2k_decompress_chunk(
    packed: &[u8],
    expected_uncompressed_size: usize,
    channels: &[ExrChannelDesc],
    region_width: usize,
    y_start: i32,
    num_lines: usize,
) -> Result<Vec<u8>, ExrError> {
    if packed.len() < 8 || packed[0..2] != HT_CHUNK_MAGIC {
        return Err(ExrError::CorruptChunk("invalid HTJ2K chunk magic"));
    }
    let plen = u32::from_be_bytes([packed[2], packed[3], packed[4], packed[5]]) as usize;
    let header_end = 6usize
        .checked_add(plen)
        .ok_or(ExrError::CorruptChunk("HTJ2K chunk header length overflow"))?;
    if header_end > packed.len() || plen < 2 {
        return Err(ExrError::CorruptChunk(
            "HTJ2K chunk header exceeds compressed buffer",
        ));
    }
    let nch = u16::from_be_bytes([packed[6], packed[7]]) as usize;
    if nch != channels.len() || plen != 2 + nch * 2 {
        return Err(ExrError::CorruptChunk(
            "HTJ2K channel map count does not match chunk channels",
        ));
    }
    let mut channel_map = Vec::with_capacity(nch);
    let mut seen = vec![false; nch];
    for i in 0..nch {
        let off = 8 + i * 2;
        let file_idx = u16::from_be_bytes([packed[off], packed[off + 1]]) as usize;
        if file_idx >= nch || seen[file_idx] {
            return Err(ExrError::CorruptChunk(
                "HTJ2K channel map is not a strict permutation",
            ));
        }
        seen[file_idx] = true;
        channel_map.push(file_idx);
    }

    let codestream = &packed[header_end..];
    let decoded = decode_htj2k_codestream(codestream)?;
    if decoded.components.len() != nch {
        return Err(ExrError::CorruptChunk(
            "HTJ2K codestream component count mismatch",
        ));
    }

    // Reassemble OpenEXR scanline-interleaved chunk layout.
    let mut out = vec![0u8; expected_uncompressed_size];
    let mut file_to_cs = vec![0usize; nch];
    for (cs_c, &file_c) in channel_map.iter().enumerate() {
        file_to_cs[file_c] = cs_c;
    }

    let mut pos = 0usize;
    for line_idx in 0..num_lines {
        let y_abs = i64::from(y_start) + line_idx as i64;
        for (file_c, ch) in channels.iter().enumerate() {
            let ys = i64::from(ch.y_sampling.max(1));
            if y_abs.rem_euclid(ys) != 0 {
                continue;
            }
            let cs_c = file_to_cs[file_c];
            let comp = &decoded.components[cs_c];
            let xs = ch.x_sampling.max(1) as usize;
            let expected_w = region_width.div_ceil(xs);
            let comp_y = (line_idx / (ys as usize)).min(comp.height.saturating_sub(1));
            if comp.width < expected_w || comp.height == 0 {
                return Err(ExrError::CorruptChunk(
                    "HTJ2K decoded component smaller than chunk channel",
                ));
            }
            let row_start = comp_y * comp.width;
            let bpe = match ch.sample_type {
                ExrSampleType::Half => 2,
                ExrSampleType::Float | ExrSampleType::Uint => 4,
            };
            let row_bytes = expected_w
                .checked_mul(bpe)
                .ok_or(ExrError::CorruptChunk("HTJ2K row size overflow"))?;
            if pos + row_bytes > out.len() {
                return Err(ExrError::CorruptChunk("HTJ2K output buffer overrun"));
            }
            let nlt3 = decoded.nlt_type3.get(cs_c).copied().unwrap_or(false);
            let is_signed = decoded.signed.get(cs_c).copied().unwrap_or(false);
            let bit_depth = decoded.bit_depth.get(cs_c).copied().unwrap_or(16);

            match ch.sample_type {
                ExrSampleType::Half => {
                    for x in 0..expected_w {
                        let s = comp.samples[row_start + x];
                        let bits = if nlt3 {
                            nlt3_inverse_u16(s)
                        } else if is_signed {
                            (s as i16) as u16
                        } else {
                            let shift = 1i64 << (bit_depth.saturating_sub(1));
                            (s + shift).clamp(0, 65535) as u16
                        };
                        let dst = pos + x * 2;
                        out[dst..dst + 2].copy_from_slice(&bits.to_le_bytes());
                    }
                }
                ExrSampleType::Float => {
                    for x in 0..expected_w {
                        let s = comp.samples[row_start + x];
                        let bits = if nlt3 {
                            nlt3_inverse_u32(s)
                        } else if is_signed {
                            (s as i32) as u32
                        } else {
                            let shift = 1i64 << (bit_depth.saturating_sub(1));
                            (s + shift).clamp(0, i64::from(u32::MAX)) as u32
                        };
                        let dst = pos + x * 4;
                        out[dst..dst + 4].copy_from_slice(&bits.to_le_bytes());
                    }
                }
                ExrSampleType::Uint => {
                    for x in 0..expected_w {
                        let s = comp.samples[row_start + x];
                        let bits = if is_signed {
                            (s as i32) as u32
                        } else {
                            let shift = 1i64 << (bit_depth.saturating_sub(1));
                            (s + shift).clamp(0, i64::from(u32::MAX)) as u32
                        };
                        let dst = pos + x * 4;
                        out[dst..dst + 4].copy_from_slice(&bits.to_le_bytes());
                    }
                }
            }
            pos += row_bytes;
        }
    }
    Ok(out)
}

/// Compresses an OpenEXR scanline-interleaved chunk into `HTJ2K256` or `HTJ2K32`.
pub fn htj2k_compress_chunk(
    uncompressed: &[u8],
    channels: &[ExrChannelDesc],
    region_width: usize,
    y_start: i32,
    num_lines: usize,
) -> Result<Vec<u8>, ExrError> {
    if channels.is_empty() || region_width == 0 || num_lines == 0 {
        return Ok(uncompressed.to_vec());
    }
    let nch = channels.len();

    // Build channel_map: place (R, G, B) first if all 3 exist as 1x1 Half channels so RCT applies.
    let mut channel_map = Vec::with_capacity(nch);
    let r_idx = channels.iter().position(|c| c.name == "R");
    let g_idx = channels.iter().position(|c| c.name == "G");
    let b_idx = channels.iter().position(|c| c.name == "B");
    let use_rct = if let (Some(ri), Some(gi), Some(bi)) = (r_idx, g_idx, b_idx) {
        let rc = &channels[ri];
        let gc = &channels[gi];
        let bc = &channels[bi];
        rc.sample_type == ExrSampleType::Half
            && gc.sample_type == ExrSampleType::Half
            && bc.sample_type == ExrSampleType::Half
            && rc.x_sampling == 1
            && rc.y_sampling == 1
            && gc.x_sampling == 1
            && gc.y_sampling == 1
            && bc.x_sampling == 1
            && bc.y_sampling == 1
    } else {
        false
    };
    if use_rct {
        let (ri, gi, bi) = (r_idx.unwrap(), g_idx.unwrap(), b_idx.unwrap());
        channel_map.push(ri);
        channel_map.push(gi);
        channel_map.push(bi);
        for i in 0..nch {
            if i != ri && i != gi && i != bi {
                channel_map.push(i);
            }
        }
    } else {
        for i in 0..nch {
            channel_map.push(i);
        }
    }

    // De-interleave OpenEXR chunk into per-component planes.
    let mut file_to_cs = vec![0usize; nch];
    for (cs_c, &file_c) in channel_map.iter().enumerate() {
        file_to_cs[file_c] = cs_c;
    }

    let mut comp_widths = vec![0usize; nch];
    let mut comp_heights = vec![0usize; nch];
    let mut comp_xs = vec![1u8; nch];
    let mut comp_ys = vec![1u8; nch];
    let mut comp_depths = vec![16u8; nch];
    let mut comp_signed = vec![false; nch];
    let mut comp_nlt3 = vec![false; nch];
    let mut comp_samples: Vec<Vec<i64>> = Vec::with_capacity(nch);

    for (cs_c, &file_c) in channel_map.iter().enumerate() {
        let ch = &channels[file_c];
        let xs = ch.x_sampling.max(1) as usize;
        let ys = ch.y_sampling.max(1) as usize;
        let w = region_width.div_ceil(xs);
        let mut h = 0usize;
        for line_idx in 0..num_lines {
            let y_abs = i64::from(y_start) + line_idx as i64;
            if y_abs.rem_euclid(ys as i64) == 0 {
                h += 1;
            }
        }
        comp_widths[cs_c] = w;
        comp_heights[cs_c] = h;
        comp_xs[cs_c] = xs.min(255) as u8;
        comp_ys[cs_c] = ys.min(255) as u8;
        match ch.sample_type {
            ExrSampleType::Half => {
                comp_depths[cs_c] = 16;
                comp_signed[cs_c] = true;
                comp_nlt3[cs_c] = true;
            }
            ExrSampleType::Float => {
                comp_depths[cs_c] = 32;
                comp_signed[cs_c] = true;
                comp_nlt3[cs_c] = true;
            }
            ExrSampleType::Uint => {
                comp_depths[cs_c] = 32;
                comp_signed[cs_c] = false;
                comp_nlt3[cs_c] = false;
            }
        }
        comp_samples.push(vec![0i64; w * h]);
    }

    let mut pos = 0usize;
    let mut comp_row_cursor = vec![0usize; nch];
    for line_idx in 0..num_lines {
        let y_abs = i64::from(y_start) + line_idx as i64;
        for (file_c, ch) in channels.iter().enumerate() {
            let ys = i64::from(ch.y_sampling.max(1));
            if y_abs.rem_euclid(ys) != 0 {
                continue;
            }
            let cs_c = file_to_cs[file_c];
            let w = comp_widths[cs_c];
            let row = comp_row_cursor[cs_c];
            comp_row_cursor[cs_c] += 1;
            let row_start = row * w;
            let bpe = match ch.sample_type {
                ExrSampleType::Half => 2,
                ExrSampleType::Float | ExrSampleType::Uint => 4,
            };
            let row_bytes = w * bpe;
            if pos + row_bytes > uncompressed.len() {
                return Err(ExrError::CorruptChunk(
                    "uncompressed chunk shorter than geometry",
                ));
            }
            match ch.sample_type {
                ExrSampleType::Half => {
                    for x in 0..w {
                        let off = pos + x * 2;
                        let bits = u16::from_le_bytes([uncompressed[off], uncompressed[off + 1]]);
                        comp_samples[cs_c][row_start + x] = nlt3_forward_u16(bits);
                    }
                }
                ExrSampleType::Float => {
                    for x in 0..w {
                        let off = pos + x * 4;
                        let bits = u32::from_le_bytes([
                            uncompressed[off],
                            uncompressed[off + 1],
                            uncompressed[off + 2],
                            uncompressed[off + 3],
                        ]);
                        comp_samples[cs_c][row_start + x] = nlt3_forward_u32(bits);
                    }
                }
                ExrSampleType::Uint => {
                    let shift = 1i64 << 31;
                    for x in 0..w {
                        let off = pos + x * 4;
                        let bits = u32::from_le_bytes([
                            uncompressed[off],
                            uncompressed[off + 1],
                            uncompressed[off + 2],
                            uncompressed[off + 3],
                        ]);
                        comp_samples[cs_c][row_start + x] = i64::from(bits) - shift;
                    }
                }
            }
            pos += row_bytes;
        }
    }

    // Check if any component has 0 height (subsampled chunk with 0 rows for a channel); fall back cleanly.
    if comp_heights.contains(&0) {
        return Ok(uncompressed.to_vec());
    }

    let codestream = encode_htj2k_codestream(
        region_width,
        num_lines,
        use_rct,
        &comp_widths,
        &comp_heights,
        &comp_xs,
        &comp_ys,
        &comp_depths,
        &comp_signed,
        &comp_nlt3,
        &mut comp_samples,
    )?;

    let plen = (2 + nch * 2) as u32;
    let mut out = Vec::with_capacity(6 + plen as usize + codestream.len());
    out.extend_from_slice(&HT_CHUNK_MAGIC);
    out.extend_from_slice(&plen.to_be_bytes());
    out.extend_from_slice(&(nch as u16).to_be_bytes());
    for &file_c in &channel_map {
        out.extend_from_slice(&(file_c as u16).to_be_bytes());
    }
    out.extend_from_slice(&codestream);
    Ok(out)
}

// ============================================================================
// ISO/IEC 15444-2 NLT Type 3 (Sign-Magnitude <-> Two's Complement)
// ============================================================================

#[inline]
fn nlt3_forward_u16(bits: u16) -> i64 {
    if (bits & 0x8000) == 0 {
        i64::from(bits)
    } else {
        // Sign-magnitude negative: map 0x8000..=0xFFFF bijectively to -1..=-32768
        // Wait: in ISO/IEC 15444-2 Annex N / OpenJPH NLT type 3:
        // For B-bit signed: if MSB==1, y = (1<<B) - 1 - (x & ((1<<(B-1))-1))? No,
        // let's use exact ISO 15444-2 Type 3: MSB=1 => -(mag) - 1? No, check OpenEXR!
        // OpenEXR / ISO 15444-2 Type 3:
        //   if x < 0 (MSB=1): y = -((x & 0x7FFF) as i32) - 1? OR y = (x ^ 0x7FFF) as i16?
        // Note: (x ^ 0x7FFF) as i16 maps 0x8000 -> 0xFFFF (-1) and 0xFFFF -> 0x8000 (-32768)!
        // Which is IDENTICAL to -((x & 0x7FFF) as i64) - 1!
        -i64::from(bits & 0x7FFF) - 1
    }
}

#[inline]
fn nlt3_inverse_u16(v: i64) -> u16 {
    if v >= 0 {
        (v as u16) & 0x7FFF
    } else {
        let mag = ((-v - 1) as u16) & 0x7FFF;
        0x8000 | mag
    }
}

#[inline]
fn nlt3_forward_u32(bits: u32) -> i64 {
    if (bits & 0x8000_0000) == 0 {
        i64::from(bits)
    } else {
        -i64::from(bits & 0x7FFF_FFFF) - 1
    }
}

#[inline]
fn nlt3_inverse_u32(v: i64) -> u32 {
    if v >= 0 {
        (v as u32) & 0x7FFF_FFFF
    } else {
        let mag = ((-v - 1) as u32) & 0x7FFF_FFFF;
        0x8000_0000 | mag
    }
}

// ============================================================================
// Codestream Header & Geometry Types
// ============================================================================

struct DecodedComponent {
    width: usize,
    height: usize,
    samples: Vec<i64>,
}

struct DecodedCodestream {
    components: Vec<DecodedComponent>,
    bit_depth: Vec<u8>,
    signed: Vec<bool>,
    nlt_type3: Vec<bool>,
}

#[derive(Clone, Debug)]
struct CompCodingStyle {
    decomp_levels: u8,
    cb_w: usize,
    cb_h: usize,
    cb_style: u8,
    guard_bits: u8,
    exponents: Vec<u8>,
}

#[derive(Clone, Debug)]
struct SizParams {
    xsiz: u32,
    ysiz: u32,
    xosiz: u32,
    yosiz: u32,
    xtsiz: u32,
    ytsiz: u32,
    xtosiz: u32,
    ytosiz: u32,
    csiz: usize,
    bit_depth: Vec<u8>,
    signed: Vec<bool>,
    xrsiz: Vec<u8>,
    yrsiz: Vec<u8>,
}

#[derive(Clone, Copy, Debug)]
struct SubbandGeom {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl SubbandGeom {
    #[inline]
    fn width(self) -> usize {
        self.x1.saturating_sub(self.x0)
    }
    #[inline]
    fn height(self) -> usize {
        self.y1.saturating_sub(self.y0)
    }
}

fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

fn subband_geom(
    tx0: usize,
    ty0: usize,
    tx1: usize,
    ty1: usize,
    decomp_levels: usize,
    res: usize,
    orient: usize, // 0=LL (res==0), 1=HL, 2=LH, 3=HH
) -> SubbandGeom {
    if res == 0 {
        let scale = 1usize << decomp_levels;
        return SubbandGeom {
            x0: ceil_div(tx0, scale),
            y0: ceil_div(ty0, scale),
            x1: ceil_div(tx1, scale),
            y1: ceil_div(ty1, scale),
        };
    }
    let nb = decomp_levels + 1 - res;
    let xo = usize::from(orient == 1 || orient == 3);
    let yo = usize::from(orient == 2 || orient == 3);
    let step = 1usize << nb;
    let half = 1usize << (nb - 1);
    let x0 = ceil_div(tx0.saturating_sub(xo * half), step);
    let y0 = ceil_div(ty0.saturating_sub(yo * half), step);
    let x1 = ceil_div(tx1.saturating_sub(xo * half), step);
    let y1 = ceil_div(ty1.saturating_sub(yo * half), step);
    SubbandGeom { x0, y0, x1, y1 }
}

// ============================================================================
// Codestream Decoder
// ============================================================================

fn read_u16_be(data: &[u8], pos: usize) -> Result<u16, ExrError> {
    if pos + 2 > data.len() {
        return Err(ExrError::UnexpectedEof);
    }
    Ok(u16::from_be_bytes([data[pos], data[pos + 1]]))
}

fn read_u32_be(data: &[u8], pos: usize) -> Result<u32, ExrError> {
    if pos + 4 > data.len() {
        return Err(ExrError::UnexpectedEof);
    }
    Ok(u32::from_be_bytes([
        data[pos],
        data[pos + 1],
        data[pos + 2],
        data[pos + 3],
    ]))
}

fn decode_htj2k_codestream(data: &[u8]) -> Result<DecodedCodestream, ExrError> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0x4F {
        return Err(ExrError::CorruptChunk("HTJ2K missing SOC marker"));
    }
    let mut pos = 2usize;
    let mut siz: Option<SizParams> = None;
    let mut prog_order = 0u8;
    let mut num_layers = 1u16;
    let mut mct = 0u8;
    let mut default_style: Option<CompCodingStyle> = None;
    let mut comp_styles: Vec<Option<CompCodingStyle>> = Vec::new();
    let mut nlt_type3: Vec<bool> = Vec::new();
    let mut tile_data: Vec<u8> = Vec::new();

    // Parse main header and tile-parts.
    while pos + 2 <= data.len() {
        let marker = read_u16_be(data, pos)?;
        pos += 2;
        if marker == 0xFFD9 {
            break; // EOC
        }
        if marker == 0xFF90 {
            // SOT
            let lsot = read_u16_be(data, pos)? as usize;
            if lsot < 10 || pos + lsot > data.len() {
                return Err(ExrError::CorruptChunk("HTJ2K invalid SOT marker"));
            }
            let isot = read_u16_be(data, pos + 2)?;
            let psot = read_u32_be(data, pos + 4)? as usize;
            if isot != 0 {
                return Err(ExrError::CorruptChunk(
                    "HTJ2K multi-tile codestream unsupported",
                ));
            }
            let sot_start = pos - 2;
            let tp_end = if psot == 0 {
                // Runs until EOC (0xFFD9) at end of codestream.
                if data.len() >= 2 && data[data.len() - 2] == 0xFF && data[data.len() - 1] == 0xD9 {
                    data.len() - 2
                } else {
                    data.len()
                }
            } else {
                sot_start
                    .checked_add(psot)
                    .filter(|&e| e <= data.len())
                    .ok_or(ExrError::CorruptChunk("HTJ2K SOT Psot out of bounds"))?
            };
            pos += lsot;
            // Parse optional tile-part header markers until SOD (0xFF93).
            while pos + 2 <= tp_end {
                let tm = read_u16_be(data, pos)?;
                pos += 2;
                if tm == 0xFF93 {
                    // SOD
                    tile_data.extend_from_slice(&data[pos..tp_end]);
                    pos = tp_end;
                    break;
                }
                let tlen = read_u16_be(data, pos)? as usize;
                if tlen < 2 || pos + tlen > tp_end {
                    return Err(ExrError::CorruptChunk("HTJ2K invalid tile-part marker"));
                }
                pos += tlen;
            }
            continue;
        }
        let seg_len = read_u16_be(data, pos)? as usize;
        if seg_len < 2 || pos + seg_len > data.len() {
            return Err(ExrError::CorruptChunk(
                "HTJ2K invalid marker segment length",
            ));
        }
        let seg = &data[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xFF51 => {
                // SIZ
                if seg.len() < 36 {
                    return Err(ExrError::CorruptChunk("HTJ2K SIZ too short"));
                }
                let xsiz = read_u32_be(seg, 2)?;
                let ysiz = read_u32_be(seg, 6)?;
                let xosiz = read_u32_be(seg, 10)?;
                let yosiz = read_u32_be(seg, 14)?;
                let xtsiz = read_u32_be(seg, 18)?;
                let ytsiz = read_u32_be(seg, 22)?;
                let xtosiz = read_u32_be(seg, 26)?;
                let ytosiz = read_u32_be(seg, 30)?;
                let csiz = read_u16_be(seg, 34)? as usize;
                if csiz == 0 || seg.len() < 36 + csiz * 3 {
                    return Err(ExrError::CorruptChunk("HTJ2K SIZ component list truncated"));
                }
                if xsiz <= xosiz || ysiz <= yosiz || xtsiz == 0 || ytsiz == 0 {
                    return Err(ExrError::CorruptChunk("HTJ2K invalid SIZ dimensions"));
                }
                let w = (xsiz - xosiz) as usize;
                let h = (ysiz - yosiz) as usize;
                if w > MAX_CHUNK_DIM || h > MAX_CHUNK_DIM {
                    return Err(ExrError::CorruptChunk("HTJ2K SIZ dimensions exceed limit"));
                }
                let mut bit_depth = Vec::with_capacity(csiz);
                let mut signed = Vec::with_capacity(csiz);
                let mut xrsiz = Vec::with_capacity(csiz);
                let mut yrsiz = Vec::with_capacity(csiz);
                for c in 0..csiz {
                    let s = seg[36 + c * 3];
                    let xr = seg[36 + c * 3 + 1];
                    let yr = seg[36 + c * 3 + 2];
                    if xr == 0 || yr == 0 {
                        return Err(ExrError::CorruptChunk("HTJ2K zero component subsampling"));
                    }
                    signed.push((s & 0x80) != 0);
                    bit_depth.push((s & 0x7F) + 1);
                    xrsiz.push(xr);
                    yrsiz.push(yr);
                }
                comp_styles = vec![None; csiz];
                nlt_type3 = vec![false; csiz];
                siz = Some(SizParams {
                    xsiz,
                    ysiz,
                    xosiz,
                    yosiz,
                    xtsiz,
                    ytsiz,
                    xtosiz,
                    ytosiz,
                    csiz,
                    bit_depth,
                    signed,
                    xrsiz,
                    yrsiz,
                });
            }
            0xFF52 => {
                // COD
                if seg.len() < 10 {
                    return Err(ExrError::CorruptChunk("HTJ2K COD too short"));
                }
                let scod = seg[0];
                if (scod & 0x06) != 0 {
                    return Err(ExrError::CorruptChunk("HTJ2K SOP/EPH markers unsupported"));
                }
                prog_order = seg[1];
                num_layers = read_u16_be(seg, 2)?;
                mct = seg[4];
                let decomp_levels = seg[5];
                let cb_w = 1usize << ((seg[6] & 0x0F) + 2);
                let cb_h = 1usize << ((seg[7] & 0x0F) + 2);
                let cb_style = seg[8];
                let wavelet = seg[9];
                if cb_w * cb_h > MAX_CB_SAMPLES || wavelet != 1 {
                    return Err(ExrError::CorruptChunk(
                        "HTJ2K unsupported codeblock size or non-5/3 wavelet",
                    ));
                }
                let prev_q = default_style.take();
                default_style = Some(CompCodingStyle {
                    decomp_levels,
                    cb_w,
                    cb_h,
                    cb_style,
                    guard_bits: prev_q.as_ref().map_or(1, |q| q.guard_bits),
                    exponents: prev_q.map_or_else(Vec::new, |q| q.exponents),
                });
            }
            0xFF5C => {
                // QCD
                if seg.is_empty() {
                    return Err(ExrError::CorruptChunk("HTJ2K QCD empty"));
                }
                let sqcd = seg[0];
                let qstyle = sqcd & 0x1F;
                let guard_bits = sqcd >> 5;
                if qstyle != 0 {
                    return Err(ExrError::CorruptChunk(
                        "HTJ2K non-reversible QCD unsupported",
                    ));
                }
                let exponents: Vec<u8> = seg[1..].iter().map(|&b| b >> 3).collect();
                if let Some(ref mut st) = default_style {
                    st.guard_bits = guard_bits;
                    st.exponents = exponents;
                } else {
                    default_style = Some(CompCodingStyle {
                        decomp_levels: 0,
                        cb_w: 64,
                        cb_h: 64,
                        cb_style: 0x40,
                        guard_bits,
                        exponents,
                    });
                }
            }
            0xFF5D => {
                // QCC
                let Some(ref sz) = siz else {
                    return Err(ExrError::CorruptChunk("HTJ2K QCC before SIZ"));
                };
                let (comp_idx, off) = if sz.csiz < 257 {
                    if seg.len() < 2 {
                        return Err(ExrError::CorruptChunk("HTJ2K QCC too short"));
                    }
                    (usize::from(seg[0]), 1)
                } else {
                    if seg.len() < 3 {
                        return Err(ExrError::CorruptChunk("HTJ2K QCC too short"));
                    }
                    (usize::from(read_u16_be(seg, 0)?), 2)
                };
                if comp_idx >= sz.csiz {
                    return Err(ExrError::CorruptChunk("HTJ2K QCC component out of range"));
                }
                let sqcc = seg[off];
                if (sqcc & 0x1F) != 0 {
                    return Err(ExrError::CorruptChunk(
                        "HTJ2K non-reversible QCC unsupported",
                    ));
                }
                let guard_bits = sqcc >> 5;
                let exponents: Vec<u8> = seg[off + 1..].iter().map(|&b| b >> 3).collect();
                let mut st = comp_styles[comp_idx]
                    .clone()
                    .or_else(|| default_style.clone())
                    .ok_or(ExrError::CorruptChunk("HTJ2K QCC without COD"))?;
                st.guard_bits = guard_bits;
                st.exponents = exponents;
                comp_styles[comp_idx] = Some(st);
            }
            0xFF76 => {
                // NLT (ISO/IEC 15444-2)
                if seg.len() >= 4 {
                    let cnlt = read_u16_be(seg, 0)? as usize;
                    let tnlt = seg[3];
                    if tnlt == 3 {
                        if cnlt == 65535 {
                            nlt_type3.fill(true);
                        } else if cnlt < nlt_type3.len() {
                            nlt_type3[cnlt] = true;
                        }
                    }
                }
            }
            // CAP (0xFF50), COM (0xFF64), TLM (0xFF55), etc.
            _ => {}
        }
    }

    let siz = siz.ok_or(ExrError::CorruptChunk("HTJ2K missing SIZ marker"))?;
    let def_style = default_style.ok_or(ExrError::CorruptChunk("HTJ2K missing COD marker"))?;
    if (def_style.cb_style & 0x40) == 0 {
        return Err(ExrError::CorruptChunk(
            "HTJ2K codestream missing HT flag in COD",
        ));
    }
    let styles: Vec<CompCodingStyle> = (0..siz.csiz)
        .map(|c| comp_styles[c].clone().unwrap_or_else(|| def_style.clone()))
        .collect();

    // Tile 0 bounds (validate first tile intersects image per GHSA-fw66-6xph-56jm).
    let tx0 = siz.xosiz.max(siz.xtosiz) as usize;
    let ty0 = siz.yosiz.max(siz.ytosiz) as usize;
    let tx1 = siz.xsiz.min(siz.xtosiz.saturating_add(siz.xtsiz)) as usize;
    let ty1 = siz.ysiz.min(siz.ytosiz.saturating_add(siz.ytsiz)) as usize;
    if tx0 >= tx1 || ty0 >= ty1 {
        return Err(ExrError::CorruptChunk(
            "HTJ2K tile does not intersect image",
        ));
    }

    // Build per-component subband arrays and codeblock states.
    struct CbState {
        included: bool,
        lblock: u32,
        zbp: u32,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        seg: Vec<u8>,
        passes: u32,
    }
    struct SbState {
        geom: SubbandGeom,
        cb_cols: usize,
        inc_tree: TagTree,
        zbp_tree: TagTree,
        cbs: Vec<CbState>,
        coeffs: Vec<i64>,
    }

    let mut comp_sbs: Vec<Vec<SbState>> = Vec::with_capacity(siz.csiz);
    let mut comp_bounds: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(siz.csiz);

    for c in 0..siz.csiz {
        let xr = usize::from(siz.xrsiz[c]);
        let yr = usize::from(siz.yrsiz[c]);
        let cx0 = ceil_div(tx0, xr);
        let cy0 = ceil_div(ty0, yr);
        let cx1 = ceil_div(tx1, xr);
        let cy1 = ceil_div(ty1, yr);
        comp_bounds.push((cx0, cy0, cx1, cy1));
        let st = &styles[c];
        let nl = usize::from(st.decomp_levels);
        let total_sbs = 1 + 3 * nl;
        let mut sbs = Vec::with_capacity(total_sbs);
        for res in 0..=nl {
            let orients: &[usize] = if res == 0 { &[0] } else { &[1, 2, 3] };
            for &orient in orients {
                let geom = subband_geom(cx0, cy0, cx1, cy1, nl, res, orient);
                let sb_w = geom.width();
                let sb_h = geom.height();
                let (cb_cols, cb_rows, cbs) = if sb_w == 0 || sb_h == 0 {
                    (0, 0, Vec::new())
                } else {
                    let cb_x0 = geom.x0 / st.cb_w;
                    let cb_y0 = geom.y0 / st.cb_h;
                    let cb_x1 = ceil_div(geom.x1, st.cb_w);
                    let cb_y1 = ceil_div(geom.y1, st.cb_h);
                    let cols = cb_x1 - cb_x0;
                    let rows = cb_y1 - cb_y0;
                    let mut list = Vec::with_capacity(cols * rows);
                    for cy in 0..rows {
                        for cx in 0..cols {
                            let x0 = ((cb_x0 + cx) * st.cb_w).max(geom.x0) - geom.x0;
                            let y0 = ((cb_y0 + cy) * st.cb_h).max(geom.y0) - geom.y0;
                            let x1 = ((cb_x0 + cx + 1) * st.cb_w).min(geom.x1) - geom.x0;
                            let y1 = ((cb_y0 + cy + 1) * st.cb_h).min(geom.y1) - geom.y0;
                            list.push(CbState {
                                included: false,
                                lblock: 3,
                                zbp: 0,
                                x0,
                                y0,
                                w: x1 - x0,
                                h: y1 - y0,
                                seg: Vec::new(),
                                passes: 0,
                            });
                        }
                    }
                    (cols, rows, list)
                };
                sbs.push(SbState {
                    geom,
                    cb_cols,
                    inc_tree: TagTree::new(cb_cols, cb_rows),
                    zbp_tree: TagTree::new(cb_cols, cb_rows),
                    cbs,
                    coeffs: vec![0i64; sb_w * sb_h],
                });
            }
        }
        comp_sbs.push(sbs);
    }

    // Determine packet visit order (1 precinct per resolution when Scod bit 0 == 0).
    let max_res = styles
        .iter()
        .map(|s| usize::from(s.decomp_levels) + 1)
        .max()
        .unwrap_or(1);
    let mut packet_order: Vec<(usize, usize, usize)> = Vec::new(); // (layer, res, comp)
    match prog_order {
        0 => {
            // LRCP
            for l in 0..usize::from(num_layers) {
                for r in 0..max_res {
                    for (c, st) in styles.iter().enumerate() {
                        if r <= usize::from(st.decomp_levels) {
                            packet_order.push((l, r, c));
                        }
                    }
                }
            }
        }
        1 | 2 => {
            // RLCP / RPCL (identical with 1 precinct per resolution)
            for r in 0..max_res {
                for l in 0..usize::from(num_layers) {
                    for (c, st) in styles.iter().enumerate() {
                        if r <= usize::from(st.decomp_levels) {
                            packet_order.push((l, r, c));
                        }
                    }
                }
            }
        }
        3 | 4 => {
            // PCRL / CPRL
            for (c, st) in styles.iter().enumerate() {
                for r in 0..=usize::from(st.decomp_levels) {
                    for l in 0..usize::from(num_layers) {
                        packet_order.push((l, r, c));
                    }
                }
            }
        }
        _ => return Err(ExrError::CorruptChunk("HTJ2K unknown progression order")),
    }

    // Parse packets from tile_data.
    let mut td_pos = 0usize;
    for (layer, res, c) in packet_order {
        if td_pos >= tile_data.len() {
            break;
        }
        let mut ph = PacketBitReader::new(&tile_data[td_pos..]);
        let non_empty = ph.read_bit()?;
        let sb_range = if res == 0 {
            0..1
        } else {
            let base = 1 + (res - 1) * 3;
            base..(base + 3)
        };
        let mut seg_lens: Vec<(usize, usize, usize)> = Vec::new(); // (sb_idx, cb_idx, len)
        if non_empty {
            for sb_idx in sb_range {
                let sb = &mut comp_sbs[c][sb_idx];
                for cb_idx in 0..sb.cbs.len() {
                    let cx = cb_idx % sb.cb_cols;
                    let cy = cb_idx / sb.cb_cols;
                    let included_now = if sb.cbs[cb_idx].included {
                        ph.read_bit()?
                    } else {
                        let inc = sb.inc_tree.decode_leq(&mut ph, cx, cy, layer as u32)?;
                        if inc {
                            sb.cbs[cb_idx].included = true;
                            sb.cbs[cb_idx].zbp = sb.zbp_tree.decode_value(&mut ph, cx, cy)?;
                        }
                        inc
                    };
                    if !included_now {
                        continue;
                    }
                    let passes = read_coding_passes(&mut ph)?;
                    while ph.read_bit()? {
                        sb.cbs[cb_idx].lblock += 1;
                    }
                    let bits_len = sb.cbs[cb_idx].lblock + floor_log2(passes);
                    let seg_len = ph.read_bits(bits_len as usize)? as usize;
                    sb.cbs[cb_idx].passes += passes;
                    seg_lens.push((sb_idx, cb_idx, seg_len));
                }
            }
        }
        ph.align_byte()?;
        td_pos += ph.bytes_consumed();
        for (sb_idx, cb_idx, seg_len) in seg_lens {
            if td_pos + seg_len > tile_data.len() {
                return Err(ExrError::CorruptChunk("HTJ2K codeblock segment truncated"));
            }
            comp_sbs[c][sb_idx].cbs[cb_idx]
                .seg
                .extend_from_slice(&tile_data[td_pos..td_pos + seg_len]);
            td_pos += seg_len;
        }
    }

    // Decode all HT codeblocks and reconstruct each component via inverse 5/3 DWT.
    let mut components = Vec::with_capacity(siz.csiz);
    for c in 0..siz.csiz {
        let (cx0, cy0, cx1, cy1) = comp_bounds[c];
        let st = &styles[c];
        for sb in &mut comp_sbs[c] {
            let sb_w = sb.geom.width();
            for cb in &sb.cbs {
                if cb.seg.is_empty() || cb.passes == 0 {
                    continue;
                }
                let block = decode_ht_cleanup(cb.w, cb.h, &cb.seg)?;
                for y in 0..cb.h {
                    for x in 0..cb.w {
                        sb.coeffs[(cb.y0 + y) * sb_w + (cb.x0 + x)] = block[y * cb.w + x];
                    }
                }
            }
        }
        // Inverse 5/3 DWT from res 0 up to decomp_levels.
        let nl = usize::from(st.decomp_levels);
        let mut ll = std::mem::take(&mut comp_sbs[c][0].coeffs);
        let mut ll_geom = comp_sbs[c][0].geom;
        for res in 1..=nl {
            let base = 1 + (res - 1) * 3;
            let hl = &comp_sbs[c][base];
            let lh = &comp_sbs[c][base + 1];
            let hh = &comp_sbs[c][base + 2];
            let scale = 1usize << (nl - res);
            let rx0 = ceil_div(cx0, scale);
            let ry0 = ceil_div(cy0, scale);
            let rx1 = ceil_div(cx1, scale);
            let ry1 = ceil_div(cy1, scale);
            ll = idwt_53_2d(
                rx0, ry0, rx1, ry1, &ll, ll_geom, &hl.coeffs, hl.geom, &lh.coeffs, lh.geom,
                &hh.coeffs, hh.geom,
            );
            ll_geom = SubbandGeom {
                x0: rx0,
                y0: ry0,
                x1: rx1,
                y1: ry1,
            };
        }
        components.push(DecodedComponent {
            width: cx1 - cx0,
            height: cy1 - cy0,
            samples: ll,
        });
    }

    // Inverse RCT when MCT == 1.
    if mct == 1 && components.len() >= 3 {
        let len = components[0].samples.len();
        if components[1].samples.len() == len && components[2].samples.len() == len {
            let (c0, rest) = components.split_at_mut(1);
            let (c1, c2) = rest.split_at_mut(1);
            let y_buf = &mut c0[0].samples;
            let cb_buf = &mut c1[0].samples;
            let cr_buf = &mut c2[0].samples;
            for i in 0..len {
                let y = y_buf[i];
                let cb = cb_buf[i];
                let cr = cr_buf[i];
                let g = y - ((cb + cr) >> 2);
                let r = cr + g;
                let b = cb + g;
                y_buf[i] = r;
                cb_buf[i] = g;
                cr_buf[i] = b;
            }
        }
    }

    Ok(DecodedCodestream {
        components,
        bit_depth: siz.bit_depth,
        signed: siz.signed,
        nlt_type3,
    })
}

// ============================================================================
// Packet Header Bit Reader / Writer & Tag-Tree (ITU-T T.800 Annex B.10)
// ============================================================================

struct PacketBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u8,
    bits_left: u8,
    prev_ff: bool,
}

impl<'a> PacketBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits_left: 0,
            prev_ff: false,
        }
    }

    fn read_bit(&mut self) -> Result<bool, ExrError> {
        if self.bits_left == 0 {
            if self.pos >= self.data.len() {
                return Err(ExrError::UnexpectedEof);
            }
            let b = self.data[self.pos];
            self.pos += 1;
            self.bits_left = if self.prev_ff { 7 } else { 8 };
            self.prev_ff = b == 0xFF;
            self.buf = b;
        }
        self.bits_left -= 1;
        Ok(((self.buf >> self.bits_left) & 1) != 0)
    }

    fn read_bits(&mut self, n: usize) -> Result<u32, ExrError> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_bit()?);
        }
        Ok(v)
    }

    fn align_byte(&mut self) -> Result<(), ExrError> {
        // If the last consumed byte was 0xFF, a stuffed byte follows in the packet header.
        if self.prev_ff {
            if self.pos >= self.data.len() {
                return Err(ExrError::UnexpectedEof);
            }
            self.pos += 1;
            self.prev_ff = false;
        }
        self.bits_left = 0;
        Ok(())
    }

    fn bytes_consumed(&self) -> usize {
        self.pos
    }
}

struct PacketBitWriter {
    out: Vec<u8>,
    buf: u8,
    bits_used: u8,
    max_bits: u8,
}

impl PacketBitWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            bits_used: 0,
            max_bits: 8,
        }
    }

    fn write_bit(&mut self, bit: bool) {
        self.buf = (self.buf << 1) | u8::from(bit);
        self.bits_used += 1;
        if self.bits_used == self.max_bits {
            let b = self.buf;
            self.out.push(b);
            self.buf = 0;
            self.bits_used = 0;
            self.max_bits = if b == 0xFF { 7 } else { 8 };
        }
    }

    fn write_bits(&mut self, val: u32, n: usize) {
        for i in (0..n).rev() {
            self.write_bit(((val >> i) & 1) != 0);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits_used > 0 {
            let b = self.buf << (self.max_bits - self.bits_used);
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0x00);
            }
        } else if self.max_bits == 7 {
            // Previous emitted byte was 0xFF; emit stuffed zero byte.
            self.out.push(0x00);
        }
        self.out
    }
}

fn read_coding_passes(r: &mut PacketBitReader<'_>) -> Result<u32, ExrError> {
    if !r.read_bit()? {
        return Ok(1);
    }
    if !r.read_bit()? {
        return Ok(2);
    }
    let v2 = r.read_bits(2)?;
    if v2 < 3 {
        return Ok(3 + v2);
    }
    let v5 = r.read_bits(5)?;
    if v5 < 31 {
        return Ok(6 + v5);
    }
    let v7 = r.read_bits(7)?;
    Ok(37 + v7)
}

#[inline]
fn floor_log2(v: u32) -> u32 {
    if v == 0 { 0 } else { 31 - v.leading_zeros() }
}

#[derive(Clone)]
struct TagTree {
    levels: Vec<(usize, usize, Vec<u32>, Vec<bool>)>, // (w, h, val, known)
}

impl TagTree {
    fn new(w: usize, h: usize) -> Self {
        let mut levels = Vec::new();
        if w > 0 && h > 0 {
            let (mut lw, mut lh) = (w, h);
            loop {
                levels.push((lw, lh, vec![0u32; lw * lh], vec![false; lw * lh]));
                if lw == 1 && lh == 1 {
                    break;
                }
                lw = lw.div_ceil(2);
                lh = lh.div_ceil(2);
            }
        }
        Self { levels }
    }

    fn set_values(&mut self, leaf_vals: &[u32]) {
        if self.levels.is_empty() {
            return;
        }
        self.levels[0].2.copy_from_slice(leaf_vals);
        for lvl in 1..self.levels.len() {
            let (pw, ph) = (self.levels[lvl - 1].0, self.levels[lvl - 1].1);
            let (cw, ch) = (self.levels[lvl].0, self.levels[lvl].1);
            for y in 0..ch {
                for x in 0..cw {
                    let mut m = u32::MAX;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let px = x * 2 + dx;
                            let py = y * 2 + dy;
                            if px < pw && py < ph {
                                m = m.min(self.levels[lvl - 1].2[py * pw + px]);
                            }
                        }
                    }
                    self.levels[lvl].2[y * cw + x] = m;
                }
            }
        }
    }

    fn decode_leq(
        &mut self,
        r: &mut PacketBitReader<'_>,
        x: usize,
        y: usize,
        threshold: u32,
    ) -> Result<bool, ExrError> {
        let num_levels = self.levels.len();
        let mut low = 0u32;
        for lvl in (0..num_levels).rev() {
            let lx = x >> lvl;
            let ly = y >> lvl;
            let lw = self.levels[lvl].0;
            let idx = ly * lw + lx;
            if self.levels[lvl].2[idx] < low {
                self.levels[lvl].2[idx] = low;
            }
            while !self.levels[lvl].3[idx] && self.levels[lvl].2[idx] <= threshold {
                if r.read_bit()? {
                    self.levels[lvl].3[idx] = true;
                } else {
                    self.levels[lvl].2[idx] += 1;
                }
            }
            low = self.levels[lvl].2[idx];
            if !self.levels[lvl].3[idx] {
                return Ok(false);
            }
        }
        Ok(low <= threshold)
    }

    fn decode_value(
        &mut self,
        r: &mut PacketBitReader<'_>,
        x: usize,
        y: usize,
    ) -> Result<u32, ExrError> {
        let num_levels = self.levels.len();
        let mut low = 0u32;
        for lvl in (0..num_levels).rev() {
            let lx = x >> lvl;
            let ly = y >> lvl;
            let lw = self.levels[lvl].0;
            let idx = ly * lw + lx;
            if self.levels[lvl].2[idx] < low {
                self.levels[lvl].2[idx] = low;
            }
            while !self.levels[lvl].3[idx] {
                if r.read_bit()? {
                    self.levels[lvl].3[idx] = true;
                } else {
                    self.levels[lvl].2[idx] += 1;
                }
            }
            low = self.levels[lvl].2[idx];
        }
        Ok(low)
    }

    fn encode_value(&mut self, w: &mut PacketBitWriter, x: usize, y: usize, threshold: u32) {
        let num_levels = self.levels.len();
        // Track currently emitted lower bound per node using `known` + a separate state array
        // isn't needed if we encode top-down cleanly using `known` as "value already coded".
        let mut cur_low = 0u32;
        for lvl in (0..num_levels).rev() {
            let lx = x >> lvl;
            let ly = y >> lvl;
            let lw = self.levels[lvl].0;
            let idx = ly * lw + lx;
            let val = self.levels[lvl].2[idx];
            if self.levels[lvl].3[idx] {
                cur_low = cur_low.max(val);
                continue;
            }
            while cur_low < val && cur_low <= threshold {
                w.write_bit(false);
                cur_low += 1;
            }
            if cur_low <= threshold {
                w.write_bit(true);
                self.levels[lvl].3[idx] = true;
            } else {
                break;
            }
        }
    }
}

// ============================================================================
// ITU-T T.814 §7.3 HT Cleanup Pass Decoder
// ============================================================================

#[inline]
fn mod_dcup(dcup: &[u8], pos: usize) -> u8 {
    let lcup = dcup.len();
    if pos == lcup - 1 {
        0xFF
    } else if pos == lcup - 2 {
        dcup[pos] | 0x0F
    } else {
        dcup[pos]
    }
}

struct MagSgnReader<'a> {
    dcup: &'a [u8],
    pcup: usize,
    pos: usize,
    bits: u8,
    tmp: u8,
    last: u8,
}

impl<'a> MagSgnReader<'a> {
    fn new(dcup: &'a [u8], pcup: usize) -> Self {
        Self {
            dcup,
            pcup,
            pos: 0,
            bits: 0,
            tmp: 0,
            last: 0,
        }
    }

    #[inline]
    fn import_bit(&mut self) -> Result<u32, ExrError> {
        if self.bits == 0 {
            self.bits = if self.last == 0xFF { 7 } else { 8 };
            if self.pos < self.pcup {
                self.tmp = mod_dcup(self.dcup, self.pos);
                if self.bits == 7 && (self.tmp & 0x80) != 0 {
                    return Err(ExrError::CorruptChunk("HTJ2K MagSgn invalid stuffing bit"));
                }
            } else if self.pos == self.pcup {
                self.tmp = 0xFF;
            } else {
                return Err(ExrError::CorruptChunk("HTJ2K MagSgn overrun"));
            }
            self.last = self.tmp;
            self.pos += 1;
        }
        let bit = u32::from(self.tmp & 1);
        self.tmp >>= 1;
        self.bits -= 1;
        Ok(bit)
    }

    fn decode_value(&mut self, mn: u32, i_n: u32) -> Result<u64, ExrError> {
        if mn >= u64::BITS {
            return Err(ExrError::CorruptChunk("HTJ2K MagSgn value exceeds 64 bits"));
        }
        let mut val = 0u64;
        for i in 0..mn {
            let b = u64::from(self.import_bit()?);
            val |= b << i;
        }
        val |= u64::from(i_n) << mn;
        Ok(val)
    }
}

struct MelReader<'a> {
    dcup: &'a [u8],
    pos: usize,
    bits: u8,
    tmp: u8,
    mel_k: usize,
    mel_run: i32,
    mel_one: bool,
}

impl<'a> MelReader<'a> {
    fn new(dcup: &'a [u8], pcup: usize) -> Self {
        Self {
            dcup,
            pos: pcup,
            bits: 0,
            tmp: 0,
            mel_k: 0,
            mel_run: 0,
            mel_one: false,
        }
    }

    #[inline]
    fn import_bit(&mut self) -> u32 {
        if self.bits == 0 {
            self.bits = if self.tmp == 0xFF { 7 } else { 8 };
            if self.pos < self.dcup.len() {
                self.tmp = mod_dcup(self.dcup, self.pos);
                self.pos += 1;
            } else {
                self.tmp = 0xFF;
            }
        }
        self.bits -= 1;
        u32::from((self.tmp >> self.bits) & 1)
    }

    fn decode_sym(&mut self) -> u8 {
        if self.mel_run == 0 && !self.mel_one {
            let mut eval = MEL_EXP[self.mel_k];
            let bit = self.import_bit();
            if bit == 1 {
                self.mel_run = 1 << eval;
                self.mel_k = (self.mel_k + 1).min(12);
            } else {
                self.mel_run = 0;
                while eval > 0 {
                    let b = self.import_bit() as i32;
                    self.mel_run = self.mel_run * 2 + b;
                    eval -= 1;
                }
                self.mel_k = self.mel_k.saturating_sub(1);
                self.mel_one = true;
            }
        }
        if self.mel_run > 0 {
            self.mel_run -= 1;
            0
        } else {
            self.mel_one = false;
            1
        }
    }
}

struct VlcReader<'a> {
    dcup: &'a [u8],
    pcup: usize,
    pos: isize,
    bits: u8,
    tmp: u8,
    last: u8,
}

impl<'a> VlcReader<'a> {
    fn new(dcup: &'a [u8], pcup: usize) -> Self {
        let lcup = dcup.len();
        let last = mod_dcup(dcup, lcup - 2);
        let tmp = last >> 4;
        let bits = if (tmp & 7) < 7 { 4 } else { 3 };
        Self {
            dcup,
            pcup,
            pos: lcup as isize - 3,
            bits,
            tmp,
            last,
        }
    }

    #[inline]
    fn import_bit(&mut self) -> Result<u32, ExrError> {
        if self.bits == 0 {
            if self.pos >= self.pcup as isize {
                self.tmp = mod_dcup(self.dcup, self.pos as usize);
            } else {
                return Err(ExrError::CorruptChunk("HTJ2K VLC underrun"));
            }
            self.bits = 8;
            if self.last > 0x8F && (self.tmp & 0x7F) == 0x7F {
                self.bits = 7;
            }
            self.last = self.tmp;
            self.pos -= 1;
        }
        let bit = u32::from(self.tmp & 1);
        self.tmp >>= 1;
        self.bits -= 1;
        Ok(bit)
    }

    fn decode_cxt_vlc(
        &mut self,
        table: &[u16; 1024],
        cq: usize,
    ) -> Result<(u8, u8, u8, u8), ExrError> {
        // Read bit-by-bit? Better: peek 7 bits using a tiny local buffer, or step bit-by-bit
        // against the 1024-entry table by checking prefix length!
        // Wait: because `import_bit` is exact, we can maintain a 32-bit shift register `reg`!
        // Let's keep it ultra-clean: read 1 bit at a time until `(table[(cq << 7) | cwd] & 7) == len`.
        let mut cwd = 0usize;
        let mut len = 0u16;
        while len < 7 {
            let b = self.import_bit()? as usize;
            cwd |= b << len;
            len += 1;
            let entry = table[(cq << 7) | cwd];
            if (entry & 0x7) == len {
                let u_off = ((entry >> 3) & 1) as u8;
                let rho = ((entry >> 4) & 0xF) as u8;
                let ek = ((entry >> 8) & 0xF) as u8;
                let e1 = ((entry >> 12) & 0xF) as u8;
                return Ok((rho, u_off, ek, e1));
            }
        }
        Err(ExrError::CorruptChunk("HTJ2K invalid CxtVLC codeword"))
    }

    fn decode_u_prefix(&mut self) -> Result<u32, ExrError> {
        if self.import_bit()? == 1 {
            return Ok(1);
        }
        if self.import_bit()? == 1 {
            return Ok(2);
        }
        if self.import_bit()? == 1 {
            Ok(3)
        } else {
            Ok(5)
        }
    }

    fn decode_u_suffix(&mut self, u_pfx: u32) -> Result<u32, ExrError> {
        if u_pfx < 3 {
            return Ok(0);
        }
        let mut val = self.import_bit()?;
        if u_pfx == 3 {
            return Ok(val);
        }
        for i in 1..5 {
            val |= self.import_bit()? << i;
        }
        Ok(val)
    }

    fn decode_u_ext(&mut self, u_sfx: u32) -> Result<u32, ExrError> {
        if u_sfx < 28 {
            return Ok(0);
        }
        let mut val = self.import_bit()?;
        for i in 1..4 {
            val |= self.import_bit()? << i;
        }
        Ok(val)
    }
}

#[inline]
fn mag_to_exp(mu: u64) -> u32 {
    if mu == 0 {
        0
    } else {
        // E_n = min{E | 2*mu - 1 < 2^E} = 64 - (2*mu - 1).leading_zeros()
        64 - (2 * mu - 1).leading_zeros()
    }
}

fn decode_ht_cleanup(w: usize, h: usize, dcup: &[u8]) -> Result<Vec<i64>, ExrError> {
    let lcup = dcup.len();
    if !(2..65535).contains(&lcup) {
        return Err(ExrError::CorruptChunk(
            "HTJ2K invalid cleanup segment length",
        ));
    }
    let scup = (usize::from(dcup[lcup - 1]) << 4) | usize::from(dcup[lcup - 2] & 0x0F);
    if scup < 2 || scup > lcup.min(4079) {
        return Err(ExrError::CorruptChunk("HTJ2K invalid Scup length"));
    }
    let pcup = lcup - scup;

    let qw = w.div_ceil(2);
    let qh = h.div_ceil(2);
    let tables = vlc_tables();

    let mut ms = MagSgnReader::new(dcup, pcup);
    let mut mel = MelReader::new(dcup, pcup);
    let mut vlc = VlcReader::new(dcup, pcup);

    let mut out = vec![0i64; w * h];
    // Per-quad significance pattern (4 bits) and bottom-row exponents from previous quad row.
    let mut prev_rho = vec![0u8; qw];
    let mut prev_exp = vec![[0u32; 2]; qw]; // [E_{4q+1} (bottom-left), E_{4q+3} (bottom-right)]

    for qy in 0..qh {
        let is_first_row = qy == 0;
        let table = if is_first_row {
            &tables.dec0
        } else {
            &tables.dec1
        };
        let mut cur_rho = vec![0u8; qw];
        let mut cur_exp = vec![[0u32; 2]; qw];

        let mut qx = 0usize;
        while qx < qw {
            let has_second = qx + 1 < qw;

            // Quad 1: compute context, decode SigEMB.
            let cq1 = if is_first_row {
                if qx == 0 {
                    0
                } else {
                    let r = cur_rho[qx - 1];
                    usize::from(((r & 0x03) != 0) as u8)
                        + 2 * usize::from((r >> 2) & 1)
                        + 4 * usize::from((r >> 3) & 1)
                }
            } else {
                let n = (prev_rho[qx] >> 1) & 1;
                let ne = (prev_rho[qx] >> 3) & 1;
                let nw = if qx > 0 {
                    (prev_rho[qx - 1] >> 3) & 1
                } else {
                    0
                };
                let nf = if qx + 1 < qw {
                    (prev_rho[qx + 1] >> 1) & 1
                } else {
                    0
                };
                let w_sw = if qx > 0 {
                    ((cur_rho[qx - 1] >> 2) & 1) | ((cur_rho[qx - 1] >> 3) & 1)
                } else {
                    0
                };
                usize::from(nw | n) + 2 * usize::from(w_sw) + 4 * usize::from(ne | nf)
            };

            let (rho1, uoff1, ek1, e1_1) = if cq1 == 0 && mel.decode_sym() == 0 {
                (0, 0, 0, 0)
            } else {
                vlc.decode_cxt_vlc(table, cq1)?
            };
            cur_rho[qx] = rho1;

            // Quad 2 (if present): compute context, decode SigEMB.
            let (rho2, uoff2, ek2, e1_2) = if has_second {
                let qx2 = qx + 1;
                let cq2 = if is_first_row {
                    let r = cur_rho[qx2 - 1];
                    usize::from(((r & 0x03) != 0) as u8)
                        + 2 * usize::from((r >> 2) & 1)
                        + 4 * usize::from((r >> 3) & 1)
                } else {
                    let n = (prev_rho[qx2] >> 1) & 1;
                    let ne = (prev_rho[qx2] >> 3) & 1;
                    let nw = (prev_rho[qx2 - 1] >> 3) & 1;
                    let nf = if qx2 + 1 < qw {
                        (prev_rho[qx2 + 1] >> 1) & 1
                    } else {
                        0
                    };
                    let w_sw = ((cur_rho[qx2 - 1] >> 2) & 1) | ((cur_rho[qx2 - 1] >> 3) & 1);
                    usize::from(nw | n) + 2 * usize::from(w_sw) + 4 * usize::from(ne | nf)
                };
                let res = if cq2 == 0 && mel.decode_sym() == 0 {
                    (0, 0, 0, 0)
                } else {
                    vlc.decode_cxt_vlc(table, cq2)?
                };
                cur_rho[qx2] = res.0;
                res
            } else {
                (0, 0, 0, 0)
            };

            // Quad-pair interleaved U-VLC decoding (ITU-T T.814 §7.3.4 & §7.3.6).
            let (u1, u2) = if is_first_row && has_second && uoff1 == 1 && uoff2 == 1 {
                let sm = mel.decode_sym();
                if sm == 1 {
                    let p1 = vlc.decode_u_prefix()?;
                    let p2 = vlc.decode_u_prefix()?;
                    let s1 = vlc.decode_u_suffix(p1)?;
                    let s2 = vlc.decode_u_suffix(p2)?;
                    let x1 = vlc.decode_u_ext(s1)?;
                    let x2 = vlc.decode_u_ext(s2)?;
                    (2 + p1 + s1 + 4 * x1, 2 + p2 + s2 + 4 * x2)
                } else {
                    let p1 = vlc.decode_u_prefix()?;
                    if p1 > 2 {
                        let u2_bit = vlc.import_bit()?;
                        let s1 = vlc.decode_u_suffix(p1)?;
                        let x1 = vlc.decode_u_ext(s1)?;
                        (p1 + s1 + 4 * x1, u2_bit + 1)
                    } else {
                        let p2 = vlc.decode_u_prefix()?;
                        let s1 = vlc.decode_u_suffix(p1)?;
                        let s2 = vlc.decode_u_suffix(p2)?;
                        let x1 = vlc.decode_u_ext(s1)?;
                        let x2 = vlc.decode_u_ext(s2)?;
                        (p1 + s1 + 4 * x1, p2 + s2 + 4 * x2)
                    }
                }
            } else {
                let p1 = if uoff1 == 1 {
                    vlc.decode_u_prefix()?
                } else {
                    0
                };
                let p2 = if has_second && uoff2 == 1 {
                    vlc.decode_u_prefix()?
                } else {
                    0
                };
                let s1 = if uoff1 == 1 {
                    vlc.decode_u_suffix(p1)?
                } else {
                    0
                };
                let s2 = if has_second && uoff2 == 1 {
                    vlc.decode_u_suffix(p2)?
                } else {
                    0
                };
                let x1 = if uoff1 == 1 { vlc.decode_u_ext(s1)? } else { 0 };
                let x2 = if has_second && uoff2 == 1 {
                    vlc.decode_u_ext(s2)?
                } else {
                    0
                };
                (p1 + s1 + 4 * x1, p2 + s2 + 4 * x2)
            };

            // Unpack MagSgn for quad 1 and (if present) quad 2.
            let quads: [(usize, u8, u8, u8, u32); 2] =
                [(qx, rho1, ek1, e1_1, u1), (qx + 1, rho2, ek2, e1_2, u2)];
            let count = if has_second { 2 } else { 1 };
            for &(qcol, rho, ek, e1, u_val) in quads.iter().take(count) {
                let kappa = if is_first_row {
                    1
                } else {
                    let gamma = u32::from(rho.count_ones() > 1);
                    let mut emax = prev_exp[qcol][0].max(prev_exp[qcol][1]);
                    if qcol > 0 {
                        emax = emax.max(prev_exp[qcol - 1][1]);
                    }
                    if qcol + 1 < qw {
                        emax = emax.max(prev_exp[qcol + 1][0]);
                    }
                    1u32.max(gamma * emax.saturating_sub(1))
                };
                let u_q = kappa + u_val;
                for j in 0..4usize {
                    let sigma = u32::from((rho >> j) & 1);
                    if sigma == 0 {
                        continue;
                    }
                    let k_n = u32::from((ek >> j) & 1);
                    let i_n = u32::from((e1 >> j) & 1);
                    let m_n = u_q.saturating_sub(k_n);
                    let v_n = ms.decode_value(m_n, i_n)?;
                    let mu = if m_n != 0 || i_n != 0 {
                        (v_n >> 1) + 1
                    } else {
                        0
                    };
                    let sign = (v_n & 1) != 0;
                    let magnitude = i64::try_from(mu)
                        .map_err(|_| ExrError::CorruptChunk("HTJ2K sample magnitude overflow"))?;
                    let sample = if sign { -magnitude } else { magnitude };
                    let sx = qcol * 2 + (j >> 1);
                    let sy = qy * 2 + (j & 1);
                    if sx < w && sy < h {
                        out[sy * w + sx] = sample;
                    }
                    if (j & 1) == 1 {
                        cur_exp[qcol][j >> 1] = mag_to_exp(mu);
                    }
                }
            }

            qx += 2;
        }

        prev_rho = cur_rho;
        prev_exp = cur_exp;
    }

    Ok(out)
}

// ============================================================================
// ITU-T T.814 §7.3 / Annex F HT Cleanup Pass Encoder
// ============================================================================

struct MagSgnWriter {
    out: Vec<u8>,
    buf: u8,
    bits: u8,
    max_bits: u8,
}

impl MagSgnWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            bits: 0,
            max_bits: 8,
        }
    }

    fn emit_bits(&mut self, mut val: u64, mut n: u32) {
        while n > 0 {
            let take = n.min(u32::from(self.max_bits - self.bits));
            let mask = (1u64 << take) - 1;
            self.buf |= ((val & mask) as u8) << self.bits;
            val >>= take;
            self.bits += take as u8;
            n -= take;
            if self.bits == self.max_bits {
                let b = self.buf;
                self.out.push(b);
                self.buf = 0;
                self.bits = 0;
                self.max_bits = if b == 0xFF { 7 } else { 8 };
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            // Pad unused high bits with 1s (safe, except avoid emitting trailing 0xFF).
            let pad_mask = ((1u16 << self.max_bits) - 1) as u8 & !((1u16 << self.bits) - 1) as u8;
            let b = self.buf | pad_mask;
            if b != 0xFF {
                self.out.push(b);
            }
        }
        // Per ITU-T T.814 §7.1.1 Note 3, MagSgn must not end with 0xFF.
        while self.out.last() == Some(&0xFF) {
            self.out.pop();
        }
        self.out
    }
}

struct MelWriter {
    out: Vec<u8>,
    buf: u8,
    bits: u8,
    max_bits: u8,
    mel_k: usize,
    mel_run: i32,
}

impl MelWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            buf: 0,
            bits: 0,
            max_bits: 8,
            mel_k: 0,
            mel_run: 0,
        }
    }

    fn put_bit(&mut self, b: bool) {
        self.buf = (self.buf << 1) | u8::from(b);
        self.bits += 1;
        if self.bits == self.max_bits {
            let byte = self.buf;
            self.out.push(byte);
            self.buf = 0;
            self.bits = 0;
            self.max_bits = if byte == 0xFF { 7 } else { 8 };
        }
    }

    fn encode_sym(&mut self, sym: u8) {
        let eval = MEL_EXP[self.mel_k];
        if sym == 0 {
            self.mel_run += 1;
            if self.mel_run >= (1 << eval) {
                self.put_bit(true);
                self.mel_run = 0;
                self.mel_k = (self.mel_k + 1).min(12);
            }
        } else {
            self.put_bit(false);
            for i in (0..eval).rev() {
                self.put_bit(((self.mel_run >> i) & 1) != 0);
            }
            self.mel_run = 0;
            self.mel_k = self.mel_k.saturating_sub(1);
        }
    }

    fn flush_partial(&mut self) -> (Vec<u8>, u8, u8) {
        if self.mel_run > 0 {
            self.put_bit(true);
            self.mel_run = 0;
        }
        // Return committed bytes plus any partial byte shifted to the top of max_bits.
        let rem_bits = self.bits;
        let rem_val = if rem_bits > 0 {
            self.buf << (self.max_bits - rem_bits)
        } else {
            0
        };
        (std::mem::take(&mut self.out), rem_val, rem_bits)
    }
}

struct VlcWriter {
    /// Bytes stored in reverse order (index 0 is `Dcup[Lcup - 2]`, index 1 is `Dcup[Lcup - 3]`, ...).
    rev_bytes: Vec<u8>,
    buf: u8,
    bits: u8,
    max_bits: u8,
    last: u8,
}

impl VlcWriter {
    fn new() -> Self {
        // First byte (Dcup[Lcup-2]) has low 4 bits reserved for Scup (set to 0x0F during coding).
        // Per ITU-T T.814 §7.1.4: initVLC sets VLC_last = Dcup[Lcup-2] | 0x0F,
        // VLC_tmp = VLC_last >> 4, VLC_bits = ((VLC_tmp & 7) < 7) ? 4 : 3.
        // We emit bits starting at bit 4 of rev_bytes[0], with 4 bits capacity (3 if bits 4..7 == 0b111).
        Self {
            rev_bytes: Vec::new(),
            buf: 0x0F,
            bits: 4,
            max_bits: 8,
            last: 0xFF,
        }
    }

    fn emit_bits(&mut self, mut val: u32, mut n: u32) {
        while n > 0 {
            let bit = (val & 1) as u8;
            val >>= 1;
            n -= 1;
            self.buf |= bit << self.bits;
            self.bits += 1;
            // Check reverse bit-stuffing condition:
            // When 7 bits are filled and last > 0x8F and (buf & 0x7F) == 0x7F, MSB is stuffed 0!
            if self.bits == 7 && self.last > 0x8F && (self.buf & 0x7F) == 0x7F {
                let byte = self.buf & 0x7F;
                self.rev_bytes.push(byte);
                self.last = byte;
                self.buf = 0;
                self.bits = 0;
                self.max_bits = 8;
            } else if self.bits == self.max_bits {
                let byte = self.buf;
                self.rev_bytes.push(byte);
                self.last = byte;
                self.buf = 0;
                self.bits = 0;
                self.max_bits = 8;
            }
        }
    }

    fn emit_u_prefix(&mut self, u: u32) {
        match u {
            1 => self.emit_bits(0b1, 1),
            2 => self.emit_bits(0b10, 2),
            3 | 4 => self.emit_bits(0b100, 3),
            _ => self.emit_bits(0b000, 3),
        }
    }

    fn emit_u_suffix(&mut self, u: u32) {
        if u == 3 || u == 4 {
            self.emit_bits(u - 3, 1);
        } else if (5..=32).contains(&u) {
            self.emit_bits(u - 5, 5);
        } else if u >= 33 {
            self.emit_bits(28 + ((u - 33) & 3), 5);
        }
    }

    fn emit_u_ext(&mut self, u: u32) {
        if u >= 33 {
            self.emit_bits((u - 33) >> 2, 4);
        }
    }

    fn flush_partial(&mut self) -> (Vec<u8>, u8, u8) {
        // Ensure at least the first byte (Dcup[Lcup - 2]) exists.
        if self.rev_bytes.is_empty() {
            let b = self.buf;
            self.rev_bytes.push(b);
            self.buf = 0;
            self.bits = 0;
        }
        (std::mem::take(&mut self.rev_bytes), self.buf, self.bits)
    }
}

fn encode_ht_cleanup(w: usize, h: usize, samples: &[i64]) -> Result<Vec<u8>, ExrError> {
    let qw = w.div_ceil(2);
    let qh = h.div_ceil(2);
    let tables = vlc_tables();

    let mut ms = MagSgnWriter::new();
    let mut mel = MelWriter::new();
    let mut vlc = VlcWriter::new();

    let mut prev_rho = vec![0u8; qw];
    let mut prev_exp = vec![[0u32; 2]; qw];

    for qy in 0..qh {
        let is_first_row = qy == 0;
        let enc_u0 = if is_first_row {
            &tables.enc0_u0
        } else {
            &tables.enc1_u0
        };
        let enc_u1 = if is_first_row {
            &tables.enc0_u1
        } else {
            &tables.enc1_u1
        };

        let mut cur_rho = vec![0u8; qw];
        let mut cur_exp = vec![[0u32; 2]; qw];

        let mut qx = 0usize;
        while qx < qw {
            let has_second = qx + 1 < qw;

            // Gather quad 1 and quad 2 samples, magnitudes, exponents, kappa, U_q, u_q.
            struct QuadInfo {
                rho: u8,
                u_q: u32,
                u_val: u32,
                u_off: u8,
                ek: u8,
                mu: [u64; 4],
                sign: [u64; 4],
            }

            let mut analyze_quad = |qcol: usize,
                                    cur_rho_slice: &mut [u8],
                                    cur_exp_slice: &mut [[u32; 2]]|
             -> QuadInfo {
                let mut rho = 0u8;
                let mut mu = [0u64; 4];
                let mut sign = [0u64; 4];
                let mut exps = [0u32; 4];
                let mut max_e = 0u32;
                for j in 0..4usize {
                    let sx = qcol * 2 + (j >> 1);
                    let sy = qy * 2 + (j & 1);
                    let s = if sx < w && sy < h {
                        samples[sy * w + sx]
                    } else {
                        0
                    };
                    if s != 0 {
                        rho |= 1 << j;
                        mu[j] = s.unsigned_abs();
                        sign[j] = u64::from(s < 0);
                        exps[j] = mag_to_exp(mu[j]);
                        max_e = max_e.max(exps[j]);
                    }
                    if (j & 1) == 1 {
                        cur_exp_slice[qcol][j >> 1] = exps[j];
                    }
                }
                cur_rho_slice[qcol] = rho;
                let kappa = if is_first_row {
                    1
                } else {
                    let gamma = u32::from(rho.count_ones() > 1);
                    let mut emax = prev_exp[qcol][0].max(prev_exp[qcol][1]);
                    if qcol > 0 {
                        emax = emax.max(prev_exp[qcol - 1][1]);
                    }
                    if qcol + 1 < qw {
                        emax = emax.max(prev_exp[qcol + 1][0]);
                    }
                    1u32.max(gamma * emax.saturating_sub(1))
                };
                let u_q = kappa.max(max_e);
                let u_val = u_q - kappa;
                let u_off = u8::from(u_val > 0);
                let mut e1_mask = 0usize;
                if u_off == 1 {
                    for (j, &e) in exps.iter().enumerate() {
                        if e == u_q {
                            e1_mask |= 1 << j;
                        }
                    }
                }

                let cq = if is_first_row {
                    if qcol == 0 {
                        0
                    } else {
                        let r = cur_rho_slice[qcol - 1];
                        usize::from(((r & 0x03) != 0) as u8)
                            + 2 * usize::from((r >> 2) & 1)
                            + 4 * usize::from((r >> 3) & 1)
                    }
                } else {
                    let n = (prev_rho[qcol] >> 1) & 1;
                    let ne = (prev_rho[qcol] >> 3) & 1;
                    let nw = if qcol > 0 {
                        (prev_rho[qcol - 1] >> 3) & 1
                    } else {
                        0
                    };
                    let nf = if qcol + 1 < qw {
                        (prev_rho[qcol + 1] >> 1) & 1
                    } else {
                        0
                    };
                    let w_sw = if qcol > 0 {
                        ((cur_rho_slice[qcol - 1] >> 2) & 1) | ((cur_rho_slice[qcol - 1] >> 3) & 1)
                    } else {
                        0
                    };
                    usize::from(nw | n) + 2 * usize::from(w_sw) + 4 * usize::from(ne | nf)
                };

                let mut ek = 0u8;
                if cq == 0 {
                    if rho == 0 {
                        mel.encode_sym(0);
                    } else {
                        mel.encode_sym(1);
                        let entry = if u_off == 0 {
                            enc_u0[(cq << 4) | usize::from(rho)]
                        } else {
                            enc_u1[(cq << 8) | (usize::from(rho) << 4) | e1_mask]
                        };
                        let w_code = u32::from(entry & 0x7F);
                        let lw = u32::from((entry >> 7) & 0x7);
                        ek = ((entry >> 10) & 0xF) as u8;
                        vlc.emit_bits(w_code, lw);
                    }
                } else {
                    let entry = if u_off == 0 {
                        enc_u0[(cq << 4) | usize::from(rho)]
                    } else {
                        enc_u1[(cq << 8) | (usize::from(rho) << 4) | e1_mask]
                    };
                    let w_code = u32::from(entry & 0x7F);
                    let lw = u32::from((entry >> 7) & 0x7);
                    ek = ((entry >> 10) & 0xF) as u8;
                    vlc.emit_bits(w_code, lw);
                }

                QuadInfo {
                    rho,
                    u_q,
                    u_val,
                    u_off,
                    ek,
                    mu,
                    sign,
                }
            };

            let q1 = analyze_quad(qx, &mut cur_rho, &mut cur_exp);
            let q2 = if has_second {
                Some(analyze_quad(qx + 1, &mut cur_rho, &mut cur_exp))
            } else {
                None
            };

            // Emit quad-pair interleaved U-VLC.
            if let Some(ref q2i) = q2 {
                if is_first_row && q1.u_off == 1 && q2i.u_off == 1 {
                    if q1.u_val > 2 && q2i.u_val > 2 {
                        mel.encode_sym(1);
                        let u1a = q1.u_val - 2;
                        let u2a = q2i.u_val - 2;
                        vlc.emit_u_prefix(u1a);
                        vlc.emit_u_prefix(u2a);
                        vlc.emit_u_suffix(u1a);
                        vlc.emit_u_suffix(u2a);
                        vlc.emit_u_ext(u1a);
                        vlc.emit_u_ext(u2a);
                    } else {
                        mel.encode_sym(0);
                        if q1.u_val > 2 {
                            // q2i.u_val is 1 or 2.
                            vlc.emit_u_prefix(q1.u_val);
                            vlc.emit_bits(q2i.u_val - 1, 1);
                            vlc.emit_u_suffix(q1.u_val);
                            vlc.emit_u_ext(q1.u_val);
                        } else {
                            vlc.emit_u_prefix(q1.u_val);
                            vlc.emit_u_prefix(q2i.u_val);
                            vlc.emit_u_suffix(q1.u_val);
                            vlc.emit_u_suffix(q2i.u_val);
                            vlc.emit_u_ext(q1.u_val);
                            vlc.emit_u_ext(q2i.u_val);
                        }
                    }
                } else {
                    if q1.u_off == 1 {
                        vlc.emit_u_prefix(q1.u_val);
                    }
                    if q2i.u_off == 1 {
                        vlc.emit_u_prefix(q2i.u_val);
                    }
                    if q1.u_off == 1 {
                        vlc.emit_u_suffix(q1.u_val);
                    }
                    if q2i.u_off == 1 {
                        vlc.emit_u_suffix(q2i.u_val);
                    }
                    if q1.u_off == 1 {
                        vlc.emit_u_ext(q1.u_val);
                    }
                    if q2i.u_off == 1 {
                        vlc.emit_u_ext(q2i.u_val);
                    }
                }
            } else if q1.u_off == 1 {
                vlc.emit_u_prefix(q1.u_val);
                vlc.emit_u_suffix(q1.u_val);
                vlc.emit_u_ext(q1.u_val);
            }

            // Emit MagSgn bits for quad 1 and (if present) quad 2.
            for qi in std::iter::once(&q1).chain(q2.iter()) {
                for j in 0..4usize {
                    if ((qi.rho >> j) & 1) == 0 {
                        continue;
                    }
                    let k_n = u32::from((qi.ek >> j) & 1);
                    let m_n = qi.u_q - k_n;
                    let v_n = 2 * (qi.mu[j] - 1) + qi.sign[j];
                    ms.emit_bits(v_n, m_n);
                }
            }

            qx += 2;
        }

        prev_rho = cur_rho;
        prev_exp = cur_exp;
    }

    // Fuse MagSgn + MEL + reversed VLC + 12-bit Scup trailer (ITU-T T.814 §7.1.1).
    let ms_bytes = ms.finish();
    let (mut mel_bytes, mel_rem, mel_rem_bits) = mel.flush_partial();
    let (mut vlc_rev, vlc_rem, vlc_rem_bits) = vlc.flush_partial();

    // Fuse partial MEL byte (MSB-aligned) and partial VLC byte (LSB-aligned).
    // If both fit in 1 byte without creating an illegal > 0xFF8F marker pair, fuse;
    // otherwise emit them separately safely.
    let fuse_possible = mel_rem_bits > 0
        && vlc_rem_bits > 0
        && (mel_rem_bits + vlc_rem_bits) <= 7
        && (mel_rem & vlc_rem) == 0;
    if fuse_possible {
        mel_bytes.push(mel_rem | vlc_rem);
    } else {
        if mel_rem_bits > 0 {
            mel_bytes.push(mel_rem);
        }
        if vlc_rem_bits > 0 {
            vlc_rev.push(vlc_rem);
        }
    }

    // Check boundary between mel_bytes.last() and vlc_rev.last() for > 0xFF8F marker hazard.
    if let (Some(&mb), Some(&vb)) = (mel_bytes.last(), vlc_rev.last())
        && mb == 0xFF
        && vb > 0x8F
    {
        mel_bytes.push(0x00);
    }
    // Also check boundary between ms_bytes.last() and first byte of MEL+VLC (note ms_bytes never ends with 0xFF).

    vlc_rev.reverse();
    // Append placeholder last byte for Scup (Dcup[Lcup - 1]).
    let scup = mel_bytes.len() + vlc_rev.len() + 1;
    if scup > 4079 {
        return Err(ExrError::CorruptChunk("HTJ2K Scup exceeds 4079 limit"));
    }
    let mut seg = Vec::with_capacity(ms_bytes.len() + scup);
    seg.extend_from_slice(&ms_bytes);
    seg.extend_from_slice(&mel_bytes);
    seg.extend_from_slice(&vlc_rev);
    seg.push(0x00);

    let lcup = seg.len();
    seg[lcup - 2] = (seg[lcup - 2] & 0xF0) | ((scup & 0x0F) as u8);
    seg[lcup - 1] = ((scup >> 4) & 0xFF) as u8;

    Ok(seg)
}

// ============================================================================
// Codestream Encoder (Single-Tile, Lossless 5/3, RPCL, HTJ2K)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn encode_htj2k_codestream(
    width: usize,
    height: usize,
    use_rct: bool,
    comp_widths: &[usize],
    comp_heights: &[usize],
    comp_xs: &[u8],
    comp_ys: &[u8],
    comp_depths: &[u8],
    comp_signed: &[bool],
    comp_nlt3: &[bool],
    comp_samples: &mut [Vec<i64>],
) -> Result<Vec<u8>, ExrError> {
    let csiz = comp_samples.len();

    // Forward RCT on components 0, 1, 2 when enabled.
    if use_rct && csiz >= 3 {
        let len = comp_samples[0].len();
        let (c0, rest) = comp_samples.split_at_mut(1);
        let (c1, c2) = rest.split_at_mut(1);
        for i in 0..len {
            let r = c0[0][i];
            let g = c1[0][i];
            let b = c2[0][i];
            let y = (r + 2 * g + b) >> 2;
            let cb = b - g;
            let cr = r - g;
            c0[0][i] = y;
            c1[0][i] = cb;
            c2[0][i] = cr;
        }
    }

    let min_dim = comp_widths
        .iter()
        .chain(comp_heights.iter())
        .copied()
        .min()
        .unwrap_or(1);
    let nl = if min_dim <= 1 {
        0usize
    } else {
        floor_log2(min_dim as u32).min(5) as usize
    };
    let cb_w = 64usize;
    let cb_h = 64usize;
    let cb_w_exp = 4u8; // 2^(4+2) = 64
    let cb_h_exp = 4u8;

    // Forward 5/3 DWT per component and HT cleanup encode every codeblock.
    struct EncSb {
        cb_cols: usize,
        cb_rows: usize,
        zbp: Vec<u32>,
        segs: Vec<Vec<u8>>,
        non_empty: Vec<bool>,
    }

    let mut comp_sbs: Vec<Vec<EncSb>> = Vec::with_capacity(csiz);
    let mut max_depth = 0u8;
    for &d in comp_depths {
        max_depth = max_depth.max(d);
    }
    let guard_bits = 2u8;

    for c in 0..csiz {
        let w = comp_widths[c];
        let h = comp_heights[c];
        let mut sbs_coeffs: Vec<(SubbandGeom, Vec<i64>)> = vec![
            (
                SubbandGeom {
                    x0: 0,
                    y0: 0,
                    x1: 0,
                    y1: 0,
                },
                Vec::new(),
            );
            1 + 3 * nl
        ];
        let mut cur = std::mem::take(&mut comp_samples[c]);
        let mut cur_w = w;
        let mut cur_h = h;
        for res in (1..=nl).rev() {
            let (ll, hl, lh, hh, lw, lh_h) = fdwt_53_2d(cur_w, cur_h, &cur);
            let hw = cur_w - lw;
            let hh_h = cur_h - lh_h;
            let base = 1 + (res - 1) * 3;
            sbs_coeffs[base] = (
                SubbandGeom {
                    x0: 0,
                    y0: 0,
                    x1: hw,
                    y1: lh_h,
                },
                hl,
            );
            sbs_coeffs[base + 1] = (
                SubbandGeom {
                    x0: 0,
                    y0: 0,
                    x1: lw,
                    y1: hh_h,
                },
                lh,
            );
            sbs_coeffs[base + 2] = (
                SubbandGeom {
                    x0: 0,
                    y0: 0,
                    x1: hw,
                    y1: hh_h,
                },
                hh,
            );
            cur = ll;
            cur_w = lw;
            cur_h = lh_h;
        }
        sbs_coeffs[0] = (
            SubbandGeom {
                x0: 0,
                y0: 0,
                x1: cur_w,
                y1: cur_h,
            },
            cur,
        );

        let depth = comp_depths[c];
        let mut enc_sbs = Vec::with_capacity(1 + 3 * nl);
        for (sb_idx, (geom, coeffs)) in sbs_coeffs.iter().enumerate() {
            let sb_w = geom.width();
            let sb_h = geom.height();
            let gain_bits = if sb_idx == 0 {
                0u8
            } else {
                match (sb_idx - 1) % 3 {
                    0 | 1 => 1u8,
                    _ => 2u8,
                }
            };
            let eps_b = depth + gain_bits + if use_rct && c < 3 { 2 } else { 0 };
            let mb = u32::from(guard_bits) + u32::from(eps_b) - 1;

            if sb_w == 0 || sb_h == 0 {
                enc_sbs.push(EncSb {
                    cb_cols: 0,
                    cb_rows: 0,
                    zbp: Vec::new(),
                    segs: Vec::new(),
                    non_empty: Vec::new(),
                });
                continue;
            }
            let cb_cols = sb_w.div_ceil(cb_w);
            let cb_rows = sb_h.div_ceil(cb_h);
            let ncb = cb_cols * cb_rows;
            let mut zbp_vec = vec![0u32; ncb];
            let mut segs = Vec::with_capacity(ncb);
            let mut non_empty = vec![false; ncb];

            for cy in 0..cb_rows {
                for cx in 0..cb_cols {
                    let bx0 = cx * cb_w;
                    let by0 = cy * cb_h;
                    let bw = cb_w.min(sb_w - bx0);
                    let bh = cb_h.min(sb_h - by0);
                    let mut blk = vec![0i64; bw * bh];
                    let mut max_abs = 0u64;
                    for y in 0..bh {
                        for x in 0..bw {
                            let v = coeffs[(by0 + y) * sb_w + (bx0 + x)];
                            blk[y * bw + x] = v;
                            max_abs = max_abs.max(v.unsigned_abs());
                        }
                    }
                    let idx = cy * cb_cols + cx;
                    if max_abs == 0 {
                        segs.push(Vec::new());
                        non_empty[idx] = false;
                        zbp_vec[idx] = mb;
                    } else {
                        // In ITU-T T.814 §8.1, the packet-header zero-bitplanes field for a
                        // single-pass HT cleanup code-block signals `M_b - 1 - p`, where `p = 0`
                        // for lossless coding.
                        zbp_vec[idx] = mb.saturating_sub(1);
                        segs.push(encode_ht_cleanup(bw, bh, &blk)?);
                        non_empty[idx] = true;
                    }
                }
            }
            enc_sbs.push(EncSb {
                cb_cols,
                cb_rows,
                zbp: zbp_vec,
                segs,
                non_empty,
            });
        }
        comp_sbs.push(enc_sbs);
    }

    // Build tile packet data in RPCL progression order (r = 0..=nl, c = 0..csiz).
    let mut tile_body = Vec::new();
    for res in 0..=nl {
        for csb in &comp_sbs {
            let sb_range = if res == 0 {
                0..1
            } else {
                let base = 1 + (res - 1) * 3;
                base..(base + 3)
            };
            let any_non_empty = sb_range
                .clone()
                .any(|sb_i| csb[sb_i].non_empty.iter().any(|&b| b));
            let mut ph = PacketBitWriter::new();
            ph.write_bit(any_non_empty);
            let mut seg_refs: Vec<&[u8]> = Vec::new();
            if any_non_empty {
                for sb_i in sb_range {
                    let sb = &csb[sb_i];
                    if sb.cb_cols == 0 || sb.cb_rows == 0 {
                        continue;
                    }
                    let mut inc_tree = TagTree::new(sb.cb_cols, sb.cb_rows);
                    let inc_vals: Vec<u32> = sb
                        .non_empty
                        .iter()
                        .map(|&ne| if ne { 0 } else { 1 })
                        .collect();
                    inc_tree.set_values(&inc_vals);

                    let mut zbp_tree = TagTree::new(sb.cb_cols, sb.cb_rows);
                    zbp_tree.set_values(&sb.zbp);

                    for cb_idx in 0..sb.segs.len() {
                        let cx = cb_idx % sb.cb_cols;
                        let cy = cb_idx / sb.cb_cols;
                        inc_tree.encode_value(&mut ph, cx, cy, 0);
                        if !sb.non_empty[cb_idx] {
                            continue;
                        }
                        zbp_tree.encode_value(&mut ph, cx, cy, u32::MAX - 1);
                        // Coding passes = 1 -> single '0' bit.
                        ph.write_bit(false);
                        let seg_len = sb.segs[cb_idx].len() as u32;
                        let needed_bits = (32 - seg_len.leading_zeros()).max(1);
                        let lblock = needed_bits.max(3);
                        for _ in 3..lblock {
                            ph.write_bit(true);
                        }
                        ph.write_bit(false);
                        ph.write_bits(seg_len, lblock as usize);
                        seg_refs.push(&sb.segs[cb_idx]);
                    }
                }
            }
            tile_body.extend_from_slice(&ph.finish());
            for seg in seg_refs {
                tile_body.extend_from_slice(seg);
            }
        }
    }

    // Serialize J2K main header + SOT + SOD + tile_body + EOC.
    let mut out = Vec::with_capacity(256 + tile_body.len());
    // SOC
    out.extend_from_slice(&[0xFF, 0x4F]);
    // SIZ
    let lsiz = (38 + csiz * 3) as u16;
    out.extend_from_slice(&[0xFF, 0x51]);
    out.extend_from_slice(&lsiz.to_be_bytes());
    let rsiz: u16 = if comp_nlt3.iter().any(|&b| b) {
        0xC200 // Part 15 + Part 2 (NLT)
    } else {
        0x4000 // Part 15
    };
    out.extend_from_slice(&rsiz.to_be_bytes());
    out.extend_from_slice(&(width as u32).to_be_bytes());
    out.extend_from_slice(&(height as u32).to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
    out.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
    out.extend_from_slice(&(width as u32).to_be_bytes()); // XTsiz
    out.extend_from_slice(&(height as u32).to_be_bytes()); // YTsiz
    out.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
    out.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
    out.extend_from_slice(&(csiz as u16).to_be_bytes());
    for c in 0..csiz {
        let ssiz = (comp_depths[c] - 1) | if comp_signed[c] { 0x80 } else { 0x00 };
        out.push(ssiz);
        out.push(comp_xs[c]);
        out.push(comp_ys[c]);
    }

    // CAP (Pcap bit 14 = Part 15 HTJ2K)
    out.extend_from_slice(&[0xFF, 0x50, 0x00, 0x08]);
    out.extend_from_slice(&0x0002_0000u32.to_be_bytes());
    let magb_code: u16 = if max_depth <= 16 { 0x000F } else { 0x0015 };
    out.extend_from_slice(&magb_code.to_be_bytes());

    // COD
    out.extend_from_slice(&[0xFF, 0x52, 0x00, 0x0C]);
    out.push(0x00); // Scod
    out.push(0x02); // RPCL
    out.extend_from_slice(&1u16.to_be_bytes()); // 1 layer
    out.push(u8::from(use_rct)); // MCT
    out.push(nl as u8);
    out.push(cb_w_exp);
    out.push(cb_h_exp);
    out.push(0x40); // HT codeblock style
    out.push(0x01); // 5/3 reversible wavelet

    // QCD (default for component 0 / max_depth)
    let write_qcd_exponents = |buf: &mut Vec<u8>, depth: u8, extra_bit: u8| {
        buf.push(guard_bits << 5); // Sqcd: qstyle=0 (reversible)
        buf.push((depth + extra_bit) << 3); // LL
        for _ in 0..nl {
            buf.push((depth + 1 + extra_bit) << 3); // HL
            buf.push((depth + 1 + extra_bit) << 3); // LH
            buf.push((depth + 2 + extra_bit) << 3); // HH
        }
    };
    let lqcd = (3 + 1 + 3 * nl) as u16;
    out.extend_from_slice(&[0xFF, 0x5C]);
    out.extend_from_slice(&lqcd.to_be_bytes());
    let c0_extra = if use_rct { 2 } else { 0 };
    write_qcd_exponents(&mut out, comp_depths[0], c0_extra);

    // Emit QCC for any component whose bit depth or RCT gain differs from component 0.
    for c in 1..csiz {
        let extra = if use_rct && c < 3 { 2 } else { 0 };
        if comp_depths[c] != comp_depths[0] || extra != c0_extra {
            let lqcc = (3 + usize::from(csiz >= 257) + 1 + 1 + 3 * nl) as u16;
            out.extend_from_slice(&[0xFF, 0x5D]);
            out.extend_from_slice(&lqcc.to_be_bytes());
            if csiz < 257 {
                out.push(c as u8);
            } else {
                out.extend_from_slice(&(c as u16).to_be_bytes());
            }
            write_qcd_exponents(&mut out, comp_depths[c], extra);
        }
    }

    // NLT markers for Half / Float components.
    for c in 0..csiz {
        if comp_nlt3[c] {
            out.extend_from_slice(&[0xFF, 0x76, 0x00, 0x06]);
            out.extend_from_slice(&(c as u16).to_be_bytes());
            let bdnlt = (comp_depths[c] - 1) | 0x80;
            out.push(bdnlt);
            out.push(0x03); // Type 3
        }
    }

    // SOT + SOD + tile_body + EOC
    let psot = (12 + 2 + tile_body.len()) as u32;
    out.extend_from_slice(&[0xFF, 0x90, 0x00, 0x0A]);
    out.extend_from_slice(&0u16.to_be_bytes()); // Isot = 0
    out.extend_from_slice(&psot.to_be_bytes());
    out.push(0x00); // TPsot
    out.push(0x01); // TNsot
    out.extend_from_slice(&[0xFF, 0x93]); // SOD
    out.extend_from_slice(&tile_body);
    out.extend_from_slice(&[0xFF, 0xD9]); // EOC

    Ok(out)
}

// ============================================================================
// Reversible 5/3 DWT (ITU-T T.800 Annex F.3.8)
// ============================================================================

fn idwt_53_1d(low: &[i64], high: &[i64], x0: usize, out: &mut [i64]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        if (x0 & 1) == 0 {
            out[0] = low[0];
        } else {
            out[0] = high[0] >> 1;
        }
        return;
    }
    let odd_start = (x0 & 1) != 0;
    let n_low = low.len();
    let n_high = high.len();

    // Even indices (relative to global coordinate) receive L, odd receive H.
    let mut even = vec![0i64; n_low];
    for i in 0..n_low {
        let hm1 = if odd_start {
            high[i]
        } else if i > 0 {
            high[i - 1]
        } else {
            high[0]
        };
        let h0 = if odd_start {
            if i + 1 < n_high {
                high[i + 1]
            } else {
                high[n_high - 1]
            }
        } else if i < n_high {
            high[i]
        } else {
            high[n_high - 1]
        };
        even[i] = low[i] - ((hm1 + h0 + 2) >> 2);
    }

    for i in 0..n_high {
        let e0 = if odd_start {
            if i > 0 { even[i - 1] } else { even[0] }
        } else {
            even[i]
        };
        let e1 = if odd_start {
            if i < n_low { even[i] } else { even[n_low - 1] }
        } else if i + 1 < n_low {
            even[i + 1]
        } else {
            even[n_low - 1]
        };
        let odd_val = high[i] + ((e0 + e1) >> 1);
        let dst = if odd_start { 2 * i } else { 2 * i + 1 };
        out[dst] = odd_val;
    }
    for (i, &ev) in even.iter().enumerate() {
        let dst = if odd_start { 2 * i + 1 } else { 2 * i };
        out[dst] = ev;
    }
}

#[allow(clippy::too_many_arguments)]
fn idwt_53_2d(
    rx0: usize,
    ry0: usize,
    rx1: usize,
    ry1: usize,
    ll: &[i64],
    ll_g: SubbandGeom,
    hl: &[i64],
    hl_g: SubbandGeom,
    lh: &[i64],
    lh_g: SubbandGeom,
    hh: &[i64],
    _hh_g: SubbandGeom,
) -> Vec<i64> {
    let w = rx1 - rx0;
    let h = ry1 - ry0;
    let lw = ll_g.width();
    let lh_h = ll_g.height();
    let hw = hl_g.width();
    let hh_h = lh_g.height();

    // Horizontal IDWT on low-pass rows (LL + HL -> top_rows) and high-pass rows (LH + HH -> bot_rows).
    let mut low_rows = vec![0i64; lh_h * w];
    for y in 0..lh_h {
        let l_slice = &ll[y * lw..(y + 1) * lw];
        let h_slice = &hl[y * hw..(y + 1) * hw];
        idwt_53_1d(l_slice, h_slice, rx0, &mut low_rows[y * w..(y + 1) * w]);
    }
    let mut high_rows = vec![0i64; hh_h * w];
    for y in 0..hh_h {
        let l_slice = &lh[y * lw..(y + 1) * lw];
        let h_slice = &hh[y * hw..(y + 1) * hw];
        idwt_53_1d(l_slice, h_slice, rx0, &mut high_rows[y * w..(y + 1) * w]);
    }

    // Vertical IDWT per column.
    let mut out = vec![0i64; w * h];
    let mut col_l = vec![0i64; lh_h];
    let mut col_h = vec![0i64; hh_h];
    let mut col_out = vec![0i64; h];
    for x in 0..w {
        for y in 0..lh_h {
            col_l[y] = low_rows[y * w + x];
        }
        for y in 0..hh_h {
            col_h[y] = high_rows[y * w + x];
        }
        idwt_53_1d(&col_l, &col_h, ry0, &mut col_out);
        for y in 0..h {
            out[y * w + x] = col_out[y];
        }
    }
    out
}

fn fdwt_53_1d(src: &[i64], low: &mut [i64], high: &mut [i64]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        low[0] = src[0];
        return;
    }
    let n_low = low.len();
    let n_high = high.len();
    for i in 0..n_high {
        let e0 = src[2 * i];
        let e1 = if 2 * i + 2 < n { src[2 * i + 2] } else { e0 };
        high[i] = src[2 * i + 1] - ((e0 + e1) >> 1);
    }
    for i in 0..n_low {
        let hm1 = if i > 0 { high[i - 1] } else { high[0] };
        let h0 = if i < n_high {
            high[i]
        } else {
            high[n_high - 1]
        };
        low[i] = src[2 * i] + ((hm1 + h0 + 2) >> 2);
    }
}

#[allow(clippy::type_complexity)]
fn fdwt_53_2d(
    w: usize,
    h: usize,
    src: &[i64],
) -> (Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, usize, usize) {
    let lw = w.div_ceil(2);
    let hw = w / 2;
    let lh_h = h.div_ceil(2);
    let hh_h = h / 2;

    // Vertical FDWT first (ITU-T T.800 Annex F.3.2 2D_SD: VER_SD then HOR_SD).
    let mut vert_l = vec![0i64; lh_h * w];
    let mut vert_h = vec![0i64; hh_h * w];
    let mut col_in = vec![0i64; h];
    let mut col_l = vec![0i64; lh_h];
    let mut col_h = vec![0i64; hh_h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = src[y * w + x];
        }
        fdwt_53_1d(&col_in, &mut col_l, &mut col_h);
        for y in 0..lh_h {
            vert_l[y * w + x] = col_l[y];
        }
        for y in 0..hh_h {
            vert_h[y * w + x] = col_h[y];
        }
    }

    // Horizontal FDWT on vert_l -> LL, HL; on vert_h -> LH, HH.
    let mut ll = vec![0i64; lh_h * lw];
    let mut hl = vec![0i64; lh_h * hw];
    let mut lh = vec![0i64; hh_h * lw];
    let mut hh = vec![0i64; hh_h * hw];
    for y in 0..lh_h {
        fdwt_53_1d(
            &vert_l[y * w..(y + 1) * w],
            &mut ll[y * lw..(y + 1) * lw],
            &mut hl[y * hw..(y + 1) * hw],
        );
    }
    for y in 0..hh_h {
        fdwt_53_1d(
            &vert_h[y * w..(y + 1) * w],
            &mut lh[y * lw..(y + 1) * lw],
            &mut hh[y * hw..(y + 1) * hw],
        );
    }
    (ll, hl, lh, hh, lw, lh_h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exr::{
        ExrChannelData, ExrChannelPlane, ExrCompression, ExrDecoder, ExrEncoder, ExrImage, ExrPart,
        f32_to_f16,
    };

    #[test]
    fn htj2k_roundtrip_half_float_uint_and_odd_dims() {
        for &(w, h, codec) in &[
            (16u32, 16u32, ExrCompression::Htj2k32),
            (33u32, 19u32, ExrCompression::Htj2k32),
            (65u32, 37u32, ExrCompression::Htj2k256),
            (7u32, 5u32, ExrCompression::Htj2k256),
        ] {
            let n = (w * h) as usize;
            let mut r = Vec::with_capacity(n);
            let mut g = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(n);
            let mut a = Vec::with_capacity(n);
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) as usize;
                    r.push(if i % 7 == 0 {
                        0x8000
                    } else {
                        f32_to_f16((x as f32) * 0.1 - 1.5)
                    });
                    g.push(f32_to_f16((y as f32) * 0.2 - 0.5));
                    b.push(if i % 11 == 0 {
                        0xffff
                    } else {
                        f32_to_f16(((x ^ y) as f32) * 0.05)
                    });
                    a.push(f32_to_f16(1.0));
                }
            }
            let planes = vec![
                ExrChannelPlane {
                    desc: ExrChannelDesc::new("A", ExrSampleType::Half),
                    width: w,
                    height: h,
                    data: ExrChannelData::Half(a.clone()),
                },
                ExrChannelPlane {
                    desc: ExrChannelDesc::new("B", ExrSampleType::Half),
                    width: w,
                    height: h,
                    data: ExrChannelData::Half(b.clone()),
                },
                ExrChannelPlane {
                    desc: ExrChannelDesc::new("G", ExrSampleType::Half),
                    width: w,
                    height: h,
                    data: ExrChannelData::Half(g.clone()),
                },
                ExrChannelPlane {
                    desc: ExrChannelDesc::new("R", ExrSampleType::Half),
                    width: w,
                    height: h,
                    data: ExrChannelData::Half(r.clone()),
                },
            ];
            let part = ExrPart::from_planar_channels(w, h, codec, planes).unwrap();
            let encoded = ExrEncoder::default()
                .encode(&ExrImage::from_single_part(part))
                .unwrap();
            let decoded = ExrDecoder::default().decode(&encoded).unwrap();
            assert_eq!(decoded.parts[0].channels[0].data, ExrChannelData::Half(a));
            assert_eq!(decoded.parts[0].channels[1].data, ExrChannelData::Half(b));
            assert_eq!(decoded.parts[0].channels[2].data, ExrChannelData::Half(g));
            assert_eq!(decoded.parts[0].channels[3].data, ExrChannelData::Half(r));
        }

        // Float & Uint roundtrip
        let (w, h) = (32u32, 32u32);
        let fdata: Vec<f32> = (0..(w * h))
            .map(|i| {
                if i % 5 == 0 {
                    -0.0
                } else {
                    (i as f32 - 400.0) * 0.125
                }
            })
            .collect();
        let udata: Vec<u32> = (0..(w * h)).map(|i| i.wrapping_mul(2654435761)).collect();
        let planes = vec![
            ExrChannelPlane {
                desc: ExrChannelDesc::new("F", ExrSampleType::Float),
                width: w,
                height: h,
                data: ExrChannelData::Float(fdata.clone()),
            },
            ExrChannelPlane {
                desc: ExrChannelDesc::new("U", ExrSampleType::Uint),
                width: w,
                height: h,
                data: ExrChannelData::Uint(udata.clone()),
            },
        ];
        let part = ExrPart::from_planar_channels(w, h, ExrCompression::Htj2k32, planes).unwrap();
        let encoded = ExrEncoder::default()
            .encode(&ExrImage::from_single_part(part))
            .unwrap();
        let decoded = ExrDecoder::default().decode(&encoded).unwrap();
        let ExrChannelData::Float(ref df) = decoded.parts[0].channels[0].data else {
            panic!()
        };
        for (i, (&a, &b)) in fdata.iter().zip(df).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "float bit mismatch at {i}");
        }
        assert_eq!(
            decoded.parts[0].channels[1].data,
            ExrChannelData::Uint(udata)
        );
    }

    #[test]
    fn htj2k_malformed_headers_and_bitstreams_rejected() {
        let chs = vec![
            ExrChannelDesc::new("B", ExrSampleType::Half),
            ExrChannelDesc::new("G", ExrSampleType::Half),
            ExrChannelDesc::new("R", ExrSampleType::Half),
        ];
        // Oversized PLEN (GHSA-3j9c-j7c9-x293)
        let bad_plen = [
            b'H', b'T', 0xFF, 0xFF, 0xFF, 0xF0, 0x00, 0x03, 0, 0, 0, 1, 0, 2,
        ];
        assert!(htj2k_decompress_chunk(&bad_plen, 12, &chs, 2, 0, 1).is_err());

        // Duplicate channel map (GHSA-8ggg-fhxp-95p9)
        let dup_map = [b'H', b'T', 0, 0, 0, 8, 0, 3, 0, 0, 0, 0, 0, 1, 0xFF, 0x4F];
        assert!(htj2k_decompress_chunk(&dup_map, 12, &chs, 2, 0, 1).is_err());

        // Out-of-range channel map index
        let oob_map = [b'H', b'T', 0, 0, 0, 8, 0, 3, 0, 0, 0, 1, 0, 5, 0xFF, 0x4F];
        assert!(htj2k_decompress_chunk(&oob_map, 12, &chs, 2, 0, 1).is_err());

        // Truncated / random garbage must never panic
        for seed in 0u64..128 {
            let mut buf = vec![b'H', b'T', 0, 0, 0, 8, 0, 3, 0, 2, 0, 1, 0, 0];
            let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            for _ in 0..(seed % 64 + 2) {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                buf.push((s >> 56) as u8);
            }
            let _ = htj2k_decompress_chunk(&buf, 24, &chs, 2, 0, 2);
        }
    }
}
