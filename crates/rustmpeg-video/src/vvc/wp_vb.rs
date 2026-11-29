// SPDX-License-Identifier: Apache-2.0
//! ITU-T H.266 / VVC Explicit Weighted Prediction and Virtual Boundaries.
//!
//! Clean-room implementation of:
//! - Weighted prediction parameter syntax and semantics (`pred_weight_table()`,
//!   Rec. ITU-T H.266 (08/2020) clauses 7.3.8 and 7.4.9, Equations 143–144);
//! - Explicit weighted sample prediction process (clause 8.5.6.6.3, Equations
//!   973–985);
//! - Virtual boundaries syntax, semantics, and boundary-crossing queries
//!   (SPS clause 7.3.2.4 / 7.4.3.4 and Picture Header clause 7.3.2.7 / 7.4.3.7,
//!   Equations 77–81).

#![forbid(unsafe_code)]

use super::VvcError;
use super::bits::{BitReader, BitWriter};

/// Maximum valid value of `luma_log2_weight_denom` and `ChromaLog2WeightDenom`
/// (H.266 §7.4.9).
const MAX_LOG2_WEIGHT_DENOM: u8 = 7;

/// Maximum number of reference entries with signalled weights per list
/// (H.266 §7.4.9).
const MAX_WEIGHT_ENTRIES: usize = 15;

/// Maximum permitted value of `sumWeightL0Flags + sumWeightL1Flags`
/// (H.266 §7.4.9).
const MAX_SUM_WEIGHT_FLAGS: usize = 24;

/// Maximum number of vertical or horizontal virtual boundaries (H.266 §7.4.3.4 / §7.4.3.7).
const MAX_VIRTUAL_BOUNDARIES: usize = 3;

/// Map a `BitReader` error into `VvcError::Bitstream` with a clause prefix.
fn wp_bit<T>(prefix: &str, value: Result<T, &'static str>) -> Result<T, VvcError> {
    value.map_err(|err| VvcError::Bitstream(format!("{prefix}: {err}")))
}

/// Per-reference weighted prediction parameters for one reference list entry
/// (H.266 §7.3.8 / §7.4.9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefWeightEntry {
    /// `luma_weight_lX_flag[i]`: `true` when explicit luma weight/offset are signalled.
    pub luma_weight_flag: bool,
    /// Derived `LumaWeightLX[i] = (1 << luma_log2_weight_denom) + delta_luma_weight_lX[i]`.
    pub luma_weight: i32,
    /// `luma_offset_lX[i]` in `[-128, 127]` (8-bit normalized; scaled by `bitDepth - 8` in §8.5.6.6.3).
    pub luma_offset: i32,
    /// `chroma_weight_lX_flag[i]`: `true` when explicit chroma weights/offsets are signalled.
    pub chroma_weight_flag: bool,
    /// Derived `ChromaWeightLX[i][0..2]` for Cb (`0`) and Cr (`1`).
    pub chroma_weight: [i32; 2],
    /// Derived `ChromaOffsetLX[i][0..2]` in `[-128, 127]` (Eq. 143; scaled by `bitDepth - 8` in §8.5.6.6.3).
    pub chroma_offset: [i32; 2],
}

impl RefWeightEntry {
    /// Construct an identity (unweighted) entry for the given log2 weight denominators.
    pub fn identity(luma_log2_denom: u8, chroma_log2_denom: u8) -> Self {
        let lw = 1i32 << luma_log2_denom;
        let cw = 1i32 << chroma_log2_denom;
        Self {
            luma_weight_flag: false,
            luma_weight: lw,
            luma_offset: 0,
            chroma_weight_flag: false,
            chroma_weight: [cw, cw],
            chroma_offset: [0, 0],
        }
    }
}

impl Default for RefWeightEntry {
    fn default() -> Self {
        Self::identity(0, 0)
    }
}

/// Parsed `pred_weight_table()` syntax structure (H.266 §7.3.8 / §7.4.9).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PredWeightTable {
    /// `luma_log2_weight_denom` in `0..=7`.
    pub luma_log2_weight_denom: u8,
    /// Derived `ChromaLog2WeightDenom` in `0..=7`.
    pub chroma_log2_weight_denom: u8,
    /// List 0 reference weight entries (`0..NumWeightsL0`).
    pub l0_weights: Vec<RefWeightEntry>,
    /// List 1 reference weight entries (`0..NumWeightsL1`).
    pub l1_weights: Vec<RefWeightEntry>,
}

/// Parse one reference list's flags and weight/offset parameters (L0 or L1).
fn parse_weight_list(
    br: &mut BitReader<'_>,
    list_name: &str,
    num_weights: usize,
    chroma_format_idc: u8,
    luma_log2_denom: u8,
    chroma_log2_denom: u8,
) -> Result<(Vec<RefWeightEntry>, usize), VvcError> {
    let mut luma_flags = Vec::with_capacity(num_weights);
    for _ in 0..num_weights {
        luma_flags.push(wp_bit(list_name, br.read_bit())?);
    }

    let mut chroma_flags = Vec::with_capacity(num_weights);
    if chroma_format_idc != 0 {
        for _ in 0..num_weights {
            chroma_flags.push(wp_bit(list_name, br.read_bit())?);
        }
    } else {
        chroma_flags.resize(num_weights, false);
    }

    let default_luma_weight = 1i32 << luma_log2_denom;
    let default_chroma_weight = 1i32 << chroma_log2_denom;
    let mut entries = Vec::with_capacity(num_weights);
    let mut sum_flags = 0usize;

    for i in 0..num_weights {
        let luma_weight_flag = luma_flags[i];
        let chroma_weight_flag = chroma_flags[i];
        sum_flags += usize::from(luma_weight_flag) + 2 * usize::from(chroma_weight_flag);

        let (luma_weight, luma_offset) = if luma_weight_flag {
            let delta_luma_weight = wp_bit(list_name, br.read_se())?;
            if !(-128..=127).contains(&delta_luma_weight) {
                return Err(VvcError::Bitstream(format!(
                    "{list_name}: delta_luma_weight ({delta_luma_weight}) out of range [-128, 127]"
                )));
            }
            let luma_offset = wp_bit(list_name, br.read_se())?;
            if !(-128..=127).contains(&luma_offset) {
                return Err(VvcError::Bitstream(format!(
                    "{list_name}: luma_offset ({luma_offset}) out of range [-128, 127]"
                )));
            }
            (default_luma_weight + delta_luma_weight, luma_offset)
        } else {
            (default_luma_weight, 0)
        };

        let mut chroma_weight = [default_chroma_weight; 2];
        let mut chroma_offset = [0i32; 2];
        if chroma_weight_flag {
            for j in 0..2 {
                let delta_chroma_weight = wp_bit(list_name, br.read_se())?;
                if !(-128..=127).contains(&delta_chroma_weight) {
                    return Err(VvcError::Bitstream(format!(
                        "{list_name}: delta_chroma_weight ({delta_chroma_weight}) out of range [-128, 127]"
                    )));
                }
                let delta_chroma_offset = wp_bit(list_name, br.read_se())?;
                if !(-512..=508).contains(&delta_chroma_offset) {
                    return Err(VvcError::Bitstream(format!(
                        "{list_name}: delta_chroma_offset ({delta_chroma_offset}) out of range [-512, 508]"
                    )));
                }
                let cw = default_chroma_weight + delta_chroma_weight;
                // H.266 (08/2020) §7.4.9 Eq. (143):
                // ChromaOffsetLX[i][j] = Clip3(-128, 127,
                //     128 + delta_chroma_offset_lX[i][j] - ((128 * ChromaWeightLX[i][j]) >> ChromaLog2WeightDenom))
                let pred = (128 * cw) >> chroma_log2_denom;
                let co = (128 + delta_chroma_offset - pred).clamp(-128, 127);
                chroma_weight[j] = cw;
                chroma_offset[j] = co;
            }
        }

        entries.push(RefWeightEntry {
            luma_weight_flag,
            luma_weight,
            luma_offset,
            chroma_weight_flag,
            chroma_weight,
            chroma_offset,
        });
    }

    Ok((entries, sum_flags))
}

/// Write one reference list's flags and weight/offset parameters (L0 or L1).
fn write_weight_list(
    bw: &mut BitWriter,
    entries: &[RefWeightEntry],
    chroma_format_idc: u8,
    luma_log2_denom: u8,
    chroma_log2_denom: u8,
) {
    for entry in entries {
        bw.write_bit(entry.luma_weight_flag);
    }
    if chroma_format_idc != 0 {
        for entry in entries {
            bw.write_bit(entry.chroma_weight_flag);
        }
    }

    let default_luma_weight = 1i32 << luma_log2_denom;
    let default_chroma_weight = 1i32 << chroma_log2_denom;

    for entry in entries {
        if entry.luma_weight_flag {
            let delta_luma_weight = entry.luma_weight - default_luma_weight;
            debug_assert!((-128..=127).contains(&delta_luma_weight));
            debug_assert!((-128..=127).contains(&entry.luma_offset));
            bw.write_se(delta_luma_weight);
            bw.write_se(entry.luma_offset);
        }
        if chroma_format_idc != 0 && entry.chroma_weight_flag {
            for j in 0..2 {
                let delta_chroma_weight = entry.chroma_weight[j] - default_chroma_weight;
                debug_assert!((-128..=127).contains(&delta_chroma_weight));
                let pred = (128 * entry.chroma_weight[j]) >> chroma_log2_denom;
                let delta_chroma_offset = (entry.chroma_offset[j] - 128 + pred).clamp(-512, 508);
                bw.write_se(delta_chroma_weight);
                bw.write_se(delta_chroma_offset);
            }
        }
    }
}

/// Parse `pred_weight_table()` from the bitstream (H.266 §7.3.8 / §7.4.9).
///
/// - `chroma_format_idc`: `sps_chroma_format_idc` (`0` = monochrome 4:0:0, `1..=3` = colour).
/// - `num_ref_l0`: `num_ref_entries[0][RplsIdx[0]]` when `wp_info_in_ph` is `true`,
///   or `NumRefIdxActive[0]` when `wp_info_in_ph` is `false`.
/// - `num_ref_l1`: `num_ref_entries[1][RplsIdx[1]]` when `wp_info_in_ph` is `true`,
///   or `NumRefIdxActive[1]` when `wp_info_in_ph` is `false`.
/// - `weighted_bipred`: `pps_weighted_bipred_flag` (or `false` for P-slices in slice-header mode).
/// - `wp_info_in_ph`: `pps_wp_info_in_ph_flag`.
/// - `bit_depth`: luma/chroma sample bit depth (`8..=16`). Note that in H.266 (08/2020) §7.4.9,
///   signalled offsets remain 8-bit normalized in `[-128, 127]` and are shifted left by
///   `bit_depth - 8` during sample prediction (§8.5.6.6.3).
pub fn parse_pred_weight_table(
    br: &mut BitReader<'_>,
    chroma_format_idc: u8,
    num_ref_l0: usize,
    num_ref_l1: usize,
    weighted_bipred: bool,
    wp_info_in_ph: bool,
    bit_depth: u8,
) -> Result<PredWeightTable, VvcError> {
    if !(8..=16).contains(&bit_depth) {
        return Err(VvcError::Bitstream(format!(
            "pred_weight_table: bit_depth ({bit_depth}) out of range [8, 16]"
        )));
    }

    let luma_denom_u32 = wp_bit("pred_weight_table", br.read_ue())?;
    if luma_denom_u32 > u32::from(MAX_LOG2_WEIGHT_DENOM) {
        return Err(VvcError::Bitstream(format!(
            "pred_weight_table: luma_log2_weight_denom ({luma_denom_u32}) exceeds 7"
        )));
    }
    let luma_log2_weight_denom = luma_denom_u32 as u8;

    let chroma_log2_weight_denom = if chroma_format_idc != 0 {
        let delta = wp_bit("pred_weight_table", br.read_se())?;
        let derived = i32::from(luma_log2_weight_denom) + delta;
        if !(0..=i32::from(MAX_LOG2_WEIGHT_DENOM)).contains(&derived) {
            return Err(VvcError::Bitstream(format!(
                "pred_weight_table: ChromaLog2WeightDenom ({derived}) out of range [0, 7]"
            )));
        }
        derived as u8
    } else {
        luma_log2_weight_denom
    };

    let num_weights_l0 = if wp_info_in_ph {
        let n = wp_bit("pred_weight_table", br.read_ue())? as usize;
        let limit = MAX_WEIGHT_ENTRIES.min(num_ref_l0);
        if n > limit {
            return Err(VvcError::Bitstream(format!(
                "pred_weight_table: num_l0_weights ({n}) exceeds limit ({limit})"
            )));
        }
        n
    } else {
        if num_ref_l0 > MAX_WEIGHT_ENTRIES {
            return Err(VvcError::Bitstream(format!(
                "pred_weight_table: num_ref_l0 ({num_ref_l0}) exceeds {MAX_WEIGHT_ENTRIES}"
            )));
        }
        num_ref_l0
    };

    let (l0_weights, sum_l0) = parse_weight_list(
        br,
        "pred_weight_table(L0)",
        num_weights_l0,
        chroma_format_idc,
        luma_log2_weight_denom,
        chroma_log2_weight_denom,
    )?;

    // H.266 §7.4.9 Eq. (144) derivation of NumWeightsL1.
    let num_weights_l1 = if !weighted_bipred || (wp_info_in_ph && num_ref_l1 == 0) {
        0
    } else if wp_info_in_ph {
        let n = wp_bit("pred_weight_table", br.read_ue())? as usize;
        let limit = MAX_WEIGHT_ENTRIES.min(num_ref_l1);
        if n > limit {
            return Err(VvcError::Bitstream(format!(
                "pred_weight_table: num_l1_weights ({n}) exceeds limit ({limit})"
            )));
        }
        n
    } else {
        if num_ref_l1 > MAX_WEIGHT_ENTRIES {
            return Err(VvcError::Bitstream(format!(
                "pred_weight_table: num_ref_l1 ({num_ref_l1}) exceeds {MAX_WEIGHT_ENTRIES}"
            )));
        }
        num_ref_l1
    };

    let (l1_weights, sum_l1) = if num_weights_l1 > 0 {
        parse_weight_list(
            br,
            "pred_weight_table(L1)",
            num_weights_l1,
            chroma_format_idc,
            luma_log2_weight_denom,
            chroma_log2_weight_denom,
        )?
    } else {
        (Vec::new(), 0)
    };

    if sum_l0 + sum_l1 > MAX_SUM_WEIGHT_FLAGS {
        return Err(VvcError::Bitstream(format!(
            "pred_weight_table: sumWeightFlags ({}) exceeds {MAX_SUM_WEIGHT_FLAGS}",
            sum_l0 + sum_l1
        )));
    }

    Ok(PredWeightTable {
        luma_log2_weight_denom,
        chroma_log2_weight_denom,
        l0_weights,
        l1_weights,
    })
}

/// Serialize `pred_weight_table()` to the bitstream (H.266 §7.3.8 / §7.4.9).
///
/// When `wp_info_in_ph` is `true`, `weighted_bipred` should be `true` iff
/// `pps_weighted_bipred_flag && num_ref_entries[1][RplsIdx[1]] > 0`.
pub fn write_pred_weight_table(
    bw: &mut BitWriter,
    table: &PredWeightTable,
    chroma_format_idc: u8,
    weighted_bipred: bool,
    wp_info_in_ph: bool,
    bit_depth: u8,
) {
    debug_assert!((8..=16).contains(&bit_depth));
    debug_assert!(table.luma_log2_weight_denom <= MAX_LOG2_WEIGHT_DENOM);
    debug_assert!(table.chroma_log2_weight_denom <= MAX_LOG2_WEIGHT_DENOM);

    bw.write_ue(u32::from(table.luma_log2_weight_denom));
    if chroma_format_idc != 0 {
        let delta =
            i32::from(table.chroma_log2_weight_denom) - i32::from(table.luma_log2_weight_denom);
        bw.write_se(delta);
    }

    if wp_info_in_ph {
        bw.write_ue(table.l0_weights.len() as u32);
    }
    write_weight_list(
        bw,
        &table.l0_weights,
        chroma_format_idc,
        table.luma_log2_weight_denom,
        table.chroma_log2_weight_denom,
    );

    if weighted_bipred {
        if wp_info_in_ph {
            bw.write_ue(table.l1_weights.len() as u32);
        }
        write_weight_list(
            bw,
            &table.l1_weights,
            chroma_format_idc,
            table.luma_log2_weight_denom,
            table.chroma_log2_weight_denom,
        );
    }
}

/// Explicit weighted sample prediction for uni-prediction (H.266 §8.5.6.6.3,
/// Equations 973–984).
///
/// `pred` holds internal-precision motion-compensated samples (`predSamplesLX`).
/// `weight` is the derived `LumaWeightLX` or `ChromaWeightLX`.
/// `offset` is the 8-bit normalized `luma_offset_lX` or `ChromaOffsetLX` in `[-128, 127]`,
/// which is shifted left by `bit_depth - 8` per Equations 975, 977, 980, and 982.
pub fn apply_weighted_pred_uni(
    pred: &[i32],
    weight: i32,
    offset: i32,
    log2_denom: u8,
    bit_depth: u8,
) -> Vec<u16> {
    let shift1 = 14u32.saturating_sub(u32::from(bit_depth)).max(2);
    let log2_wd = u32::from(log2_denom) + shift1;
    let round = 1i64 << (log2_wd - 1);
    let o = i64::from(offset) << bit_depth.saturating_sub(8);
    let max_val = (1i64 << bit_depth) - 1;
    let w = i64::from(weight);

    pred.iter()
        .map(|&s| {
            let val = ((i64::from(s) * w + round) >> log2_wd) + o;
            val.clamp(0, max_val) as u16
        })
        .collect()
}

/// Explicit weighted sample prediction for bi-prediction (H.266 §8.5.6.6.3,
/// Equations 973–982 and 985).
///
/// `pred0` and `pred1` hold internal-precision motion-compensated samples for L0 and L1.
/// `w0`, `w1` are the derived weights and `o0`, `o1` are the 8-bit normalized offsets
/// in `[-128, 127]`, scaled left by `bit_depth - 8` before applying Equation 985.
pub fn apply_weighted_pred_bi(
    pred0: &[i32],
    pred1: &[i32],
    w0: i32,
    o0: i32,
    w1: i32,
    o1: i32,
    log2_denom: u8,
    bit_depth: u8,
) -> Vec<u16> {
    debug_assert_eq!(pred0.len(), pred1.len());
    let shift1 = 14u32.saturating_sub(u32::from(bit_depth)).max(2);
    let log2_wd = u32::from(log2_denom) + shift1;
    let bd_shift = bit_depth.saturating_sub(8);
    let off0 = i64::from(o0) << bd_shift;
    let off1 = i64::from(o1) << bd_shift;
    let offset_term = (off0 + off1 + 1) << log2_wd;
    let shift_bi = log2_wd + 1;
    let max_val = (1i64 << bit_depth) - 1;
    let w0_64 = i64::from(w0);
    let w1_64 = i64::from(w1);

    pred0
        .iter()
        .zip(pred1.iter())
        .map(|(&s0, &s1)| {
            let val = (i64::from(s0) * w0_64 + i64::from(s1) * w1_64 + offset_term) >> shift_bi;
            val.clamp(0, max_val) as u16
        })
        .collect()
}

/// Virtual boundaries positions in luma samples (H.266 §7.3.2.4 / §7.3.2.7 / §7.4.3.7).
///
/// In-loop filtering operations (deblocking, SAO, ALF) are disabled across every
/// vertical boundary `x = ver_pos[i]` and horizontal boundary `y = hor_pos[i]`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VirtualBoundaries {
    /// Vertical virtual boundary positions in luma samples (`(pos_x_minus1 + 1) * 8`, Eq. 79).
    pub ver_pos: Vec<usize>,
    /// Horizontal virtual boundary positions in luma samples (`(pos_y_minus1 + 1) * 8`, Eq. 81).
    pub hor_pos: Vec<usize>,
}

impl VirtualBoundaries {
    /// Return `true` if `x` is a vertical virtual boundary coordinate.
    pub fn is_ver_boundary(&self, x: usize) -> bool {
        self.ver_pos.contains(&x)
    }

    /// Return `true` if `y` is a horizontal virtual boundary coordinate.
    pub fn is_hor_boundary(&self, y: usize) -> bool {
        self.hor_pos.contains(&y)
    }

    /// Return `true` if the segment between luma positions `(x0, y0)` and `(x1, y1)`
    /// crosses any vertical or horizontal virtual boundary.
    ///
    /// A vertical boundary at `bx` separates column `bx - 1` from column `bx`, so
    /// `(x0, y0)` and `(x1, y1)` lie on opposite sides iff `min(x0, x1) < bx <= max(x0, x1)`.
    /// The symmetric rule holds for horizontal boundaries `by`.
    pub fn crosses_boundary(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> bool {
        let (x_min, x_max) = if x0 <= x1 { (x0, x1) } else { (x1, x0) };
        if self.ver_pos.iter().any(|&bx| x_min < bx && bx <= x_max) {
            return true;
        }
        let (y_min, y_max) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
        self.hor_pos.iter().any(|&by| y_min < by && by <= y_max)
    }
}

/// Parse virtual boundary positions after `*_virtual_boundaries_present_flag == 1`
/// (H.266 §7.3.2.4 / §7.3.2.7, Equations 79 and 81).
///
/// Validates count bounds (`0..=3`, or `0` when the corresponding picture dimension is `<= 8`),
/// per-position bounds (`0..=Ceil(dim / 8) - 2`), and the conformance requirement that
/// `num_ver + num_hor > 0`.
pub fn parse_virtual_boundaries(
    br: &mut BitReader<'_>,
    pic_width: u32,
    pic_height: u32,
) -> Result<VirtualBoundaries, VvcError> {
    let max_ver = if pic_width <= 8 {
        0
    } else {
        MAX_VIRTUAL_BOUNDARIES
    };
    let num_ver = wp_bit("virtual_boundaries", br.read_ue())? as usize;
    if num_ver > max_ver {
        return Err(VvcError::Bitstream(format!(
            "virtual_boundaries: num_ver_virtual_boundaries ({num_ver}) exceeds {max_ver}"
        )));
    }

    let max_pos_x_minus1 = pic_width.div_ceil(8).saturating_sub(2);
    let mut ver_pos = Vec::with_capacity(num_ver);
    for _ in 0..num_ver {
        let pos_minus1 = wp_bit("virtual_boundaries", br.read_ue())?;
        if pos_minus1 > max_pos_x_minus1 {
            return Err(VvcError::Bitstream(format!(
                "virtual_boundaries: virtual_boundary_pos_x_minus1 ({pos_minus1}) exceeds {max_pos_x_minus1}"
            )));
        }
        // H.266 Eq. (79): VirtualBoundaryPosX[i] = (pos_x_minus1 + 1) * 8
        ver_pos.push((pos_minus1 as usize + 1) * 8);
    }

    let max_hor = if pic_height <= 8 {
        0
    } else {
        MAX_VIRTUAL_BOUNDARIES
    };
    let num_hor = wp_bit("virtual_boundaries", br.read_ue())? as usize;
    if num_hor > max_hor {
        return Err(VvcError::Bitstream(format!(
            "virtual_boundaries: num_hor_virtual_boundaries ({num_hor}) exceeds {max_hor}"
        )));
    }

    let max_pos_y_minus1 = pic_height.div_ceil(8).saturating_sub(2);
    let mut hor_pos = Vec::with_capacity(num_hor);
    for _ in 0..num_hor {
        let pos_minus1 = wp_bit("virtual_boundaries", br.read_ue())?;
        if pos_minus1 > max_pos_y_minus1 {
            return Err(VvcError::Bitstream(format!(
                "virtual_boundaries: virtual_boundary_pos_y_minus1 ({pos_minus1}) exceeds {max_pos_y_minus1}"
            )));
        }
        // H.266 Eq. (81): VirtualBoundaryPosY[i] = (pos_y_minus1 + 1) * 8
        hor_pos.push((pos_minus1 as usize + 1) * 8);
    }

    if num_ver + num_hor == 0 {
        return Err(VvcError::Bitstream(
            "virtual_boundaries: sum of vertical and horizontal virtual boundaries must be > 0"
                .to_string(),
        ));
    }

    Ok(VirtualBoundaries { ver_pos, hor_pos })
}

/// Serialize virtual boundary positions (the body following `*_virtual_boundaries_present_flag == 1`)
/// per H.266 §7.3.2.4 / §7.3.2.7.
pub fn write_virtual_boundaries(bw: &mut BitWriter, vb: &VirtualBoundaries) {
    debug_assert!(vb.ver_pos.len() <= MAX_VIRTUAL_BOUNDARIES);
    debug_assert!(vb.hor_pos.len() <= MAX_VIRTUAL_BOUNDARIES);
    debug_assert!(!vb.ver_pos.is_empty() || !vb.hor_pos.is_empty());

    bw.write_ue(vb.ver_pos.len() as u32);
    for &pos in &vb.ver_pos {
        debug_assert!(pos >= 8 && pos.is_multiple_of(8));
        bw.write_ue(((pos / 8) - 1) as u32);
    }

    bw.write_ue(vb.hor_pos.len() as u32);
    for &pos in &vb.hor_pos {
        debug_assert!(pos >= 8 && pos.is_multiple_of(8));
        bw.write_ue(((pos / 8) - 1) as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip_wp(
        table: &PredWeightTable,
        chroma_format_idc: u8,
        num_ref_l0: usize,
        num_ref_l1: usize,
        weighted_bipred: bool,
        wp_info_in_ph: bool,
        bit_depth: u8,
    ) -> PredWeightTable {
        let mut bw = BitWriter::with_capacity(64);
        write_pred_weight_table(
            &mut bw,
            table,
            chroma_format_idc,
            weighted_bipred,
            wp_info_in_ph,
            bit_depth,
        );
        bw.align_zero();
        let bytes = bw.into_bytes();
        let mut br = BitReader::new(&bytes);
        parse_pred_weight_table(
            &mut br,
            chroma_format_idc,
            num_ref_l0,
            num_ref_l1,
            weighted_bipred,
            wp_info_in_ph,
            bit_depth,
        )
        .expect("pred_weight_table round-trip parse must succeed")
    }

    #[test]
    fn p_slice_pred_weight_table_roundtrip_420_8bit_and_10bit() {
        let table = PredWeightTable {
            luma_log2_weight_denom: 5,
            chroma_log2_weight_denom: 4,
            l0_weights: vec![
                RefWeightEntry {
                    luma_weight_flag: true,
                    luma_weight: 36, // (1 << 5) + 4
                    luma_offset: -12,
                    chroma_weight_flag: true,
                    chroma_weight: [18, 14], // (1 << 4) + {2, -2}
                    chroma_offset: [5, -9],
                },
                RefWeightEntry::identity(5, 4),
            ],
            l1_weights: Vec::new(),
        };

        for bit_depth in [8u8, 10u8] {
            let parsed = roundtrip_wp(&table, 1, 2, 0, false, false, bit_depth);
            assert_eq!(parsed, table, "bit_depth={bit_depth}");
        }
    }

    #[test]
    fn p_slice_pred_weight_table_roundtrip_400_monochrome() {
        let table = PredWeightTable {
            luma_log2_weight_denom: 3,
            chroma_log2_weight_denom: 3, // inferred equal to luma when chroma_format_idc == 0
            l0_weights: vec![
                RefWeightEntry {
                    luma_weight_flag: true,
                    luma_weight: 10,
                    luma_offset: 7,
                    chroma_weight_flag: false,
                    chroma_weight: [8, 8],
                    chroma_offset: [0, 0],
                },
                RefWeightEntry::identity(3, 3),
            ],
            l1_weights: Vec::new(),
        };

        for bit_depth in [8u8, 10u8] {
            let parsed = roundtrip_wp(&table, 0, 2, 0, false, false, bit_depth);
            assert_eq!(parsed, table, "4:0:0 bit_depth={bit_depth}");
        }
    }

    #[test]
    fn b_slice_pred_weight_table_roundtrip_ph_and_sh() {
        let table = PredWeightTable {
            luma_log2_weight_denom: 6,
            chroma_log2_weight_denom: 5,
            l0_weights: vec![
                RefWeightEntry {
                    luma_weight_flag: true,
                    luma_weight: 70, // 64 + 6
                    luma_offset: 15,
                    chroma_weight_flag: true,
                    chroma_weight: [30, 35], // 32 - 2, 32 + 3
                    chroma_offset: [-4, 11],
                },
                RefWeightEntry::identity(6, 5),
            ],
            l1_weights: vec![RefWeightEntry {
                luma_weight_flag: true,
                luma_weight: 58, // 64 - 6
                luma_offset: -20,
                chroma_weight_flag: true,
                chroma_weight: [36, 28],
                chroma_offset: [8, -6],
            }],
        };

        for bit_depth in [8u8, 10u8] {
            // Picture-header mode (num_l0_weights and num_l1_weights signalled explicitly)
            let parsed_ph = roundtrip_wp(&table, 1, 4, 3, true, true, bit_depth);
            assert_eq!(parsed_ph, table, "PH mode bit_depth={bit_depth}");

            // Slice-header mode (counts taken from NumRefIdxActive[0..2])
            let parsed_sh = roundtrip_wp(&table, 1, 2, 1, true, false, bit_depth);
            assert_eq!(parsed_sh, table, "SH mode bit_depth={bit_depth}");
        }
    }

    #[test]
    fn b_slice_pred_weight_table_400_ph_roundtrip() {
        let table = PredWeightTable {
            luma_log2_weight_denom: 4,
            chroma_log2_weight_denom: 4,
            l0_weights: vec![RefWeightEntry {
                luma_weight_flag: true,
                luma_weight: 20,
                luma_offset: -3,
                chroma_weight_flag: false,
                chroma_weight: [16, 16],
                chroma_offset: [0, 0],
            }],
            l1_weights: vec![RefWeightEntry {
                luma_weight_flag: true,
                luma_weight: 12,
                luma_offset: 9,
                chroma_weight_flag: false,
                chroma_weight: [16, 16],
                chroma_offset: [0, 0],
            }],
        };

        let parsed = roundtrip_wp(&table, 0, 2, 2, true, true, 10);
        assert_eq!(parsed, table);
    }

    #[test]
    fn chroma_offset_derivation_matches_eq_143() {
        // Hand-craft a bitstream with known delta_chroma_weight and delta_chroma_offset
        // to verify H.266 §7.4.9 Eq. (143) directly.
        let mut bw = BitWriter::with_capacity(32);
        bw.write_ue(4); // luma_log2_weight_denom = 4
        bw.write_se(1); // delta_chroma_log2_weight_denom = +1 => ChromaLog2WeightDenom = 5
        bw.write_bit(false); // luma_weight_l0_flag[0] = 0
        bw.write_bit(true); // chroma_weight_l0_flag[0] = 1
        // Cb: delta_cw = +8 => cw = 32 + 8 = 40; pred = (128 * 40) >> 5 = 160
        // delta_co = +20 => co = Clip3(-128, 127, 128 + 20 - 160) = -12
        bw.write_se(8);
        bw.write_se(20);
        // Cr: delta_cw = -16 => cw = 32 - 16 = 16; pred = (128 * 16) >> 5 = 64
        // delta_co = +100 => co = Clip3(-128, 127, 128 + 100 - 64) = Clip3(-128, 127, 164) = 127
        bw.write_se(-16);
        bw.write_se(100);
        bw.align_zero();

        let bytes = bw.into_bytes();
        let mut br = BitReader::new(&bytes);
        let parsed = parse_pred_weight_table(&mut br, 1, 1, 0, false, false, 8).unwrap();
        assert_eq!(parsed.chroma_log2_weight_denom, 5);
        assert_eq!(parsed.l0_weights[0].chroma_weight, [40, 16]);
        assert_eq!(parsed.l0_weights[0].chroma_offset, [-12, 127]);
    }

    #[test]
    fn pred_weight_table_rejects_out_of_range_values() {
        // luma_log2_weight_denom = 8 (> 7)
        let mut bw = BitWriter::with_capacity(16);
        bw.write_ue(8);
        bw.align_zero();
        let bytes = bw.into_bytes();
        let mut br = BitReader::new(&bytes);
        assert!(parse_pred_weight_table(&mut br, 1, 1, 0, false, false, 8).is_err());

        // sumWeightFlags > 24: 9 entries each with luma + chroma = 27 flags
        let mut bw = BitWriter::with_capacity(64);
        bw.write_ue(0); // luma_denom
        bw.write_se(0); // delta_chroma_denom
        for _ in 0..9 {
            bw.write_bit(true); // luma_weight_l0_flag
        }
        for _ in 0..9 {
            bw.write_bit(true); // chroma_weight_l0_flag
        }
        for _ in 0..9 {
            bw.write_se(0);
            bw.write_se(0);
            bw.write_se(0);
            bw.write_se(0);
            bw.write_se(0);
            bw.write_se(0);
        }
        bw.align_zero();
        let bytes = bw.into_bytes();
        let mut br = BitReader::new(&bytes);
        assert!(parse_pred_weight_table(&mut br, 1, 9, 0, false, false, 8).is_err());
    }

    #[test]
    fn weighted_pred_uni_identity_scaled_and_clamped() {
        // 8-bit: shift1 = 6; internal pred = sample << 6
        let samples_8 = [0i32, 64, 128, 255];
        let pred_8: Vec<i32> = samples_8.iter().map(|&s| s << 6).collect();
        // Identity weight: denom = 3, weight = 8, offset = 0
        assert_eq!(
            apply_weighted_pred_uni(&pred_8, 8, 0, 3, 8),
            vec![0, 64, 128, 255]
        );
        // Scaled 1.5x (weight = 12, denom = 3) + offset = 10 => [10, 106, 202, clamp(392)=255]
        assert_eq!(
            apply_weighted_pred_uni(&pred_8, 12, 10, 3, 8),
            vec![10, 106, 202, 255]
        );
        // Negative offset clamping to 0
        assert_eq!(
            apply_weighted_pred_uni(&pred_8, 8, -100, 3, 8),
            vec![0, 0, 28, 155]
        );

        // 10-bit: shift1 = 4; offset scaled by (10 - 8) = 2 (i.e. * 4)
        let pred_10 = vec![0i32, 256 << 4, 512 << 4, 1023 << 4];
        assert_eq!(
            apply_weighted_pred_uni(&pred_10, 16, 0, 4, 10),
            vec![0, 256, 512, 1023]
        );
        // offset = 10 => +40 in 10-bit
        assert_eq!(
            apply_weighted_pred_uni(&pred_10, 16, 10, 4, 10),
            vec![40, 296, 552, 1023]
        );
    }

    #[test]
    fn weighted_pred_bi_identity_scaled_and_clamped() {
        // 8-bit: shift1 = 6
        let pred0 = vec![100 << 6, 200 << 6, 0, 250 << 6];
        let pred1 = vec![200 << 6, 200 << 6, 0, 250 << 6];

        // Identity equal-weight bi-pred: denom = 2, w0 = 4, w1 = 4, o0 = 0, o1 = 0
        assert_eq!(
            apply_weighted_pred_bi(&pred0, &pred1, 4, 0, 4, 0, 2, 8),
            vec![150, 200, 0, 250]
        );

        // Asymmetric weights: denom = 2 (scale 4), w0 = 6 (1.5), w1 = 2 (0.5), o0 = 10, o1 = 10
        // Average of (1.5*p0 + 0.5*p1)/2 + (10+10)/2 = 0.75*p0 + 0.25*p1 + 10
        // [0.75*100 + 0.25*200 + 10 = 135, 210, 10, clamp(260) = 255]
        assert_eq!(
            apply_weighted_pred_bi(&pred0, &pred1, 6, 10, 2, 10, 2, 8),
            vec![135, 210, 10, 255]
        );

        // Negative offsets clamp at 0
        assert_eq!(
            apply_weighted_pred_bi(&pred0, &pred1, 4, -128, 4, -128, 2, 8),
            vec![22, 72, 0, 122]
        );

        // 10-bit: shift1 = 4; o0 = 5 (+20), o1 = 15 (+60) => average offset +40
        let p0_10 = vec![400 << 4, 1000 << 4];
        let p1_10 = vec![600 << 4, 1000 << 4];
        assert_eq!(
            apply_weighted_pred_bi(&p0_10, &p1_10, 8, 5, 8, 15, 3, 10),
            vec![540, 1023]
        );
    }

    #[test]
    fn virtual_boundaries_roundtrip_and_queries() {
        let vb = VirtualBoundaries {
            ver_pos: vec![64, 192, 320],
            hor_pos: vec![128, 256],
        };

        let mut bw = BitWriter::with_capacity(32);
        write_virtual_boundaries(&mut bw, &vb);
        bw.align_zero();
        let bytes = bw.into_bytes();

        let mut br = BitReader::new(&bytes);
        let parsed = parse_virtual_boundaries(&mut br, 384, 288).unwrap();
        assert_eq!(parsed, vb);

        // Exact boundary coordinate checks
        assert!(parsed.is_ver_boundary(64));
        assert!(parsed.is_ver_boundary(192));
        assert!(!parsed.is_ver_boundary(63));
        assert!(!parsed.is_ver_boundary(65));
        assert!(parsed.is_hor_boundary(128));
        assert!(parsed.is_hor_boundary(256));
        assert!(!parsed.is_hor_boundary(127));

        // Crossing checks: vertical boundary at 64 separates x=63 and x=64
        assert!(parsed.crosses_boundary(63, 10, 64, 10));
        assert!(parsed.crosses_boundary(64, 10, 63, 10));
        assert!(!parsed.crosses_boundary(60, 10, 63, 10));
        assert!(!parsed.crosses_boundary(64, 10, 70, 10));
        assert!(!parsed.crosses_boundary(64, 10, 64, 10));

        // Horizontal boundary at 128 separates y=127 and y=128
        assert!(parsed.crosses_boundary(10, 127, 10, 128));
        assert!(parsed.crosses_boundary(10, 128, 10, 127));
        assert!(!parsed.crosses_boundary(10, 128, 10, 135));

        // Diagonal segment crossing horizontal boundary at 256
        assert!(parsed.crosses_boundary(10, 250, 20, 260));
    }

    #[test]
    fn virtual_boundaries_rejects_invalid_bitstreams() {
        // Zero vertical + zero horizontal must be rejected when present_flag == 1
        let mut bw = BitWriter::with_capacity(8);
        bw.write_ue(0);
        bw.write_ue(0);
        bw.align_zero();
        let bytes = bw.into_bytes();
        let mut br = BitReader::new(&bytes);
        assert!(parse_virtual_boundaries(&mut br, 128, 128).is_err());

        // Count > 3 rejected
        let mut bw = BitWriter::with_capacity(8);
        bw.write_ue(4);
        bw.align_zero();
        let bytes = bw.into_bytes();
        let mut br = BitReader::new(&bytes);
        assert!(parse_virtual_boundaries(&mut br, 512, 512).is_err());

        // Position exceeding Ceil(pic_width / 8) - 2 rejected (width = 32 => max pos_minus1 = 2)
        let mut bw = BitWriter::with_capacity(8);
        bw.write_ue(1);
        bw.write_ue(3); // 3 > 2
        bw.write_ue(0);
        bw.align_zero();
        let bytes = bw.into_bytes();
        let mut br = BitReader::new(&bytes);
        assert!(parse_virtual_boundaries(&mut br, 32, 32).is_err());
    }
}
