// SPDX-License-Identifier: Apache-2.0
//! Normative ITU-T H.266 / VVC Scaling Lists (§7.4.3.20 & §8.7.3).
//!
//! Clean-room implementation of H.266/VVC explicit scaling matrix derivation,
//! matrix identifier mapping (Table 38 / Table 40), rectangular/square scaling
//! factor lookup (`m[x][y]`, including 64-point high-frequency zero-out and DC
//! override for `id > 13`), and normative scalar & dependent-quantization
//! dequantization (`Eq. 1132–1147`) across 8-, 10-, and 12-bit depths.

#![forbid(unsafe_code)]

use super::dct::{INV_QUANT_SCALES, INV_QUANT_SCALES_SQRT2, is_supported_rect};
use super::hls::VvcScalingListEntry;

/// Total number of scaling list matrices defined in ITU-T H.266 §7.3.2.20 (`0..28`).
pub const NUM_SCALING_LIST_IDS: usize = 28;

/// Neutral flat scaling factor (`16 = 1 << 4`), used when explicit scaling lists
/// are absent or inferred via copy mode with `pred_id_delta == 0`.
pub const DEFAULT_SCALING_FACTOR: i32 = 16;

/// Minimum scaled transform coefficient (`CoeffMin` for 16-bit transform range, H.266 §8.7.3).
const COEFF_MIN: i64 = -32768;

/// Maximum scaled transform coefficient (`CoeffMax` for 16-bit transform range, H.266 §8.7.3).
const COEFF_MAX: i64 = 32767;

/// Raw syntax elements for one `scalingListId` (`0..28`) per ITU-T H.266 §7.3.2.20 / §7.4.3.20.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalingListSyntaxEntry {
    /// `scaling_list_copy_mode_flag[id]`.
    pub copy_mode_flag: bool,
    /// `scaling_list_pred_mode_flag[id]` (inferred `false` when `copy_mode_flag` is `true`).
    pub pred_mode_flag: bool,
    /// `scaling_list_pred_id_delta[id]` (inferred `0` when not present).
    pub pred_id_delta: usize,
    /// `scaling_list_dc_coef[id - 14]` in `[-128, 127]` (used when `id > 13` and `!copy_mode_flag`).
    pub dc_coef: i32,
    /// `scaling_list_delta_coef[id][k]` in `[-128, 127]` in up-right diagonal scan order.
    pub delta_coefs: Vec<i32>,
}

impl Default for ScalingListSyntaxEntry {
    fn default() -> Self {
        Self {
            copy_mode_flag: true,
            pred_mode_flag: false,
            pred_id_delta: 0,
            dc_coef: 0,
            delta_coefs: Vec::new(),
        }
    }
}

/// Derived VVC scaling matrix bank (`H.266 §7.4.3.20`).
///
/// Stores reconstructed matrices indexed as `[slot][x][y]` (column `x`, row `y`),
/// matching `ScalingMatrixRec[id][x][y]` in ITU-T H.266 Eq. (105) and Eq. (1140):
/// - `scaling_matrix_rec_2x2`: `id` in `0..2` (inter 2x2 Cb/Cr)
/// - `scaling_matrix_rec_4x4`: `id` in `2..8` (indexed by `id - 2`)
/// - `scaling_matrix_rec_8x8`: `id` in `8..28` (indexed by `id - 8`)
/// - `scaling_matrix_dc_rec`: DC overrides for `id` in `14..28` (indexed by `id - 14`)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VvcScalingMatrixSet {
    /// `ScalingMatrixRec[id][x][y]` for `id = 0..2` (`2x2` matrices).
    pub scaling_matrix_rec_2x2: [[[i32; 2]; 2]; 2],
    /// `ScalingMatrixRec[id][x][y]` for `id = 2..8` (`4x4` matrices, slot `id - 2`).
    pub scaling_matrix_rec_4x4: [[[i32; 4]; 4]; 6],
    /// `ScalingMatrixRec[id][x][y]` for `id = 8..28` (`8x8` matrices, slot `id - 8`).
    pub scaling_matrix_rec_8x8: [[[i32; 8]; 8]; 20],
    /// `ScalingMatrixDcRec[id - 14]` for `id = 14..28` (`16x16`, `32x32`, `64x64` DC overrides).
    pub scaling_matrix_dc_rec: [i32; 14],
}

impl Default for VvcScalingMatrixSet {
    fn default() -> Self {
        Self::default_flat()
    }
}

impl VvcScalingMatrixSet {
    /// Constructs a flat neutral scaling matrix set where every entry and DC override equals `16`.
    #[must_use]
    pub const fn default_flat() -> Self {
        Self {
            scaling_matrix_rec_2x2: [[[DEFAULT_SCALING_FACTOR; 2]; 2]; 2],
            scaling_matrix_rec_4x4: [[[DEFAULT_SCALING_FACTOR; 4]; 4]; 6],
            scaling_matrix_rec_8x8: [[[DEFAULT_SCALING_FACTOR; 8]; 8]; 20],
            scaling_matrix_dc_rec: [DEFAULT_SCALING_FACTOR; 14],
        }
    }

    /// Derives a [`VvcScalingMatrixSet`] from parsed APS scaling list entries
    /// (`VvcApsPayload::ScalingList`).
    ///
    /// When `entries` is `None` or shorter than 28 matrices, missing entries default to flat `16`
    /// per H.266 §7.4.3.20. Each `VvcScalingListEntry::matrix` is interpreted in row-major order
    /// (`matrix[y * matrix_size + x]`) and stored as `ScalingMatrixRec[id][x][y]`.
    #[must_use]
    pub fn from_aps_entries(entries: Option<&[VvcScalingListEntry]>) -> Self {
        let mut set = Self::default_flat();
        let Some(list) = entries else {
            return set;
        };

        for (id, entry) in list.iter().enumerate().take(NUM_SCALING_LIST_IDS) {
            let mat_size = matrix_size_for_id(id);
            if entry.matrix.len() == mat_size * mat_size {
                for y in 0..mat_size {
                    for x in 0..mat_size {
                        let raw = entry.matrix[y * mat_size + x];
                        let val = if id >= 26 && x >= 4 && y >= 4 {
                            0
                        } else {
                            let masked = raw & 0xFF;
                            if masked > 0 {
                                masked
                            } else {
                                DEFAULT_SCALING_FACTOR
                            }
                        };
                        set.set_matrix_elem(id, x, y, val);
                    }
                }
            }
            if id >= 14 {
                let dc_masked = entry.dc_coef & 0xFF;
                set.scaling_matrix_dc_rec[id - 14] = if dc_masked > 0 {
                    dc_masked
                } else {
                    DEFAULT_SCALING_FACTOR
                };
            }
        }

        set
    }

    /// Normatively derives all 28 scaling matrices and 14 DC values directly from raw H.266
    /// §7.3.2.20 / §7.4.3.20 syntax elements (Equations 101–105).
    ///
    /// Implements `maxIdDelta` (Eq. 101), `refId` (Eq. 102), `matrixSize` (Eq. 103),
    /// `scalingMatrixPred` / `scalingMatrixDcPred` rules for `copy_mode_flag` and
    /// `pred_mode_flag`, diagonal scan mapping (`DiagScanOrder`), and `& 255` reconstruction
    /// (Eq. 104–105).
    pub fn derive_from_syntax(
        syntax: &[ScalingListSyntaxEntry; NUM_SCALING_LIST_IDS],
    ) -> Result<Self, &'static str> {
        let mut set = Self::default_flat();

        for (id, syn) in syntax.iter().enumerate() {
            let max_id_delta = if id < 2 {
                id
            } else if id < 8 {
                id - 2
            } else {
                id - 8
            };
            if syn.pred_id_delta > max_id_delta {
                return Err("scaling_list_pred_id_delta exceeds maxIdDelta (H.266 Eq. 101)");
            }
            let ref_id = id - syn.pred_id_delta;
            let mat_size = matrix_size_for_id(id);

            // Derive scalingMatrixPred[x][y] and scalingMatrixDcPred (§7.4.3.20).
            let mut pred_mat = [[DEFAULT_SCALING_FACTOR; 8]; 8];
            let pred_dc: i32 = if !syn.copy_mode_flag && !syn.pred_mode_flag {
                for row in pred_mat.iter_mut().take(mat_size) {
                    for cell in row.iter_mut().take(mat_size) {
                        *cell = 8;
                    }
                }
                8
            } else if syn.pred_id_delta == 0 {
                // Flat 16 default matrix and DC predictor.
                DEFAULT_SCALING_FACTOR
            } else {
                for x in 0..mat_size {
                    for y in 0..mat_size {
                        pred_mat[x][y] = set.get_matrix_elem(ref_id, x, y);
                    }
                }
                if ref_id > 13 {
                    set.scaling_matrix_dc_rec[ref_id - 14]
                } else {
                    pred_mat[0][0]
                }
            };

            // Reconstruct ScalingMatrixDcRec[id - 14] (Eq. 104).
            let mut next_coef = 0i32;
            if id > 13 {
                let dc_delta = if syn.copy_mode_flag { 0 } else { syn.dc_coef };
                if !(-128..=127).contains(&dc_delta) {
                    return Err("scaling_list_dc_coef out of [-128, 127] range");
                }
                if !syn.copy_mode_flag {
                    next_coef += dc_delta;
                }
                let dc_rec = (pred_dc + dc_delta) & 255;
                if dc_rec <= 0 {
                    return Err("ScalingMatrixDcRec must be greater than 0 (H.266 §7.4.3.20)");
                }
                set.scaling_matrix_dc_rec[id - 14] = dc_rec;
            }

            // Reconstruct ScalingMatrixRec[id][x][y] in up-right diagonal scan order (Eq. 105).
            let scan = diag_scan_order(mat_size);
            let mut delta_idx = 0usize;
            for &(x, y) in &scan {
                let scaling_list_val = if syn.copy_mode_flag {
                    0
                } else {
                    if !(id > 25 && x >= 4 && y >= 4) {
                        let delta = syn.delta_coefs.get(delta_idx).copied().unwrap_or(0);
                        if !(-128..=127).contains(&delta) {
                            return Err("scaling_list_delta_coef out of [-128, 127] range");
                        }
                        delta_idx += 1;
                        next_coef += delta;
                    }
                    next_coef
                };
                let rec = (pred_mat[x][y] + scaling_list_val) & 255;
                if !(id > 25 && x >= 4 && y >= 4) && rec <= 0 {
                    return Err("ScalingMatrixRec must be greater than 0 (H.266 §7.4.3.20)");
                }
                set.set_matrix_elem(id, x, y, rec);
            }
        }

        Ok(set)
    }

    /// Normative H.266 §8.7.3 scaling factor lookup `m[x][y]` (Equations 1139–1141 & NOTE).
    ///
    /// Supports all square and rectangular transform block sizes from `2x2` up to `64x64`:
    /// - Returns `0` for out-of-bounds coordinates or the 64-point high-frequency zero-out
    ///   region (`x >= 32 || y >= 32`).
    /// - Applies the DC override `ScalingMatrixDcRec[matrix_id - 14]` when `matrix_id > 13`
    ///   (i.e. `Max(nTbW, nTbH) >= 16`) and `(x, y) == (0, 0)` (Eq. 1141).
    /// - Computes downsampled/upsampled matrix coordinates
    ///   `i = (x << log2MatrixSize) >> log2_tb_w`, `j = (y << log2MatrixSize) >> log2_tb_h`
    ///   (Eq. 1140).
    #[must_use]
    pub fn scaling_factor(
        &self,
        matrix_id: usize,
        log2_tb_w: usize,
        log2_tb_h: usize,
        x: usize,
        y: usize,
    ) -> i32 {
        if matrix_id >= NUM_SCALING_LIST_IDS || log2_tb_w > 6 || log2_tb_h > 6 {
            return 0;
        }
        let tb_w = 1usize << log2_tb_w;
        let tb_h = 1usize << log2_tb_h;
        if x >= tb_w || y >= tb_h {
            return 0;
        }
        // High-frequency zero-out region for 64-point transforms (H.266 §8.7.3 NOTE).
        if x >= 32 || y >= 32 {
            return 0;
        }
        // DC override for Max(nTbW, nTbH) >= 16 (id > 13, H.266 Eq. 1141).
        if matrix_id > 13 && x == 0 && y == 0 {
            return self.scaling_matrix_dc_rec[matrix_id - 14];
        }
        // H.266 Eq. (1139)–(1140).
        let log2_matrix_size = if matrix_id < 2 {
            1usize
        } else if matrix_id < 8 {
            2usize
        } else {
            3usize
        };
        let i = (x << log2_matrix_size) >> log2_tb_w;
        let j = (y << log2_matrix_size) >> log2_tb_h;
        self.get_matrix_elem(matrix_id, i, j)
    }

    #[inline]
    fn get_matrix_elem(&self, id: usize, x: usize, y: usize) -> i32 {
        if id < 2 {
            self.scaling_matrix_rec_2x2[id][x][y]
        } else if id < 8 {
            self.scaling_matrix_rec_4x4[id - 2][x][y]
        } else {
            self.scaling_matrix_rec_8x8[id - 8][x][y]
        }
    }

    #[inline]
    fn set_matrix_elem(&mut self, id: usize, x: usize, y: usize, val: i32) {
        if id < 2 {
            self.scaling_matrix_rec_2x2[id][x][y] = val;
        } else if id < 8 {
            self.scaling_matrix_rec_4x4[id - 2][x][y] = val;
        } else {
            self.scaling_matrix_rec_8x8[id - 8][x][y] = val;
        }
    }
}

/// Returns `matrixSize` (`2`, `4`, or `8`) for `id` in `0..28` (H.266 §7.4.3.20 Eq. 103).
#[inline]
const fn matrix_size_for_id(id: usize) -> usize {
    if id < 2 {
        2
    } else if id < 8 {
        4
    } else {
        8
    }
}

/// Generates up-right diagonal scan coordinates `(x, y)` for a `size x size` block
/// (`H.266 §6.5.2 DiagScanOrder`).
fn diag_scan_order(size: usize) -> Vec<(usize, usize)> {
    let mut coords = Vec::with_capacity(size * size);
    for d in 0..(2 * size - 1) {
        let y_start = d.min(size - 1);
        let y_end = d.saturating_sub(size - 1);
        for y in (y_end..=y_start).rev() {
            let x = d - y;
            coords.push((x, y));
        }
    }
    coords
}

/// Normative ITU-T H.266 §8.7.3 Table 38 (Table 40 in H.266 v2/v3) `matrixId` derivation.
///
/// Maps colour component `c_idx` (`0 = Y`, `1 = Cb`, `2 = Cr`), prediction mode
/// (`is_intra`: `true` for `MODE_INTRA`, `false` for `MODE_INTER` / `MODE_IBC`),
/// chroma scaling availability (`is_chroma_scaling`), and transform block dimensions
/// `(1 << log2_tb_w, 1 << log2_tb_h)` to a scaling matrix identifier `0..28`.
///
/// Note: When `is_chroma_scaling` is `false` (monochrome / `aps_chroma_present_flag == 0`),
/// the chroma table IDs are still returned so lookup against [`VvcScalingMatrixSet`]
/// yields the inferred flat `16` chroma matrices rather than aliasing luma matrices.
#[must_use]
pub fn derive_scaling_matrix_id(
    c_idx: usize,
    is_intra: bool,
    is_chroma_scaling: bool,
    log2_tb_w: usize,
    log2_tb_h: usize,
) -> usize {
    let _ = is_chroma_scaling;
    let c = c_idx.min(2);
    let log2_max = log2_tb_w.max(log2_tb_h).clamp(1, 6);

    match log2_max {
        // Max(nTbW, nTbH) == 2: only defined for inter chroma (Cb -> 0, Cr -> 1).
        1 => match c {
            1 => 0,
            2 => 1,
            _ => {
                if is_intra {
                    2
                } else {
                    5
                }
            }
        },
        // Max(nTbW, nTbH) in {4, 8, 16, 32}: stride 6 per size, +3 for inter, +c.
        2..=5 => {
            let size_idx = log2_max - 2;
            let mode_offset = if is_intra { 0 } else { 3 };
            2 + size_idx * 6 + mode_offset + c
        }
        // Max(nTbW, nTbH) == 64: luma -> 26 (intra) / 27 (inter); chroma shares 32x32 IDs.
        _ => match (is_intra, c) {
            (true, 0) => 26,
            (false, 0) => 27,
            (true, 1) => 21,
            (true, 2) => 22,
            (false, 1) => 24,
            (false, 2) => 25,
            _ => 26,
        },
    }
}

/// Normative H.266 §8.7.3 scalar inverse quantization with an explicit scaling matrix set
/// (`Eq. 1132–1147`, `sh_dep_quant_used_flag == 0`) for 8-, 10-, and 12-bit depths.
///
/// `qp_scaled` is `Qp'` (already including `QpBdOffset = 6 * (bit_depth - 8)`).
/// Coefficients are clamped to `[-32768, 32767]`.
pub fn dequantize_with_scaling_list_bd(
    width: usize,
    height: usize,
    levels: &[i32],
    matrices: &VvcScalingMatrixSet,
    matrix_id: usize,
    qp_scaled: u8,
    bit_depth: u8,
) -> Result<Vec<i32>, &'static str> {
    if !is_supported_rect(width, height) {
        return Err("unsupported rectangular transform dimensions");
    }
    if !(8..=12).contains(&bit_depth) {
        return Err("unsupported bit depth (expected 8..=12)");
    }
    if matrix_id >= NUM_SCALING_LIST_IDS {
        return Err("invalid scaling matrix id (expected 0..28)");
    }
    if levels.len() != width * height {
        return Err("level length does not match transform dimensions");
    }

    let log2_tb_w = width.trailing_zeros() as usize;
    let log2_tb_h = height.trailing_zeros() as usize;
    let qp_bd_offset = 6u32 * (u32::from(bit_depth) - 8);
    let qp = u32::from(qp_scaled).min(63 + qp_bd_offset);
    let qp_per = qp / 6;
    let qp_rem = (qp % 6) as usize;

    // H.266 §8.7.3 Eq. (1133), (1134), (1138).
    let rect_non_ts = ((log2_tb_w + log2_tb_h) & 1) == 1;
    let bd_shift =
        i32::from(bit_depth) + i32::from(rect_non_ts) + (((log2_tb_w + log2_tb_h) as i32) / 2) - 5;
    let bd_offset = (1i64 << bd_shift) >> 1;
    let level_scale = i64::from(if rect_non_ts {
        INV_QUANT_SCALES_SQRT2[qp_rem]
    } else {
        INV_QUANT_SCALES[qp_rem]
    });

    let mut out = vec![0i32; levels.len()];
    for y in 0..height {
        let row_off = y * width;
        for x in 0..width {
            let level = levels[row_off + x];
            if level != 0 {
                let m = i64::from(matrices.scaling_factor(matrix_id, log2_tb_w, log2_tb_h, x, y));
                // Eq. (1143): ls[x][y] = (m[x][y] * levelScale[rectNonTsFlag][qP % 6]) << (qP / 6)
                let ls = (m * level_scale) << qp_per;
                // Eq. (1146)–(1147): dnc = (dz * ls + bdOffset) >> bdShift; d = Clip3(-32768, 32767, dnc)
                let dnc = (i64::from(level) * ls + bd_offset) >> bd_shift;
                out[row_off + x] = dnc.clamp(COEFF_MIN, COEFF_MAX) as i32;
            }
        }
    }

    Ok(out)
}

/// Normative H.266 §8.7.3 Dependent Quantization inverse quantizer with an explicit scaling
/// matrix set (`Eq. 1132–1147`, `sh_dep_quant_used_flag == 1`) for 8-, 10-, and 12-bit depths.
///
/// Traverses `scan_raster` in reverse scan order using the normative 4-state trellis transition
/// table (`32040`), reconstructs `q_idx = 2 * level - sign(level) * (state >> 1)`, scales with
/// `ls[x][y] = (m[x][y] * levelScale[rectNonTsFlag][(qP + 1) % 6]) << ((qP + 1) / 6)`, and
/// clamps outputs to `[-32768, 32767]`.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_dep_quant_with_scaling_list_bd(
    width: usize,
    height: usize,
    levels: &[i32],
    scan_raster: &[usize],
    matrices: &VvcScalingMatrixSet,
    matrix_id: usize,
    qp_scaled: u8,
    bit_depth: u8,
) -> Result<Vec<i32>, &'static str> {
    if !is_supported_rect(width, height) {
        return Err("unsupported transform dimensions for dependent quantization");
    }
    if !(8..=12).contains(&bit_depth) {
        return Err("unsupported bit depth (expected 8..=12)");
    }
    if matrix_id >= NUM_SCALING_LIST_IDS {
        return Err("invalid scaling matrix id (expected 0..28)");
    }
    if levels.len() != width * height {
        return Err("level length does not match transform dimensions");
    }

    let mut last_scan_idx: Option<usize> = None;
    for (scan_idx, &rpos) in scan_raster.iter().enumerate().rev() {
        if rpos < levels.len() && levels[rpos] != 0 {
            last_scan_idx = Some(scan_idx);
            break;
        }
    }
    let mut out = vec![0i32; levels.len()];
    let Some(last_idx) = last_scan_idx else {
        return Ok(out);
    };

    let log2_tb_w = width.trailing_zeros() as usize;
    let log2_tb_h = height.trailing_zeros() as usize;
    let qp_bd_offset = 6u32 * (u32::from(bit_depth) - 8);
    let qp = u32::from(qp_scaled).min(63 + qp_bd_offset);
    let qp_dq = qp + 1;
    let qp_per = qp_dq / 6;
    let qp_rem = (qp_dq % 6) as usize;

    // H.266 §8.7.3 Eq. (1133), (1134) with sh_dep_quant_used_flag = 1, (1138).
    let rect_non_ts = ((log2_tb_w + log2_tb_h) & 1) == 1;
    let bd_shift =
        i32::from(bit_depth) + i32::from(rect_non_ts) + (((log2_tb_w + log2_tb_h) as i32) / 2) - 5
            + 1;
    let bd_offset = (1i64 << bd_shift) >> 1;
    let level_scale = i64::from(if rect_non_ts {
        INV_QUANT_SCALES_SQRT2[qp_rem]
    } else {
        INV_QUANT_SCALES[qp_rem]
    });

    let mut state = 0i32;
    for scan_idx in (0..=last_idx).rev() {
        let rpos = scan_raster[scan_idx];
        if rpos >= levels.len() {
            continue;
        }
        let level = levels[rpos];
        if level != 0 {
            let x = rpos % width;
            let y = rpos / width;
            let m = i64::from(matrices.scaling_factor(matrix_id, log2_tb_w, log2_tb_h, x, y));
            // Eq. (1142): ls[x][y] = (m[x][y] * levelScale[rectNonTsFlag][(qP + 1) % 6]) << ((qP + 1) / 6)
            let ls = (m * level_scale) << qp_per;
            let q_idx = i64::from(2 * level + if level > 0 { -(state >> 1) } else { state >> 1 });
            let dnc = (q_idx * ls + bd_offset) >> bd_shift;
            out[rpos] = dnc.clamp(COEFF_MIN, COEFF_MAX) as i32;
        }
        state = (32040 >> ((state << 2) + ((level & 1) << 1))) & 3;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::dct::{dequantize_dep_quant_bd, dequantize_rect_bd};
    use super::*;

    fn row_major_scan(width: usize, height: usize) -> Vec<usize> {
        (0..width * height).collect()
    }

    #[test]
    fn default_flat_matrix_matches_standard_dequantize_rect_bd() {
        let flat = VvcScalingMatrixSet::from_aps_entries(None);
        let dims: [(usize, usize); 9] = [
            (4, 4),
            (8, 8),
            (16, 16),
            (32, 32),
            (4, 8),
            (8, 4),
            (4, 16),
            (16, 8),
            (32, 8),
        ];

        for &(w, h) in &dims {
            let log2_w = w.trailing_zeros() as usize;
            let log2_h = h.trailing_zeros() as usize;
            let matrix_id = derive_scaling_matrix_id(0, true, true, log2_w, log2_h);

            let levels: Vec<i32> = (0..w * h)
                .map(|i| {
                    let v = ((i as i32 * 7) % 19) - 9;
                    if i % 3 == 0 { v } else { 0 }
                })
                .collect();

            for &bit_depth in &[8u8, 10, 12] {
                let qp_offset = 6 * (bit_depth - 8);
                for &base_qp in &[4u8, 12, 22, 32, 44, 51] {
                    let qp_scaled = base_qp + qp_offset;
                    let expected =
                        dequantize_rect_bd(w, h, &levels, qp_scaled, bit_depth).expect("rect_bd");
                    let actual = dequantize_with_scaling_list_bd(
                        w, h, &levels, &flat, matrix_id, qp_scaled, bit_depth,
                    )
                    .expect("scaling_list_bd");
                    assert_eq!(
                        actual, expected,
                        "mismatch for {w}x{h} bd={bit_depth} qp={qp_scaled}"
                    );
                }
            }
        }
    }

    #[test]
    fn custom_non_flat_matrix_scales_dc_and_ac_and_zeroes_64x64_hf() {
        let mut entries = Vec::with_capacity(NUM_SCALING_LIST_IDS);
        for id in 0..NUM_SCALING_LIST_IDS {
            let size = matrix_size_for_id(id);
            entries.push(VvcScalingListEntry {
                dc_coef: 16,
                matrix: vec![16; size * size],
            });
        }

        // Customize id=14 (intra Y 16x16): DC override = 32 (2x neutral), AC = 48 (3x neutral)
        // at (x=1, y=0) of the 8x8 matrix (which upsamples to x in 2..4, y in 0..2 of 16x16).
        entries[14].dc_coef = 32;
        entries[14].matrix[0] = 24; // (0,0) in 8x8 -> covers (0,1), (1,0), (1,1) in 16x16
        entries[14].matrix[1] = 48; // (x=1, y=0) in 8x8 -> covers (2,0), (3,0), (2,1), (3,1)

        // Customize id=26 (intra Y 64x64): DC = 40, low-freq (0,0) = 20.
        entries[26].dc_coef = 40;
        entries[26].matrix[0] = 20;

        let matrices = VvcScalingMatrixSet::from_aps_entries(Some(&entries));

        // Check DC override vs upsampled neighbors for 16x16 (log2 = 4).
        assert_eq!(matrices.scaling_factor(14, 4, 4, 0, 0), 32);
        assert_eq!(matrices.scaling_factor(14, 4, 4, 1, 0), 24);
        assert_eq!(matrices.scaling_factor(14, 4, 4, 0, 1), 24);
        assert_eq!(matrices.scaling_factor(14, 4, 4, 2, 0), 48);
        assert_eq!(matrices.scaling_factor(14, 4, 4, 3, 1), 48);

        // Check rectangular downsampling + upsampling on 4x16 (log2_w=2, log2_h=4, id=14):
        // x=1 -> i = (1 << 3) >> 2 = 2; y=0 -> j = 0.
        assert_eq!(matrices.scaling_factor(14, 2, 4, 0, 0), 32);
        assert_eq!(matrices.scaling_factor(14, 2, 4, 0, 1), 24);

        // Check 64x64 DC override, low-frequency upsampling, and high-frequency zero-out.
        assert_eq!(matrices.scaling_factor(26, 6, 6, 0, 0), 40);
        assert_eq!(matrices.scaling_factor(26, 6, 6, 7, 7), 20);
        assert_eq!(matrices.scaling_factor(26, 6, 6, 31, 31), 16);
        assert_eq!(matrices.scaling_factor(26, 6, 6, 32, 0), 0);
        assert_eq!(matrices.scaling_factor(26, 6, 6, 0, 32), 0);
        assert_eq!(matrices.scaling_factor(26, 6, 6, 63, 63), 0);

        // Verify actual dequantization scales DC by 2x and AC(2,0) by 3x relative to flat 16.
        let mut levels = vec![0i32; 16 * 16];
        levels[0] = 10; // DC (0, 0)
        levels[2] = 10; // AC (2, 0)
        levels[5] = -7; // AC (5, 0) -> flat 16

        let flat = VvcScalingMatrixSet::default_flat();
        let out_flat =
            dequantize_with_scaling_list_bd(16, 16, &levels, &flat, 14, 28, 8).expect("flat 16x16");
        let out_custom = dequantize_with_scaling_list_bd(16, 16, &levels, &matrices, 14, 28, 8)
            .expect("custom 16x16");

        assert_eq!(out_custom[0], out_flat[0] * 2);
        assert_eq!(out_custom[2], out_flat[2] * 3);
        assert_eq!(out_custom[5], out_flat[5]);
    }

    #[test]
    fn matrix_id_mapping_matches_normative_table() {
        // Inter 2x2 chroma (id 0, 1).
        assert_eq!(derive_scaling_matrix_id(1, false, true, 1, 1), 0);
        assert_eq!(derive_scaling_matrix_id(2, false, true, 1, 1), 1);

        // Intra & Inter across 4x4, 8x8, 16x16, 32x32, 64x64 and Y/Cb/Cr.
        let expected_intra: [[usize; 5]; 3] = [
            [2, 8, 14, 20, 26],  // Y
            [3, 9, 15, 21, 21],  // Cb
            [4, 10, 16, 22, 22], // Cr
        ];
        let expected_inter: [[usize; 5]; 3] = [
            [5, 11, 17, 23, 27], // Y
            [6, 12, 18, 24, 24], // Cb
            [7, 13, 19, 25, 25], // Cr
        ];

        for c_idx in 0..3 {
            for (s_idx, log2_max) in (2..=6).enumerate() {
                assert_eq!(
                    derive_scaling_matrix_id(c_idx, true, true, log2_max, log2_max),
                    expected_intra[c_idx][s_idx],
                    "intra square c={c_idx} log2={log2_max}"
                );
                assert_eq!(
                    derive_scaling_matrix_id(c_idx, false, true, log2_max, log2_max),
                    expected_inter[c_idx][s_idx],
                    "inter square c={c_idx} log2={log2_max}"
                );
                // Rectangular block with same max dimension maps to the same matrixId.
                let log2_min = (log2_max - 1).max(1);
                assert_eq!(
                    derive_scaling_matrix_id(c_idx, true, true, log2_max, log2_min),
                    expected_intra[c_idx][s_idx],
                    "intra rect W>H c={c_idx} log2_max={log2_max}"
                );
                assert_eq!(
                    derive_scaling_matrix_id(c_idx, false, true, log2_min, log2_max),
                    expected_inter[c_idx][s_idx],
                    "inter rect H>W c={c_idx} log2_max={log2_max}"
                );
            }
        }
    }

    #[test]
    fn dep_quant_with_scaling_list_matches_trellis_parity_and_flat_reference() {
        let flat = VvcScalingMatrixSet::default_flat();
        let dims: [(usize, usize); 4] = [(4, 4), (8, 8), (4, 8), (16, 8)];

        for &(w, h) in &dims {
            let log2_w = w.trailing_zeros() as usize;
            let log2_h = h.trailing_zeros() as usize;
            let matrix_id = derive_scaling_matrix_id(0, false, true, log2_w, log2_h);
            let scan = row_major_scan(w, h);

            let levels: Vec<i32> = (0..w * h)
                .map(|i| match i % 5 {
                    0 => 3,
                    1 => -2,
                    2 => 1,
                    3 => 0,
                    _ => -5,
                })
                .collect();

            for &bit_depth in &[8u8, 10, 12] {
                let qp_scaled = 24 + 6 * (bit_depth - 8);
                let expected = dequantize_dep_quant_bd(w, h, &levels, &scan, qp_scaled, bit_depth)
                    .expect("dep_quant_bd");
                let actual = dequantize_dep_quant_with_scaling_list_bd(
                    w, h, &levels, &scan, &flat, matrix_id, qp_scaled, bit_depth,
                )
                .expect("dep_quant_sl_bd");
                assert_eq!(
                    actual, expected,
                    "dep_quant flat mismatch for {w}x{h} bd={bit_depth}"
                );
            }
        }

        // Verify trellis parity state transitions explicitly on a 4x4 block:
        // scan order: 0, 1, 2, 3 (reverse: 3 -> 2 -> 1 -> 0).
        // Start state = 0.
        // pos 3: level = 1 (odd)  -> state 0 => q_idx = 2*1 - 0 = 2; next state = (32040 >> 2) & 3 = 2
        // pos 2: level = 2 (even) -> state 2 => q_idx = 2*2 - 1 = 3; next state = (32040 >> 8) & 3 = 1
        // pos 1: level = -1 (odd) -> state 1 => q_idx = 2*(-1) + 0 = -2; next state = (32040 >> 6) & 3 = 0
        // pos 0: level = 1 (odd)  -> state 0 => q_idx = 2*1 - 0 = 2
        let mut levels = vec![0i32; 16];
        levels[0] = 1;
        levels[1] = -1;
        levels[2] = 2;
        levels[3] = 1;
        let scan = row_major_scan(4, 4);

        let mut custom = VvcScalingMatrixSet::default_flat();
        // Double scaling factor at (x=2, y=0) (pos 2) for matrix_id = 2 (4x4 intra Y).
        custom.scaling_matrix_rec_4x4[0][2][0] = 32;

        let out_flat =
            dequantize_dep_quant_with_scaling_list_bd(4, 4, &levels, &scan, &flat, 2, 26, 8)
                .expect("flat dq");
        let out_custom =
            dequantize_dep_quant_with_scaling_list_bd(4, 4, &levels, &scan, &custom, 2, 26, 8)
                .expect("custom dq");

        // Positions 0, 1, 3 are unchanged; pos 2 is scaled by 2x with odd q_idx = 3.
        assert_eq!(out_custom[0], out_flat[0]);
        assert_eq!(out_custom[1], out_flat[1]);
        assert_eq!(out_custom[3], out_flat[3]);
        // At pos 2, q_idx = 3 vs pos 0 q_idx = 2 -> out_flat[2] > out_flat[0] and out_custom[2] ~= 2 * out_flat[2].
        assert!(out_flat[2] > out_flat[0]);
        assert!((out_custom[2] - 2 * out_flat[2]).abs() <= 1);
    }

    #[test]
    fn derive_from_syntax_handles_copy_pred_and_explicit_modes() {
        let mut syntax: [ScalingListSyntaxEntry; NUM_SCALING_LIST_IDS] =
            core::array::from_fn(|_| ScalingListSyntaxEntry::default());

        // id = 2 (4x4 intra Y): explicit mode (copy=false, pred=false => pred=8),
        // delta_coef[0] = +12 => nextCoef = 12 => rec(0,0) = (8 + 12) & 255 = 20; remaining deltas 0 => all 20.
        syntax[2] = ScalingListSyntaxEntry {
            copy_mode_flag: false,
            pred_mode_flag: false,
            pred_id_delta: 0,
            dc_coef: 0,
            delta_coefs: {
                let mut v = vec![0i32; 16];
                v[0] = 12;
                v
            },
        };

        // id = 3 (4x4 intra Cb): copy mode from id = 2 (pred_id_delta = 1).
        syntax[3] = ScalingListSyntaxEntry {
            copy_mode_flag: true,
            pred_mode_flag: false,
            pred_id_delta: 1,
            dc_coef: 0,
            delta_coefs: Vec::new(),
        };

        // id = 14 (16x16 intra Y): pred mode from default 16 (pred_id_delta = 0),
        // dc_coef = +8 => DC = 24, delta_coefs all 0 => nextCoef stays 8 => matrix all 24.
        syntax[14] = ScalingListSyntaxEntry {
            copy_mode_flag: false,
            pred_mode_flag: true,
            pred_id_delta: 0,
            dc_coef: 8,
            delta_coefs: vec![0i32; 64],
        };

        // id = 15 (16x16 intra Cb): copy mode from id = 14 (pred_id_delta = 1).
        syntax[15] = ScalingListSyntaxEntry {
            copy_mode_flag: true,
            pred_mode_flag: false,
            pred_id_delta: 1,
            dc_coef: 0,
            delta_coefs: Vec::new(),
        };

        let set = VvcScalingMatrixSet::derive_from_syntax(&syntax).expect("derive_from_syntax");
        assert_eq!(set.scaling_factor(2, 2, 2, 0, 0), 20);
        assert_eq!(set.scaling_factor(3, 2, 2, 3, 3), 20);
        assert_eq!(set.scaling_factor(14, 4, 4, 0, 0), 24);
        assert_eq!(set.scaling_factor(15, 4, 4, 0, 0), 24);
        // Unmodified id = 8 defaults to flat 16.
        assert_eq!(set.scaling_factor(8, 3, 3, 0, 0), 16);
    }
}
