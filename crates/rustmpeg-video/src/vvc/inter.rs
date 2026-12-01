// SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
//! Inter prediction for H.266/VVC (ITU-T Rec. H.266 §8.3, §8.5).
//!
//! Algorithms and filter tables derived from VTM 24.0 (`InterpolationFilter.cpp`,
//! `InterPrediction.cpp`, `UnitTools.cpp`, `Buffer.cpp`, `Rom.cpp`, `Mv.h`,
//! BSD-3-Clause, Copyright (c) 2010-2020 ITU/ISO/IEC). See `THIRD_PARTY.md`.
//!
//! Supported tools:
//! - Decoded Picture Buffer (`DecodedPictureBuffer`, `RefFrame`) and Reference
//!   Picture List (`RefPicList`, `L0`/`L1`) construction (§8.3.2).
//! - 1/16-pel internal motion vectors (`Mv`), symmetric rounding right-shift
//!   (`Mv.h:136-148`), storage bit-depth clipping (`[-131072, 131071]`), and
//!   POC distance scaling (`get_dist_scale_factor`, `UnitTools.cpp:1701-1718`).
//! - Spatial/Temporal/HMVP/Pairwise/Zero Merge candidate list construction
//!   (`derive_merge_candidates`, §8.5.2.2–§8.5.2.6).
//! - Merge with Motion Vector Difference (`derive_mmvd_candidate`, §8.5.2.7).
//! - Advanced Motion Vector Prediction (`derive_amvp_candidates`, §8.5.2.8) and
//!   Adaptive Motion Vector Resolution (`AmvrPrecision`, §8.5.2.14).
//! - Fractional sample interpolation: 8-tap luma (`LUMA_FILTER_8TAP`), 8-tap
//!   alternative half-pel luma (`LUMA_ALT_HPEL_FILTER_8TAP`), 6-tap affine luma
//!   (`AFFINE_LUMA_FILTER_8TAP`), 4-tap chroma (`CHROMA_FILTER_4TAP`), and 2-tap
//!   DMVR bilinear (`BILINEAR_FILTER_PREC4`) with 14-bit internal precision (§8.5.6.3).
//! - Bi-Prediction with CU-Level Weights (`BCW_WEIGHTS = [-2, 3, 4, 5, 10]`, §8.5.6.6).
//! - Bi-Directional Optical Flow (`apply_bdof_luma`, §8.5.6.5).
//! - Decoder-Side Motion Vector Refinement (`refine_dmvr_subblock`, §8.5.3).
//! - Subblock 4-param / 6-param Affine Motion Compensation + PROF (§8.5.5).
//! - Combined Inter/Intra Prediction (`apply_ciip_blend`, §8.5.6.7).
//! - Geometric Partitioning Mode (`GpmParams`, `predict_gpm_block`, 64 modes, §8.5.7).
//! - Encoder P/B block motion estimation (`estimate_inter_block`).

use super::hls::VvcRefPicEntry;
use super::hls::VvcRefPicListStruct;
use super::predict::{CHROMA_FILTER_4TAP, Plane};

/// Internal motion vector fractional bit precision (`1/16` luma pel, VTM `TypeDef.h`).
pub const MV_FRACTIONAL_BITS_INTERNAL: i32 = 4;
/// Minimum motion vector component at 18-bit signed storage (`-131072`, VTM `Mv.h`).
pub const MV_MIN_STORAGE: i32 = -(1 << 17);
/// Maximum motion vector component at 18-bit signed storage (`131071`, VTM `Mv.h`).
pub const MV_MAX_STORAGE: i32 = (1 << 17) - 1;
/// Internal interpolation filter bit precision (`14` bits, VTM `InterpolationFilter.h`).
pub const IF_INTERNAL_PREC: i32 = 14;
/// Filter coefficient bit precision (`6` bits, sum = 64, VTM `InterpolationFilter.h`).
pub const IF_FILTER_PREC: i32 = 6;
/// Internal interpolation offset (`1 << (14 - 1) = 8192`, VTM `InterpolationFilter.h`).
pub const IF_INTERNAL_OFFS: i32 = 1 << (IF_INTERNAL_PREC - 1);
/// Default BCW weight index (`2` -> equal weight `4/8`, VTM `CommonDef.h`).
pub const BCW_DEFAULT: u8 = 2;
/// Maximum HMVP history table size (`5`, VTM `CommonDef.h`).
pub const MAX_NUM_HMVP_CANDS: usize = 5;

/// Normative 8-tap luma motion compensation filter table `f_L[frac][0..8]`
/// for 1/16-pel fractional positions `0..16`.
///
/// Normative source: ITU-T Rec. H.266 §8.5.6.3.2 Table 33 (PDF p. 367);
/// VTM `InterpolationFilter.cpp:81-99`.
pub const LUMA_FILTER_8TAP: [[i32; 8]; 16] = [
    [0, 0, 0, 64, 0, 0, 0, 0],
    [0, 1, -3, 63, 4, -2, 1, 0],
    [-1, 2, -5, 62, 8, -3, 1, 0],
    [-1, 3, -8, 60, 13, -4, 1, 0],
    [-1, 4, -10, 58, 17, -5, 1, 0],
    [-1, 4, -11, 52, 26, -8, 3, -1],
    [-1, 3, -9, 47, 31, -10, 4, -1],
    [-1, 4, -11, 45, 34, -10, 4, -1],
    [-1, 4, -11, 40, 40, -11, 4, -1],
    [-1, 4, -10, 34, 45, -11, 4, -1],
    [-1, 4, -10, 31, 47, -9, 3, -1],
    [-1, 3, -8, 26, 52, -11, 4, -1],
    [0, 1, -5, 17, 58, -10, 4, -1],
    [0, 1, -4, 13, 60, -8, 3, -1],
    [0, 1, -3, 8, 62, -5, 2, -1],
    [0, 1, -2, 4, 63, -3, 1, 0],
];

/// Alternative half-pel (`frac == 8`) 8-tap luma interpolation filter.
///
/// Normative source: ITU-T Rec. H.266 §8.5.6.3.2 Table 33;
/// VTM `InterpolationFilter.cpp:187`.
pub const LUMA_ALT_HPEL_FILTER_8TAP: [i32; 8] = [0, 3, 9, 20, 20, 9, 3, 0];

/// Normative 6-tap (padded to 8-tap) affine luma motion compensation filter table.
///
/// Normative source: ITU-T Rec. H.266 §8.5.6.3.2 Table 33;
/// VTM `InterpolationFilter.cpp:57-78`.
pub const AFFINE_LUMA_FILTER_8TAP: [[i32; 8]; 16] = [
    [0, 0, 64, 0, 0, 0, 0, 0],
    [1, -3, 63, 4, -2, 1, 0, 0],
    [1, -5, 62, 8, -3, 1, 0, 0],
    [2, -8, 60, 13, -4, 1, 0, 0],
    [3, -10, 58, 17, -5, 1, 0, 0],
    [3, -11, 52, 26, -8, 2, 0, 0],
    [2, -9, 47, 31, -10, 3, 0, 0],
    [3, -11, 45, 34, -10, 3, 0, 0],
    [3, -11, 40, 40, -11, 3, 0, 0],
    [3, -10, 34, 45, -11, 3, 0, 0],
    [3, -10, 31, 47, -9, 2, 0, 0],
    [2, -8, 26, 52, -11, 3, 0, 0],
    [1, -5, 17, 58, -10, 3, 0, 0],
    [1, -4, 13, 60, -8, 2, 0, 0],
    [1, -3, 8, 62, -5, 1, 0, 0],
    [1, -2, 4, 63, -3, 1, 0, 0],
];

/// 2-tap bilinear interpolation filter table for DMVR initial search (`InterpolationFilter.cpp:298-316`).
pub const BILINEAR_FILTER_PREC4: [[i32; 2]; 16] = [
    [16, 0],
    [15, 1],
    [14, 2],
    [13, 3],
    [12, 4],
    [11, 5],
    [10, 6],
    [9, 7],
    [8, 8],
    [7, 9],
    [6, 10],
    [5, 11],
    [4, 12],
    [3, 13],
    [2, 14],
    [1, 15],
];

/// Bi-prediction with CU-level Weights (BCW) L1 weight table (`Rom.cpp:205`).
///
/// The corresponding L0 weight is `8 - BCW_WEIGHTS[bcw_idx]`.
pub const BCW_WEIGHTS: [i32; 5] = [-2, 3, 4, 5, 10];

/// GPM weight-mask mirror modes (`g_angle2mirror`, `Rom.cpp:712`).
const GEO_NUM_ANGLES_DIV4: usize = 8;

/// GPM weight-mask mirror modes (`g_angle2mirror`, `Rom.cpp:712`).
const GEO_ANGLE_TO_MIRROR: [u8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2,
];

/// Geometric Partitioning Mode (GPM) displacement lookup table `g_dis[32]` (`Rom.cpp:710-711`).
pub const GEO_DIS: [i32; 32] = [
    8, 8, 8, 8, 4, 4, 2, 1, 0, -1, -2, -4, -4, -8, -8, -8, -8, -8, -8, -8, -4, -4, -2, -1, 0, 1, 2,
    4, 4, 8, 8, 8,
];

/// GPM angle-to-mask table `g_angle2mask[32]` (`Rom.cpp:708`).
pub const GEO_ANGLE_TO_MASK: [i8; 32] = [
    0, -1, 1, 2, 3, 4, -1, -1, 5, -1, -1, 4, 3, 2, 1, -1, 0, -1, 1, 2, 3, 4, -1, -1, 5, -1, -1, 4,
    3, 2, 1, -1,
];

/// Motion vector at 1/16-pel luma precision (`Mv.h:76-176`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mv {
    /// Horizontal component in 1/16-pel units.
    pub hor: i32,
    /// Vertical component in 1/16-pel units.
    pub ver: i32,
}

impl Mv {
    /// Zero motion vector.
    pub const ZERO: Self = Self { hor: 0, ver: 0 };

    /// Construct a new motion vector `(hor, ver)` in 1/16-pel units.
    #[inline]
    pub const fn new(hor: i32, ver: i32) -> Self {
        Self { hor, ver }
    }

    /// Construct a motion vector from integer luma pel coordinates.
    #[inline]
    pub const fn from_int_pel(dx: i32, dy: i32) -> Self {
        Self {
            hor: dx << MV_FRACTIONAL_BITS_INTERNAL,
            ver: dy << MV_FRACTIONAL_BITS_INTERNAL,
        }
    }

    /// Symmetric rounding right-shift matching VTM `Mv::operator>>=` (`Mv.h:136-148`).
    #[inline]
    pub fn shr_round(self, shift: u32) -> Self {
        if shift == 0 {
            return self;
        }
        let offset = 1i32 << (shift - 1);
        let h_neg_bias = (!self.hor) >> 31;
        let v_neg_bias = (!self.ver) >> 31;
        Self {
            hor: (self.hor + offset + h_neg_bias) >> shift,
            ver: (self.ver + offset + v_neg_bias) >> shift,
        }
    }

    /// Clip both components to the 18-bit signed storage range `[-131072, 131071]`.
    #[inline]
    pub fn clip_to_storage(self) -> Self {
        Self {
            hor: self.hor.clamp(MV_MIN_STORAGE, MV_MAX_STORAGE),
            ver: self.ver.clamp(MV_MIN_STORAGE, MV_MAX_STORAGE),
        }
    }

    /// Scale this motion vector by a POC distance scale factor (`Mv::getScaledMv`, `Mv.h:170-176`).
    #[inline]
    pub fn scaled(self, scale: i32) -> Self {
        Self::new(scale * self.hor, scale * self.ver)
            .shr_round(8)
            .clip_to_storage()
    }

    /// Add two motion vectors.
    #[inline]
    pub fn add(self, other: Self) -> Self {
        Self {
            hor: self.hor + other.hor,
            ver: self.ver + other.ver,
        }
    }

    /// Subtract `other` from `self`.
    #[inline]
    pub fn sub(self, other: Self) -> Self {
        Self {
            hor: self.hor - other.hor,
            ver: self.ver - other.ver,
        }
    }
}

/// Compute the temporal POC distance scaling factor (`xGetDistScaleFactor`,
/// H.266 §8.5.2.12 Eq. 614–617, VTM `UnitTools.cpp:1701-1718`).
pub fn get_dist_scale_factor(
    curr_poc: i32,
    curr_ref_poc: i32,
    col_poc: i32,
    col_ref_poc: i32,
) -> i32 {
    let diff_poc_d = col_poc - col_ref_poc;
    let diff_poc_b = curr_poc - curr_ref_poc;
    if diff_poc_d == diff_poc_b || diff_poc_d == 0 {
        4096
    } else {
        let td_b = diff_poc_b.clamp(-128, 127);
        let td_d = diff_poc_d.clamp(-128, 127);
        let x = (0x4000 + (td_d / 2).abs()) / td_d;
        ((td_b * x + 32) >> 6).clamp(-4096, 4095)
    }
}

/// Motion vector + reference index pair for one reference list (`MvField`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MvField {
    /// Motion vector in 1/16-pel units.
    pub mv: Mv,
    /// Reference index into the active reference list (`-1` if unused).
    pub ref_idx: i8,
}

impl Default for MvField {
    fn default() -> Self {
        Self {
            mv: Mv::default(),
            ref_idx: -1,
        }
    }
}

impl MvField {
    /// Create a valid `MvField` with `ref_idx >= 0`.
    pub const fn new(mv: Mv, ref_idx: i8) -> Self {
        Self { mv, ref_idx }
    }

    /// Return `true` if this list entry is active (`ref_idx >= 0`).
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.ref_idx >= 0
    }
}

/// Complete motion candidate for one inter PU (Merge, MMVD, or AMVP).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterMergeCand {
    /// Prediction direction bitmask (`1` = L0, `2` = L1, `3` = Bi-pred).
    pub inter_dir: u8,
    /// Motion vector fields for `[L0, L1]`.
    pub mv_field: [MvField; 2],
    /// BCW weight index (`0..5`, default `BCW_DEFAULT = 2`).
    pub bcw_idx: u8,
    /// Whether alternative half-pel interpolation filter is used.
    pub use_alt_hpel_if: bool,
}

impl InterMergeCand {
    /// Construct a unidirectional L0 candidate with reference index `ref_idx`.
    pub fn uni_l0(ref_idx: i8, mv: Mv) -> Self {
        Self {
            inter_dir: 1,
            mv_field: [MvField::new(mv, ref_idx), MvField::default()],
            bcw_idx: BCW_DEFAULT,
            use_alt_hpel_if: false,
        }
    }
}

impl Default for InterMergeCand {
    fn default() -> Self {
        Self {
            inter_dir: 1,
            mv_field: [MvField::new(Mv::default(), 0), MvField::default()],
            bcw_idx: BCW_DEFAULT,
            use_alt_hpel_if: false,
        }
    }
}

/// Per-4x4-block motion field grid stored on each decoded frame for spatial
/// and temporal (TMVP) neighbor lookups.
#[derive(Debug, Clone)]
pub struct MotionFieldGrid {
    /// Width in 4x4 luma units.
    pub cols: usize,
    /// Height in 4x4 luma units.
    pub rows: usize,
    /// Stored motion info (`None` if the 4x4 block was intra-coded).
    pub blocks: Vec<Option<InterMergeCand>>,
}

impl MotionFieldGrid {
    /// Allocate an empty motion grid for a picture of luma dimensions `(width, height)`.
    pub fn new(width: usize, height: usize) -> Self {
        let cols = width.div_ceil(4);
        let rows = height.div_ceil(4);
        Self {
            cols,
            rows,
            blocks: vec![None; cols * rows],
        }
    }

    /// Look up the motion candidate at luma sample position `(x, y)`.
    pub fn get_at_luma(&self, x: usize, y: usize) -> Option<InterMergeCand> {
        let gx = x >> 2;
        let gy = y >> 2;
        if gx < self.cols && gy < self.rows {
            self.blocks[gy * self.cols + gx]
        } else {
            None
        }
    }

    /// Fill a luma region with a single candidate (alias of `fill_region`).
    pub fn fill_block(&mut self, bx: usize, by: usize, w: usize, h: usize, cand: InterMergeCand) {
        self.fill_region(bx, by, w, h, Some(cand));
    }

    /// Fill a luma region `(bx, by, w, h)` with `cand`.
    pub fn fill_region(
        &mut self,
        bx: usize,
        by: usize,
        w: usize,
        h: usize,
        cand: Option<InterMergeCand>,
    ) {
        let x0 = bx >> 2;
        let y0 = by >> 2;
        let x1 = ((bx + w).div_ceil(4)).min(self.cols);
        let y1 = ((by + h).div_ceil(4)).min(self.rows);
        for gy in y0..y1 {
            for gx in x0..x1 {
                self.blocks[gy * self.cols + gx] = cand;
            }
        }
    }
}

impl core::ops::Add for Mv {
    type Output = Mv;
    fn add(self, rhs: Mv) -> Mv {
        Mv::new(self.hor + rhs.hor, self.ver + rhs.ver)
    }
}

impl core::ops::Sub for Mv {
    type Output = Mv;
    fn sub(self, rhs: Mv) -> Mv {
        Mv::new(self.hor - rhs.hor, self.ver - rhs.ver)
    }
}

/// Reconstructed reference picture stored in the Decoded Picture Buffer (DPB).
#[derive(Debug, Clone)]
pub struct RefFrame {
    /// Picture Order Count (POC).
    pub poc: i32,
    /// Whether this picture is marked as a long-term reference picture.
    pub is_long_term: bool,
    /// Reconstructed luma plane.
    pub y: Plane,
    /// Reconstructed Cb plane.
    pub u: Plane,
    /// Reconstructed Cr plane.
    pub v: Plane,
    /// Reference list POCs (`[L0, L1]`) used when this frame was decoded (for TMVP scaling).
    pub ref_pocs: [Vec<i32>; 2],
    /// 4x4 motion vector grid for TMVP collocated lookups.
    pub mv_grid: MotionFieldGrid,
}

impl RefFrame {
    /// Construct a new reference frame from reconstructed Y, Cb, Cr planes.
    pub fn new(poc: i32, y: Plane, u: Plane, v: Plane) -> Self {
        let mv_grid = MotionFieldGrid::new(y.width, y.height);
        Self {
            poc,
            is_long_term: false,
            y,
            u,
            v,
            ref_pocs: [Vec::new(), Vec::new()],
            mv_grid,
        }
    }

    /// Construct a reference frame with explicit long-term flag and motion grid.
    pub fn from_planes(
        poc: i32,
        is_long_term: bool,
        y: Plane,
        u: Plane,
        v: Plane,
        mv_grid: MotionFieldGrid,
    ) -> Self {
        Self {
            poc,
            is_long_term,
            y,
            u,
            v,
            ref_pocs: [Vec::new(), Vec::new()],
            mv_grid,
        }
    }
}

/// Decoded Picture Buffer (DPB) managing active reference pictures and constructing
/// `RefPicList0` and `RefPicList1` per H.266 §8.3.2.
#[derive(Debug, Clone, Default)]
pub struct DecodedPictureBuffer {
    /// Stored reference frames ordered by insertion/POC.
    pub frames: Vec<RefFrame>,
    /// Maximum capacity of the DPB.
    pub max_size: usize,
}

impl DecodedPictureBuffer {
    /// Create a DPB with capacity `max_size`.
    pub fn new(max_size: usize) -> Self {
        Self {
            frames: Vec::new(),
            max_size: max_size.max(1),
        }
    }

    /// Insert or replace a reference frame in the DPB.
    pub fn insert(&mut self, frame: RefFrame) {
        if let Some(pos) = self.frames.iter().position(|f| f.poc == frame.poc) {
            self.frames[pos] = frame;
            return;
        }
        if self.frames.len() >= self.max_size {
            self.frames.remove(0);
        }
        self.frames.push(frame);
    }

    /// Whether the DPB holds no pictures.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Remove all pictures from the DPB.
    pub fn clear(&mut self) {
        self.frames.clear();
    }

    /// Build the default `RefPicList0`/`RefPicList1` for a P-slice from the DPB
    /// (most recent short-term picture in L0, empty L1).
    pub fn build_ref_lists(&self, _curr_poc: i32) -> (Vec<&RefFrame>, Vec<&RefFrame>) {
        let l0: Vec<&RefFrame> = self.frames.last().into_iter().collect();
        (l0, Vec::new())
    }

    /// Find a reference frame by exact POC.
    pub fn find_by_poc(&self, poc: i32) -> Option<&RefFrame> {
        self.frames.iter().find(|f| f.poc == poc)
    }

    /// Build active reference picture list (`L0` or `L1`) from a `VvcRefPicListStruct`
    /// and current picture `curr_poc` (H.266 §8.3.2 Eq. 29).
    pub fn build_ref_list(&self, curr_poc: i32, rpls: &VvcRefPicListStruct) -> Vec<&RefFrame> {
        let mut list = Vec::new();
        let mut poc_base = curr_poc;
        for entry in &rpls.entries {
            match entry {
                VvcRefPicEntry::ShortTerm { delta_poc } => {
                    let target_poc = poc_base + *delta_poc;
                    poc_base = target_poc;
                    if let Some(f) = self.find_by_poc(target_poc) {
                        list.push(f);
                    } else if let Some(fallback) = self.frames.last() {
                        list.push(fallback);
                    }
                }
                VvcRefPicEntry::LongTerm { .. } => {
                    if let Some(f) = self.frames.iter().find(|f| f.is_long_term) {
                        list.push(f);
                    } else if let Some(fallback) = self.frames.last() {
                        list.push(fallback);
                    }
                }
            }
        }
        if list.is_empty() {
            if let Some(last) = self.frames.last() {
                list.push(last);
            }
        }
        list
    }
}

/// Native-depth reconstructed picture for the general coding tree. Shared
/// ownership keeps RPL and collocated-picture views from copying sample planes.
/// H.266 §8.3.2–3: reference pictures contain the filtered reconstruction.
#[derive(Debug)]
pub(crate) struct GeneralRefFrame {
    pub poc: i32,
    pub is_long_term: std::sync::atomic::AtomicBool,
    pub y: Plane16,
    pub u: Plane16,
    pub v: Plane16,
    pub ref_pocs: [Vec<i32>; 2],
    pub mv_grid: MotionFieldGrid,
}

pub(crate) type GeneralRef = std::sync::Arc<GeneralRefFrame>;

/// Private native-depth DPB; the public 8-bit subset API remains unchanged.
#[derive(Debug)]
pub(crate) struct GeneralDpb {
    frames: Vec<GeneralRef>,
    max_size: usize,
}

impl GeneralDpb {
    pub(crate) fn new(max_size: usize) -> Self {
        Self {
            frames: Vec::new(),
            max_size: max_size.max(1),
        }
    }

    pub(crate) fn set_capacity(&mut self, max_size: usize) {
        self.max_size = max_size.max(1);
    }

    pub(crate) fn clear(&mut self) {
        self.frames.clear();
    }

    fn insert(&mut self, frame: GeneralRefFrame) -> Result<(), super::VvcError> {
        let frame = std::sync::Arc::new(frame);
        if let Some(index) = self.frames.iter().position(|f| f.poc == frame.poc) {
            self.frames[index] = frame;
            return Ok(());
        }
        if self.frames.len() >= self.max_size {
            return Err(super::VvcError::Bitstream(
                "reference DPB capacity exceeded".into(),
            ));
        }
        self.frames.push(frame);
        Ok(())
    }

    /// H.266 §8.3.3: keep every short-term reference named by either complete
    /// RPL, including inactive entries. Output pictures are stored separately.
    /// Apply the marking after successful reconstruction, since the current
    /// picture already holds immutable views of all its active references.
    fn resolve_lt_poc(
        &self,
        curr_poc: i32,
        poc_lsb_bits: u8,
        poc_lsb: u32,
        delta_poc_msb_cycle: Option<u32>,
    ) -> Option<i32> {
        let max_poc_lsb = 1i64 << poc_lsb_bits.clamp(4, 16);
        let lsb = i64::from(poc_lsb) & (max_poc_lsb - 1);
        if let Some(cycle) = delta_poc_msb_cycle {
            let cp = i64::from(curr_poc);
            let curr_msb = cp - (cp & (max_poc_lsb - 1));
            let full = curr_msb - i64::from(cycle) * max_poc_lsb + lsb;
            i32::try_from(full).ok()
        } else {
            // H.266 §8.3.2: without MSB cycle, match by POC LSB against LTRP first, then STRP.
            self.frames
                .iter()
                .rev()
                .find(|f| {
                    f.is_long_term.load(std::sync::atomic::Ordering::Relaxed)
                        && (i64::from(f.poc) & (max_poc_lsb - 1)) == lsb
                })
                .or_else(|| {
                    self.frames
                        .iter()
                        .rev()
                        .find(|f| (i64::from(f.poc) & (max_poc_lsb - 1)) == lsb)
                })
                .map(|f| f.poc)
        }
    }

    /// H.266 §8.3.2–3: keep every short-term and long-term reference named by
    /// either complete RPL, updating `is_long_term` flags per §8.3.2.
    pub(crate) fn finish_picture(
        &mut self,
        curr_poc: i32,
        poc_lsb_bits: u8,
        rpls: &[VvcRefPicListStruct; 2],
        frame: Option<GeneralRefFrame>,
    ) -> Result<(), super::VvcError> {
        let mut retained = Vec::new();
        let mut long_term_pocs = Vec::new();
        for rpl in rpls {
            let mut st_poc = curr_poc;
            for entry in &rpl.entries {
                match *entry {
                    VvcRefPicEntry::ShortTerm { delta_poc } => {
                        st_poc = st_poc.checked_add(delta_poc).ok_or_else(|| {
                            super::VvcError::Bitstream("reference POC overflow".into())
                        })?;
                        retained.push(st_poc);
                    }
                    VvcRefPicEntry::LongTerm {
                        poc_lsb,
                        delta_poc_msb_cycle,
                    } => {
                        if let Some(lt_poc) = self.resolve_lt_poc(
                            curr_poc,
                            poc_lsb_bits,
                            poc_lsb,
                            delta_poc_msb_cycle,
                        ) {
                            retained.push(lt_poc);
                            long_term_pocs.push(lt_poc);
                        }
                    }
                }
            }
        }
        let count = self
            .frames
            .iter()
            .filter(|f| retained.contains(&f.poc))
            .count();
        let extra = usize::from(frame.as_ref().is_some_and(|f| {
            !self
                .frames
                .iter()
                .any(|old| old.poc == f.poc && retained.contains(&old.poc))
        }));
        if count + extra > self.max_size {
            return Err(super::VvcError::Bitstream(
                "reference DPB capacity exceeded".into(),
            ));
        }
        self.frames.retain(|f| retained.contains(&f.poc));
        for f in &self.frames {
            f.is_long_term.store(
                long_term_pocs.contains(&f.poc),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        if let Some(frame) = frame {
            self.insert(frame)?;
        }
        Ok(())
    }

    /// H.266 §8.3.2 Eq. (209)–(212): resolve active STRP and LTRP entries.
    pub(crate) fn active_list(
        &self,
        curr_poc: i32,
        poc_lsb_bits: u8,
        rpl: &VvcRefPicListStruct,
        active: u8,
    ) -> Result<Vec<GeneralRef>, super::VvcError> {
        let active = usize::from(active);
        if active > rpl.entries.len() {
            return Err(super::VvcError::Bitstream(
                "active reference count exceeds RPL".into(),
            ));
        }
        let mut list = Vec::with_capacity(active);
        let mut base = curr_poc;
        for entry in rpl.entries.iter().take(active) {
            let target_poc = match *entry {
                VvcRefPicEntry::ShortTerm { delta_poc } => {
                    base = base.checked_add(delta_poc).ok_or_else(|| {
                        super::VvcError::Bitstream("reference POC overflow".into())
                    })?;
                    base
                }
                VvcRefPicEntry::LongTerm {
                    poc_lsb,
                    delta_poc_msb_cycle,
                } => self
                    .resolve_lt_poc(curr_poc, poc_lsb_bits, poc_lsb, delta_poc_msb_cycle)
                    .ok_or_else(|| {
                        super::VvcError::Bitstream(format!(
                            "missing active long-term reference poc_lsb={poc_lsb} (current POC {curr_poc})"
                        ))
                    })?,
            };
            let frame = self
                .frames
                .iter()
                .find(|frame| frame.poc == target_poc)
                .ok_or_else(|| {
                    super::VvcError::Bitstream(format!(
                        "missing active reference POC {target_poc} (current POC {curr_poc})"
                    ))
                })?;
            list.push(std::sync::Arc::clone(frame));
        }
        Ok(list)
    }
}

/// History-based Motion Vector Prediction (HMVP) FIFO table (H.266 §8.5.2.6).
#[derive(Debug, Clone, Default)]
pub struct HmvpTable {
    /// Up to `MAX_NUM_HMVP_CANDS = 5` motion candidates.
    pub cands: Vec<InterMergeCand>,
}

impl HmvpTable {
    /// Create an empty HMVP table.
    pub fn new() -> Self {
        Self { cands: Vec::new() }
    }

    /// Reset the HMVP table at the start of a CTU row or slice.
    pub fn reset(&mut self) {
        self.cands.clear();
    }

    /// Add a motion candidate to the HMVP FIFO table with identical-candidate pruning.
    pub fn push(&mut self, cand: InterMergeCand) {
        if let Some(pos) = self
            .cands
            .iter()
            .position(|c| c.mv_field == cand.mv_field && c.inter_dir == cand.inter_dir)
        {
            self.cands.remove(pos);
        } else if self.cands.len() >= MAX_NUM_HMVP_CANDS {
            self.cands.remove(0);
        }
        self.cands.push(cand);
    }
}

/// Derive the regular inter Merge candidate list of length `max_num_merge_cand` (up to 6).
///
/// Order:
/// 1. Spatial `B1` (above-right-most at `(bx + w - 1, by - 1)`),
/// 2. Spatial `A1` (left-bottom-most at `(bx - 1, by + h - 1)`),
/// 3. Spatial `B0` (above-right at `(bx + w, by - 1)`),
/// 4. Spatial `A0` (below-left at `(bx - 1, by + h)`),
/// 5. Spatial `B2` (above-left at `(bx - 1, by - 1)` if `< 4` spatial candidates so far),
/// 6. Temporal collocated `Col` (if provided),
/// 7. HMVP table candidates (latest to oldest, compared against `A1` and `B1`),
/// 8. Pairwise average of candidates `0` and `1`,
/// 9. Zero motion vectors (`ref_idx` 0..num_ref).
///
/// Normative source: ITU-T Rec. H.266 §8.5.2.2–§8.5.2.6 (PDF pp. 284–294);
/// VTM `UnitTools.cpp:1059-1699` (`PU::getInterMergeCandidates`).
#[allow(clippy::too_many_arguments)]
pub fn derive_merge_candidates(
    grid: &MotionFieldGrid,
    hmvp: &HmvpTable,
    col_cand: Option<InterMergeCand>,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    is_b_slice: bool,
    max_num_merge_cand: usize,
) -> Vec<InterMergeCand> {
    let max_cands = max_num_merge_cand.clamp(1, 6);
    let mut list: Vec<InterMergeCand> = Vec::with_capacity(max_cands);

    let b1 = if by > 0 {
        grid.get_at_luma(bx + w - 1, by - 1)
    } else {
        None
    };
    let a1 = if bx > 0 {
        grid.get_at_luma(bx - 1, by + h - 1)
    } else {
        None
    };
    let b0 = if by > 0 {
        grid.get_at_luma(bx + w, by - 1)
    } else {
        None
    };
    let a0 = if bx > 0 {
        grid.get_at_luma(bx - 1, by + h)
    } else {
        None
    };
    let b2 = if bx > 0 && by > 0 {
        grid.get_at_luma(bx - 1, by - 1)
    } else {
        None
    };

    if let Some(c_b1) = b1 {
        list.push(c_b1);
    }
    if list.len() < max_cands {
        if let Some(c_a1) = a1 {
            if b1.map_or(true, |b| b.mv_field != c_a1.mv_field) {
                list.push(c_a1);
            }
        }
    }
    if list.len() < max_cands {
        if let Some(c_b0) = b0 {
            if b1.map_or(true, |b| b.mv_field != c_b0.mv_field) {
                list.push(c_b0);
            }
        }
    }
    if list.len() < max_cands {
        if let Some(c_a0) = a0 {
            if a1.map_or(true, |a| a.mv_field != c_a0.mv_field) {
                list.push(c_a0);
            }
        }
    }
    if list.len() < 4 && list.len() < max_cands {
        if let Some(c_b2) = b2 {
            let diff_a1 = a1.map_or(true, |a| a.mv_field != c_b2.mv_field);
            let diff_b1 = b1.map_or(true, |b| b.mv_field != c_b2.mv_field);
            if diff_a1 && diff_b1 {
                list.push(c_b2);
            }
        }
    }

    if list.len() < max_cands {
        if let Some(col) = col_cand {
            list.push(col);
        }
    }

    // HMVP candidates (reverse order from newest to oldest).
    for h_cand in hmvp.cands.iter().rev() {
        if list.len() >= max_cands.saturating_sub(1) {
            break;
        }
        let dup_a1 = a1.is_some_and(|a| a.mv_field == h_cand.mv_field);
        let dup_b1 = b1.is_some_and(|b| b.mv_field == h_cand.mv_field);
        if !dup_a1 && !dup_b1 {
            list.push(*h_cand);
        }
    }

    // Pairwise average candidate between list[0] and list[1] (`UnitTools.cpp:1590-1652`).
    if list.len() >= 2 && list.len() < max_cands {
        let c0 = list[0];
        let c1 = list[1];
        let mut avg = InterMergeCand {
            inter_dir: 0,
            mv_field: [MvField::default(), MvField::default()],
            bcw_idx: BCW_DEFAULT,
            use_alt_hpel_if: c0.use_alt_hpel_if && c1.use_alt_hpel_if,
        };
        for l in 0..if is_b_slice { 2 } else { 1 } {
            let f0 = c0.mv_field[l];
            let f1 = c1.mv_field[l];
            if f0.is_valid() && f1.is_valid() {
                let sum_mv = Mv::new(f0.mv.hor + f1.mv.hor, f0.mv.ver + f1.mv.ver).shr_round(1);
                avg.mv_field[l] = MvField::new(sum_mv, f0.ref_idx);
                avg.inter_dir |= (l as u8) + 1;
            } else if f0.is_valid() {
                avg.mv_field[l] = f0;
                avg.inter_dir |= (l as u8) + 1;
            } else if f1.is_valid() {
                avg.mv_field[l] = f1;
                avg.inter_dir |= (l as u8) + 1;
            }
        }
        if avg.inter_dir != 0 {
            list.push(avg);
        }
    }

    // Zero MV padding (`UnitTools.cpp:1656-1695`).
    let mut zero_idx = 0i8;
    while list.len() < max_cands {
        let mv0 = MvField::new(Mv::default(), zero_idx.min(0));
        let mv1 = if is_b_slice {
            MvField::new(Mv::default(), zero_idx.min(0))
        } else {
            MvField::default()
        };
        list.push(InterMergeCand {
            inter_dir: if is_b_slice { 3 } else { 1 },
            mv_field: [mv0, mv1],
            bcw_idx: BCW_DEFAULT,
            use_alt_hpel_if: false,
        });
        zero_idx = zero_idx.saturating_add(1);
    }

    list
}

/// Derive a Merge with Motion Vector Difference (MMVD) candidate from a base
/// Merge candidate (`base_idx` in `0..=1`), distance step (`step` in `0..8`),
/// and direction (`dir` in `0..4`: `+x`, `-x`, `+y`, `-y`).
///
/// Normative source: ITU-T Rec. H.266 §8.5.2.7 (PDF pp. 295–297);
/// VTM `InterPrediction.cpp:2411-2618` (`getMmvdDeltaMv`, `setMmvdMergeCandiInfo`).
#[allow(clippy::too_many_arguments)]
pub fn derive_mmvd_candidate(
    merge_list: &[InterMergeCand],
    base_idx: usize,
    step: u8,
    dir: u8,
    dis_frac_mmvd: bool,
    curr_poc: i32,
    ref_poc_l0: Option<i32>,
    ref_poc_l1: Option<i32>,
) -> InterMergeCand {
    let base = merge_list.get(base_idx).copied().unwrap_or_default();
    let mut offset = 1i32 << (step.min(7) + 2); // 1/4-pel base in 1/16-pel units = 4
    if dis_frac_mmvd {
        offset <<= 2;
    }
    let d_mv = match dir & 3 {
        0 => Mv::new(offset, 0),
        1 => Mv::new(-offset, 0),
        2 => Mv::new(0, offset),
        _ => Mv::new(0, -offset),
    };

    let mut delta0 = Mv::default();
    let mut delta1 = Mv::default();
    let has_l0 = base.mv_field[0].is_valid();
    let has_l1 = base.mv_field[1].is_valid();
    // Eq. (567)–(568), (577)–(578): MMVD scales a difference with
    // ties toward zero, unlike Mv::shr_round's ties away from zero.
    let scale_delta = |mv: Mv, scale: i32| {
        let component = |v: i32| {
            let product = v * scale;
            ((product + 128 - i32::from(product >= 0)) >> 8).clamp(MV_MIN_STORAGE, MV_MAX_STORAGE)
        };
        Mv::new(component(mv.hor), component(mv.ver))
    };

    if has_l0 && has_l1 {
        let poc0 = ref_poc_l0.unwrap_or(curr_poc - 1);
        let poc1 = ref_poc_l1.unwrap_or(curr_poc + 1);
        if (poc0 - curr_poc) == (poc1 - curr_poc) {
            delta0 = d_mv;
            delta1 = d_mv;
        } else if (poc1 - curr_poc).abs() > (poc0 - curr_poc).abs() {
            delta1 = d_mv;
            let scale = get_dist_scale_factor(curr_poc, poc0, curr_poc, poc1);
            delta0 = scale_delta(delta1, scale);
        } else {
            delta0 = d_mv;
            let scale = get_dist_scale_factor(curr_poc, poc1, curr_poc, poc0);
            delta1 = scale_delta(delta0, scale);
        }
    } else if has_l0 {
        delta0 = d_mv;
    } else if has_l1 {
        delta1 = d_mv;
    }

    let mut out = base;
    if has_l0 {
        out.mv_field[0].mv = out.mv_field[0].mv.add(delta0).clip_to_storage();
    }
    if has_l1 {
        out.mv_field[1].mv = out.mv_field[1].mv.add(delta1).clip_to_storage();
    }
    out
}

/// Adaptive Motion Vector Resolution (AMVR) precision mode (H.266 §8.5.2.14, VTM `Mv.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AmvrPrecision {
    /// Default 1/4-pel MVD precision (`shift = 2` from 1/16-pel).
    #[default]
    QuarterPel,
    /// Alternative 1/2-pel MVD precision (`shift = 3`, enables `LUMA_ALT_HPEL_FILTER_8TAP`).
    HalfPel,
    /// Integer 1-pel MVD precision (`shift = 4`).
    FullPel,
    /// Coarse 4-pel MVD precision (`shift = 6`).
    FourPel,
}

impl AmvrPrecision {
    /// Return the left-shift from coded MVD units to internal 1/16-pel MV units.
    #[inline]
    pub const fn internal_shift(self) -> u32 {
        match self {
            Self::QuarterPel => 2,
            Self::HalfPel => 3,
            Self::FullPel => 4,
            Self::FourPel => 6,
        }
    }
}

/// Derive the 2-entry AMVP motion vector predictor candidate list for reference list
/// `list_idx` (`0` = L0, `1` = L1) and reference index `ref_idx`.
///
/// Normative source: ITU-T Rec. H.266 §8.5.2.8 (PDF pp. 297–302);
/// VTM `UnitTools.cpp:2084-2248` (`PU::fillMvpCand`).
pub fn derive_amvp_candidates(
    grid: &MotionFieldGrid,
    hmvp: &HmvpTable,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    list_idx: usize,
    ref_idx: i8,
    amvr: AmvrPrecision,
) -> [Mv; 2] {
    let shift = amvr.internal_shift();
    let round_mv = |mv: Mv| -> Mv {
        let r = mv.shr_round(shift);
        Mv::new(r.hor << shift, r.ver << shift).clip_to_storage()
    };

    let mut cands: Vec<Mv> = Vec::with_capacity(2);

    // 1. Left spatial candidate (A0 at (bx - 1, by + h), then A1 at (bx - 1, by + h - 1)).
    if bx > 0 {
        for &(nx, ny) in &[(bx - 1, by + h), (bx - 1, by + h - 1)] {
            if let Some(mi) = grid.get_at_luma(nx, ny) {
                if mi.mv_field[list_idx].ref_idx == ref_idx {
                    cands.push(round_mv(mi.mv_field[list_idx].mv));
                    break;
                }
            }
        }
    }

    // 2. Above spatial candidate (B0, B1, B2).
    if by > 0 {
        let mut above_coords = vec![(bx + w, by - 1), (bx + w - 1, by - 1)];
        if bx > 0 {
            above_coords.push((bx - 1, by - 1));
        }
        for (nx, ny) in above_coords {
            if let Some(mi) = grid.get_at_luma(nx, ny) {
                if mi.mv_field[list_idx].ref_idx == ref_idx {
                    let mv = round_mv(mi.mv_field[list_idx].mv);
                    if cands.first().copied() != Some(mv) {
                        cands.push(mv);
                    }
                    break;
                }
            }
        }
    }

    // 3. HMVP candidates matching `ref_idx`.
    if cands.len() < 2 {
        for h_cand in hmvp.cands.iter().rev() {
            if h_cand.mv_field[list_idx].ref_idx == ref_idx {
                let mv = round_mv(h_cand.mv_field[list_idx].mv);
                if !cands.contains(&mv) {
                    cands.push(mv);
                    if cands.len() == 2 {
                        break;
                    }
                }
            }
        }
    }

    while cands.len() < 2 {
        cands.push(Mv::default());
    }
    [cands[0], cands[1]]
}

#[inline]
fn sample_clamped(plane: &Plane, x: isize, y: isize) -> i32 {
    let cx = x.clamp(0, plane.width as isize - 1) as usize;
    let cy = y.clamp(0, plane.height as isize - 1) as usize;
    i32::from(plane.get(cx, cy))
}

/// Perform luma fractional-sample interpolation at 1/16-pel precision producing
/// either final clipped 8-bit samples (`bi == false`) or 14-bit signed intermediate
/// samples (`bi == true`, shifted by `-IF_INTERNAL_OFFS`, matching VTM `InterpolationFilter.cpp:379-614`).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_luma_block(
    ref_plane: &Plane,
    bx: isize,
    by: isize,
    w: usize,
    h: usize,
    mv: Mv,
    bi: bool,
    use_alt_hpel: bool,
    use_affine_filter: bool,
) -> Vec<i32> {
    let int_x = bx + ((mv.hor >> 4) as isize);
    let int_y = by + ((mv.ver >> 4) as isize);
    let frac_x = (mv.hor & 15) as usize;
    let frac_y = (mv.ver & 15) as usize;

    let head_room = IF_INTERNAL_PREC - 8; // 6 for 8-bit video
    let get_coeffs = |frac: usize| -> &[i32; 8] {
        if use_affine_filter {
            &AFFINE_LUMA_FILTER_8TAP[frac]
        } else if use_alt_hpel && frac == 8 {
            &LUMA_ALT_HPEL_FILTER_8TAP
        } else {
            &LUMA_FILTER_8TAP[frac]
        }
    };

    let tap_start: isize = if use_affine_filter { -2 } else { -3 };
    let mut out = vec![0i32; w * h];

    if frac_x == 0 && frac_y == 0 {
        for y in 0..h {
            for x in 0..w {
                let s = sample_clamped(ref_plane, int_x + x as isize, int_y + y as isize);
                out[y * w + x] = if bi {
                    (s << head_room) - IF_INTERNAL_OFFS
                } else {
                    s
                };
            }
        }
        return out;
    }

    if frac_y == 0 {
        let c = get_coeffs(frac_x);
        let shift = if bi {
            IF_FILTER_PREC - head_room
        } else {
            IF_FILTER_PREC
        };
        let offset = if bi {
            -IF_INTERNAL_OFFS << shift
        } else {
            1 << (shift - 1)
        };
        for y in 0..h {
            let py = int_y + y as isize;
            for x in 0..w {
                let px = int_x + x as isize;
                let mut sum = 0i32;
                for k in 0..8 {
                    let tap_x = if use_affine_filter {
                        px + tap_start + k as isize - 1
                    } else {
                        px + tap_start + k as isize
                    };
                    sum += sample_clamped(ref_plane, tap_x, py) * c[k];
                }
                let val = (sum + offset) >> shift;
                out[y * w + x] = if bi { val } else { val.clamp(0, 255) };
            }
        }
        return out;
    }

    if frac_x == 0 {
        let c = get_coeffs(frac_y);
        let shift = if bi {
            IF_FILTER_PREC - head_room
        } else {
            IF_FILTER_PREC
        };
        let offset = if bi {
            -IF_INTERNAL_OFFS << shift
        } else {
            1 << (shift - 1)
        };
        for y in 0..h {
            let py = int_y + y as isize;
            for x in 0..w {
                let px = int_x + x as isize;
                let mut sum = 0i32;
                for k in 0..8 {
                    let tap_y = if use_affine_filter {
                        py + tap_start + k as isize - 1
                    } else {
                        py + tap_start + k as isize
                    };
                    sum += sample_clamped(ref_plane, px, tap_y) * c[k];
                }
                let val = (sum + offset) >> shift;
                out[y * w + x] = if bi { val } else { val.clamp(0, 255) };
            }
        }
        return out;
    }

    // 2D separable filtering: horizontal pass into `tmp` (height + 7 rows), then vertical pass.
    let cx = get_coeffs(frac_x);
    let cy = get_coeffs(frac_y);
    let ext_h = h + 7;
    let mut tmp = vec![0i32; w * ext_h];
    let shift1 = IF_FILTER_PREC - head_room; // 0 for 8-bit
    let offset1 = -IF_INTERNAL_OFFS << shift1;

    for y in 0..ext_h {
        let py = int_y - 3 + y as isize;
        for x in 0..w {
            let px = int_x + x as isize;
            let mut sum = 0i32;
            for k in 0..8 {
                let tap_x = if use_affine_filter {
                    px + tap_start + k as isize - 1
                } else {
                    px + tap_start + k as isize
                };
                sum += sample_clamped(ref_plane, tap_x, py) * cx[k];
            }
            tmp[y * w + x] = (sum + offset1) >> shift1;
        }
    }

    let shift2 = if bi {
        IF_FILTER_PREC
    } else {
        IF_FILTER_PREC + head_room
    };
    let offset2 = if bi {
        0
    } else {
        (1 << (shift2 - 1)) + (IF_INTERNAL_OFFS << IF_FILTER_PREC)
    };

    for y in 0..h {
        for x in 0..w {
            let mut sum = 0i32;
            for k in 0..8 {
                sum += tmp[(y + k) * w + x] * cy[k];
            }
            let val = (sum + offset2) >> shift2;
            out[y * w + x] = if bi { val } else { val.clamp(0, 255) };
        }
    }
    out
}

/// Perform 4:2:0 chroma fractional-sample interpolation at 1/32-pel precision
/// using the 4-tap `CHROMA_FILTER_4TAP` filter (`InterPrediction.cpp:708-766`).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_chroma_block_420(
    ref_plane: &Plane,
    cx: isize,
    cy: isize,
    cw: usize,
    ch: usize,
    luma_mv: Mv,
    bi: bool,
) -> Vec<i32> {
    interpolate_chroma_block_420_dmvr(ref_plane, cx, cy, cw, ch, luma_mv, bi, None)
}

/// H.266 §8.5.6.3.1 and §8.5.6.3.4, Eq. (944)–(945): DMVR
/// bounds chroma reference taps to the original motion-vector subblock,
/// extended by one sample above/left and two below/right.
fn chroma_dmvr_tap_bounds(
    cx: isize,
    cy: isize,
    cw: usize,
    ch: usize,
    base_mv: Option<Mv>,
    sub_width: usize,
    sub_height: usize,
) -> impl Fn(isize, isize) -> (isize, isize) {
    let origin = base_mv.map(|mv| {
        (
            cx + ((mv.hor * 2 / sub_width as i32) >> 5) as isize,
            cy + ((mv.ver * 2 / sub_height as i32) >> 5) as isize,
        )
    });
    move |x, y| match origin {
        Some((bx, by)) => (
            x.clamp(bx - 1, bx + cw as isize + 1),
            y.clamp(by - 1, by + ch as isize + 1),
        ),
        None => (x, y),
    }
}

#[allow(clippy::too_many_arguments)]
fn interpolate_chroma_block_420_dmvr(
    ref_plane: &Plane,
    cx: isize,
    cy: isize,
    cw: usize,
    ch: usize,
    luma_mv: Mv,
    bi: bool,
    base_mv: Option<Mv>,
) -> Vec<i32> {
    let bound = chroma_dmvr_tap_bounds(cx, cy, cw, ch, base_mv, 2, 2);
    let get_p = |x, y| {
        let (x, y) = bound(x, y);
        sample_clamped(ref_plane, x, y)
    };
    let int_x = cx + ((luma_mv.hor >> 5) as isize);
    let int_y = cy + ((luma_mv.ver >> 5) as isize);
    let frac_x = (luma_mv.hor & 31) as usize;
    let frac_y = (luma_mv.ver & 31) as usize;

    let head_room = IF_INTERNAL_PREC - 8; // 6
    let mut out = vec![0i32; cw * ch];

    if frac_x == 0 && frac_y == 0 {
        for y in 0..ch {
            for x in 0..cw {
                let s = get_p(int_x + x as isize, int_y + y as isize);
                out[y * cw + x] = if bi {
                    (s << head_room) - IF_INTERNAL_OFFS
                } else {
                    s
                };
            }
        }
        return out;
    }

    if frac_y == 0 {
        let c = &CHROMA_FILTER_4TAP[frac_x];
        let shift = if bi {
            IF_FILTER_PREC - head_room
        } else {
            IF_FILTER_PREC
        };
        let offset = if bi {
            -IF_INTERNAL_OFFS << shift
        } else {
            1 << (shift - 1)
        };
        for y in 0..ch {
            let py = int_y + y as isize;
            for x in 0..cw {
                let px = int_x + x as isize;
                let mut sum = 0i32;
                for k in 0..4 {
                    sum += get_p(px - 1 + k as isize, py) * c[k];
                }
                let val = (sum + offset) >> shift;
                out[y * cw + x] = if bi { val } else { val.clamp(0, 255) };
            }
        }
        return out;
    }

    if frac_x == 0 {
        let c = &CHROMA_FILTER_4TAP[frac_y];
        let shift = if bi {
            IF_FILTER_PREC - head_room
        } else {
            IF_FILTER_PREC
        };
        let offset = if bi {
            -IF_INTERNAL_OFFS << shift
        } else {
            1 << (shift - 1)
        };
        for y in 0..ch {
            let py = int_y + y as isize;
            for x in 0..cw {
                let px = int_x + x as isize;
                let mut sum = 0i32;
                for k in 0..4 {
                    sum += get_p(px, py - 1 + k as isize) * c[k];
                }
                let val = (sum + offset) >> shift;
                out[y * cw + x] = if bi { val } else { val.clamp(0, 255) };
            }
        }
        return out;
    }

    let cx_f = &CHROMA_FILTER_4TAP[frac_x];
    let cy_f = &CHROMA_FILTER_4TAP[frac_y];
    let ext_h = ch + 3;
    let mut tmp = vec![0i32; cw * ext_h];
    let shift1 = IF_FILTER_PREC - head_room;
    let offset1 = -IF_INTERNAL_OFFS << shift1;

    for y in 0..ext_h {
        let py = int_y - 1 + y as isize;
        for x in 0..cw {
            let px = int_x + x as isize;
            let mut sum = 0i32;
            for k in 0..4 {
                sum += get_p(px - 1 + k as isize, py) * cx_f[k];
            }
            tmp[y * cw + x] = (sum + offset1) >> shift1;
        }
    }

    let shift2 = if bi {
        IF_FILTER_PREC
    } else {
        IF_FILTER_PREC + head_room
    };
    let offset2 = if bi {
        0
    } else {
        (1 << (shift2 - 1)) + (IF_INTERNAL_OFFS << IF_FILTER_PREC)
    };

    for y in 0..ch {
        for x in 0..cw {
            let mut sum = 0i32;
            for k in 0..4 {
                sum += tmp[(y + k) * cw + x] * cy_f[k];
            }
            let val = (sum + offset2) >> shift2;
            out[y * cw + x] = if bi { val } else { val.clamp(0, 255) };
        }
    }
    out
}

/// Combine two 14-bit bi-prediction buffers (`pred0`, `pred1`) using CU-level
/// BCW weights (`bcw_idx` in `0..5`, where `BCW_DEFAULT = 2` is equal `4/8` weight).
///
/// Normative source: ITU-T Rec. H.266 §8.5.6.6 (PDF pp. 377–379);
/// VTM `Buffer.cpp:325-352` (`addWeightedAvg`).
pub fn weighted_average_bi(pred0: &[i32], pred1: &[i32], bcw_idx: u8) -> Vec<i32> {
    let w1 = BCW_WEIGHTS[(bcw_idx as usize).min(4)];
    let w0 = 8 - w1;
    let head_room = IF_INTERNAL_PREC - 8; // 6
    let shift_num = head_room + 3; // log2WeightBase = 3 -> shift = 9
    let offset = (1i32 << (shift_num - 1)) + (IF_INTERNAL_OFFS << 3);

    pred0
        .iter()
        .zip(pred1.iter())
        .map(|(&p0, &p1)| ((p0 * w0 + p1 * w1 + offset) >> shift_num).clamp(0, 255))
        .collect()
}

#[inline]
fn right_shift_msb(numer: i32, denom: i32) -> i32 {
    if denom <= 0 {
        0
    } else {
        let log2_d = 31 - (denom as u32).leading_zeros();
        numer >> log2_d
    }
}

/// Apply Bi-Directional Optical Flow (BDOF) to two 14-bit intermediate luma
/// prediction blocks `pred0` and `pred1` of size `(w, h)` (`w >= 4, h >= 4`).
///
/// Normative source: ITU-T Rec. H.266 §8.5.6.5 (PDF pp. 373–377);
/// VTM `InterPrediction.cpp:1185-1301` & `Buffer.cpp:90-193`.
pub fn apply_bdof_luma(pred0: &[i32], pred1: &[i32], w: usize, h: usize) -> Vec<i32> {
    let ext_w = w + 2;
    let ext_h = h + 2;
    let pad_buf = |src: &[i32]| -> Vec<i32> {
        let mut p = vec![0i32; ext_w * ext_h];
        for y in 0..h {
            let sy = y + 1;
            p[sy * ext_w] = src[y * w];
            for x in 0..w {
                p[sy * ext_w + x + 1] = src[y * w + x];
            }
            p[sy * ext_w + w + 1] = src[y * w + w - 1];
        }
        for x in 0..ext_w {
            p[x] = p[ext_w + x];
            p[(h + 1) * ext_w + x] = p[h * ext_w + x];
        }
        p
    };

    let p0 = pad_buf(pred0);
    let p1 = pad_buf(pred1);

    let compute_grads = |p: &[i32]| -> (Vec<i32>, Vec<i32>) {
        let mut gx = vec![0i32; ext_w * ext_h];
        let mut gy = vec![0i32; ext_w * ext_h];
        for y in 1..=h {
            for x in 1..=w {
                let idx = y * ext_w + x;
                gx[idx] = (p[idx + 1] >> 6) - (p[idx - 1] >> 6);
                gy[idx] = (p[idx + ext_w] >> 6) - (p[idx - ext_w] >> 6);
            }
            gx[y * ext_w] = gx[y * ext_w + 1];
            gx[y * ext_w + w + 1] = gx[y * ext_w + w];
            gy[y * ext_w] = gy[y * ext_w + 1];
            gy[y * ext_w + w + 1] = gy[y * ext_w + w];
        }
        for x in 0..ext_w {
            gx[x] = gx[ext_w + x];
            gx[(h + 1) * ext_w + x] = gx[h * ext_w + x];
            gy[x] = gy[ext_w + x];
            gy[(h + 1) * ext_w + x] = gy[h * ext_w + x];
        }
        (gx, gy)
    };

    let (gx0, gy0) = compute_grads(&p0);
    let (gx1, gy1) = compute_grads(&p1);

    let head_room = IF_INTERNAL_PREC - 8; // 6
    let shift_num = head_room + 1; // 7
    let offset = (1i32 << (shift_num - 1)) + 2 * IF_INTERNAL_OFFS;
    let limit = 15i32;

    let mut dst = vec![0i32; w * h];
    for yu in 0..(h >> 2) {
        for xu in 0..(w >> 2) {
            let mut sum_abs_gx = 0i32;
            let mut sum_abs_gy = 0i32;
            let mut sum_dix = 0i32;
            let mut sum_diy = 0i32;
            let mut sum_sign_gy_gx = 0i32;

            for dy in 0..6 {
                let py = yu * 4 + dy;
                for dx in 0..6 {
                    let px = xu * 4 + dx;
                    let idx = py * ext_w + px;
                    let tmp_gx = (gx0[idx] + gx1[idx]) >> 1;
                    let tmp_gy = (gy0[idx] + gy1[idx]) >> 1;
                    let tmp_di = (p1[idx] >> 4) - (p0[idx] >> 4);
                    sum_abs_gx += tmp_gx.abs();
                    sum_abs_gy += tmp_gy.abs();
                    sum_dix += if tmp_gx < 0 {
                        -tmp_di
                    } else if tmp_gx == 0 {
                        0
                    } else {
                        tmp_di
                    };
                    sum_diy += if tmp_gy < 0 {
                        -tmp_di
                    } else if tmp_gy == 0 {
                        0
                    } else {
                        tmp_di
                    };
                    sum_sign_gy_gx += if tmp_gy < 0 {
                        -tmp_gx
                    } else if tmp_gy == 0 {
                        0
                    } else {
                        tmp_gx
                    };
                }
            }

            let tmpx = if sum_abs_gx == 0 {
                0
            } else {
                right_shift_msb(4 * sum_dix, sum_abs_gx).clamp(-limit, limit)
            };
            let tmp_data = (sum_sign_gy_gx * tmpx) >> 1;
            let tmpy = if sum_abs_gy == 0 {
                0
            } else {
                right_shift_msb(4 * sum_diy - tmp_data, sum_abs_gy).clamp(-limit, limit)
            };

            for dy in 0..4 {
                let y = yu * 4 + dy;
                for dx in 0..4 {
                    let x = xu * 4 + dx;
                    let idx = (y + 1) * ext_w + (x + 1);
                    let b = tmpx * (gx0[idx] - gx1[idx]) + tmpy * (gy0[idx] - gy1[idx]);
                    dst[y * w + x] = ((p0[idx] + p1[idx] + b + offset) >> shift_num).clamp(0, 255);
                }
            }
        }
    }
    dst
}
/// BDOF kernel with VTM raw-reference one-pixel border samples.
pub fn apply_bdof_luma_ext_neigh(
    pred0: &[i32],
    pred1: &[i32],
    ext0: &[i32],
    ext1: &[i32],
    w: usize,
    h: usize,
) -> Vec<i32> {
    let ext_w = w + 2;
    let ext_h = h + 2;
    let pad_buf = |src: &[i32], ext: Option<&[i32]>| -> Vec<i32> {
        let mut p = vec![0i32; ext_w * ext_h];
        for y in 0..h {
            let sy = y + 1;
            p[sy * ext_w] = ext.map_or(src[y * w], |e| e[sy * ext_w]);
            for x in 0..w {
                p[sy * ext_w + x + 1] = src[y * w + x];
            }
            p[sy * ext_w + w + 1] = ext.map_or(src[y * w + w - 1], |e| e[sy * ext_w + w + 1]);
        }
        for x in 0..ext_w {
            let rep_top = if x == 0 {
                src[0]
            } else if x <= w {
                src[x - 1]
            } else {
                src[w - 1]
            };
            p[x] = ext.map_or(rep_top, |e| e[x]);
            let rep_bot = if x == 0 {
                src[(h - 1) * w]
            } else if x <= w {
                src[(h - 1) * w + x - 1]
            } else {
                src[(h - 1) * w + w - 1]
            };
            p[(h + 1) * ext_w + x] = ext.map_or(rep_bot, |e| e[(h + 1) * ext_w + x]);
        }
        p
    };
    let p0 = pad_buf(pred0, None);
    let p1 = pad_buf(pred1, None);
    let g0 = pad_buf(pred0, Some(ext0));
    let g1 = pad_buf(pred1, Some(ext1));

    let compute_grads = |p: &[i32]| -> (Vec<i32>, Vec<i32>) {
        let mut gx = vec![0i32; ext_w * ext_h];
        let mut gy = vec![0i32; ext_w * ext_h];
        for y in 1..=h {
            for x in 1..=w {
                let idx = y * ext_w + x;
                gx[idx] = (p[idx + 1] >> 6) - (p[idx - 1] >> 6);
                gy[idx] = (p[idx + ext_w] >> 6) - (p[idx - ext_w] >> 6);
            }
            gx[y * ext_w] = gx[y * ext_w + 1];
            gx[y * ext_w + w + 1] = gx[y * ext_w + w];
            gy[y * ext_w] = gy[y * ext_w + 1];
            gy[y * ext_w + w + 1] = gy[y * ext_w + w];
        }
        for x in 0..ext_w {
            gx[x] = gx[ext_w + x];
            gx[(h + 1) * ext_w + x] = gx[h * ext_w + x];
            gy[x] = gy[ext_w + x];
            gy[(h + 1) * ext_w + x] = gy[h * ext_w + x];
        }
        (gx, gy)
    };

    let (gx0, gy0) = compute_grads(&g0);
    let (gx1, gy1) = compute_grads(&g1);

    let head_room = IF_INTERNAL_PREC - 8; // 6
    let shift_num = head_room + 1; // 7
    let offset = (1i32 << (shift_num - 1)) + 2 * IF_INTERNAL_OFFS;
    let limit = 15i32;

    let mut dst = vec![0i32; w * h];
    for yu in 0..(h >> 2) {
        for xu in 0..(w >> 2) {
            let mut sum_abs_gx = 0i32;
            let mut sum_abs_gy = 0i32;
            let mut sum_dix = 0i32;
            let mut sum_diy = 0i32;
            let mut sum_sign_gy_gx = 0i32;

            for dy in 0..6 {
                let py = yu * 4 + dy;
                for dx in 0..6 {
                    let px = xu * 4 + dx;
                    let idx = py * ext_w + px;
                    let tmp_gx = (gx0[idx] + gx1[idx]) >> 1;
                    let tmp_gy = (gy0[idx] + gy1[idx]) >> 1;
                    let tmp_di = (p1[idx] >> 4) - (p0[idx] >> 4);
                    sum_abs_gx += tmp_gx.abs();
                    sum_abs_gy += tmp_gy.abs();
                    sum_dix += if tmp_gx < 0 {
                        -tmp_di
                    } else if tmp_gx == 0 {
                        0
                    } else {
                        tmp_di
                    };
                    sum_diy += if tmp_gy < 0 {
                        -tmp_di
                    } else if tmp_gy == 0 {
                        0
                    } else {
                        tmp_di
                    };
                    sum_sign_gy_gx += if tmp_gy < 0 {
                        -tmp_gx
                    } else if tmp_gy == 0 {
                        0
                    } else {
                        tmp_gx
                    };
                }
            }

            let tmpx = if sum_abs_gx == 0 {
                0
            } else {
                right_shift_msb(4 * sum_dix, sum_abs_gx).clamp(-limit, limit)
            };
            let tmp_data = (sum_sign_gy_gx * tmpx) >> 1;
            let tmpy = if sum_abs_gy == 0 {
                0
            } else {
                right_shift_msb(4 * sum_diy - tmp_data, sum_abs_gy).clamp(-limit, limit)
            };

            for dy in 0..4 {
                let y = yu * 4 + dy;
                for dx in 0..4 {
                    let x = xu * 4 + dx;
                    let idx = (y + 1) * ext_w + (x + 1);
                    let b = tmpx * (gx0[idx] - gx1[idx]) + tmpy * (gy0[idx] - gy1[idx]);
                    dst[y * w + x] = ((p0[idx] + p1[idx] + b + offset) >> shift_num).clamp(0, 255);
                }
            }
        }
    }
    dst
}

fn dmvr_subpel_1d(s0: i64, s1: i64, s2: i64) -> i32 {
    let den = s1 + s2 - 2 * s0;
    if den == 0 {
        return 0;
    }
    if s1 != s0 && s2 != s0 {
        let num = ((s1 - s2) << MV_FRACTIONAL_BITS_INTERNAL) >> 1;
        let mut rem = num.abs();
        let sign = num < 0;
        let mut q = 0i32;
        for i in (0..=2).rev() {
            let div = den << i;
            if rem >= div {
                rem -= div;
                q += 1 << i;
            }
        }
        if sign { -q } else { q }
    } else {
        const HALF_PEL: i32 = (1 << MV_FRACTIONAL_BITS_INTERNAL) >> 1;
        if s1 == s0 { -HALF_PEL } else { HALF_PEL }
    }
}

#[inline]
fn sample_clamped_16(plane: &Plane16, x: isize, y: isize) -> i32 {
    let cx = x.clamp(0, plane.width as isize - 1) as usize;
    let cy = y.clamp(0, plane.height as isize - 1) as usize;
    i32::from(plane.get(cx, cy))
}

/// Core normative DMVR subblock refinement with 10-bit bilinear internal precision
/// (ITU-T Rec. H.266 §8.5.3.2.2 Eq. 615–632, §8.5.3.3–§8.5.3.5).
#[allow(clippy::too_many_arguments)]
fn refine_dmvr_core<F0, F1>(
    get0: F0,
    get1: F1,
    bx: isize,
    by: isize,
    dx: usize,
    dy: usize,
    mv0: Mv,
    mv1: Mv,
    bit_depth: u8,
) -> (Mv, Mv, i64)
where
    F0: Fn(isize, isize) -> i32,
    F1: Fn(isize, isize) -> i32,
{
    if dx == 0 || dy == 0 {
        return (mv0, mv1, 0);
    }

    let bd = i32::from(bit_depth.clamp(8, 16));
    // H.266 §8.5.3.2.2 Eq. 615–621:
    let shift1 = bd - 6;
    let offset1 = 1i32 << (shift1 - 1);
    let shift2 = 4i32;
    let offset2 = 1i32 << (shift2 - 1); // 8
    let shift3 = 10 - bd;
    let shift4 = bd - 10;
    let offset4 = if shift4 > 0 { 1i32 << (shift4 - 1) } else { 0 };

    let pred_w = dx + 4;
    let pred_h = dy + 4;

    let build_bilinear = |get_p: &dyn Fn(isize, isize) -> i32, mv: Mv| -> Vec<i32> {
        let base_x = bx + ((mv.hor >> 4) as isize) - 2;
        let base_y = by + ((mv.ver >> 4) as isize) - 2;
        let fx = (mv.hor & 15) as usize;
        let fy = (mv.ver & 15) as usize;
        let wx = &BILINEAR_FILTER_PREC4[fx];
        let wy = &BILINEAR_FILTER_PREC4[fy];
        let mut out = vec![0i32; pred_w * pred_h];

        if fx == 0 && fy == 0 {
            // H.266 Eq. 626
            for y in 0..pred_h {
                let py = base_y + y as isize;
                for x in 0..pred_w {
                    let s = get_p(base_x + x as isize, py);
                    out[y * pred_w + x] = if bd <= 10 {
                        s << shift3
                    } else {
                        (s + offset4) >> shift4
                    };
                }
            }
        } else if fy == 0 {
            // H.266 Eq. 627
            for y in 0..pred_h {
                let py = base_y + y as isize;
                for x in 0..pred_w {
                    let px = base_x + x as isize;
                    out[y * pred_w + x] =
                        ((wx[0] * get_p(px, py) + wx[1] * get_p(px + 1, py)) + offset1) >> shift1;
                }
            }
        } else if fx == 0 {
            // H.266 Eq. 628
            for y in 0..pred_h {
                let py = base_y + y as isize;
                for x in 0..pred_w {
                    let px = base_x + x as isize;
                    out[y * pred_w + x] =
                        ((wy[0] * get_p(px, py) + wy[1] * get_p(px, py + 1)) + offset1) >> shift1;
                }
            }
        } else {
            // H.266 Eq. 629–630
            for y in 0..pred_h {
                let py = base_y + y as isize;
                for x in 0..pred_w {
                    let px = base_x + x as isize;
                    let t0 =
                        ((wx[0] * get_p(px, py) + wx[1] * get_p(px + 1, py)) + offset1) >> shift1;
                    let t1 = ((wx[0] * get_p(px, py + 1) + wx[1] * get_p(px + 1, py + 1))
                        + offset1)
                        >> shift1;
                    out[y * pred_w + x] = ((wy[0] * t0 + wy[1] * t1) + offset2) >> shift2;
                }
            }
        }
        out
    };

    let p0 = build_bilinear(&get0, mv0);
    let p1 = build_bilinear(&get1, mv1);

    // 5x5 integer grid (`-2..=2`) bilateral SAD with 2-row subsampling (H.266 §8.5.3.3 Eq. 631).
    let mut sads = [[i64::MAX / 4; 5]; 5];
    let eval_cost = |ox: isize, oy: isize| -> i64 {
        let mut cost = 0i64;
        for y in (0..dy).step_by(2) {
            let y0 = (y as isize + 2 + oy) as usize;
            let y1 = (y as isize + 2 - oy) as usize;
            let row0 = y0 * pred_w;
            let row1 = y1 * pred_w;
            for x in 0..dx {
                let x0 = (x as isize + 2 + ox) as usize;
                let x1 = (x as isize + 2 - ox) as usize;
                cost += i64::from((p0[row0 + x0] - p1[row1 + x1]).abs());
            }
        }
        cost
    };

    let mut min_cost = eval_cost(0, 0);
    // H.266 Eq. 632: 25% bias favoring (0, 0).
    min_cost -= min_cost >> 2;
    sads[2][2] = min_cost;

    if min_cost < (dx * dy) as i64 {
        return (mv0, mv1, min_cost);
    }

    let mut best_ix = 0isize;
    let mut best_iy = 0isize;
    for oy in -2..=2isize {
        for ox in -2..=2isize {
            if ox == 0 && oy == 0 {
                continue;
            }
            let c = eval_cost(ox, oy);
            sads[(oy + 2) as usize][(ox + 2) as usize] = c;
            if c < min_cost {
                min_cost = c;
                best_ix = ox;
                best_iy = oy;
            }
        }
    }

    let mut delta_mv = Mv::from_int_pel(best_ix as i32, best_iy as i32);
    if best_ix.abs() < 2 && best_iy.abs() < 2 {
        let ux = (best_ix + 2) as usize;
        let uy = (best_iy + 2) as usize;
        let sub_x = dmvr_subpel_1d(sads[uy][ux], sads[uy][ux - 1], sads[uy][ux + 1]);
        let sub_y = dmvr_subpel_1d(sads[uy][ux], sads[uy - 1][ux], sads[uy + 1][ux]);
        delta_mv.hor += sub_x;
        delta_mv.ver += sub_y;
    }

    (
        mv0.add(delta_mv).clip_to_storage(),
        mv1.sub(delta_mv).clip_to_storage(),
        min_cost,
    )
}

/// Refine a symmetric bi-predicted Merge motion vector pair `(mv0, mv1)` on a
/// 16-bit [`Plane16`] subblock of size `(dx, dy)` at `bit_depth` (`8..=12`),
/// returning `(refined_mv0, refined_mv1, dmvr_sad)` with normative 10-bit bilinear
/// internal precision.
///
/// Callers gate BDOF on `dmvr_sad >= 2 * (dx * dy) as i64` per ITU-T Rec. H.266 §8.5.6.5.
///
/// Normative source: ITU-T Rec. H.266 §8.5.3.2.2 Eq. 615–632, §8.5.3.3–§8.5.3.5.
#[allow(clippy::too_many_arguments)]
pub fn refine_dmvr_subblock_bd(
    ref0: &Plane16,
    ref1: &Plane16,
    bx: isize,
    by: isize,
    dx: usize,
    dy: usize,
    mv0: Mv,
    mv1: Mv,
    bit_depth: u8,
) -> (Mv, Mv, i64) {
    if ref0.width == 0 || ref0.height == 0 || ref1.width == 0 || ref1.height == 0 {
        return (mv0, mv1, 0);
    }
    refine_dmvr_core(
        |px, py| sample_clamped_16(ref0, px, py),
        |px, py| sample_clamped_16(ref1, px, py),
        bx,
        by,
        dx,
        dy,
        mv0,
        mv1,
        bit_depth,
    )
}

/// Refine a symmetric bi-predicted Merge motion vector pair `(mv0, mv1)` on an
/// 8-bit [`Plane`] subblock of size `(dx, dy)` using normative 10-bit bilinear
/// internal precision (`shift1 = 2, offset1 = 2, shift3 = 2`), returning
/// `(refined_mv0, refined_mv1, dmvr_sad)`.
///
/// Normative source: ITU-T Rec. H.266 §8.5.3.2.2 Eq. 615–632, §8.5.3.3–§8.5.3.5.
#[allow(clippy::too_many_arguments)]
pub fn refine_dmvr_subblock_with_sad(
    ref0: &Plane,
    ref1: &Plane,
    bx: isize,
    by: isize,
    dx: usize,
    dy: usize,
    mv0: Mv,
    mv1: Mv,
) -> (Mv, Mv, i64) {
    if ref0.width == 0 || ref0.height == 0 || ref1.width == 0 || ref1.height == 0 {
        return (mv0, mv1, 0);
    }
    refine_dmvr_core(
        |px, py| sample_clamped(ref0, px, py),
        |px, py| sample_clamped(ref1, px, py),
        bx,
        by,
        dx,
        dy,
        mv0,
        mv1,
        8,
    )
}

/// Refine a symmetric bi-predicted Merge motion vector pair `(mv0, mv1)` on a
/// subblock of size `(dx, dy)` using Decoder-Side Motion Vector Refinement (DMVR)
/// with normative 10-bit bilinear internal precision.
///
/// Normative source: ITU-T Rec. H.266 §8.5.3 (PDF pp. 253–256);
/// VTM `InterPrediction.cpp:1737-2005` (`xProcessDMVR`, `xDmvrSubpelRefine`).
#[allow(clippy::too_many_arguments)]
pub fn refine_dmvr_subblock(
    ref0: &Plane,
    ref1: &Plane,
    bx: isize,
    by: isize,
    dx: usize,
    dy: usize,
    mv0: Mv,
    mv1: Mv,
) -> (Mv, Mv) {
    let (r0, r1, _) = refine_dmvr_subblock_with_sad(ref0, ref1, bx, by, dx, dy, mv0, mv1);
    (r0, r1)
}

/// Affine motion model degree (`4-parameter` or `6-parameter`, H.266 §8.5.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AffineModel {
    /// 4-parameter affine model using 2 control points `(mv_lt, mv_rt)`.
    FourParam,
    /// 6-parameter affine model using 3 control points `(mv_lt, mv_rt, mv_lb)`.
    SixParam,
}

/// Check whether subblock affine motion vectors exceed the spread limit and
/// must fall back to the CU-center MV (`InterPrediction.cpp:812-850`).
pub fn is_subblock_vector_spread_over_limit(a: i32, b: i32, c: i32, d: i32, pred_type: u8) -> bool {
    let s4 = 4 << 11;
    let filter_tap = 6;
    if pred_type == 3 {
        let max_w = 0.max(4 * a + s4).max((4 * c).max(4 * a + 4 * c + s4));
        let min_w = 0.min(4 * a + s4).min((4 * c).min(4 * a + 4 * c + s4));
        let max_h = 0.max(4 * b).max((4 * d + s4).max(4 * b + 4 * d + s4));
        let min_h = 0.min(4 * b).min((4 * d + s4).min(4 * b + 4 * d + s4));
        let ref_w = ((max_w - min_w) >> 11) + filter_tap + 3;
        let ref_h = ((max_h - min_h) >> 11) + filter_tap + 3;
        ref_w * ref_h > (filter_tap + 9) * (filter_tap + 9)
    } else {
        let ref_w0 = (((4 * a + s4).abs()) >> 11) + filter_tap + 3;
        let ref_h0 = (((4 * b).abs()) >> 11) + filter_tap + 3;
        if ref_w0 * ref_h0 > (filter_tap + 9) * (filter_tap + 5) {
            return true;
        }
        let ref_w1 = (((4 * c).abs()) >> 11) + filter_tap + 3;
        let ref_h1 = (((4 * d + s4).abs()) >> 11) + filter_tap + 3;
        ref_w1 * ref_h1 > (filter_tap + 5) * (filter_tap + 9)
    }
}

/// Derive the 4x4 subblock luma motion vectors and optional PROF `4x4` delta MVs
/// for an affine-coded CU of size `(w, h)`.
///
/// Normative source: ITU-T Rec. H.266 §8.5.5.1 & §8.5.5.9;
/// VTM `InterPrediction.cpp:908-1016`.
#[allow(clippy::too_many_arguments)]
pub fn derive_affine_subblock_mvs(
    model: AffineModel,
    cp_mvs: [Mv; 3],
    w: usize,
    h: usize,
    inter_dir: u8,
) -> (Vec<Mv>, [i32; 16], [i32; 16], bool) {
    const PREC: u32 = 7; // MAX_CU_DEPTH = 7
    let log2_w = w.trailing_zeros();
    let log2_h = h.trailing_zeros();
    let mv_lt = cp_mvs[0];
    let mv_rt = cp_mvs[1];
    let mv_lb = cp_mvs[2];

    let dmv_hor_x = (mv_rt.hor - mv_lt.hor) << (PREC - log2_w);
    let dmv_hor_y = (mv_rt.ver - mv_lt.ver) << (PREC - log2_w);
    let (dmv_ver_x, dmv_ver_y) = match model {
        AffineModel::SixParam => (
            (mv_lb.hor - mv_lt.hor) << (PREC - log2_h),
            (mv_lb.ver - mv_lt.ver) << (PREC - log2_h),
        ),
        AffineModel::FourParam => (-dmv_hor_y, dmv_hor_x),
    };

    let large_grad =
        is_subblock_vector_spread_over_limit(dmv_hor_x, dmv_hor_y, dmv_ver_x, dmv_ver_y, inter_dir);
    let enable_prof =
        !large_grad && (dmv_hor_x != 0 || dmv_hor_y != 0 || dmv_ver_x != 0 || dmv_ver_y != 0);

    let base_hor = mv_lt.hor << PREC;
    let base_ver = mv_lt.ver << PREC;
    let sb_cols = w / 4;
    let sb_rows = h / 4;
    let mut sub_mvs = Vec::with_capacity(sb_cols * sb_rows);

    for sy in 0..sb_rows {
        for sx in 0..sb_cols {
            let weight_hor = if large_grad {
                (w >> 1) as i32
            } else {
                (2 + sx * 4) as i32
            };
            let weight_ver = if large_grad {
                (h >> 1) as i32
            } else {
                (2 + sy * 4) as i32
            };
            let raw = Mv::new(
                base_hor + dmv_hor_x * weight_hor + dmv_ver_x * weight_ver,
                base_ver + dmv_hor_y * weight_hor + dmv_ver_y * weight_ver,
            );
            sub_mvs.push(raw.shr_round(PREC).clip_to_storage());
        }
    }

    let mut dmv_scale_h = [0i32; 16];
    let mut dmv_scale_v = [0i32; 16];
    if enable_prof {
        const DMV_LIMIT: i32 = (1 << 5) - 1;
        for y in 0..4 {
            for x in 0..4 {
                let wx = 2 * (x as i32) - 3;
                let wy = 2 * (y as i32) - 3;
                let raw = Mv::new(
                    wx * dmv_hor_x + wy * dmv_ver_x,
                    wx * dmv_hor_y + wy * dmv_ver_y,
                )
                .shr_round(7);
                dmv_scale_h[y * 4 + x] = raw.hor.clamp(-DMV_LIMIT, DMV_LIMIT);
                dmv_scale_v[y * 4 + x] = raw.ver.clamp(-DMV_LIMIT, DMV_LIMIT);
            }
        }
    }

    (sub_mvs, dmv_scale_h, dmv_scale_v, enable_prof)
}

/// Apply Prediction Refinement with Optical Flow (PROF) to a 4x4 14-bit intermediate
/// subblock (`Buffer.cpp:45-72`, `applyPROFCore`).
pub fn apply_prof_4x4(
    src_6x6: &[i32; 36],
    dmv_x: &[i32; 16],
    dmv_y: &[i32; 16],
    bi: bool,
) -> [i32; 16] {
    let di_limit = 1i32 << 13;
    let shift_num = IF_INTERNAL_PREC - 8; // 6
    let offset = (1i32 << (shift_num - 1)) + IF_INTERNAL_OFFS;
    let mut out = [0i32; 16];

    for y in 0..4 {
        for x in 0..4 {
            let c_idx = (y + 1) * 6 + (x + 1);
            let gx = (src_6x6[c_idx + 1] >> 6) - (src_6x6[c_idx - 1] >> 6);
            let gy = (src_6x6[c_idx + 6] >> 6) - (src_6x6[c_idx - 6] >> 6);
            let idx = y * 4 + x;
            let di = (dmv_x[idx] * gx + dmv_y[idx] * gy).clamp(-di_limit, di_limit - 1);
            let val = src_6x6[c_idx] + di;
            out[idx] = if bi {
                val
            } else {
                ((val + offset) >> shift_num).clamp(0, 255)
            };
        }
    }
    out
}

/// Blend an inter prediction block and a Planar intra prediction block using
/// Combined Inter/Intra Prediction (CIIP).
///
/// Normative source: ITU-T Rec. H.266 §8.5.6.7 (PDF pp. 379–380);
/// VTM `IntraPrediction.cpp:678-707` (`geneWeightedPred`).
pub fn apply_ciip_blend(
    inter_pred: &[i32],
    intra_planar_pred: &[i32],
    left_is_intra: bool,
    above_is_intra: bool,
) -> Vec<i32> {
    let w_intra = 1 + i32::from(left_is_intra) + i32::from(above_is_intra);
    inter_pred
        .iter()
        .zip(intra_planar_pred.iter())
        .map(|(&p_inter, &p_intra)| {
            (p_inter + ((w_intra * (p_intra - p_inter) + 2) >> 2)).clamp(0, 255)
        })
        .collect()
}

/// Geometric Partitioning Mode (GPM) angle and distance pair (`Rom.h:215-220`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeoParam {
    /// Angle index (`0..32`).
    pub angle_idx: u8,
    /// Distance index (`0..4`).
    pub distance_idx: u8,
}

/// Derive the 64-entry GPM `(angle_idx, distance_idx)` table (`Rom.cpp:620-637`).
pub fn derive_gpm_params_table() -> [GeoParam; 64] {
    let mut table = [GeoParam {
        angle_idx: 0,
        distance_idx: 0,
    }; 64];
    let mut mode_idx = 0usize;
    for angle_idx in 0..32u8 {
        for distance_idx in 0..4u8 {
            let mask = GEO_ANGLE_TO_MASK[angle_idx as usize];
            if (distance_idx == 0 && angle_idx >= 16)
                || ((distance_idx == 2 || distance_idx == 0) && (mask == 0 || mask == 5))
                || mask == -1
            {
                continue;
            }
            if mode_idx < 64 {
                table[mode_idx] = GeoParam {
                    angle_idx,
                    distance_idx,
                };
                mode_idx += 1;
            }
        }
    }
    table
}

/// Blend two sample-domain 8-bit prediction blocks of size `(w, h)` using
/// Geometric Partitioning Mode (`split_dir` in `0..64`). The decoder uses
/// `predict_gpm_internal` instead to retain interpolation precision.
///
/// Normative source: ITU-T Rec. H.266 §8.5.7 (PDF pp. 383–390, Tables 36–38);
/// VTM `Rom.cpp:647-700`, `InterpolationFilter.cpp:740-810`.
pub fn predict_gpm_block(
    pred0: &[i32],
    pred1: &[i32],
    w: usize,
    h: usize,
    split_dir: u8,
    _is_luma: bool,
    scale_x: usize,
    scale_y: usize,
) -> Vec<i32> {
    gpm_blend(pred0, pred1, w, h, split_dir, scale_x, scale_y, 0, 0, 8)
}

/// GPM blending of centered internal-precision interpolation samples.
/// H.266 §8.5.7.2 Eq. (1001), (1002), (1016): round and clip only after
/// weighting both predictions. Internal interpolation subtracts its midpoint.
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_gpm_internal(
    pred0: &[i32],
    pred1: &[i32],
    w: usize,
    h: usize,
    split_dir: u8,
    scale_x: usize,
    scale_y: usize,
    bit_depth: u8,
) -> Vec<i32> {
    let head_room = (14 - i32::from(bit_depth)).max(2);
    let midpoint = 1 << (i32::from(bit_depth) + head_room - 1);
    gpm_blend(
        pred0, pred1, w, h, split_dir, scale_x, scale_y, head_room, midpoint, bit_depth,
    )
}

#[allow(clippy::too_many_arguments)]
fn gpm_blend(
    pred0: &[i32],
    pred1: &[i32],
    w: usize,
    h: usize,
    split_dir: u8,
    scale_x: usize,
    scale_y: usize,
    head_room: i32,
    midpoint: i32,
    bit_depth: u8,
) -> Vec<i32> {
    // Reproduce VTM's GPM weights (`initGeoTemplate` builds one mask per
    // angle2mask value using the first angle 0..8 that maps to it, and
    // `xWeightedGeoBlk` mirrors/translates that mask for the split's angle).
    const MASK: i32 = 112; // GEO_WEIGHT_MASK_SIZE for GEO_MAX_CU_SIZE = 64
    const MAX_CU: i32 = 64;
    const MASK_OFFSET: i32 = (2 * MAX_CU - MASK) >> 1;
    let param = derive_gpm_params_table()[usize::from(split_dir) & 63];
    let angle = i32::from(param.angle_idx);
    let distance = i32::from(param.distance_idx);
    let mask_id = GEO_ANGLE_TO_MASK[angle as usize];
    let base_angle = (0..=(GEO_NUM_ANGLES_DIV4))
        .find(|a| GEO_ANGLE_TO_MASK[*a] == mask_id)
        .unwrap_or(0);
    let base_dx = base_angle;
    let base_dy = (base_angle + 8) % 32;
    let rho = GEO_DIS[base_dx] * 2 * MAX_CU + GEO_DIS[base_dy] * 2 * MAX_CU;
    let (luma_w, luma_h) = ((w << scale_x) as i32, (h << scale_y) as i32);
    let mut off_x = (MASK - luma_w) >> 1;
    let mut off_y = (MASK - luma_h) >> 1;
    if distance > 0 {
        let am = angle % 16;
        if am == 8 || (am != 0 && luma_h >= luma_w) {
            let d = (distance * luma_h) >> 3;
            off_y += if angle < 16 { d } else { -d };
        } else {
            let d = (distance * luma_w) >> 3;
            off_x += if angle < 16 { d } else { -d };
        }
    }
    let mirror = GEO_ANGLE_TO_MIRROR[angle as usize];
    let mut out = vec![0i32; w * h];
    for y in 0..h {
        for x in 0..w {
            let sx = x as i32 * (1i32 << scale_x);
            let sy = y as i32 * (1i32 << scale_y);
            let (mx, my) = match mirror {
                2 => (off_x + sx, MASK - 1 - off_y - sy),
                1 => (MASK - 1 - off_x - sx, off_y + sy),
                _ => (off_x + sx, off_y + sy),
            };
            let sx_i = ((mx + MASK_OFFSET) << 1) + 1;
            let lookup_y = (((my + MASK_OFFSET) << 1) + 1) * GEO_DIS[base_dy];
            let weight_idx = sx_i * GEO_DIS[base_dx] + lookup_y - rho;
            let w0 = ((32 + weight_idx + 4) >> 3).clamp(0, 8);
            let w1 = 8 - w0;
            let shift = head_room + 3;
            let rounded =
                (w0 * pred0[y * w + x] + w1 * pred1[y * w + x] + 8 * midpoint + (1 << (shift - 1)))
                    >> shift;
            out[y * w + x] = rounded.clamp(0, (1 << bit_depth) - 1);
        }
    }
    out
}

/// Produce the luma and 4:2:0 chroma inter prediction blocks `(pred_y, pred_u, pred_v)`
/// for a PU at luma position `(bx, by)` of luma size `(w, h)` using `cand`.
#[allow(clippy::too_many_arguments)]
pub fn predict_inter_pu(
    cand: &InterMergeCand,
    ref_l0: &[&RefFrame],
    ref_l1: &[&RefFrame],
    curr_poc: i32,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    enable_bdof: bool,
    enable_dmvr: bool,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let cw = w / 2;
    let ch = h / 2;
    let cx = (bx / 2) as isize;
    let cy = (by / 2) as isize;

    let f0 = cand.mv_field[0];
    let f1 = cand.mv_field[1];
    let has_l0 = (cand.inter_dir & 1) != 0 && f0.is_valid() && !ref_l0.is_empty();
    let has_l1 = (cand.inter_dir & 2) != 0 && f1.is_valid() && !ref_l1.is_empty();

    if has_l0 && has_l1 {
        let r0 = ref_l0[(f0.ref_idx as usize).min(ref_l0.len() - 1)];
        let r1 = ref_l1[(f1.ref_idx as usize).min(ref_l1.len() - 1)];

        let sym_poc = (curr_poc - r0.poc) == -(curr_poc - r1.poc);

        if f0.is_valid() && f1.is_valid() && r0.poc == r1.poc && f0.mv == f1.mv {
            let py = interpolate_luma_block(
                &r0.y,
                bx as isize,
                by as isize,
                w,
                h,
                f0.mv,
                false,
                cand.use_alt_hpel_if,
                false,
            );
            let u0 = interpolate_chroma_block_420(&r0.u, cx, cy, cw, ch, f0.mv, false);
            let v0 = interpolate_chroma_block_420(&r0.v, cx, cy, cw, ch, f0.mv, false);
            return (py, u0, v0);
        }
        let dmvr_applied = enable_dmvr
            && sym_poc
            && cand.bcw_idx == BCW_DEFAULT
            && !r0.is_long_term
            && !r1.is_long_term
            && w >= 8
            && h >= 8
            && w * h >= 128;

        let use_bdof = enable_bdof
            && sym_poc
            && cand.bcw_idx == BCW_DEFAULT
            && !r0.is_long_term
            && !r1.is_long_term
            && w >= 8
            && h >= 8
            && w * h >= 128;

        if dmvr_applied || use_bdof {
            let sb_w = w.min(16);
            let sb_h = h.min(16);
            let mut pred_y = vec![0i32; w * h];
            let mut pred_u = vec![0i32; cw * ch];
            let mut pred_v = vec![0i32; cw * ch];

            let border_sb =
                |plane: &Plane, sbx: isize, sby: isize, sw: usize, sh: usize, mv: Mv| -> Vec<i32> {
                    let ew = sw + 2;
                    let eh = sh + 2;
                    let mut ext = vec![0i32; ew * eh];
                    let fx = (mv.hor >> 4) as isize;
                    let fy = (mv.ver >> 4) as isize;
                    let xo = isize::from((mv.hor & 15) < 8);
                    let yo = isize::from((mv.ver & 15) < 8);
                    let raw = |px: isize, py: isize| {
                        (sample_clamped(plane, px, py) << 6) - IF_INTERNAL_OFFS
                    };
                    for i in 0..ew {
                        ext[i] = raw(sbx + fx - xo + i as isize, sby + fy - yo);
                        ext[(eh - 1) * ew + i] = raw(
                            sbx + fx - xo + i as isize,
                            sby + fy + (sh + 1) as isize - yo,
                        );
                    }
                    for r in 0..sh {
                        let row = (r + 1) * ew;
                        let py = sby + fy + 1 - yo + r as isize;
                        ext[row] = raw(sbx + fx - xo, py);
                        ext[row + ew - 1] = raw(sbx + fx - xo + (ew - 1) as isize, py);
                    }
                    ext
                };

            for sy in (0..h).step_by(sb_h) {
                let cur_h = sb_h.min(h - sy);
                for sx in (0..w).step_by(sb_w) {
                    let cur_w = sb_w.min(w - sx);
                    let sbx = (bx + sx) as isize;
                    let sby = (by + sy) as isize;

                    let (mv0, mv1, dmvr_sad) = if dmvr_applied {
                        refine_dmvr_subblock_with_sad(
                            &r0.y, &r1.y, sbx, sby, cur_w, cur_h, f0.mv, f1.mv,
                        )
                    } else {
                        (f0.mv, f1.mv, 0)
                    };

                    let y0 = interpolate_luma_block(
                        &r0.y,
                        sbx,
                        sby,
                        cur_w,
                        cur_h,
                        mv0,
                        true,
                        cand.use_alt_hpel_if,
                        false,
                    );
                    let y1 = interpolate_luma_block(
                        &r1.y,
                        sbx,
                        sby,
                        cur_w,
                        cur_h,
                        mv1,
                        true,
                        cand.use_alt_hpel_if,
                        false,
                    );

                    // Normative H.266 §8.5.6.5 subblock BDOF gating on dmvrSad >= 2 * sbW * sbH.
                    let apply_sb_bdof =
                        use_bdof && (!dmvr_applied || dmvr_sad >= 2 * (cur_w * cur_h) as i64);
                    let sb_y = if apply_sb_bdof {
                        let e0 = border_sb(&r0.y, sbx, sby, cur_w, cur_h, mv0);
                        let e1 = border_sb(&r1.y, sbx, sby, cur_w, cur_h, mv1);
                        apply_bdof_luma_ext_neigh(&y0, &y1, &e0, &e1, cur_w, cur_h)
                    } else {
                        weighted_average_bi(&y0, &y1, cand.bcw_idx)
                    };
                    for r in 0..cur_h {
                        let dst_off = (sy + r) * w + sx;
                        let src_off = r * cur_w;
                        pred_y[dst_off..dst_off + cur_w]
                            .copy_from_slice(&sb_y[src_off..src_off + cur_w]);
                    }

                    let scw = cur_w / 2;
                    let sch = cur_h / 2;
                    let scx = cx + (sx / 2) as isize;
                    let scy = cy + (sy / 2) as isize;
                    let base0 = dmvr_applied.then_some(f0.mv);
                    let base1 = dmvr_applied.then_some(f1.mv);
                    let u0 = interpolate_chroma_block_420_dmvr(
                        &r0.u, scx, scy, scw, sch, mv0, true, base0,
                    );
                    let u1 = interpolate_chroma_block_420_dmvr(
                        &r1.u, scx, scy, scw, sch, mv1, true, base1,
                    );
                    let sb_u = weighted_average_bi(&u0, &u1, cand.bcw_idx);
                    let v0 = interpolate_chroma_block_420_dmvr(
                        &r0.v, scx, scy, scw, sch, mv0, true, base0,
                    );
                    let v1 = interpolate_chroma_block_420_dmvr(
                        &r1.v, scx, scy, scw, sch, mv1, true, base1,
                    );
                    let sb_v = weighted_average_bi(&v0, &v1, cand.bcw_idx);
                    for r in 0..sch {
                        let dst_off = (sy / 2 + r) * cw + (sx / 2);
                        let src_off = r * scw;
                        pred_u[dst_off..dst_off + scw]
                            .copy_from_slice(&sb_u[src_off..src_off + scw]);
                        pred_v[dst_off..dst_off + scw]
                            .copy_from_slice(&sb_v[src_off..src_off + scw]);
                    }
                }
            }
            return (pred_y, pred_u, pred_v);
        }

        let y0 = interpolate_luma_block(
            &r0.y,
            bx as isize,
            by as isize,
            w,
            h,
            f0.mv,
            true,
            cand.use_alt_hpel_if,
            false,
        );
        let y1 = interpolate_luma_block(
            &r1.y,
            bx as isize,
            by as isize,
            w,
            h,
            f1.mv,
            true,
            cand.use_alt_hpel_if,
            false,
        );
        let pred_y = weighted_average_bi(&y0, &y1, cand.bcw_idx);

        let u0 = interpolate_chroma_block_420(&r0.u, cx, cy, cw, ch, f0.mv, true);
        let u1 = interpolate_chroma_block_420(&r1.u, cx, cy, cw, ch, f1.mv, true);
        let pred_u = weighted_average_bi(&u0, &u1, cand.bcw_idx);

        let v0 = interpolate_chroma_block_420(&r0.v, cx, cy, cw, ch, f0.mv, true);
        let v1 = interpolate_chroma_block_420(&r1.v, cx, cy, cw, ch, f1.mv, true);
        let pred_v = weighted_average_bi(&v0, &v1, cand.bcw_idx);

        (pred_y, pred_u, pred_v)
    } else if has_l0 {
        let r0 = ref_l0[(f0.ref_idx as usize).min(ref_l0.len() - 1)];
        let pred_y = interpolate_luma_block(
            &r0.y,
            bx as isize,
            by as isize,
            w,
            h,
            f0.mv,
            false,
            cand.use_alt_hpel_if,
            false,
        );
        let pred_u = interpolate_chroma_block_420(&r0.u, cx, cy, cw, ch, f0.mv, false);
        let pred_v = interpolate_chroma_block_420(&r0.v, cx, cy, cw, ch, f0.mv, false);
        (pred_y, pred_u, pred_v)
    } else if has_l1 {
        let r1 = ref_l1[(f1.ref_idx as usize).min(ref_l1.len() - 1)];
        let pred_y = interpolate_luma_block(
            &r1.y,
            bx as isize,
            by as isize,
            w,
            h,
            f1.mv,
            false,
            cand.use_alt_hpel_if,
            false,
        );
        let pred_u = interpolate_chroma_block_420(&r1.u, cx, cy, cw, ch, f1.mv, false);
        let pred_v = interpolate_chroma_block_420(&r1.v, cx, cy, cw, ch, f1.mv, false);
        (pred_y, pred_u, pred_v)
    } else {
        (vec![128; w * h], vec![128; cw * ch], vec![128; cw * ch])
    }
}

/// Encoder motion estimation result for a single block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MotionSearchResult {
    /// Selected motion candidate.
    pub cand: InterMergeCand,
    /// Whether the block uses the Merge path (`true`) or explicit AMVP (`false`).
    pub is_merge: bool,
    /// Index into the Merge list (`0..max_num_merge_cand`) when `is_merge` is `true`.
    pub merge_idx: usize,
    /// Best luma SAD achieved.
    pub sad: u64,
}

/// Estimate the best inter motion candidate (across the Merge list and integer +
/// quarter-pel diamond search around the AMVP predictor) for a luma block at `(bx, by)`.
#[allow(clippy::too_many_arguments)]
pub fn estimate_inter_block(
    src_y: &Plane,
    ref_l0: &[&RefFrame],
    ref_l1: &[&RefFrame],
    merge_cands: &[InterMergeCand],
    amvp_l0: [Mv; 2],
    curr_poc: i32,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    search_range_pel: i32,
) -> MotionSearchResult {
    let calc_sad = |pred: &[i32]| -> u64 {
        let mut total = 0u64;
        for y in 0..h {
            for x in 0..w {
                let s = i32::from(src_y.get(bx + x, by + y));
                total += u64::from((s - pred[y * w + x]).unsigned_abs());
            }
        }
        total
    };

    let mut best_merge_idx = 0usize;
    let mut best_merge_sad = u64::MAX;
    let mut best_merge_cand = merge_cands.first().copied().unwrap_or_default();

    for (idx, cand) in merge_cands.iter().enumerate() {
        let (pred_y, _, _) =
            predict_inter_pu(cand, ref_l0, ref_l1, curr_poc, bx, by, w, h, false, false);
        let sad = calc_sad(&pred_y);
        if sad < best_merge_sad {
            best_merge_sad = sad;
            best_merge_idx = idx;
            best_merge_cand = *cand;
        }
    }

    if ref_l0.is_empty() {
        return MotionSearchResult {
            cand: best_merge_cand,
            is_merge: true,
            merge_idx: best_merge_idx,
            sad: best_merge_sad,
        };
    }

    // Integer pel diamond search on L0 ref 0 around `amvp_l0[0]`.
    let r0 = &ref_l0[0].y;
    let start_pel_x = amvp_l0[0].hor >> 4;
    let start_pel_y = amvp_l0[0].ver >> 4;
    let mut best_mv = Mv::from_int_pel(start_pel_x, start_pel_y);
    let init_pred = interpolate_luma_block(
        r0,
        bx as isize,
        by as isize,
        w,
        h,
        best_mv,
        false,
        false,
        false,
    );
    let mut best_amvp_sad = calc_sad(&init_pred);

    const DIAMOND: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    for _iter in 0..search_range_pel.max(1) {
        let mut improved = false;
        let center = best_mv;
        for &(dx, dy) in &DIAMOND {
            let trial = Mv::from_int_pel((center.hor >> 4) + dx, (center.ver >> 4) + dy);
            let pred = interpolate_luma_block(
                r0,
                bx as isize,
                by as isize,
                w,
                h,
                trial,
                false,
                false,
                false,
            );
            let sad = calc_sad(&pred);
            if sad < best_amvp_sad {
                best_amvp_sad = sad;
                best_mv = trial;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }

    // Quarter-pel refinement (`step = 4` in 1/16-pel units).
    let int_center = best_mv;
    for &(qx, qy) in &[(4, 0), (-4, 0), (0, 4), (0, -4)] {
        let trial = Mv::new(int_center.hor + qx, int_center.ver + qy);
        let pred = interpolate_luma_block(
            r0,
            bx as isize,
            by as isize,
            w,
            h,
            trial,
            false,
            false,
            false,
        );
        let sad = calc_sad(&pred);
        if sad < best_amvp_sad {
            best_amvp_sad = sad;
            best_mv = trial;
        }
    }

    if best_merge_sad <= best_amvp_sad {
        MotionSearchResult {
            cand: best_merge_cand,
            is_merge: true,
            merge_idx: best_merge_idx,
            sad: best_merge_sad,
        }
    } else {
        MotionSearchResult {
            cand: InterMergeCand {
                inter_dir: 1,
                mv_field: [MvField::new(best_mv, 0), MvField::default()],
                bcw_idx: BCW_DEFAULT,
                use_alt_hpel_if: false,
            },
            is_merge: false,
            merge_idx: 0,
            sad: best_amvp_sad,
        }
    }
}

use super::predict::{ChromaFormatIdc, Plane16};

/// Normative 8-tap luma fractional motion compensation on a 16-bit [`Plane16`]
/// (`bit_depth` in `8..=12`, ITU-T Rec. H.266 §8.5.6.3.2).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_luma_block_16(
    ref_plane: &Plane16,
    bx: isize,
    by: isize,
    w: usize,
    h: usize,
    mv: Mv,
    for_bi_pred: bool,
    is_affine: bool,
    use_alt_hpel_if: bool,
) -> Vec<i32> {
    interpolate_luma_block_16_dmvr(
        ref_plane,
        bx,
        by,
        w,
        h,
        mv,
        for_bi_pred,
        is_affine,
        use_alt_hpel_if,
        None,
    )
}

/// Same as [`interpolate_luma_block_16`], clamping reference taps to the
/// DMVR prefetch window `[base_x - 3, base_x + w + 3] x [base_y - 3, base_y + h + 3]`
/// when `base_mv` is `Some` (`H.266 §8.5.6.3.2` Eq. 943, VTM `xDmvrPrefetch` + `xDmvrPad`).
#[allow(clippy::too_many_arguments)]
fn interpolate_luma_block_16_dmvr(
    ref_plane: &Plane16,
    bx: isize,
    by: isize,
    w: usize,
    h: usize,
    mv: Mv,
    for_bi_pred: bool,
    is_affine: bool,
    use_alt_hpel_if: bool,
    base_mv: Option<Mv>,
) -> Vec<i32> {
    let dx = (mv.hor >> 4) as isize;
    let dy = (mv.ver >> 4) as isize;
    let fx = (mv.hor & 15) as usize;
    let fy = (mv.ver & 15) as usize;
    let bd = i32::from(ref_plane.bit_depth.clamp(8, 12));
    let max_val = (1i32 << bd) - 1;

    let dmvr_bounds = base_mv.map(|bmv| {
        let ox = bx + (bmv.hor >> 4) as isize;
        let oy = by + (bmv.ver >> 4) as isize;
        (ox - 3, ox + w as isize + 3, oy - 3, oy + h as isize + 3)
    });

    let get_p = |x: isize, y: isize| -> i32 {
        let (x, y) = match dmvr_bounds {
            Some((min_x, max_x, min_y, max_y)) => (x.clamp(min_x, max_x), y.clamp(min_y, max_y)),
            None => (x, y),
        };
        let cx = x.clamp(0, ref_plane.width as isize - 1) as usize;
        let cy = y.clamp(0, ref_plane.height as isize - 1) as usize;
        i32::from(ref_plane.get(cx, cy))
    };

    let get_filter = |frac: usize| -> &[i32; 8] {
        if is_affine {
            &AFFINE_LUMA_FILTER_8TAP[frac]
        } else if use_alt_hpel_if && frac == 8 {
            &LUMA_ALT_HPEL_FILTER_8TAP
        } else {
            &LUMA_FILTER_8TAP[frac]
        }
    };

    let tap_origin = if is_affine { 2 } else { 3 };
    let head_room = (14 - bd).max(2);
    let shift1 = 6 - head_room;
    let shift2 = if for_bi_pred { 6 } else { 6 + head_room };
    let add2 = if for_bi_pred { 0 } else { 1i32 << (shift2 - 1) };

    let mut out = vec![0i32; w * h];
    if fx == 0 && fy == 0 {
        for y in 0..h {
            for x in 0..w {
                let s = get_p(bx + x as isize + dx, by + y as isize + dy);
                out[y * w + x] = if for_bi_pred {
                    (s << head_room) - (1 << (bd + head_room - 1))
                } else {
                    s
                };
            }
        }
        return out;
    }

    if fy == 0 {
        let fh = get_filter(fx);
        for y in 0..h {
            let py = by + y as isize + dy;
            for x in 0..w {
                let px = bx + x as isize + dx;
                let mut sum = 0i32;
                for k in 0..8 {
                    sum += fh[k] * get_p(px + k as isize - tap_origin, py);
                }
                if for_bi_pred {
                    out[y * w + x] = (sum >> shift1) - (1 << (bd + head_room - 1));
                } else {
                    out[y * w + x] = ((sum + 32) >> 6).clamp(0, max_val);
                }
            }
        }
        return out;
    }

    if fx == 0 {
        let fv = get_filter(fy);
        for y in 0..h {
            let py = by + y as isize + dy;
            for x in 0..w {
                let px = bx + x as isize + dx;
                let mut sum = 0i32;
                for k in 0..8 {
                    sum += fv[k] * get_p(px, py + k as isize - tap_origin);
                }
                if for_bi_pred {
                    out[y * w + x] = (sum >> shift1) - (1 << (bd + head_room - 1));
                } else {
                    out[y * w + x] = ((sum + 32) >> 6).clamp(0, max_val);
                }
            }
        }
        return out;
    }

    let fh = get_filter(fx);
    let fv = get_filter(fy);
    let tmp_h = h + 7;
    let mut tmp = vec![0i32; w * tmp_h];
    for ty in 0..tmp_h {
        let py = by + ty as isize - tap_origin + dy;
        for x in 0..w {
            let px = bx + x as isize + dx;
            let mut sum = 0i32;
            for k in 0..8 {
                sum += fh[k] * get_p(px + k as isize - tap_origin, py);
            }
            tmp[ty * w + x] = sum >> shift1;
        }
    }

    for y in 0..h {
        for x in 0..w {
            let mut sum = 0i32;
            for k in 0..8 {
                sum += fv[k] * tmp[(y + k) * w + x];
            }
            if for_bi_pred {
                out[y * w + x] = (sum >> shift2) - (1 << (bd + head_room - 1));
            } else {
                out[y * w + x] = ((sum + add2) >> shift2).clamp(0, max_val);
            }
        }
    }
    out
}

/// Normative 4-tap chroma fractional motion compensation supporting `4:2:0`, `4:2:2`,
/// and `4:4:4` chroma formats (`H.266 §8.5.6.3.1, §8.5.6.3.3`, VTM `InterPrediction.cpp:415-520`).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_chroma_block_format(
    ref_plane: &Plane,
    bx_chroma: isize,
    by_chroma: isize,
    cw: usize,
    ch: usize,
    luma_mv: Mv,
    for_bi_pred: bool,
    chroma_format: ChromaFormatIdc,
) -> Vec<i32> {
    if chroma_format == ChromaFormatIdc::Chroma420 {
        return interpolate_chroma_block_420(
            ref_plane,
            bx_chroma,
            by_chroma,
            cw,
            ch,
            luma_mv,
            for_bi_pred,
        );
    }
    // Scale luma 1/16-pel MV to 1/32-pel chroma fractional units:
    // For SubWidthC == 2, 1/16 luma pel = 1/32 chroma pel (scale = 1).
    // For SubWidthC == 1 (4:4:4), 1/16 luma pel = 2/32 chroma pel (scale = 2).
    let mv_cx_32 = luma_mv.hor
        * if chroma_format.sub_width_c() == 1 {
            2
        } else {
            1
        };
    let mv_cy_32 = luma_mv.ver
        * if chroma_format.sub_height_c() == 1 {
            2
        } else {
            1
        };
    let scaled_mv = Mv::new(mv_cx_32, mv_cy_32);
    interpolate_chroma_block_420(
        ref_plane,
        bx_chroma,
        by_chroma,
        cw,
        ch,
        scaled_mv,
        for_bi_pred,
    )
}

/// Check whether an Intra Block Copy (IBC) integer-pel block vector `(bv_x_pel, bv_y_pel)`
/// is normatively valid for CU `(bx, by, w, h)` within a picture of `(pic_w, pic_h)` and
/// `ctu_size` (ITU-T Rec. H.266 §8.6.2.5, VTM `InterPrediction.cpp:1405-1465`).
#[allow(clippy::too_many_arguments)]
pub fn is_ibc_bv_valid(
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    bv_x_pel: isize,
    bv_y_pel: isize,
    ctu_size: usize,
    pic_w: usize,
    pic_h: usize,
) -> bool {
    let ref_x = bx as isize + bv_x_pel;
    let ref_y = by as isize + bv_y_pel;
    if ref_x < 0 || ref_y < 0 {
        return false;
    }
    let rx = ref_x as usize;
    let ry = ref_y as usize;
    if rx + w > pic_w || ry + h > pic_h {
        return false;
    }
    // Must stay within the same CTU row (`ry / ctu_size == by / ctu_size` and `(ry + h - 1) / ctu_size == by / ctu_size`)
    let ctu = ctu_size.max(32);
    let cur_ctu_y = by / ctu;
    if ry / ctu != cur_ctu_y || (ry + h - 1) / ctu != cur_ctu_y {
        return false;
    }
    let cur_ctu_x = bx / ctu;
    let ref_ctu_x_end = (rx + w - 1) / ctu;
    if ref_ctu_x_end > cur_ctu_x || rx / ctu + 1 < cur_ctu_x {
        return false;
    }
    // Reference block must be strictly prior to current CU (no overlap and already reconstructed)
    if ref_ctu_x_end == cur_ctu_x {
        let overlap_x = rx < bx + w && bx < rx + w;
        let overlap_y = ry < by + h && by < ry + h;
        if overlap_x && overlap_y {
            return false;
        }
        // Within current CTU, reference bottom-right must precede current CU in raster/Z order
        if ry + h > by && rx + w > bx {
            return false;
        }
    }
    true
}

/// Derive the Intra Block Copy (IBC) merge/AMVP candidate list of length `max_num_ibc_cand`
/// from spatial neighbours (`A1` left, `B1` above), the HMVP-IBC history table, and zero-BV
/// padding (ITU-T Rec. H.266 §8.6.2.2–§8.6.2.4, VTM `UnitTools.cpp:1780-1890`).
pub fn derive_ibc_merge_candidates(
    left_bv: Option<Mv>,
    above_bv: Option<Mv>,
    hmvp_ibc: &[Mv],
    max_num_ibc_cand: usize,
) -> Vec<Mv> {
    let cap = max_num_ibc_cand.clamp(1, 6);
    let mut list: Vec<Mv> = Vec::with_capacity(cap);
    if let Some(a1) = left_bv {
        list.push(a1);
    }
    if let Some(b1) = above_bv {
        if list.first() != Some(&b1) && list.len() < cap {
            list.push(b1);
        }
    }
    for &hbv in hmvp_ibc.iter().rev() {
        if list.len() >= cap {
            break;
        }
        if !list.contains(&hbv) {
            list.push(hbv);
        }
    }
    while list.len() < cap {
        list.push(Mv::from_int_pel(
            -(w_default_ibc_offset(list.len()) as i32),
            0,
        ));
    }
    list
}

#[inline]
fn w_default_ibc_offset(idx: usize) -> usize {
    4 * (idx + 1)
}

/// Reconstruct a luma or chroma block using Intra Block Copy (IBC) integer-pel block
/// vector `(bv_x_pel, bv_y_pel)` from the already-reconstructed region of `recon_plane`
/// (ITU-T Rec. H.266 §8.6.3, VTM `InterPrediction.cpp:1405-1465`).
pub fn predict_ibc_block(
    recon_plane: &Plane,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    bv_x_pel: isize,
    bv_y_pel: isize,
) -> Vec<u8> {
    let mut out = vec![128u8; w * h];
    for y in 0..h {
        let ry = (by as isize + y as isize + bv_y_pel).clamp(0, recon_plane.height as isize - 1)
            as usize;
        for x in 0..w {
            let rx = (bx as isize + x as isize + bv_x_pel).clamp(0, recon_plane.width as isize - 1)
                as usize;
            out[y * w + x] = recon_plane.get(rx, ry);
        }
    }
    out
}

/// Search for the best valid integer-pel Intra Block Copy (IBC) block vector `(bv_x_pel, bv_y_pel)`
/// in the current CTU and left CTU for screen-content encoding.
#[allow(clippy::too_many_arguments)]
pub fn search_ibc_block_vector(
    recon_plane: &Plane,
    src_plane: &Plane,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    ctu_size: usize,
) -> Option<(isize, isize, u64)> {
    let mut best: Option<(isize, isize, u64)> = None;
    let min_dx = -(bx.min(ctu_size) as isize);
    let min_dy = -((by % ctu_size.max(32)) as isize);
    for dy in (min_dy..=0).step_by(2) {
        for dx in (min_dx..=0).step_by(2) {
            if !is_ibc_bv_valid(
                bx,
                by,
                w,
                h,
                dx,
                dy,
                ctu_size,
                recon_plane.width,
                recon_plane.height,
            ) {
                continue;
            }
            let mut sad = 0u64;
            for y in 0..h {
                let ry = (by as isize + y as isize + dy) as usize;
                for x in 0..w {
                    let rx = (bx as isize + x as isize + dx) as usize;
                    sad += u64::from(
                        recon_plane
                            .get(rx, ry)
                            .abs_diff(src_plane.get(bx + x, by + y)),
                    );
                }
            }
            if best.map_or(true, |(_, _, b_sad)| sad < b_sad) {
                best = Some((dx, dy, sad));
            }
        }
    }
    best
}

/// Unit scaling ratio (`1 << 14 = 16384`) for Reference Picture Resampling (RPR,
/// ITU-T Rec. H.266 §8.5.6.3.1 Eq. 944–945).
pub const RPR_SCALE_1X: u32 = 1 << 14;

/// Normative 14-bit fixed-point horizontal and vertical Reference Picture Resampling (RPR)
/// scaling ratios `(RefPicScale[i][j][0], RefPicScale[i][j][1])`
/// (ITU-T Rec. H.266 §8.5.6.3.1, VTM `Slice.cpp:1395-1425`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RprScalingRatio {
    /// Horizontal scaling ratio in 2.14 fixed-point (`16384` = 1.0x).
    pub hor_scale: u32,
    /// Vertical scaling ratio in 2.14 fixed-point (`16384` = 1.0x).
    pub ver_scale: u32,
}

impl Default for RprScalingRatio {
    fn default() -> Self {
        Self {
            hor_scale: RPR_SCALE_1X,
            ver_scale: RPR_SCALE_1X,
        }
    }
}

impl RprScalingRatio {
    /// True when either horizontal or vertical scaling differs from `1.0x` (`16384`).
    #[inline]
    pub fn is_scaled(self) -> bool {
        self.hor_scale != RPR_SCALE_1X || self.ver_scale != RPR_SCALE_1X
    }
}

/// Derive the normative 14-bit fixed-point RPR scaling ratio between a reference picture's
/// conformance window size `(ref_vis_w, ref_vis_h)` and the current picture's conformance
/// window size `(cur_vis_w, cur_vis_h)` (ITU-T Rec. H.266 §7.4.8 Eq. 142, VTM `Slice.cpp:1395-1425`).
#[inline]
pub fn derive_rpr_scaling_ratio(
    ref_vis_w: u32,
    ref_vis_h: u32,
    cur_vis_w: u32,
    cur_vis_h: u32,
) -> RprScalingRatio {
    let cw = u64::from(cur_vis_w.max(1));
    let ch = u64::from(cur_vis_h.max(1));
    let hor_scale = (((u64::from(ref_vis_w.max(1)) << 14) + (cw >> 1)) / cw) as u32;
    let ver_scale = (((u64::from(ref_vis_h.max(1)) << 14) + (ch >> 1)) / ch) as u32;
    RprScalingRatio {
        hor_scale,
        ver_scale,
    }
}

/// Normative luma motion compensation with Reference Picture Resampling (RPR) scaling
/// ratio `scale` (ITU-T Rec. H.266 §8.5.6.3.1 Eq. 944–952, VTM `InterPrediction.cpp:415-610`).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_luma_rpr_block(
    ref_plane: &Plane,
    bx: isize,
    by: isize,
    w: usize,
    h: usize,
    mv: Mv,
    scale: RprScalingRatio,
) -> Vec<u8> {
    if !scale.is_scaled() {
        return interpolate_luma_block(ref_plane, bx, by, w, h, mv, false, false, false)
            .into_iter()
            .map(|v| v.clamp(0, 255) as u8)
            .collect();
    }
    let get_p = |x: isize, y: isize| -> i32 {
        let cx = x.clamp(0, ref_plane.width as isize - 1) as usize;
        let cy = y.clamp(0, ref_plane.height as isize - 1) as usize;
        i32::from(ref_plane.get(cx, cy))
    };
    let mut out = vec![0u8; w * h];
    // H.266 Eq. 944-949: reference position in 1/16-pel units
    let ref_x_base = ((bx as i64) << 4) + i64::from(mv.hor);
    let ref_y_base = ((by as i64) << 4) + i64::from(mv.ver);

    for y in 0..h {
        let cur_y_16 = ref_y_base + ((y as i64) << 4);
        let scaled_y_16 = ((cur_y_16 * i64::from(scale.ver_scale) + (1 << 13)) >> 14) as isize;
        let iy = scaled_y_16 >> 4;
        let fy = (scaled_y_16 & 15) as usize;
        let fv = &LUMA_FILTER_8TAP[fy];

        for x in 0..w {
            let cur_x_16 = ref_x_base + ((x as i64) << 4);
            let scaled_x_16 = ((cur_x_16 * i64::from(scale.hor_scale) + (1 << 13)) >> 14) as isize;
            let ix = scaled_x_16 >> 4;
            let fx = (scaled_x_16 & 15) as usize;
            let fh = &LUMA_FILTER_8TAP[fx];

            let mut sum_v = 0i32;
            for ky in 0..8 {
                let py = iy + ky as isize - 3;
                let mut sum_h = 0i32;
                for kx in 0..8 {
                    sum_h += fh[kx] * get_p(ix + kx as isize - 3, py);
                }
                sum_v += fv[ky] * ((sum_h + 32) >> 6);
            }
            out[y * w + x] = ((sum_v + 32) >> 6).clamp(0, 255) as u8;
        }
    }
    out
}

/// Normative chroma motion compensation with Reference Picture Resampling (RPR) scaling
/// ratio `scale` for any [`ChromaFormatIdc`] (ITU-T Rec. H.266 §8.5.6.3.1 Eq. 950–952).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_chroma_rpr_block(
    ref_plane: &Plane,
    bx_c: isize,
    by_c: isize,
    cw: usize,
    ch: usize,
    luma_mv: Mv,
    scale: RprScalingRatio,
    chroma_format: ChromaFormatIdc,
) -> Vec<u8> {
    if !scale.is_scaled() {
        return interpolate_chroma_block_format(
            ref_plane,
            bx_c,
            by_c,
            cw,
            ch,
            luma_mv,
            false,
            chroma_format,
        )
        .into_iter()
        .map(|v| v.clamp(0, 255) as u8)
        .collect();
    }
    let get_p = |x: isize, y: isize| -> i32 {
        let cx = x.clamp(0, ref_plane.width as isize - 1) as usize;
        let cy = y.clamp(0, ref_plane.height as isize - 1) as usize;
        i32::from(ref_plane.get(cx, cy))
    };
    let shift_x = if chroma_format.sub_width_c() == 1 {
        1
    } else {
        0
    };
    let shift_y = if chroma_format.sub_height_c() == 1 {
        1
    } else {
        0
    };
    let ref_x_base_32 = ((bx_c as i64) << 5) + (i64::from(luma_mv.hor) << shift_x);
    let ref_y_base_32 = ((by_c as i64) << 5) + (i64::from(luma_mv.ver) << shift_y);

    let mut out = vec![0u8; cw * ch];
    for y in 0..ch {
        let cur_y_32 = ref_y_base_32 + ((y as i64) << 5);
        let scaled_y_32 = ((cur_y_32 * i64::from(scale.ver_scale) + (1 << 13)) >> 14) as isize;
        let iy = scaled_y_32 >> 5;
        let fy = (scaled_y_32 & 31) as usize;
        let fv = &CHROMA_FILTER_4TAP[fy];

        for x in 0..cw {
            let cur_x_32 = ref_x_base_32 + ((x as i64) << 5);
            let scaled_x_32 = ((cur_x_32 * i64::from(scale.hor_scale) + (1 << 13)) >> 14) as isize;
            let ix = scaled_x_32 >> 5;
            let fx = (scaled_x_32 & 31) as usize;
            let fh = &CHROMA_FILTER_4TAP[fx];

            let mut sum_v = 0i32;
            for ky in 0..4 {
                let py = iy + ky as isize - 1;
                let mut sum_h = 0i32;
                for kx in 0..4 {
                    sum_h += fh[kx] * get_p(ix + kx as isize - 1, py);
                }
                sum_v += fv[ky] * ((sum_h + 32) >> 6);
            }
            out[y * cw + x] = ((sum_v + 32) >> 6).clamp(0, 255) as u8;
        }
    }
    out
}

/// Normative 4-tap chroma fractional motion compensation on a 16-bit [`Plane16`] for
/// `4:0:0`, `4:2:0`, `4:2:2`, and `4:4:4` chroma formats (`bit_depth` in `8..=12`,
/// ITU-T Rec. H.266 §8.5.6.3.1, §8.5.6.3.3, VTM `InterPrediction.cpp:415-520`).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_chroma_block_format_16(
    ref_plane: &Plane16,
    bx_chroma: isize,
    by_chroma: isize,
    cw: usize,
    ch: usize,
    luma_mv: Mv,
    for_bi_pred: bool,
    chroma_format: ChromaFormatIdc,
) -> Vec<i32> {
    interpolate_chroma_block_format_16_dmvr(
        ref_plane,
        bx_chroma,
        by_chroma,
        cw,
        ch,
        luma_mv,
        for_bi_pred,
        chroma_format,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn interpolate_chroma_block_format_16_dmvr(
    ref_plane: &Plane16,
    bx_chroma: isize,
    by_chroma: isize,
    cw: usize,
    ch: usize,
    luma_mv: Mv,
    for_bi_pred: bool,
    chroma_format: ChromaFormatIdc,
    base_mv: Option<Mv>,
) -> Vec<i32> {
    if cw == 0 || ch == 0 || !chroma_format.is_chroma_enabled() {
        return Vec::new();
    }
    let mv_cx_32 = luma_mv.hor
        * if chroma_format.sub_width_c() == 1 {
            2
        } else {
            1
        };
    let mv_cy_32 = luma_mv.ver
        * if chroma_format.sub_height_c() == 1 {
            2
        } else {
            1
        };
    let dx = (mv_cx_32 >> 5) as isize;
    let dy = (mv_cy_32 >> 5) as isize;
    let fx = (mv_cx_32 & 31) as usize;
    let fy = (mv_cy_32 & 31) as usize;
    let bd = i32::from(ref_plane.bit_depth.clamp(8, 12));
    let max_val = (1i32 << bd) - 1;

    let bound = chroma_dmvr_tap_bounds(
        bx_chroma,
        by_chroma,
        cw,
        ch,
        base_mv,
        chroma_format.sub_width_c(),
        chroma_format.sub_height_c(),
    );
    let get_p = |x: isize, y: isize| -> i32 {
        let (x, y) = bound(x, y);
        let cx = x.clamp(0, ref_plane.width as isize - 1) as usize;
        let cy = y.clamp(0, ref_plane.height as isize - 1) as usize;
        i32::from(ref_plane.get(cx, cy))
    };

    let head_room = (14 - bd).max(2);
    let shift1 = 6 - head_room;
    let shift2 = if for_bi_pred { 6 } else { 6 + head_room };
    let add2 = if for_bi_pred { 0 } else { 1i32 << (shift2 - 1) };

    let mut out = vec![0i32; cw * ch];
    if fx == 0 && fy == 0 {
        for y in 0..ch {
            for x in 0..cw {
                let s = get_p(bx_chroma + x as isize + dx, by_chroma + y as isize + dy);
                out[y * cw + x] = if for_bi_pred {
                    (s << head_room) - (1 << (bd + head_room - 1))
                } else {
                    s
                };
            }
        }
        return out;
    }

    if fy == 0 {
        let fh = &CHROMA_FILTER_4TAP[fx];
        for y in 0..ch {
            let py = by_chroma + y as isize + dy;
            for x in 0..cw {
                let px = bx_chroma + x as isize + dx;
                let mut sum = 0i32;
                for k in 0..4 {
                    sum += fh[k] * get_p(px + k as isize - 1, py);
                }
                if for_bi_pred {
                    out[y * cw + x] = (sum >> shift1) - (1 << (bd + head_room - 1));
                } else {
                    out[y * cw + x] = ((sum + 32) >> 6).clamp(0, max_val);
                }
            }
        }
        return out;
    }

    if fx == 0 {
        let fv = &CHROMA_FILTER_4TAP[fy];
        for y in 0..ch {
            let py = by_chroma + y as isize + dy;
            for x in 0..cw {
                let px = bx_chroma + x as isize + dx;
                let mut sum = 0i32;
                for k in 0..4 {
                    sum += fv[k] * get_p(px, py + k as isize - 1);
                }
                if for_bi_pred {
                    out[y * cw + x] = (sum >> shift1) - (1 << (bd + head_room - 1));
                } else {
                    out[y * cw + x] = ((sum + 32) >> 6).clamp(0, max_val);
                }
            }
        }
        return out;
    }

    let fh = &CHROMA_FILTER_4TAP[fx];
    let fv = &CHROMA_FILTER_4TAP[fy];
    let tmp_h = ch + 3;
    let mut tmp = vec![0i32; cw * tmp_h];
    for ty in 0..tmp_h {
        let py = by_chroma + ty as isize - 1 + dy;
        for x in 0..cw {
            let px = bx_chroma + x as isize + dx;
            let mut sum = 0i32;
            for k in 0..4 {
                sum += fh[k] * get_p(px + k as isize - 1, py);
            }
            tmp[ty * cw + x] = sum >> shift1;
        }
    }

    for y in 0..ch {
        for x in 0..cw {
            let mut sum = 0i32;
            for k in 0..4 {
                sum += fv[k] * tmp[(y + k) * cw + x];
            }
            if for_bi_pred {
                out[y * cw + x] = (sum >> shift2) - (1 << (bd + head_room - 1));
            } else {
                out[y * cw + x] = ((sum + add2) >> shift2).clamp(0, max_val);
            }
        }
    }
    out
}

/// Combine two 14-bit bi-prediction buffers (`pred0`, `pred1`) at `bit_depth` (`8..=12`)
/// using CU-level BCW weights (`bcw_idx` in `0..5`, ITU-T Rec. H.266 §8.5.6.6,
/// VTM `Buffer.cpp:325-352`).
pub fn weighted_average_bi_16(
    pred0: &[i32],
    pred1: &[i32],
    bcw_idx: u8,
    bit_depth: u8,
) -> Vec<u16> {
    let bd = i32::from(bit_depth.clamp(8, 12));
    let max_val = (1i32 << bd) - 1;
    let w1 = BCW_WEIGHTS[(bcw_idx as usize).min(4)];
    let w0 = 8 - w1;
    let head_room = (14 - bd).max(2);
    let shift_num = head_room + 3;
    let internal_offs = 1i32 << (bd + head_room - 1);
    let offset = (1i32 << (shift_num - 1)) + (internal_offs << 3);

    pred0
        .iter()
        .zip(pred1.iter())
        .map(|(&p0, &p1)| (((p0 * w0 + p1 * w1 + offset) >> shift_num).clamp(0, max_val)) as u16)
        .collect()
}

/// Normative 16-bit luma motion compensation with Reference Picture Resampling (RPR)
/// scaling ratio `scale` (`H.266 §8.5.6.3.1 Eq. 944–952`, VTM `InterPrediction.cpp:2172-2310`).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_luma_rpr_block_16(
    ref_plane: &Plane16,
    bx: isize,
    by: isize,
    w: usize,
    h: usize,
    mv: Mv,
    scale: RprScalingRatio,
) -> Vec<u16> {
    let bd = i32::from(ref_plane.bit_depth.clamp(8, 12));
    let max_val = (1i32 << bd) - 1;
    if !scale.is_scaled() {
        return interpolate_luma_block_16(ref_plane, bx, by, w, h, mv, false, false, false)
            .into_iter()
            .map(|v| v.clamp(0, max_val) as u16)
            .collect();
    }
    let get_p = |x: isize, y: isize| -> i32 {
        let cx = x.clamp(0, ref_plane.width as isize - 1) as usize;
        let cy = y.clamp(0, ref_plane.height as isize - 1) as usize;
        i32::from(ref_plane.get(cx, cy))
    };
    let mut out = vec![0u16; w * h];
    let ref_x_base = ((bx as i64) << 4) + i64::from(mv.hor);
    let ref_y_base = ((by as i64) << 4) + i64::from(mv.ver);

    for y in 0..h {
        let cur_y_16 = ref_y_base + ((y as i64) << 4);
        let scaled_y_16 = ((cur_y_16 * i64::from(scale.ver_scale) + (1 << 13)) >> 14) as isize;
        let iy = scaled_y_16 >> 4;
        let fy = (scaled_y_16 & 15) as usize;
        let fv = &LUMA_FILTER_8TAP[fy];

        for x in 0..w {
            let cur_x_16 = ref_x_base + ((x as i64) << 4);
            let scaled_x_16 = ((cur_x_16 * i64::from(scale.hor_scale) + (1 << 13)) >> 14) as isize;
            let ix = scaled_x_16 >> 4;
            let fx = (scaled_x_16 & 15) as usize;
            let fh = &LUMA_FILTER_8TAP[fx];

            let mut sum_v = 0i32;
            for ky in 0..8 {
                let py = iy + ky as isize - 3;
                let mut sum_h = 0i32;
                for kx in 0..8 {
                    sum_h += fh[kx] * get_p(ix + kx as isize - 3, py);
                }
                sum_v += fv[ky] * ((sum_h + 32) >> 6);
            }
            out[y * w + x] = ((sum_v + 32) >> 6).clamp(0, max_val) as u16;
        }
    }
    out
}

/// Normative 16-bit chroma motion compensation with Reference Picture Resampling (RPR)
/// scaling ratio `scale` for any [`ChromaFormatIdc`] (`H.266 §8.5.6.3.1 Eq. 950–952`).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_chroma_rpr_block_16(
    ref_plane: &Plane16,
    bx_c: isize,
    by_c: isize,
    cw: usize,
    ch: usize,
    luma_mv: Mv,
    scale: RprScalingRatio,
    chroma_format: ChromaFormatIdc,
) -> Vec<u16> {
    if cw == 0 || ch == 0 || !chroma_format.is_chroma_enabled() {
        return Vec::new();
    }
    let bd = i32::from(ref_plane.bit_depth.clamp(8, 12));
    let max_val = (1i32 << bd) - 1;
    if !scale.is_scaled() {
        return interpolate_chroma_block_format_16(
            ref_plane,
            bx_c,
            by_c,
            cw,
            ch,
            luma_mv,
            false,
            chroma_format,
        )
        .into_iter()
        .map(|v| v.clamp(0, max_val) as u16)
        .collect();
    }
    let get_p = |x: isize, y: isize| -> i32 {
        let cx = x.clamp(0, ref_plane.width as isize - 1) as usize;
        let cy = y.clamp(0, ref_plane.height as isize - 1) as usize;
        i32::from(ref_plane.get(cx, cy))
    };
    let shift_x = if chroma_format.sub_width_c() == 1 {
        1
    } else {
        0
    };
    let shift_y = if chroma_format.sub_height_c() == 1 {
        1
    } else {
        0
    };
    let ref_x_base_32 = ((bx_c as i64) << 5) + (i64::from(luma_mv.hor) << shift_x);
    let ref_y_base_32 = ((by_c as i64) << 5) + (i64::from(luma_mv.ver) << shift_y);

    let mut out = vec![0u16; cw * ch];
    for y in 0..ch {
        let cur_y_32 = ref_y_base_32 + ((y as i64) << 5);
        let scaled_y_32 = ((cur_y_32 * i64::from(scale.ver_scale) + (1 << 13)) >> 14) as isize;
        let iy = scaled_y_32 >> 5;
        let fy = (scaled_y_32 & 31) as usize;
        let fv = &CHROMA_FILTER_4TAP[fy];

        for x in 0..cw {
            let cur_x_32 = ref_x_base_32 + ((x as i64) << 5);
            let scaled_x_32 = ((cur_x_32 * i64::from(scale.hor_scale) + (1 << 13)) >> 14) as isize;
            let ix = scaled_x_32 >> 5;
            let fx = (scaled_x_32 & 31) as usize;
            let fh = &CHROMA_FILTER_4TAP[fx];

            let mut sum_v = 0i32;
            for ky in 0..4 {
                let py = iy + ky as isize - 1;
                let mut sum_h = 0i32;
                for kx in 0..4 {
                    sum_h += fh[kx] * get_p(ix + kx as isize - 1, py);
                }
                sum_v += fv[ky] * ((sum_h + 32) >> 6);
            }
            out[y * cw + x] = ((sum_v + 32) >> 6).clamp(0, max_val) as u16;
        }
    }
    out
}

/// BDOF kernel at `bit_depth` (`8..=12`) with VTM raw-reference one-pixel border samples
/// (ITU-T Rec. H.266 §8.5.6.5 Eq. 951–968).
#[allow(clippy::too_many_arguments)]
fn apply_bdof_luma_ext_neigh_16(
    pred0: &[i32],
    pred1: &[i32],
    ext0: &[i32],
    ext1: &[i32],
    w: usize,
    h: usize,
    bit_depth: u8,
) -> Vec<u16> {
    let bd = i32::from(bit_depth.clamp(8, 12));
    let max_val = (1i32 << bd) - 1;
    let head_room = (14 - bd).max(2);
    let internal_offs = 1i32 << (bd + head_room - 1);
    let shift_num = head_room + 1; // H.266 §8.5.6.5 shift4 = Max(3, 15 - BitDepth)
    let offset = (1i32 << (shift_num - 1)) + 2 * internal_offs;
    let limit = 15i32;

    let ext_w = w + 2;
    let ext_h = h + 2;
    let pad_buf = |src: &[i32], ext: Option<&[i32]>| -> Vec<i32> {
        let mut p = vec![0i32; ext_w * ext_h];
        for y in 0..h {
            let sy = y + 1;
            p[sy * ext_w] = ext.map_or(src[y * w], |e| e[sy * ext_w]);
            for x in 0..w {
                p[sy * ext_w + x + 1] = src[y * w + x];
            }
            p[sy * ext_w + w + 1] = ext.map_or(src[y * w + w - 1], |e| e[sy * ext_w + w + 1]);
        }
        for x in 0..ext_w {
            let rep_top = if x == 0 {
                src[0]
            } else if x <= w {
                src[x - 1]
            } else {
                src[w - 1]
            };
            p[x] = ext.map_or(rep_top, |e| e[x]);
            let rep_bot = if x == 0 {
                src[(h - 1) * w]
            } else if x <= w {
                src[(h - 1) * w + x - 1]
            } else {
                src[(h - 1) * w + w - 1]
            };
            p[(h + 1) * ext_w + x] = ext.map_or(rep_bot, |e| e[(h + 1) * ext_w + x]);
        }
        p
    };
    let p0 = pad_buf(pred0, None);
    let p1 = pad_buf(pred1, None);
    let g0 = pad_buf(pred0, Some(ext0));
    let g1 = pad_buf(pred1, Some(ext1));

    let compute_grads = |p: &[i32]| -> (Vec<i32>, Vec<i32>) {
        let mut gx = vec![0i32; ext_w * ext_h];
        let mut gy = vec![0i32; ext_w * ext_h];
        for y in 1..=h {
            for x in 1..=w {
                let idx = y * ext_w + x;
                gx[idx] = (p[idx + 1] >> 6) - (p[idx - 1] >> 6);
                gy[idx] = (p[idx + ext_w] >> 6) - (p[idx - ext_w] >> 6);
            }
            gx[y * ext_w] = gx[y * ext_w + 1];
            gx[y * ext_w + w + 1] = gx[y * ext_w + w];
            gy[y * ext_w] = gy[y * ext_w + 1];
            gy[y * ext_w + w + 1] = gy[y * ext_w + w];
        }
        for x in 0..ext_w {
            gx[x] = gx[ext_w + x];
            gx[(h + 1) * ext_w + x] = gx[h * ext_w + x];
            gy[x] = gy[ext_w + x];
            gy[(h + 1) * ext_w + x] = gy[h * ext_w + x];
        }
        (gx, gy)
    };

    let (gx0, gy0) = compute_grads(&g0);
    let (gx1, gy1) = compute_grads(&g1);

    let mut dst = vec![0u16; w * h];
    for yu in 0..(h >> 2) {
        for xu in 0..(w >> 2) {
            let mut sum_abs_gx = 0i32;
            let mut sum_abs_gy = 0i32;
            let mut sum_dix = 0i32;
            let mut sum_diy = 0i32;
            let mut sum_sign_gy_gx = 0i32;

            for dy in 0..6 {
                let py = yu * 4 + dy;
                for dx in 0..6 {
                    let px = xu * 4 + dx;
                    let idx = py * ext_w + px;
                    let tmp_gx = (gx0[idx] + gx1[idx]) >> 1;
                    let tmp_gy = (gy0[idx] + gy1[idx]) >> 1;
                    let tmp_di = (p1[idx] >> 4) - (p0[idx] >> 4);
                    sum_abs_gx += tmp_gx.abs();
                    sum_abs_gy += tmp_gy.abs();
                    sum_dix += if tmp_gx < 0 {
                        -tmp_di
                    } else if tmp_gx == 0 {
                        0
                    } else {
                        tmp_di
                    };
                    sum_diy += if tmp_gy < 0 {
                        -tmp_di
                    } else if tmp_gy == 0 {
                        0
                    } else {
                        tmp_di
                    };
                    sum_sign_gy_gx += if tmp_gy < 0 {
                        -tmp_gx
                    } else if tmp_gy == 0 {
                        0
                    } else {
                        tmp_gx
                    };
                }
            }

            let tmpx = if sum_abs_gx == 0 {
                0
            } else {
                right_shift_msb(4 * sum_dix, sum_abs_gx).clamp(-limit, limit)
            };
            let tmp_data = (sum_sign_gy_gx * tmpx) >> 1;
            let tmpy = if sum_abs_gy == 0 {
                0
            } else {
                right_shift_msb(4 * sum_diy - tmp_data, sum_abs_gy).clamp(-limit, limit)
            };

            for dy in 0..4 {
                let y = yu * 4 + dy;
                for dx in 0..4 {
                    let x = xu * 4 + dx;
                    let idx = (y + 1) * ext_w + (x + 1);
                    let b = tmpx * (gx0[idx] - gx1[idx]) + tmpy * (gy0[idx] - gy1[idx]);
                    dst[y * w + x] =
                        ((p0[idx] + p1[idx] + b + offset) >> shift_num).clamp(0, max_val) as u16;
                }
            }
        }
    }
    dst
}

#[inline]
fn wp_luma_entry_active(entry: &super::wp_vb::RefWeightEntry, luma_log2_denom: u8) -> bool {
    entry.luma_weight_flag
        || entry.luma_weight != (1i32 << luma_log2_denom)
        || entry.luma_offset != 0
}

#[inline]
fn wp_chroma_entry_active(entry: &super::wp_vb::RefWeightEntry, chroma_log2_denom: u8) -> bool {
    let id = 1i32 << chroma_log2_denom;
    entry.chroma_weight_flag
        || entry.chroma_weight[0] != id
        || entry.chroma_weight[1] != id
        || entry.chroma_offset[0] != 0
        || entry.chroma_offset[1] != 0
}

/// Native-depth affine 4x4 luma prediction in centered internal precision.
/// H.266 §8.5.6.3.2 Table 30 and §8.5.6.4.
pub(crate) fn affine_luma_internal_16(
    plane: &Plane16,
    bx: usize,
    by: usize,
    mv: Mv,
    prof: Option<(&[i32; 16], &[i32; 16])>,
) -> Vec<i32> {
    let mut pred =
        interpolate_luma_block_16(plane, bx as isize, by as isize, 4, 4, mv, true, true, false);
    let Some((dx, dy)) = prof else {
        return pred;
    };
    let head_room = (14 - i32::from(plane.bit_depth)).max(2);
    let mut extended = [0i32; 36];
    let ox = bx as isize + ((mv.hor + 8) >> 4) as isize - 1;
    let oy = by as isize + ((mv.ver + 8) >> 4) as isize - 1;
    for y in 0..6 {
        for x in 0..6 {
            extended[y * 6 + x] = if x == 0 || y == 0 || x == 5 || y == 5 {
                (sample_clamped_16(plane, ox + x as isize, oy + y as isize) << head_room)
                    - IF_INTERNAL_OFFS
            } else {
                pred[(y - 1) * 4 + x - 1]
            };
        }
    }
    let limit = 1i32 << 13.max(i32::from(plane.bit_depth) + 1);
    for y in 0..4 {
        for x in 0..4 {
            let i = y * 4 + x;
            let j = (y + 1) * 6 + x + 1;
            let gx = (extended[j + 1] >> 6) - (extended[j - 1] >> 6);
            let gy = (extended[j + 6] >> 6) - (extended[j - 6] >> 6);
            pred[i] += (gx * dx[i] + gy * dy[i]).clamp(-limit, limit - 1);
        }
    }
    pred
}

/// H.266 §8.5.6.6: combine native-depth, centered intermediate predictions
/// after affine interpolation (and optional luma PROF).
pub(crate) fn combine_affine_predictions_16(
    pred: [Option<Vec<i32>>; 2],
    ref_idx: [i8; 2],
    bcw: u8,
    comp: usize,
    bit_depth: u8,
    wp: Option<&super::wp_vb::PredWeightTable>,
) -> Vec<i32> {
    let head_room = (14 - i32::from(bit_depth)).max(2);
    let max = (1i32 << bit_depth) - 1;
    let entry = |l: usize| {
        wp.and_then(|t| {
            let weights = if l == 0 { &t.l0_weights } else { &t.l1_weights };
            weights.get(usize::try_from(ref_idx[l]).ok()?)
        })
    };
    let denom = wp.map_or(0, |t| {
        if comp == 0 {
            t.luma_log2_weight_denom
        } else {
            t.chroma_log2_weight_denom
        }
    });
    let active = |l| {
        entry(l).is_some_and(|e| {
            if comp == 0 {
                wp_luma_entry_active(e, denom)
            } else {
                wp_chroma_entry_active(e, denom)
            }
        })
    };
    let weights = |l| {
        entry(l).map_or((1i32 << denom, 0), |e| {
            if comp == 0 {
                (e.luma_weight, e.luma_offset)
            } else {
                (e.chroma_weight[comp - 1], e.chroma_offset[comp - 1])
            }
        })
    };
    let unsigned = |p: Vec<i32>| {
        p.into_iter()
            .map(|v| v + IF_INTERNAL_OFFS)
            .collect::<Vec<_>>()
    };
    match pred {
        [Some(a), Some(b)] => if bcw == BCW_DEFAULT && (active(0) || active(1)) {
            let (w0, o0) = weights(0);
            let (w1, o1) = weights(1);
            super::wp_vb::apply_weighted_pred_bi(
                &unsigned(a),
                &unsigned(b),
                w0,
                o0,
                w1,
                o1,
                denom,
                bit_depth,
            )
        } else {
            weighted_average_bi_16(&a, &b, bcw, bit_depth)
        }
        .into_iter()
        .map(i32::from)
        .collect(),
        [Some(a), None] | [None, Some(a)] => {
            // The active list is determined by the valid reference index.
            let l = usize::from(ref_idx[0] < 0);
            if active(l) {
                let (w, o) = weights(l);
                super::wp_vb::apply_weighted_pred_uni(&unsigned(a), w, o, denom, bit_depth)
                    .into_iter()
                    .map(i32::from)
                    .collect()
            } else {
                a.into_iter()
                    .map(|v| {
                        ((v + IF_INTERNAL_OFFS + (1 << (head_room - 1))) >> head_room).clamp(0, max)
                    })
                    .collect()
            }
        }
        [None, None] => Vec::new(),
    }
}

/// Produce 8/10/12-bit luma and multi-chroma-format (`4:0:0`, `4:2:0`, `4:2:2`, `4:4:4`)
/// inter prediction blocks `(pred_y, pred_u, pred_v)` for a PU at luma position `(bx, by)`
/// of luma size `(w, h)` from [`Plane16`] reference planes.
///
/// Supports uni-prediction, bi-prediction with BCW (`BCW_WEIGHTS`), explicit weighted
/// prediction (`wp: Option<&PredWeightTable>`, H.266 §8.5.6.6.3), per-16x16 subblock
/// DMVR (`refine_dmvr_subblock_bd`, H.266 §8.5.3), and normative subblock BDOF gating
/// (`dmvr_sad >= 2 * sb_w * sb_h`, H.266 §8.5.6.5).
#[allow(clippy::too_many_arguments)]
pub fn predict_inter_pu_16(
    cand: &InterMergeCand,
    ref0_y: Option<&Plane16>,
    ref0_u: Option<&Plane16>,
    ref0_v: Option<&Plane16>,
    ref1_y: Option<&Plane16>,
    ref1_u: Option<&Plane16>,
    ref1_v: Option<&Plane16>,
    curr_poc: i32,
    ref0_poc: i32,
    ref1_poc: i32,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    bit_depth: u8,
    chroma_format: ChromaFormatIdc,
    wp: Option<&super::wp_vb::PredWeightTable>,
    enable_bdof: bool,
    enable_dmvr: bool,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    predict_inter_pu_16_with_dmvr(
        cand,
        ref0_y,
        ref0_u,
        ref0_v,
        ref1_y,
        ref1_u,
        ref1_v,
        curr_poc,
        ref0_poc,
        ref1_poc,
        bx,
        by,
        w,
        h,
        bit_depth,
        chroma_format,
        wp,
        enable_bdof,
        enable_dmvr,
        None,
    )
}

/// Same as [`predict_inter_pu_16`], optionally recording per-subblock DMVR-refined
/// motion vectors `(sb_x, sb_y, sb_w, sb_h, [mv0, mv1])` for deblocking and TMVP
/// (`H.266 §8.5.3.1`, VTM `CS::setRefinedMotionField`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn predict_inter_pu_16_with_dmvr(
    cand: &InterMergeCand,
    ref0_y: Option<&Plane16>,
    ref0_u: Option<&Plane16>,
    ref0_v: Option<&Plane16>,
    ref1_y: Option<&Plane16>,
    ref1_u: Option<&Plane16>,
    ref1_v: Option<&Plane16>,
    curr_poc: i32,
    ref0_poc: i32,
    ref1_poc: i32,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    bit_depth: u8,
    chroma_format: ChromaFormatIdc,
    wp: Option<&super::wp_vb::PredWeightTable>,
    enable_bdof: bool,
    enable_dmvr: bool,
    mut dmvr_out: Option<&mut Vec<(usize, usize, usize, usize, [Mv; 2])>>,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let bd = bit_depth.clamp(8, 12);
    let bd_i32 = i32::from(bd);
    let max_val = (1i32 << bd_i32) - 1;
    let mid_val = 1u16 << (bd - 1);
    let head_room = (14 - bd_i32).max(2);
    let internal_offs = 1i32 << (bd_i32 + head_room - 1);

    let has_chroma = chroma_format.is_chroma_enabled();
    let sub_w = chroma_format.sub_width_c();
    let sub_h = chroma_format.sub_height_c();
    let cw = if has_chroma { w / sub_w } else { 0 };
    let ch = if has_chroma { h / sub_h } else { 0 };
    let cx = (bx / sub_w) as isize;
    let cy = (by / sub_h) as isize;

    let f0 = cand.mv_field[0];
    let f1 = cand.mv_field[1];
    let has_l0 = (cand.inter_dir & 1) != 0 && f0.is_valid() && ref0_y.is_some();
    let has_l1 = (cand.inter_dir & 2) != 0 && f1.is_valid() && ref1_y.is_some();

    let to_unsigned_internal =
        |buf: &[i32]| -> Vec<i32> { buf.iter().map(|&v| v + internal_offs).collect() };

    if has_l0 && has_l1 {
        let r0_y = ref0_y.expect("checked is_some");
        let r1_y = ref1_y.expect("checked is_some");
        let ref_idx0 = f0.ref_idx.max(0) as usize;
        let ref_idx1 = f1.ref_idx.max(0) as usize;

        let wp_l0 = wp.and_then(|t| t.l0_weights.get(ref_idx0));
        let wp_l1 = wp.and_then(|t| t.l1_weights.get(ref_idx1));
        let use_wp_luma = wp.is_some_and(|t| {
            cand.bcw_idx == BCW_DEFAULT
                && (wp_l0.is_some_and(|e| wp_luma_entry_active(e, t.luma_log2_weight_denom))
                    || wp_l1.is_some_and(|e| wp_luma_entry_active(e, t.luma_log2_weight_denom)))
        });
        let use_wp_chroma = has_chroma
            && wp.is_some_and(|t| {
                cand.bcw_idx == BCW_DEFAULT
                    && (wp_l0
                        .is_some_and(|e| wp_chroma_entry_active(e, t.chroma_log2_weight_denom))
                        || wp_l1
                            .is_some_and(|e| wp_chroma_entry_active(e, t.chroma_log2_weight_denom)))
            });

        let sym_poc = (curr_poc - ref0_poc) == -(curr_poc - ref1_poc);

        let dmvr_applied = enable_dmvr
            && !use_wp_luma
            && !use_wp_chroma
            && sym_poc
            && cand.bcw_idx == BCW_DEFAULT
            && w >= 8
            && h >= 8
            && w * h >= 128;

        let use_bdof = enable_bdof
            && !use_wp_luma
            && sym_poc
            && cand.bcw_idx == BCW_DEFAULT
            && w >= 8
            && h >= 8
            && w * h >= 128;

        if dmvr_applied || use_bdof {
            let sb_w = w.min(16);
            let sb_h = h.min(16);
            let mut pred_y = vec![0u16; w * h];
            let mut pred_u = vec![mid_val; cw * ch];
            let mut pred_v = vec![mid_val; cw * ch];

            let border_sb_16 = |plane: &Plane16,
                                sbx: isize,
                                sby: isize,
                                sw: usize,
                                sh: usize,
                                mv: Mv,
                                base_mv: Option<Mv>|
             -> Vec<i32> {
                let ew = sw + 2;
                let eh = sh + 2;
                let mut ext = vec![0i32; ew * eh];
                let fx = (mv.hor >> 4) as isize;
                let fy = (mv.ver >> 4) as isize;
                let xo = isize::from((mv.hor & 15) < 8);
                let yo = isize::from((mv.ver & 15) < 8);
                let dmvr_bounds = base_mv.map(|bmv| {
                    let ox = sbx + (bmv.hor >> 4) as isize;
                    let oy = sby + (bmv.ver >> 4) as isize;
                    (ox - 3, ox + sw as isize + 3, oy - 3, oy + sh as isize + 3)
                });
                let raw = |px: isize, py: isize| {
                    let (px, py) = match dmvr_bounds {
                        Some((min_x, max_x, min_y, max_y)) => {
                            (px.clamp(min_x, max_x), py.clamp(min_y, max_y))
                        }
                        None => (px, py),
                    };
                    (sample_clamped_16(plane, px, py) << head_room) - internal_offs
                };
                for i in 0..ew {
                    ext[i] = raw(sbx + fx - xo + i as isize, sby + fy - yo);
                    ext[(eh - 1) * ew + i] = raw(
                        sbx + fx - xo + i as isize,
                        sby + fy + (sh + 1) as isize - yo,
                    );
                }
                for r in 0..sh {
                    let row = (r + 1) * ew;
                    let py = sby + fy + 1 - yo + r as isize;
                    ext[row] = raw(sbx + fx - xo, py);
                    ext[row + ew - 1] = raw(sbx + fx - xo + (ew - 1) as isize, py);
                }
                ext
            };

            for sy in (0..h).step_by(sb_h) {
                let cur_h = sb_h.min(h - sy);
                for sx in (0..w).step_by(sb_w) {
                    let cur_w = sb_w.min(w - sx);
                    let sbx = (bx + sx) as isize;
                    let sby = (by + sy) as isize;

                    let (mv0, mv1, dmvr_sad) = if dmvr_applied {
                        let res = refine_dmvr_subblock_bd(
                            r0_y, r1_y, sbx, sby, cur_w, cur_h, f0.mv, f1.mv, bd,
                        );
                        if let Some(out) = dmvr_out.as_deref_mut() {
                            out.push((
                                bx + sx,
                                by + sy,
                                cur_w,
                                cur_h,
                                [res.0.clip_to_storage(), res.1.clip_to_storage()],
                            ));
                        }
                        res
                    } else {
                        (f0.mv, f1.mv, 0)
                    };

                    let y0 = interpolate_luma_block_16_dmvr(
                        r0_y,
                        sbx,
                        sby,
                        cur_w,
                        cur_h,
                        mv0,
                        true,
                        false,
                        cand.use_alt_hpel_if,
                        dmvr_applied.then_some(f0.mv),
                    );
                    let y1 = interpolate_luma_block_16_dmvr(
                        r1_y,
                        sbx,
                        sby,
                        cur_w,
                        cur_h,
                        mv1,
                        true,
                        false,
                        cand.use_alt_hpel_if,
                        dmvr_applied.then_some(f1.mv),
                    );

                    let apply_sb_bdof =
                        use_bdof && (!dmvr_applied || dmvr_sad >= 2 * (cur_w * cur_h) as i64);
                    let sb_y = if apply_sb_bdof {
                        let e0 = border_sb_16(
                            r0_y,
                            sbx,
                            sby,
                            cur_w,
                            cur_h,
                            mv0,
                            dmvr_applied.then_some(f0.mv),
                        );
                        let e1 = border_sb_16(
                            r1_y,
                            sbx,
                            sby,
                            cur_w,
                            cur_h,
                            mv1,
                            dmvr_applied.then_some(f1.mv),
                        );
                        apply_bdof_luma_ext_neigh_16(&y0, &y1, &e0, &e1, cur_w, cur_h, bd)
                    } else {
                        weighted_average_bi_16(&y0, &y1, cand.bcw_idx, bd)
                    };
                    for r in 0..cur_h {
                        let dst_off = (sy + r) * w + sx;
                        let src_off = r * cur_w;
                        pred_y[dst_off..dst_off + cur_w]
                            .copy_from_slice(&sb_y[src_off..src_off + cur_w]);
                    }

                    if has_chroma && cw > 0 && ch > 0 {
                        let scw = cur_w / sub_w;
                        let sch = cur_h / sub_h;
                        let scx = cx + (sx / sub_w) as isize;
                        let scy = cy + (sy / sub_h) as isize;
                        if let (Some(r0_u), Some(r1_u)) = (ref0_u, ref1_u) {
                            let u0 = interpolate_chroma_block_format_16_dmvr(
                                r0_u,
                                scx,
                                scy,
                                scw,
                                sch,
                                mv0,
                                true,
                                chroma_format,
                                dmvr_applied.then_some(f0.mv),
                            );
                            let u1 = interpolate_chroma_block_format_16_dmvr(
                                r1_u,
                                scx,
                                scy,
                                scw,
                                sch,
                                mv1,
                                true,
                                chroma_format,
                                dmvr_applied.then_some(f1.mv),
                            );
                            let sb_u = weighted_average_bi_16(&u0, &u1, cand.bcw_idx, bd);
                            for r in 0..sch {
                                let dst_off = (sy / sub_h + r) * cw + (sx / sub_w);
                                let src_off = r * scw;
                                pred_u[dst_off..dst_off + scw]
                                    .copy_from_slice(&sb_u[src_off..src_off + scw]);
                            }
                        }
                        if let (Some(r0_v), Some(r1_v)) = (ref0_v, ref1_v) {
                            let v0 = interpolate_chroma_block_format_16_dmvr(
                                r0_v,
                                scx,
                                scy,
                                scw,
                                sch,
                                mv0,
                                true,
                                chroma_format,
                                dmvr_applied.then_some(f0.mv),
                            );
                            let v1 = interpolate_chroma_block_format_16_dmvr(
                                r1_v,
                                scx,
                                scy,
                                scw,
                                sch,
                                mv1,
                                true,
                                chroma_format,
                                dmvr_applied.then_some(f1.mv),
                            );
                            let sb_v = weighted_average_bi_16(&v0, &v1, cand.bcw_idx, bd);
                            for r in 0..sch {
                                let dst_off = (sy / sub_h + r) * cw + (sx / sub_w);
                                let src_off = r * scw;
                                pred_v[dst_off..dst_off + scw]
                                    .copy_from_slice(&sb_v[src_off..src_off + scw]);
                            }
                        }
                    }
                }
            }
            return (pred_y, pred_u, pred_v);
        }

        let y0 = interpolate_luma_block_16(
            r0_y,
            bx as isize,
            by as isize,
            w,
            h,
            f0.mv,
            true,
            false,
            cand.use_alt_hpel_if,
        );
        let y1 = interpolate_luma_block_16(
            r1_y,
            bx as isize,
            by as isize,
            w,
            h,
            f1.mv,
            true,
            false,
            cand.use_alt_hpel_if,
        );
        let pred_y = if use_wp_luma {
            let t = wp.expect("use_wp_luma implies wp is Some");
            let denom = t.luma_log2_weight_denom;
            let id_w = 1i32 << denom;
            let (w0, o0) = wp_l0.map_or((id_w, 0), |e| (e.luma_weight, e.luma_offset));
            let (w1, o1) = wp_l1.map_or((id_w, 0), |e| (e.luma_weight, e.luma_offset));
            let u0 = to_unsigned_internal(&y0);
            let u1 = to_unsigned_internal(&y1);
            super::wp_vb::apply_weighted_pred_bi(&u0, &u1, w0, o0, w1, o1, denom, bd)
        } else {
            weighted_average_bi_16(&y0, &y1, cand.bcw_idx, bd)
        };

        let pred_u = if !has_chroma || cw == 0 || ch == 0 {
            Vec::new()
        } else if let (Some(r0_u), Some(r1_u)) = (ref0_u, ref1_u) {
            let u0 = interpolate_chroma_block_format_16(
                r0_u,
                cx,
                cy,
                cw,
                ch,
                f0.mv,
                true,
                chroma_format,
            );
            let u1 = interpolate_chroma_block_format_16(
                r1_u,
                cx,
                cy,
                cw,
                ch,
                f1.mv,
                true,
                chroma_format,
            );
            if use_wp_chroma {
                let t = wp.expect("use_wp_chroma implies wp is Some");
                let denom = t.chroma_log2_weight_denom;
                let id_w = 1i32 << denom;
                let (w0, o0) =
                    wp_l0.map_or((id_w, 0), |e| (e.chroma_weight[0], e.chroma_offset[0]));
                let (w1, o1) =
                    wp_l1.map_or((id_w, 0), |e| (e.chroma_weight[0], e.chroma_offset[0]));
                let p0 = to_unsigned_internal(&u0);
                let p1 = to_unsigned_internal(&u1);
                super::wp_vb::apply_weighted_pred_bi(&p0, &p1, w0, o0, w1, o1, denom, bd)
            } else {
                weighted_average_bi_16(&u0, &u1, cand.bcw_idx, bd)
            }
        } else {
            vec![mid_val; cw * ch]
        };

        let pred_v = if !has_chroma || cw == 0 || ch == 0 {
            Vec::new()
        } else if let (Some(r0_v), Some(r1_v)) = (ref0_v, ref1_v) {
            let v0 = interpolate_chroma_block_format_16(
                r0_v,
                cx,
                cy,
                cw,
                ch,
                f0.mv,
                true,
                chroma_format,
            );
            let v1 = interpolate_chroma_block_format_16(
                r1_v,
                cx,
                cy,
                cw,
                ch,
                f1.mv,
                true,
                chroma_format,
            );
            if use_wp_chroma {
                let t = wp.expect("use_wp_chroma implies wp is Some");
                let denom = t.chroma_log2_weight_denom;
                let id_w = 1i32 << denom;
                let (w0, o0) =
                    wp_l0.map_or((id_w, 0), |e| (e.chroma_weight[1], e.chroma_offset[1]));
                let (w1, o1) =
                    wp_l1.map_or((id_w, 0), |e| (e.chroma_weight[1], e.chroma_offset[1]));
                let p0 = to_unsigned_internal(&v0);
                let p1 = to_unsigned_internal(&v1);
                super::wp_vb::apply_weighted_pred_bi(&p0, &p1, w0, o0, w1, o1, denom, bd)
            } else {
                weighted_average_bi_16(&v0, &v1, cand.bcw_idx, bd)
            }
        } else {
            vec![mid_val; cw * ch]
        };

        (pred_y, pred_u, pred_v)
    } else if has_l0 {
        let r0_y = ref0_y.expect("checked is_some");
        let ref_idx0 = f0.ref_idx.max(0) as usize;
        let wp_l0 = wp.and_then(|t| t.l0_weights.get(ref_idx0));

        let pred_y = if let (Some(t), Some(e)) = (wp, wp_l0) {
            if wp_luma_entry_active(e, t.luma_log2_weight_denom) {
                let y0 = interpolate_luma_block_16(
                    r0_y,
                    bx as isize,
                    by as isize,
                    w,
                    h,
                    f0.mv,
                    true,
                    false,
                    cand.use_alt_hpel_if,
                );
                let u0 = to_unsigned_internal(&y0);
                super::wp_vb::apply_weighted_pred_uni(
                    &u0,
                    e.luma_weight,
                    e.luma_offset,
                    t.luma_log2_weight_denom,
                    bd,
                )
            } else {
                interpolate_luma_block_16(
                    r0_y,
                    bx as isize,
                    by as isize,
                    w,
                    h,
                    f0.mv,
                    false,
                    false,
                    cand.use_alt_hpel_if,
                )
                .into_iter()
                .map(|v| v.clamp(0, max_val) as u16)
                .collect()
            }
        } else {
            interpolate_luma_block_16(
                r0_y,
                bx as isize,
                by as isize,
                w,
                h,
                f0.mv,
                false,
                false,
                cand.use_alt_hpel_if,
            )
            .into_iter()
            .map(|v| v.clamp(0, max_val) as u16)
            .collect()
        };

        let pred_u = if !has_chroma || cw == 0 || ch == 0 {
            Vec::new()
        } else if let Some(r0_u) = ref0_u {
            if let (Some(t), Some(e)) = (wp, wp_l0) {
                if wp_chroma_entry_active(e, t.chroma_log2_weight_denom) {
                    let u0 = interpolate_chroma_block_format_16(
                        r0_u,
                        cx,
                        cy,
                        cw,
                        ch,
                        f0.mv,
                        true,
                        chroma_format,
                    );
                    let p0 = to_unsigned_internal(&u0);
                    super::wp_vb::apply_weighted_pred_uni(
                        &p0,
                        e.chroma_weight[0],
                        e.chroma_offset[0],
                        t.chroma_log2_weight_denom,
                        bd,
                    )
                } else {
                    interpolate_chroma_block_format_16(
                        r0_u,
                        cx,
                        cy,
                        cw,
                        ch,
                        f0.mv,
                        false,
                        chroma_format,
                    )
                    .into_iter()
                    .map(|v| v.clamp(0, max_val) as u16)
                    .collect()
                }
            } else {
                interpolate_chroma_block_format_16(
                    r0_u,
                    cx,
                    cy,
                    cw,
                    ch,
                    f0.mv,
                    false,
                    chroma_format,
                )
                .into_iter()
                .map(|v| v.clamp(0, max_val) as u16)
                .collect()
            }
        } else {
            vec![mid_val; cw * ch]
        };

        let pred_v = if !has_chroma || cw == 0 || ch == 0 {
            Vec::new()
        } else if let Some(r0_v) = ref0_v {
            if let (Some(t), Some(e)) = (wp, wp_l0) {
                if wp_chroma_entry_active(e, t.chroma_log2_weight_denom) {
                    let v0 = interpolate_chroma_block_format_16(
                        r0_v,
                        cx,
                        cy,
                        cw,
                        ch,
                        f0.mv,
                        true,
                        chroma_format,
                    );
                    let p0 = to_unsigned_internal(&v0);
                    super::wp_vb::apply_weighted_pred_uni(
                        &p0,
                        e.chroma_weight[1],
                        e.chroma_offset[1],
                        t.chroma_log2_weight_denom,
                        bd,
                    )
                } else {
                    interpolate_chroma_block_format_16(
                        r0_v,
                        cx,
                        cy,
                        cw,
                        ch,
                        f0.mv,
                        false,
                        chroma_format,
                    )
                    .into_iter()
                    .map(|v| v.clamp(0, max_val) as u16)
                    .collect()
                }
            } else {
                interpolate_chroma_block_format_16(
                    r0_v,
                    cx,
                    cy,
                    cw,
                    ch,
                    f0.mv,
                    false,
                    chroma_format,
                )
                .into_iter()
                .map(|v| v.clamp(0, max_val) as u16)
                .collect()
            }
        } else {
            vec![mid_val; cw * ch]
        };

        (pred_y, pred_u, pred_v)
    } else if has_l1 {
        let r1_y = ref1_y.expect("checked is_some");
        let ref_idx1 = f1.ref_idx.max(0) as usize;
        let wp_l1 = wp.and_then(|t| t.l1_weights.get(ref_idx1));

        let pred_y = if let (Some(t), Some(e)) = (wp, wp_l1) {
            if wp_luma_entry_active(e, t.luma_log2_weight_denom) {
                let y1 = interpolate_luma_block_16(
                    r1_y,
                    bx as isize,
                    by as isize,
                    w,
                    h,
                    f1.mv,
                    true,
                    false,
                    cand.use_alt_hpel_if,
                );
                let u1 = to_unsigned_internal(&y1);
                super::wp_vb::apply_weighted_pred_uni(
                    &u1,
                    e.luma_weight,
                    e.luma_offset,
                    t.luma_log2_weight_denom,
                    bd,
                )
            } else {
                interpolate_luma_block_16(
                    r1_y,
                    bx as isize,
                    by as isize,
                    w,
                    h,
                    f1.mv,
                    false,
                    false,
                    cand.use_alt_hpel_if,
                )
                .into_iter()
                .map(|v| v.clamp(0, max_val) as u16)
                .collect()
            }
        } else {
            interpolate_luma_block_16(
                r1_y,
                bx as isize,
                by as isize,
                w,
                h,
                f1.mv,
                false,
                false,
                cand.use_alt_hpel_if,
            )
            .into_iter()
            .map(|v| v.clamp(0, max_val) as u16)
            .collect()
        };

        let pred_u = if !has_chroma || cw == 0 || ch == 0 {
            Vec::new()
        } else if let Some(r1_u) = ref1_u {
            if let (Some(t), Some(e)) = (wp, wp_l1) {
                if wp_chroma_entry_active(e, t.chroma_log2_weight_denom) {
                    let u1 = interpolate_chroma_block_format_16(
                        r1_u,
                        cx,
                        cy,
                        cw,
                        ch,
                        f1.mv,
                        true,
                        chroma_format,
                    );
                    let p1 = to_unsigned_internal(&u1);
                    super::wp_vb::apply_weighted_pred_uni(
                        &p1,
                        e.chroma_weight[0],
                        e.chroma_offset[0],
                        t.chroma_log2_weight_denom,
                        bd,
                    )
                } else {
                    interpolate_chroma_block_format_16(
                        r1_u,
                        cx,
                        cy,
                        cw,
                        ch,
                        f1.mv,
                        false,
                        chroma_format,
                    )
                    .into_iter()
                    .map(|v| v.clamp(0, max_val) as u16)
                    .collect()
                }
            } else {
                interpolate_chroma_block_format_16(
                    r1_u,
                    cx,
                    cy,
                    cw,
                    ch,
                    f1.mv,
                    false,
                    chroma_format,
                )
                .into_iter()
                .map(|v| v.clamp(0, max_val) as u16)
                .collect()
            }
        } else {
            vec![mid_val; cw * ch]
        };

        let pred_v = if !has_chroma || cw == 0 || ch == 0 {
            Vec::new()
        } else if let Some(r1_v) = ref1_v {
            if let (Some(t), Some(e)) = (wp, wp_l1) {
                if wp_chroma_entry_active(e, t.chroma_log2_weight_denom) {
                    let v1 = interpolate_chroma_block_format_16(
                        r1_v,
                        cx,
                        cy,
                        cw,
                        ch,
                        f1.mv,
                        true,
                        chroma_format,
                    );
                    let p1 = to_unsigned_internal(&v1);
                    super::wp_vb::apply_weighted_pred_uni(
                        &p1,
                        e.chroma_weight[1],
                        e.chroma_offset[1],
                        t.chroma_log2_weight_denom,
                        bd,
                    )
                } else {
                    interpolate_chroma_block_format_16(
                        r1_v,
                        cx,
                        cy,
                        cw,
                        ch,
                        f1.mv,
                        false,
                        chroma_format,
                    )
                    .into_iter()
                    .map(|v| v.clamp(0, max_val) as u16)
                    .collect()
                }
            } else {
                interpolate_chroma_block_format_16(
                    r1_v,
                    cx,
                    cy,
                    cw,
                    ch,
                    f1.mv,
                    false,
                    chroma_format,
                )
                .into_iter()
                .map(|v| v.clamp(0, max_val) as u16)
                .collect()
            }
        } else {
            vec![mid_val; cw * ch]
        };

        (pred_y, pred_u, pred_v)
    } else {
        (
            vec![mid_val; w * h],
            vec![mid_val; cw * ch],
            vec![mid_val; cw * ch],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn general_test_reference(poc: i32, base: u16) -> GeneralRefFrame {
        let mut mv_grid = MotionFieldGrid::new(16, 16);
        let mv = InterMergeCand::uni_l0(0, Mv::new(5, -7));
        mv_grid.fill_region(0, 0, 16, 16, Some(mv));
        GeneralRefFrame {
            poc,
            is_long_term: std::sync::atomic::AtomicBool::new(false),
            y: Plane16::from_slice(16, 16, 10, &[base; 256]).unwrap(),
            u: Plane16::from_slice(8, 8, 10, &[base + 1; 64]).unwrap(),
            v: Plane16::from_slice(8, 8, 10, &[base + 2; 64]).unwrap(),
            ref_pocs: [vec![poc - 2], vec![poc + 2]],
            mv_grid,
        }
    }

    #[test]
    fn general_dpb_retains_native_samples_and_ordered_rpl_metadata() {
        let mut dpb = GeneralDpb::new(4);
        for (poc, base) in [(0, 401), (4, 803), (2, 603)] {
            dpb.insert(general_test_reference(poc, base)).unwrap();
        }
        let rpl = VvcRefPicListStruct {
            ltrp_in_header_flag: false,
            entries: [1, -4, 2, -100]
                .map(|delta_poc| VvcRefPicEntry::ShortTerm { delta_poc })
                .to_vec(),
        };
        // For current POC 3, cumulative deltas resolve to [4, 0, 2].
        // The absent fourth entry is inactive and must not shift the list.
        let refs = dpb.active_list(3, 8, &rpl, 3).unwrap();
        assert_eq!(refs.iter().map(|r| r.poc).collect::<Vec<_>>(), [4, 0, 2]);
        assert_eq!(refs[0].y.data, [803; 256]);
        assert_eq!(refs[0].u.data, [804; 64]);
        assert_eq!(refs[0].v.data, [805; 64]);
        assert_eq!(refs[0].ref_pocs, [vec![2], vec![6]]);
        assert_eq!(
            refs[0].mv_grid.get_at_luma(4, 4).unwrap().mv_field[0].mv,
            Mv::new(5, -7)
        );
        assert!(std::sync::Arc::ptr_eq(
            &refs[0],
            &dpb.active_list(3, 8, &rpl, 1).unwrap()[0]
        ));
        assert!(dpb.active_list(3, 8, &rpl, 4).is_err());
        assert!(dpb.active_list(3, 8, &rpl, 5).is_err());
        assert!(dpb.active_list(i32::MAX, 8, &rpl, 1).is_err());
        assert!(
            dpb.active_list(3, 8, &VvcRefPicListStruct::default(), 0)
                .unwrap()
                .is_empty()
        );

        // Exercise actual MC on the resolved 10-bit reference, including
        // odd sample values that would be lost by an 8-bit conversion.
        let r = &refs[0];
        let (y, u, v) = predict_inter_pu_16(
            &InterMergeCand::uni_l0(0, Mv::new(5, -7)),
            Some(&r.y),
            Some(&r.u),
            Some(&r.v),
            None,
            None,
            None,
            3,
            r.poc,
            3,
            4,
            4,
            8,
            8,
            10,
            ChromaFormatIdc::Chroma420,
            None,
            false,
            false,
        );
        assert_eq!(y, [803; 64]);
        assert_eq!(u, [804; 16]);
        assert_eq!(v, [805; 16]);

        dpb.insert(general_test_reference(4, 901)).unwrap();
        assert_eq!(dpb.active_list(3, 8, &rpl, 1).unwrap()[0].y.data[0], 901);
        assert_eq!(refs[0].y.data[0], 803); // existing view remains immutable
        dpb.set_capacity(1);
        let keep = VvcRefPicListStruct {
            ltrp_in_header_flag: false,
            entries: vec![VvcRefPicEntry::ShortTerm { delta_poc: -1 }],
        };
        dpb.finish_picture(3, 8, &[keep, VvcRefPicListStruct::default()], None)
            .unwrap();
        assert!(dpb.active_list(3, 8, &rpl, 1).is_err());
        dpb.clear();
        assert!(dpb.active_list(3, 8, &rpl, 1).is_err());
    }

    #[test]
    fn general_dpb_marks_complete_rpls_without_evicting_live_references() {
        let mut dpb = GeneralDpb::new(3);
        for poc in [0, 2, 4] {
            dpb.insert(general_test_reference(poc, 500)).unwrap();
        }
        let list = |deltas: &[i32]| VvcRefPicListStruct {
            ltrp_in_header_flag: false,
            entries: deltas
                .iter()
                .map(|&delta_poc| VvcRefPicEntry::ShortTerm { delta_poc })
                .collect(),
        };
        let lists = [list(&[-1, -2]), list(&[-1])];
        // Current POC 3 references POC 2 actively and POC 0 in an inactive entry.
        let view = dpb.active_list(3, 8, &lists[0], 1).unwrap();
        dpb.finish_picture(3, 8, &lists, Some(general_test_reference(3, 700)))
            .unwrap();
        assert_eq!(
            dpb.frames.iter().map(|f| f.poc).collect::<Vec<_>>(),
            [0, 2, 3]
        );
        assert!(std::sync::Arc::ptr_eq(&view[0], &dpb.frames[1]));
        // A non-reference current picture is not retained; all three old refs survive.
        let lists = [list(&[-1, -1, -2]), VvcRefPicListStruct::default()];
        assert!(
            dpb.finish_picture(4, 8, &lists, Some(general_test_reference(4, 800)))
                .is_err()
        );
        dpb.finish_picture(4, 8, &lists, None).unwrap();
        assert_eq!(
            dpb.frames.iter().map(|f| f.poc).collect::<Vec<_>>(),
            [0, 2, 3]
        );
    }

    #[test]
    fn general_dpb_resolves_and_marks_long_term_references() {
        let mut dpb = GeneralDpb::new(4);
        dpb.insert(general_test_reference(2, 300)).unwrap();
        dpb.insert(general_test_reference(18, 400)).unwrap();
        let rpl = VvcRefPicListStruct {
            ltrp_in_header_flag: false,
            entries: vec![
                VvcRefPicEntry::LongTerm {
                    poc_lsb: 2,
                    delta_poc_msb_cycle: Some(1), // curr_poc=20 (msb=16) - 1*16 + 2 = 2
                },
                VvcRefPicEntry::ShortTerm { delta_poc: -2 },
            ],
        };
        let refs = dpb.active_list(20, 4, &rpl, 2).unwrap();
        assert_eq!(refs.iter().map(|r| r.poc).collect::<Vec<_>>(), [2, 18]);
        dpb.finish_picture(
            20,
            4,
            &[rpl, VvcRefPicListStruct::default()],
            Some(general_test_reference(20, 500)),
        )
        .unwrap();
        assert!(
            dpb.frames[0]
                .is_long_term
                .load(std::sync::atomic::Ordering::Relaxed)
        );
        assert!(
            !dpb.frames[1]
                .is_long_term
                .load(std::sync::atomic::Ordering::Relaxed)
        );
    }

    #[test]
    fn luma_8tap_filter_rows_sum_to_64() {
        for (frac, row) in LUMA_FILTER_8TAP.iter().enumerate() {
            let sum: i32 = row.iter().sum();
            assert_eq!(sum, 64, "LUMA_FILTER_8TAP[{frac}] sum != 64");
        }
        let alt_sum: i32 = LUMA_ALT_HPEL_FILTER_8TAP.iter().sum();
        assert_eq!(alt_sum, 64);
        for (frac, row) in AFFINE_LUMA_FILTER_8TAP.iter().enumerate() {
            let sum: i32 = row.iter().sum();
            assert_eq!(sum, 64, "AFFINE_LUMA_FILTER_8TAP[{frac}] sum != 64");
        }
    }

    #[test]
    fn fractional_mc_reproduces_constant_plane_at_all_16_subpel_positions() {
        let plane = Plane::from_slice(32, 32, &[115u8; 32 * 32]).expect("plane");
        for fy in 0..16 {
            for fx in 0..16 {
                let mv = Mv::new(fx, fy);
                let pred = interpolate_luma_block(&plane, 8, 8, 8, 8, mv, false, false, false);
                assert!(
                    pred.iter().all(|&p| p == 115),
                    "failed at subpel ({fx}, {fy})"
                );
            }
        }
    }

    #[test]
    fn bi_prediction_bcw_weights_reproduce_flat_planes() {
        let p0 = Plane::from_slice(16, 16, &[80u8; 16 * 16]).expect("p0");
        let p1 = Plane::from_slice(16, 16, &[160u8; 16 * 16]).expect("p1");
        let y0 = interpolate_luma_block(&p0, 4, 4, 8, 8, Mv::default(), true, false, false);
        let y1 = interpolate_luma_block(&p1, 4, 4, 8, 8, Mv::default(), true, false, false);
        // Equal weight (bcw_idx = 2 -> w0 = 4, w1 = 4): (80 + 160) / 2 = 120
        let avg = weighted_average_bi(&y0, &y1, BCW_DEFAULT);
        assert!(avg.iter().all(|&v| v == 120));
    }

    #[test]
    fn bdof_preserves_identical_bi_predictions() {
        let p = Plane::from_slice(16, 16, &[99u8; 16 * 16]).expect("p");
        let y0 = interpolate_luma_block(&p, 4, 4, 8, 8, Mv::default(), true, false, false);
        let bdof = apply_bdof_luma(&y0, &y0, 8, 8);
        assert!(bdof.iter().all(|&v| v == 99));
    }

    #[test]
    fn gpm_derives_all_64_valid_partition_modes() {
        let table = derive_gpm_params_table();
        assert_eq!(table.len(), 64);
        assert_eq!(
            table[0],
            GeoParam {
                angle_idx: 0,
                distance_idx: 1
            }
        );
        let p0 = vec![60i32; 64];
        let p1 = vec![60i32; 64];
        for dir in 0..64u8 {
            let out = predict_gpm_block(&p0, &p1, 8, 8, dir, true, 0, 0);
            assert!(out.iter().all(|&v| v == 60));
        }
    }

    #[test]
    fn gpm_rounds_once_after_weighting_internal_predictions() {
        // Table 36 mode 0 has angle 0, distance 1. For an 8x8 block at
        // x=3 the normative weight is 5 (Eq. 1009, 1013–1015).
        // Mixing 100.5 and 100 gives 100.3125, not the 101 obtained by
        // rounding the first interpolation to 101 before blending.
        let a = vec![100 * 64 + 32 - 8192; 64];
        let b = vec![100 * 64 - 8192; 64];
        let out = predict_gpm_internal(&a, &b, 8, 8, 0, 0, 0, 8);
        assert_eq!(out[3], 100);
        let rounded = predict_gpm_block(&[101; 64], &[100; 64], 8, 8, 0, true, 0, 0);
        assert_eq!(rounded[3], 101);

        // Ten-bit output must retain samples above the eight-bit limit.
        let flat = [700 * 16 - 8192; 64];
        assert_eq!(
            predict_gpm_internal(&flat, &flat, 8, 8, 0, 0, 0, 10),
            vec![700; 64]
        );
    }

    #[test]
    fn dmvr_chroma_padding_uses_the_original_motion_vector() {
        // H.266 Eq. 944: original block starts at x=4, so x=2 is outside
        // its permitted tap range [3, 9]. A refined half-chroma-sample
        // displacement reads taps at x=2, 3, 4, 5; replicate x=3 for x=2.
        let data: Vec<u8> = (0..16 * 16)
            .map(|i| if i % 16 < 3 { 0 } else { 64 })
            .collect();
        let plane = Plane::from_slice(16, 16, &data).unwrap();
        let refined = Mv::new(-16, 0);
        let padded = interpolate_chroma_block_420_dmvr(
            &plane,
            4,
            4,
            4,
            4,
            refined,
            true,
            Some(Mv::default()),
        );
        let unpadded = interpolate_chroma_block_420(&plane, 4, 4, 4, 4, refined, true);
        assert_eq!(padded, vec![64 * 64 - 8192; 16]);
        assert_eq!(unpadded[0], 68 * 64 - 8192);

        // The 16-bit path uses identical bounds and centered internal
        // precision; scaling the reference by four preserves the result.
        let data10: Vec<u16> = data.iter().map(|&s| u16::from(s) * 4).collect();
        let plane10 = Plane16::from_slice(16, 16, 10, &data10).unwrap();
        let padded10 = interpolate_chroma_block_format_16_dmvr(
            &plane10,
            4,
            4,
            4,
            4,
            refined,
            true,
            ChromaFormatIdc::Chroma420,
            Some(Mv::default()),
        );
        assert_eq!(padded10, padded);
        // A negative fractional base MV floors, rather than truncating.
        let bound = chroma_dmvr_tap_bounds(4, 4, 4, 4, Some(Mv::new(-1, -33)), 2, 2);
        assert_eq!(bound(0, 0), (2, 1));
        assert_eq!(bound(15, 15), (8, 7));
    }

    #[test]
    fn dmvr_luma_padding_clamps_to_original_mv_window() {
        // H.266 §8.5.6.3.2 Eq. 943: with base_mv = (0, 0) at (8, 8) 8x8, the
        // prefetched window is [5..=19] x [5..=19]. A refined MV (-32, 0) with
        // fractional phase reads taps at x < 5 which must clamp to x = 5.
        let mut data = vec![400u16; 32 * 32];
        for y in 0..32 {
            for x in 0..5 {
                data[y * 32 + x] = 0;
            }
        }
        let plane = Plane16::from_slice(32, 32, 10, &data).unwrap();
        let refined = Mv::new(-24, 0);
        let padded = interpolate_luma_block_16_dmvr(
            &plane,
            8,
            8,
            8,
            8,
            refined,
            true,
            false,
            false,
            Some(Mv::ZERO),
        );
        let unpadded = interpolate_luma_block_16(&plane, 8, 8, 8, 8, refined, true, false, false);
        // All taps clamped into the uniform 400 region -> uniform centered output.
        let expected = (400 << 4) - 8192;
        assert!(padded.iter().all(|&v| v == expected));
        assert_ne!(unpadded[0], expected);
    }

    #[test]
    fn merge_and_mmvd_candidate_derivation() {
        let mut grid = MotionFieldGrid::new(32, 32);
        let left_cand = InterMergeCand {
            inter_dir: 1,
            mv_field: [MvField::new(Mv::from_int_pel(3, -2), 0), MvField::default()],
            bcw_idx: BCW_DEFAULT,
            use_alt_hpel_if: false,
        };
        grid.fill_region(0, 8, 8, 8, Some(left_cand));
        let hmvp = HmvpTable::default();
        let cands = derive_merge_candidates(&grid, &hmvp, None, 8, 8, 8, 8, false, 6);
        assert_eq!(cands.len(), 6);
        assert_eq!(cands[0].mv_field[0].mv, Mv::from_int_pel(3, -2));

        let mmvd = derive_mmvd_candidate(&cands, 0, 0, 0, false, 1, Some(0), None);
        assert_eq!(mmvd.mv_field[0].mv, Mv::new((3 << 4) + 4, -2 << 4));
    }

    #[test]
    fn mmvd_temporal_scale_rounds_half_toward_zero() {
        // Current POC 8, reference POCs 0 and 7: temporal scale 32.
        // Quarter-pel offset 4 times 32 is 128, so Eq. 567 rounds to 0.
        let base = InterMergeCand {
            inter_dir: 3,
            mv_field: [MvField::new(Mv::ZERO, 0), MvField::new(Mv::ZERO, 0)],
            bcw_idx: BCW_DEFAULT,
            use_alt_hpel_if: false,
        };
        for dir in [0, 1] {
            let cand = derive_mmvd_candidate(&[base], 0, 0, dir, false, 8, Some(0), Some(7));
            assert_eq!(cand.mv_field[0].mv.hor, if dir == 0 { 4 } else { -4 });
            assert_eq!(cand.mv_field[1].mv, Mv::ZERO);
        }
    }

    #[test]
    fn dmvr_10bit_internal_precision_sad_scaling_eq_615_632() {
        // Constant diff of 2 at 8-bit -> 10-bit diff of 8 (4x scale per Eq. 615-632).
        // Over a 16x16 subblock with 2-row subsampling (8 * 16 = 128 samples):
        // raw SAD = 128 * 8 = 1024; after Eq. 632 (sad -= sad >> 2): 1024 - 256 = 768.
        let r0_8 = Plane16::from_slice(32, 32, 8, &[100u16; 32 * 32]).expect("r0_8");
        let r1_8 = Plane16::from_slice(32, 32, 8, &[102u16; 32 * 32]).expect("r1_8");
        for mv in [Mv::ZERO, Mv::new(8, 0), Mv::new(0, 8), Mv::new(4, 12)] {
            let (_, _, sad) = refine_dmvr_subblock_bd(&r0_8, &r1_8, 8, 8, 16, 16, mv, mv, 8);
            assert_eq!(
                sad, 768,
                "8-bit DMVR 10-bit-scaled SAD mismatch for mv={mv:?}"
            );
        }

        // Verify 8-bit Plane wrapper `refine_dmvr_subblock_with_sad` matches exact 10-bit scale.
        let p0 = Plane::from_slice(32, 32, &[100u8; 32 * 32]).expect("p0");
        let p1 = Plane::from_slice(32, 32, &[102u8; 32 * 32]).expect("p1");
        let (_, _, sad_u8) =
            refine_dmvr_subblock_with_sad(&p0, &p1, 8, 8, 16, 16, Mv::ZERO, Mv::ZERO);
        assert_eq!(sad_u8, 768);

        // 10-bit: constant diff of 8 -> raw SAD = 128 * 8 = 1024 -> 768.
        let r0_10 = Plane16::from_slice(32, 32, 10, &[400u16; 32 * 32]).expect("r0_10");
        let r1_10 = Plane16::from_slice(32, 32, 10, &[408u16; 32 * 32]).expect("r1_10");
        let (_, _, sad_10) = refine_dmvr_subblock_bd(
            &r0_10,
            &r1_10,
            8,
            8,
            16,
            16,
            Mv::new(6, 10),
            Mv::new(6, 10),
            10,
        );
        assert_eq!(sad_10, 768);

        // 12-bit: constant diff of 32 -> shifted right by 2 (10-bit diff of 8) -> 768.
        let r0_12 = Plane16::from_slice(32, 32, 12, &[1600u16; 32 * 32]).expect("r0_12");
        let r1_12 = Plane16::from_slice(32, 32, 12, &[1632u16; 32 * 32]).expect("r1_12");
        let (_, _, sad_12) = refine_dmvr_subblock_bd(
            &r0_12,
            &r1_12,
            8,
            8,
            16,
            16,
            Mv::new(5, 9),
            Mv::new(5, 9),
            12,
        );
        assert_eq!(sad_12, 768);
    }

    #[test]
    fn dmvr_early_termination_and_bdof_gating() {
        // 10-bit ramp with small diff of 1: raw SAD(0,0) = 128 * 1 = 128, biased = 96 < 256 (dx*dy).
        // Even if shifting by (+1, 0) gave SAD = 0, early termination MUST stop at (0, 0).
        let mut d0 = vec![500u16; 32 * 32];
        let mut d1 = vec![500u16; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                d0[y * 32 + x] = 400 + (x as u16);
                // Shift by 1 pel -> diff of 1 at offset (0,0), diff of 0 at offset (+1, 0) if symmetric.
                d1[y * 32 + x] = 400 + (x as u16) + 1;
            }
        }
        let r0 = Plane16::from_slice(32, 32, 10, &d0).expect("r0");
        let r1 = Plane16::from_slice(32, 32, 10, &d1).expect("r1");
        let (m0, m1, sad) = refine_dmvr_subblock_bd(&r0, &r1, 8, 8, 16, 16, Mv::ZERO, Mv::ZERO, 10);
        assert_eq!(m0, Mv::ZERO, "early termination should keep mv0 unchanged");
        assert_eq!(m1, Mv::ZERO, "early termination should keep mv1 unchanged");
        assert_eq!(sad, 96);
        assert!(sad < 256, "early termination threshold is dx * dy = 256");
        assert!(
            sad < 2 * 256,
            "BDOF must be gated off when dmvr_sad < 2 * dx * dy"
        );

        // Now verify BDOF gating in `predict_inter_pu_16`:
        // With diff = 1 on a 10-bit gradient, dmvr_sad = 96 < 512, so enabling BDOF with DMVR
        // must produce the exact same luma output as disabling BDOF (BDOF gated off).
        let cand = InterMergeCand {
            inter_dir: 3,
            mv_field: [MvField::new(Mv::ZERO, 0), MvField::new(Mv::ZERO, 0)],
            bcw_idx: BCW_DEFAULT,
            use_alt_hpel_if: false,
        };
        let (y_dmvr_bdof_low, _, _) = predict_inter_pu_16(
            &cand,
            Some(&r0),
            None,
            None,
            Some(&r1),
            None,
            None,
            1,
            0,
            2,
            8,
            8,
            16,
            16,
            10,
            ChromaFormatIdc::Mono400,
            None,
            true,
            true,
        );
        let (y_dmvr_nobdof_low, _, _) = predict_inter_pu_16(
            &cand,
            Some(&r0),
            None,
            None,
            Some(&r1),
            None,
            None,
            1,
            0,
            2,
            8,
            8,
            16,
            16,
            10,
            ChromaFormatIdc::Mono400,
            None,
            false,
            true,
        );
        assert_eq!(
            y_dmvr_bdof_low, y_dmvr_nobdof_low,
            "BDOF should be gated off when dmvr_sad < 2 * sb_w * sb_h"
        );

        // With distinct spatial gradients (gx0 != gx1) and dmvr_sad >= 2 * 16 * 16 = 512,
        // BDOF MUST run and produce a non-zero optical-flow adjustment.
        let mut g0 = vec![0u16; 32 * 32];
        let mut g1 = vec![0u16; 32 * 32];
        for y in 0..32 {
            for x in 0..32 {
                let wave0 = if (x / 4) % 2 == 0 { 200u16 } else { 700u16 };
                let wave1 = if ((x + 1) / 4) % 2 == 0 {
                    260u16
                } else {
                    760u16
                };
                g0[y * 32 + x] = wave0 + (y as u16) * 4;
                g1[y * 32 + x] = wave1 + (y as u16) * 2;
            }
        }
        let rg0 = Plane16::from_slice(32, 32, 10, &g0).expect("rg0");
        let rg1 = Plane16::from_slice(32, 32, 10, &g1).expect("rg1");
        let (_, _, sad_high) =
            refine_dmvr_subblock_bd(&rg0, &rg1, 8, 8, 16, 16, Mv::ZERO, Mv::ZERO, 10);
        assert!(
            sad_high >= 2 * 256,
            "expected dmvr_sad >= 512 for BDOF enable test, got {sad_high}"
        );
        let (y_dmvr_bdof_high, _, _) = predict_inter_pu_16(
            &cand,
            Some(&rg0),
            None,
            None,
            Some(&rg1),
            None,
            None,
            1,
            0,
            2,
            8,
            8,
            16,
            16,
            10,
            ChromaFormatIdc::Mono400,
            None,
            true,
            true,
        );
        let (y_dmvr_nobdof_high, _, _) = predict_inter_pu_16(
            &cand,
            Some(&rg0),
            None,
            None,
            Some(&rg1),
            None,
            None,
            1,
            0,
            2,
            8,
            8,
            16,
            16,
            10,
            ChromaFormatIdc::Mono400,
            None,
            false,
            true,
        );
        assert_ne!(
            y_dmvr_bdof_high, y_dmvr_nobdof_high,
            "BDOF should be active when dmvr_sad >= 2 * sb_w * sb_h"
        );
    }

    #[test]
    fn predict_inter_pu_16_bit_depths_chroma_formats_and_weighted_pred() {
        use super::super::wp_vb::{PredWeightTable, RefWeightEntry};

        // 1. Test 8-bit, 10-bit, 12-bit across 4:0:0, 4:2:0, 4:2:2, 4:4:4 with fractional MVs.
        let formats = [
            (ChromaFormatIdc::Mono400, 0usize, 0usize),
            (ChromaFormatIdc::Chroma420, 8, 8),
            (ChromaFormatIdc::Chroma422, 8, 16),
            (ChromaFormatIdc::Chroma444, 16, 16),
        ];
        for bd in [8u8, 10u8, 12u8] {
            let y_val = 100u16 << (bd - 8);
            let u_val = 80u16 << (bd - 8);
            let v_val = 160u16 << (bd - 8);
            let ref_y = Plane16::from_slice(32, 32, bd, &vec![y_val; 32 * 32]).expect("y");
            let ref_u = Plane16::from_slice(32, 32, bd, &vec![u_val; 32 * 32]).expect("u");
            let ref_v = Plane16::from_slice(32, 32, bd, &vec![v_val; 32 * 32]).expect("v");

            let cand_uni = InterMergeCand::uni_l0(0, Mv::new(4, 12));
            for (fmt, exp_cw, exp_ch) in formats {
                let (py, pu, pv) = predict_inter_pu_16(
                    &cand_uni,
                    Some(&ref_y),
                    Some(&ref_u),
                    Some(&ref_v),
                    None,
                    None,
                    None,
                    1,
                    0,
                    2,
                    8,
                    8,
                    16,
                    16,
                    bd,
                    fmt,
                    None,
                    false,
                    false,
                );
                assert_eq!(py.len(), 16 * 16);
                assert_eq!(pu.len(), exp_cw * exp_ch);
                assert_eq!(pv.len(), exp_cw * exp_ch);
                assert!(
                    py.iter().all(|&s| s == y_val),
                    "uni luma mismatch at bd={bd}, fmt={fmt:?}"
                );
                assert!(
                    pu.iter().all(|&s| s == u_val),
                    "uni Cb mismatch at bd={bd}, fmt={fmt:?}"
                );
                assert!(
                    pv.iter().all(|&s| s == v_val),
                    "uni Cr mismatch at bd={bd}, fmt={fmt:?}"
                );
            }
        }

        // 2. Test explicit weighted prediction (uni-pred and bi-pred) at 10-bit 4:2:2.
        let r0_y = Plane16::from_slice(32, 32, 10, &[400u16; 32 * 32]).expect("r0_y");
        let r0_u = Plane16::from_slice(32, 32, 10, &[200u16; 32 * 32]).expect("r0_u");
        let r0_v = Plane16::from_slice(32, 32, 10, &[600u16; 32 * 32]).expect("r0_v");
        let r1_y = Plane16::from_slice(32, 32, 10, &[600u16; 32 * 32]).expect("r1_y");
        let r1_u = Plane16::from_slice(32, 32, 10, &[400u16; 32 * 32]).expect("r1_u");
        let r1_v = Plane16::from_slice(32, 32, 10, &[200u16; 32 * 32]).expect("r1_v");

        // log2_denom = 3 (unit weight = 8).
        // L0: luma weight = 12 (1.5x), offset = 5 (at 10-bit -> +20) -> 400 * 1.5 + 20 = 620.
        // L0: chroma weight = [4, 4] (0.5x), offset = [10, -5] (at 10-bit -> +40, -20)
        //     -> Cb = 200*0.5 + 40 = 140, Cr = 600*0.5 - 20 = 280.
        // L1: luma weight = 4 (0.5x), offset = -5 (at 10-bit -> -20).
        // Bi-pred luma: ((400*12 + 600*4) / 8 + (20 - 20)) / 2 = (600 + 300) / 2 = 450.
        let wp = PredWeightTable {
            luma_log2_weight_denom: 3,
            chroma_log2_weight_denom: 3,
            l0_weights: vec![RefWeightEntry {
                luma_weight_flag: true,
                luma_weight: 12,
                luma_offset: 5,
                chroma_weight_flag: true,
                chroma_weight: [4, 4],
                chroma_offset: [10, -5],
            }],
            l1_weights: vec![RefWeightEntry {
                luma_weight_flag: true,
                luma_weight: 4,
                luma_offset: -5,
                chroma_weight_flag: true,
                chroma_weight: [12, 12],
                chroma_offset: [0, 5],
            }],
        };

        let cand_uni = InterMergeCand::uni_l0(0, Mv::new(4, 8));
        let (py_u, pu_u, pv_u) = predict_inter_pu_16(
            &cand_uni,
            Some(&r0_y),
            Some(&r0_u),
            Some(&r0_v),
            None,
            None,
            None,
            1,
            0,
            2,
            8,
            8,
            16,
            16,
            10,
            ChromaFormatIdc::Chroma422,
            Some(&wp),
            false,
            false,
        );
        assert!(
            py_u.iter().all(|&s| s == 620),
            "uni WP luma expected 620, got {}",
            py_u[0]
        );
        assert!(
            pu_u.iter().all(|&s| s == 140),
            "uni WP Cb expected 140, got {}",
            pu_u[0]
        );
        assert!(
            pv_u.iter().all(|&s| s == 280),
            "uni WP Cr expected 280, got {}",
            pv_u[0]
        );

        let cand_bi = InterMergeCand {
            inter_dir: 3,
            mv_field: [MvField::new(Mv::ZERO, 0), MvField::new(Mv::ZERO, 0)],
            bcw_idx: BCW_DEFAULT,
            use_alt_hpel_if: false,
        };
        let (py_b, pu_b, pv_b) = predict_inter_pu_16(
            &cand_bi,
            Some(&r0_y),
            Some(&r0_u),
            Some(&r0_v),
            Some(&r1_y),
            Some(&r1_u),
            Some(&r1_v),
            1,
            0,
            2,
            8,
            8,
            16,
            16,
            10,
            ChromaFormatIdc::Chroma422,
            Some(&wp),
            true,
            true,
        );
        assert!(
            py_b.iter().all(|&s| s == 450),
            "bi WP luma expected 450, got {}",
            py_b[0]
        );
        // Bi-pred Cb: ((200*4 + 400*12) / 8 + (40 + 0)) / 2 = (100 + 600 + 40) / 2 = 370.
        assert!(
            pu_b.iter().all(|&s| s == 370),
            "bi WP Cb expected 370, got {}",
            pu_b[0]
        );
        // Bi-pred Cr: ((600*4 + 200*12) / 8 + (-20 + 20)) / 2 = (300 + 300 + 0) / 2 = 300.
        assert!(
            pv_b.iter().all(|&s| s == 300),
            "bi WP Cr expected 300, got {}",
            pv_b[0]
        );
    }
}
