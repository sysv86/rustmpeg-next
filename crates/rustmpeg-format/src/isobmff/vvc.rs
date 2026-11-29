// SPDX-License-Identifier: Apache-2.0
//! VVC (H.266) ISOBMFF decoder configuration (`vvcC`) and NALU framing
//! (ISO/IEC 14496-15 §11.2.4.2 and ITU-T H.266 Annex B).
//!
//! This module provides clean-room parsing and serialization of
//! [`VvcDecoderConfigurationRecord`] (and its nested [`VvcPtlRecord`]) as well
//! as lossless conversion between Annex-B byte-stream NALU framing and
//! ISOBMFF length-prefixed NALU samples.

use crate::FormatError;

/// VVC NAL unit type: Operating Point Information (`OPI_NUT`).
pub const NAL_UNIT_OPI: u8 = 12;
/// VVC NAL unit type: Decoding Capability Information (`DCI_NUT`).
pub const NAL_UNIT_DCI: u8 = 13;
/// VVC NAL unit type: Video Parameter Set (`VPS_NUT`).
pub const NAL_UNIT_VPS: u8 = 14;
/// VVC NAL unit type: Sequence Parameter Set (`SPS_NUT`).
pub const NAL_UNIT_SPS: u8 = 15;
/// VVC NAL unit type: Picture Parameter Set (`PPS_NUT`).
pub const NAL_UNIT_PPS: u8 = 16;
/// VVC NAL unit type: Prefix Adaptation Parameter Set (`PREFIX_APS_NUT`).
pub const NAL_UNIT_PREFIX_APS: u8 = 17;
/// VVC NAL unit type: Prefix Supplemental Enhancement Information (`PREFIX_SEI_NUT`).
pub const NAL_UNIT_PREFIX_SEI: u8 = 23;

/// Reserved 5-bit all-ones pattern (`11111`b) required by ISO/IEC 14496-15 §11.2.4.2.3.
const RESERVED_FIVE_ONES: u8 = 0b1_1111;

/// Canonical ordering of configuration NALU types extracted into `vvcC`.
const CONFIG_NALU_TYPES: [u8; 7] = [
    NAL_UNIT_OPI,
    NAL_UNIT_DCI,
    NAL_UNIT_VPS,
    NAL_UNIT_SPS,
    NAL_UNIT_PPS,
    NAL_UNIT_PREFIX_APS,
    NAL_UNIT_PREFIX_SEI,
];

/// Profile, tier, and level record (`VvcPTLRecord`) per ISO/IEC 14496-15 §11.2.4.2.2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VvcPtlRecord {
    /// Number of bytes occupied by the two constraint flags plus
    /// `general_constraint_info` (6 bits, valid range `1..=63`).
    pub num_bytes_constraint_info: u8,
    /// General profile indicator (7 bits, `0..=127`).
    pub general_profile_idc: u8,
    /// General tier flag (`false` = Main tier, `true` = High tier).
    pub general_tier_flag: bool,
    /// General level indicator (8 bits).
    pub general_level_idc: u8,
    /// Frame-only constraint flag (`ptl_frame_only_constraint_flag`).
    pub ptl_frame_only_constraint_flag: bool,
    /// Multi-layer enabled flag (`ptl_multi_layer_enabled_flag`).
    pub ptl_multi_layer_enabled_flag: bool,
    /// General constraint information bytes (`8 * num_bytes_constraint_info - 2` bits).
    ///
    /// Stored byte-aligned with length `num_bytes_constraint_info`: bits `5..=0` of
    /// `general_constraint_info[0]` carry the first 6 constraint bits (bits `7..=6`
    /// must be zero because those positions hold `ptl_frame_only_constraint_flag`
    /// and `ptl_multi_layer_enabled_flag`), and `general_constraint_info[1..]` carry
    /// the remaining full bytes.
    pub general_constraint_info: Vec<u8>,
    /// Per-sublayer level presence flags indexed by sublayer `i` in `0..num_sublayers - 1`.
    ///
    /// On the wire, ISO/IEC 14496-15 §11.2.4.2.2 orders these flags from
    /// `i = num_sublayers - 2` down to `0`, followed by zero-padding bits to
    /// complete one byte whenever `num_sublayers > 1`.
    pub ptl_sublayer_level_present_flag: Vec<bool>,
    /// Sublayer level indicators for each sublayer whose presence flag is `true`,
    /// ordered in bitstream order (`i = num_sublayers - 2` down to `0`).
    pub sublayer_level_idc: Vec<u8>,
    /// General sub-profile indicators (`general_sub_profile_idc[j]`).
    pub general_sub_profile_idc: Vec<u32>,
}

/// Array of VVC configuration NAL units of a single type per ISO/IEC 14496-15 §11.2.4.2.3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VvcNaluArray {
    /// When `true`, all NAL units of `nal_unit_type` are in this array and none
    /// appear in the elementary stream samples.
    pub array_completeness: bool,
    /// 5-bit VVC NAL unit type (`0..=31`).
    pub nal_unit_type: u8,
    /// Raw NAL unit payloads (without start codes or length prefixes).
    ///
    /// For [`NAL_UNIT_OPI`] (12) and [`NAL_UNIT_DCI`] (13), ISO/IEC 14496-15
    /// omits `num_nalus` on the wire and fixes the count to `1`.
    pub nalus: Vec<Vec<u8>>,
}

/// VVC decoder configuration record (`VvcDecoderConfigurationRecord`) per
/// ISO/IEC 14496-15 §11.2.4.2.3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VvcDecoderConfigurationRecord {
    /// Length in bytes minus one of the NALU length field in samples.
    ///
    /// Must be `0` (1-byte lengths), `1` (2-byte lengths), or `3` (4-byte lengths).
    pub length_size_minus_one: u8,
    /// Indicates whether the PTL, geometry, and frame-rate fields are present.
    pub ptl_present_flag: bool,
    /// Target output layer set index (9 bits, `0..=511`). Only serialized when
    /// `ptl_present_flag` is `true`.
    pub ols_idx: u16,
    /// Number of sublayers (3 bits, `1..=7` when `ptl_present_flag` is `true`).
    pub num_sublayers: u8,
    /// Constant frame rate indicator (2 bits, `0..=3`).
    pub constant_frame_rate: u8,
    /// Chroma format indicator (2 bits, `0..=3`).
    pub chroma_format_idc: u8,
    /// Bit depth minus 8 (3 bits, `0..=7`).
    pub bit_depth_minus8: u8,
    /// Native profile, tier, and level record when `ptl_present_flag` is `true`.
    pub ptl: Option<VvcPtlRecord>,
    /// Maximum coded picture width in luma samples.
    pub max_picture_width: u16,
    /// Maximum coded picture height in luma samples.
    pub max_picture_height: u16,
    /// Average frame rate in frames per 256 seconds (`0` = unspecified).
    pub avg_frame_rate: u16,
    /// Parameter-set and configuration NALU arrays.
    pub arrays: Vec<VvcNaluArray>,
}

impl VvcDecoderConfigurationRecord {
    /// Parses a `VvcDecoderConfigurationRecord` from raw configuration bytes
    /// (ISO/IEC 14496-15 §11.2.4.2.3).
    ///
    /// Note that a `vvcC` box (`VvcConfigurationBox`) is a `FullBox` whose
    /// payload begins with a 4-byte `version` + `flags` header immediately
    /// followed by this record.
    pub fn parse(data: &[u8]) -> Result<Self, FormatError> {
        let mut cursor = Cursor::new(data);

        // Byte 0: bit(5) reserved='11111'b | uint(2) LengthSizeMinusOne | uint(1) ptl_present_flag
        let byte0 = cursor.read_u8("truncated vvcC header")?;
        let length_size_minus_one = (byte0 >> 1) & 0x03;
        validate_length_size_minus_one(length_size_minus_one)?;
        let ptl_present_flag = (byte0 & 0x01) != 0;

        let (
            ols_idx,
            num_sublayers,
            constant_frame_rate,
            chroma_format_idc,
            bit_depth_minus8,
            ptl,
            max_picture_width,
            max_picture_height,
            avg_frame_rate,
        ) = if ptl_present_flag {
            // 24 bits:
            //   uint(9) ols_idx
            //   uint(3) num_sublayers
            //   uint(2) constant_frame_rate
            //   uint(2) chroma_format_idc
            //   uint(3) bit_depth_minus8
            //   bit(5)  reserved='11111'b
            let b0 = cursor.read_u8("truncated vvcC PTL prefix")?;
            let b1 = cursor.read_u8("truncated vvcC PTL prefix")?;
            let b2 = cursor.read_u8("truncated vvcC PTL prefix")?;

            let ols_idx = (u16::from(b0) << 1) | u16::from(b1 >> 7);
            let num_sublayers = (b1 >> 4) & 0x07;
            if num_sublayers == 0 {
                return Err(FormatError::Isobmff(
                    "vvcC num_sublayers must be at least 1 when ptl_present_flag is set",
                ));
            }
            let constant_frame_rate = (b1 >> 2) & 0x03;
            let chroma_format_idc = b1 & 0x03;
            let bit_depth_minus8 = (b2 >> 5) & 0x07;

            let ptl = VvcPtlRecord::parse(&mut cursor, num_sublayers)?;
            let max_picture_width = cursor.read_u16("truncated vvcC max_picture_width")?;
            let max_picture_height = cursor.read_u16("truncated vvcC max_picture_height")?;
            let avg_frame_rate = cursor.read_u16("truncated vvcC avg_frame_rate")?;

            (
                ols_idx,
                num_sublayers,
                constant_frame_rate,
                chroma_format_idc,
                bit_depth_minus8,
                Some(ptl),
                max_picture_width,
                max_picture_height,
                avg_frame_rate,
            )
        } else {
            (0, 0, 0, 0, 0, None, 0, 0, 0)
        };

        let num_of_arrays = usize::from(cursor.read_u8("truncated vvcC num_of_arrays")?);
        let mut arrays = Vec::with_capacity(num_of_arrays);

        for _ in 0..num_of_arrays {
            let arr_header = cursor.read_u8("truncated vvcC NALU array header")?;
            let array_completeness = (arr_header & 0x80) != 0;
            let nal_unit_type = arr_header & 0x1F;

            let num_nalus = if is_single_nalu_array_type(nal_unit_type) {
                1_usize
            } else {
                usize::from(cursor.read_u16("truncated vvcC num_nalus")?)
            };

            let mut nalus = Vec::with_capacity(num_nalus);
            for _ in 0..num_nalus {
                let nalu_len = usize::from(cursor.read_u16("truncated vvcC nal_unit_length")?);
                let nalu_bytes = cursor.read_bytes(nalu_len, "truncated vvcC nal_unit payload")?;
                nalus.push(nalu_bytes.to_vec());
            }

            arrays.push(VvcNaluArray {
                array_completeness,
                nal_unit_type,
                nalus,
            });
        }

        Ok(Self {
            length_size_minus_one,
            ptl_present_flag,
            ols_idx,
            num_sublayers,
            constant_frame_rate,
            chroma_format_idc,
            bit_depth_minus8,
            ptl,
            max_picture_width,
            max_picture_height,
            avg_frame_rate,
            arrays,
        })
    }

    /// Serializes this `VvcDecoderConfigurationRecord` to its exact ISO/IEC
    /// 14496-15 §11.2.4.2.3 byte representation.
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
        validate_length_size_minus_one(self.length_size_minus_one)?;

        let mut out = Vec::new();
        let byte0 = (RESERVED_FIVE_ONES << 3)
            | ((self.length_size_minus_one & 0x03) << 1)
            | u8::from(self.ptl_present_flag);
        out.push(byte0);

        if self.ptl_present_flag {
            if self.ols_idx > 0x01FF {
                return Err(FormatError::Isobmff("vvcC ols_idx exceeds 9 bits"));
            }
            if self.num_sublayers == 0 || self.num_sublayers > 7 {
                return Err(FormatError::Isobmff(
                    "vvcC num_sublayers must be in 1..=7 when ptl_present_flag is set",
                ));
            }
            if self.constant_frame_rate > 3 {
                return Err(FormatError::Isobmff(
                    "vvcC constant_frame_rate exceeds 2 bits",
                ));
            }
            if self.chroma_format_idc > 3 {
                return Err(FormatError::Isobmff(
                    "vvcC chroma_format_idc exceeds 2 bits",
                ));
            }
            if self.bit_depth_minus8 > 7 {
                return Err(FormatError::Isobmff("vvcC bit_depth_minus8 exceeds 3 bits"));
            }
            let ptl = self.ptl.as_ref().ok_or(FormatError::Isobmff(
                "vvcC ptl_present_flag is set without a PTL record",
            ))?;

            let b0 = (self.ols_idx >> 1) as u8;
            let b1 = (((self.ols_idx & 0x01) as u8) << 7)
                | ((self.num_sublayers & 0x07) << 4)
                | ((self.constant_frame_rate & 0x03) << 2)
                | (self.chroma_format_idc & 0x03);
            let b2 = ((self.bit_depth_minus8 & 0x07) << 5) | RESERVED_FIVE_ONES;
            out.push(b0);
            out.push(b1);
            out.push(b2);

            ptl.write_to(&mut out, self.num_sublayers)?;
            out.extend_from_slice(&self.max_picture_width.to_be_bytes());
            out.extend_from_slice(&self.max_picture_height.to_be_bytes());
            out.extend_from_slice(&self.avg_frame_rate.to_be_bytes());
        }

        let num_of_arrays = u8::try_from(self.arrays.len())
            .map_err(|_| FormatError::IsobmffLimit("vvcC array count exceeds u8"))?;
        out.push(num_of_arrays);

        for array in &self.arrays {
            if array.nal_unit_type > 0x1F {
                return Err(FormatError::Isobmff("vvcC NAL_unit_type exceeds 5 bits"));
            }
            let arr_header =
                (u8::from(array.array_completeness) << 7) | (array.nal_unit_type & 0x1F);
            out.push(arr_header);

            if is_single_nalu_array_type(array.nal_unit_type) {
                if array.nalus.len() != 1 {
                    return Err(FormatError::Isobmff(
                        "vvcC OPI/DCI array must contain exactly one NAL unit",
                    ));
                }
            } else {
                let num_nalus = u16::try_from(array.nalus.len())
                    .map_err(|_| FormatError::IsobmffLimit("vvcC num_nalus exceeds u16"))?;
                out.extend_from_slice(&num_nalus.to_be_bytes());
            }

            for nalu in &array.nalus {
                let nalu_len = u16::try_from(nalu.len())
                    .map_err(|_| FormatError::IsobmffLimit("vvcC nal_unit_length exceeds u16"))?;
                out.extend_from_slice(&nalu_len.to_be_bytes());
                out.extend_from_slice(nalu);
            }
        }

        Ok(out)
    }
}

impl VvcPtlRecord {
    /// Parses `VvcPTLRecord(num_sublayers)` per ISO/IEC 14496-15 §11.2.4.2.2.
    fn parse(cursor: &mut Cursor<'_>, num_sublayers: u8) -> Result<Self, FormatError> {
        let b0 = cursor.read_u8("truncated VvcPTLRecord header")?;
        let num_bytes_constraint_info = b0 & 0x3F;
        if num_bytes_constraint_info == 0 {
            return Err(FormatError::Isobmff(
                "VvcPTLRecord num_bytes_constraint_info must be at least 1",
            ));
        }

        let b1 = cursor.read_u8("truncated VvcPTLRecord profile/tier")?;
        let general_profile_idc = (b1 >> 1) & 0x7F;
        let general_tier_flag = (b1 & 0x01) != 0;

        let general_level_idc = cursor.read_u8("truncated VvcPTLRecord general_level_idc")?;

        let constraint_raw = cursor.read_bytes(
            usize::from(num_bytes_constraint_info),
            "truncated VvcPTLRecord general_constraint_info",
        )?;
        let ptl_frame_only_constraint_flag = (constraint_raw[0] & 0x80) != 0;
        let ptl_multi_layer_enabled_flag = (constraint_raw[0] & 0x40) != 0;
        let mut general_constraint_info = constraint_raw.to_vec();
        general_constraint_info[0] &= 0x3F;

        let sublayer_flag_count = usize::from(num_sublayers.saturating_sub(1));
        let mut ptl_sublayer_level_present_flag = vec![false; sublayer_flag_count];
        let mut sublayer_level_idc = Vec::new();

        if num_sublayers > 1 {
            // `num_sublayers - 1` flag bits (ordered i = num_sublayers - 2 down to 0)
            // followed by `9 - num_sublayers` reserved zero bits = exactly 1 byte.
            let flags_byte = cursor.read_u8("truncated VvcPTLRecord sublayer level flags")?;
            for bit_idx in 0..sublayer_flag_count {
                let sublayer_idx = (sublayer_flag_count - 1) - bit_idx;
                let present = ((flags_byte >> (7 - bit_idx)) & 0x01) != 0;
                ptl_sublayer_level_present_flag[sublayer_idx] = present;
            }
            for sublayer_idx in (0..sublayer_flag_count).rev() {
                if ptl_sublayer_level_present_flag[sublayer_idx] {
                    let level = cursor.read_u8("truncated VvcPTLRecord sublayer_level_idc")?;
                    sublayer_level_idc.push(level);
                }
            }
        }

        let num_sub_profiles =
            usize::from(cursor.read_u8("truncated VvcPTLRecord ptl_num_sub_profiles")?);
        let mut general_sub_profile_idc = Vec::with_capacity(num_sub_profiles);
        for _ in 0..num_sub_profiles {
            let sub_profile = cursor.read_u32("truncated VvcPTLRecord general_sub_profile_idc")?;
            general_sub_profile_idc.push(sub_profile);
        }

        Ok(Self {
            num_bytes_constraint_info,
            general_profile_idc,
            general_tier_flag,
            general_level_idc,
            ptl_frame_only_constraint_flag,
            ptl_multi_layer_enabled_flag,
            general_constraint_info,
            ptl_sublayer_level_present_flag,
            sublayer_level_idc,
            general_sub_profile_idc,
        })
    }

    /// Writes `VvcPTLRecord(num_sublayers)` per ISO/IEC 14496-15 §11.2.4.2.2.
    fn write_to(&self, out: &mut Vec<u8>, num_sublayers: u8) -> Result<(), FormatError> {
        if self.num_bytes_constraint_info == 0 || self.num_bytes_constraint_info > 63 {
            return Err(FormatError::Isobmff(
                "VvcPTLRecord num_bytes_constraint_info must be in 1..=63",
            ));
        }
        if self.general_profile_idc > 0x7F {
            return Err(FormatError::Isobmff(
                "VvcPTLRecord general_profile_idc exceeds 7 bits",
            ));
        }
        if self.general_constraint_info.len() != usize::from(self.num_bytes_constraint_info) {
            return Err(FormatError::Isobmff(
                "VvcPTLRecord general_constraint_info length mismatches num_bytes_constraint_info",
            ));
        }
        if (self.general_constraint_info[0] & 0xC0) != 0 {
            return Err(FormatError::Isobmff(
                "VvcPTLRecord general_constraint_info[0] top 2 bits must be zero",
            ));
        }

        let sublayer_flag_count = usize::from(num_sublayers.saturating_sub(1));
        if self.ptl_sublayer_level_present_flag.len() != sublayer_flag_count {
            return Err(FormatError::Isobmff(
                "VvcPTLRecord sublayer flag count mismatches num_sublayers - 1",
            ));
        }
        let expected_levels = self
            .ptl_sublayer_level_present_flag
            .iter()
            .filter(|&&flag| flag)
            .count();
        if self.sublayer_level_idc.len() != expected_levels {
            return Err(FormatError::Isobmff(
                "VvcPTLRecord sublayer_level_idc count mismatches present flags",
            ));
        }

        let num_sub_profiles = u8::try_from(self.general_sub_profile_idc.len())
            .map_err(|_| FormatError::IsobmffLimit("VvcPTLRecord sub-profile count exceeds u8"))?;

        // bit(2) reserved=0 | uint(6) num_bytes_constraint_info
        out.push(self.num_bytes_constraint_info & 0x3F);
        // uint(7) general_profile_idc | uint(1) general_tier_flag
        out.push(((self.general_profile_idc & 0x7F) << 1) | u8::from(self.general_tier_flag));
        // uint(8) general_level_idc
        out.push(self.general_level_idc);

        // uint(1) ptl_frame_only_constraint_flag | uint(1) ptl_multi_layer_enabled_flag
        // | uint(8*num_bytes_constraint_info - 2) general_constraint_info
        let first_constraint = (u8::from(self.ptl_frame_only_constraint_flag) << 7)
            | (u8::from(self.ptl_multi_layer_enabled_flag) << 6)
            | (self.general_constraint_info[0] & 0x3F);
        out.push(first_constraint);
        out.extend_from_slice(&self.general_constraint_info[1..]);

        if num_sublayers > 1 {
            let mut flags_byte = 0_u8;
            for bit_idx in 0..sublayer_flag_count {
                let sublayer_idx = (sublayer_flag_count - 1) - bit_idx;
                if self.ptl_sublayer_level_present_flag[sublayer_idx] {
                    flags_byte |= 1_u8 << (7 - bit_idx);
                }
            }
            out.push(flags_byte);
            out.extend_from_slice(&self.sublayer_level_idc);
        }

        out.push(num_sub_profiles);
        for &sub_profile in &self.general_sub_profile_idc {
            out.extend_from_slice(&sub_profile.to_be_bytes());
        }

        Ok(())
    }
}

/// Extracts the 5-bit VVC `nal_unit_type` from a NAL unit's 2-byte header
/// (ITU-T H.266 §7.3.1.2).
///
/// Returns `None` if `nalu` has fewer than 2 bytes.
#[must_use]
pub fn vvc_nal_unit_type(nalu: &[u8]) -> Option<u8> {
    nalu.get(1).map(|&b1| (b1 >> 3) & 0x1F)
}

/// Splits an Annex-B byte stream into individual NAL unit slices, stripping
/// both 3-byte (`00 00 01`) and 4-byte (`00 00 00 01`) start codes.
///
/// Empty NAL units between consecutive start codes are skipped.
#[must_use]
pub fn split_annexb_nalus(data: &[u8]) -> Vec<&[u8]> {
    let mut nalus = Vec::new();
    let Some((first_pos, first_len)) = find_start_code(data, 0) else {
        return nalus;
    };

    let mut nalu_start = first_pos + first_len;
    while let Some((next_pos, next_len)) = find_start_code(data, nalu_start) {
        if next_pos > nalu_start {
            nalus.push(&data[nalu_start..next_pos]);
        }
        nalu_start = next_pos + next_len;
    }

    if nalu_start < data.len() {
        nalus.push(&data[nalu_start..]);
    }

    nalus
}

/// Converts an Annex-B byte stream into an ISOBMFF length-prefixed sample,
/// retaining all NAL units.
///
/// `length_size_minus_one` must be `0` (1-byte lengths), `1` (2-byte lengths),
/// or `3` (4-byte lengths).
pub fn annexb_to_length_prefixed(
    annexb: &[u8],
    length_size_minus_one: u8,
) -> Result<Vec<u8>, FormatError> {
    annexb_to_length_prefixed_filtered(annexb, length_size_minus_one, false)
}

/// Converts an Annex-B byte stream into an ISOBMFF length-prefixed sample,
/// optionally stripping out-of-band VVC configuration NAL units
/// (OPI/DCI/VPS/SPS/PPS/PREFIX_APS/PREFIX_SEI).
///
/// `length_size_minus_one` must be `0` (1-byte lengths), `1` (2-byte lengths),
/// or `3` (4-byte lengths).
pub fn annexb_to_length_prefixed_filtered(
    annexb: &[u8],
    length_size_minus_one: u8,
    strip_config_nalus: bool,
) -> Result<Vec<u8>, FormatError> {
    validate_length_size_minus_one(length_size_minus_one)?;
    let length_size = usize::from(length_size_minus_one) + 1;
    let nalus = split_annexb_nalus(annexb);

    let mut out = Vec::with_capacity(annexb.len());
    for nalu in nalus {
        if strip_config_nalus && vvc_nal_unit_type(nalu).is_some_and(is_config_nalu_type) {
            continue;
        }
        push_nalu_length(&mut out, nalu.len(), length_size)?;
        out.extend_from_slice(nalu);
    }

    Ok(out)
}

/// Extracts VVC configuration NAL units (`OPI`, `DCI`, `VPS`, `SPS`, `PPS`,
/// `PREFIX_APS`, `PREFIX_SEI`) from an Annex-B byte stream into a
/// [`VvcDecoderConfigurationRecord`].
///
/// Duplicate identical NAL units are deduplicated while preserving order.
/// Because ISO/IEC 14496-15 §11.2.4.2.3 fixes `num_nalus = 1` for `OPI` (12)
/// and `DCI` (13), each distinct `OPI` or `DCI` NAL unit is placed in its own
/// single-element [`VvcNaluArray`].
pub fn extract_vvcc_from_annexb(
    annexb: &[u8],
    length_size_minus_one: u8,
) -> Result<VvcDecoderConfigurationRecord, FormatError> {
    validate_length_size_minus_one(length_size_minus_one)?;

    let mut grouped: [Vec<Vec<u8>>; 7] = Default::default();
    for nalu in split_annexb_nalus(annexb) {
        let Some(nal_type) = vvc_nal_unit_type(nalu) else {
            continue;
        };
        let Some(slot) = CONFIG_NALU_TYPES.iter().position(|&ty| ty == nal_type) else {
            continue;
        };
        if nalu.len() > usize::from(u16::MAX) {
            return Err(FormatError::IsobmffLimit(
                "vvcC configuration NALU exceeds u16 length",
            ));
        }
        if !grouped[slot]
            .iter()
            .any(|existing| existing.as_slice() == nalu)
        {
            grouped[slot].push(nalu.to_vec());
        }
    }

    let mut arrays = Vec::new();
    for (slot, nalus) in grouped.into_iter().enumerate() {
        if nalus.is_empty() {
            continue;
        }
        let nal_unit_type = CONFIG_NALU_TYPES[slot];
        let array_completeness = nal_unit_type != NAL_UNIT_PREFIX_SEI;
        if is_single_nalu_array_type(nal_unit_type) {
            for nalu in nalus {
                arrays.push(VvcNaluArray {
                    array_completeness,
                    nal_unit_type,
                    nalus: vec![nalu],
                });
            }
        } else {
            arrays.push(VvcNaluArray {
                array_completeness,
                nal_unit_type,
                nalus,
            });
        }
    }

    Ok(VvcDecoderConfigurationRecord {
        length_size_minus_one,
        ptl_present_flag: false,
        ols_idx: 0,
        num_sublayers: 0,
        constant_frame_rate: 0,
        chroma_format_idc: 0,
        bit_depth_minus8: 0,
        ptl: None,
        max_picture_width: 0,
        max_picture_height: 0,
        avg_frame_rate: 0,
        arrays,
    })
}

/// Converts an ISOBMFF length-prefixed sample into an Annex-B byte stream
/// using 4-byte (`00 00 00 01`) start codes.
///
/// `length_size_minus_one` must be `0` (1-byte lengths), `1` (2-byte lengths),
/// or `3` (4-byte lengths).
pub fn length_prefixed_to_annexb(
    sample: &[u8],
    length_size_minus_one: u8,
) -> Result<Vec<u8>, FormatError> {
    validate_length_size_minus_one(length_size_minus_one)?;
    let length_size = usize::from(length_size_minus_one) + 1;

    let mut pos = 0_usize;
    let mut out = Vec::with_capacity(sample.len());

    while pos < sample.len() {
        let len_end = pos
            .checked_add(length_size)
            .ok_or(FormatError::IsobmffLimit("NALU length offset overflow"))?;
        let len_bytes = sample
            .get(pos..len_end)
            .ok_or(FormatError::Isobmff("truncated NALU length prefix"))?;
        let nalu_len = read_nalu_length(len_bytes)?;
        if nalu_len == 0 {
            return Err(FormatError::Isobmff(
                "zero-length NALU in length-prefixed sample",
            ));
        }

        let payload_end = len_end
            .checked_add(nalu_len)
            .ok_or(FormatError::IsobmffLimit("NALU payload offset overflow"))?;
        let payload = sample
            .get(len_end..payload_end)
            .ok_or(FormatError::Isobmff("truncated NALU payload"))?;

        out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        out.extend_from_slice(payload);
        pos = payload_end;
    }

    Ok(out)
}

/// Validates that `length_size_minus_one` is one of the legal ISO/IEC 14496-15 values (`0`, `1`, `3`).
fn validate_length_size_minus_one(length_size_minus_one: u8) -> Result<(), FormatError> {
    match length_size_minus_one {
        0 | 1 | 3 => Ok(()),
        _ => Err(FormatError::Isobmff(
            "vvcC length_size_minus_one must be 0, 1, or 3",
        )),
    }
}

/// Returns `true` for NALU types whose `vvcC` array omits `num_nalus` (fixed to 1).
#[inline]
const fn is_single_nalu_array_type(nal_unit_type: u8) -> bool {
    nal_unit_type == NAL_UNIT_OPI || nal_unit_type == NAL_UNIT_DCI
}

/// Returns `true` if `nal_unit_type` is one of the VVC configuration NALU types.
#[inline]
const fn is_config_nalu_type(nal_unit_type: u8) -> bool {
    matches!(
        nal_unit_type,
        NAL_UNIT_OPI
            | NAL_UNIT_DCI
            | NAL_UNIT_VPS
            | NAL_UNIT_SPS
            | NAL_UNIT_PPS
            | NAL_UNIT_PREFIX_APS
            | NAL_UNIT_PREFIX_SEI
    )
}

/// Finds the next Annex-B start code (`00 00 00 01` or `00 00 01`) at or after `from`.
///
/// Returns `(start_offset, start_code_len)`.
fn find_start_code(data: &[u8], from: usize) -> Option<(usize, usize)> {
    if data.len().saturating_sub(from) < 3 {
        return None;
    }
    let mut i = from;
    while i + 2 < data.len() {
        if data[i] == 0x00 && data[i + 1] == 0x00 {
            if i + 3 < data.len() && data[i + 2] == 0x00 && data[i + 3] == 0x01 {
                return Some((i, 4));
            }
            if data[i + 2] == 0x01 {
                return Some((i, 3));
            }
        }
        i += 1;
    }
    None
}

/// Appends a big-endian NALU length prefix of `length_size` (1, 2, or 4) bytes.
fn push_nalu_length(out: &mut Vec<u8>, len: usize, length_size: usize) -> Result<(), FormatError> {
    match length_size {
        1 => {
            let v = u8::try_from(len)
                .map_err(|_| FormatError::IsobmffLimit("NALU length exceeds 1-byte limit"))?;
            out.push(v);
        }
        2 => {
            let v = u16::try_from(len)
                .map_err(|_| FormatError::IsobmffLimit("NALU length exceeds 2-byte limit"))?;
            out.extend_from_slice(&v.to_be_bytes());
        }
        4 => {
            let v = u32::try_from(len)
                .map_err(|_| FormatError::IsobmffLimit("NALU length exceeds 4-byte limit"))?;
            out.extend_from_slice(&v.to_be_bytes());
        }
        _ => {
            return Err(FormatError::Isobmff(
                "vvcC length_size_minus_one must be 0, 1, or 3",
            ));
        }
    }
    Ok(())
}

/// Reads a big-endian NALU length prefix of 1, 2, or 4 bytes.
fn read_nalu_length(bytes: &[u8]) -> Result<usize, FormatError> {
    match bytes.len() {
        1 => Ok(usize::from(bytes[0])),
        2 => Ok(usize::from(u16::from_be_bytes([bytes[0], bytes[1]]))),
        4 => usize::try_from(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            .map_err(|_| FormatError::IsobmffLimit("NALU length exceeds platform usize")),
        _ => Err(FormatError::Isobmff(
            "vvcC length_size_minus_one must be 0, 1, or 3",
        )),
    }
}

/// Bounds-checked big-endian byte cursor for `vvcC` parsing.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self, err: &'static str) -> Result<u8, FormatError> {
        let byte = *self.data.get(self.pos).ok_or(FormatError::Isobmff(err))?;
        self.pos += 1;
        Ok(byte)
    }

    fn read_u16(&mut self, err: &'static str) -> Result<u16, FormatError> {
        let bytes = self.read_bytes(2, err)?;
        Ok(u16::from_be_bytes([bytes[0], bytes[1]]))
    }

    fn read_u32(&mut self, err: &'static str) -> Result<u32, FormatError> {
        let bytes = self.read_bytes(4, err)?;
        Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_bytes(&mut self, len: usize, err: &'static str) -> Result<&'a [u8], FormatError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(FormatError::IsobmffLimit("vvcC cursor overflow"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(FormatError::Isobmff(err))?;
        self.pos = end;
        Ok(slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper to build a synthetic VVC NALU with a valid 2-byte H.266 header.
    fn make_vvc_nalu(
        nal_unit_type: u8,
        layer_id: u8,
        temporal_id_plus1: u8,
        body: &[u8],
    ) -> Vec<u8> {
        let mut nalu = Vec::with_capacity(2 + body.len());
        nalu.push(layer_id & 0x3F);
        nalu.push(((nal_unit_type & 0x1F) << 3) | (temporal_id_plus1 & 0x07));
        nalu.extend_from_slice(body);
        nalu
    }

    #[test]
    fn vvcc_round_trip_with_single_sublayer_ptl() {
        let sps = make_vvc_nalu(NAL_UNIT_SPS, 0, 1, &[0x11, 0x22, 0x33, 0x44]);
        let pps = make_vvc_nalu(NAL_UNIT_PPS, 0, 1, &[0x55, 0x66]);

        let record = VvcDecoderConfigurationRecord {
            length_size_minus_one: 3,
            ptl_present_flag: true,
            ols_idx: 0x155, // 9-bit pattern 1_0101_0101
            num_sublayers: 1,
            constant_frame_rate: 2,
            chroma_format_idc: 1, // 4:2:0
            bit_depth_minus8: 2,  // 10-bit
            ptl: Some(VvcPtlRecord {
                num_bytes_constraint_info: 1,
                general_profile_idc: 1, // Main 10
                general_tier_flag: false,
                general_level_idc: 83, // Level 5.1
                ptl_frame_only_constraint_flag: true,
                ptl_multi_layer_enabled_flag: false,
                general_constraint_info: vec![0x2A], // 6-bit value
                ptl_sublayer_level_present_flag: vec![],
                sublayer_level_idc: vec![],
                general_sub_profile_idc: vec![],
            }),
            max_picture_width: 3840,
            max_picture_height: 2160,
            avg_frame_rate: 60 * 256 / 10, // 6.0 fps
            arrays: vec![
                VvcNaluArray {
                    array_completeness: true,
                    nal_unit_type: NAL_UNIT_SPS,
                    nalus: vec![sps.clone()],
                },
                VvcNaluArray {
                    array_completeness: true,
                    nal_unit_type: NAL_UNIT_PPS,
                    nalus: vec![pps.clone()],
                },
            ],
        };

        let bytes = record.to_bytes().expect("serialize vvcC");

        // Verify exact bit-level wire format of the first 4 bytes:
        // byte 0: 11111_11_1 = 0xFF
        assert_eq!(bytes[0], 0b1111_1111);
        // ols_idx = 0x155 -> b0 = 0xAA, b1 bit 7 = 1
        // num_sublayers = 1 (001), cfr = 2 (10), chroma = 1 (01) -> b1 = 1_001_10_01 = 0x99
        // bit_depth_minus8 = 2 (010), reserved = 11111 -> b2 = 010_11111 = 0x5F
        assert_eq!(bytes[1], 0xAA);
        assert_eq!(bytes[2], 0x99);
        assert_eq!(bytes[3], 0x5F);
        // PTL byte 0: reserved(00) | num_bytes_constraint_info(1) = 0x01
        assert_eq!(bytes[4], 0x01);
        // PTL byte 1: profile(1) << 1 | tier(0) = 0x02
        assert_eq!(bytes[5], 0x02);
        // PTL byte 2: general_level_idc = 83
        assert_eq!(bytes[6], 83);
        // PTL byte 3: frame_only(1) | multi_layer(0) | gci(0x2A) = 0xAA
        assert_eq!(bytes[7], 0xAA);
        // num_sublayers == 1 -> no sublayer flags byte! Next byte is ptl_num_sub_profiles = 0.
        assert_eq!(bytes[8], 0x00);

        let parsed = VvcDecoderConfigurationRecord::parse(&bytes).expect("parse vvcC");
        assert_eq!(parsed, record);
    }

    #[test]
    fn vvcc_round_trip_without_ptl() {
        let vps = make_vvc_nalu(NAL_UNIT_VPS, 0, 1, &[0xDE, 0xAD]);
        let record = VvcDecoderConfigurationRecord {
            length_size_minus_one: 1,
            ptl_present_flag: false,
            ols_idx: 0,
            num_sublayers: 0,
            constant_frame_rate: 0,
            chroma_format_idc: 0,
            bit_depth_minus8: 0,
            ptl: None,
            max_picture_width: 0,
            max_picture_height: 0,
            avg_frame_rate: 0,
            arrays: vec![VvcNaluArray {
                array_completeness: false,
                nal_unit_type: NAL_UNIT_VPS,
                nalus: vec![vps],
            }],
        };

        let bytes = record.to_bytes().expect("serialize vvcC without PTL");
        // byte 0: 11111_01_0 = 0xFA
        assert_eq!(bytes[0], 0b1111_1010);
        // byte 1: num_of_arrays = 1
        assert_eq!(bytes[1], 1);
        // byte 2: completeness(0) | reserved(00) | VPS(14) = 0x0E
        assert_eq!(bytes[2], NAL_UNIT_VPS);

        let parsed = VvcDecoderConfigurationRecord::parse(&bytes).expect("parse vvcC without PTL");
        assert_eq!(parsed, record);
    }

    #[test]
    fn vvcc_opi_and_dci_omit_num_nalus_field() {
        let opi = make_vvc_nalu(NAL_UNIT_OPI, 0, 1, &[0x01, 0x02]);
        let dci = make_vvc_nalu(NAL_UNIT_DCI, 0, 1, &[0x03, 0x04, 0x05]);

        let record = VvcDecoderConfigurationRecord {
            length_size_minus_one: 3,
            ptl_present_flag: false,
            ols_idx: 0,
            num_sublayers: 0,
            constant_frame_rate: 0,
            chroma_format_idc: 0,
            bit_depth_minus8: 0,
            ptl: None,
            max_picture_width: 0,
            max_picture_height: 0,
            avg_frame_rate: 0,
            arrays: vec![
                VvcNaluArray {
                    array_completeness: true,
                    nal_unit_type: NAL_UNIT_OPI,
                    nalus: vec![opi.clone()],
                },
                VvcNaluArray {
                    array_completeness: true,
                    nal_unit_type: NAL_UNIT_DCI,
                    nalus: vec![dci.clone()],
                },
            ],
        };

        let bytes = record.to_bytes().expect("serialize OPI/DCI");
        // Expected size:
        // 1 (header) + 1 (num_of_arrays)
        // + 1 (OPI arr header) + 2 (len) + 4 (OPI payload)   [no 2-byte num_nalus!]
        // + 1 (DCI arr header) + 2 (len) + 5 (DCI payload)   [no 2-byte num_nalus!]
        assert_eq!(
            bytes.len(),
            1 + 1 + (1 + 2 + opi.len()) + (1 + 2 + dci.len())
        );

        let parsed = VvcDecoderConfigurationRecord::parse(&bytes).expect("parse OPI/DCI");
        assert_eq!(parsed, record);

        // OPI/DCI with != 1 NALU must be rejected on serialization.
        let mut invalid = record.clone();
        invalid.arrays[0].nalus.push(opi);
        assert!(invalid.to_bytes().is_err());

        let mut empty_dci = record;
        empty_dci.arrays[1].nalus.clear();
        assert!(empty_dci.to_bytes().is_err());
    }

    #[test]
    fn vvcc_multi_sublayer_ptl_and_sub_profiles() {
        // Test num_sublayers = 4 (flags for i = 2, 1, 0 -> 3 bits + 5 zero padding bits)
        // and multi-byte general_constraint_info + multiple sub-profiles.
        let record = VvcDecoderConfigurationRecord {
            length_size_minus_one: 0,
            ptl_present_flag: true,
            ols_idx: 3,
            num_sublayers: 4,
            constant_frame_rate: 1,
            chroma_format_idc: 3,
            bit_depth_minus8: 4,
            ptl: Some(VvcPtlRecord {
                num_bytes_constraint_info: 3,
                general_profile_idc: 65,
                general_tier_flag: true,
                general_level_idc: 99,
                ptl_frame_only_constraint_flag: false,
                ptl_multi_layer_enabled_flag: true,
                general_constraint_info: vec![0x15, 0xAB, 0xCD],
                // Index 0 = sublayer 0 (true), index 1 = sublayer 1 (false), index 2 = sublayer 2 (true).
                // Wire order: i=2 (1), i=1 (0), i=0 (1), padding 00000 -> 0b1010_0000 = 0xA0.
                ptl_sublayer_level_present_flag: vec![true, false, true],
                // Wire order: level for i=2 first, then level for i=0.
                sublayer_level_idc: vec![67, 51],
                general_sub_profile_idc: vec![0x1122_3344, 0x5566_7788],
            }),
            max_picture_width: 1920,
            max_picture_height: 1080,
            avg_frame_rate: 0,
            arrays: vec![],
        };

        let bytes = record.to_bytes().expect("serialize multi-sublayer PTL");
        // Verify flags byte position:
        // 1 (hdr) + 3 (ols..res) + 3 (ptl hdr..level) + 3 (constraint info) = offset 10
        assert_eq!(bytes[10], 0b1010_0000);
        assert_eq!(bytes[11], 67);
        assert_eq!(bytes[12], 51);
        assert_eq!(bytes[13], 2); // ptl_num_sub_profiles

        let parsed = VvcDecoderConfigurationRecord::parse(&bytes).expect("parse multi-sublayer");
        assert_eq!(parsed, record);

        // Also test maximum num_sublayers = 7 (6 flag bits + 2 zero padding bits).
        let max_sublayers = VvcDecoderConfigurationRecord {
            length_size_minus_one: 3,
            ptl_present_flag: true,
            ols_idx: 511,
            num_sublayers: 7,
            constant_frame_rate: 3,
            chroma_format_idc: 2,
            bit_depth_minus8: 7,
            ptl: Some(VvcPtlRecord {
                num_bytes_constraint_info: 1,
                general_profile_idc: 127,
                general_tier_flag: true,
                general_level_idc: 155,
                ptl_frame_only_constraint_flag: true,
                ptl_multi_layer_enabled_flag: true,
                general_constraint_info: vec![0x3F],
                ptl_sublayer_level_present_flag: vec![true, true, false, true, false, true],
                sublayer_level_idc: vec![120, 100, 80, 60],
                general_sub_profile_idc: vec![0xCAFE_BABE],
            }),
            max_picture_width: 7680,
            max_picture_height: 4320,
            avg_frame_rate: 15360,
            arrays: vec![],
        };
        let bytes7 = max_sublayers.to_bytes().expect("serialize 7 sublayers");
        assert_eq!(
            VvcDecoderConfigurationRecord::parse(&bytes7).expect("parse 7 sublayers"),
            max_sublayers
        );
    }

    #[test]
    fn vvcc_rejects_truncated_and_corrupt_inputs() {
        // Empty input.
        assert!(VvcDecoderConfigurationRecord::parse(&[]).is_err());

        // Invalid length_size_minus_one == 2 (bits 2..1 = 10 -> 0b1111_1100 = 0xFC).
        assert!(VvcDecoderConfigurationRecord::parse(&[0xFC, 0x00]).is_err());

        // Valid header with ptl_present_flag = true, but truncated at every prefix length.
        let full = VvcDecoderConfigurationRecord {
            length_size_minus_one: 3,
            ptl_present_flag: true,
            ols_idx: 1,
            num_sublayers: 3,
            constant_frame_rate: 0,
            chroma_format_idc: 1,
            bit_depth_minus8: 2,
            ptl: Some(VvcPtlRecord {
                num_bytes_constraint_info: 2,
                general_profile_idc: 1,
                general_tier_flag: false,
                general_level_idc: 67,
                ptl_frame_only_constraint_flag: true,
                ptl_multi_layer_enabled_flag: false,
                general_constraint_info: vec![0x01, 0x02],
                ptl_sublayer_level_present_flag: vec![true, true],
                sublayer_level_idc: vec![51, 35],
                general_sub_profile_idc: vec![0x0102_0304],
            }),
            max_picture_width: 1280,
            max_picture_height: 720,
            avg_frame_rate: 7680,
            arrays: vec![VvcNaluArray {
                array_completeness: true,
                nal_unit_type: NAL_UNIT_SPS,
                nalus: vec![make_vvc_nalu(NAL_UNIT_SPS, 0, 1, &[0xAA, 0xBB])],
            }],
        }
        .to_bytes()
        .expect("serialize");

        for cut in 0..full.len() {
            assert!(
                VvcDecoderConfigurationRecord::parse(&full[..cut]).is_err(),
                "expected error for truncation at byte {cut}"
            );
        }

        // num_sublayers == 0 when ptl_present_flag == true.
        let mut zero_sublayers = full.clone();
        zero_sublayers[2] &= 0b1000_1111; // clear num_sublayers bits
        assert!(VvcDecoderConfigurationRecord::parse(&zero_sublayers).is_err());

        // num_bytes_constraint_info == 0.
        let mut zero_constraint = full;
        zero_constraint[4] = 0x00;
        assert!(VvcDecoderConfigurationRecord::parse(&zero_constraint).is_err());
    }

    #[test]
    fn annexb_and_length_prefixed_round_trip_all_length_sizes() {
        let sps = make_vvc_nalu(NAL_UNIT_SPS, 0, 1, &[0x10, 0x20, 0x30]);
        let pps = make_vvc_nalu(NAL_UNIT_PPS, 0, 1, &[0x40, 0x50]);
        let idr = make_vvc_nalu(7, 0, 1, &[0x60, 0x70, 0x80, 0x90]); // IDR_W_RADL = 7

        // Mix 4-byte and 3-byte Annex-B start codes.
        let mut annexb = Vec::new();
        annexb.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        annexb.extend_from_slice(&sps);
        annexb.extend_from_slice(&[0x00, 0x00, 0x01]);
        annexb.extend_from_slice(&pps);
        annexb.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        annexb.extend_from_slice(&idr);

        let split = split_annexb_nalus(&annexb);
        assert_eq!(split, vec![sps.as_slice(), pps.as_slice(), idr.as_slice()]);

        for len_minus_one in [0_u8, 1, 3] {
            let lp = annexb_to_length_prefixed(&annexb, len_minus_one)
                .expect("annexb to length-prefixed");
            let restored =
                length_prefixed_to_annexb(&lp, len_minus_one).expect("length-prefixed to annexb");
            assert_eq!(
                split_annexb_nalus(&restored),
                vec![sps.as_slice(), pps.as_slice(), idr.as_slice()],
                "round-trip failed for length_size_minus_one={len_minus_one}"
            );
        }

        // Filtered conversion strips configuration NALUs (keeps only IDR).
        let filtered =
            annexb_to_length_prefixed_filtered(&annexb, 3, true).expect("filtered length-prefixed");
        let restored_filtered = length_prefixed_to_annexb(&filtered, 3).expect("restore filtered");
        assert_eq!(split_annexb_nalus(&restored_filtered), vec![idr.as_slice()]);

        // Invalid length_size_minus_one == 2 is rejected.
        assert!(annexb_to_length_prefixed(&annexb, 2).is_err());
        assert!(length_prefixed_to_annexb(&[0, 0, 1, 0xAA], 2).is_err());

        // Truncated length-prefixed sample is rejected.
        assert!(length_prefixed_to_annexb(&[0x00, 0x00, 0x00, 0x05, 0xAA], 3).is_err());
        // Zero-length NALU is rejected.
        assert!(length_prefixed_to_annexb(&[0x00, 0x00, 0x00, 0x00], 3).is_err());
        // NALU larger than 255 bytes fails with 1-byte length prefix.
        let mut big_annexb = vec![0x00, 0x00, 0x00, 0x01];
        big_annexb.extend_from_slice(&make_vvc_nalu(7, 0, 1, &[0xAB; 260]));
        assert!(annexb_to_length_prefixed(&big_annexb, 0).is_err());
        assert!(annexb_to_length_prefixed(&big_annexb, 1).is_ok());
    }

    #[test]
    fn extract_vvcc_from_annexb_extracts_all_config_types_and_round_trips() {
        let opi = make_vvc_nalu(NAL_UNIT_OPI, 0, 1, &[0x01]);
        let dci = make_vvc_nalu(NAL_UNIT_DCI, 0, 1, &[0x02]);
        let vps = make_vvc_nalu(NAL_UNIT_VPS, 0, 1, &[0x03]);
        let sps = make_vvc_nalu(NAL_UNIT_SPS, 0, 1, &[0x04]);
        let pps = make_vvc_nalu(NAL_UNIT_PPS, 0, 1, &[0x05]);
        let aps = make_vvc_nalu(NAL_UNIT_PREFIX_APS, 0, 1, &[0x06]);
        let sei = make_vvc_nalu(NAL_UNIT_PREFIX_SEI, 0, 1, &[0x07]);
        let vcl = make_vvc_nalu(7, 0, 1, &[0x08]); // IDR slice (must not be extracted)

        let mut annexb = Vec::new();
        for nalu in [&dci, &opi, &vps, &sps, &sps, &pps, &aps, &sei, &vcl] {
            annexb.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
            annexb.extend_from_slice(nalu);
        }

        let record = extract_vvcc_from_annexb(&annexb, 3).expect("extract vvcC");
        assert_eq!(record.length_size_minus_one, 3);
        assert!(!record.ptl_present_flag);
        assert_eq!(record.arrays.len(), 7);
        assert_eq!(
            record
                .arrays
                .iter()
                .map(|a| a.nal_unit_type)
                .collect::<Vec<_>>(),
            vec![
                NAL_UNIT_OPI,
                NAL_UNIT_DCI,
                NAL_UNIT_VPS,
                NAL_UNIT_SPS,
                NAL_UNIT_PPS,
                NAL_UNIT_PREFIX_APS,
                NAL_UNIT_PREFIX_SEI,
            ]
        );
        // Duplicate SPS was deduplicated.
        assert_eq!(record.arrays[3].nalus.len(), 1);
        // PREFIX_SEI has array_completeness = false; parameter sets have true.
        assert!(record.arrays[0].array_completeness);
        assert!(!record.arrays[6].array_completeness);

        // Extracted record must serialize and parse back identically.
        let bytes = record.to_bytes().expect("serialize extracted vvcC");
        let parsed = VvcDecoderConfigurationRecord::parse(&bytes).expect("parse extracted vvcC");
        assert_eq!(parsed, record);
    }
}
