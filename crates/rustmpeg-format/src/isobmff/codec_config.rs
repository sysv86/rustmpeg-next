// SPDX-License-Identifier: Apache-2.0
//! Typed ISOBMFF codec configuration boxes (`dOps`, `dfLa`, `av2C`) and
//! Segment Index boxes (`sidx`, ISO/IEC 14496-12 §8.16.3).

use crate::FormatError;

/// Opus Specific Box (`dOps`) payload defined by Encapsulation of Opus in ISO
/// Base Media File Format (v0.1.3 / §4.3.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DopsConfig {
    /// Box format version (must be `0`).
    pub version: u8,
    /// Number of output channels (`1..=255`).
    pub output_channel_count: u8,
    /// Number of samples at 48 kHz to discard from the start of decoding.
    pub pre_skip: u16,
    /// Original input sample rate in Hz (informational; `0` if unspecified).
    pub input_sample_rate: u32,
    /// Signed Q7.8 output gain in dB.
    pub output_gain: i16,
    /// Channel mapping family (`0` = mono/stereo, `1` = Vorbis, `255` = discrete).
    pub channel_mapping_family: u8,
    /// Number of coded Opus streams when `channel_mapping_family != 0`.
    pub stream_count: Option<u8>,
    /// Number of coupled stereo streams when `channel_mapping_family != 0`.
    pub coupled_count: Option<u8>,
    /// Per-output-channel mapping table when `channel_mapping_family != 0`.
    pub channel_mapping: Vec<u8>,
}

impl DopsConfig {
    /// Parses a `dOps` box payload.
    pub fn parse(data: &[u8]) -> Result<Self, FormatError> {
        if data.len() < 11 {
            return Err(FormatError::Isobmff("truncated dOps box"));
        }
        let version = data[0];
        if version != 0 {
            return Err(FormatError::Isobmff("unsupported dOps version"));
        }
        let output_channel_count = data[1];
        if output_channel_count == 0 {
            return Err(FormatError::Isobmff("dOps output_channel_count is zero"));
        }
        let pre_skip = u16::from_be_bytes([data[2], data[3]]);
        let input_sample_rate = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
        let output_gain = i16::from_be_bytes([data[8], data[9]]);
        let channel_mapping_family = data[10];

        if channel_mapping_family == 0 {
            return Ok(Self {
                version,
                output_channel_count,
                pre_skip,
                input_sample_rate,
                output_gain,
                channel_mapping_family,
                stream_count: None,
                coupled_count: None,
                channel_mapping: Vec::new(),
            });
        }
        let needed = 13 + usize::from(output_channel_count);
        if data.len() < needed {
            return Err(FormatError::Isobmff("truncated dOps channel mapping table"));
        }
        let stream_count = data[11];
        let coupled_count = data[12];
        if stream_count == 0 || coupled_count > stream_count {
            return Err(FormatError::Isobmff("invalid dOps stream/coupled count"));
        }
        let channel_mapping = data[13..needed].to_vec();
        Ok(Self {
            version,
            output_channel_count,
            pre_skip,
            input_sample_rate,
            output_gain,
            channel_mapping_family,
            stream_count: Some(stream_count),
            coupled_count: Some(coupled_count),
            channel_mapping,
        })
    }

    /// Serializes this `dOps` configuration into box payload bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
        if self.version != 0 || self.output_channel_count == 0 {
            return Err(FormatError::Isobmff(
                "invalid dOps version or channel count",
            ));
        }
        let mut out = Vec::with_capacity(13 + self.channel_mapping.len());
        out.push(self.version);
        out.push(self.output_channel_count);
        out.extend_from_slice(&self.pre_skip.to_be_bytes());
        out.extend_from_slice(&self.input_sample_rate.to_be_bytes());
        out.extend_from_slice(&self.output_gain.to_be_bytes());
        out.push(self.channel_mapping_family);
        if self.channel_mapping_family != 0 {
            let sc = self
                .stream_count
                .ok_or(FormatError::Isobmff("missing dOps stream_count"))?;
            let cc = self
                .coupled_count
                .ok_or(FormatError::Isobmff("missing dOps coupled_count"))?;
            if sc == 0
                || cc > sc
                || self.channel_mapping.len() != usize::from(self.output_channel_count)
            {
                return Err(FormatError::Isobmff("invalid dOps mapping table"));
            }
            out.push(sc);
            out.push(cc);
            out.extend_from_slice(&self.channel_mapping);
        }
        Ok(out)
    }
}

/// One FLAC metadata block carried inside a `dfLa` full-box.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DflaMetadataBlock {
    /// 7-bit FLAC metadata block type (`0` = STREAMINFO, `4` = VORBIS_COMMENT, etc.).
    pub block_type: u8,
    /// Raw metadata block body bytes.
    pub data: Vec<u8>,
}

/// FLAC Specific Box (`dfLa`) full-box payload (Encapsulation of FLAC in
/// ISO Base Media File Format §3.3.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DflaConfig {
    /// Full-box version (must be `0`).
    pub version: u8,
    /// Full-box 24-bit flags (must be `0`).
    pub flags: u32,
    /// Sequence of FLAC metadata blocks; the first block must be `STREAMINFO` (34 bytes).
    pub blocks: Vec<DflaMetadataBlock>,
}

impl DflaConfig {
    /// Parses a `dfLa` full-box payload (including its 4-byte version/flags header).
    pub fn parse(data: &[u8]) -> Result<Self, FormatError> {
        if data.len() < 4 {
            return Err(FormatError::Isobmff("truncated dfLa full-box"));
        }
        let version = data[0];
        let flags = u32::from_be_bytes([0, data[1], data[2], data[3]]);
        if version != 0 || flags != 0 {
            return Err(FormatError::Isobmff("unsupported dfLa version or flags"));
        }
        let mut pos = 4usize;
        let mut blocks = Vec::new();
        while pos < data.len() {
            if pos + 4 > data.len() {
                return Err(FormatError::Isobmff("truncated dfLa metadata block header"));
            }
            let header = data[pos];
            let is_last = (header & 0x80) != 0;
            let block_type = header & 0x7F;
            if block_type == 127 {
                return Err(FormatError::Isobmff(
                    "forbidden FLAC metadata block type 127",
                ));
            }
            let len = ((usize::from(data[pos + 1])) << 16)
                | ((usize::from(data[pos + 2])) << 8)
                | usize::from(data[pos + 3]);
            pos += 4;
            if pos.checked_add(len).is_none_or(|end| end > data.len()) {
                return Err(FormatError::Isobmff("truncated dfLa metadata block body"));
            }
            blocks.push(DflaMetadataBlock {
                block_type,
                data: data[pos..pos + len].to_vec(),
            });
            pos += len;
            if is_last {
                break;
            }
        }
        if blocks
            .first()
            .is_none_or(|b| b.block_type != 0 || b.data.len() != 34)
        {
            return Err(FormatError::Isobmff(
                "dfLa must begin with a 34-byte STREAMINFO block",
            ));
        }
        Ok(Self {
            version,
            flags,
            blocks,
        })
    }

    /// Returns the 34-byte `STREAMINFO` payload from the first metadata block.
    #[must_use]
    pub fn streaminfo(&self) -> Option<&[u8]> {
        self.blocks
            .first()
            .filter(|b| b.block_type == 0 && b.data.len() == 34)
            .map(|b| b.data.as_slice())
    }

    /// Serializes this `dfLa` configuration into full-box payload bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
        if self.version != 0 || self.flags != 0 || self.blocks.is_empty() {
            return Err(FormatError::Isobmff("invalid dfLa configuration"));
        }
        if self.blocks[0].block_type != 0 || self.blocks[0].data.len() != 34 {
            return Err(FormatError::Isobmff(
                "dfLa must begin with a 34-byte STREAMINFO block",
            ));
        }
        let mut out = vec![
            self.version,
            ((self.flags >> 16) & 0xFF) as u8,
            ((self.flags >> 8) & 0xFF) as u8,
            (self.flags & 0xFF) as u8,
        ];
        let last_idx = self.blocks.len() - 1;
        for (idx, block) in self.blocks.iter().enumerate() {
            if block.block_type >= 127 || block.data.len() > 0x00FF_FFFF {
                return Err(FormatError::Isobmff("invalid dfLa metadata block"));
            }
            let last_bit = if idx == last_idx { 0x80 } else { 0x00 };
            out.push(last_bit | block.block_type);
            let len = block.data.len() as u32;
            out.push(((len >> 16) & 0xFF) as u8);
            out.push(((len >> 8) & 0xFF) as u8);
            out.push((len & 0xFF) as u8);
            out.extend_from_slice(&block.data);
        }
        Ok(out)
    }
}

/// AV2 Codec Configuration Record (`av2C`) payload following the AOMedia
/// AV1/AV2 ISOBMFF 4-byte fixed header + trailing `configOBUs` layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Av2Config {
    /// Configuration record version (`1`).
    pub version: u8,
    /// Sequence profile (`0..=7`).
    pub seq_profile: u8,
    /// Primary sequence level index (`0..=31`).
    pub seq_level_idx_0: u8,
    /// Sequence tier flag (`0` = Main, `1` = High).
    pub seq_tier_0: bool,
    /// High bit-depth flag (`true` for 10/12-bit).
    pub high_bitdepth: bool,
    /// Twelve-bit flag (`true` for 12-bit when `high_bitdepth` is set).
    pub twelve_bit: bool,
    /// Monochrome (4:0:0) flag.
    pub monochrome: bool,
    /// Horizontal chroma subsampling flag (`true` for 4:2:0 / 4:2:2).
    pub chroma_subsampling_x: bool,
    /// Vertical chroma subsampling flag (`true` for 4:2:0).
    pub chroma_subsampling_y: bool,
    /// Chroma sample position (`0` = unknown, `1` = vertical, `2` = colocated).
    pub chroma_sample_position: u8,
    /// Optional initial presentation delay minus one (`0..=15`).
    pub initial_presentation_delay_minus_one: Option<u8>,
    /// Trailing configuration OBUs (e.g. Sequence Header OBU).
    pub config_obus: Vec<u8>,
}

impl Av2Config {
    /// Parses an `av2C` box payload.
    pub fn parse(data: &[u8]) -> Result<Self, FormatError> {
        if data.len() < 4 {
            return Err(FormatError::Isobmff("truncated av2C box"));
        }
        if (data[0] & 0x80) == 0 {
            return Err(FormatError::Isobmff("av2C marker bit must be 1"));
        }
        let version = data[0] & 0x7F;
        if version != 1 {
            return Err(FormatError::Isobmff("unsupported av2C version"));
        }
        let seq_profile = (data[1] >> 5) & 0x07;
        let seq_level_idx_0 = data[1] & 0x1F;
        let b2 = data[2];
        let seq_tier_0 = (b2 & 0x80) != 0;
        let high_bitdepth = (b2 & 0x40) != 0;
        let twelve_bit = (b2 & 0x20) != 0;
        let monochrome = (b2 & 0x10) != 0;
        let chroma_subsampling_x = (b2 & 0x08) != 0;
        let chroma_subsampling_y = (b2 & 0x04) != 0;
        let chroma_sample_position = b2 & 0x03;
        let b3 = data[3];
        let initial_presentation_delay_minus_one = if (b3 & 0x10) != 0 {
            Some(b3 & 0x0F)
        } else {
            None
        };
        Ok(Self {
            version,
            seq_profile,
            seq_level_idx_0,
            seq_tier_0,
            high_bitdepth,
            twelve_bit,
            monochrome,
            chroma_subsampling_x,
            chroma_subsampling_y,
            chroma_sample_position,
            initial_presentation_delay_minus_one,
            config_obus: data[4..].to_vec(),
        })
    }

    /// Serializes this `av2C` record into box payload bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>, FormatError> {
        if self.version != 1
            || self.seq_profile > 7
            || self.seq_level_idx_0 > 31
            || self.chroma_sample_position > 3
        {
            return Err(FormatError::Isobmff("invalid av2C field value"));
        }
        let b0 = 0x80 | (self.version & 0x7F);
        let b1 = (self.seq_profile << 5) | (self.seq_level_idx_0 & 0x1F);
        let b2 = (u8::from(self.seq_tier_0) << 7)
            | (u8::from(self.high_bitdepth) << 6)
            | (u8::from(self.twelve_bit) << 5)
            | (u8::from(self.monochrome) << 4)
            | (u8::from(self.chroma_subsampling_x) << 3)
            | (u8::from(self.chroma_subsampling_y) << 2)
            | (self.chroma_sample_position & 0x03);
        let b3 = match self.initial_presentation_delay_minus_one {
            Some(v) if v <= 15 => 0x10 | v,
            Some(_) => return Err(FormatError::Isobmff("invalid av2C presentation delay")),
            None => 0x00,
        };
        let mut out = Vec::with_capacity(4 + self.config_obus.len());
        out.extend_from_slice(&[b0, b1, b2, b3]);
        out.extend_from_slice(&self.config_obus);
        Ok(out)
    }
}

/// One subsegment reference entry inside an ISO/IEC 14496-12 `sidx` box.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SidxReference {
    /// `true` when pointing to another `sidx` box, `false` for a media subsegment (`moof`+`mdat`).
    pub reference_type: bool,
    /// Referenced byte size (31-bit unsigned).
    pub referenced_size: u32,
    /// Subsegment duration in `sidx.timescale` ticks.
    pub subsegment_duration: u32,
    /// Whether the subsegment starts with a Stream Access Point (SAP).
    pub starts_with_sap: bool,
    /// SAP type (`0..=7`).
    pub sap_type: u8,
    /// SAP delta time (28-bit unsigned).
    pub sap_delta_time: u32,
}

/// Segment Index Box (`sidx`, ISO/IEC 14496-12 §8.16.3) for DASH/CMAF seeking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SidxBox {
    /// Full-box version (`0` = 32-bit times/offsets, `1` = 64-bit).
    pub version: u8,
    /// Reference track ID.
    pub reference_id: u32,
    /// Timescale in ticks per second.
    pub timescale: u32,
    /// Earliest presentation time in `timescale` ticks.
    pub earliest_presentation_time: u64,
    /// Byte offset from the end of this `sidx` box to the first referenced item.
    pub first_offset: u64,
    /// Subsegment reference entries.
    pub references: Vec<SidxReference>,
}

impl SidxBox {
    /// Parses a `sidx` full-box payload (excluding the 8-byte box header,
    /// including the 4-byte version/flags header).
    pub fn parse_full_box(data: &[u8]) -> Result<Self, FormatError> {
        if data.len() < 4 {
            return Err(FormatError::Isobmff("truncated sidx full-box"));
        }
        let version = data[0];
        let mut pos = 4usize;
        if pos + 8 > data.len() {
            return Err(FormatError::Isobmff("truncated sidx header"));
        }
        let reference_id =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let timescale =
            u32::from_be_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
        pos += 8;
        let (earliest_presentation_time, first_offset) = match version {
            0 => {
                if pos + 8 > data.len() {
                    return Err(FormatError::Isobmff("truncated sidx v0 times"));
                }
                let ept = u64::from(u32::from_be_bytes([
                    data[pos],
                    data[pos + 1],
                    data[pos + 2],
                    data[pos + 3],
                ]));
                let off = u64::from(u32::from_be_bytes([
                    data[pos + 4],
                    data[pos + 5],
                    data[pos + 6],
                    data[pos + 7],
                ]));
                pos += 8;
                (ept, off)
            }
            1 => {
                if pos + 16 > data.len() {
                    return Err(FormatError::Isobmff("truncated sidx v1 times"));
                }
                let ept = u64::from_be_bytes([
                    data[pos],
                    data[pos + 1],
                    data[pos + 2],
                    data[pos + 3],
                    data[pos + 4],
                    data[pos + 5],
                    data[pos + 6],
                    data[pos + 7],
                ]);
                let off = u64::from_be_bytes([
                    data[pos + 8],
                    data[pos + 9],
                    data[pos + 10],
                    data[pos + 11],
                    data[pos + 12],
                    data[pos + 13],
                    data[pos + 14],
                    data[pos + 15],
                ]);
                pos += 16;
                (ept, off)
            }
            _ => return Err(FormatError::Isobmff("unsupported sidx version")),
        };
        if pos + 4 > data.len() {
            return Err(FormatError::Isobmff("truncated sidx reference count"));
        }
        let count = usize::from(u16::from_be_bytes([data[pos + 2], data[pos + 3]]));
        pos += 4;
        if pos
            .checked_add(count * 12)
            .is_none_or(|end| end > data.len())
        {
            return Err(FormatError::Isobmff("truncated sidx references"));
        }
        let mut references = Vec::with_capacity(count);
        for _ in 0..count {
            let w0 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
            let subsegment_duration =
                u32::from_be_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
            let w2 =
                u32::from_be_bytes([data[pos + 8], data[pos + 9], data[pos + 10], data[pos + 11]]);
            pos += 12;
            references.push(SidxReference {
                reference_type: (w0 & 0x8000_0000) != 0,
                referenced_size: w0 & 0x7FFF_FFFF,
                subsegment_duration,
                starts_with_sap: (w2 & 0x8000_0000) != 0,
                sap_type: ((w2 >> 28) & 0x07) as u8,
                sap_delta_time: w2 & 0x0FFF_FFFF,
            });
        }
        Ok(Self {
            version,
            reference_id,
            timescale,
            earliest_presentation_time,
            first_offset,
            references,
        })
    }

    /// Serializes this `sidx` box as a complete ISO box (including 8-byte size+type header).
    pub fn to_box_bytes(&self) -> Result<Vec<u8>, FormatError> {
        if self.version > 1 || self.references.len() > usize::from(u16::MAX) {
            return Err(FormatError::Isobmff(
                "invalid sidx version or reference count",
            ));
        }
        let mut payload = Vec::with_capacity(32 + self.references.len() * 12);
        payload.extend_from_slice(&[self.version, 0, 0, 0]);
        payload.extend_from_slice(&self.reference_id.to_be_bytes());
        payload.extend_from_slice(&self.timescale.to_be_bytes());
        if self.version == 0 {
            let ept = u32::try_from(self.earliest_presentation_time)
                .map_err(|_| FormatError::Isobmff("sidx v0 earliest_presentation_time overflow"))?;
            let off = u32::try_from(self.first_offset)
                .map_err(|_| FormatError::Isobmff("sidx v0 first_offset overflow"))?;
            payload.extend_from_slice(&ept.to_be_bytes());
            payload.extend_from_slice(&off.to_be_bytes());
        } else {
            payload.extend_from_slice(&self.earliest_presentation_time.to_be_bytes());
            payload.extend_from_slice(&self.first_offset.to_be_bytes());
        }
        payload.extend_from_slice(&0u16.to_be_bytes()); // reserved
        payload.extend_from_slice(&(self.references.len() as u16).to_be_bytes());
        for r in &self.references {
            let w0 = (u32::from(r.reference_type) << 31) | (r.referenced_size & 0x7FFF_FFFF);
            let w2 = (u32::from(r.starts_with_sap) << 31)
                | ((u32::from(r.sap_type) & 0x07) << 28)
                | (r.sap_delta_time & 0x0FFF_FFFF);
            payload.extend_from_slice(&w0.to_be_bytes());
            payload.extend_from_slice(&r.subsegment_duration.to_be_bytes());
            payload.extend_from_slice(&w2.to_be_bytes());
        }
        let total = u32::try_from(8 + payload.len())
            .map_err(|_| FormatError::IsobmffLimit("sidx box size"))?;
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&total.to_be_bytes());
        out.extend_from_slice(b"sidx");
        out.extend_from_slice(&payload);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dops_dfla_av2c_sidx_roundtrip() {
        let dops = DopsConfig {
            version: 0,
            output_channel_count: 2,
            pre_skip: 312,
            input_sample_rate: 48_000,
            output_gain: 0,
            channel_mapping_family: 0,
            stream_count: None,
            coupled_count: None,
            channel_mapping: Vec::new(),
        };
        assert_eq!(DopsConfig::parse(&dops.to_bytes().unwrap()).unwrap(), dops);

        let dfla = DflaConfig {
            version: 0,
            flags: 0,
            blocks: vec![DflaMetadataBlock {
                block_type: 0,
                data: vec![0x10; 34],
            }],
        };
        let dfla_parsed = DflaConfig::parse(&dfla.to_bytes().unwrap()).unwrap();
        assert_eq!(dfla_parsed, dfla);
        assert_eq!(dfla_parsed.streaminfo().unwrap().len(), 34);

        let av2 = Av2Config {
            version: 1,
            seq_profile: 0,
            seq_level_idx_0: 8,
            seq_tier_0: false,
            high_bitdepth: true,
            twelve_bit: false,
            monochrome: false,
            chroma_subsampling_x: true,
            chroma_subsampling_y: true,
            chroma_sample_position: 0,
            initial_presentation_delay_minus_one: Some(3),
            config_obus: vec![0x0A, 0x01, 0x02],
        };
        assert_eq!(Av2Config::parse(&av2.to_bytes().unwrap()).unwrap(), av2);

        let sidx = SidxBox {
            version: 1,
            reference_id: 1,
            timescale: 48_000,
            earliest_presentation_time: 0,
            first_offset: 0,
            references: vec![SidxReference {
                reference_type: false,
                referenced_size: 4096,
                subsegment_duration: 48_000,
                starts_with_sap: true,
                sap_type: 1,
                sap_delta_time: 0,
            }],
        };
        let raw = sidx.to_box_bytes().unwrap();
        assert_eq!(&raw[4..8], b"sidx");
        assert_eq!(SidxBox::parse_full_box(&raw[8..]).unwrap(), sidx);
    }
}
