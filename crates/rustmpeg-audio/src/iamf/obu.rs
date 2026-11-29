// SPDX-License-Identifier: Apache-2.0
//! Bounded IAMF v2.0 OBU framing and lossless substream dispatch.
//!
//! IAMF v2.0.0 §§3.2, 3.4, 3.5, 3.10, 3.13.4, 8.1.1.
//! This module parses individual OBUs without copying their bytes. It does
//! not resolve Audio Elements, validate sequence-wide descriptor relationships
//! or trim ordering, or render mix presentations.

use super::IamfLpcmConfig;
use crate::{FlacError, PcmError, PcmFrame, StreamInfo};
use thiserror::Error;

/// Maximum complete OBU size accepted by this parser, including its header.
/// This matches the 2 MiB limit for the new IAMF v2 profiles (§4).
pub const MAX_OBU_BYTES: usize = 1 << 21;

/// Local OBU framing or codec decoding failure.
#[derive(Debug, Error)]
pub enum ObuError {
    /// A required field or declared payload exceeds the available bytes.
    #[error("truncated IAMF OBU: {0}")]
    Truncated(&'static str),
    /// An invalid field or field combination.
    #[error("malformed IAMF OBU: {0}")]
    Malformed(&'static str),
    /// The complete OBU exceeds the parser's bound.
    #[error("IAMF OBU exceeds 2 MiB")]
    LimitExceeded,
    /// This codec configuration is unsupported by the requested decoder.
    #[error("unsupported IAMF codec identifier {0:?}")]
    UnsupportedCodec([u8; 4]),
    /// Audio element uses a feature outside the supported subset.
    #[error("unsupported IAMF audio element: {0}")]
    UnsupportedElement(&'static str),
    /// Invalid LPCM configuration or samples.
    #[error(transparent)]
    Pcm(#[from] PcmError),
    /// Invalid FLAC metadata or frame data.
    #[error(transparent)]
    Flac(#[from] FlacError),
    /// Invalid Opus packet or decoder state.
    #[error(transparent)]
    Opus(#[from] crate::OpusError),
}

/// Parses one unsigned IAMF LEB128 value, returning the remaining bytes.
///
/// Legal nonminimal encodings are accepted. The value is limited to 32
/// bits and the representation to eight bytes (§8.1.1).
pub fn read_leb128(input: &[u8]) -> Result<(u32, &[u8]), ObuError> {
    let mut value = 0u64;
    for (i, &byte) in input.iter().take(8).enumerate() {
        value |= u64::from(byte & 0x7f) << (i * 7);
        if value > u64::from(u32::MAX) {
            return Err(ObuError::Malformed("LEB128 value exceeds 32 bits"));
        }
        if byte & 0x80 == 0 {
            return Ok((value as u32, &input[i + 1..]));
        }
    }
    if input.len() < 8 {
        Err(ObuError::Truncated("LEB128"))
    } else {
        Err(ObuError::Malformed("LEB128 exceeds eight bytes"))
    }
}

/// Known meanings of the 5-bit OBU type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObuType {
    /// Codec configuration descriptor (0).
    CodecConfig,
    /// Audio element descriptor (1).
    AudioElement,
    /// Mix presentation descriptor (2).
    MixPresentation,
    /// Parameter block (3).
    ParameterBlock,
    /// Temporal delimiter (4).
    TemporalDelimiter,
    /// Audio frame carrying an explicit substream identifier (5).
    AudioFrame,
    /// Audio frame whose substream identifier is implicit (6–23).
    AudioFrameId(u8),
    /// Metadata (24).
    Metadata,
    /// Unrecognized reserved OBU type (25–30).
    Reserved(u8),
    /// IA sequence header (31).
    SequenceHeader,
}

impl ObuType {
    fn from_header(value: u8) -> Self {
        match value {
            0 => Self::CodecConfig,
            1 => Self::AudioElement,
            2 => Self::MixPresentation,
            3 => Self::ParameterBlock,
            4 => Self::TemporalDelimiter,
            5 => Self::AudioFrame,
            6..=23 => Self::AudioFrameId(value - 6),
            24 => Self::Metadata,
            31 => Self::SequenceHeader,
            _ => Self::Reserved(value),
        }
    }
}

/// Number of samples per channel to discard at each end of an audio frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Trim {
    /// Samples discarded from the end.
    pub end: u32,
    /// Samples discarded from the start.
    pub start: u32,
}

/// Meaning of the type-dependent OBU header flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeFlag {
    /// Reserved bit, necessarily zero.
    Reserved,
    /// Mix presentation optional fields flag.
    OptionalFields(bool),
    /// Temporal delimiter non-key-frame indicator.
    NotKeyFrame(bool),
    /// Audio frame trimming information, absent if the flag is clear.
    Trimming(Option<Trim>),
}

/// One framed OBU borrowing its extension and payload from the input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Obu<'a> {
    obu_type: ObuType,
    redundant: bool,
    type_flag: TypeFlag,
    extension: Option<&'a [u8]>,
    payload: &'a [u8],
}

fn take<'a>(data: &mut &'a [u8], count: usize, name: &'static str) -> Result<&'a [u8], ObuError> {
    let (head, rest) = data
        .split_at_checked(count)
        .ok_or(ObuError::Truncated(name))?;
    *data = rest;
    Ok(head)
}

fn leb(data: &mut &[u8]) -> Result<u32, ObuError> {
    let (value, rest) = read_leb128(data)?;
    *data = rest;
    Ok(value)
}

impl<'a> Obu<'a> {
    /// Parses exactly the first OBU and returns the unconsumed stream suffix.
    /// Optional trimming and extension fields are bounded by this OBU's
    /// declared size, not by the surrounding stream.
    pub fn parse(input: &'a [u8]) -> Result<(Self, &'a [u8]), ObuError> {
        let (&header, after_header) = input.split_first().ok_or(ObuError::Truncated("header"))?;
        let obu_type = ObuType::from_header(header >> 3);
        let redundant = header & 4 != 0;
        let flag = header & 2 != 0;
        if redundant
            && matches!(
                obu_type,
                ObuType::TemporalDelimiter | ObuType::AudioFrame | ObuType::AudioFrameId(_)
            )
        {
            return Err(ObuError::Malformed(
                "redundant temporal delimiter or audio frame",
            ));
        }
        let (size, rest) = read_leb128(after_header)?;
        let size = usize::try_from(size).map_err(|_| ObuError::LimitExceeded)?;
        let prefix = input.len() - rest.len();
        if size > MAX_OBU_BYTES - prefix {
            return Err(ObuError::LimitExceeded);
        }
        let (mut body, remainder) = rest
            .split_at_checked(size)
            .ok_or(ObuError::Truncated("declared OBU size"))?;
        let type_flag = match obu_type {
            ObuType::MixPresentation => TypeFlag::OptionalFields(flag),
            ObuType::TemporalDelimiter => TypeFlag::NotKeyFrame(flag),
            ObuType::AudioFrame | ObuType::AudioFrameId(_) => TypeFlag::Trimming(if flag {
                Some(Trim {
                    end: leb(&mut body)?,
                    start: leb(&mut body)?,
                })
            } else {
                None
            }),
            _ => {
                if flag {
                    return Err(ObuError::Malformed("nonzero reserved header bit"));
                }
                TypeFlag::Reserved
            }
        };
        let extension = if header & 1 != 0 {
            let size = usize::try_from(leb(&mut body)?).map_err(|_| ObuError::LimitExceeded)?;
            Some(take(&mut body, size, "extension header")?)
        } else {
            None
        };
        Ok((
            Self {
                obu_type,
                redundant,
                type_flag,
                extension,
                payload: body,
            },
            remainder,
        ))
    }

    /// OBU type.
    #[must_use]
    pub const fn obu_type(self) -> ObuType {
        self.obu_type
    }

    /// Whether the redundant copy bit is set.
    #[must_use]
    pub const fn redundant(self) -> bool {
        self.redundant
    }

    /// Type-dependent header flag and optional trim values.
    #[must_use]
    pub const fn type_flag(self) -> TypeFlag {
        self.type_flag
    }

    /// Opaque borrowed extension bytes, if the extension flag is present.
    #[must_use]
    pub const fn extension(self) -> Option<&'a [u8]> {
        self.extension
    }

    /// Borrowed OBU payload, excluding all optional header fields.
    #[must_use]
    pub const fn payload(self) -> &'a [u8] {
        self.payload
    }

    /// Parses the sequence-header signature and raw profile identifiers.
    /// Profile support and sequence-level conformance are caller decisions.
    pub fn sequence_header(self) -> Result<SequenceHeader, ObuError> {
        if self.obu_type != ObuType::SequenceHeader {
            return Err(ObuError::Malformed("expected sequence header"));
        }
        let mut data = self.payload;
        let signature = take(&mut data, 4, "sequence signature")?;
        if signature != b"iamf" {
            return Err(ObuError::Malformed("invalid IAMF signature"));
        }
        let profiles = take(&mut data, 2, "sequence profiles")?;
        Ok(SequenceHeader {
            primary_profile: profiles[0],
            additional_profile: profiles[1],
        })
    }

    /// Parses an LPCM codec configuration descriptor. Other codecs return a
    /// typed unsupported-codec error, so a caller can skip that descriptor.
    /// Trailing unrecognized descriptor bytes are ignored (§3.2).
    pub fn lpcm_config(self) -> Result<LpcmCodecConfig, ObuError> {
        let raw = self.codec_config_fields()?;
        if raw.codec_id != *b"ipcm" {
            return Err(ObuError::UnsupportedCodec(raw.codec_id));
        }
        if raw.roll != 0 {
            return Err(ObuError::Malformed("LPCM audio roll distance must be zero"));
        }
        let mut data = raw.data;
        let config = IamfLpcmConfig::parse(take(&mut data, 6, "LPCM decoder configuration")?)?;
        Ok(LpcmCodecConfig {
            id: raw.id,
            samples_per_frame: raw.samples_per_frame,
            config,
        })
    }

    /// Parses a FLAC codec configuration descriptor (IAMF v2.0 §3.13.3).
    /// Metadata must form a complete FLAC metadata chain without a stream marker.
    pub fn flac_config(self) -> Result<FlacCodecConfig, ObuError> {
        let raw = self.codec_config_fields()?;
        if raw.codec_id != *b"fLaC" {
            return Err(ObuError::UnsupportedCodec(raw.codec_id));
        }
        if raw.roll != 0 {
            return Err(ObuError::Malformed("FLAC audio roll distance must be zero"));
        }
        let info = crate::flac::parse_iamf_metadata(raw.data)?;
        if u32::from(info.min_block_size) != raw.samples_per_frame
            || u32::from(info.max_block_size) != raw.samples_per_frame
            || info.channels != 2
            || !matches!(info.bits_per_sample, 16 | 24 | 32)
            || !matches!(
                info.sample_rate,
                8000 | 16000
                    | 22050
                    | 24000
                    | 32000
                    | 44100
                    | 48000
                    | 88200
                    | 96000
                    | 176400
                    | 192000
            )
        {
            return Err(ObuError::Malformed("invalid IAMF FLAC STREAMINFO"));
        }
        Ok(FlacCodecConfig {
            id: raw.id,
            samples_per_frame: raw.samples_per_frame,
            info,
        })
    }

    /// Parses an Opus codec configuration descriptor (IAMF v2.0 §3.13.2).
    pub fn opus_config(self) -> Result<OpusCodecConfig, ObuError> {
        let raw = self.codec_config_fields()?;
        if raw.codec_id != *b"Opus" {
            return Err(ObuError::UnsupportedCodec(raw.codec_id));
        }
        let mut data = raw.data;
        let header = take(&mut data, 11, "Opus decoder configuration")?;
        let version = header[0];
        let output_channel_count = header[1];
        let pre_skip = u16::from_be_bytes([header[2], header[3]]);
        let input_sample_rate = u32::from_be_bytes([header[4], header[5], header[6], header[7]]);
        let output_gain = i16::from_be_bytes([header[8], header[9]]);
        let channel_mapping_family = header[10];
        if version != 1
            || output_channel_count != 2
            || output_gain != 0
            || channel_mapping_family != 0
        {
            return Err(ObuError::Malformed(
                "invalid IAMF Opus decoder configuration",
            ));
        }
        Ok(OpusCodecConfig {
            id: raw.id,
            samples_per_frame: raw.samples_per_frame,
            audio_roll_distance: raw.roll,
            pre_skip,
            input_sample_rate,
        })
    }

    /// Parses any supported IAMF codec configuration (`ipcm`, `fLaC`, `Opus`).
    pub fn codec_config(self) -> Result<CodecConfig, ObuError> {
        match self.codec_config_fields()?.codec_id {
            id if id == *b"ipcm" => self.lpcm_config().map(CodecConfig::Lpcm),
            id if id == *b"fLaC" => self.flac_config().map(CodecConfig::Flac),
            id if id == *b"Opus" => self.opus_config().map(CodecConfig::Opus),
            id => Err(ObuError::UnsupportedCodec(id)),
        }
    }

    /// Parses a supported lossless codec configuration.
    pub fn lossless_config(self) -> Result<LosslessCodecConfig, ObuError> {
        match self.codec_config_fields()?.codec_id {
            id if id == *b"ipcm" => self.lpcm_config().map(LosslessCodecConfig::Lpcm),
            id if id == *b"fLaC" => self.flac_config().map(LosslessCodecConfig::Flac),
            id => Err(ObuError::UnsupportedCodec(id)),
        }
    }

    fn codec_config_fields(self) -> Result<CodecConfigFields<'a>, ObuError> {
        if self.obu_type != ObuType::CodecConfig {
            return Err(ObuError::Malformed("expected codec configuration"));
        }
        let mut data = self.payload;
        let id = leb(&mut data)?;
        let codec_id = take(&mut data, 4, "codec identifier")?
            .try_into()
            .map_err(|_| ObuError::Truncated("codec identifier"))?;
        let samples_per_frame = leb(&mut data)?;
        if samples_per_frame == 0 {
            return Err(ObuError::Malformed("zero samples per frame"));
        }
        let roll = take(&mut data, 2, "audio roll distance")?;
        let roll = i16::from_be_bytes([roll[0], roll[1]]);
        if roll > 0 {
            return Err(ObuError::Malformed("positive audio roll distance"));
        }
        Ok(CodecConfigFields {
            id,
            codec_id,
            samples_per_frame,
            roll,
            data,
        })
    }

    /// Parses an audio frame, including the implicit or explicit substream ID.
    pub fn audio_frame(self) -> Result<AudioFrame<'a>, ObuError> {
        let mut payload = self.payload;
        let substream_id = match self.obu_type {
            ObuType::AudioFrameId(id) => u32::from(id),
            ObuType::AudioFrame => {
                let id = leb(&mut payload)?;
                if id <= 17 {
                    return Err(ObuError::Malformed(
                        "explicit audio substream ID must exceed 17",
                    ));
                }
                id
            }
            _ => return Err(ObuError::Malformed("expected audio frame")),
        };
        let TypeFlag::Trimming(trim) = self.type_flag else {
            return Err(ObuError::Malformed("invalid audio frame header"));
        };
        Ok(AudioFrame {
            substream_id,
            trim: trim.unwrap_or_default(),
            payload,
        })
    }
}

/// IAMF sequence header. Identifiers are preserved even for unknown profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequenceHeader {
    /// Primary profile identifier.
    pub primary_profile: u8,
    /// Additional profile identifier.
    pub additional_profile: u8,
}

struct CodecConfigFields<'a> {
    id: u32,
    codec_id: [u8; 4],
    samples_per_frame: u32,
    roll: i16,
    data: &'a [u8],
}

/// Validated IAMF FLAC codec descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlacCodecConfig {
    id: u32,
    samples_per_frame: u32,
    info: StreamInfo,
}

impl FlacCodecConfig {
    /// Codec configuration identifier.
    #[must_use]
    pub const fn id(&self) -> u32 {
        self.id
    }
    /// Coded samples per channel before trimming.
    #[must_use]
    pub const fn samples_per_frame(&self) -> u32 {
        self.samples_per_frame
    }
    /// Validated metadata. The actual channel count comes from the element.
    #[must_use]
    pub const fn stream_info(&self) -> &StreamInfo {
        &self.info
    }
}

/// Validated IAMF Opus codec descriptor (§3.13.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpusCodecConfig {
    id: u32,
    samples_per_frame: u32,
    audio_roll_distance: i16,
    pre_skip: u16,
    input_sample_rate: u32,
}

impl OpusCodecConfig {
    /// Codec configuration identifier.
    #[must_use]
    pub const fn id(self) -> u32 {
        self.id
    }
    /// Coded samples per channel at 48 kHz before trimming.
    #[must_use]
    pub const fn samples_per_frame(self) -> u32 {
        self.samples_per_frame
    }
    /// Negative audio roll distance in frames.
    #[must_use]
    pub const fn audio_roll_distance(self) -> i16 {
        self.audio_roll_distance
    }
    /// Opus pre-skip samples at 48 kHz.
    #[must_use]
    pub const fn pre_skip(self) -> u16 {
        self.pre_skip
    }
    /// Original input sample rate reported in the descriptor.
    #[must_use]
    pub const fn input_sample_rate(self) -> u32 {
        self.input_sample_rate
    }
}

/// Supported IAMF codec configuration (`ipcm`, `fLaC`, `Opus`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecConfig {
    /// Uncompressed PCM.
    Lpcm(LpcmCodecConfig),
    /// Independently framed FLAC.
    Flac(FlacCodecConfig),
    /// Opus elementary substreams (48 kHz).
    Opus(OpusCodecConfig),
}

impl CodecConfig {
    /// Codec configuration identifier.
    #[must_use]
    pub const fn id(&self) -> u32 {
        match self {
            Self::Lpcm(c) => c.id(),
            Self::Flac(c) => c.id(),
            Self::Opus(c) => c.id(),
        }
    }
    /// Coded samples per channel before trimming.
    #[must_use]
    pub const fn samples_per_frame(&self) -> u32 {
        match self {
            Self::Lpcm(c) => c.samples_per_frame(),
            Self::Flac(c) => c.samples_per_frame(),
            Self::Opus(c) => c.samples_per_frame(),
        }
    }
    /// Output sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        match self {
            Self::Lpcm(c) => c.config().sample_rate(),
            Self::Flac(c) => c.stream_info().sample_rate,
            Self::Opus(_) => 48_000,
        }
    }
}

/// Supported lossless IAMF codec configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LosslessCodecConfig {
    /// Uncompressed PCM.
    Lpcm(LpcmCodecConfig),
    /// Independently framed FLAC.
    Flac(FlacCodecConfig),
}

impl LosslessCodecConfig {
    /// Codec configuration identifier.
    #[must_use]
    pub const fn id(&self) -> u32 {
        match self {
            Self::Lpcm(c) => c.id(),
            Self::Flac(c) => c.id(),
        }
    }
    /// Coded samples per channel before trimming.
    #[must_use]
    pub const fn samples_per_frame(&self) -> u32 {
        match self {
            Self::Lpcm(c) => c.samples_per_frame(),
            Self::Flac(c) => c.samples_per_frame(),
        }
    }
}

/// Validated LPCM codec descriptor (§3.5 and §3.13.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LpcmCodecConfig {
    id: u32,
    samples_per_frame: u32,
    config: IamfLpcmConfig,
}

impl LpcmCodecConfig {
    /// Codec configuration identifier.
    #[must_use]
    pub const fn id(self) -> u32 {
        self.id
    }

    /// Coded samples per channel before trimming.
    #[must_use]
    pub const fn samples_per_frame(self) -> u32 {
        self.samples_per_frame
    }

    /// LPCM sample format and sample rate.
    #[must_use]
    pub const fn config(self) -> IamfLpcmConfig {
        self.config
    }
}

/// A borrowed audio frame and its header-derived metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFrame<'a> {
    /// Audio substream identifier.
    pub substream_id: u32,
    /// Number of samples discarded at each end.
    pub trim: Trim,
    /// Coded frame bytes after the optional explicit substream identifier.
    pub payload: &'a [u8],
}

impl AudioFrame<'_> {
    /// Decodes one LPCM frame and discards the requested samples on every
    /// channel. The caller resolves the matching codec descriptor and mono
    /// or stereo channel count from the enclosing Audio Element.
    ///
    /// Sample and frame numbers are local to this frame: no sequence
    /// timestamps are inferred. Fully trimmed frames have empty planes.
    pub fn decode_lpcm(
        self,
        descriptor: LpcmCodecConfig,
        channels: u8,
    ) -> Result<PcmFrame, ObuError> {
        let samples = descriptor.samples_per_frame;
        self.validate_trim(samples)?;
        let frame = descriptor
            .config
            .decode_frame(self.payload, channels, samples)?;
        Ok(self.trim_frame(frame, samples))
    }

    /// Decodes one complete independent FLAC frame using the IAMF descriptor.
    /// Header and frame CRCs, exact payload consumption, channel assignment,
    /// sample rate, bit depth and block size are checked before trimming.
    pub fn decode_flac(
        self,
        descriptor: &FlacCodecConfig,
        channels: u8,
    ) -> Result<PcmFrame, ObuError> {
        let samples = descriptor.samples_per_frame;
        self.validate_trim(samples)?;
        let frame =
            crate::flac::decode_iamf_frame(self.payload, &descriptor.info, channels, samples)?;
        Ok(self.trim_frame(frame, samples))
    }

    /// Decodes a supported lossless payload and applies the OBU trimming.
    pub fn decode_lossless(
        self,
        descriptor: &LosslessCodecConfig,
        channels: u8,
    ) -> Result<PcmFrame, ObuError> {
        match descriptor {
            LosslessCodecConfig::Lpcm(c) => self.decode_lpcm(*c, channels),
            LosslessCodecConfig::Flac(c) => self.decode_flac(c, channels),
        }
    }

    fn validate_trim(self, samples: u32) -> Result<(), ObuError> {
        if self
            .trim
            .start
            .checked_add(self.trim.end)
            .is_none_or(|sum| sum > samples)
        {
            return Err(ObuError::Malformed("audio trim exceeds samples per frame"));
        }
        Ok(())
    }

    fn trim_frame(self, mut frame: PcmFrame, samples: u32) -> PcmFrame {
        let start = self.trim.start as usize;
        let end = (samples - self.trim.end) as usize;
        for plane in &mut frame.planes {
            plane.copy_within(start..end, 0);
            plane.truncate(end - start);
        }
        frame.sample_number = u64::from(self.trim.start);
        frame
    }
}
