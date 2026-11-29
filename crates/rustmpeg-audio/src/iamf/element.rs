// SPDX-License-Identifier: Apache-2.0
//! Single-layer channel-based audio elements (IAMF v2.0 §§3.6–3.6.2).
//!
//! The supported subset uses the ten base layouts, without demixing or
//! reconstruction/output gain. Scene, object and scalable elements require
//! separate processing. Substream order is preserved; no speaker rendering
//! or mixing is performed.

use super::obu::{Obu, ObuError, ObuType, read_leb128};

/// Base loudspeaker layout in IAMF v2.0 section 3.6.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelLayout {
    /// One centre channel.
    Mono,
    /// Front left and right.
    Stereo,
    /// 5.1 surround.
    Surround51,
    /// 5.1 surround with two height channels.
    Surround512,
    /// 5.1 surround with four height channels.
    Surround514,
    /// 7.1 surround.
    Surround71,
    /// 7.1 surround with two height channels.
    Surround712,
    /// 7.1 surround with four height channels.
    Surround714,
    /// 3.1 surround with two height channels.
    Surround312,
    /// Two binaural channels.
    Binaural,
}

impl ChannelLayout {
    fn parse(value: u8) -> Result<Self, ObuError> {
        Ok(match value {
            0 => Self::Mono,
            1 => Self::Stereo,
            2 => Self::Surround51,
            3 => Self::Surround512,
            4 => Self::Surround514,
            5 => Self::Surround71,
            6 => Self::Surround712,
            7 => Self::Surround714,
            8 => Self::Surround312,
            9 => Self::Binaural,
            _ => {
                return Err(ObuError::UnsupportedElement(
                    "expanded or reserved channel layout",
                ));
            }
        })
    }

    /// Number of coupled stereo and uncoupled mono substreams, respectively.
    #[must_use]
    pub const fn substream_counts(self) -> (u8, u8) {
        match self {
            Self::Mono => (0, 1),
            Self::Stereo | Self::Binaural => (1, 0),
            Self::Surround51 | Self::Surround312 => (2, 2),
            Self::Surround512 | Self::Surround71 => (3, 2),
            Self::Surround514 | Self::Surround712 => (4, 2),
            Self::Surround714 => (5, 2),
        }
    }
}

/// A substream reference and its coded channel count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Substream {
    /// Substream identifier from the element descriptor.
    pub id: u32,
    /// One channel for mono or two for coupled stereo.
    pub channels: u8,
}

/// A validated single-layer element with its declared codec reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioElement {
    /// Audio element identifier.
    pub id: u32,
    /// Referenced codec configuration identifier.
    pub codec_config_id: u32,
    /// Declared base loudspeaker layout.
    pub layout: ChannelLayout,
    substreams: Vec<Substream>,
}

fn leb(data: &mut &[u8]) -> Result<u32, ObuError> {
    let (value, rest) = read_leb128(data)?;
    *data = rest;
    Ok(value)
}

fn byte(data: &mut &[u8]) -> Result<u8, ObuError> {
    let (&value, rest) = data
        .split_first()
        .ok_or(ObuError::Truncated("audio element"))?;
    *data = rest;
    Ok(value)
}

impl AudioElement {
    /// Parses the supported single-layer channel-based subset.
    ///
    /// Future length-delimited parameter definitions can be skipped. Known
    /// demixing/reconstruction parameters and gain flags are unsupported.
    pub fn parse(obu: Obu<'_>) -> Result<Self, ObuError> {
        if obu.obu_type() != ObuType::AudioElement {
            return Err(ObuError::Malformed("expected audio element"));
        }
        let mut data = obu.payload();
        let id = leb(&mut data)?;
        let kind = byte(&mut data)?;
        if kind >> 5 != 0 {
            return Err(ObuError::UnsupportedElement("non-channel-based element"));
        }
        let codec_config_id = leb(&mut data)?;
        let count = leb(&mut data)?;
        if count == 0 {
            return Err(ObuError::Malformed("zero audio substreams"));
        }
        // At most seven substreams for any supported base layout.
        if count > 7 {
            return Err(ObuError::UnsupportedElement("more than seven substreams"));
        }
        let mut ids = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let stream_id = leb(&mut data)?;
            if ids.contains(&stream_id) {
                return Err(ObuError::Malformed("duplicate audio substream identifier"));
            }
            ids.push(stream_id);
        }
        let parameters = leb(&mut data)?;
        // Each parameter uses at least one byte. Reject a declared count
        // exceeding the remaining payload before entering the loop.
        if parameters as usize > data.len() {
            return Err(ObuError::Truncated("audio element parameters"));
        }
        for _ in 0..parameters {
            if leb(&mut data)? <= 9 {
                return Err(ObuError::UnsupportedElement(
                    "known audio element parameter",
                ));
            }
            let size = leb(&mut data)? as usize;
            data = data
                .get(size..)
                .ok_or(ObuError::Truncated("unknown parameter definition"))?;
        }
        let layers = byte(&mut data)? >> 5;
        if layers == 0 || layers > 6 {
            return Err(ObuError::Malformed("invalid channel layer count"));
        }
        if layers != 1 {
            return Err(ObuError::UnsupportedElement("scalable channel layers"));
        }
        let flags = byte(&mut data)?;
        let layout = ChannelLayout::parse(flags >> 4)?;
        if flags & 0x0c != 0 {
            return Err(ObuError::UnsupportedElement("channel layer gain"));
        }
        let layer_count = byte(&mut data)?;
        let coupled = byte(&mut data)?;
        let (expected_coupled, expected_mono) = layout.substream_counts();
        if u32::from(layer_count) != count
            || coupled != expected_coupled
            || layer_count != expected_coupled + expected_mono
        {
            return Err(ObuError::Malformed("substream counts do not match layout"));
        }
        let substreams = ids
            .into_iter()
            .enumerate()
            .map(|(i, id)| Substream {
                id,
                channels: if i < usize::from(coupled) { 2 } else { 1 },
            })
            .collect();
        Ok(Self {
            id,
            codec_config_id,
            layout,
            substreams,
        })
    }

    /// Coded substreams in declared order, coupled first.
    #[must_use]
    pub fn substreams(&self) -> &[Substream] {
        &self.substreams
    }
}
