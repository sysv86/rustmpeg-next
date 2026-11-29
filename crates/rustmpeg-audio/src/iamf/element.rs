// SPDX-License-Identifier: Apache-2.0
//! Channel-based (single-layer and scalable) and scene-based (Ambisonics)
//! audio elements (IAMF v2.0 §§3.6–3.6.2).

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

    /// Total number of channels in this loudspeaker layout.
    #[must_use]
    pub const fn channel_count(self) -> usize {
        let (coupled, mono) = self.substream_counts();
        (coupled as usize) * 2 + (mono as usize)
    }
}

/// Ambisonics configuration (IAMF v2.0 §3.6.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AmbisonicsConfig {
    /// Channel-based Ambisonics (`ambisonics_mode == 0`): ACN channel mapping.
    Mono {
        /// Number of Ambisonics output channels (`(N+1)^2`).
        output_channel_count: u8,
        /// Mapping from ACN index to substream index (`255` = zeroed).
        channel_mapping: Vec<u8>,
    },
    /// Projection-based Ambisonics (`ambisonics_mode == 1`): Q15 demixing matrix.
    Projection {
        /// Number of Ambisonics output channels (`(N+1)^2`).
        output_channel_count: u8,
        /// Number of coupled stereo substreams.
        coupled_substream_count: u8,
        /// Column-major Q15 demixing matrix of length `output_channel_count * (substream_count + coupled_substream_count)`.
        demixing_matrix_q15: Vec<i16>,
    },
}

/// Kind of IAMF Audio Element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioElementConfig {
    /// Channel-based element (1 to 6 scalable layers).
    Channel {
        /// Loudspeaker layout of each layer (highest layer is last).
        layers: Vec<ChannelLayout>,
        /// Optional default demixing mode (`dmixp_mode` in `0..=6`).
        default_dmixp_mode: Option<u8>,
    },
    /// Scene-based Ambisonics (FOA/HOA) element.
    Scene(AmbisonicsConfig),
}

/// A substream reference and its coded channel count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Substream {
    /// Substream identifier from the element descriptor.
    pub id: u32,
    /// One channel for mono or two for coupled stereo.
    pub channels: u8,
}

/// A validated IAMF Audio Element descriptor (channel-based or Ambisonics).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioElement {
    /// Audio element identifier.
    pub id: u32,
    /// Referenced codec configuration identifier.
    pub codec_config_id: u32,
    /// Declared base loudspeaker layout (highest layer for channel elements,
    /// `Stereo` placeholder for Ambisonics elements).
    pub layout: ChannelLayout,
    /// Detailed element configuration (channel layers or Ambisonics).
    pub config: AudioElementConfig,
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

fn read_i16_be(data: &mut &[u8]) -> Result<i16, ObuError> {
    let (h, rest) = data
        .split_at_checked(2)
        .ok_or(ObuError::Truncated("audio element i16"))?;
    *data = rest;
    Ok(i16::from_be_bytes([h[0], h[1]]))
}

fn skip_param_def_common(data: &mut &[u8]) -> Result<(), ObuError> {
    let _param_id = leb(data)?;
    let _param_rate = leb(data)?;
    let mode = byte(data)?;
    if (mode >> 7) == 0 {
        let _dur = leb(data)?;
        let const_dur = leb(data)?;
        if const_dur == 0 {
            let n = leb(data)?;
            for _ in 0..n.min(64) {
                let _ = leb(data)?;
            }
        }
    }
    Ok(())
}

impl AudioElement {
    /// Parses a single-layer channel-based audio element (legacy strict lossless subset).
    pub fn parse(obu: Obu<'_>) -> Result<Self, ObuError> {
        let elem = Self::parse_full(obu)?;
        match &elem.config {
            AudioElementConfig::Channel {
                layers,
                default_dmixp_mode: None,
            } if layers.len() == 1 => Ok(elem),
            AudioElementConfig::Channel { .. } => Err(ObuError::UnsupportedElement(
                "scalable or parameterized channel element",
            )),
            AudioElementConfig::Scene(_) => {
                Err(ObuError::UnsupportedElement("non-channel-based element"))
            }
        }
    }

    /// Parses any supported IAMF v2.0 Audio Element: single-layer or scalable
    /// channel-based elements, and channel-based or projection-based Ambisonics.
    pub fn parse_full(obu: Obu<'_>) -> Result<Self, ObuError> {
        if obu.obu_type() != ObuType::AudioElement {
            return Err(ObuError::Malformed("expected audio element"));
        }
        let mut data = obu.payload();
        let id = leb(&mut data)?;
        let kind = byte(&mut data)? >> 5;
        if kind > 1 {
            return Err(ObuError::UnsupportedElement("reserved audio element type"));
        }
        let codec_config_id = leb(&mut data)?;
        let count = leb(&mut data)?;
        if count == 0 {
            return Err(ObuError::Malformed("zero audio substreams"));
        }
        if count > 28 {
            return Err(ObuError::UnsupportedElement("more than 28 substreams"));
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
        if parameters as usize > data.len() {
            return Err(ObuError::Truncated("audio element parameters"));
        }
        let mut default_dmixp_mode = None;
        for _ in 0..parameters {
            let param_type = leb(&mut data)?;
            match param_type {
                1 => {
                    // DemixingInfoParamDefinition (§3.6.1)
                    skip_param_def_common(&mut data)?;
                    let dmixp_byte = byte(&mut data)?;
                    default_dmixp_mode = Some(dmixp_byte >> 5);
                    let _w_byte = byte(&mut data)?;
                }
                2 => {
                    // ReconGainParamDefinition (§3.6.1)
                    skip_param_def_common(&mut data)?;
                }
                0 => {
                    // MixGain (not valid on audio element)
                    return Err(ObuError::Malformed("mix gain parameter on audio element"));
                }
                3..=9 => {
                    return Err(ObuError::UnsupportedElement(
                        "reserved known audio element parameter",
                    ));
                }
                _ => {
                    let size = leb(&mut data)? as usize;
                    data = data
                        .get(size..)
                        .ok_or(ObuError::Truncated("unknown parameter definition"))?;
                }
            }
        }

        if kind == 0 {
            // ScalableChannelLayoutConfig (§3.6.1)
            let layers_count = usize::from(byte(&mut data)? >> 5);
            if layers_count == 0 || layers_count > 6 {
                return Err(ObuError::Malformed("invalid channel layer count"));
            }
            let mut layers = Vec::with_capacity(layers_count);
            let mut total_substreams = 0usize;
            let mut substreams = Vec::with_capacity(ids.len());
            for _ in 0..layers_count {
                let flags = byte(&mut data)?;
                let layout = ChannelLayout::parse(flags >> 4)?;
                let output_gain_present = (flags & 0x08) != 0;
                let layer_count = usize::from(byte(&mut data)?);
                let coupled = usize::from(byte(&mut data)?);
                if coupled > layer_count {
                    return Err(ObuError::Malformed(
                        "coupled count exceeds layer substreams",
                    ));
                }
                if output_gain_present {
                    let _gain_flags = byte(&mut data)?;
                    let _gain = read_i16_be(&mut data)?;
                }
                if total_substreams + layer_count > ids.len() {
                    return Err(ObuError::Malformed("layer substreams exceed element total"));
                }
                for i in 0..layer_count {
                    substreams.push(Substream {
                        id: ids[total_substreams + i],
                        channels: if i < coupled { 2 } else { 1 },
                    });
                }
                total_substreams += layer_count;
                layers.push(layout);
            }
            if total_substreams != ids.len() {
                return Err(ObuError::Malformed("substream counts do not match layers"));
            }
            if layers.len() == 1 {
                let (exp_c, exp_m) = layers[0].substream_counts();
                let got_c = substreams.iter().filter(|s| s.channels == 2).count();
                let got_m = substreams.iter().filter(|s| s.channels == 1).count();
                if got_c != usize::from(exp_c) || got_m != usize::from(exp_m) {
                    return Err(ObuError::Malformed("substream counts do not match layout"));
                }
            }
            let layout = *layers.last().expect("nonempty layers");
            Ok(Self {
                id,
                codec_config_id,
                layout,
                config: AudioElementConfig::Channel {
                    layers,
                    default_dmixp_mode,
                },
                substreams,
            })
        } else {
            // AmbisonicsConfig (§3.6.2)
            let mode = leb(&mut data)?;
            let output_channel_count = byte(&mut data)?;
            let substream_count = byte(&mut data)?;
            if !matches!(output_channel_count, 1 | 4 | 9 | 16 | 25) {
                return Err(ObuError::Malformed("invalid Ambisonics channel count"));
            }
            if u32::from(substream_count) != count {
                return Err(ObuError::Malformed("Ambisonics substream count mismatch"));
            }
            match mode {
                0 => {
                    let map_len = usize::from(output_channel_count);
                    let (map_slice, rest) = data
                        .split_at_checked(map_len)
                        .ok_or(ObuError::Truncated("Ambisonics channel mapping"))?;
                    data = rest;
                    let _ = data;
                    let substreams = ids
                        .into_iter()
                        .map(|id| Substream { id, channels: 1 })
                        .collect();
                    Ok(Self {
                        id,
                        codec_config_id,
                        layout: ChannelLayout::Stereo,
                        config: AudioElementConfig::Scene(AmbisonicsConfig::Mono {
                            output_channel_count,
                            channel_mapping: map_slice.to_vec(),
                        }),
                        substreams,
                    })
                }
                1 => {
                    let coupled = byte(&mut data)?;
                    if coupled > substream_count {
                        return Err(ObuError::Malformed(
                            "Ambisonics coupled substreams exceed total",
                        ));
                    }
                    let coded_ch = usize::from(substream_count) + usize::from(coupled);
                    let matrix_len = usize::from(output_channel_count) * coded_ch;
                    let mut matrix = Vec::with_capacity(matrix_len);
                    for _ in 0..matrix_len {
                        matrix.push(read_i16_be(&mut data)?);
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
                        layout: ChannelLayout::Stereo,
                        config: AudioElementConfig::Scene(AmbisonicsConfig::Projection {
                            output_channel_count,
                            coupled_substream_count: coupled,
                            demixing_matrix_q15: matrix,
                        }),
                        substreams,
                    })
                }
                _ => Err(ObuError::UnsupportedElement("reserved Ambisonics mode")),
            }
        }
    }

    /// Coded substreams in declared order, coupled first.
    #[must_use]
    pub fn substreams(&self) -> &[Substream] {
        &self.substreams
    }
}
