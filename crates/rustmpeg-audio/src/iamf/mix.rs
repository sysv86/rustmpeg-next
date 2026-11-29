// SPDX-License-Identifier: Apache-2.0
//! IAMF Mix Presentation and Parameter Block OBUs (IAMF v2.0 §§3.7–3.9).

use super::obu::{Obu, ObuError, ObuType, read_leb128};

fn leb(data: &mut &[u8]) -> Result<u32, ObuError> {
    let (v, rest) = read_leb128(data)?;
    *data = rest;
    Ok(v)
}

fn byte(data: &mut &[u8]) -> Result<u8, ObuError> {
    let (&v, rest) = data
        .split_first()
        .ok_or(ObuError::Truncated("mix/parameter OBU"))?;
    *data = rest;
    Ok(v)
}

fn read_i16_be(data: &mut &[u8]) -> Result<i16, ObuError> {
    let (h, rest) = data
        .split_at_checked(2)
        .ok_or(ObuError::Truncated("i16 field"))?;
    *data = rest;
    Ok(i16::from_be_bytes([h[0], h[1]]))
}

fn read_cstring(data: &mut &[u8]) -> Result<String, ObuError> {
    let pos = data
        .iter()
        .take(512)
        .position(|&b| b == 0)
        .ok_or(ObuError::Truncated("null-terminated string"))?;
    let s = String::from_utf8_lossy(&data[..pos]).into_owned();
    *data = &data[pos + 1..];
    Ok(s)
}

/// Standard ITU-R BS.2051 / IAMF loudspeaker layout for a Mix Presentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoundSystem {
    /// Stereo (0+2+0).
    Stereo,
    /// 5.1 surround (0+5+0).
    Surround51,
    /// 5.1.2 (2+5+0).
    Surround512,
    /// 5.1.4 (4+5+0).
    Surround514,
    /// 7.1 surround (0+7+0).
    Surround71,
    /// 7.1.2 (2+7+0).
    Surround712,
    /// 7.1.4 (4+7+0).
    Surround714,
    /// 3.1.2 (2+3+0).
    Surround312,
    /// Mono (0+1+0).
    Mono,
    /// Binaural (2 channels).
    Binaural,
    /// Other/reserved sound system identifier.
    Other(u8),
}

impl SoundSystem {
    /// Parses the 4-bit `sound_system` code from IAMF §3.7.2.
    #[must_use]
    pub const fn from_code(code: u8) -> Self {
        match code {
            0 => Self::Stereo,
            1 => Self::Surround51,
            2 => Self::Surround512,
            3 => Self::Surround514,
            6 => Self::Surround71,
            7 => Self::Surround714,
            10 => Self::Mono,
            11 => Self::Surround712,
            12 => Self::Surround312,
            other => Self::Other(other),
        }
    }

    /// Number of output channels for this sound system.
    #[must_use]
    pub const fn channels(self) -> usize {
        match self {
            Self::Mono => 1,
            Self::Stereo | Self::Binaural => 2,
            Self::Surround51 | Self::Surround312 => 6,
            Self::Surround512 | Self::Surround71 => 8,
            Self::Surround514 | Self::Surround712 => 10,
            Self::Surround714 => 12,
            Self::Other(_) => 2,
        }
    }
}

/// Mix gain parameter definition inside a Mix Presentation (§3.7.1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MixGainParam {
    /// Parameter identifier referenced by Parameter Block OBUs.
    pub parameter_id: u32,
    /// Parameter rate in ticks per second.
    pub parameter_rate: u32,
    /// Constant subblock duration, if `param_definition_mode == 0`.
    pub constant_subblock_duration: Option<u32>,
    /// Default mix gain in Q7.8 dB.
    pub default_mix_gain_q78: i16,
}

impl MixGainParam {
    fn parse(data: &mut &[u8]) -> Result<Self, ObuError> {
        let parameter_id = leb(data)?;
        let parameter_rate = leb(data)?;
        let mode_byte = byte(data)?;
        let param_definition_mode = (mode_byte >> 7) != 0;
        let constant_subblock_duration = if !param_definition_mode {
            let _duration = leb(data)?;
            let const_dur = leb(data)?;
            if const_dur == 0 {
                let num_subblocks = leb(data)?;
                for _ in 0..num_subblocks.min(64) {
                    let _ = leb(data)?;
                }
            }
            Some(const_dur)
        } else {
            None
        };
        let default_mix_gain_q78 = read_i16_be(data)?;
        Ok(Self {
            parameter_id,
            parameter_rate,
            constant_subblock_duration,
            default_mix_gain_q78,
        })
    }
}

/// Reference to one Audio Element within a Mix Presentation sub-mix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubMixElement {
    /// Referenced audio element ID.
    pub audio_element_id: u32,
    /// Headphones rendering mode (`0` = stereo, `1` = binaural).
    pub headphones_rendering_mode: u8,
    /// Element mix gain parameter definition.
    pub element_mix_gain: MixGainParam,
}

/// Loudness metadata for one Mix Presentation layout (§3.7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoudnessInfo {
    /// Integrated loudness in Q7.8 LUFS.
    pub integrated_loudness_q78: i16,
    /// Digital peak in Q7.8 dBFS.
    pub digital_peak_q78: i16,
    /// Optional true peak in Q7.8 dBTP.
    pub true_peak_q78: Option<i16>,
}

/// One output layout entry in a sub-mix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubMixLayout {
    /// Target sound system or binaural layout.
    pub sound_system: SoundSystem,
    /// Declared loudness metadata.
    pub loudness: LoudnessInfo,
}

/// One sub-mix within a Mix Presentation (§3.7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubMix {
    /// Audio elements mixed together.
    pub elements: Vec<SubMixElement>,
    /// Post-sum output mix gain parameter definition.
    pub output_mix_gain: MixGainParam,
    /// Supported rendering layouts and loudness measurements.
    pub layouts: Vec<SubMixLayout>,
}

/// Parsed Mix Presentation OBU (IAMF v2.0 §3.7).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MixPresentation {
    /// Mix presentation identifier.
    pub id: u32,
    /// Declared sub-mixes.
    pub sub_mixes: Vec<SubMix>,
}

impl MixPresentation {
    /// Parses a Mix Presentation OBU.
    pub fn parse(obu: Obu<'_>) -> Result<Self, ObuError> {
        if obu.obu_type() != ObuType::MixPresentation {
            return Err(ObuError::Malformed("expected mix presentation OBU"));
        }
        let mut data = obu.payload();
        let id = leb(&mut data)?;
        let count_label = leb(&mut data)? as usize;
        if count_label > 64 {
            return Err(ObuError::LimitExceeded);
        }
        for _ in 0..count_label {
            let _lang = read_cstring(&mut data)?;
        }
        for _ in 0..count_label {
            let _annot = read_cstring(&mut data)?;
        }
        let num_sub_mixes = leb(&mut data)? as usize;
        if num_sub_mixes == 0 || num_sub_mixes > 32 {
            return Err(ObuError::Malformed("invalid sub-mix count"));
        }
        let mut sub_mixes = Vec::with_capacity(num_sub_mixes);
        for _ in 0..num_sub_mixes {
            let num_elements = leb(&mut data)? as usize;
            if num_elements == 0 || num_elements > 64 {
                return Err(ObuError::Malformed("invalid sub-mix element count"));
            }
            let mut elements = Vec::with_capacity(num_elements);
            for _ in 0..num_elements {
                let audio_element_id = leb(&mut data)?;
                for _ in 0..count_label {
                    let _elem_label = read_cstring(&mut data)?;
                }
                let rc_byte = byte(&mut data)?;
                let headphones_rendering_mode = rc_byte >> 6;
                let ext_size = leb(&mut data)? as usize;
                if ext_size > data.len() {
                    return Err(ObuError::Truncated("rendering config extension"));
                }
                data = &data[ext_size..];
                let element_mix_gain = MixGainParam::parse(&mut data)?;
                elements.push(SubMixElement {
                    audio_element_id,
                    headphones_rendering_mode,
                    element_mix_gain,
                });
            }
            let output_mix_gain = MixGainParam::parse(&mut data)?;
            let num_layouts = leb(&mut data)? as usize;
            if num_layouts > 64 {
                return Err(ObuError::LimitExceeded);
            }
            let mut layouts = Vec::with_capacity(num_layouts);
            for _ in 0..num_layouts {
                let layout_byte = byte(&mut data)?;
                let layout_type = layout_byte >> 6;
                let sound_system = match layout_type {
                    2 => SoundSystem::from_code((layout_byte >> 2) & 0x0f),
                    3 => SoundSystem::Binaural,
                    _ => SoundSystem::Stereo,
                };
                let info_type = byte(&mut data)?;
                let integrated_loudness_q78 = read_i16_be(&mut data)?;
                let digital_peak_q78 = read_i16_be(&mut data)?;
                let true_peak_q78 = if (info_type & 1) != 0 {
                    Some(read_i16_be(&mut data)?)
                } else {
                    None
                };
                if (info_type & 2) != 0 {
                    let num_anchors = byte(&mut data)?;
                    for _ in 0..num_anchors {
                        let _ = byte(&mut data)?;
                        let _ = read_i16_be(&mut data)?;
                    }
                }
                if (info_type & !3) != 0 {
                    let ext_sz = leb(&mut data)? as usize;
                    if ext_sz > data.len() {
                        return Err(ObuError::Truncated("loudness extension"));
                    }
                    data = &data[ext_sz..];
                }
                layouts.push(SubMixLayout {
                    sound_system,
                    loudness: LoudnessInfo {
                        integrated_loudness_q78,
                        digital_peak_q78,
                        true_peak_q78,
                    },
                });
            }
            sub_mixes.push(SubMix {
                elements,
                output_mix_gain,
                layouts,
            });
        }
        Ok(Self { id, sub_mixes })
    }
}

/// Mix gain animation curve within one parameter subblock (IAMF §3.8.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixGainAnimation {
    /// Constant Q7.8 dB gain across the subblock.
    Constant(i16),
    /// Linear ramp from `start` to `end` in Q7.8 dB.
    Linear {
        /// Start gain in Q7.8 dB.
        start: i16,
        /// End gain in Q7.8 dB.
        end: i16,
    },
    /// Quadratic Bezier curve in Q7.8 dB.
    Bezier {
        /// Start gain in Q7.8 dB.
        start: i16,
        /// End gain in Q7.8 dB.
        end: i16,
        /// Control point value in Q7.8 dB.
        control_point: i16,
        /// Relative time of control point in `0..=255` (`t / 256`).
        control_time: u8,
    },
}

impl MixGainAnimation {
    /// Evaluates the linear amplitude multiplier at normalized position `u` in `0.0..=1.0`.
    #[must_use]
    pub fn linear_gain(self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        let db_q78 = match self {
            Self::Constant(v) => f64::from(v),
            Self::Linear { start, end } => f64::from(start) * (1.0 - u) + f64::from(end) * u,
            Self::Bezier {
                start,
                end,
                control_point,
                ..
            } => {
                let omt = 1.0 - u;
                omt * omt * f64::from(start)
                    + 2.0 * omt * u * f64::from(control_point)
                    + u * u * f64::from(end)
            }
        };
        let db = db_q78 / 256.0;
        10.0f64.powf(db / 20.0)
    }
}

/// Decoded subblock inside a Mix Gain Parameter Block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MixGainSubblock {
    /// Duration of this subblock in parameter-rate ticks.
    pub duration: u32,
    /// Gain animation curve.
    pub animation: MixGainAnimation,
}

/// Parsed Parameter Block OBU for Mix Gain or Demixing Info (§3.9).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParameterBlock {
    /// Mix gain automation subblocks.
    MixGain {
        /// Parameter identifier.
        parameter_id: u32,
        /// Subblocks in playback order.
        subblocks: Vec<MixGainSubblock>,
    },
    /// Demixing mode selector (`dmixp_mode` in `0..=6`).
    Demixing {
        /// Parameter identifier.
        parameter_id: u32,
        /// Demixing preset index.
        dmixp_mode: u8,
    },
}

impl ParameterBlock {
    /// Parses a Mix Gain Parameter Block OBU given its definition mode.
    pub fn parse_mix_gain(
        obu: Obu<'_>,
        constant_subblock_duration: Option<u32>,
    ) -> Result<Self, ObuError> {
        if obu.obu_type() != ObuType::ParameterBlock {
            return Err(ObuError::Malformed("expected parameter block OBU"));
        }
        let mut data = obu.payload();
        let parameter_id = leb(&mut data)?;
        let (num_subblocks, fixed_dur) = if let Some(cd) = constant_subblock_duration {
            (1usize, Some(cd))
        } else {
            let duration = leb(&mut data)?;
            let const_dur = leb(&mut data)?;
            if const_dur > 0 {
                let n = duration.div_ceil(const_dur).max(1) as usize;
                (n.min(64), Some(const_dur))
            } else {
                let n = leb(&mut data)? as usize;
                (n.min(64), None)
            }
        };
        let mut subblocks = Vec::with_capacity(num_subblocks);
        for _ in 0..num_subblocks {
            let dur = if let Some(d) = fixed_dur {
                d
            } else {
                leb(&mut data)?
            };
            let anim_type = leb(&mut data)?;
            let animation = match anim_type {
                0 => MixGainAnimation::Constant(read_i16_be(&mut data)?),
                1 => MixGainAnimation::Linear {
                    start: read_i16_be(&mut data)?,
                    end: read_i16_be(&mut data)?,
                },
                2 => MixGainAnimation::Bezier {
                    start: read_i16_be(&mut data)?,
                    end: read_i16_be(&mut data)?,
                    control_point: read_i16_be(&mut data)?,
                    control_time: byte(&mut data)?,
                },
                _ => return Err(ObuError::Malformed("unknown mix gain animation type")),
            };
            subblocks.push(MixGainSubblock {
                duration: dur,
                animation,
            });
        }
        Ok(Self::MixGain {
            parameter_id,
            subblocks,
        })
    }

    /// Parses a Demixing Info Parameter Block OBU.
    pub fn parse_demixing(obu: Obu<'_>, has_explicit_duration: bool) -> Result<Self, ObuError> {
        if obu.obu_type() != ObuType::ParameterBlock {
            return Err(ObuError::Malformed("expected parameter block OBU"));
        }
        let mut data = obu.payload();
        let parameter_id = leb(&mut data)?;
        if has_explicit_duration {
            let _dur = leb(&mut data)?;
            let const_dur = leb(&mut data)?;
            if const_dur == 0 {
                let _n = leb(&mut data)?;
                let _sd = leb(&mut data)?;
            }
        }
        let dmixp_byte = byte(&mut data)?;
        Ok(Self::Demixing {
            parameter_id,
            dmixp_mode: dmixp_byte >> 5,
        })
    }
}
