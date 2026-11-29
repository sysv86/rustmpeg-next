// SPDX-License-Identifier: Apache-2.0
//! Descriptor-linked lossless substream decoding for a single IAMF sequence.
//!
//! This is a demultiplexing and native PCM decoding layer, not a mix
//! presentation renderer. Only the single-layer elements supported by
//! `element` and LPCM or FLAC codec configurations are accepted. Mix and parameter
//! metadata do not affect the returned native substream samples.

use std::collections::BTreeMap;

use super::{
    element::AudioElement,
    obu::{LosslessCodecConfig, Obu, ObuError, ObuType, SequenceHeader},
};
use crate::PcmFrame;

// A local resource bound, not a profile conformance limit.
const MAX_DESCRIPTORS: usize = 128;

#[derive(Debug, Clone)]
struct Route {
    element_id: u32,
    config: LosslessCodecConfig,
    channels: u8,
    frame_number: u64,
    sample_number: u64,
}

/// Native PCM from one linked IAMF substream.
#[derive(Debug)]
pub struct DecodedSubstream {
    /// Audio element ID from the descriptor.
    pub element_id: u32,
    /// Substream ID from the audio frame OBU.
    pub substream_id: u32,
    /// Native samples after the frame's start/end trims.
    pub frame: PcmFrame,
}

/// Stateful decoder for supported lossless audio elements in one IA sequence.
#[derive(Debug, Default)]
pub struct LosslessSequenceDecoder {
    sequence: Option<SequenceHeader>,
    configs: BTreeMap<u32, LosslessCodecConfig>,
    elements: BTreeMap<u32, AudioElement>,
    routes: BTreeMap<u32, Route>,
    audio_started: bool,
}

impl LosslessSequenceDecoder {
    /// Creates an empty decoder. Feed a sequence header first.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the sequence header, if received.
    #[must_use]
    pub fn sequence_header(&self) -> Option<SequenceHeader> {
        self.sequence
    }

    /// Returns the audio element with this identifier, if registered.
    #[must_use]
    pub fn element(&self, id: u32) -> Option<&AudioElement> {
        self.elements.get(&id)
    }

    /// Consumes one OBU. Only audio frames produce output.
    ///
    /// Codec and element descriptors must precede their use. Conflicting
    /// descriptors, duplicate IDs and unresolved substreams are rejected.
    /// On error the registered routes and sample counters are unchanged.
    /// Sample numbers are local to each substream and include coded samples
    /// discarded by trims. No presentation timestamps are inferred.
    pub fn push(&mut self, obu: Obu<'_>) -> Result<Option<DecodedSubstream>, ObuError> {
        if obu.obu_type() == ObuType::SequenceHeader {
            let header = obu.sequence_header()?;
            if let Some(previous) = self.sequence {
                if !obu.redundant() || previous != header {
                    return Err(ObuError::Malformed("new or conflicting sequence header"));
                }
            } else {
                if obu.redundant() {
                    return Err(ObuError::Malformed("redundant initial sequence header"));
                }
                self.sequence = Some(header);
            }
            return Ok(None);
        }
        if self.sequence.is_none() {
            return Err(ObuError::Malformed("missing sequence header"));
        }
        match obu.obu_type() {
            ObuType::CodecConfig => {
                let config = obu.lossless_config()?;
                if let Some(previous) = self.configs.get(&config.id()) {
                    if !obu.redundant() || previous != &config {
                        return Err(ObuError::Malformed(
                            "duplicate or conflicting codec configuration",
                        ));
                    }
                } else {
                    if self.audio_started || obu.redundant() {
                        return Err(ObuError::Malformed("unexpected new codec configuration"));
                    }
                    if self.configs.len() >= MAX_DESCRIPTORS {
                        return Err(ObuError::LimitExceeded);
                    }
                    self.configs.insert(config.id(), config);
                }
            }
            ObuType::AudioElement => {
                let element = AudioElement::parse(obu)?;
                if let Some(previous) = self.elements.get(&element.id) {
                    if !obu.redundant() || *previous != element {
                        return Err(ObuError::Malformed(
                            "duplicate or conflicting audio element",
                        ));
                    }
                    return Ok(None);
                }
                if self.audio_started || obu.redundant() {
                    return Err(ObuError::Malformed("unexpected new audio element"));
                }
                if self.elements.len() >= MAX_DESCRIPTORS {
                    return Err(ObuError::LimitExceeded);
                }
                let config = self
                    .configs
                    .get(&element.codec_config_id)
                    .ok_or(ObuError::Malformed(
                        "unresolved audio element codec configuration",
                    ))?
                    .clone();
                if element
                    .substreams()
                    .iter()
                    .any(|stream| self.routes.contains_key(&stream.id))
                {
                    return Err(ObuError::Malformed(
                        "duplicate substream across audio elements",
                    ));
                }
                for stream in element.substreams() {
                    self.routes.insert(
                        stream.id,
                        Route {
                            element_id: element.id,
                            config: config.clone(),
                            channels: stream.channels,
                            frame_number: 0,
                            sample_number: 0,
                        },
                    );
                }
                self.elements.insert(element.id, element);
            }
            ObuType::AudioFrame | ObuType::AudioFrameId(_) => {
                let audio = obu.audio_frame()?;
                let route = self
                    .routes
                    .get_mut(&audio.substream_id)
                    .ok_or(ObuError::Malformed("unresolved audio substream"))?;
                let next_sample = route
                    .sample_number
                    .checked_add(u64::from(route.config.samples_per_frame()))
                    .ok_or(ObuError::Malformed("substream sample counter overflow"))?;
                let next_frame = route
                    .frame_number
                    .checked_add(1)
                    .ok_or(ObuError::Malformed("substream frame counter overflow"))?;
                let mut frame = audio.decode_lossless(&route.config, route.channels)?;
                frame.frame_number = route.frame_number;
                frame.sample_number += route.sample_number;
                route.sample_number = next_sample;
                route.frame_number = next_frame;
                self.audio_started = true;
                return Ok(Some(DecodedSubstream {
                    element_id: route.element_id,
                    substream_id: audio.substream_id,
                    frame,
                }));
            }
            // These OBUs are deliberately not interpreted by the native
            // substream decoder. Their processing belongs to the renderer.
            _ => {}
        }
        Ok(None)
    }
}

/// Compatibility name for the native lossless sequence decoder.
pub type LpcmSequenceDecoder = LosslessSequenceDecoder;

/// Full IAMF v2.0 sequence decoder and OAR renderer supporting LPCM, FLAC, and
/// Opus substreams, single-layer/scalable channel elements, Ambisonics
/// (channel and projection modes), Mix Presentations, and Mix Gain automation.
#[derive(Debug)]
pub struct IamfDecoder {
    sequence: Option<SequenceHeader>,
    configs: BTreeMap<u32, super::obu::CodecConfig>,
    elements: BTreeMap<u32, AudioElement>,
    presentations: BTreeMap<u32, super::mix::MixPresentation>,
    opus_decoders: BTreeMap<u32, crate::OpusDecoder>,
    substream_routes: BTreeMap<u32, (u32, super::obu::CodecConfig, u8)>,
    pending_substreams: BTreeMap<u32, Vec<Vec<f64>>>,
    frame_counters: BTreeMap<u32, (u64, u64)>,
    target: super::mix::SoundSystem,
    rendered_samples: u64,
    audio_started: bool,
}

impl IamfDecoder {
    /// Creates a new IAMF decoder targeting the given output layout.
    #[must_use]
    pub fn new(target: super::mix::SoundSystem) -> Self {
        Self {
            sequence: None,
            configs: BTreeMap::new(),
            elements: BTreeMap::new(),
            presentations: BTreeMap::new(),
            opus_decoders: BTreeMap::new(),
            substream_routes: BTreeMap::new(),
            pending_substreams: BTreeMap::new(),
            frame_counters: BTreeMap::new(),
            target,
            rendered_samples: 0,
            audio_started: false,
        }
    }

    /// Returns the parsed sequence header, if received.
    #[must_use]
    pub fn sequence_header(&self) -> Option<SequenceHeader> {
        self.sequence
    }

    /// Returns registered Mix Presentations.
    #[must_use]
    pub fn presentations(&self) -> &BTreeMap<u32, super::mix::MixPresentation> {
        &self.presentations
    }

    /// Returns registered Audio Elements.
    #[must_use]
    pub fn elements(&self) -> &BTreeMap<u32, AudioElement> {
        &self.elements
    }

    /// Consumes one IAMF OBU. Decodes audio frames (LPCM, FLAC, or Opus) and
    /// returns the decoded native [`DecodedSubstream`] when an audio frame OBU
    /// is processed.
    pub fn push(&mut self, obu: Obu<'_>) -> Result<Option<DecodedSubstream>, ObuError> {
        if obu.obu_type() == ObuType::SequenceHeader {
            let header = obu.sequence_header()?;
            if let Some(prev) = self.sequence {
                if !obu.redundant() || prev != header {
                    return Err(ObuError::Malformed("new or conflicting sequence header"));
                }
            } else {
                if obu.redundant() {
                    return Err(ObuError::Malformed("redundant initial sequence header"));
                }
                self.sequence = Some(header);
            }
            return Ok(None);
        }
        if self.sequence.is_none() {
            return Err(ObuError::Malformed("missing sequence header"));
        }
        match obu.obu_type() {
            ObuType::CodecConfig => {
                let config = obu.codec_config()?;
                if let Some(prev) = self.configs.get(&config.id()) {
                    if !obu.redundant() || prev != &config {
                        return Err(ObuError::Malformed(
                            "duplicate or conflicting codec configuration",
                        ));
                    }
                } else {
                    if self.audio_started || obu.redundant() {
                        return Err(ObuError::Malformed("unexpected new codec configuration"));
                    }
                    if self.configs.len() >= MAX_DESCRIPTORS {
                        return Err(ObuError::LimitExceeded);
                    }
                    self.configs.insert(config.id(), config);
                }
            }
            ObuType::AudioElement => {
                let element = AudioElement::parse_full(obu)?;
                if let Some(prev) = self.elements.get(&element.id) {
                    if !obu.redundant() || *prev != element {
                        return Err(ObuError::Malformed(
                            "duplicate or conflicting audio element",
                        ));
                    }
                    return Ok(None);
                }
                if self.audio_started || obu.redundant() {
                    return Err(ObuError::Malformed("unexpected new audio element"));
                }
                if self.elements.len() >= MAX_DESCRIPTORS {
                    return Err(ObuError::LimitExceeded);
                }
                let config = self
                    .configs
                    .get(&element.codec_config_id)
                    .ok_or(ObuError::Malformed(
                        "unresolved audio element codec configuration",
                    ))?
                    .clone();
                for stream in element.substreams() {
                    if self.substream_routes.contains_key(&stream.id) {
                        return Err(ObuError::Malformed(
                            "duplicate substream across audio elements",
                        ));
                    }
                    if matches!(config, super::obu::CodecConfig::Opus(_)) {
                        let dec = crate::OpusDecoder::new(48_000, usize::from(stream.channels))?;
                        self.opus_decoders.insert(stream.id, dec);
                    }
                    self.substream_routes
                        .insert(stream.id, (element.id, config.clone(), stream.channels));
                    self.frame_counters.insert(stream.id, (0, 0));
                }
                self.elements.insert(element.id, element);
            }
            ObuType::MixPresentation => {
                let pres = super::mix::MixPresentation::parse(obu)?;
                self.presentations.entry(pres.id).or_insert(pres);
            }
            ObuType::AudioFrame | ObuType::AudioFrameId(_) => {
                let audio = obu.audio_frame()?;
                let (element_id, config, channels) = self
                    .substream_routes
                    .get(&audio.substream_id)
                    .ok_or(ObuError::Malformed("unresolved audio substream"))?
                    .clone();
                let mut frame = match &config {
                    super::obu::CodecConfig::Lpcm(c) => audio.decode_lpcm(*c, channels)?,
                    super::obu::CodecConfig::Flac(c) => audio.decode_flac(c, channels)?,
                    super::obu::CodecConfig::Opus(c) => {
                        let dec = self
                            .opus_decoders
                            .get_mut(&audio.substream_id)
                            .ok_or(ObuError::Malformed("missing Opus substream decoder"))?;
                        let spf = c.samples_per_frame();
                        if audio
                            .trim
                            .start
                            .checked_add(audio.trim.end)
                            .is_none_or(|sum| sum > spf)
                        {
                            return Err(ObuError::Malformed(
                                "audio trim exceeds samples per frame",
                            ));
                        }
                        let ch = usize::from(channels);
                        let mut pcm = vec![0i16; spf as usize * ch];
                        let decoded = dec.decode_packet(audio.payload, &mut pcm)?;
                        let start = audio.trim.start as usize;
                        let end = (decoded as u32).saturating_sub(audio.trim.end) as usize;
                        let mut planes = vec![Vec::with_capacity(end.saturating_sub(start)); ch];
                        for s in start..end {
                            for (c_idx, plane) in planes.iter_mut().enumerate() {
                                plane.push(i32::from(pcm[s * ch + c_idx]));
                            }
                        }
                        PcmFrame {
                            sample_rate: 48_000,
                            channels,
                            bits_per_sample: 16,
                            frame_number: 0,
                            sample_number: u64::from(audio.trim.start),
                            planes,
                        }
                    }
                };
                let (f_num, s_num) = self
                    .frame_counters
                    .get_mut(&audio.substream_id)
                    .expect("counter exists");
                frame.frame_number = *f_num;
                frame.sample_number += *s_num;
                *f_num += 1;
                *s_num += u64::from(config.samples_per_frame());
                self.audio_started = true;

                // Buffer normalized float planes for OAR rendering.
                let float_planes = frame.to_float()?.planes;
                self.pending_substreams
                    .insert(audio.substream_id, float_planes);

                return Ok(Some(DecodedSubstream {
                    element_id,
                    substream_id: audio.substream_id,
                    frame,
                }));
            }
            _ => {}
        }
        Ok(None)
    }

    /// Renders all currently buffered substreams from the current temporal unit
    /// into the decoder's target [`super::mix::SoundSystem`] using [`super::oar::OarRenderer`],
    /// then clears the temporal unit buffer.
    pub fn render_temporal_unit(&mut self) -> Result<Option<crate::FloatFrame>, ObuError> {
        if self.pending_substreams.is_empty() {
            return Ok(None);
        }
        let sample_rate = self
            .configs
            .values()
            .next()
            .map_or(48_000, super::obu::CodecConfig::sample_rate);
        let renderer = super::oar::OarRenderer::new(self.target, sample_rate);
        let mut rendered_elements: Vec<(Vec<Vec<f64>>, super::mix::MixGainAnimation)> = Vec::new();

        for element in self.elements.values() {
            let mut elem_planes: Vec<Vec<f64>> = Vec::new();
            let mut all_present = true;
            for sub in element.substreams() {
                if let Some(planes) = self.pending_substreams.get(&sub.id) {
                    elem_planes.extend(planes.iter().cloned());
                } else {
                    all_present = false;
                    break;
                }
            }
            if !all_present || elem_planes.is_empty() {
                continue;
            }
            let rendered = match &element.config {
                super::element::AudioElementConfig::Channel { .. } => {
                    super::oar::render_channel_layout(&elem_planes, element.layout, self.target)?
                }
                super::element::AudioElementConfig::Scene(amb) => {
                    let acn = match amb {
                        super::element::AmbisonicsConfig::Mono {
                            output_channel_count,
                            channel_mapping,
                        } => {
                            let samples = elem_planes[0].len();
                            let mut out =
                                vec![vec![0.0; samples]; usize::from(*output_channel_count)];
                            for (acn_idx, &sub_idx) in channel_mapping.iter().enumerate() {
                                if sub_idx != 255
                                    && let Some(src) = elem_planes.get(usize::from(sub_idx))
                                {
                                    out[acn_idx].copy_from_slice(src);
                                }
                            }
                            out
                        }
                        super::element::AmbisonicsConfig::Projection {
                            output_channel_count,
                            demixing_matrix_q15,
                            ..
                        } => super::oar::apply_ambisonics_projection(
                            &elem_planes,
                            usize::from(*output_channel_count),
                            demixing_matrix_q15,
                        )?,
                    };
                    super::oar::render_ambisonics(&acn, self.target)?
                }
            };
            let gain = self
                .presentations
                .values()
                .next()
                .and_then(|p| p.sub_mixes.first())
                .and_then(|sm| {
                    sm.elements
                        .iter()
                        .find(|e| e.audio_element_id == element.id)
                })
                .map_or(super::mix::MixGainAnimation::Constant(0), |e| {
                    super::mix::MixGainAnimation::Constant(e.element_mix_gain.default_mix_gain_q78)
                });
            rendered_elements.push((rendered, gain));
        }

        self.pending_substreams.clear();
        if rendered_elements.is_empty() {
            return Ok(None);
        }
        let output_gain = self
            .presentations
            .values()
            .next()
            .and_then(|p| p.sub_mixes.first())
            .map_or(super::mix::MixGainAnimation::Constant(0), |sm| {
                super::mix::MixGainAnimation::Constant(sm.output_mix_gain.default_mix_gain_q78)
            });
        let refs: Vec<(&[Vec<f64>], super::mix::MixGainAnimation)> = rendered_elements
            .iter()
            .map(|(p, g)| (p.as_slice(), *g))
            .collect();
        let frame = renderer.mix(&refs, output_gain, self.rendered_samples)?;
        self.rendered_samples += frame.block_size() as u64;
        Ok(Some(frame))
    }
}
