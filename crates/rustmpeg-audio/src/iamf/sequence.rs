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
