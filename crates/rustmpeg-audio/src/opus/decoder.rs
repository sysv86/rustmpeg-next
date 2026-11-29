// SPDX-License-Identifier: Apache-2.0
//! Packet-level SILK-only decoding. Full CELT and hybrid decoding are not yet
//! available; this interface rejects those modes before changing state.

use super::{OpusBandwidth, OpusError, OpusMode, OpusPacket, silk::SilkDecoder};

#[derive(Debug, Clone, Copy)]
struct Configuration {
    bandwidth: OpusBandwidth,
    duration_us: u32,
    stereo: bool,
    frames: u8,
}

/// Decodes complete Opus packets containing only SILK audio.
///
/// Supports RFC 6716 packet framing codes 0 through 3, including zero-length
/// frames (treated as erasures). CELT redundancy and mode transitions are not
/// synthesized. Packet errors leave both decoder state and caller output
/// unchanged. Output is interleaved signed 16-bit PCM.
#[derive(Debug, Clone)]
pub struct SilkPacketDecoder {
    silk: SilkDecoder,
    last: Option<Configuration>,
}

impl SilkPacketDecoder {
    /// Creates a decoder for 8/12/16/24/48 kHz, with one or two output channels.
    pub fn new(output_rate: u32, output_channels: usize) -> Result<Self, OpusError> {
        Ok(Self {
            silk: SilkDecoder::new(output_rate, output_channels)?,
            last: None,
        })
    }

    /// Output sample rate in Hz.
    #[must_use]
    pub fn output_rate(&self) -> u32 {
        self.silk.output_rate()
    }

    /// Number of output channels.
    #[must_use]
    pub fn output_channels(&self) -> usize {
        self.silk.output_channels()
    }

    /// Final entropy range of the last frame, zero for an erased frame.
    #[must_use]
    pub fn last_range(&self) -> u32 {
        self.silk.last_range()
    }

    fn sizes(&self, config: Configuration, output: &[i16]) -> Result<(usize, usize), OpusError> {
        let frame_samples = config.duration_us as usize * self.output_rate() as usize / 1_000_000;
        let frame_len = frame_samples * self.output_channels();
        let needed = frame_len * usize::from(config.frames);
        if output.len() < needed {
            return Err(OpusError::OutputTooSmall {
                needed,
                available: output.len(),
            });
        }
        Ok((frame_samples, needed))
    }

    /// Decodes one complete packet. Returns samples written per channel.
    pub fn decode_packet(&mut self, data: &[u8], output: &mut [i16]) -> Result<usize, OpusError> {
        let packet = OpusPacket::parse(data)?;
        let info = packet.info();
        if info.mode != OpusMode::Silk {
            return Err(OpusError::UnsupportedMode(info.mode));
        }
        let config = Configuration {
            bandwidth: info.bandwidth,
            duration_us: info.frame_duration_us,
            stereo: info.stereo,
            frames: info.frame_count,
        };
        let (frame_samples, needed) = self.sizes(config, output)?;
        let frame_len = frame_samples * self.output_channels();
        let mut next = self.silk.clone();
        let mut pcm = vec![0; needed];
        for (frame, samples) in packet.frames().zip(pcm.chunks_exact_mut(frame_len)) {
            let written = if frame.is_empty() {
                next.conceal_frame(config.bandwidth, config.duration_us, config.stereo, samples)?
            } else {
                next.decode_frame(
                    frame,
                    config.bandwidth,
                    config.duration_us,
                    config.stereo,
                    samples,
                )?
            };
            if written != frame_samples {
                return Err(OpusError::Malformed("unexpected SILK decoded frame length"));
            }
        }
        output[..needed].copy_from_slice(&pcm);
        self.silk = next;
        self.last = Some(config);
        Ok(frame_samples * usize::from(config.frames))
    }

    /// Conceals a lost packet of the same duration and configuration as the
    /// last successfully decoded packet. A caller with different transport
    /// timing can use the explicit frame-level concealment interface instead.
    pub fn conceal_last_packet(&mut self, output: &mut [i16]) -> Result<usize, OpusError> {
        let config = self.last.ok_or(OpusError::Malformed(
            "no previous SILK packet configuration",
        ))?;
        let (frame_samples, needed) = self.sizes(config, output)?;
        let frame_len = frame_samples * self.output_channels();
        let mut next = self.silk.clone();
        let mut pcm = vec![0; needed];
        for samples in pcm.chunks_exact_mut(frame_len) {
            let written =
                next.conceal_frame(config.bandwidth, config.duration_us, config.stereo, samples)?;
            if written != frame_samples {
                return Err(OpusError::Malformed(
                    "unexpected SILK concealed frame length",
                ));
            }
        }
        output[..needed].copy_from_slice(&pcm);
        self.silk = next;
        Ok(frame_samples * usize::from(config.frames))
    }
}
