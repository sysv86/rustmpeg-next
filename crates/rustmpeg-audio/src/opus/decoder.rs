// SPDX-License-Identifier: Apache-2.0
//! Unified Opus packet decoder (SILK, CELT, Hybrid, mode transitions,
//! redundancy, PLC, and multistream) plus the legacy [`SilkPacketDecoder`].

use super::{
    OpusBandwidth, OpusError, OpusMode, OpusPacket, RangeDecoder,
    celt::{
        CeltDecoder, CeltFrameSize,
        mdct::{self, OVERLAP},
    },
    silk::SilkDecoder,
};

#[derive(Debug, Clone, Copy)]
struct Configuration {
    mode: OpusMode,
    bandwidth: OpusBandwidth,
    duration_us: u32,
    stereo: bool,
    frames: u8,
}

fn celt_frame_size_from_us(duration_us: u32) -> Result<CeltFrameSize, OpusError> {
    match duration_us {
        2_500 => Ok(CeltFrameSize::Samples120),
        5_000 => Ok(CeltFrameSize::Samples240),
        10_000 => Ok(CeltFrameSize::Samples480),
        20_000 => Ok(CeltFrameSize::Samples960),
        _ => Err(OpusError::Malformed("unsupported CELT frame duration")),
    }
}

fn end_band_for_bandwidth(bandwidth: OpusBandwidth) -> usize {
    match bandwidth {
        OpusBandwidth::Narrowband => 13,
        OpusBandwidth::Mediumband | OpusBandwidth::Wideband => 17,
        OpusBandwidth::SuperWideband => 19,
        OpusBandwidth::Fullband => 21,
    }
}

fn smooth_fade(
    in1: &[f64],
    in2: &[f64],
    out: &mut [f64],
    overlap: usize,
    channels: usize,
    window: &[f64; OVERLAP],
    output_rate: u32,
) {
    let inc = (48_000 / output_rate) as usize;
    for i in 0..overlap {
        let w = window[i * inc] * window[i * inc];
        for c in 0..channels {
            let idx = i * channels + c;
            out[idx] = w * in2[idx] + (1.0 - w) * in1[idx];
        }
    }
}

/// Unified stateful Opus decoder supporting SILK-only, CELT-only, and Hybrid
/// packets across all 32 RFC 6716 TOC configurations, mode transitions,
/// CELT redundancy, and packet loss concealment.
#[derive(Debug, Clone)]
pub struct OpusDecoder {
    output_rate: u32,
    output_channels: usize,
    silk: SilkDecoder,
    celt: CeltDecoder,
    prev_mode: Option<OpusMode>,
    prev_redundancy: bool,
    last_config: Option<Configuration>,
    last_range: u32,
    window: [f64; OVERLAP],
}

impl OpusDecoder {
    /// Creates a decoder for 8, 12, 16, 24, or 48 kHz and 1 or 2 output channels.
    pub fn new(output_rate: u32, output_channels: usize) -> Result<Self, OpusError> {
        let silk = SilkDecoder::new(output_rate, output_channels)?;
        let celt = CeltDecoder::new(output_rate, output_channels)?;
        let mut window = [0.0; OVERLAP];
        for (i, w) in window.iter_mut().enumerate() {
            *w = mdct::overlap_window(i).unwrap_or(0.0);
        }
        Ok(Self {
            output_rate,
            output_channels,
            silk,
            celt,
            prev_mode: None,
            prev_redundancy: false,
            last_config: None,
            last_range: 0,
            window,
        })
    }

    /// Output sample rate in Hz.
    #[must_use]
    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    /// Number of output channels.
    #[must_use]
    pub fn output_channels(&self) -> usize {
        self.output_channels
    }

    /// Final entropy range state of the last decoded packet.
    #[must_use]
    pub fn last_range(&self) -> u32 {
        self.last_range
    }

    /// Resets all SILK and CELT decoder states.
    pub fn reset(&mut self) {
        self.silk.reset();
        self.celt.reset();
        self.prev_mode = None;
        self.prev_redundancy = false;
        self.last_config = None;
        self.last_range = 0;
    }

    /// Decodes one complete Opus packet into interleaved signed 16-bit PCM.
    ///
    /// Returns the number of samples per channel written. Packet errors leave
    /// decoder state and caller output unchanged.
    pub fn decode_packet(&mut self, data: &[u8], output: &mut [i16]) -> Result<usize, OpusError> {
        let packet = OpusPacket::parse(data)?;
        let info = packet.info();
        let config = Configuration {
            mode: info.mode,
            bandwidth: info.bandwidth,
            duration_us: info.frame_duration_us,
            stereo: info.stereo,
            frames: info.frame_count,
        };
        let frame_samples = config.duration_us as usize * self.output_rate as usize / 1_000_000;
        let frame_len = frame_samples * self.output_channels;
        let needed = frame_len * usize::from(config.frames);
        if output.len() < needed {
            return Err(OpusError::OutputTooSmall {
                needed,
                available: output.len(),
            });
        }

        let mut next = self.clone();
        let mut pcm = vec![0i16; needed];
        let mut packet_range = 0u32;

        for (frame, out_slot) in packet.frames().zip(pcm.chunks_exact_mut(frame_len)) {
            let mut float_buf = vec![0.0f64; frame_len];
            let range = next.decode_single_frame(
                frame,
                config.mode,
                config.bandwidth,
                config.duration_us,
                config.stereo,
                &mut float_buf,
            )?;
            packet_range = range;
            for (dst, &src) in out_slot.iter_mut().zip(&float_buf) {
                *dst = src.round().clamp(-32768.0, 32767.0) as i16;
            }
        }

        output[..needed].copy_from_slice(&pcm);
        next.last_range = packet_range;
        next.last_config = Some(config);
        *self = next;
        Ok(frame_samples * usize::from(config.frames))
    }

    /// Conceals a lost packet using the last successfully decoded configuration.
    pub fn conceal_last_packet(&mut self, output: &mut [i16]) -> Result<usize, OpusError> {
        let config = self.last_config.ok_or(OpusError::Malformed(
            "no previous Opus packet configuration",
        ))?;
        let frame_samples = config.duration_us as usize * self.output_rate as usize / 1_000_000;
        let frame_len = frame_samples * self.output_channels;
        let needed = frame_len * usize::from(config.frames);
        if output.len() < needed {
            return Err(OpusError::OutputTooSmall {
                needed,
                available: output.len(),
            });
        }
        let mut next = self.clone();
        let mut pcm = vec![0i16; needed];
        for out_slot in pcm.chunks_exact_mut(frame_len) {
            let mut float_buf = vec![0.0f64; frame_len];
            next.decode_single_frame(
                &[],
                config.mode,
                config.bandwidth,
                config.duration_us,
                config.stereo,
                &mut float_buf,
            )?;
            for (dst, &src) in out_slot.iter_mut().zip(&float_buf) {
                *dst = src.round().clamp(-32768.0, 32767.0) as i16;
            }
        }
        output[..needed].copy_from_slice(&pcm);
        next.last_range = 0;
        *self = next;
        Ok(frame_samples * usize::from(config.frames))
    }

    fn decode_single_frame(
        &mut self,
        data: &[u8],
        mode: OpusMode,
        bandwidth: OpusBandwidth,
        duration_us: u32,
        stereo: bool,
        pcm: &mut [f64],
    ) -> Result<u32, OpusError> {
        let cc = self.output_channels;
        let f20 = (self.output_rate / 50) as usize;
        let f10 = f20 >> 1;
        let f5 = f10 >> 1;
        let f2_5 = f5 >> 1;
        let frame_size = duration_us as usize * self.output_rate as usize / 1_000_000;

        // PLC / DTX for payloads of length <= 1.
        if data.len() <= 1 {
            let Some(prev) = self.prev_mode else {
                pcm[..frame_size * cc].fill(0.0);
                return Ok(0);
            };
            match prev {
                OpusMode::Silk => {
                    let mut silk_i16 = vec![0i16; frame_size * cc];
                    let bw = self
                        .last_config
                        .map_or(OpusBandwidth::Wideband, |c| c.bandwidth);
                    let silk_bw = match bw {
                        OpusBandwidth::Narrowband | OpusBandwidth::Mediumband => bw,
                        _ => OpusBandwidth::Wideband,
                    };
                    self.silk.conceal_frame(
                        silk_bw,
                        duration_us.max(10_000),
                        stereo,
                        &mut silk_i16,
                    )?;
                    for (dst, &src) in pcm[..frame_size * cc].iter_mut().zip(&silk_i16) {
                        *dst = f64::from(src);
                    }
                }
                OpusMode::Celt => {
                    let celt_fs = celt_frame_size_from_us(duration_us.min(20_000))?;
                    let end = end_band_for_bandwidth(bandwidth);
                    self.celt.conceal_frame(celt_fs, 0, end, pcm)?;
                }
                OpusMode::Hybrid => {
                    let mut silk_i16 = vec![0i16; frame_size * cc];
                    self.silk.conceal_frame(
                        OpusBandwidth::Wideband,
                        duration_us.max(10_000),
                        stereo,
                        &mut silk_i16,
                    )?;
                    let celt_fs = celt_frame_size_from_us(duration_us.min(20_000))?;
                    let end = end_band_for_bandwidth(bandwidth);
                    self.celt.conceal_frame(celt_fs, 17, end, pcm)?;
                    for (dst, &src) in pcm[..frame_size * cc].iter_mut().zip(&silk_i16) {
                        *dst += f64::from(src);
                    }
                }
            }
            return Ok(0);
        }

        let mut dec = RangeDecoder::new(data);
        let mut len = data.len();

        let mut transition = self.prev_mode.is_some_and(|pm| {
            (mode == OpusMode::Celt && pm != OpusMode::Celt && !self.prev_redundancy)
                || (mode != OpusMode::Celt && pm == OpusMode::Celt)
        });
        let mut pcm_transition = vec![0.0f64; f5 * cc];
        if transition && mode == OpusMode::Celt {
            let trans_us = duration_us.min(5_000);
            let trans_samples = f5.min(frame_size);
            let _ = self.decode_single_frame(
                &[],
                self.prev_mode.unwrap(),
                bandwidth,
                trans_us,
                stereo,
                &mut pcm_transition[..trans_samples * cc],
            );
        }

        // SILK processing.
        let mut pcm_silk = vec![0i16; frame_size.max(f10) * cc];
        if mode != OpusMode::Celt {
            if self.prev_mode == Some(OpusMode::Celt) {
                self.silk.reset();
            }
            let silk_bw = if mode == OpusMode::Hybrid {
                OpusBandwidth::Wideband
            } else {
                bandwidth
            };
            self.silk.decode_frame_with_ec(
                &mut dec,
                silk_bw,
                duration_us,
                stereo,
                &mut pcm_silk[..frame_size * cc],
            )?;
        }

        // Check for redundant 5 ms CELT frame (RFC 6716 §4.5.1).
        let mut redundancy = false;
        let mut celt_to_silk = false;
        let mut redundancy_bytes = 0usize;
        let mut redundant_rng = 0u32;

        let min_rem = 17 + if mode == OpusMode::Hybrid { 20 } else { 0 };
        if mode != OpusMode::Celt && dec.tell() + min_rem <= (len as u32) * 8 {
            redundancy = if mode == OpusMode::Hybrid {
                dec.decode_bit_logp(12)?
            } else {
                true
            };
            if redundancy {
                celt_to_silk = dec.decode_bit_logp(1)?;
                redundancy_bytes = if mode == OpusMode::Hybrid {
                    dec.decode_uint(256)? as usize + 2
                } else {
                    len.saturating_sub(((dec.tell() + 7) >> 3) as usize)
                };
                if redundancy_bytes > len || (len - redundancy_bytes) * 8 < dec.tell() as usize {
                    len = 0;
                    redundancy_bytes = 0;
                    redundancy = false;
                } else {
                    len -= redundancy_bytes;
                    dec.shrink(redundancy_bytes)?;
                }
            }
        }

        let start_band = if mode != OpusMode::Celt { 17 } else { 0 };
        let end_band = end_band_for_bandwidth(bandwidth);
        let stream_channels = usize::from(stereo) + 1;

        if redundancy {
            transition = false;
        }
        if transition && mode != OpusMode::Celt {
            let trans_us = duration_us.min(5_000);
            let trans_samples = f5.min(frame_size);
            let _ = self.decode_single_frame(
                &[],
                self.prev_mode.unwrap(),
                bandwidth,
                trans_us,
                stereo,
                &mut pcm_transition[..trans_samples * cc],
            );
        }

        // 5 ms redundant CELT frame for CELT -> SILK/Hybrid.
        let mut redundant_audio = vec![0.0f64; f5 * cc];
        if redundancy && celt_to_silk {
            let red_slice = &data[len..len + redundancy_bytes];
            let mut red_dec = RangeDecoder::new(red_slice);
            self.celt.decode_frame_with_ec(
                &mut red_dec,
                redundancy_bytes,
                CeltFrameSize::Samples240,
                0,
                end_band,
                stream_channels,
                &mut redundant_audio,
            )?;
            redundant_rng = red_dec.range();
        }

        // CELT decoding (or hybrid -> SILK fade-out).
        if mode != OpusMode::Silk {
            if self.prev_mode.is_some_and(|pm| pm != mode) && !self.prev_redundancy {
                self.celt.reset();
            }
            let celt_fs = celt_frame_size_from_us(duration_us)?;
            self.celt.decode_frame_with_ec(
                &mut dec,
                len,
                celt_fs,
                start_band,
                end_band,
                stream_channels,
                pcm,
            )?;
        } else {
            pcm[..frame_size * cc].fill(0.0);
            if self.prev_mode == Some(OpusMode::Hybrid)
                && !(redundancy && celt_to_silk && self.prev_redundancy)
            {
                let silence = [0xffu8, 0xffu8];
                let mut sil_dec = RangeDecoder::new(&silence);
                self.celt.decode_frame_with_ec(
                    &mut sil_dec,
                    2,
                    CeltFrameSize::Samples120,
                    0,
                    end_band,
                    stream_channels,
                    &mut pcm[..f2_5 * cc],
                )?;
            }
        }

        if mode != OpusMode::Celt {
            for (dst, &src) in pcm[..frame_size * cc].iter_mut().zip(&pcm_silk) {
                *dst += f64::from(src);
            }
        }

        // 5 ms redundant CELT frame for SILK/Hybrid -> CELT.
        if redundancy && !celt_to_silk {
            self.celt.reset();
            let red_slice = &data[len..len + redundancy_bytes];
            let mut red_dec = RangeDecoder::new(red_slice);
            self.celt.decode_frame_with_ec(
                &mut red_dec,
                redundancy_bytes,
                CeltFrameSize::Samples240,
                0,
                end_band,
                stream_channels,
                &mut redundant_audio,
            )?;
            redundant_rng = red_dec.range();
            let tail_start = (frame_size - f2_5) * cc;
            let in1 = pcm[tail_start..tail_start + f2_5 * cc].to_vec();
            smooth_fade(
                &in1,
                &redundant_audio[f2_5 * cc..f5 * cc],
                &mut pcm[tail_start..tail_start + f2_5 * cc],
                f2_5,
                cc,
                &self.window,
                self.output_rate,
            );
        }

        if redundancy && celt_to_silk {
            pcm[..f2_5 * cc].copy_from_slice(&redundant_audio[..f2_5 * cc]);
            let in2 = pcm[f2_5 * cc..f5 * cc].to_vec();
            smooth_fade(
                &redundant_audio[f2_5 * cc..f5 * cc],
                &in2,
                &mut pcm[f2_5 * cc..f5 * cc],
                f2_5,
                cc,
                &self.window,
                self.output_rate,
            );
        }

        if transition {
            if frame_size >= f5 {
                pcm[..f2_5 * cc].copy_from_slice(&pcm_transition[..f2_5 * cc]);
                let in2 = pcm[f2_5 * cc..f5 * cc].to_vec();
                smooth_fade(
                    &pcm_transition[f2_5 * cc..f5 * cc],
                    &in2,
                    &mut pcm[f2_5 * cc..f5 * cc],
                    f2_5,
                    cc,
                    &self.window,
                    self.output_rate,
                );
            } else {
                let in2 = pcm[..f2_5 * cc].to_vec();
                smooth_fade(
                    &pcm_transition[..f2_5 * cc],
                    &in2,
                    &mut pcm[..f2_5 * cc],
                    f2_5,
                    cc,
                    &self.window,
                    self.output_rate,
                );
            }
        }

        self.prev_mode = Some(mode);
        self.prev_redundancy = redundancy && !celt_to_silk;
        Ok(if len <= 1 {
            0
        } else {
            dec.range() ^ redundant_rng
        })
    }
}

/// Decodes complete Opus packets containing only SILK audio.
///
/// Retained for callers that explicitly require pure-SILK decoding.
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

    /// Decodes one complete SILK packet. Returns samples written per channel.
    pub fn decode_packet(&mut self, data: &[u8], output: &mut [i16]) -> Result<usize, OpusError> {
        let packet = OpusPacket::parse(data)?;
        let info = packet.info();
        if info.mode != OpusMode::Silk {
            return Err(OpusError::UnsupportedMode(info.mode));
        }
        let config = Configuration {
            mode: info.mode,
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
    /// last successfully decoded packet.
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

/// Multistream Opus decoder (RFC 7845 / RFC 6716 Appendix B) for surround,
/// Ambisonics, and IAMF multistream audio.
#[derive(Debug, Clone)]
pub struct OpusMultistreamDecoder {
    output_rate: u32,
    channels: usize,
    streams: Vec<OpusDecoder>,
    coupled_streams: usize,
    mapping: Vec<u8>,
}

impl OpusMultistreamDecoder {
    /// Creates a multistream decoder with `channels` output channels, `streams`
    /// total Opus elementary streams (`coupled_streams` stereo followed by
    /// `streams - coupled_streams` mono), and channel `mapping` (`255` = silence).
    pub fn new(
        output_rate: u32,
        channels: usize,
        streams: usize,
        coupled_streams: usize,
        mapping: &[u8],
    ) -> Result<Self, OpusError> {
        if channels == 0
            || channels > 255
            || streams == 0
            || streams > 255
            || coupled_streams > streams
            || mapping.len() != channels
        {
            return Err(OpusError::Malformed(
                "invalid Opus multistream configuration",
            ));
        }
        let max_coded = streams + coupled_streams;
        if mapping
            .iter()
            .any(|&m| m != 255 && usize::from(m) >= max_coded)
        {
            return Err(OpusError::Malformed(
                "Opus multistream mapping out of bounds",
            ));
        }
        let mut decoders = Vec::with_capacity(streams);
        for i in 0..streams {
            let ch = if i < coupled_streams { 2 } else { 1 };
            decoders.push(OpusDecoder::new(output_rate, ch)?);
        }
        Ok(Self {
            output_rate,
            channels,
            streams: decoders,
            coupled_streams,
            mapping: mapping.to_vec(),
        })
    }

    /// Output sample rate in Hz.
    #[must_use]
    pub fn output_rate(&self) -> u32 {
        self.output_rate
    }

    /// Number of output channels.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Decodes one multistream Opus packet into interleaved signed 16-bit PCM.
    ///
    /// Returns the number of samples per channel written.
    pub fn decode_packet(&mut self, data: &[u8], output: &mut [i16]) -> Result<usize, OpusError> {
        let mut rest = data;
        let mut stream_packets = Vec::with_capacity(self.streams.len());
        for i in 0..self.streams.len() {
            if i + 1 == self.streams.len() {
                stream_packets.push(rest);
            } else {
                let (pkt, next) = split_self_delimiting_packet(rest)?;
                stream_packets.push(pkt);
                rest = next;
            }
        }

        let mut decoded_planes: Vec<Vec<i16>> =
            Vec::with_capacity(self.streams.len() + self.coupled_streams);
        let mut frame_samples = None;
        let max_samples = (self.output_rate as usize) * 120 / 1000;

        for (dec, pkt) in self.streams.iter_mut().zip(&stream_packets) {
            let ch = dec.output_channels();
            let mut buf = vec![0i16; max_samples * ch];
            let n = dec.decode_packet(pkt, &mut buf)?;
            if let Some(prev) = frame_samples {
                if n != prev {
                    return Err(OpusError::Malformed(
                        "mismatched frame sizes across multistream Opus streams",
                    ));
                }
            } else {
                frame_samples = Some(n);
            }
            if ch == 1 {
                decoded_planes.push(buf[..n].to_vec());
            } else {
                let mut left = Vec::with_capacity(n);
                let mut right = Vec::with_capacity(n);
                for frame in buf[..n * 2].as_chunks::<2>().0 {
                    left.push(frame[0]);
                    right.push(frame[1]);
                }
                decoded_planes.push(left);
                decoded_planes.push(right);
            }
        }

        let samples = frame_samples.unwrap_or(0);
        let needed = samples * self.channels;
        if output.len() < needed {
            return Err(OpusError::OutputTooSmall {
                needed,
                available: output.len(),
            });
        }
        for s in 0..samples {
            for (ch, &map_idx) in self.mapping.iter().enumerate() {
                output[s * self.channels + ch] = if map_idx == 255 {
                    0
                } else {
                    decoded_planes[usize::from(map_idx)][s]
                };
            }
        }
        Ok(samples)
    }
}

/// Splits one self-delimiting Opus packet (RFC 6716 Appendix B) from `data`,
/// returning `(standard_packet_bytes, remaining_bytes)`.
fn split_self_delimiting_packet(data: &[u8]) -> Result<(&[u8], &[u8]), OpusError> {
    let toc = *data.first().ok_or(OpusError::EmptyPacket)?;
    let code = toc & 0x03;
    let mut pos = 1usize;
    let read_len = |buf: &[u8], pos: &mut usize| -> Result<usize, OpusError> {
        let first = *buf
            .get(*pos)
            .ok_or(OpusError::Truncated("self-delimiting frame length"))?;
        *pos += 1;
        if first < 252 {
            Ok(usize::from(first))
        } else {
            let second = *buf
                .get(*pos)
                .ok_or(OpusError::Truncated("self-delimiting two-byte length"))?;
            *pos += 1;
            Ok(usize::from(second) * 4 + usize::from(first))
        }
    };
    let end = match code {
        0 => {
            let frame_len = read_len(data, &mut pos)?;
            pos.checked_add(frame_len)
                .ok_or(OpusError::Malformed("self-delimiting length overflow"))?
        }
        1 => {
            let frame_len = read_len(data, &mut pos)?;
            pos.checked_add(frame_len.saturating_mul(2))
                .ok_or(OpusError::Malformed("self-delimiting length overflow"))?
        }
        2 => {
            let f1 = read_len(data, &mut pos)?;
            let f2 = read_len(data, &mut pos)?;
            pos.checked_add(f1.saturating_add(f2))
                .ok_or(OpusError::Malformed("self-delimiting length overflow"))?
        }
        _ => {
            let count_byte = *data
                .get(pos)
                .ok_or(OpusError::Truncated("self-delimiting code 3 count"))?;
            pos += 1;
            let vbr = (count_byte & 0x80) != 0;
            let has_pad = (count_byte & 0x40) != 0;
            let count = usize::from(count_byte & 0x3f);
            if count == 0 {
                return Err(OpusError::Malformed(
                    "zero frame count in self-delimiting packet",
                ));
            }
            let mut pad = 0usize;
            if has_pad {
                loop {
                    let b = *data
                        .get(pos)
                        .ok_or(OpusError::Truncated("self-delimiting padding"))?;
                    pos += 1;
                    pad = pad.saturating_add(if b == 255 { 254 } else { usize::from(b) });
                    if b != 255 {
                        break;
                    }
                }
            }
            let payload_len = if vbr {
                let mut total = 0usize;
                for _ in 0..count {
                    total = total.saturating_add(read_len(data, &mut pos)?);
                }
                total
            } else {
                let single = read_len(data, &mut pos)?;
                single.saturating_mul(count)
            };
            pos.checked_add(payload_len)
                .and_then(|v| v.checked_add(pad))
                .ok_or(OpusError::Malformed("self-delimiting length overflow"))?
        }
    };
    if end > data.len() {
        return Err(OpusError::Truncated("self-delimiting Opus packet"));
    }
    Ok((&data[..end], &data[end..]))
}
