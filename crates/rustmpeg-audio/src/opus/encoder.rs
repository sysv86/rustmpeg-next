// SPDX-License-Identifier: Apache-2.0
//! Unified [`OpusEncoder`] facade over the verified CELT 48 kHz and SILK NB
//! encoders.

use crate::opus::{
    CeltEncoder, CeltFrameSize, OpusBandwidth, OpusError, OpusMode, silk::encoder::SilkNbEncoder,
};

/// Configuration for [`OpusEncoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpusEncoderConfig {
    /// Input sample rate in Hz (`48000` for CELT, `8000` for SILK NB).
    pub sample_rate: u32,
    /// Number of channels (`1` or `2` for CELT; `1` for SILK NB).
    pub channels: usize,
    /// Coding mode (`OpusMode::Celt` or `OpusMode::Silk`).
    pub mode: OpusMode,
    /// Target audio bandwidth.
    pub bandwidth: OpusBandwidth,
    /// CELT frame duration (`Samples120`, `Samples240`, `Samples480`, or `Samples960`; ignored for SILK NB 20 ms).
    pub frame_size: CeltFrameSize,
}

impl OpusEncoderConfig {
    /// Standard 48 kHz fullband CELT configuration (20 ms frames).
    #[must_use]
    pub const fn celt_48k(channels: usize) -> Self {
        Self {
            sample_rate: 48_000,
            channels,
            mode: OpusMode::Celt,
            bandwidth: OpusBandwidth::Fullband,
            frame_size: CeltFrameSize::Samples960,
        }
    }

    /// Standard 8 kHz mono narrowband SILK configuration (20 ms frames).
    #[must_use]
    pub const fn silk_nb_8k() -> Self {
        Self {
            sample_rate: 8_000,
            channels: 1,
            mode: OpusMode::Silk,
            bandwidth: OpusBandwidth::Narrowband,
            frame_size: CeltFrameSize::Samples960,
        }
    }
}

#[derive(Debug, Clone)]
enum Backend {
    Celt(Box<CeltEncoder>),
    SilkNb(SilkNbEncoder),
}

/// Unified Opus packet encoder supporting 48 kHz CELT (mono/stereo,
/// 2.5–20 ms, NB/WB/SWB/FB) and 8 kHz mono 20 ms narrowband SILK.
#[derive(Debug, Clone)]
pub struct OpusEncoder {
    config: OpusEncoderConfig,
    backend: Backend,
    last_range: u32,
}

impl OpusEncoder {
    /// Constructs a new [`OpusEncoder`] for the requested [`OpusEncoderConfig`].
    pub fn new(config: OpusEncoderConfig) -> Result<Self, OpusError> {
        let backend = match config.mode {
            OpusMode::Celt => {
                if config.sample_rate != 48_000 {
                    return Err(OpusError::Malformed("CELT encoder requires 48000 Hz input"));
                }
                let enc = CeltEncoder::new(config.channels, config.frame_size, config.bandwidth)?;
                Backend::Celt(Box::new(enc))
            }
            OpusMode::Silk => {
                if config.sample_rate != 8_000
                    || config.channels != 1
                    || config.bandwidth != OpusBandwidth::Narrowband
                {
                    return Err(OpusError::Malformed(
                        "SILK encoder currently supports 8000 Hz mono narrowband 20 ms",
                    ));
                }
                Backend::SilkNb(SilkNbEncoder::default())
            }
            OpusMode::Hybrid => {
                return Err(OpusError::UnsupportedMode(OpusMode::Hybrid));
            }
        };
        Ok(Self {
            config,
            backend,
            last_range: 0,
        })
    }

    /// Returns the active encoder configuration.
    #[must_use]
    pub const fn config(&self) -> OpusEncoderConfig {
        self.config
    }

    /// Number of input samples per channel required per [`Self::encode_i16`] call.
    #[must_use]
    pub const fn frame_samples(&self) -> usize {
        match &self.backend {
            Backend::Celt(_) => self.config.frame_size.samples(),
            Backend::SilkNb(_) => crate::opus::silk::encoder::FRAME_SAMPLES,
        }
    }

    /// Range encoder final state from the last encoded packet.
    #[must_use]
    pub const fn last_range(&self) -> u32 {
        self.last_range
    }

    /// Encodes one interleaved signed 16-bit PCM frame into a complete Opus
    /// packet of `packet_bytes` (including the 1-byte TOC).
    pub fn encode_i16(&mut self, pcm: &[i16], packet_bytes: usize) -> Result<Vec<u8>, OpusError> {
        match &mut self.backend {
            Backend::Celt(enc) => {
                let pkt = enc.encode_packet(pcm, packet_bytes)?;
                self.last_range = enc.last_range();
                Ok(pkt)
            }
            Backend::SilkNb(enc) => {
                let pkt = enc.encode(pcm, packet_bytes)?;
                self.last_range = pkt.final_range;
                Ok(pkt.data)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opus::OpusDecoder;

    #[test]
    fn unified_opus_encoder_roundtrips_celt_and_silk() {
        // 1. CELT 48 kHz stereo 20 ms
        let mut enc = OpusEncoder::new(OpusEncoderConfig::celt_48k(2)).unwrap();
        let mut dec = OpusDecoder::new(48_000, 2).unwrap();
        let n = enc.frame_samples();
        let mut pcm = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = ((i as f64 * 0.05).sin() * 12_000.0) as i16;
            pcm.push(v);
            pcm.push(v / 2);
        }
        let pkt = enc.encode_i16(&pcm, 160).unwrap();
        let mut out = vec![0i16; n * 2];
        let decoded = dec.decode_packet(&pkt, &mut out).unwrap();
        assert_eq!(decoded, n);
        assert_eq!(dec.last_range(), enc.last_range());

        // 2. SILK 8 kHz mono 20 ms
        let mut senc = OpusEncoder::new(OpusEncoderConfig::silk_nb_8k()).unwrap();
        let mut sdec = OpusDecoder::new(8_000, 1).unwrap();
        let sn = senc.frame_samples();
        let spcm: Vec<i16> = (0..sn)
            .map(|i| ((i as f64 * 0.25).sin() * 8_000.0) as i16)
            .collect();
        let spkt = senc.encode_i16(&spcm, 40).unwrap();
        let mut sout = vec![0i16; sn];
        let sdecoded = sdec.decode_packet(&spkt, &mut sout).unwrap();
        assert_eq!(sdecoded, sn);
        assert_eq!(sdec.last_range(), senc.last_range());
    }
}
