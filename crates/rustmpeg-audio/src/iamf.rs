// SPDX-License-Identifier: Apache-2.0
//! IAMF lossless codec payloads (IAMF specification, Sections 3.13.3–4).
//!
//! This module handles the `ipcm` decoder configuration and frame payloads.
//! The [`obu`] module handles OBU framing and the lossless descriptor and frame
//! subset. [`element`] and [`sequence`] resolve the supported single-layer
//! channel elements and their native lossless substreams. Mix presentations and
//! spatial rendering are not implemented.

pub mod element;
pub mod mix;
pub mod oar;
pub mod obu;
pub mod sequence;

use crate::{PcmData, PcmError, PcmFormat, PcmFrame, PcmParams, decode_pcm};

/// Validated IAMF LPCM decoder configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IamfLpcmConfig {
    format: PcmFormat,
    sample_rate: u32,
}

impl IamfLpcmConfig {
    /// Parses the six-byte codec-specific `DecoderConfig(ipcm)` payload.
    pub fn parse(data: &[u8]) -> Result<Self, PcmError> {
        let [flags, depth, a, b, c, d] = data else {
            return Err(PcmError::InvalidParams(
                "IAMF LPCM configuration must be six bytes",
            ));
        };
        let format = match (*flags, *depth) {
            (0, 16) => PcmFormat::S16Be,
            (0, 24) => PcmFormat::S24Be,
            (0, 32) => PcmFormat::S32Be,
            (1, 16) => PcmFormat::S16Le,
            (1, 24) => PcmFormat::S24Le,
            (1, 32) => PcmFormat::S32Le,
            _ => {
                return Err(PcmError::InvalidParams(
                    "invalid IAMF LPCM flags or sample size",
                ));
            }
        };
        let sample_rate = u32::from_be_bytes([*a, *b, *c, *d]);
        if !matches!(sample_rate, 16_000 | 32_000 | 44_100 | 48_000 | 96_000) {
            return Err(PcmError::InvalidParams("unsupported IAMF LPCM sample rate"));
        }
        Ok(Self {
            format,
            sample_rate,
        })
    }

    /// The validated sample format.
    #[must_use]
    pub const fn format(self) -> PcmFormat {
        self.format
    }

    /// The validated sample rate.
    #[must_use]
    pub const fn sample_rate(self) -> u32 {
        self.sample_rate
    }

    /// Serializes the exact codec-specific configuration bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; 6] {
        let rate = self.sample_rate.to_be_bytes();
        [
            u8::from(!self.format.is_big_endian()),
            self.format.bits_per_sample(),
            rate[0],
            rate[1],
            rate[2],
            rate[3],
        ]
    }

    fn frame_bytes(self, channels: u8, samples_per_frame: u32) -> Result<usize, PcmError> {
        if !matches!(channels, 1 | 2) || samples_per_frame == 0 {
            return Err(PcmError::InvalidParams(
                "IAMF LPCM requires a nonempty mono or stereo frame",
            ));
        }
        usize::try_from(samples_per_frame)
            .ok()
            .and_then(|n| n.checked_mul(usize::from(channels)))
            .and_then(|n| n.checked_mul(self.format.bytes_per_sample()))
            .filter(|&n| n <= crate::pcm::MAX_PCM_BYTES)
            .ok_or(PcmError::LimitExceeded)
    }

    /// Decodes exactly one mono or stereo `audio_frame` payload.
    pub fn decode_frame(
        self,
        payload: &[u8],
        channels: u8,
        samples_per_frame: u32,
    ) -> Result<PcmFrame, PcmError> {
        if payload.len() != self.frame_bytes(channels, samples_per_frame)? {
            return Err(PcmError::InvalidParams(
                "IAMF LPCM frame length does not match descriptors",
            ));
        }
        let data = decode_pcm(
            payload,
            &PcmParams {
                format: self.format,
                sample_rate: self.sample_rate,
                channels,
            },
        )?;
        match data {
            PcmData::Integer(frame) => Ok(frame),
            PcmData::Float(_) => Err(PcmError::Conversion("IAMF LPCM requires integer samples")),
        }
    }

    /// Encodes exactly one mono or stereo frame matching this configuration.
    pub fn encode_frame(
        self,
        frame: &PcmFrame,
        samples_per_frame: u32,
    ) -> Result<Vec<u8>, PcmError> {
        self.frame_bytes(frame.channels, samples_per_frame)?;
        if frame.sample_rate != self.sample_rate || frame.block_size() != samples_per_frame as usize
        {
            return Err(PcmError::InvalidParams(
                "IAMF LPCM frame does not match descriptors",
            ));
        }
        crate::pcm::encode_integer_pcm(frame, self.format)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn big_endian_stereo_payload_and_config() {
        let bytes = [0, 24, 0, 0, 0xbb, 0x80];
        let config = IamfLpcmConfig::parse(&bytes).unwrap();
        assert_eq!(config.sample_rate(), 48_000);
        assert_eq!(config.to_bytes(), bytes);
        let payload = [0x80, 0, 0, 0x7f, 0xff, 0xff, 0xff, 0xff, 0xff, 0, 0, 1];
        let frame = config.decode_frame(&payload, 2, 2).unwrap();
        assert_eq!(frame.planes, [vec![-8_388_608, -1], vec![8_388_607, 1]]);
        assert_eq!(config.encode_frame(&frame, 2).unwrap(), payload);
        let little = IamfLpcmConfig::parse(&[1, 24, 0, 0, 0xbb, 0x80]).unwrap();
        assert_eq!(
            little.encode_frame(&frame, 2).unwrap(),
            [0, 0, 0x80, 0xff, 0xff, 0x7f, 0xff, 0xff, 0xff, 1, 0, 0]
        );
    }

    #[test]
    fn rejects_invalid_configuration_and_frame_sizes() {
        let valid = [1, 16, 0, 0, 0xbb, 0x80];
        assert!(IamfLpcmConfig::parse(&valid[..5]).is_err());
        assert!(IamfLpcmConfig::parse(&[2, 16, 0, 0, 0xbb, 0x80]).is_err());
        assert!(IamfLpcmConfig::parse(&[1, 8, 0, 0, 0xbb, 0x80]).is_err());
        assert!(IamfLpcmConfig::parse(&[1, 16, 0, 0, 0x1f, 0x40]).is_err());
        let config = IamfLpcmConfig::parse(&valid).unwrap();
        assert!(config.decode_frame(&[], 1, 0).is_err());
        assert!(config.decode_frame(&[0; 6], 3, 1).is_err());
        assert!(config.decode_frame(&[0; 3], 1, 2).is_err());
        assert!(config.decode_frame(&[0; 5], 1, 2).is_err());
        assert!(config.decode_frame(&[], 2, u32::MAX).is_err());
    }
}
