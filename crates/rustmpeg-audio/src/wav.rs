// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust RIFF WAVE (`.wav`) audio reader and writer.
//!
//! Supports integer PCM (8, 16, 24, and 32-bit signed LE), IEEE 754 32-bit
//! float, and `WAVE_FORMAT_EXTENSIBLE` headers for 1–8 channels. Samples are
//! stored in planar native-width `i32` buffers matching [`crate::PcmFrame`] and
//! [`crate::FlacEncoder`].

use thiserror::Error;

use crate::PcmFrame;

/// Maximum WAV data chunk size accepted by the decoder (`512 MiB`).
pub const MAX_WAV_DATA_BYTES: usize = 512 * 1024 * 1024;

/// Maximum channel count supported by [`WavAudio`].
pub const MAX_WAV_CHANNELS: u8 = 8;

/// Errors produced while decoding or encoding RIFF WAVE files.
#[derive(Debug, Error)]
pub enum WavError {
    /// Missing `RIFF` or `WAVE` signature.
    #[error("invalid RIFF/WAVE header")]
    InvalidMagic,
    /// Malformed or unsupported `fmt ` chunk, channel count, or bit depth.
    #[error("invalid or unsupported WAV format: {0}")]
    InvalidFormat(&'static str),
    /// Input ended before the declared chunk or frame payload completed.
    #[error("unexpected end of WAV stream")]
    UnexpectedEof,
    /// Sample payload exceeds safety limits or overflows arithmetic.
    #[error("WAV payload exceeds safety limits")]
    TooLarge,
    /// Planar channel buffers have inconsistent lengths.
    #[error("WAV channel planes have mismatched sample counts")]
    RaggedPlanes,
}

/// Decoded or input planar PCM audio loaded from or written to a `.wav` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WavAudio {
    /// Sample rate in Hz (e.g. `48000`, `44100`, `8000`).
    pub sample_rate: u32,
    /// Number of channels (`1..=8`).
    pub channels: u8,
    /// Native sample bit depth (`8`, `16`, `24`, or `32`).
    pub bits_per_sample: u8,
    /// Planar signed native-range integer samples (`planes.len() == channels`).
    pub planes: Vec<Vec<i32>>,
}

impl WavAudio {
    /// Returns the number of samples per channel.
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.planes.first().map_or(0, Vec::len)
    }

    /// Builds a 16-bit [`WavAudio`] from interleaved `i16` samples.
    pub fn from_interleaved_i16(
        sample_rate: u32,
        channels: u8,
        interleaved: &[i16],
    ) -> Result<Self, WavError> {
        if sample_rate == 0 || channels == 0 || channels > MAX_WAV_CHANNELS {
            return Err(WavError::InvalidFormat("invalid sample rate or channels"));
        }
        let ch = usize::from(channels);
        if !interleaved.len().is_multiple_of(ch) {
            return Err(WavError::RaggedPlanes);
        }
        let frames = interleaved.len() / ch;
        let mut planes = vec![Vec::with_capacity(frames); ch];
        for frame in interleaved.chunks_exact(ch) {
            for (c, &s) in frame.iter().enumerate() {
                planes[c].push(i32::from(s));
            }
        }
        Ok(Self {
            sample_rate,
            channels,
            bits_per_sample: 16,
            planes,
        })
    }

    /// Concatenates decoded [`PcmFrame`]s into a single [`WavAudio`] buffer.
    pub fn from_pcm_frames(frames: &[PcmFrame]) -> Result<Self, WavError> {
        let first = frames
            .first()
            .ok_or(WavError::InvalidFormat("no PCM frames to concatenate"))?;
        let channels = first.channels;
        if channels == 0 || channels > MAX_WAV_CHANNELS {
            return Err(WavError::InvalidFormat("unsupported channel count"));
        }
        let total: usize = frames.iter().map(PcmFrame::block_size).sum();
        let mut planes = vec![Vec::with_capacity(total); usize::from(channels)];
        for frame in frames {
            if frame.sample_rate != first.sample_rate
                || frame.channels != channels
                || frame.bits_per_sample != first.bits_per_sample
                || frame.planes.len() != usize::from(channels)
            {
                return Err(WavError::InvalidFormat(
                    "inconsistent stream parameters across PCM frames",
                ));
            }
            for (c, plane) in frame.planes.iter().enumerate() {
                planes[c].extend_from_slice(plane);
            }
        }
        Ok(Self {
            sample_rate: first.sample_rate,
            channels,
            bits_per_sample: first.bits_per_sample,
            planes,
        })
    }

    /// Converts planar samples to interleaved signed 16-bit PCM (scaling
    /// appropriately from 8/16/24/32-bit native integers).
    #[must_use]
    pub fn to_interleaved_i16(&self) -> Vec<i16> {
        let ch = usize::from(self.channels);
        let frames = self.sample_count();
        let mut out = Vec::with_capacity(frames * ch);
        for i in 0..frames {
            for c in 0..ch {
                let s = self.planes[c][i];
                let v = match self.bits_per_sample {
                    8 => (s << 8).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    16 => s.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    24 => (s >> 8).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    32 => (s >> 16).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                    b if b < 16 => {
                        (s << (16 - b)).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
                    }
                    b => (s >> (b - 16)).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16,
                };
                out.push(v);
            }
        }
        out
    }
}

/// Decodes a RIFF WAVE file into a planar [`WavAudio`] buffer.
pub fn decode_wav(bytes: &[u8]) -> Result<WavAudio, WavError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(WavError::InvalidMagic);
    }
    let mut pos = 12usize;
    let mut fmt: Option<(u16, u16, u32, u16)> = None; // (tag, ch, rate, bits)
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos.checked_add(size).is_none_or(|end| end > bytes.len()) {
            return Err(WavError::UnexpectedEof);
        }
        let chunk = &bytes[pos..pos + size];
        pos += size + (size & 1); // RIFF word-alignment pad byte

        if id == b"fmt " {
            if chunk.len() < 16 {
                return Err(WavError::InvalidFormat("truncated fmt chunk"));
            }
            let mut tag = u16::from_le_bytes([chunk[0], chunk[1]]);
            let ch = u16::from_le_bytes([chunk[2], chunk[3]]);
            let rate = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            let bits = u16::from_le_bytes([chunk[14], chunk[15]]);
            if tag == 0xFFFE {
                if chunk.len() < 40 {
                    return Err(WavError::InvalidFormat("truncated WAVE_FORMAT_EXTENSIBLE"));
                }
                tag = u16::from_le_bytes([chunk[24], chunk[25]]);
            }
            fmt = Some((tag, ch, rate, bits));
        } else if id == b"data" {
            data_slice = Some(chunk);
        }
    }

    let (tag, ch_u16, sample_rate, bits_u16) =
        fmt.ok_or(WavError::InvalidFormat("missing fmt chunk"))?;
    let payload = data_slice.ok_or(WavError::InvalidFormat("missing data chunk"))?;
    if payload.len() > MAX_WAV_DATA_BYTES {
        return Err(WavError::TooLarge);
    }
    if sample_rate == 0 || ch_u16 == 0 || ch_u16 > u16::from(MAX_WAV_CHANNELS) {
        return Err(WavError::InvalidFormat(
            "unsupported sample rate or channel count",
        ));
    }
    let channels = ch_u16 as u8;
    let ch = usize::from(channels);

    match (tag, bits_u16) {
        (1, 8 | 16 | 24 | 32) => {
            let bps = (bits_u16 / 8) as usize;
            let frame_bytes = bps * ch;
            if !payload.len().is_multiple_of(frame_bytes) {
                return Err(WavError::UnexpectedEof);
            }
            let frames = payload.len() / frame_bytes;
            let mut planes = vec![Vec::with_capacity(frames); ch];
            for frame in payload.chunks_exact(frame_bytes) {
                for (c, sample) in frame.chunks_exact(bps).enumerate() {
                    let v = match bps {
                        1 => i32::from(sample[0]) - 128,
                        2 => i32::from(i16::from_le_bytes([sample[0], sample[1]])),
                        3 => {
                            let raw = (i32::from(sample[0]))
                                | (i32::from(sample[1]) << 8)
                                | (i32::from(sample[2]) << 16);
                            (raw << 8) >> 8
                        }
                        4 => i32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]),
                        _ => unreachable!(),
                    };
                    planes[c].push(v);
                }
            }
            Ok(WavAudio {
                sample_rate,
                channels,
                bits_per_sample: bits_u16 as u8,
                planes,
            })
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            if !payload.len().is_multiple_of(frame_bytes) {
                return Err(WavError::UnexpectedEof);
            }
            let frames = payload.len() / frame_bytes;
            let mut planes = vec![Vec::with_capacity(frames); ch];
            for frame in payload.chunks_exact(frame_bytes) {
                for (c, &sample) in frame.as_chunks::<4>().0.iter().enumerate() {
                    let f = f32::from_le_bytes(sample);
                    let v = (f.clamp(-1.0, 1.0) * 8_388_607.0).round() as i32;
                    planes[c].push(v);
                }
            }
            Ok(WavAudio {
                sample_rate,
                channels,
                bits_per_sample: 24,
                planes,
            })
        }
        _ => Err(WavError::InvalidFormat(
            "only PCM (8/16/24/32-bit) and 32-bit IEEE float WAV are supported",
        )),
    }
}

/// Encodes a [`WavAudio`] buffer into a standard RIFF WAVE PCM file.
pub fn encode_wav(audio: &WavAudio) -> Result<Vec<u8>, WavError> {
    if audio.sample_rate == 0 || audio.channels == 0 || audio.channels > MAX_WAV_CHANNELS {
        return Err(WavError::InvalidFormat(
            "invalid sample rate or channel count",
        ));
    }
    let ch = usize::from(audio.channels);
    if audio.planes.len() != ch {
        return Err(WavError::RaggedPlanes);
    }
    let frames = audio.sample_count();
    if audio.planes.iter().any(|p| p.len() != frames) {
        return Err(WavError::RaggedPlanes);
    }
    let out_bits: u16 = match audio.bits_per_sample {
        1..=8 => 8,
        9..=16 => 16,
        17..=24 => 24,
        25..=32 => 32,
        _ => return Err(WavError::InvalidFormat("unsupported bit depth")),
    };
    let bps = (out_bits / 8) as usize;
    let block_align = (ch * bps) as u16;
    let data_bytes = frames
        .checked_mul(usize::from(block_align))
        .ok_or(WavError::TooLarge)?;
    if data_bytes > MAX_WAV_DATA_BYTES || data_bytes + 36 > u32::MAX as usize {
        return Err(WavError::TooLarge);
    }
    let byte_rate = audio
        .sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or(WavError::TooLarge)?;

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_bytes) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&u16::from(audio.channels).to_le_bytes());
    out.extend_from_slice(&audio.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&out_bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_bytes as u32).to_le_bytes());

    for i in 0..frames {
        for plane in audio.planes.iter().take(ch) {
            let s = plane[i];
            match bps {
                1 => out.push((s + 128).clamp(0, 255) as u8),
                2 => out.extend_from_slice(
                    &(s.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16).to_le_bytes(),
                ),
                3 => {
                    let clamped = s.clamp(-(1 << 23), (1 << 23) - 1);
                    let b = clamped.to_le_bytes();
                    out.extend_from_slice(&b[0..3]);
                }
                4 => out.extend_from_slice(&s.to_le_bytes()),
                _ => unreachable!(),
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_pcm_8_16_24_32_roundtrip() {
        for bits in [8u8, 16, 24, 32] {
            let planes = match bits {
                8 => vec![vec![-128, -1, 0, 127], vec![127, 0, -1, -128]],
                16 => vec![vec![-32768, -1234, 0, 32767], vec![1000, -1000, 500, -500]],
                24 => vec![
                    vec![-8_388_608, -123_456, 0, 8_388_607],
                    vec![4_000_000, -4_000_000, 1, -1],
                ],
                32 => vec![
                    vec![i32::MIN, -1_000_000, 0, i32::MAX],
                    vec![123_456_789, -123_456_789, 42, -42],
                ],
                _ => unreachable!(),
            };
            let audio = WavAudio {
                sample_rate: 48_000,
                channels: 2,
                bits_per_sample: bits,
                planes,
            };
            let encoded = encode_wav(&audio).unwrap();
            let decoded = decode_wav(&encoded).unwrap();
            assert_eq!(decoded, audio);
        }
    }
}
