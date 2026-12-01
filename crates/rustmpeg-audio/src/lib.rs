// SPDX-License-Identifier: Apache-2.0
//! Opus, FLAC, LPCM and LC3 audio stack for rustmpeg-next.
//!
//! The audio stage provides a full-cycle FLAC implementation (native and Ogg
//! encode/decode, MD5, seeking), an LC3 encoder and decoder, raw LPCM codecs,
//! and Opus packet framing, entropy decoding and SILK synthesis. See [`flac`]
//! for FLAC, [`pcm`] for LPCM, [`opus`] for Opus, and [`PcmFrame`] for the planar output
//! representation.

#![forbid(unsafe_code)]

pub mod flac;
mod frame;
pub mod iamf;
pub mod lc3;
pub mod opus;
pub mod pcm;
pub mod synth;
pub mod wav;

pub use flac::{
    FlacDecoder, FlacEncoder, FlacEncoderConfig, FlacError, FlacMetadataBlocks, OggFlacDecoder,
    StreamInfo, encode_flac, encode_flac_to_vec, encode_flac_with_metadata, encode_ogg_flac,
    encode_ogg_flac_to_vec,
};
pub use frame::PcmFrame;
pub use lc3::{
    Lc3Config, Lc3Decoder, Lc3Encoder, Lc3Error, Lc3FrameDuration,
    plus::{Lc3PlusConfig, Lc3PlusDecoder, Lc3PlusDuration, Lc3PlusEncoder, Lc3PlusMode},
};
pub use opus::{
    CeltDecoder, CeltEncoder, CeltFrameSize, OpusBandwidth, OpusDecoder, OpusEncoder,
    OpusEncoderConfig, OpusError, OpusMode, OpusMultistreamDecoder, OpusPacket, OpusPacketInfo,
    RangeDecoder, RangeEncoder, SilkPacketDecoder,
};
pub use pcm::{FloatFrame, PcmData, PcmError, PcmFormat, PcmParams, decode_pcm, encode_pcm};
pub use synth::{Family, SynthConfig, SynthError, SynthOutput, render as render_synth};
pub use wav::{WavAudio, WavError, decode_wav, encode_wav};
