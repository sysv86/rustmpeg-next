# rustmpeg-audio

> **Archived (final release `0.1.0-beta.1`).** This crate is archived and no longer actively maintained; it is published as-is.

Pure-Rust audio codecs, spatial rendering, and PCM handling for `rustmpeg-next`:
**Opus**, **FLAC**, **LPCM**, **Bluetooth LC3**, **LC3plus**, and **IAMF / OAR**,
plus a deterministic procedural synthesiser (`synth`) for test material.

Part of the [rustmpeg-next](https://github.com/sysv86/rustmpeg-next) framework.
See the repository [`README.md`](../../README.md) for workspace build commands
and [`docs/AUDIO-STATUS.md`](../../docs/AUDIO-STATUS.md) for the full feature
matrix, verified scopes, and external oracle commands across all six components.

## Components

- **FLAC** — native and single-stream Ogg FLAC encoder/decoder (4–32 bit, 1–8 ch,
  STREAMINFO with MD5, SEEKTABLE, `VORBIS_COMMENT`, `PADDING`, sample-accurate
  seeking).
- **LPCM** — all 10 interleaved integer and IEEE 754 float LE/BE formats (1–8 ch).
- **Bluetooth LC3** — 7.5/10 ms, 8–48 kHz, 1–8 ch, 16/24/32-bit PCM, Appendix B PLC.
- **LC3plus** — 2.5/5 ms normal and 2.5/5/10 ms 48/96 kHz High-Resolution
  encoder/decoder, 1–8 ch, 16/24/32-bit PCM, PLC.
- **Opus** — unified `OpusDecoder` (SILK + CELT + Hybrid + redundancy + PLC),
  `OpusMultistreamDecoder` (RFC 7845), `CeltEncoder` (48 kHz), and `SilkNbEncoder`.
- **IAMF / OAR** — `IamfDecoder` (LPCM/FLAC/Opus, scalable channel layouts,
  Ambisonics FOA/HOA channel & projection modes, Mix Presentations, Parameter
  Blocks) and `OarRenderer` (BS.2051 / SN3D).

## Procedural synthesis

`rustmpeg_audio::synth` renders a deterministic seed into a short stereo clip
across seven families (`pad`, `pluck`, `percussion`, `glitch`, `ambient`,
`sweep`, `chord`):

```rust
use rustmpeg_audio::synth::{Family, SynthConfig, render};

let config = SynthConfig {
    seed: 12345,
    family: Family::Pad,
    sample_rate: 48_000,
    bits_per_sample: 16,
    duration_seconds: 4.0,
    channels: 2,
};
let output = render(&config)?;
std::fs::write("pad.wav", output.wav_bytes())?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

```bash
cargo run -p rustmpeg-audio --release --example flac_generate -- out.flac \
    --seed 12345 --family pad --duration 4 --rate 48000 --bits 16 \
    --wav out.wav --pcm out.pcm
cargo run -p rustmpeg-audio --release --example flac_generate -- --list-families
```
