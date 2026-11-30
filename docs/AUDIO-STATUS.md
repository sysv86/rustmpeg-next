# Audio implementation and verification status

All six audio components in `rustmpeg-audio` are implemented and verified under
`#![forbid(unsafe_code)]` with zero C/C++ runtime dependencies.

| Component | Status | Verified scope & evidence |
| :-- | :-- | :-- |
| FLAC | Stable | Native + single-stream Ogg FLAC (4–32 bit, 1–8 ch), STREAMINFO/SEEKTABLE/VORBIS_COMMENT/PADDING writers; verified against `flac 1.5.0` (`flac -t` + byte-identical PCM) |
| LPCM | Stable | All 10 interleaved integer & IEEE 754 float LE/BE formats, 1–8 ch; 128 byte-exact FFmpeg n9.1 comparisons + `F32Be`/`F64Be` roundtrips |
| Bluetooth LC3 | Stable | 7.5/10 ms, 8–48 kHz, 1–8 ch, 16/24/32-bit PCM, Appendix B PLC; 1,920 bidirectional `elc3`/`dlc3` cases + 6-ch 32-bit test |
| LC3plus | Stable | 2.5/5 ms normal + 2.5/5/10 ms 48/96 kHz High-Resolution encoder/decoder, 1–8 ch, 16/24/32-bit, PLC; 720 TNS roundtrips + normal/HR SNR (>25 dB) & PLC tests |
| Opus | Stable | Unified SILK/CELT/Hybrid/Multistream decoder + CELT 48 kHz & SILK NB encoders, redundancy, mode transitions, PLC; 12/12 RFC 8251 vectors (20,076/20,076 exact final ranges, `opus_compare` PASS), 200/200 `libopus` CELT encoder checks, 900/900 `libopus` SILK NB encoder checks |
| IAMF / OAR | Stable | LPCM/FLAC/Opus codecs, single & scalable channel layouts, Ambisonics FOA/HOA (channel & projection modes), Mix Presentations, Parameter Blocks, Open Audio Renderer (BS.2051 / SN3D); 60 LPCM + 66 FLAC + Opus IAMF FFmpeg n9.1 oracle checks |

"Stable" here refers to the verified implementation scopes and interoperability
tests below, not formal standards-body certification.

## FLAC (RFC 9639)

`encode_flac`, `encode_flac_to_vec`, `encode_flac_with_metadata`, and
`FlacEncoder` write native FLAC; `encode_ogg_flac` writes Ogg FLAC.

- **Scope**: 1–8 channels, 4–32-bit integer PCM, block sizes 16–65535 (including
  short final frames), CONSTANT/VERBATIM/FIXED/LPC (orders 1–12 with Hann and
  half-Tukey apodization), wasted-bit removal, stereo decorrelation
  (independent, left/side, right/side, mid/side), partitioned Rice residuals
  (4-bit/5-bit + escape), CRC-8/CRC-16, STREAMINFO with MD5, SEEKTABLE,
  `VORBIS_COMMENT`, and `PADDING` metadata blocks (`FlacMetadataBlocks`).
- **Ogg FLAC**: single logical stream, 64 MiB / 1024-block metadata cap, 64 MiB
  packet cap, page sequence / continuation / EOS validation, and sample-accurate
  seeking.
- **Oracle verification (`flac 1.5.0`)**: 34 generated native/Ogg encodes across
  4–32 bits and 1–8 channels passed `flac -t` (including MD5) and exact PCM
  equality; 16 full-range 32-bit reference encodes (1–8 ch, native and Ogg)
  decoded byte-identically; `VORBIS_COMMENT` + `PADDING` metadata roundtrip
  verified in `tests/opus_full.rs`.

```sh
cargo build -p rustmpeg-audio --release --example flac_encode --example flac_decode
target/release/examples/flac_encode /tmp/own.oga 32 8 1097 512 5 ogg
flac -t /tmp/own.oga
```

Remaining optional enhancements: variable block sizes, `APPLICATION`/`CUESHEET`/`PICTURE`
metadata writers, Ogg streaming sink on `FlacEncoder`, and chained Ogg links.

## LPCM

Supports all 10 interleaved raw formats (`S16Le`, `S16Be`, `S24Le`, `S24Be`,
`S32Le`, `S32Be`, `F32Le`, `F32Be`, `F64Le`, `F64Be`) across 1–8 channels and
any nonzero sample rate. Out-of-range native integers and invalid planar layouts
return typed errors; float-to-integer conversion clips finite values, rounds
ties away from zero, and rejects non-finite inputs.

```sh
cargo test -p rustmpeg-audio --test pcm_oracle -- --ignored --nocapture
```

FFmpeg n9.1 passed all 128 oracle cases (8 formats × 8 channel counts × 8/192 kHz)
with exact packed-byte and normalized `f64` equality; `F32Be`/`F64Be` roundtrips
are covered in `tests/opus_full.rs`.

## Bluetooth LC3 (v1.0.1)

Supports 7.5 ms and 10 ms frame durations, 8/16/24/32/44.1/48 kHz (44.1 kHz
uses the normative 48 kHz 360/480-sample framing per §§2.4 and 3.2.2), 1–8
channels, 16/24/32-bit PCM, and Appendix B packet-loss concealment.

```sh
cargo build -p rustmpeg-audio --release --example lc3_encode --example lc3_decode
python3 crates/rustmpeg-audio/tests/lc3_oracle.py
```

Verified against `liblc3 1.1.3` (`elc3`/`dlc3`) across 1,920 generated cases
(6 rates × 2 durations × 10 frame sizes 20–400 B × mono/stereo × 16/24-bit × 4
signals): maximum normalized peak error `0.000357` (limit `0.00148`) and RMS
error `0.0000132` (limit `1/(8192 sqrt(12))`). Multichannel (6-ch) and 32-bit
PCM are verified in `tests/lc3_plus.rs`.

## LC3plus (ETSI TS 103 634 V1.6.1)

`Lc3PlusConfig`, `Lc3PlusEncoder`, and `Lc3PlusDecoder` implement:

- Normal mode: 2.5 ms and 5 ms frames (8–48 kHz).
- High-Resolution (HR) mode: 2.5 ms, 5 ms, and 10 ms frames at 48 kHz and
  96 kHz with 8-band spectral envelope shaping, Rice + 20-pass HR residual
  refinement (§5.8.2), and HR noise fill.
- 1–8 channels, 16/24/32-bit PCM, TNS lattice analysis/synthesis, and PLC.

Verified in `tests/lc3_plus.rs` (13/13 tests: 720 TNS roundtrips, all normal and
HR modes with >25 dB SNR, PLC, and multichannel 32-bit PCM).

## Opus (RFC 6716 / RFC 8251 / RFC 7845)

- **Unified decoder (`OpusDecoder` & `OpusMultistreamDecoder`)**:
  - Full SILK (NB/MB/WB, 10–60 ms, mono/stereo, polyphase resampling to
    8/12/16/24/48 kHz), full CELT (2.5/5/10/20 ms, NB/WB/SWB/FB, allocation,
    recursive PVQ shape, RFC 8251 §9 hybrid folding repeat, anti-collapse,
    denormalization, IMDCT, comb postfilter, de-emphasis), Hybrid mode,
    mode transitions, CELT redundancy (`RangeDecoder::shrink`), and PLC.
  - Multistream channel mapping (RFC 7845 / Appendix B, coupled + uncoupled
    streams, silent channel `255`).
- **Encoders**:
  - `CeltEncoder`: 48 kHz, 2.5/5/10/20 ms, mono/stereo, NB/WB/SWB/FB.
  - `SilkNbEncoder`: 8 kHz mono 20 ms narrowband SILK.
- **External oracle verification**:
  - **12/12 official RFC 8251 test vectors** (`testvector01..12.bit`,
    20,076/20,076 packets, **0 final-range mismatches**, all 12 **PASS**
    `opus_compare 1.6.1`).
  - **200/200 `libopus.so.0` black-box CELT encoder checks** (2.5/5/10/20 ms,
    mono & stereo, 0 final-range mismatches, 22.2–33.4 dB SNR).
  - **900/900 `libopus.so.0` SILK NB encoder checks** (18 streams, 0 final-range
    mismatches).

```sh
cargo build -p rustmpeg-audio --release --example opus_vectors --example opus_celt_encode --example opus_silk_encode
python3 scripts/check-opus-silk-encoder.py
```

Normative RFC 6716 Appendix A tables (`mode_data.rs`, `celt/decoder.rs`,
`celt/encoder.rs`) are attributed under `Apache-2.0 AND BSD-3-Clause` in
[`../THIRD_PARTY.md`](../THIRD_PARTY.md) and [`../NOTICE`](../NOTICE).

## IAMF / OAR (AOMedia IAMF v2.0)

`IamfDecoder` and `OarRenderer` implement:

- **OBU framing & codecs**: sequence headers, `Lpcm` (`ipcm`), `Flac` (`fLaC`),
  and `Opus` (`Opus`) codec configs, substream routing, sample trimming, and
  `LosslessSequenceDecoder` / `LpcmSequenceDecoder` compatibility aliases.
- **Audio elements**: single-layer and scalable multi-layer channel elements,
  DemixingInfo / ReconGain parameter definitions, and Ambisonics FOA/HOA
  (`AmbisonicsConfig::Mono` and `Projection` with Q15 demixing matrix).
- **Presentation & rendering**: `MixPresentation`, `SoundSystem`, `ParameterBlock`,
  `MixGainAnimation` (Constant / Linear / Bezier), and `OarRenderer` (BS.2051
  downmix/upmix and SN3D/ACN Ambisonics orders 0–4).
- **External oracle verification (FFmpeg n9.1)**:
  - 60 LPCM IAMF configs (180 frames exact) and 66 FLAC IAMF configs (198 frames
    exact) in `tests/iamf_obu.rs`.
  - FFmpeg n9.1 Opus IAMF mux -> `IamfDecoder` -> `OarRenderer` verified in
    `tests/iamf_oar.rs`.

```sh
cargo test -p rustmpeg-audio --test iamf_obu --test iamf_oar -- --ignored --nocapture
```

## Primary references

- [FLAC — RFC 9639](https://www.rfc-editor.org/rfc/rfc9639)
- [Opus — RFC 6716](https://www.rfc-editor.org/rfc/rfc6716) and [RFC 8251](https://www.rfc-editor.org/rfc/rfc8251)
- [Bluetooth LC3 v1.0.1](https://www.bluetooth.com/specifications/specs/low-complexity-communication-codec-1-0-1/)
- [ETSI TS 103 634 V1.6.1 (LC3plus)](https://www.etsi.org/deliver/etsi_ts/103600_103699/103634/01.06.01_60/ts_103634v010601p.pdf)
- [AOMedia IAMF specification](https://aomediacodec.github.io/iamf/)
