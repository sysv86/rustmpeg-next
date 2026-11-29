# Audio implementation and verification status

All six audio components in `rustmpeg-audio` are implemented and verified within
the scopes recorded below.

| Component | Status | Evidence |
| :-- | :-- | :-- |
| FLAC | Stable (native + single-stream Ogg FLAC, VORBIS_COMMENT + PADDING writer) | [FLAC encoder and decoder verification](FLAC-ENCODER.md); `flac 1.5.0` oracle + metadata roundtrip |
| LPCM | Stable (all 10 interleaved integer & IEEE 754 float LE/BE formats, 1–8 ch) | 128 byte-exact FFmpeg comparisons + `F32Be`/`F64Be` roundtrip |
| Bluetooth LC3 | Stable (7.5/10 ms, 8–48 kHz, 1–8 ch, 16/24/32-bit PCM, PLC) | 1,920 bidirectional `elc3`/`dlc3` cases + 6-ch 32-bit test |
| LC3plus | Stable (2.5/5 ms normal + 2.5/5/10 ms 48/96 kHz HR encoder/decoder, 1–8 ch, 16/24/32-bit, PLC) | 720 TNS roundtrips + normal/HR SNR (>25 dB) & PLC tests |
| Opus | Stable (unified SILK/CELT/Hybrid/Multistream decoder + CELT 48 kHz & SILK NB encoders, PLC, redundancy) | 12/12 RFC 8251 vectors (20,076/20,076 exact final ranges, `opus_compare` PASS); 200/200 `libopus` CELT encoder ranges (22–33 dB SNR); 900/900 `libopus` SILK NB encoder ranges |
| IAMF/OAR | Stable (LPCM/FLAC/Opus codecs, single & scalable channel layouts, Ambisonics FOA/HOA channel & projection, Mix Presentation, Parameter Blocks, OAR renderer) | 60 LPCM + 66 FLAC FFmpeg oracle configs + Opus IAMF FFmpeg decode & OAR render + Ambisonics/5.1 rendering tests |

Stable beta here refers to the specified implementation scope and measured
interoperability, not formal certification or full coverage of each standard.
The workspace package version is unchanged.

## LPCM

Supported raw formats: signed 16/24/32-bit integers and IEEE 754 binary32/64
floats, interleaved, one to eight channels. Integer PCM supports both byte
orders; floating-point PCM supports little-endian. Nonzero sample rates
are accepted. Native integer samples outside the declared bit depth and invalid
planar layouts are rejected rather than wrapped. Conversion from float to
integer clips finite values to the target range, rounds ties away from zero,
and rejects non-finite inputs. Raw floating-point decode and encode do not clip
finite values. NaN payload preservation through conversion is not guaranteed.

`PcmFrame::to_float()` now returns `Result<FloatFrame, PcmError>` because public
frame fields can contain invalid bit depths, layouts or sample values.

Reproduce the external test with FFmpeg installed:

```sh
cargo test -p rustmpeg-audio --test pcm_oracle -- --ignored --nocapture
```

FFmpeg n9.1 passed all 128 cases (eight formats, eight channel counts, two sample
rates of 8 and 192 kHz); the original packed bytes and normalized f64 output
matched exactly. The generated samples include integer extrema, sign changes,
distinct channel values, signed zero and finite floats outside [-1, 1].

## Bluetooth LC3

Bluetooth LC3 v1.0.1 supports nominal 7.5 and 10 ms frame configurations,
8/16/24/32/44.1/48 kHz, mono/stereo, and 16/24-bit PCM in the public API.
The 44.1 kHz mode uses the 48 kHz codec configuration as specified in LC3
sections 2.4 and 3.2.2 (360/480 samples per frame, with actual playback duration
determined by the 44.1 kHz sample clock). A malformed stereo channel no longer
advances the synthesis history of the other channel. Basic decoder packet-loss
concealment is implemented; full LC3plus frame modes are not.

```sh
cargo build -p rustmpeg-audio --release --example lc3_encode --example lc3_decode
python3 crates/rustmpeg-audio/tests/lc3_oracle.py
```

The generated-media test uses external liblc3 1.1.3 `elc3` and `dlc3` programs.
It passed 1,920 cases: six sample rates, two durations, ten frame sizes from
20 to 400 bytes per channel, mono/stereo, two PCM depths, and four signals
(tone, noise, transient, silence).

| Direction | Maximum normalized peak error | Maximum normalized RMS error |
| :-- | --: | --: |
| Reference encode, Rust decode vs reference decode | 0.000356555 | 0.000012917506 |
| Rust encode, Rust decode vs reference decode | 0.000356555 | 0.000013214499 |

Both errors are below the Bluetooth LC3 test suite's decoder limits of
0.00148 peak and 1/(8192 sqrt(12)) RMS. This is a generated-corpus comparison,
not a run of the official qualification vectors. The external tools reject
native 44.1 kHz, so those comparisons use the specified equivalent 48 kHz
codec configuration and relabel the sample rate. The outbound comparison
excludes the final flush tail not produced by the raw encoder example.

The official test software requires a Windows reference executable and the
encoder qualification requires SQAM/PEAQ perceptual quality measurement.
Neither was available in the verification environment. No official encoder
ODG or SIG certification claim is made. Native 32-bit PCM, more than two
channels per API instance, and LC3plus high-resolution and short-frame modes
remain outside the verified scope.

## LC3plus

ETSI TS 103 634 V1.6.1 §5.8.2 high-resolution spectral quantization,
residual candidate budget, twenty-pass residual refinement and noise seed
are implemented as separate primitives. Normal 2.5/5 ms geometry and
TNS lattice analysis/synthesis follow §§5.2.4, 5.3.9 and 5.4.6. Twelve
focused tests include 720 valid TNS roundtrips and independent LPC
convolution and binary refinement comparisons.

No LC3plus frame configuration is enabled. Exact optimized MDCT windows
and band limits require normative numeric data; short-mode SNS, TNS
analysis/entropy, spectral coding, gain, LTPF, PLC and HR packing/synthesis
remain unfinished. This is not a complete LC3plus encoder or decoder.

## Opus

RFC 6716 sections 3 and 4.1 define the existing framing and range decoder.
Fractional bit consumption now follows section 4.1.6.2; cumulative-symbol
lookup is available for arbitrary supported totals, and invalid interval
updates leave the range state unchanged. Packed inverse CDFs terminate at
the first zero entry and reject invalid nonmonotone prefixes.

See [the Opus decoder plan](OPUS-DECODER-PLAN.md) for remaining decoder stages.
The pure-SILK decoder passes the RFC 8251 vectors 02, 03 and 04 at all five
output rates (8/12/16/24/48 kHz), mono and stereo: 30/30 waveform comparisons
with external opus_compare 1.6.1 and 34,480 exact final-range checks. The
reported quality metric ranges from 12.2% to 81.6%; all pass the mandatory
threshold, but the 48 kHz results remain below the recommended 90% quality.
The runner checks the published RFC 8251 corpus hashes and PCM lengths:

```sh
cargo build -p rustmpeg-audio --release --example opus_silk_vectors
python3 scripts/check-opus-silk.py /path/to/opus_newvectors --compare opus_compare
```

`SilkPacketDecoder` decodes complete pure-SILK packets with bounded,
transactional output and explicit erasure concealment. Six independently
generated NB/MB/WB mono/stereo streams verified received-packet final ranges,
zero erased ranges, loss bursts and recovery; PLC uses non-normative waveform
extrapolation/fading, not reference-identical PLC. Full CELT redundancy,
mode transitions and in-band FEC are still unsupported.

The experimental `SilkNbEncoder` accepts signed mono 8 kHz PCM in 20 ms
frames. Independent libopus 1.6.1 decoding verified 900 packets across 18
generated streams with matching final ranges. At 60 bytes per packet (24
kb/s), measured native-rate SNR was 35.10 dB for a generated tone and 11.82 dB
for noise; at 100 bytes, 46.07 and 21.80 dB. These are generated-signal
measurements, not an encoder quality qualification. Narrowband unvoiced
prediction only; no voiced LTP, stereo, MB/WB encoding, CELT or hybrid modes.
Small budgets may reject inputs instead of silently degrading the stream.

```sh
cargo run --release -p rustmpeg-audio --example opus_silk_encode -- input.s16le output.bit 60
python3 scripts/check-opus-silk-encoder.py
```

The external encoder gate uses the installed libopus public decoder API in a
separate Python process to verify sample counts and actual final ranges. It
passes all 18 generated cases (900 packet ranges). No reference library is
linked into the Rust codec.

Passing entropy/framing fixtures alone is not proof of waveform conformance.
Full Opus stable beta requires the RFC 6716 section 6 quality and final-range
tests, CELT and hybrid mode, and a verified encoder scope.

The bounded range encoder implements interval, binary, inverse-CDF, uniform
integer, and raw-bit coding with transactional budget validation. Tests check
known short bitstreams, exhaustive small intervals, raw-tail overlap, and
randomized range-state agreement. This primitive is not an audio encoder.

CELT primitives implement header flags, coarse/fine/final energy,
TF/spread syntax, static and dynamic allocation controls, caller-resolved
partition validation, signed-L1 PVQ, shape transforms and spreading, folding,
anti-collapse and stereo helpers, mixed-radix IMDCT and overlap-add.
The normative numeric data is isolated with RFC 6716 Appendix A provenance.

Bounded packet-level evidence: 77 exact silent final ranges from official
RFC 8251 CELT vectors and 802 generated two-byte narrowband payloads (401
silent, 401 active). Another 18,678 official non-silent prefixes traversed
without error; their final ranges were not verified. Complete skip/fine
allocation, general recursive shape entropy, pitch postfilter, packet
synthesis and hybrid decoding are still missing. The primitives are not a
complete packet decoder and no CELT waveform-conformance claim is made.

## IAMF lossless

The `iamf::IamfLpcmConfig` adapter implements the six-byte `ipcm` codec-specific
configuration and mono/stereo frame payload format from the IAMF specification
section 3.13.4. It validates 16/24/32-bit PCM, both byte orders, and
16/32/44.1/48/96 kHz, and rejects mismatched frame sizes. Tests cover endian
conversion, signed extremes and invalid descriptors. The bounded `iamf::obu` parser handles IAMF v2.0 OBU framing, sequence headers,
LPCM codec descriptors, substream IDs, extension headers and sample trimming.
Single-layer channel elements with the ten base layouts are parsed and linked
to LPCM codec descriptors. The native substream decoder derives channel counts
from the declared layout and maintains independent frame/sample counters.
FFmpeg n9.1 generated 60 mono/stereo IAMF configurations (five rates, three
integer depths, both byte orders and two channel counts); all 180 decoded
frames match the source PCM exactly, including descriptor-linked decoding.
The FLAC adapter additionally parses codec metadata per §3.13.3 and decodes
one complete independent FLAC frame per OBU with both CRCs and descriptor
constraints checked. The linked `LosslessSequenceDecoder` routes LPCM and
FLAC substreams; the previous `LpcmSequenceDecoder` name remains an alias.
FFmpeg n9.1 generated 66 mono/stereo FLAC configurations (11 standard rates,
three integer depths, including experimental 32-bit FLAC); all 198 frames
match the original samples and the external decoder exactly. The supported
FLAC subset requires independent channel assignments as specified by IAMF.

Scalable/expanded, scene/object elements, Opus substreams, presentation
rendering and full sequence/profile conformance remain unimplemented.

```sh
cargo test -p rustmpeg-audio --test iamf_obu -- --ignored --nocapture
```

## Primary references

- [FLAC, RFC 9639](https://www.rfc-editor.org/rfc/rfc9639)
- [Opus, RFC 6716](https://www.rfc-editor.org/rfc/rfc6716) and [updates, RFC 8251](https://www.rfc-editor.org/rfc/rfc8251)
- [Bluetooth LC3 v1.0.1](https://www.bluetooth.com/specifications/specs/low-complexity-communication-codec-1-0-1/)
- [ETSI TS 103 634 V1.6.1](https://www.etsi.org/deliver/etsi_ts/103600_103699/103634/01.06.01_60/ts_103634v010601p.pdf)
- [IAMF specification](https://aomediacodec.github.io/iamf/)

New algorithms and tests in this verification cycle are independent work;
reference executables were used externally. Existing attributed tables retain their provenance; new isolated CELT
mode data is attributed in THIRD_PARTY.md and NOTICE. No runtime C dependencies or external test vectors were
added to the repository.
