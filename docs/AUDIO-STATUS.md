# Audio implementation and verification status

The audio crate is not a complete stable beta. The table below identifies
verified implementation scopes separately from remaining standards coverage.

| Component | Status | Evidence |
| :-- | :-- | :-- |
| FLAC | Stable beta, bounded native and single-stream Ogg FLAC scope | [FLAC encoder and decoder verification](FLAC-ENCODER.md) |
| LPCM | Stable beta for supported interleaved formats | 128 byte-exact external comparisons |
| Bluetooth LC3 | Stable beta for the measured interoperability scope | 1,920 bidirectional comparison cases; official encoder qualification pending |
| Opus | In development | Packet framing, entropy encoder/decoder, SILK synthesis, experimental CELT primitives; full conformance not established |
| LC3plus | Planned | Separate ETSI codec extensions are not implemented |
| IAMF/OAR | Partial | LPCM configuration and payload adapter; no complete immersive presentation decoder or renderer |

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
concealment is implemented; LC3plus extensions are not.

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

## Opus

RFC 6716 sections 3 and 4.1 define the existing framing and range decoder.
Fractional bit consumption now follows section 4.1.6.2; cumulative-symbol
lookup is available for arbitrary supported totals, and invalid interval
updates leave the range state unchanged. Packed inverse CDFs terminate at
the first zero entry and reject invalid nonmonotone prefixes.

See [the Opus decoder plan](OPUS-DECODER-PLAN.md) for remaining decoder stages.
Passing entropy/framing fixtures is not proof of waveform conformance.
Full Opus stable beta requires the RFC 6716 section 6 quality and final-range
tests, CELT and hybrid mode, and a verified encoder scope.

The bounded range encoder implements interval, binary, inverse-CDF, uniform
integer, and raw-bit coding with transactional budget validation. Tests check
known short bitstreams, exhaustive small intervals, raw-tail overlap, and
randomized range-state agreement. This primitive is not an audio encoder.

CELT primitives implement signed-L1 PVQ cardinality and unranking, fine/final
energy refinement, coarse prediction with caller-supplied models, partial
allocation arithmetic, direct IMDCT, low-overlap synthesis, and de-emphasis.
Twelve tests include independent cardinality and transform checks. The complete
entropy models, bit allocation, band processing, stereo and transient handling,
packet decoding and hybrid mode are still missing.

## IAMF LPCM

The `iamf::IamfLpcmConfig` adapter implements the six-byte `ipcm` codec-specific
configuration and mono/stereo frame payload format from the IAMF specification
section 3.13.4. It validates 16/24/32-bit PCM, both byte orders, and
16/32/44.1/48/96 kHz, and rejects mismatched frame sizes. Tests cover endian
conversion, signed extremes and invalid descriptors. IAMF OBU framing, audio
elements, mix presentations, rendering and complete IAMF interoperability are
not implemented or verified.

## Primary references

- [FLAC, RFC 9639](https://www.rfc-editor.org/rfc/rfc9639)
- [Opus, RFC 6716](https://www.rfc-editor.org/rfc/rfc6716) and [updates, RFC 8251](https://www.rfc-editor.org/rfc/rfc8251)
- [Bluetooth LC3 v1.0.1](https://www.bluetooth.com/specifications/specs/low-complexity-communication-codec-1-0-1/)
- [IAMF specification](https://aomediacodec.github.io/iamf/)

New algorithms and tests in this verification cycle are independent work;
reference executables were used externally. Existing attributed tables retain
their provenance. No runtime C dependencies or external test vectors were
added to the repository.
