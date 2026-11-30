# JPEG XL (ISO/IEC 18181-1 & 18181-2)

Status: **stable for the verified feature subset (v2 decoder + clean-room encoder, CPU + `std::simd`)**. `rustmpeg-image::jxl`
provides a JPEG XL decoder and a clean-room Apache-2.0 encoder written from scratch
in safe Rust (`#![forbid(unsafe_code)]`) with `moxcms` ICCv4/CICP color management.
The AGPL-3.0 `jxl-encoder` crate is strictly excluded by license policy and was not
referenced, transcribed, or linked.

## Scope

- **Container (`ISO/IEC 18181-2`)**:
  - Auto-detection of bare codestreams (`0xFF 0x0A`) and ISO/IEC 18181-2 box
    containers (`JXL `, `ftyp`, `jxll`, `jxlc`, `jxlp`, `Exif`, `xml `, `brob`).
  - Legacy JPEG bitstream reconstruction (`jbrd`) is explicitly rejected with
    `JxlError::Unsupported` per `docs/CONCEPT.md`.
- **Headers and TOC (`ISO/IEC 18181-1` Annex D, E, F)**:
  - `SizeHeader`, `BitDepthHeader` (integer 1–31 and floating-point depths),
    `ExtraChannelInfo` (alpha, depth, spot, selection mask, black, CFA, thermal),
    `ColourEncoding` (enumerated sRGB, Linear sRGB, Display P3, Rec.2020/BT.2100 PQ,
    Rec.2020/BT.2100 HLG, DCI-P3, BT.709, plus compressed ICC stream decoding and
    encoding via `read_icc` / `decode_icc` and `write_icc` / `encode_icc`),
    `ToneMapping`, `OpsinInverseMatrix`, `AnimationHeader`, `PreviewHeader`,
    `FrameHeader`, `RestorationFilter` (Gaborish and 3-stage Edge-Preserving
    Filter), and `Toc` (single-entry and multi-group/permuted).
- **Entropy coding (`ISO/IEC 18181-1` Annex B & C)**:
  - `HybridUintConfig` (`split_exponent`, `msb_in_token`, `lsb_in_token`),
    canonical prefix histograms (simple 1..4 symbols and complex 2-level code
    lengths), 12-bit rANS with alias table and `0x130000` final state verification,
    2D LZ77 backward references with 120 `SPECIAL_DISTANCES`, and Lehmer-code
    permutations (`read_permutation`).
  - Clean-room `EntropyEncoder`: supports both `JxlEntropyMode::Prefix` and 12-bit
    rANS (`JxlEntropyMode::Ans`, with inverse alias table construction and reverse
    renormalization from `0x0013_0000`), plus 2D LZ77 hash-chain + RLE match
    finding (`lz77: true`), single-stream (`finish`), and multi-group split token
    streams (`encode_split_groups`).
- **Modular engine (`ISO/IEC 18181-1` Annex G & H)**:
  - All 14 spatial predictors (`Zero`, `West`, `North`, `AvgWestAndNorth`,
    `Select`, `Gradient`, `SelfCorrecting`, `NorthEast`, `NorthWest`, `WestWest`,
    `AvgWestAndNorthWest`, `AvgNorthAndNorthWest`, `AvgNorthAndNorthEast`,
    `AvgAll`), `WpHeader` 4-subpredictor weighted self-correcting state machine,
    MA decision trees (`MaConfig`), all 42 reversible colour transforms (`Rct`),
    `Palette` (including `DELTA_PALETTE`), and horizontal/vertical `Squeeze` with
    smooth tendency.
  - Clean-room `encode_modular_subimage_v2` supporting lossless and controlled
    near-lossless (`modular_max_error`) coding across all pixel layouts (`Gray`,
    `GrayAlpha`, `Rgb`, `Rgba`) for integer samples, lossless coding for `Float32`,
    predictors, automatic lossless `Palette` extraction (`<= 256` colors),
    multi-level Haar-like `Squeeze` decomposition, 4-context `MaConfig` adaptive
    decision trees, and YCoCg RCT (`rct_type = 6`).
- **VarDCT engine (`ISO/IEC 18181-1` Annex I & J)**:
  - `LfChannelDequantization`, `Quantizer`, `HfBlockContext`,
    `LfChannelCorrelation`, all 27 `TransformType`s (`Dct8` through `Dct256`,
    `Hornuss`, `Dct2`, `Dct4`, `Afv0..3`), `DequantMatrixSet`, `DecodedLfGroup`,
    `HfGlobal`, `HfPass`, `decode_hf_pass_group`, recursive 2D DCT/IDCT,
    chroma-from-luma (`CfL`), adaptive LF smoothing, `std::simd::f32x4` Gaborish
    deblocking, 3-stage Edge-Preserving Filter (`EPF`), hierarchical `LfFrame`
    reconstruction, and CIE 1931 XYZ + Bradford gamut-adapted XYB ↔ target RGB
    conversions (`sRGB`, `LinearSrgb`, `DisplayP3`, `Bt2020Pq`, `Bt2020Hlg`).
  - Normative Annex J synthesis features in `JxlDecoder`:
    - `Splines` (`parse_splines`, centripetal Catmull-Rom arc-length upsampling,
      32-point 1D continuous IDCT, and 2D Gaussian `erf` rendering).
    - `Noise` (`parse_noise`, `XorShift128Plus` PRNG, and 5x5 high-pass Laplacian
      convolution).
    - `Patches` reference-frame copying/blending.
  - Clean-room `encode_vardct_frame_sections_v2` supporting lossy XYB VarDCT
    encoding with `extra_precision` DC, least-squares 64x64 `CfL` (`x_from_y`,
    `b_from_y`) estimation, adaptive `Dct16`/`Dct8` varblock selection,
    activity-masked per-block `hf_mul` quantization, inverse-Gaborish
    pre-sharpening (`apply_inverse_gaborish`), EPF `sharpness` map estimation,
    12-bit rANS + LZ77 entropy coding, single- and multi-group TOC layouts, and
    lossless Modular alpha extra channels.
- **Color management (`crates/rustmpeg-image/src/cms.rs`)**:
  - Pure-Rust ICCv4 and CICP color transforms built on `moxcms` (`CmsProfile`,
    `CmsTransform`, `CmsRenderingIntent`).

## Conformance hardening (patch set 0001–0005)

The five patches applied on top of `0fde9f6` stay inside `crates/rustmpeg-image/src/jxl/`
and `crates/rustmpeg-image/tests/jxl.rs`. They add the following behaviour:

- **Bits and container**: round-to-nearest-even F16 subnormal conversion, guarded
  `BitReader` shifts and a `remaining_bits()` query, correct byte-alignment padding
  validation, `ftyp` compatible-brand checks, `jxll` ordering and allowed levels
  (`5`/`10`), forbidden inner box types inside `brob`, a required final `jxlp`
  marker, and checked non-zero/overflow-safe `JxlFrame` dimensions and lengths.
- **Headers and ICC**: normative default `upsampling2`/`upsampling4`/`upsampling8`
  weights and bounded ICC command decoding (varint, literal, shuffle, stride) with
  explicit errors instead of unchecked arithmetic.
- **Entropy and Modular**: rANS probability-sum and Lehmer-permutation validation,
  group-local final-token construction for LZ77 multi-group streams, allocation- and
  limit-checked `ModularGrid::try_new`, memory cleanup and property bounds for MA
  decision trees, and `validate_modular_bit_depth` shared by decode and encode paths.
- **VarDCT**: two-cluster `HfBlockContext` writer, guarded dequant-matrix parsing,
  per-varblock CfL from top-left tiles, normative separable 3-tap chroma upsampling
  with mirrored borders, corrected gamma transfer functions, and corrected gamut
  matrix selection for wide-gamut/HDR colour encodings.
- **Decoder and encoder**: normative 5x5 upsampling for factors 2/4/8 (four-quadrant
  kernel expansion, mirrored border, 5x5 min/max clamp), an explicit 10-stage render
  pipeline (early EC upsampling, patches, splines, colour upsampling, noise,
  `LfFrame` save, pre-CT reference save, colour transform, canvas blending, post-CT
  reference save), alpha-aware patch/frame blending with out-of-place channel
  updates, and encoder validation of frame geometry, bit depths, `Uint16` buffers,
  synthesized animation, and embedded ICC pre-transforms.

## Beta hardening and remaining limits (2026-11-29)

- Integer frames use normalized full-range storage for nominal depths 1–16;
  near-lossless error is bounded in nominal integer samples. Reversible color,
  palette and squeeze transforms are disabled for nonzero error bounds.
- `JxlBitDepth::Uint32(17..=31)` and `JxlFrame::new_u32` use exact nominal
  little-endian u32 values, not full-range u32 or normalized floats. Lossless
  Modular encoding of high-depth integers emits level-10 streams with optional
  reversible YCoCg for RGB, explicit Palette and checked explicit Squeeze;
  exact integer decoding accepts the verified inverses. Unrepresentable
  Squeeze candidates fall back to an exact representation during encoding.
  The exact decoder path preserves adjacent 31-bit values and image orientation
  without a floating-point intermediate. Conversion to RGBA8 is explicitly
  quantized; use the native frame for lossless processing.
- VarDCT writes the global Modular header even when alpha is entirely tiled,
  including odd dimensions and 256-pixel group boundaries. Invalid coefficient
  shifts and unused LF block entries fail with typed errors.
- Exact noncanonical color metadata is retained in `JxlColorEncoding::Enumerated`.
  ICC conversion errors propagate rather than silently returning unconverted
  pixels. `with_apply_icc(false)` preserves embedded ICC data for Modular images.
  Four-channel CMYK ICC profiles use the separate Black extra plane for
  perceptual sRGB rendering; original auxiliary planes remain retained.
  CMYK with XYB, associated alpha or spot compositing is not supported by this
  rendering path. Native CMYK stores CMY in the main three channels and K in
  the Black extra plane; those samples are not display RGB. The decoder's
  `decode_video_frame` rejects native CMYK instead of mislabeling it RGBA.
- `with_float_output(true)` exports reconstructed Float32 samples without integer
  quantization or clipping; exact high-depth integer streams reject this option.
  `with_render_spot_colors(false)` retains uncomposited color samples and spot
  planes. Both options are opt-in; default decoding behavior is unchanged.
  The example accepts `--float` and `--no-spot` alongside `--native`.
  Its optional metadata directory contains `manifest.tsv` with source sample
  depths, tone mapping, extra channel types, frame names and animation ticks.
  Float and native output also export the extra planes to the frame directory.
  Direct `JxlDecoder` struct literals must initialize the new fields.
- `VideoFrame` conversion uses the declared BT.709 or BT.2020 non-constant-luminance
  matrix and full/limited range for planar YUV; chroma is nearest-neighbor sampled.
  Packed RGB input is interpreted as full range. Encoding preserves supported
  color primaries and transfer functions; unknown color metadata is rejected.
  Decoding to `VideoFrame` yields full-range RGBA8, so use `JxlImage` for higher
  sample precision or exact embedded color metadata.
- Truncated animations, invalid container order, oversized metadata, entropy
  cluster indices and malformed bit-width arithmetic produce errors. Limits
  include 256 MiB of assembled container codestream, 16 MiB per retained metadata
  payload, 256 Mi samples for grids and 512 MiB of retained animation pixels.

The public API now retains image-level `extra_channel_info` and each frame's
`extra_channels` in metadata order, including the first alpha plane. These planes
contain full-resolution, oriented little-endian samples: nominal u32 for integer
depths 17–31, normalized Float32 otherwise. They are not the original coded grids.
`JxlFrame::timecode` preserves animation timecodes.
Callers constructing these public structs directly must initialize the new fields;
`JxlImage` implements `PartialEq` rather than `Eq` because spot-color metadata
contains floating-point values. Full-resolution extra planes, associated alpha
in Modular mode, and animation timecodes can be encoded and decoded. Inconsistent
duplicate alpha planes and timecode presence are rejected. Finite binary32
values, including signed zero, subnormals and extended-range samples, are supported.

The stable beta designation applies only to the verified feature subset. It is
not a claim of full ISO/IEC 18181 conformance. VarDCT associated-alpha encoding, near-lossless Modular encoding with integer
explicit extra planes, unrendered spot-color extra-plane encoding, and VarDCT
lossy encoding/decoding of `Uint32(17..=31)` are supported.
Remaining limits include nonconstant effective extra-channel upsampling factors
above 8, encoding subsampled extra planes, near-lossless encoding with floating
extra planes, nonfinite input samples, and unsupported extra-channel sample
formats. Constant finite extra planes with cumulative factors 16, 32
and 64 have internal regular-frame coverage but failed external oracle decoding;
interoperability is not established, and these experimental factors are outside
the stable beta scope. LF frames with cumulative factors above 8
remain unsupported. Exact high-depth integer decoding is currently limited to
full-canvas regular Modular replacement frames with checked RCT, explicit
Palette entries or checked explicit Squeeze steps:
mixed floating channels, first alpha deeper than the main image, crop/blend,
implicit/delta Palette entries, default Squeeze parameters, unverified overflowing
Squeeze intermediates, filters, subsampling, spot compositing, preview,
XYB/YCbCr, applied ICC,
patches, noise, splines and LF frames are rejected. High-depth lossy encoding is
unsupported. RCT inverses cover all 42 types with widened intermediates and
checked results; average variants (type modulo 7 equal to 4 or 5) reject sums
outside signed i32 because the independent decoder disagrees and full H.2 text
was not available. No silent integer wrap is accepted in this exact path.
The frame-header writer rejects unsupported crop, progressive passes and
non-replacement blending rather than silently changing their syntax; dimension
shifts, extra-channel vectors and omitted LF-reference fields are validated.

`brob` Exif/XML now uses a private independent bounded Brotli decoder implementing
RFC 7932 sections 3–10. It accepts compressed and uncompressed meta-blocks,
metadata skip blocks, canonical prefix codes, block switching, literal contexts,
context maps, backward copies and static dictionary references (all 121
transform IDs). The normative dictionary, word-size bits and transform data are
isolated under BSD-3-Clause with checksums and provenance in `THIRD_PARTY.md`;
the implementation remains independent. Compressed-only
metadata errors propagate, ordinary Exif/XML takes precedence regardless of order,
and unknown auxiliary boxes remain ignored. Bounds: 32 MiB compressed input,
16 MiB decoded XML, 16 MiB + 4 bytes decoded Exif before offset removal,
16,384 meta-blocks, 65,536 prefix trees and 65,536 zero-output dictionary
commands. No external dependency is linked.
Legacy JPEG reconstruction remains explicitly out of scope. Independent coverage
of all ICC, orientation, blending, progressive and extra-channel combinations is
incomplete.

## API

```rust
use rustmpeg_image::{
    JxlConfig, JxlDecoder, JxlEncoder, JxlFrame, JxlImage, JxlPixelLayout,
};

let frame = JxlFrame::new_u8(64, 64, JxlPixelLayout::Rgba, vec![128u8; 64 * 64 * 4])?;
let image = JxlImage::from_single_frame(frame);

// High-compression v2 Lossless Modular encode + decode (rANS + LZ77 + Palette + MA tree)
let jxl_bytes = JxlEncoder::new(JxlConfig::lossless_v2()).encode(&image)?;
let decoded = JxlDecoder::new().decode(&jxl_bytes)?;

// Full v2 Lossy VarDCT encode + VideoFrame decode (rANS + CfL + Dct16/Dct8 + Gaborish + EPF)
let lossy_bytes = JxlEncoder::new(JxlConfig::lossy_v2(90.0)).encode(&image)?;
let video_frame = JxlDecoder::new().decode_video_frame(&lossy_bytes)?;
# Ok::<(), rustmpeg_image::JxlError>(())
```

## Implementation

`crates/rustmpeg-image/src/`:

```text
src/
  lib.rs            crate root (#![forbid(unsafe_code)], #![feature(portable_simd)])
  cms.rs            pure-Rust ICCv4 / CICP color management via moxcms
  jxl/
    mod.rs          public types (JxlImage, JxlFrame, JxlConfig, JxlEntropyMode, JxlError)
    bits.rs         LSB-first BitReader and BitWriter (U32, U64, F16, Enum, Name)
    brotli.rs       RFC 7932 Brotli decoder for compressed brob metadata boxes
    brotli_data/    RFC 7932 normative static dictionary/transforms + LICENSE
    container.rs    ISO/IEC 18181-2 container parser/writer and jbrd rejection
    entropy.rs      HybridUint, PrefixHistogram, 12-bit rANS decoder/encoder, 2D LZ77
    headers.rs      ImageHeader, ColourEncoding, read_icc/write_icc, FrameHeader, Toc
    modular.rs      14 predictors, SelfCorrecting, MaConfig, Rct/Palette/Squeeze, v2 encoder
    vardct.rs       27 TransformTypes, DequantMatrixSet, 2D DCT/IDCT, XYB/gamut, Gaborish/EPF, v2 encoder
    decoder.rs      JxlDecoder (canvas blending, patches, splines, noise, LfFrame, orientation, ICC)
    encoder.rs      JxlEncoder (v1 & v2 ModularLossless and VarDctLossy)
```

## Verification (historical patch set 0001–0005)

- `crates/rustmpeg-image/tests/jxl.rs` and module unit tests (26 JXL tests: 13
  integration + 13 unit; `cargo test -p rustmpeg-image` runs 52 tests total, including
  11 OpenEXR integration tests):
  - Bit-exact round-trip for `ModularLossless` (v1 and v2) across `Gray`,
    `GrayAlpha`, `Rgb`, and `Rgba` layouts, all spatial predictors, 12-bit rANS,
    2D LZ77, automatic `Palette`, `Squeeze`, 4-context `MaConfig` tree, controlled
    near-lossless (`modular_max_error`), 8-bit, 16-bit, and 32-bit float depths,
    single-group and multi-group (`300x280`) frames, ISO/IEC 18181-2 container
    boxes (`Exif`, `xml `), multi-frame animation, and `VideoFrame` conversion.
  - Lossy `VarDctLossy` (v1 and v2) round-trip on single-group (`64x64` RGBA with
    lossless Modular alpha) and multi-group (`272x264` RGB) frames, wide-gamut/HDR
    encodings (`DisplayP3`, `Bt2020Pq`, `Bt2020Hlg`), and embedded Annex E ICC
    profiles (`JxlColorEncoding::Icc`).
  - Pixel-by-pixel verification against the standalone `jxl-oxide 0.12.6`
    reference decoder across all conformance vectors and encoder outputs:
    - `lossless_alpha.jxl` (`1,085,280` samples): `max_diff = 0`, `MAE = 0.000000`, `exact = 100.00%`
    - `lossless_modular.jxl` (`813,960` samples): `max_diff = 0`, `MAE = 0.000000`, `exact = 100.00%`
    - `official_blending_cropped_traffic_light.jxl` (`16,000` samples): `max_diff = 0`, `MAE = 0.000000`, `exact = 100.00%`
    - `official_container_extended_size.jxl` (`192` samples): `max_diff = 0`, `MAE = 0.000000`, `exact = 100.00%`
    - `official_pq_gradient.jxl` (`69,632` samples): `max_diff = 0`, `MAE = 0.000000`, `exact = 100.00%`
    - `official_splines.jxl` (`12,582,912` samples): `max_diff = 0`, `MAE = 0.000000`, `exact = 100.00%`
    - `animation_lossy.jxl` (`25,200` samples): `max_diff = 1`, `MAE = 0.001786`, `exact = 99.82%`
    - `lossy_vardct_d1.jxl` (`813,960` samples): `max_diff = 1`, `MAE = 0.007513`, `exact = 99.25%`
    - `out_lossless_v2.jxl` (`16,384` samples): `max_diff = 0`, `MAE = 0.000000`, `exact = 100.00%` (39.4% smaller than v1)
    - `out_lossy_v2.jxl` (`16,384` samples): `max_diff = 1`, `MAE = 0.004639`, `exact = 99.54%` (26.7% smaller than v1)
  - New regression tests from patch 0005:
    `container_jxlp_missing_final_marker_and_brob_forbidden_inner_rejected`,
    `vardct_wide_gamut_grayscale_and_16bit_precision_roundtrip`,
    `modular_odd_dimensions_and_gray_alpha_palette_roundtrip`, and
    `adversarial_malformed_bitstreams_never_panic`.

### Gates run for the patch set

All commands were run on branch `jxl-patches-verify` after the five patches were
applied; each exit code was captured, not inferred.

| Command | Result |
| :-- | :-- |
| `cargo fmt --all -- --check` | First run failed on five formatting hunks; `cargo fmt --all` was applied (patched files only), then the recheck exited `0`. |
| `cargo clippy -p rustmpeg-image --all-targets -- -D warnings` | Exit `0`. Two Cargo manifest warnings only (`homepage`/`readme` unused workspace fields), no Rust warnings. |
| `cargo test -p rustmpeg-image` | Exit `0`: 28 unit + 11 EXR integration + 13 JXL integration + 0 doc tests, 0 failed. |
| `cargo test --workspace` | Exit `0`: all workspace test binaries passed; 13 AV2 oracle tests remain `ignored` by design, 0 failed. |
| `python3 scripts/check-licenses.py` | Exit `0`: `license audit: OK (all packages permissive, no copyleft)`; 202 Rust sources checked. |

### Black-box check against installed `cjxl` / `djxl`

Tools: `cjxl` and `djxl` v0.13.0 `5a7da834` from `/usr/bin`. Inputs were generated
under `/tmp/opencode/jxl-oracle/`; the decoder and encoder were exercised through the
existing `jxl_decode` / `jxl_encode` examples. No case was skipped.

| Direction and command | Measured result |
| :-- | :-- |
| `cjxl rgb64.ppm rgb64_lossless.jxl -d 0 -e 3`, then `cargo run --quiet --example jxl_decode -- rgb64_lossless.jxl our_decode.raw`, then RGB sample comparison | `max_diff = 0`, 0/12,288 samples differ (64x64 RGB gradient). |
| Same with `rgb_odd.ppm` (257x129), decoded to `our_decode_odd.raw` | `max_diff = 0`, 0/99,459 samples differ (odd dimensions). |
| Same with `noise128.ppm` (128x128 deterministic noise), decoded to `our_noise.raw` | `max_diff = 0`, 0/49,152 samples differ (entropy stress). |
| `cjxl rgb16.png rgb16_lossless.jxl -d 0 -e 3` (48x48, 16-bit RGB PNG), decoded to `our_rgb16.raw` | `cmp` against the expected little-endian `u16` bytes: byte-exact (13,824 bytes). |

| Direction and command | Measured result |
| :-- | :-- |
| `cargo run --quiet --example jxl_encode -- our_lossless.jxl our_lossy.jxl`, then `djxl our_lossless.jxl djxl_our_lossless.ppm`, then PPM comparison | `max_diff = 0`, 0/12,288 samples differ against the encoder's known synthetic 64x64 RGBA gradient (alpha excluded from the PPM). |
| `djxl our_lossy.jxl djxl_our_lossy.ppm`, then PPM comparison | `max_diff = 22` of 255, 5,517/12,288 samples differ. Lossy measurement only; not claimed byte-exact. |

These are black-box comparisons of observable pixels, not a claim of full ISO/IEC
18181 conformance; no new dependency, `unsafe`, or C build step was introduced.

## Stable beta verification (2026-11-29)

Using the pinned nightly toolchain (Cargo and rustc resolved from `~/.cargo/bin`):

| Command | Observed result |
| :-- | :-- |
| `cargo check --workspace` | Exit 0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | Exit 0; existing Cargo manifest warnings remain |
| `cargo test --workspace` | Exit 0; 872 passed, 0 failed, 13 existing ignored AV2 tests |
| JPEG XL scoped tests | Exit 0; 42 unit and 32 integration tests (74 total) |
| `cargo fmt --all -- --check` | Exit 0 |
| `python3 scripts/check-licenses.py` | Exit 0; 138 packages, 205 SPDX headers, three RFC 7932 data hashes checked |

Independent black-box tests used installed `cjxl` and `djxl` v0.13.0
(`5a7da834`) and the `jxl_decode`/`jxl_encode` examples. Synthetic data was
generated locally; no external implementation source or test files were imported.

- Lossless: 32/32 byte-exact cases across eight grayscale/RGB/RGBA, odd-sized,
  palette, noise, gradient and 16-bit images with `cjxl -d 0 -e {1,3,7,9}`.
- Lossy: 42/42 cases decoded with the same output length and maximum absolute
  difference at most 1/255 against `djxl` PAM output. Seven 8-bit images (1x1,
  1x259, 259x1, 35x49 RGBA, 71x53 palette, 95x73 noise, 301x273 smooth RGB)
  were encoded using `cjxl -d {0.5,1,3} -e {3,7} --num_threads=1`.
  The largest per-image mean absolute difference was 0.277992/255.
- A separate 37x29 RGB and RGBA lossless comparison was byte-exact (3219 and
  4292 bytes); RGBA lossy `-d 1 -e 3 --resampling=2 --ec_resampling=4` had
  maximum difference 1/255 and mean 0.226235/255, including alpha.
- Our own lossless 64x64 encoder output decoded by `djxl` to PPM matched all
  12288 RGB bytes. Alpha is not represented by that comparison.

Reproducible release gate: `python3 scripts/check-jxl-oracle.py` (requires the
pinned Rust toolchain and `cjxl`/`djxl`; optional `brotli`; no Python dependencies). The script
builds the examples, generates its own fixtures and fails on any mismatch.
The final BT.709 fix was followed by a successful rerun of all 147 comparisons
on v0.13.0 (`5a7da834`) with `brotli` 1.2.1 installed: 44 byte-exact integer lossless
cases (including 16-bit RGB), six bit-exact binary32 lossless cases (including
subnormals and extended-range HDR), 69 lossy cases with maximum difference 1/255
(including progressive AC/DC, resampling 2/4, and 255/256/257 group boundaries),
8 encoder-to-oracle cases for RGBA at 1x1, 257x3, 3x257 and 273x265,
six nominal integer fixtures at depths 17/20/24/25/30/31 with exact internal
u32 samples and exact normalized Float32 output from the external decoder,
seven byte-exact `brob` cases (Exif/XML at qualities 0/1/3/5/9/11 and a
dictionary-dependent XML fixture), and seven retained-vector frame comparisons.
The latter compare the existing extended-size container (exact RGB), PQ
gradient (exact u16), spline rendering (maximum difference 1/255), and four
cropped/blended animation frames (exact RGBA). These are existing in-tree
fixtures, not newly imported third-party data.
The external PFM comparison cannot prove nominal integer adjacency above 24 bits;
the internal tests cover all 17–31 depths, adjacent values and multigroup data.
Encoder alpha was byte-exact in every case. The independently generated
273x265 RGBA v1/v2 lossy and v2 lossless streams also passed the same comparison
with `djxl` (maximum difference 1/255 for lossy color, zero for alpha and
lossless samples).

The generated extra-plane/associated-alpha/timecode animation fixture from
`tests/jxl_extended.rs` was also decoded by `djxl --output_extra_channels
--output_frames` to PFM: both frames, grayscale, depth, alpha and thermal
planes matched the expected normalized samples. `jxlinfo -v` confirmed the
channel names/types/depths, alpha association, timing and both timecodes.
The same oracle rejected the generated constant cumulative-factor 16/32/64
fixtures, including after wrapping with `jxll=10`; those cases have internal regression coverage only and are not
independently verified as interoperable. A subsequent 156-case level-10 matrix
varied color and raw extra-channel factors 1/2/4/8, dimension shifts 0–6 and
alpha/depth channel types. `djxl` accepted all 60 effective-factor <=8 fixtures
with exact constant samples in both planes, and rejected all 96 effective-factor
16/32/64 fixtures. The 60 accepted cases have internal regression coverage in
`tests/jxl_upsampling.rs`. Full normative K.2 was not lawfully accessible to the
agents; oracle rejection is not proof of normative invalidity.

Separate Brotli black-box validation using `brotli` 1.2.1 after dictionary
integration passed the original 54 streams plus an Exif fixture (55/55 exact)
and an expanded 253/253 valid streams spanning qualities 0/1/3/5/9/11,
windows 10/16/24, and lengths up to 1048577 bytes. Among 430 mutated streams,
200 were accepted by both decoders and byte-exact, 230 rejected by both; no
discrepancies. The module tests exercised 3072 malformed inputs and 5082
dictionary length/index-boundary/transform combinations. The extraction script
`scripts/extract-brotli-rfc7932.py` regenerates the three normative data files
from a local, hash-verified RFC text; the license audit checks all three hashes.

Independent high-depth RCT checks used generated 513x257 RGB images at 17, 24
and 31 bits (395523 samples each) with YCoCg. All 17/24-bit integers were
recovered exactly from the oracle PFM; all 31-bit samples matched normalized
Float32. Among 84 separate fixtures for 42 RCT types at depths 24 and 31, all
42 recovered exact 24-bit integers and 30/42 matched normalized 31-bit Float32.
The remaining 12 average-variant cases disagreed on overflowing intermediate
sums and are explicitly rejected. Internal tests verify exact nominal integer
reconstruction and checked overflow independently of Float32 export precision.

Independent high-depth Palette/Squeeze verification covered 12 generated
fixtures across 17/24/31 bits and dimensions 67x33 and 513x257. All six
explicit Palette fixtures and four full-range 17/24-bit Squeeze fixtures matched
the external oracle (nominal integers recovered exactly at 17/24 bits). Two
31-bit Squeeze fixtures restricted to samples <=2^27-1 matched normalized
Float32 for all 402156 samples. Full-range 31-bit Squeeze mismatched at sharp
discontinuities before the new arithmetic gates; the old stream now fails
explicitly and the encoder falls back without losing precision. Implicit/delta
Palette and default Squeeze remain gated without the full H.3/H.4 semantics.

The process-isolated mutation gate, `python3 scripts/check-jxl-robustness.py`,
requires POSIX resource limits and generates eleven local seed streams when
Brotli is installed, including 31-bit integer and compressed-metadata fixtures
with and without dictionary references. It uses a 2048 MiB address-space limit
and 5-second per-case timeout.
The preceding beta-candidate checkpoint passed 16384 release mutations (seed 18187; 890
decoded, 15494 typed errors) and 16384 debug mutations (seed 18188; 874
decoded, 15510 typed errors).
No panic, abort, unexpected exit or timeout occurred. This is deterministic
mutation testing, not exhaustive coverage-guided or long-duration fuzzing.
The multi-group resampling fix passed 512 additional release mutations (seed
18189) and 512 debug mutations (seed 18190) of the independently accepted
767x767 regression stream: all returned typed errors. Use the repeatable
`--seed-file` option to target an existing valid local stream.

The observed comparisons cover the listed cases only. Full profile conformance,
exhaustive independent coverage and long-duration fuzzing are not established.

### External ISO/IEC 18181-3 corpus differential testing

The official JPEG XL project corpus is linked by the JPEG committee at
<https://jpeg.org/jpegxl/software.html>. The separately obtained
`libjxl/conformance` revision `b1d0f990b03e57bf6d137c365cd5dc8b470b9191`
contains 40 case entries (27 unique input streams and 13 aliases). Only input
streams, descriptors and selected reference arrays were downloaded into a scratch
directory; no external test media or implementation source is added to this
repository. The independent runner measures visible-frame differences against
`djxl` and optionally checks hash-verified official numeric reference limits.

```sh
cargo build --release -p rustmpeg-image --example jxl_decode
python3 scripts/check-jxl-conformance.py /path/to/conformance/testcases \
  --revision b1d0f990b03e57bf6d137c365cd5dc8b470b9191 \
  --report /tmp/jxl-conformance.json \
  --cmyk-srgb-icc /usr/share/ghostscript/iccprofiles/srgb.icc
```

To also check the official numeric limits, obtain the `reference_image.npy`
and `reference.icc` objects named in each external `test.json` manifest. The
public corpus object store is `https://storage.googleapis.com/jxl-conformance/objects/`
followed by the manifest SHA-256. Keep these files outside this repository,
under their corresponding case directories, and add `--reference-arrays` to
the command above. The runner checks the hashes before reading the arrays.
It verifies header and frame metadata and original embedded ICC hashes;
enumerated color profiles are distinguished from embedded ICC byte streams.

The initial release run decoded 33 entries, excluded six `jbrd` entries per
architecture policy, and rejected one CMYK entry. All decoded frame counts
matched. Among 22 unique compared inputs (163 frames, 140844231 samples),
seven were exact, twelve had maximum storage-sample error <=1, and three
required further investigation: `blendmodes` (16/65535), `progressive`
(140/255) and `spot` (268/65535). Associated/mixed-depth alpha was not compared
because PAM equivalence was not established. These are differential results,
not the official ISO peak/RMS acceptance procedure.

The `progressive` discrepancy was independently reproduced in the original
BT.709 profile as well as sRGB (maximum 128/255 and 140/255 respectively).
The embedded ICC SHA-256 matched the corpus and oracle, and raw HF multipliers
were in 2..6, ruling out the suspected multiplier clamp. The stream combines a
Modular reference-only frame, a Modular LF frame, patches, two progressive
VarDCT passes, Gaborish and EPF3. Large errors occur across several transform
types, not just one. The subsequent investigation localized the discrepancy to
the second LF-group row: Modular pass-group indexing used display dimensions
instead of coded sample dimensions. Correcting the row stride reduced the
maximum sRGB error to 1/255 across 32,967,168 samples (MAE 0.242400/255,
RMS 0.492341/255). A generated 767x767 resampled Modular regression independently
passes `djxl`, and fails with `UnexpectedEof` when only the old indexing is
restored. Missing or undersized VarDCT LF references now fail explicitly.

The float reference comparison also exposed an error on `bike` and `bike_5`
that was hidden by integer clipping. The BT.709 OETF used an odd extension of
the positive power branch for negative reconstructed samples instead of the
linear branch. Both the forward and inverse transforms now extend the linear
branch to negative values. The rebuilt release decoder reduced the peak error
from 0.246590 to 0.000248298 and the maximum channel RMS to 6.287e-7;
both level-5 and level-10 manifest limits pass. A unit test covers negative,
linear positive and nonlinear positive samples in both directions.

The subsequent CMYK fix decoded `cmyk_layers` successfully. A dedicated rerun
with `--case cmyk_layers` compared native CMY+A+K against djxl (maximum errors
1/1/1/0/1), and sRGB display output against ImageMagick's independent ICC
conversion using the Ghostscript sRGB profile: maximum 6/255, mean absolute
error 0.013853/255 over RGBA, exact alpha. The target profiles and numerical
CMS engines can differ slightly. Native decoding and display conversion are
separate checks; `djxl` PAM retained CMYK even with an sRGB request.

The integrated release rerun decoded all 34 in-scope case entries (24 unique
streams); six entries (three unique streams) were excluded for `jbrd`. All
decoded frame counts matched. Seven unique inputs were exact, 16 differed
numerically, and one associated/mixed-depth alpha case was not comparable.
The compared set contains 164 frames and 141892807 samples. The runner exits
nonzero for the remaining incomparable case in that historical run.

After the coded-grid fix and float alpha comparison, the integrated release
rerun passed all 34 in-scope entries (24 distinct streams), with matching
visible frame counts. Seven entries were exact and 27 differed numerically;
all were comparable. Across distinct streams, 165 frames and 146,087,111
samples were compared. The three remaining integer-storage differences above
one sample are `blendmodes`, `cmyk_layers` and `spot`; see the independent
reference and color conversion checks below.

The updated runner supports `--reference-arrays`, verifying manifest SHA-256
hashes and comparing unclipped float color and extra planes in an established
reference profile. Associated/mixed-depth alpha is also comparable against
`djxl` float output. Selected official numeric comparisons passed:

| Case | Maximum peak error | Maximum RMS error | Manifest peak / RMS limits |
| :-- | --: | --: | :-- |
| `alpha_premultiplied` | 2.444e-6 | 2.049e-7 | 3.815e-6 / 3.815e-6 |
| `blendmodes` | 1.907e-6 | 2.096e-7 | 0.0001 / 0.004 |
| `blendmodes_5` | 1.907e-6 | 2.096e-7 | manifest limits |
| `progressive` | 2.097e-5 | 4.199e-7 | 0.02 / 0.0001 |
| `spot` | 5.960e-8 | 7.999e-10 | 3.815e-6 / 3.815e-6 |

Spot comparisons use unrendered color and all auxiliary planes. An independent
rendered-native float comparison against `djxl` in the exact embedded ICC
profile has maximum RGB error 1.1921e-7 and exact alpha; the rendered sRGB
differential remains a separate CMS comparison. Generated grayscale VarDCT ICC
interoperability checks in both directions (four gamma profiles and a custom
257-entry grayscale TRC) matched the independent sRGB gray output within 1/255
and verified retention of embedded profiles. These numeric checks do not
constitute full ISO/IEC 18181-3 conformance.

The final integrated release run after both reconstruction and BT.709 fixes
completed with exit 0: all 34 in-scope entries (24 distinct input streams)
decoded, all 34 matched manifest metadata and frame counts, and all 33 entries
with supplied reference arrays passed their per-frame, per-channel peak and
RMS limits, including auxiliary planes. The remaining entry,
`mul_no_extra_channels`, supplies no numeric reference hash; its 192 Float32
samples matched `djxl` exactly in a verified matching reference profile.
Nine embedded original ICC hashes matched; four enumerated original profiles
had no embedded byte stream, and the independently generated oracle profiles
matched the corresponding manifest hashes. The other 21 entries specify no
original ICC. Six `jbrd` entries remain excluded. The release example binary
used for this gate had SHA-256
`134f8d5c5caac7805bdc1252b3156c27a86abe8ee86ac23a349c2af0db6d355e`.

The first stable beta gate for this documented subset consists of the five
workspace checks, synthetic encoder/decoder interoperability matrix, the
external corpus metadata and numeric checks above, and the recorded malformed
input regressions and mutation campaigns. Unverified feature combinations and
explicit exclusions listed under Scope are outside this designation. This is a
codec implementation milestone, not a workspace package version change or an
ISO certification.

Provenance review note: during the decoder audit, a search for Annex F.2
incidentally displayed a third-party implementation snippet. The agent reported
that it did not open or use that source; no snippet was transcribed or imported.
The change was derived from the format specification and independently tested.
Subsequent searches for F.2/K.2 again surfaced implementation-documentation
snippets; these were not opened or used to derive code. Reviewer assessment is
required before any broader clean-room provenance claim.
