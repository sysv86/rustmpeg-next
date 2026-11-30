# NOTES — codec progress

Last updated: 2026-11-30.

Status legend: **done** / **partial** / **in progress** / **not started**.

## rustmpeg-core

Status: **done** — foundational crate implemented from scratch.

- `no_std` + `alloc`, runtime-agnostic, `#![forbid(unsafe_code)]`; no `tokio` or
  `bytes` dependency.
- `Buffer`: immutable `Arc<[u8]>` plus a visible range; `slice`, `split_off`,
  `advance`, and `truncate` are zero-copy.
- `Rational`, `Timebase`, `MediaTime`, `MediaDuration`, and `FrameRate`: checked
  integer rescaling and timestamp arithmetic without floating-point rounding.
- `PixelFormat`, `ColorDescription`, `VideoFrame`, `Plane`, and `PlaneRef`:
  planar/packed geometry, padded strides, odd chroma dimensions, and validated
  backing buffers.
- `AudioFormat`, `AudioFrame`, and `SampleFormat`: interleaved audio with checked
  frame sizing.
- `Packet`/`PacketFlags`: encoded payload plus PTS/DTS/duration/flags.
- `CoreError`: typed base error with limits, overflow, buffer, and index variants.
- `sad_u8`/`sse_u8`: portable `core::simd` primitives with scalar tails and
  exact scalar equivalence.
- Verified on `x86_64-unknown-linux-gnu` and `wasm32-unknown-unknown`; 36 unit
  tests plus 7 public-API integration tests.

### Core CLI

`crates/rustmpeg-cli` builds the `rustmpeg-core` binary, a thin, dependency-free
bridge over every core primitive: zero-copy buffers, rational time and
timestamps, pixel/colour/frame geometry, audio formats, packets, SIMD metrics,
and limit checks.  It never decodes media; each command calls one core API and
prints the result.  `rustmpeg-core help` lists the commands, and data arguments
accept hexadecimal, `@file`, or standard input.

## H.266/VVC

Latest stabilization: complex two-picture LD/LDP and the IDR + POC 4 RA
prefix match both oracles. The 74-stream crop sweep decodes all streams
and reconstructs 68 exactly. Full complex RA still fails at POC 2.
Verified tools, regression provenance and remaining conformance debt are
recorded in [`docs/vvc/STATUS.md`](docs/vvc/STATUS.md).

Historical status at commit `862baa1`: full-matrix **263 passed / 3 failed / 0 skipped**
and strict 25-case harness **50/50**, measured with a pristine VTM 24.0 and
VVdeC 3.3. `cargo test --workspace`, `clippy -D warnings`, `cargo fmt --check`
and the license audit pass. The three failures are `b12_420` (VVdeC has no
12-bit oracle), `ctu16` (CTU size 16 cannot be signalled), and `d_ra8`: the
decoder now reconstructs all five random-access pictures, but they are not yet
byte-exact (Y/U/V diff counts IDR `0/0/0`, POC 1 `337/285/261`, POC 2
`51/123/177`, POC 3 `394/456/490`, POC 4 `0/13/11`). Remaining causes are
DMVR sub-PU cost/BDOF selection, one deblock decision, and chroma rounding;
they are recorded in [`docs/vvc/STATUS.md`](docs/vvc/STATUS.md) and
[`VERIFICATION_DEBT.md`](VERIFICATION_DEBT.md). The encoder and decoder cover
the multi-tool intra and Inter P/B subsets, 8/10/12-bit and
4:0:0/4:2:0/4:2:2/4:4:4 geometry, in-loop filters, palette/IBC, RPR and group
syntax.

The formal scope of the intra profile is in
[`docs/VVC-INTRA-PROFILE.md`](docs/VVC-INTRA-PROFILE.md). Full VVC remains a
milestone, not a configuration switch.

## AV1

Out of scope. The AOMedia slot is occupied by AV2, and AV1 is not implemented.
AVIF is excluded with it because it reuses the AV1 core.

## AV2

Status: **experimental encoder + decoder** in `rustmpeg-video::av2`. Units 1–12
landed on 2026-10-30 and are **DONE for their recorded matrices** (2026-11-12
final status): deblocking, CDEF, CCSO/GDF, loop restoration,
segmentation/VAQ, NEWMV/switchable subpel, compound/wedge/CWP, warped motion,
transform sets/WHT/DPCM, extended partitions, palette/IntraBC, and film grain.
The latest stabilization work verifies gradient inter, reference and tile
CDF averaging, resolution-changing output, scaled translational and compound
references, wide-angle chroma transforms, lossless edge TUs, packed pyramid
output, derived-order SEF and SEF film grain against both external decoders.
Scaled warp and broader output modes and textured inter coverage remain open.
The historical
256x192 QP 20 frame-1 luma divergence has not been reverified in this matrix.
Release close-out status,
the per-unit support table, and the exact verification commands are in
[`docs/AV2-RELEASE.md`](docs/AV2-RELEASE.md).

- Encoder: pixel/bit-depth abstraction, padded planes, OBU/IVF/Y4M containers,
  MSAC/CDF entropy coding, transforms, quantisation, intra/inter prediction, rate
  control, and frame pipeline.
- Decoder (`Av2Decoder`): OBU/IVF parsing, sequence/frame headers, tile groups,
  partition trees, intra modes (DC/directional/smooth/Paeth/MRL/DIP/CfL), single
  reference inter with DRL/NEARMV, coefficient decoding, dequantisation, and the
  inverse transform. 8/10-bit plus experimental draft 12-bit (outside
  AV2 v1.0.0 §6.4.1); I420/I422/I444/I400; 64/128 superblocks;
  multi-tile streams.
- Shared conformance fixes made while building the decoder: the smooth predictor
  now uses the normative `AboveRow[w]`/`LeftCol[h]` references, intra edge
  availability is superblock- and tile-scoped, and the inter neighbor contexts
  (intra flag, skip, reference list, single-ref mode) use the normative two
  neighbor selection.
- Partition coding follows AV2 v1.0.0 §5.20.3.2 in both directions:
  `init_allowed_partitions` / `is_partition_allowed`, `partition_implied` /
  `partition_implied_at_boundary`, `Partition_Subsize`,
  `Partition_Size_Adjust` / `.._Rect_Type`, the leaf-only neighbour-mask update
  (`AboveMiSizes` / `LeftMiSizes`), and the `do_split` / `do_square_split` /
  `rect_type` CDF contexts derived from the neighbour masks. Partitions the
  syntax forbids are never emitted and implied partitions code no symbols, so
  superblock roots, frame/tile edges and non-aligned sizes are conformant. The
  default encoder still signals `PARTITION_NONE` everywhere except
  frame-boundary partitions; rectangular and extended (`*_3`, `*_4A/4B`)
  partitions are opt-in through `enable_rect_partitions` and
  `enable_ext_partitions`. Unit 10 records 7/7 encoder and 37 decoder
  extended-partition cases byte-exact against `dav2d`.
- Other conformance fixes: `txSzCtx = (Tx_Size_Sqr + Tx_Size_Sqr_Up + 1) >> 1`
  (CDF and dequantizer size class), `Max_Tx_Size_Rect` for every block size,
  chroma transform sizing from the subsampled residual block, intra reference
  reads clamped to `MiCols`/`MiRows` (§7.13.2.1 `maxX`/`maxY`, including the
  chroma subsampling shift), the intra luma mode context and reordering keyed on
  the neighbour joint mode index (`midx`) sampled at the block's last 4x4, and
  intra blocks resetting their reference lists to `-1` in the neighbour context.
- Verified: decoder output is bit-exact against the encoder reconstruction, and
  the baseline driver is **byte-exact against `dav2d`** for QP 20, 60, 100, 140,
  180 and 220 in both 1-frame and 3-frame form: **84/84 OK** across 1920x1080,
  1280x720, 64x64, 96x64, 100x64, 129x64 and 1080x1920. Earlier runs also
  covered 1280x736, 1280x704, 640x720, 256x720, 128x720, 1920x1088, 128x1080
  and 320x176. That includes the partial bottom superblock row at every
  remainder (16, 32 and 56 samples) and unaligned widths.
  The fixes that made 1080p exact were: intra reference reads clamped to
  `MiCols`/`MiRows` (§7.13.2.1 `maxX`/`maxY`), `MiCols = 2*((w+7)>>3)` /
  `MiRows = 2*((h+7)>>3)` (the 8-sample MI grid), coefficient-context updates
  clipped to the frame MI bounds, inter neighbour gathering using absolute MI
  coordinates for the tile-boundary tests, and `Subsampled_Size` accepting
  4x32/32x4 chroma residuals.
- Unit 13 re-ran the close-out on 2026-10-30: `check_av2.py full` is **84/84
  OK**, `quick` is **9/9 OK**, and all **12 ignored external-oracle tests
  pass**. Units 1–7 and 10–12 are complete for their recorded matrices; units
  8 and 9 are complete with the tool limits listed below. The old 102-case
  external group and its 2x2-corner/12-bit-warp failures are superseded:
  `dav2d` now SIGSEGVs on those 2x2-remainder streams (recorded as skipped), and
  12-bit warped motion is exact on the recorded 3-frame source. Per-unit
  evidence is in [`docs/AV2-RELEASE.md`](docs/AV2-RELEASE.md).
- Conformance fixes that closed the last inter and high-QP gaps:
  - Inter luma `transform_type` (§5.20.8.2) now selects the set with the
    normative `get_tx_set` (§5.20.8.3). `TX_SET_WIDE_64` / `TX_SET_HIGH_64`
    (`64x16`, `64x8`, `64x4`, mirrored) code a four-symbol `inter_tx_type` from
    `TileInterTxTypeLongCdf`, `TX_SET_WIDE_32` / `TX_SET_HIGH_32` code
    `is_long_side_dct` first, and only `TX_SET_DCT_IDTX` codes the single
    DCT/IDTX flag. `TX_SET_DCTONLY` (`64x64`, `64x32`, `32x64`) codes nothing.
    The old encoder emitted the DCT/IDTX flag at every size, which desynchronised
    the `dav2d` CDF state inside the last superblock row of heights with a 16-px
    remainder, where the frame-edge partitions produce 64x16 leaves.
  - The `inter_tx_type` context uses the last non-zero scan index
    (`eob - 1` in the specification's one-based `eob`), not one less.
  - Directional intra prediction (§7.13.2.8) sets `enableIdif = plane == 0`:
    luma uses the 4-tap `Dr_Interp_Filter`, chroma uses two-tap linear
    interpolation. The luma edge extension (`LeftCol[h]`, `AboveRow[w]`, the
    `maxBase + 1/2` slots) and the `maxBaseX` / `maxBaseY` clamping are applied
    per §7.13.2.8, and `mrl_index` participates in the projection as specified.
  - DC prediction uses the normative `approx_divide` (§7.13.2.10,
    `resolve_divisor` + `Div_Lut`), which differs from a rounded integer division
    by one whenever `w + h` is not a power of two. The CfL AC average uses the
    same helper. This closed the remaining ±1 differences at high QP on
    non-square blocks.
- Limits outside the recorded matrices: in the default `ToolConfig` the encoder
  still signals `PARTITION_NONE` everywhere except frame-boundary partitions.
  Rectangular and extended (`*_3`, `*_4A/4B`) partitions are opt-in
  (`enable_rect_partitions`, `enable_ext_partitions`) and are now verified by
  the unit 10 matrix; non-DCT inter transform types are opt-in through
  `enable_tx_type_rdo`; transform sets 0/1/3 and non-uniform tiles are rejected
  by the decoder with typed errors; CCSO parameter `reuse` (without block-map
  reuse) and per-unit NS filter banks are rejected.
- Remaining decoder limits (evidence in
  [`docs/AV2-RELEASE.md`](docs/AV2-RELEASE.md)):
  - unit 8: `INTERINTRA`, `LOCALWARP`, `EXTENDWARP`, `WARPMV` and
    `WARP_NEWMV`/`DELTAWARP` are parsed, predicted and emitted; six-parameter
    warp deltas are not emitted. Warped motion is byte-exact at 8/10/12-bit on
    the recorded matrices, with one out-of-matrix 256x192 QP 20 frame-1
    luma-only divergence in the 21-case re-verification;
  - unit 9: full transform sets 0–3, 4x4 WHT and DPCM are implemented and
    verified, including inter lossless and `SPLIT`/`HORZ`/`VERT` transform
    partitions. Intra and 4-way/5-way transform partitions and lossless
    palette/DIP/CfL are rejected, and long transform sets are not emitted;
  - sub-pixel and global IntraBC are rejected; the encoder emits at most one
    IntraBC block per frame;
  - the encoder and decoder both use the full AV2 §7.12.2 `find_mv_stack`
    (single/compound, derived and reference-bank candidates, sorting,
    `WarpParamStack`, per-4x4 `Mvs`/`SubMvs`); the encoder emits `LOCALWARP`
    and `EXTENDWARP` and the recorded warp/newmv matrix is byte-exact except
    one out-of-matrix content case;
  - stock AVM **inter** stream decoding is blocked: the chroma syntax
    desynchronises on sub-8x8 chroma and the chroma intra mode index lands
    outside the AV2 enumeration. This is not a pass; the attempted fix is
    preserved, not shipped, at
    `docsagents/patches/av2-avm-chroma-wip.patch`. AVM 4:2:2/4:4:4 and
    10/12-bit streams are rejected by `dav2d` sequence headers.
    The multi-frame AVM key frame also carries the unrelated 1-LSB intra
    reconstruction difference.
  - 10-frame 2x2-remainder streams (`66x66`, `130x66`, `130x130`) make `dav2d`
    SIGSEGV after one frame; those oracle cells are skipped, and our decoder
    still equals the encoder reconstruction on all frames.
- OBMC is not a gap: AV2 v1.0.0 has no OBMC tool (§7.3 `MOTION_MODES = 5`,
  §5.20.7.14); `ToolConfig::enable_obmc` is a documented no-op.
- Examples:
  `cargo run -p rustmpeg-video --example av2_encode -- /tmp/out.ivf 3`
  and `cargo run -p rustmpeg-video --example av2_decode -- /tmp/out.ivf /tmp/out.y4m`.
- Reference spec: `$DOCS/av2/` (full v1.0.0 PDF,
  tables, syntax browser, and `av2-spec-main` extraction).

### AV2 benchmark (2026-10-27)

Method: 10 frames, 1920x1080 I420 8-bit, Release builds, **one thread**,
identical Y4M input (`testsrc2` graphics and `testsrc2 + noise`). PSNR is
measured against the source with FFmpeg; bitrate is `bytes * 8 * 30 / frames`.
Comparison targets: **SVT-AV1 4.2.0** (production AV1) and **AVM e0e3aa8**
(AV2 reference, built with nasm 2.16.03). This is a cross-codec, asymmetric
comparison: rustmpeg's benchmark preset uses only the baseline intra/inter
tool set; loop filters, segmentation, film grain, warped motion and
palette/IntraBC are opt-in and were not used for these numbers, while SVT-AV1
and AVM are full encoders.

`testsrc2` (graphics content):

| Encoder | Setting | fps (enc) | fps (dec) | kbps | PSNR |
| :-- | :-- | --: | --: | --: | --: |
| rustmpeg AV2 (baseline) | qp 20 | 1.67 | 30.1 | 47,273 | 37.02 |
| rustmpeg AV2 (baseline) | qp 60 | 1.75 | 37.2 | 27,871 | 39.25 |
| rustmpeg AV2 (baseline) | qp 100 | 1.74 | 47.7 | 13,171 | 38.80 |
| rustmpeg AV2 (baseline) | qp 140 | 1.83 | 61.9 | 4,025 | 36.55 |
| **rustmpeg AV2 (optimized)** | **qp 20** | **17.56** | **36.1** | **51,847** | **57.50** |
| **rustmpeg AV2 (optimized)** | **qp 60** | **19.79** | **44.1** | **32,573** | **52.86** |
| **rustmpeg AV2 (optimized)** | **qp 100** | **25.05** | **67.4** | **14,520** | **39.37** |
| **rustmpeg AV2 (optimized)** | **qp 140** | **31.07** | **128.3** | **3,951** | **36.21** |
| SVT-AV1 | p12 / crf 40 | 57.4 | — | 3,280 | 38.48 |
| SVT-AV1 | p12 / crf 50 | 61.6 | — | 1,177 | 36.96 |
| SVT-AV1 | p8 / crf 40 | 24.3 | — | 3,535 | 41.16 |
| AVM | qp 100 | 0.024 | — | — | — |

Key gains from the optimization pass:
- **Encoder throughput**: 10.5x to 17.0x speedup across operating points (17.56–31.07 fps on 1080p, exceeding the 6 fps target and 10 fps stretch goal).
- **Decoder throughput**: 1.41x to 2.07x speedup (up to 128.3 fps on 1080p qp140, exceeding the 100 fps target).
- **BD-Rate / RD efficiency**: Fixed the low-QP non-monotonicity bug (qp 20 is now 57.50 dB vs baseline 37.02 dB, a +20.48 dB improvement). At matched PSNR ~39.3 dB, bitrate dropped from 27,871 kbps (baseline qp60) to 14,520 kbps (optimized qp100), achieving a **48.0% bitrate reduction** at equal quality.
- **Architectural optimizations**:
  - Spatial noise variance classifier (`is_spatial_noise_block`) and variance-guided RDO partitioning: structured areas preserve 32x32 detail while flat/noise blocks stay in 64x64.
  - Zero-allocation inner loops: replaced heap allocations in intra prediction, CfL AC calculation, transform pipelines, and syntax parsing with stack buffers.
  - Portable SIMD acceleration (`core::simd`): vectorized 8-sample and 16-sample pixel diff/accumulate (`sad_u8`, `sse_u8`), predictor blending, and 1D IDCT butterfly stages.
  - Fast-path 2D inverse transforms (`inv_txfm_add`): single 1D IDCT + broadcast when non-zero transform coefficients only lie on the primary axis (x=0 or col=0), reducing butterfly calls from 64 down to 1.
  - Conformance and stability: byte-exact match against `dav2d --strict 1` preserved across the full test matrix; 64-bit safe ULEB128 decoding resists malformed bitstreams.

## APV (RFC 9924)

Status: **implemented (experimental, CPU)** — intra-only encoder and decoder.

- `crates/rustmpeg-video/src/apv/`: strict access-unit/PBU/frame/tile parser,
  8x8 integer transform and scaling, RFC `h(v)` VLC, differential DC and
  run-level AC coding, and a fixed-QP encoder.
- Profiles 400-10, 422-10/12, 444-10/12, and 4444-10/12; 4:0:0, 4:2:2, 4:4:4,
  4:4:4:4; 10/12-bit; arbitrary frame edges; multiple tiles; H.273 colour
  metadata and `capture_time_distance`.
- Decoder input: access units and raw APV bitstreams.  Encoder output: access
  units, raw bitstreams, and `apvC` ISOBMFF configuration records.
- Verified bit-exact against FFmpeg n9.0.2's APV decoder on OpenAPV `qp_F.apv`
  (320x240 4:2:2 12-bit, two frames; committed) and `qp_D.apv` (3840x2160
  4:2:2 10-bit, three frames; not committed due to size).  Encoder output in
  all four layouts was decoded by FFmpeg; a muxed `apv1`/`apvC` MP4 also decoded.
- Not done: non-primary/alpha/depth/preview frames are skipped, metadata PBUs
  are skipped, companding is rejected, level luma-rate limits are not enforced,
  encoder rate control and custom quantization matrices are not implemented,
  and there is no GPU stage yet.
- Reference: RFC 9924; API and limits in [`docs/APV.md`](docs/APV.md).

## Audio

Status: **stable** across all six components (`FLAC`, `LPCM`, `Bluetooth LC3`, `LC3plus`, `Opus`, `IAMF / OAR`). Authoritative scope, oracle counts, and reproduction commands are maintained in [`docs/AUDIO-STATUS.md`](docs/AUDIO-STATUS.md).

## Images

Status: **stable** across JPEG XL (`JxlDecoder` + `JxlEncoder`), OpenEXR (`ExrDecoder` + `ExrEncoder`, 13 codecs including clean-room ITU-T T.814 `HTJ2K256`/`HTJ2K32`), and `moxcms` CMS. Authoritative scopes and oracle verification are maintained in [`docs/JXL.md`](docs/JXL.md) and [`docs/OPENEXR.md`](docs/OPENEXR.md).

## Containers and transport

Status: **partial** — EBML, Matroska/WebM, and ISOBMFF/CMAF are done; MoQ remains.

### Matroska v4 / WebM

- Strict EBML primitive parser (`crates/rustmpeg-format/src/ebml.rs`): variable-
  length IDs and sizes, unknown sizes, unsigned/signed integers, floats, UTF-8
  strings, and explicit element-size limits.
- Demuxer (`crates/rustmpeg-format/src/matroska/`): `Info`, `Tracks`, `Cues`,
  `Cluster`, `SimpleBlock`, and `BlockGroup` with `BlockDuration`,
  `ReferenceBlock`, and `DiscardPadding`; unknown-size clusters; one segment per
  document; zero-copy `Bytes` frame slices.
- Lacing: none, Xiph, fixed, and EBML lacing (RFC 9559 §10.3), one packet per
  laced frame; lacing is rejected when the track clears `FlagLacing`.
- Timestamps: block timestamp is `(cluster + relative) * TimestampScale`, then
  `CodecDelay` is subtracted to produce the presentation timestamp (RFC 9559
  §5.1.4.1.25). The first Opus packet can therefore be negative.
- Seeking: `seek_to` selects the latest cue at or before the target, positions at
  the referenced cluster, and leaves packet filtering and `SeekPreRoll` to the
  caller. `is_seekable` reports whether a `Cues` index exists.
- Codecs classified: Opus, FLAC, LC3, LPCM (integer and float), VVC, AV2,
  APV; other `CodecID` strings are preserved but not decoded.
- Verified with `ffprobe` packet manifests for WebM/Opus (11 packets, pre-skip,
  discard padding) and Matroska/FLAC (10 packets, per-block durations), plus a
  synthetic file covering unknown-size clusters, Xiph-laced blocks, and
  `DiscardPadding` on the last laced frame. `cargo clippy -D warnings` passes.

### Matroska v4 / WebM muxer

- `MatroskaWriter` (`crates/rustmpeg-format/src/matroska/write.rs`) accepts the
  same `Track`/`Packet` types as the demuxer and returns a complete `Bytes`
  document from `finish`.
- Known-size `Segment`; `Info` with `TimestampScale`, exact `Duration`,
  `MuxingApp`, and `WritingApp`; `Tracks` with audio/video settings,
  `CodecPrivate`, `CodecDelay`, `SeekPreRoll`, `DefaultDuration`, language, and
  name; `Cues` at every cluster.
- Clusters start at the first packet and roll after one second or 1 MiB. Block
  timestamps are stored relative to the cluster; the writer rejects packets that
  are out of order, precede the track's codec delay, or reference an unknown
  track.
- `SimpleBlock` is used for ordinary frames. `BlockGroup` is used when a frame
  needs `BlockDuration`, `DiscardPadding`, or a non-keyframe `ReferenceBlock`.
- Presentation timestamps are converted back to block timestamps by adding
  `CodecDelay`; remuxed WebM/Opus and Matroska/FLAC files have the same
  `ffprobe` packet layout as the sources and decode to bit-identical PCM.
- Codec IDs outside the rolling window are rejected with
  `FormatError::UnsupportedCodec`; audio/video track types are checked against the
  codec classification. Lacing is not emitted (one frame per block).

### ISOBMFF / CMAF

- `rustmpeg-format::isobmff` implements ISO/IEC 14496-12 box parsing and writing,
  classic `.mp4` sample tables, and fragmented CMAF.
- Reader: `mvhd`/`trak`/`mdia`/`minf`/`stbl`, `stsd`, `stts`, `ctts` (v0/v1),
  `stsc`, `stsz`, `stco`/`co64`, `stss`, `elst`, `mvex`/`trex`, `moof`, `traf`,
  `tfhd`, `tfdt` (v0/v1), and `trun` with multiple tracks, trafs, and truns.
  Samples are zero-copy `Bytes` slices, validated to lie inside `mdat`.
- Edit lists: leading empty edits and one media edit are applied; this covers
  the Opus pre-skip edit list generated by FFmpeg. Multiple media edits are
  rejected.
- `Mp4Writer` writes `ftyp` + `moov` + `mdat`, interleaved chunks, `stts`,
  `ctts` (v1 for negative composition offsets), `stss`, `stsc`, `stsz`, and
  `stco`/`co64`; video entries carry `colr`/`nclx` and `pasp`.
- `CmafWriter` writes an initialization segment and one-track media segments
  (`styp` + `moof` + `mdat`) with `tfhd`, `tfdt`, and per-sample `trun` fields;
  the first sample of every segment must be a keyframe.
- Verified against FFmpeg n9.0.2 fixtures: non-fragmented Opus (pre-skip edit
  list), fragmented Opus, and two-track variants; packet sizes, decode
  timestamps, and edit shifts match `ffprobe`. Remuxed Opus files written by
  both writers decode with FFmpeg without errors. A B-frame check against an
  FFmpeg-produced MPEG-4 Part 2 file validated `ctts`; that codec is not part of
  the matrix and is not committed.
- Not done: `sidx` seeking, `stz2`, encryption/`pssh`, multiple sample
  descriptions, multi-track CMAF segments, streaming I/O, and writer-side edit
  lists.

### Not done

- MoQ over QUIC.

## GPU

Status: **implemented for Vulkan Compute**. Vulkan Video is not used: Vulkan
1.4.366 defines codec operations only for AV1, H.264/AVC, H.265/HEVC, and VP9,
none of which are in the supported matrix. The implemented GPU stages are
frame-level colour conversion and metrics; the AV2 deblocking kernel is bit-exact
but slower than the CPU under the current transfer model, so it is opt-in. Block
level codec stages stay on the CPU until a whole-frame VRAM-resident batch exists.
APV is CPU-only until a whole-frame GPU stage beats the CPU by the required margin; entropy coding and block decisions stay serial.

### Vulkan Compute (`rustmpeg-vulkan`)

- Device layer (`src/compute/mod.rs`): Vulkan-only headless `wgpu` instance,
  adapter enumeration, selection by exact name or power preference, and a device
  created with the adapter's allocation, binding, workgroup, and dispatch limits.
  `ComputeInfo` reports the limits that the created device enforces, not the
  adapter's advertised values.
- Kernel layer: WGSL is parsed and validated by `naga` before it reaches the
  driver. Entry-point presence, compute stage, workgroup size, and the
  group-0/contiguous-binding contract are checked up front, so shader errors are
  typed `VulkanError::Kernel` values instead of device loss.
- Buffers: storage and uniform allocations are aligned, bounds-checked against
  `max_buffer_size`, and validated again against the per-binding limits at
  dispatch. Read-back uses a bounded timeout and never blocks forever.
- Kernels (`src/compute/color.rs`, `src/compute/metrics.rs`):
  - RGBA8 → I420 matches `rustmpeg_video::accelerator::CpuRgbaToI420` byte for byte,
    including premultiplied-alpha un-premultiplication and the odd-dimension
    2x2 box filter. Output words are owned by exactly one invocation, so no
    atomics or write races are needed.
  - I420 → RGBA8 uses the same integer BT.709 limited-range matrix as
    `i420_to_rgba_cpu`.
  - Plane SSE/SAD uses one workgroup per row, workgroup atomics, and a host-side
    `u64` reduction, with padded strides supported. All three planes are
    recorded into one batch, so a frame costs one queue submission.
  - AV2 deblocking (`src/compute/deblock.rs`) implements the vertical and
    horizontal passes for 8-bit planes, bit-exact with `av2::deblock`, in one
    batch. It is connected through `DeblockFilter<u8>` and
    `Av2Encoder::set_deblock_filter`; the current upload/read-back path makes it
    slower than the CPU filter, so it is opt-in and the default stays on the CPU.
- Batch execution (`src/compute/mod.rs`): `Compute::batch` records dispatches and
  read-backs into one command encoder, submits once, and maps the results. This
  is the pipeline primitive that avoids a queue round trip per kernel.
- Scheduler (`src/scheduler.rs`): builds a CPU profile (cores, SIMD width, cache
  sizes) and a GPU profile (limits, workgroups, device type), calibrates both
  paths at two frame sizes, validates GPU output against the CPU reference, and
  places a stage on the GPU only when `gpu_cost * 1.1 < cpu_cost`. The GPU path
  is disabled permanently on a mismatch. Small pictures and machines without an
  adapter stay on the CPU.
- `Accelerator` (`src/accelerator.rs`): owns the device, kernels, and scheduler;
  implements `RgbaToI420Converter` and `FrameMetricsProvider`; retries on the
  CPU and disables the GPU after a run-time failure. VVC and AV2 accept it
  directly.
- Codec boundary (`rustmpeg-video::accelerator`): the codec crates do not depend
  on `rustmpeg-vulkan`. `RgbaToI420Converter` is consumed by
  `VvcEncoder::encode_rgba_with`; `FrameMetricsProvider` is consumed by
  `Av2Encoder::set_frame_metrics`. The CPU reference implementations always
  exist.
- Verified on NVIDIA RTX 3050 (driver 615.78.08): RGBA→I420 and I420→RGBA are
  byte-exact against the CPU reference at even, odd, and non-multiple-of-four
  dimensions; SSE/SAD are exact with tightly packed and padded strides. A machine
  without a Vulkan driver skips the hardware tests and uses the CPU path.

### Measured throughput

Release build on an NVIDIA RTX 3050 Laptop GPU, 7 iterations, GPU numbers include
upload and read-back:

| Stage | 720p | 1080p | 4K |
| :-- | --: | --: | --: |
| I420 → RGBA | 2.58x | 2.84x | 3.03x |
| RGBA → I420 | 1.43x | 1.27x | 1.00x |
| Metrics (SSE/SAD) | 0.98x | 1.11x | 1.03x |
| AV2 deblock (opt-in) | 0.61x | 0.73x | 0.91x |
| Full VVC `encode_rgba` | ~1.0x | — | — |

Colour conversion is memory-bound at 4K, and metrics are dominated by the
three upload/read-back pairs, so their gain is small. Deblocking is also
transfer-bound and stays on the CPU; the GPU kernel exists for a future
VRAM-resident pipeline but is not enabled by default. The VVC encoder itself
(transform, prediction, CABAC) dominates its runtime; the conversion it saves is
only 0.3–2.4 ms out of 19–250 ms, so end-to-end VVC encoding remains unchanged.
This is why the CPU/GPU split targets whole-frame preprocessing rather than the
serial codec core.

### GPU integration policy

The mandatory contract for future codecs and codec updates is in
[`AGENTS.md`](AGENTS.md#heterogeneous-cpugpu-execution). In short: CPU
reference first, bit-exact GPU output, release-mode measurement including
transfer, a 10% margin before the GPU is selected, one batched submission per
pass, and no per-block dispatch. A new GPU stage without a scheduler entry and a
recorded benchmark is incomplete.

### GPU boundary

The implemented kernels are frame-level: colour conversion and per-plane metrics.
VVC and AV2 transforms, intra/inter prediction, and loop filters are not dispatched
per block. A 32x32 VVC block is too small to amortize an upload, a dispatch, and a
read-back, and the encoder needs the reconstructed result to choose the next mode.
Those stages stay on the CPU until a whole-frame coefficient batching API exists;
the scheduler already has the cost model needed to place them when it does.

### Removed

The Vulkan Video layer (`loader.rs`, `device.rs`, `video/*`, `tests/video.rs`) and
the `ash` / `gpu-allocator` dependencies were removed in this wave. They probed
profiles that the project does not support and could not decode or encode any
codec in the matrix.

## License audit

Policy is in [`LICENSING.md`](LICENSING.md), full third-party attributions in [`THIRD_PARTY.md`](THIRD_PARTY.md), and automated verification via `python3 scripts/check-licenses.py`.

## Verification tools available locally

- Reference library (outside the repo): `$DOCS/INDEX.md`.
  Contains H.266/AV2/Opus/FLAC/LC3/IAMF specs, RFCs, Vulkan docs, and shallow
  reference repos (VTM, VVenC, AVM, rav2d, libopus, libFLAC, liblc3, etc.).
- FFmpeg n9.0.2 with native VVC decoder.
- Original `dav2d` AV2 decoder (built from source):
  `$WORK/dav2d/build/tools/dav2d`.
- vvdec 3.3 (`$WORK/vvc/vvdec/bin/release-static/vvdecapp`).
- VTM 24.0 (`$WORK/vvc/vtm_build/bin/umake/gcc-16.2/x86_64/release/DecoderApp`).
- Pre-change backups under `.git/agent-checkpoints/`.

## Provenance

VVC code is original Rust code whose algorithms and tables are derived from
VTM 24.0 (BSD-3-Clause, © 2010-2020 ITU/ISO/IEC). The AV2 encoder foundation uses
dav2d (BSD-2-Clause, © 2018-2026 VideoLAN and dav2d authors) conformance data and
syntax details. See [`THIRD_PARTY.md`](THIRD_PARTY.md). FFmpeg is used only as an
external behavioral oracle; no FFmpeg code is included.

## AV2 deblocking (normative, CPU)

- Decoder and encoder both use `av2::deblock::deblock_frame_normative` driven by a
  per-4x4 `DeblockGrid` (transform size, skip, block/transform edges, lossless).
  The legacy `DeblockFilter` accelerator trait models the old block-agnostic filter
  only; the encoder no longer routes the normative filter through it (CPU only).
- Verified against dav2d (our encoder with `enable_deblock`, our decoder and dav2d
  byte-identical): 4:2:0 and 4:2:2 and 4:4:4 8-bit, 64x64..320x192, QP 20..220,
  1..3 frames, tiles 2x1 and 2x2. Unit test
  `test_decode_matches_encoder_recon_with_deblocking` covers 8/10/12-bit.
- 1080p release, 3 frames, QP 140 (synthetic content): deblock off 0.263 s /
  61810 B; on 0.265 s / 61026 B (-1.3 % size, PSNR Y +0.14 dB on the inter frames,
  -0.65 dB on the key frame because the level is derived, not searched).
