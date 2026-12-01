# AV2 release close-out (units 1–13)

## Stabilization wave 8 (2026-12-01)

Scaled warp and global-motion MV stack derivation are now verified byte-exact
against `avmdec` (AVM v1.0.0) on both 8-bit and 10-bit resized streams:

- **Global motion + scaled warp (`av2/inter.rs`, `av2/dec/frame.rs`, `av2/dec/hls.rs`)**:
  - `find_mv_stack` (`extra_search`) now inserts `global_mv` and `global_warp` from
    frame global motion into `RefStackMv` and `WarpParamStack` (§7.12.2.20) instead
    of zero defaults.
  - `parse_global_motion_params` applies `reduce_warp_model(&mut matrix)` matching
    AVM `decodeframe.c:6448`, and `GlobalMv` enables `warp_model` whenever
    `gm.wm_type != Identity && bw4.min(bh4) >= 2` (including `gm.affine == 0`).
- **Oracle verification (`avmdec`, 0 differing bytes)**:
  - `sw_nowarp`, `sw_localwarp`, `sw_warpdelta`, `sw_globalwarp` (8-bit 128x96 -> 85x64,
    matches both `avmdec` and `dav2d`), `scaled_warp_clean`, `unscaled_gm`, and
    `sw_10bit_gm` (10-bit 4:2:0 resized).
  - `python3 scripts/check-video-conformance.py --codec av2`: `15/15` exact vs `avmdec`
    (`9/15` vs legacy `dav2d`, which fails on 4:2:2/4:4:4/chroma restoration/10-bit deblock).

## Stabilization waves 6–7 (2026-11-30)

The bidirectional pyramid failures were caused by discarded frame units in
packed IVF packets, not coefficient or compound prediction math. The
decoder now processes all supported frame units in sequence and implements
single-layer implicit output scheduling (§7.3.3–6, §7.21.3–6, §7.23).
`decode_packet_frames` returns all pictures ready for display, and
`flush_frames` drains pending output at end of stream. The legacy
`decode_packet` API rejects packed/delayed output that it cannot represent.
The IVF decoder and example use the new API. The two original pyramid
streams and their repacketized variants produce 28/28 exact pictures;
four further 8/10-bit fixed/resized and multi-keyframe probes produce 48/48
exact pictures.

Regular derived-order show-existing frame (SEF) output (§5.18.3) is
verified for single-layer non-output inter references. Four stock AVM
monotonic-output streams produce 28/28 exact pictures. The five additional
stock grain-bearing streams and five independently derived active-SEF
grain variants match AVM and dav2d in both grain modes (140/140 output
pictures). Active variants change only two SEF headers and the associated
IVF lengths; they are not claimed to be unmodified AVM output. Film grain
is applied to a clone of the displayed reconstruction, not to reference
pixels or inherited CDFs.

The generator reproduces all 71 streams byte-for-byte, including the
derived SEF cases. Regression provenance is in
[`tests/data/av2/README.md`](../crates/rustmpeg-video/tests/data/av2/README.md).
The differential runner compares variable-size grain fixtures using
`--av2-resized-grain-input`.

The final integrated release-example matrix passes all 86 AV2 cases against
AVM and dav2d. All 17 separately executed oracle tests pass. A 71-seed,
4,402-mutation robustness run yields 2,156 accepted and 2,246 rejected
inputs, with zero abnormal exits, timeouts or unexpected header acceptances.
These checks are bounded and do not establish full AV2 conformance.

Remaining blockers: scaled warp, broader textured-chroma/inter coverage,
the historical QP20 discrepancy, explicit-order or intra-reference SEF,
leading SEF, TIP, restricted switch, bridge/RAS, open-loop keyframes and
multi-frame-header/embedded-layer output ordering. The unsupported output
variants are explicitly rejected by the current decoder. The draft 12-bit
path is outside AV2 v1.0.0. Stable beta is not established.

## Historical stabilization wave 5 (2026-11-30)

The single-reference CDF context now counts only higher candidate indices
after a lower reference has been rejected (§8.3.2). The 24-stream independent
gradient sweep (96 pictures) matches AVM and dav2d, including the four
previously non-exact gradient probes with reference averaging on and off.
Tile CDF averaging (§8.2.4) uses the first power-of-two subset of up to eight
tiles, shifts each inverse-CDF contribution before accumulation, retains the
first tile's adaptation rate, and decays counts after the aggregate (§7.5).
Six four-picture flat/gradient probes with one, two, four and eight tiles
match both oracles. The multi-tile regression checks the actual signalled
averaging mode and an inherited context after a multi-tile picture.

The decoder example supports `--frames-dir` for resolution-changing streams.
The two previously failing four-picture resize probes are exact, but do
not select differently sized references. An additional two-picture CPU-3
AVM gradient probe does select a 256x192 reference at 205x154: before scaled
translation, 31,560 luma samples differed; afterwards both pictures match
both oracles. Seven additional scaled-reference streams with nonconstant
chroma match both oracles, including 2:1 downscaling, 1:2 upscaling and
non-integer ratios; instrumented local runs confirm nonzero motion vectors
on scaled chroma prediction. Independent 8/10-bit four-picture compound probes
select mixed-size references at 2:1 scaling; all pictures match both oracles.
Scaled warp and scaled draft-12-bit compound return Unsupported.

Compound-reference CDF context now counts every normative NPosBuf neighbor
(§8.3.2) in both encoder and decoder. Previously failing seven-picture
one-sided compound streams now match both oracles at noninteger downscaling
(8/10-bit), 2:1 downscaling and 1:2 upscaling. Instrumented runs confirm actual
non-unity compound prediction: 36/36 pictures across these four streams and
the two four-picture probes are exact. Two lag-6 bidirectional pyramid probes
still fail coefficient decoding after the first exact picture, despite full
external-oracle agreement. They remain blockers.

Chroma intra transform selection uses the remapped wide-angle mode and actual
angle delta (AV2 v1.0.0 §5.20.7.28–29 and §5.20.8.3). All 17 previously
tested textured key pictures match both oracles after this correction, and
12 corresponding two-picture streams match in full. Five second-picture
oracle disagreements are excluded from the passing set.

All sixteen independently encoded AVM film-grain parameter sets (48 pictures)
match both external decoders with synthesis enabled and disabled; every
picture changes when synthesis is enabled. The harness checks both modes
with `--av2-grain-input`, including a nontrivial-grain requirement.

The IVF helpers require version 0, a 32-byte header and AV02 FourCC,
distinguish partial packet headers from clean EOF, reject truncated payloads
and bound individual packets to 256 MiB. This resource limit is
implementation-specific. Lossless intra TU iteration now stops at the coded
MI extent before prediction and coefficient parsing (§5.20.7.24). The
independent 56x40 and 72x56 lossless streams previously panicked; both now
match AVM and dav2d. The matching encoder change preserves reconstruction
equality. The final 34-seed, 2,108-mutation robustness run under a 512 MiB
process limit yielded 1,142 accepted, 966 rejected, zero abnormal exits,
zero timeouts and zero unexpected header acceptances. Acceptance is not
proof of malformed-stream validity. This is a scoped result, not exhaustive
fuzzing.

The final release-example smoke matrix passes all 66 AV2 cases, including
51 independently generated AVM fixtures; all 17 explicitly run ignored AV2
oracle tests pass. AVM `e0e3aa8` and dav2d `cef3280` are the external oracles.
The two known bidirectional pyramid failures are outside that passing matrix.
Stable beta is not established.

## Historical stabilization wave 4 (2026-11-29)

Reference CDF selection and averaging (`avg_cdf_type=0`) follow AV2 v1.0.0
§5.18.3 and §6.17.2 for the supported ordinary tile path. The decoder retains
full display order hints and reference-picture identity for selection, blends
distinct inherited CDFs with the normative 7:1 weighting and rounding, and
preserves adaptation state and padding. The two independent four-picture
flat I420 AVM probes (64x64 and 256x192) are exact against both dav2d
`cef3280` and AVM `e0e3aa8`; the ignored regression additionally verifies
distinct selected reference CDFs with differing inherited state. Their
avg-disabled companion streams also match both oracles.

All 18 integrated AV2 smoke cases pass (13 generated and five independent
AVM streams). The fixture generator reproduces the averaged-CDF streams
byte-for-byte. The Y4M writer rejects incompatible frame dimensions, format
and plane lengths before writing a frame marker; the decode example uses
the decoded first-picture geometry, not the IVF nominal dimensions.

Remaining blockers: gradient four-picture probes still differ at picture
four, with avg off/on respectively 380/250 bytes at 64x64 and
17,875/16,824 bytes at 256x192. Scaled warp and multi-tile CDF averaging
remain unsupported. Independently encoded resolution-changing probes
(256x192 followed by 205x154, warp enabled/disabled) failed chroma syntax
in picture four before the Y4M guard; this is not evidence of scaled-MC
conformance. Other textured probes had disagreeing external oracles and
are not counted as passes. Stable beta is not established.

## Historical stabilization wave 3 (2026-11-29)

All 16 AV2 smoke cases (13 generated and three independent AVM streams)
are byte-exact against dav2d `cef3280` and AVM `e0e3aa8`. The independent
warped-inter stream now matches all three pictures. Warp parameter-bank
seeding and per-superblock access counts follow §5.20.2.2 and §6.19.2.1;
WARPMV predictor precision follows §5.20.7.13 and §7.12.2.2, and the
warped-neighbour context matches the signalled reference (§7.11.4).
The encoder uses the same bank seeding and neighbour counting.

The new `av2-warp-multisb` regression encodes a 256x192, three-picture
I420 zoom sequence at QP 40. Before the encoder correction, picture two
differed by 12,260 bytes from dav2d. After correction, all three pictures
match both external decoders and the local decoder; 18 warped blocks
are selected across the two inter pictures. The smoke runner requires
actual warp selection, as well as reconstruction equality.

The ignored AV2 oracle suite also passes all 14 tests on this snapshot.

This is a scoped differential result, not full AV2 conformance. Scaled
warp and averaged reference CDF paths remain unsupported. No new GPU
stage, dependency, or third-party implementation-source reuse was added.

## Historical stabilization wave 2 (2026-11-29)

The independent smoke runner now compares the encoder reconstruction and the
local decoder separately against both dav2d `cef3280` and AVM `e0e3aa8`, even
when one local path fails. All 12 generated AV2 cases pass, including odd
65x65 pictures in I420/I422/I444, 10-bit I444, chroma restoration and tiles.
Two of three independently AVM-generated streams pass (key and non-warp inter).
The third, warped inter, remains non-exact. The combined AV2/VVC smoke matrix
passes 25/26 cases; this is not exhaustive conformance.

- Partition sizes and subsampled residual geometry follow v1.0.0 §6.11.4 and
  §5.20.3.2. An additional 27 single-picture size/chroma combinations match
  dav2d, including non-superblock-aligned and odd dimensions.
- Signed chroma interpolation phases, shared chroma prediction per luma leaf,
  and reference CDF retention and adaptation-counter decay (§7.5) repair the
  independent three-picture non-warp inter stream: all samples match.
- Frame-level chroma restoration syntax follows §5.18.7.11 and §5.20.10.6:
  chroma class count, filter-group selection, and paired coefficient symmetry.
  All 28 three-picture restoration configurations match dav2d and AVM.
- The extended 4x4 warp kernel implements unscaled §7.13.3.20, with the
  normative 65-phase six-tap `Ext_Warped_Filters` table from §9.5 (official
  AOMedia AV2 v1.0.0 specification, no new implementation-source reuse).
  Small chroma blocks are bounded to their own output rectangle. Invalid
  shear can use the extended kernel; scaled warp and averaged reference
  CDFs return explicit unsupported errors.

The warp stream now decodes all three pictures, but the second and third
have 15,886 and 70,152 differing samples respectively against both oracles.
Warp parameter derivation and syntax remain open. The ignored oracle suite initially
passed 13/14 tests, including the new external non-warp CDF regression;
the remaining 10-bit deblocking regression (18 chroma samples in the
second picture of 256x192 I420 QP 100) was subsequently fixed by the
zero-threshold early return in §7.17.7.2. All 14 ignored AV2 oracle tests now pass, including experimental 12-bit
deblocking comparisons. The 12-bit draft comparisons remain outside
v1.0.0. `scripts/generate-av2-oracle-fixtures.py` regenerates the three
independent input streams; their IVF SHA-256 digests were identical to the
original probes. No stable-beta designation is made.

## Historical wave 1: normative profile correction (2026-11-29)

The final **AV2 Bitstream & Decoding Process Specification v1.0.0** (28 May
2026), §6.4.1 Table 6.3 and Annex A.2 Table A.1, defines only 8- and 10-bit
streams. Values of `bit_depth_idc` greater than 1 are reserved. All 12-bit
results in the historical reports below refer to the existing experimental
draft syntax, not AV2 v1.0.0 conformance.

The encoder now signals profile 0 for I400/I420, 3 for I422, and 4 for I444
at 8/10 bits. The decoder validates the profile against the signalled chroma
format, including rejection of reserved profile identifiers. Profile 31 is
the configurable profile. The existing experimental 12-bit path is unchanged.
`cargo test -p rustmpeg-video --lib sequence_profiles_match_av2_v1_annex_a`
passed, checking all 32 profile values, four chroma formats and both normative
bit depths.

The previous `dav2d` revisions `bff8e5c` and `d7df541` reject the corrected
I422/I444 profile identifiers. The external `dav2d` revision
`cef32808c0e78979e2fbec52d73033f1ef681cb9` (29 November 2026, BSD-2-Clause,
scalar release build) accepts profile 4; the 64x64 10-bit I444 three-frame
case is byte-exact against both that decoder and AVM v1.0.0 `avmdec` from
`e0e3aa8`. I422 profile rejection is resolved in AVM, but the 96x64 I422
and 100x68 I420 streams still fail independent decoding, so they are not
conformance passes. No third-party implementation code was incorporated.

The reproducible differential smoke runner is
`scripts/check-video-conformance.py`; see `docs/README.md` for invocation.

The subsequent intra fixes implement wide-angle mapping (§5.20.7.29,
§7.13.2.7), the thin-rectangle mode set (§5.20.5.5), and corner extension
limits (§5.20.7.24, §7.13.2.1). Independent AVM-generated 64x64 and
256x192 key pictures are now byte-exact against dav2d `cef3280`.
The focused AV2 suite passed 168 tests (13 ignored). The final smoke matrix
passed 6/10 AV2 cases: five generated streams and one independent key stream.
Two generated streams (100x68 I420 and 96x64 I422) fail external decoding;
the independent inter stream rejects its third picture, and the warp stream
differs from the oracle. The latter two streams have exact key pictures.
Before the final corner fix, the ignored oracle suite passed 11/13; restoration
and 10-bit deblocking remained failing and were not re-run in that suite.
Stable beta is blocked; the smoke result is not full conformance.

## Historical close-out

Date: 2026-10-30
Scope: final verification matrix, per-unit status, robustness probes, and the
release checklist for the AV2 v1.0.0 subset in `rustmpeg-video::av2`.

This report is evidence-based. Every result below was produced by a command on
this machine on 2026-10-30; cases that were not run are marked as recorded or
skipped, never as passes.

## Final status before H.266 work (2026-11-12)

- AV2 units 1–12 are **DONE for their recorded matrices**. The per-unit
  matrices below are the scope of that claim; tools listed as rejected are not
  part of it.
- Decoding stock **AVM inter** streams remains **blocked** and is not claimed
  as passing. The failure is a chroma syntax desynchronisation in inter frames
  (`BitstreamError("chroma intra mode index out of range")`) tied to sub-8x8
  chroma handling; it is unfixed and unverified.
- *(Historical note — superseded by the 2026-11-27 decoder expansion wave below,
  which landed sub-8x8 chroma propagation and decoded multi-frame `256x192` AVM
  inter streams when unsupported tools are disabled.)*
- One out-of-matrix 256x192 QP 20 frame-1 luma divergence remains in the
  21-case warp/newmv re-verification (20/21 exact). It is luma-only and outside
  the recorded matrices; it is not a conformance pass.
- Gates re-run on 2026-11-12 on the restored `HEAD` tree: `cargo fmt --all --
  --check`, `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace`, and `python3 scripts/check-licenses.py` all pass.

## Verdict

Units 1–12 are landed and **DONE for their recorded matrices**. Unit 8 and unit
9 additionally carry the out-of-matrix tool limits listed in their rows (unit 8:
six-parameter warp deltas and the unreachable temporal motion-field scan; unit
9: intra and 4-way/5-way transform partitions, lossless palette/DIP/CfL); those
limits are outside the recorded matrices, not accepted features. Unit 13 is
**DONE** for AV2: the 12 in-tree external-oracle tests pass, the baseline driver
is 84/84, and the quick driver is 9/9. Stock AVM **inter** streams remain
blocked by the chroma-syntax desync recorded below and are not claimed as
passing.

The reproducible evidence is:

| Command | Result |
| :-- | :-- |
| `cargo test -p rustmpeg-video --lib av2_ -- --ignored --nocapture` | **12 passed, 0 failed** (27.03 s) |
| `python3 $ORACLE/check_av2.py quick` | **9/9 OK** |
| `python3 $ORACLE/check_av2.py full` | **84/84 OK** |
| `cargo test -p rustmpeg-video --test av2_warp` | **1 passed** |
| `cargo test --workspace --no-fail-fast` | **742 passed, 0 failed, 12 ignored** |

The old 102-case external release group is superseded by the per-unit in-tree
oracle matrices below. `check_av2.py` is the driver named by the earlier
report; it is external to the repository, so its path is recorded here.

One gate caveat: a plain `cargo test --workspace` run failed intermittently in
`vvc::slice::tests::qp50_selection_uses_mts_and_lfnst` (317 passed, 1 failed);
the same test passed in the `--no-fail-fast` run. It is a VVC transform-selection
test unrelated to AV2 and was not modified by this close-out. All AV2 tests pass
in both runs.

## Verification environment

- `dav2d` revision `bff8e5c`, `$ORACLE/dav2d`, run with
  `--threads 1 --framedelay 1 --strict 1 -q` unless stated otherwise.
- AVM commit `e0e3aa8`, binaries
  `$ORACLE/avm-e0e3aa88112d9852cd18443c693148b73fb3fdf7/build-opt/{avmenc,avmdec}`.
- Release build of the repository examples, one thread, Linux.
- Y4M comparison is on frame payload bytes only, never on the Y4M header
  (`dav2d` writes `C420`, the examples write `C420jpeg`; samples are identical).
- `avmdec` is used as a second decoder on our own streams, not as an encoder.

## Commands

Build and run the examples:

```bash
cargo build --release -p rustmpeg-video --examples
```

Encoder argument order (all positions are positional):

```text
av2_encode OUT.ivf FRAMES WIDTH HEIGHT QP LOG2_TILE_COLS LOG2_TILE_ROWS \
  DEBLOCK LAYOUT CDEF CCSO GDF RST NEWMV SWITCHABLE COMPOUND BIT_DEPTH \
  VAQ DELTA_Q REC.y4m VBR_KBPS WARPED_MOTION OBMC INPUT.y4m \
  PALETTE INTRABC FILMGRAIN COMPOUND_TYPES TX_TYPE_RDO REDUCED_TXTP_SET \
  DPCM RECT EXT UNEVEN CCSO_SB_REUSE
```

`LAYOUT` is `420`, `422` or `444`; `INPUT.y4m` may be `-` for the built-in
synthetic source; `REC.y4m` is the encoder reconstruction.

Decode and compare:

```bash
target/release/examples/av2_decode OUT.ivf OUR.y4m BIT_DEPTH [0|1]
dav2d -i OUT.ivf -o DAV.y4m --threads 1 --framedelay 1 --strict 1 -q
```

The optional fourth argument is `0` to disable output-side film grain (the
default is on); it is a bare `0`, not the pair `grain 0`. For film grain,
`dav2d --filmgrain 1` and `--filmgrain 0` are compared with the decoder's
default and `0` output.

## Matrix

### Baseline driver

`check_av2.py full` covers 1920x1080, 1280x720, 64x64, 96x64, 100x64, 129x64
and 1080x1920, QP 20/60/100/140/180/220, 1 and 3 frames: **84/84 OK**.
`check_av2.py quick` covers the 1080p and small-size smoke cases: **9/9 OK**.
Every passing case is `encoder reconstruction == our decoder == dav2d` on every
frame.

### Per-unit recorded matrices

| Unit | Cases | Result |
| :-- | --: | :-- |
| 1. Deblocking on/off | 63 | pass |
| 2. CDEF on, deblocking off | 54 | pass |
| 3. CCSO/GDF decoder / encoder | 21 + 27 | pass |
| 4. Loop restoration | 29 (28 in-tree) | pass |
| 5. Segmentation, VAQ, delta-Q | 18 + 2 ignored | pass |
| 6. NEWMV + switchable subpel | 19 + 6 re-run 2026-11-11 | pass |
| 7. Compound/wedge/CWP | 34 (28 in-tree) | pass |
| 8. Warped motion | 17 + 3 12-bit + 21-case warp/newmv matrix 2026-11-11 | pass, one out-of-matrix content case differs |
| 9. Transform sets, WHT, DPCM, inter lossless, transform partitions | full sets + ignored tests + 9-case partition matrix | pass |
| 10. Extended partitions | 37 decoder + 7 encoder | pass |
| 11. Palette + IntraBC | 30 | pass |
| 12. Film grain | 9 targeted + AVM gradient | pass |

The ignored oracle tests, all passing in the run above:

```text
av2::segment::tests::av2_segmentation_dav2d_byte_exact
av2::dec::tests::av2_extended_partitions_decoder_dav2d_byte_exact
av2::dec::tests::av2_film_grain_decoder_dav2d_byte_exact
av2::dec::tests::av2_segmentation_decoder_dav2d_byte_exact
av2::tests::av2_unit9_encoder_dav2d_byte_exact
av2::dec::tests::av2_unit9_decoder_dav2d_byte_exact
av2::dec::tests::av2_restoration_decoder_dav2d_byte_exact
av2::tests::av2_unit1_deblock_dav2d_byte_exact
av2::dec::tests::av2_compound_decoder_dav2d_byte_exact
av2::dec::tests::av2_unit3_decoder_dav2d_byte_exact
av2::tests::av2_unit2_cdef_dav2d_byte_exact
av2::tests::av2_unit3_encoder_dav2d_byte_exact
```

### Edge sizes and 12-bit warp

The old 2x2 frame-remainder corner observation can no longer be verified:
`dav2d` exits with SIGSEGV (rc 139) after one frame on 10-frame 66x66, 130x130
and 130x66 I420 streams, with or without loop filters. Those cells are recorded
as skipped, not as passes; our decoder still equals the encoder reconstruction
on all 10 frames.

Warped motion at 12-bit is now exact on the recorded source: 64x64 I420, 3
frames, QP 20/100/140, warp on, gives `encoder reconstruction == our decoder ==
dav2d` on every frame, with a warped block selected at QP 20 and QP 100. The
previous 12-bit warp failure is therefore not a current gap.

### Warp / motion-vector stack re-verification (2026-11-11)

The reduced in-tree `find_mv_stack` was replaced with the full AV2 v1.0.0
§7.12.2 process (single and compound candidates, derived and reference-bank
candidates, sorting/truncation, `WarpParamStack`, per-4x4 `Mvs`/`SubMvs`), and
the encoder now emits `LOCALWARP` and `EXTENDWARP` in addition to `WARPMV` and
`WARP_NEWMV`/`DELTAWARP`. See
`UNIT8_ENCODER.md` (archived unit log) §"2026-11-11 update".

| Command | Result |
| :-- | :-- |
| 21-case warp/newmv/switchable matrix (64x64/256x192 8-bit QP 20/100/140, 10/12-bit, 4:2:2/4:4:4) | 20/21 exact; one out-of-matrix 256x192 QP 20 content case differs on frame 1 |
| `python3 $ORACLE/check_av2.py quick` | 9/9 OK |
| `python3 $ORACLE/check_av2.py full` | 84/84 OK |
| `cargo test --workspace --no-fail-fast` | all targets pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | rc 0 |
| `python3 scripts/check-licenses.py` | license audit: OK |

`LOCALWARP`/`EXTENDWARP` counts are non-zero on forced-affine content (3 local
+ 2 extend on `u8/zoom.y4m` 256x192 QP 20; 2 local + 1 extend on a synthetic
rotating/zooming clip at QP 20) and those streams are byte-exact. A stock AVM
warp stream is decoded by `dav2d` (rc 0, 3 frames); our decoder stops on the
first inter frame with `BitstreamError("chroma intra mode index out of range")`,
recorded as a blocker rather than a pass.

## Stock AVM streams

The flag sets are the recorded ones in
`UNIT8_DECODER.md` (archived unit log) §"AVM attempt" (the
87-flag tool-disable list), plus `--reduced-tx-type-set=2
--reduced-tx-part-set=1` for intra/segmentation, `--enable-warped-motion=1
--enable-warp-delta=1` for warp, the recorded `--aq-mode=3` command for
segmentation, and `--film-grain-test=1` for grain.

| Stream | Input / frames | `dav2d` | Our decoder | Exact result |
| :-- | :-- | :-- | :-- | :-- |
| AVM intra, 256x192 | synthetic, 1 | rc 0 | rc 0, 1 frame | **byte-exact** |
| AVM warp, 256x192 | synthetic, 3 | rc 0 | rc 1 on the first inter frame | `BitstreamError("chroma intra mode index out of range")` |
| AVM segmentation (`--aq-mode=3`), 256x192 | synthetic, 3 | rc 0 | rc 1 after key frame | key frame differs in 1011 samples (max 1); same missing-reference error |
| AVM film grain, 64x64 | horizontal gradient, 1 | rc 0 (grain on/off) | rc 0 (grain on/off) | **byte-exact** vs `dav2d --filmgrain 1` and `--filmgrain 0` |

The key-frame 1-LSB difference on the multi-frame AVM streams is the same
intra/inter reconstruction difference already recorded in
`UNIT12_DECODER.md` (archived unit log); it is unrelated to loop
filters and remains with the filters disabled. The inter frames are not
decodable because the chroma syntax desynchronises on sub-8x8 chroma and the
chroma intra mode index lands outside the AV2 enumeration, so they are not a
conformance pass. (See the 2026-11-27 decoder expansion wave below for the landed sub-8x8 chroma fix.)

The earlier synthetic-checker film-grain row (`BitstreamError("decoded EOB 823
outside the 512-coefficient block")`) was recorded on 2026-10-29 and was not
re-run for this close-out; the gradient stream is the reproducible film-grain
evidence.

`avmdec` also decodes our own 64x64 streams for baseline, unit 5, unit 8 warp,
unit 11 palette+IntraBC and unit 12 film grain with `rc 0`, and its output
matches the encoder reconstruction byte-for-byte on all three frames of each
stream.

AVM 4:2:2/4:4:4 and 10/12-bit streams are not usable as an oracle: `dav2d`
rejects their sequence headers. Our own 4:2:2/4:4:4 and 10/12-bit streams are
verified against `dav2d` in the per-unit matrices above.

## Robustness

The decoder was probed with 24 malformed inputs built from a valid 64x64
stream: truncations at 0/1/2/4/8/16/32/64/128/half/`len-1` bytes, an overlong
8-byte ULEB128, a 7-byte ULEB128 with an out-of-range value, an oversized OBU
size (`0x7fffffff`), a zero-size OBU, a size smaller than the OBU header, an
empty tile-group payload, and pseudo-random buffers of 1/4/16/64/256/1024
bytes.

Result: **0 panics; every malformed input returned a typed error** (for
example `BitstreamError("uleb128 value exceeds 32 bits")`,
`BitstreamError("OBU size ... exceeds the remaining ... bytes")`,
`BitstreamError("unexpected end of bitstream")`). One mutation
(`obu_tiny`) left a parseable stream after the junk byte and decoded one frame;
it did not panic. The in-tree deterministic fuzz test
`av2::dec::tests::test_decoder_rejects_malformed_and_fuzzed_inputs` passes as
part of `cargo test --workspace`. There is no `cargo-fuzz` target in the
repository.

## Supported and rejected tools

Supported and verified in this close-out:

- OBU/IVF/Y4M containers; 8/10-bit plus experimental draft 12-bit; I420/I422/I444 (I400 is covered by
  the in-tree layout round trip); 64/128 superblocks; uniform tiles (1/2/4);
  intra and single-reference inter.
- Intra: DC/directional/smooth/Paeth/MRL/DIP/filter-intra/CfL/palette/IntraBC.
- Inter: DRL/NEARMV/GLOBALMV, NEWMV, 8-tap subpel, switchable subpel syntax,
  compound/wedge/CWP blending, warped motion (`WARP_NEWMV`), `INTERINTRA`,
  and decoding/prediction of `WARPMV`, `LOCALWARP` and `EXTENDWARP`.
- In-loop filters: deblock, CDEF, CCSO (including `sb_reuse_ccso`), GDF,
  PC/NS/switchable/chroma loop restoration.
- Segmentation, per-segment `ALT_Q`/`SKIP`/`GLOBALMV`, delta-Q, VAQ, VBR rate
  control.
- Film grain OBU parsing, model storage, output-side synthesis, encoder
  estimation/signalling.
- Transform-type signalling for every transform set (full and reduced 0–3),
  lossless 4x4 WHT at QP 0 on intra **and** inter blocks (`lossless_tx_size`,
  `txtp_lossless`, lossless `IDTX`), and DPCM intra prediction.
- Transform partitions `TX_PARTITION_SPLIT`, `HORZ` and `VERT` for inter luma
  blocks, with encoder RDO and per-sub-unit coefficient coding.
- Extended partitions (`H3`, `V3`, `H4A/4B`, `V4A/4B`) with partition RDO.

Rejected with a typed error (not silent misdecoding):

- non-uniform tiles, CCSO parameter `reuse` (without block-map reuse), global
  motion, reference-frame MVs, OPFL/MV refinement, adaptive MVD, SDP/extended
  SDP, FSC, CCTX/MHCCP/IBP, TIP/BAWP/CWP-implicit-mask, IST/DDT, TCQ/parity
  hiding, skip mode, global IntraBC, sub-pixel IntraBC, wedge inter-intra,
  six-parameter warp deltas, lossless palette/DIP/CfL, intra transform
  partitions, 4-way/5-way transform partitions (`HORZ4`/`VERT4`/`HORZ5`/
  `VERT5`), and per-unit NS filter banks. `WARPMV`/`LOCALWARP`/`EXTENDWARP` are implemented in both decoder and encoder (see 2026-11-27 wave below, which also landed non-uniform tiles, global motion, skip mode, sub-pixel IntraBC, wedge inter-intra, intra transform partitions, and 4-way transform partitions).

## Per-unit status

| Unit | Status | Evidence command and result | Remaining gap |
| :-- | :-- | :-- | :-- |
| 1. Deblocking | DONE | `cargo test -p rustmpeg-video --lib av2_unit1_deblock_dav2d_byte_exact -- --ignored` → pass; 63 cases | None for the recorded matrix; `dav2d` SIGSEGV on 130x66 I420/I422 is skipped |
| 2. CDEF | DONE | `... av2_unit2_cdef_dav2d_byte_exact -- --ignored` → pass; 54 cases | None for the recorded matrix |
| 3. CCSO + GDF | DONE | `... av2_unit3_decoder_dav2d_byte_exact -- --ignored` and `... av2_unit3_encoder_dav2d_byte_exact -- --ignored` → pass; 21 + 27 cases | CCSO parameter `reuse` rejected; AVM inter frames blocked |
| 4. Loop restoration | DONE | `... av2_restoration_decoder_dav2d_byte_exact -- --ignored` → pass; 28 in-tree, 29 recorded | Per-unit NS filter banks and multi-class frame filters rejected |
| 5. Segmentation, delta-Q, VAQ, rate control | DONE | `... av2_segmentation_decoder_dav2d_byte_exact -- --ignored` and `... av2_segmentation_dav2d_byte_exact -- --ignored` → pass; 18 matrix cases | Mixed-lossless segmentation and temporal map prediction are not exercised |
| 6. NEWMV + switchable subpel | DONE | `cargo test -p rustmpeg-video --lib test_encoder_newmv_and_switchable_stats` and `... test_decode_matches_encoder_recon_with_newmv...` → pass; 19-case recorded matrix; 6-case re-run 2026-11-11 with the full §7.12.2 stack | Subpel compound and `TxPartition::TxSplit` rejected |
| 7. Compound, wedge, mask blending | DONE | `... av2_compound_decoder_dav2d_byte_exact -- --ignored` → pass; 28 in-tree, 34 recorded | `JOINT_NEWMV` parsed but not emitted; subpel compound not emitted |
| 8. Warped motion (OBMC N/A) | DONE | `cargo test -p rustmpeg-video --test av2_warp` → pass; 17-case recorded matrix; 12-bit 3/3 exact; 21-case warp/newmv matrix 2026-11-11 (64x64/256x192 8-bit QP 20/100/140, 10/12-bit, 4:2:2/4:4:4) → 20/21 `encoder recon == our decoder == dav2d`, `LOCALWARP`/`EXTENDWARP` counts > 0 on affine content | Recorded matrix passes. Out of matrix: one 256x192 QP 20 frame-1 luma-only divergence in the 21-case re-verification; six-parameter warp deltas are not emitted; the §7.12.2.7 temporal motion-field scan is unreachable (`use_ref_frame_mvs = 0`, rejected otherwise); stock AVM inter streams are blocked by chroma syntax desync (WIP patch preserved, not shipped) |
| 9. Transform types, lossless WHT, DPCM, inter lossless, partitions | DONE | `... av2_unit9_encoder_dav2d_byte_exact`, `... av2_unit9_decoder_dav2d_byte_exact`, `... av2_unit9_encoder_dav2d_tx_partition` → all pass; full sets 0–3; inter lossless and `SPLIT`/`HORZ`/`VERT` partitions byte-exact, counts > 0 | Recorded matrix passes. Out of matrix: intra and 4-way/5-way transform partitions and lossless palette/DIP/CfL rejected; long transform sets not emitted |
| 10. Extended partitions + partition RDO | DONE | `... av2_extended_partitions_decoder_dav2d_byte_exact -- --ignored` → pass; 37 decoder + 7 encoder cases | Non-square luma intra is DC-only; extended search at 64x64 only; `dav2d` SIGSEGV on some 4:2:2/4:4:4 cells is skipped |
| 11. Palette, IntraBC, ISP | DONE | 30-case screen-content matrix in `UNIT11_ENCODER.md` (archived unit log); `check_av2.py full` with screen tools off → 84/84 | ISP does not exist in AV2 v1.0.0; sub-pixel/global IntraBC rejected; one IntraBC block per frame; palette cache not reused |
| 12. Film grain | DONE | `... av2_film_grain_decoder_dav2d_byte_exact -- --ignored` → pass; 9 targeted rows; AVM gradient byte-exact grain on/off | `mc_identity = 1`, `show_existing_frame`, multiple model slots, and non-slot-0 reuse not covered |
| 13. Robustness, matrix, close-out | DONE | `cargo test -p rustmpeg-video --lib av2_ -- --ignored --nocapture` → 12/12; `check_av2.py full` → 84/84; `quick` → 9/9; gates below | Unrelated VVC test flake noted above; no AV2 gap |

## Gates

Run on 2026-10-30 in the repository root:

```text
cargo fmt --all -- --check                                  -> rc 0
cargo clippy --workspace --all-targets -- -D warnings       -> rc 0
cargo test --workspace                                     -> 800 passed, 0 failed, 13 ignored
cargo test -p rustmpeg-video --lib av2_ -- --ignored       -> 13 passed, 0 failed
python3 scripts/check-licenses.py                          -> license audit: OK (all packages permissive, no copyleft)
python3 $ORACLE/check_av2.py quick                         -> 9/9 OK, exit 0
python3 $ORACLE/check_av2.py full                          -> 84/84 OK, exit 0
cargo build --release -p rustmpeg-video --examples         -> rc 0
```

These gates were re-run on 2026-11-11 for the unit-9 completion (inter lossless
and transform partitions); the earlier 2026-10-30 numbers in this section were
superseded.

The 13 ignored tests are the external-oracle tests that need `dav2d` or an AVM
stream; all 13 were run for this report and passed (the new one is
`av2::tests::av2_unit9_encoder_dav2d_tx_partition`). The workspace test count
includes the AV2 and VVC suites. The plain `cargo test --workspace` failure is
the VVC transform-selection flake described in the verdict, not an AV2 test.

## Known limitations and risks

- Units 8 and 9 carry the tool limits listed in their table rows. They are not
  accepted features; the decoder rejects the unsupported tools with typed
  errors rather than misdecoding.
- AVM inter frames differ from `dav2d` even with loop filters disabled; the
  difference is the unrelated intra/inter reconstruction gap, not a filter
  defect.
- *(Historical pre-wave note: the reduced `find_mv_stack` was replaced by the full AV2 v1.0.0 §7.12.2 process; see above.)*
- The encoder emits at most one IntraBC block per frame and never reuses palette
  cache entries.
- No `unsafe`, no new dependency, no native build step, and no third-party code
  was added by units 1–13.

## Decoder expansion wave (2026-11-27, verified)

The following AV2 v1.0.0 decoder capabilities were implemented from the
normative AV2 Specification v1.0.0 without adding dependencies or `unsafe`:

- Sub-8x8 chroma propagation (`HasChroma`, `ChromaMiRow`, `ChromaMiCol`,
  `ChromaMiSize`) across `decode_partition_node` and all leaf decoders
  (intra, lossless intra, inter, IntraBC), plus `is_cfl_allowed` 32x32 gating
  and chroma directional `uv_angle` propagation (§5.20.3.1, §5.20.5.6).
- Normative quantization matrices (`setup_qm_params`, `SegQMLevel` per-segment
  selection, `QmTables::for_level` wired into `CoefDecodeParams` and
  `dequantize_coef`, §5.18.6.2, §7.15.1, §9.4).
- Global motion parameter decoding (`global_motion_params`, `scale_warp_model`,
  `read_global_param`, `setup_shear` validation) and `GLOBALMV` warped/MV
  prediction (§5.18.9, §7.13.3).
- Non-uniform tile layouts (`!uniform_tile_spacing_flag`), explicit frame tile
  layouts, partial and multi-tile-group frame assembly (`parse_tile_group_slice`),
  reference-derived frame sizes (`frame_size_with_refs`), frame-level DRL and
  BVP DRL bit count changes, and CCSO parameter reuse (§5.18.2, §5.18.7.3,
  §5.18.7.12, §5.19).
- Transposed DIP prediction (§7.13.2.5), inter-intra and warp inter-intra wedge
  blending (§7.13.3.14), sub-pixel IntraBC prediction (§7.13.3.1), multi-chunk
  inter `lossless_tx_size`, 4-way transform partitions (`TxH4`/`TxV4`), and
  IntraBC / intra transform partitioning (§5.20.6.3, §7.14.2).
- Skip mode (`skip_mode_params`, `read_skip_mode`, `skip_drl_mode`, single and
  compound average skip prediction, §5.18.8.2, §5.20.5.9).

Post-patch verification & fixes applied:
- `WedgeTables::new()` (`wedge.rs`): updated `n_bs` from hardcoded `22` to
  `N_BS_SIZES` (`31`) so extended block sizes (`Bs8x64`, `Bs64x8`, etc.) have
  wedge masks.
- `decode_partition_node` / `decode_inter_block` (`dec/frame.rs`): fixed
  `skip_mode` block-size condition (`bw4 * bh4 > 2`), forced `is_intra = false`
  when `layout != I400 && bs != chroma.bs`, coded `skip_txfm` with `+3` context
  offset when `skip_mode` is active, and decoded `tx_partition` for non-skipped
  `skip_mode` blocks.
- Pre-existing encoder/decoder/filter fixes included in this wave:
  - `NEWMV_NEWMV` (`frame.rs`): fixed compound MV residual encoding order
    (`encode_mv_magnitude` for both MVs followed by bypass signs
    `dy0, dx0, dy1, dx1`), matching `dec/frame.rs` and `dav2d`.
  - CWP `NEAR_NEARMV` (`frame.rs`): fixed `compound_mode == 18` RDO to derive
    its two predictors from single-reference `mv_stack` lists instead of the
    compound stack (`1080p_qp100_3f` `rec` now matches `dav2d`).
  - `TX_CLASS_H` / `TX_CLASS_V` (`dec/syntax.rs`): fixed `decode_coefs`
    coordinate mapping, `hi_to_low`, `xy` context, `br_y_tok_lf(7)`, adaptive
    `dc_sign` on `y == 0`, and `lvl_stride = 32` (`x * 32 + y`).
  - CDEF (`cdef.rs`): fixed `find_cdef_direction` and
    `cdef_filter_block_normative` to use `coded_width`/`coded_height` instead of
    display bounds, and fixed the 8x8 skip check to use
    `BlockDeblockInfo::skip` (`!skip_txfm`) instead of `lr_noskip`.
  - Intra prediction (`ipred.rs`, `dec/frame.rs`): fixed `mrl_idx` local
    buffer offset underflow (`conv = |k| (k + 5) as usize`) and replaced the
    static trailing-zeros edge check with `sb_decoded_rows` bitmask tracking
    for exact `have_tr`/`have_bl` availability across `PARTITION_V`/`PARTITION_H`.
  - Implicit reference frame map (`dec/hls.rs`, `dec/mod.rs`): implemented
    `get_ref_frames_implicit` (`explicit_ref_frame_map == 0`) with `tlayer_id`/
    `mlayer_id` tracking in `RefFrameInfo`.
- Gates verified in this tree: `cargo fmt --all -- --check`,
  `cargo check --workspace`,
  `cargo clippy --workspace --all-targets -- -D warnings`,
  `cargo test --workspace` (820 passed, 0 failed; the `rustmpeg-video` library
  run is 340 passed and 13 ignored), and `python3 scripts/check-licenses.py`.
- Oracle checks re-run against `dav2d` `bff8e5c`:
  `DAV2D=$DAV2D cargo test -p rustmpeg-video --lib av2_ -- --ignored`
  reports 13 passed and 0 failed. The `verify_av2.py` harness used during
  development is external to this repository and is not part of this record.
- Remaining stock AVM (`avmenc` `917ddae`) gaps: multi-frame `256x192`
  with `--enable-warped-motion=0` decodes all 3 frames (`Key`, `Inter`, `Inter`)
  when unsupported tools are disabled, though `warped_motion` (`invalid warped-motion model`
  on frame 3) and some `avmenc` bitstreams (`avm64` right-edge `Bs4x8`,
  `256x192` `qp=100` `frame 0`) still diverge from `dav2d`.
