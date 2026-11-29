# License audit — 2026-11-29

Scope: the entire `rustmpeg-next` workspace (all 8 crates, 236 Rust source
files, manifests, lockfile, tests, fixtures, and 138-package dependency graph),
plus a cross-repository clean-room provenance comparison against 10 upstream
reference repositories (`FFmpeg`, `OpenVVC`, `VVdeC`, `libjxl`, `jxl-oxide`,
`libopus`, `Symphonia`, `libFLAC`, `OpenAPV`, and `liblc3`).

Verdict: **zero poisonous / copyleft code found**. All 138 cargo packages are
permissive; no GPL, LGPL, AGPL, MPL, SSPL, BUSL, or CDLA code or dependency is
present anywhere in the repository. Zero source code from `FFmpeg` (LGPL/GPL),
`OpenVVC` (LGPL), or `Symphonia` (MPL-2.0) was found across any crate. All
permissive third-party derivations identified during the audit are recorded with
attribution in [`THIRD_PARTY.md`](../THIRD_PARTY.md) and [`NOTICE`](../NOTICE).

This is an engineering audit, not legal advice.

## Method

1. `cargo metadata --format-version 1` and `python3 scripts/check-licenses.py`:
   SPDX-expression evaluation against the allowlist across all 138 packages,
   all 8 workspace crates (`ROOT_PACKAGES`), all 236 Rust source file
   SPDX headers, and all 3 RFC 7932 Brotli normative-data SHA-256 checksums.
2. `Cargo.lock` inspection for native build tooling (`cc`, `cmake`, `bindgen`,
   `nasm`) and known C/assembly crates (`ring`, `rustls`, `quinn`).
3. Forensic cross-repository comparison (comment n-grams, token shingles,
   identifier patterns, constant/table matching, and manual code review) against
   cloned upstream repositories:
   - `rustmpeg-video` (`vvc/`, `apv/`, `av2/`) vs. `FFmpeg`, `OpenVVC`, `VVdeC`, `OpenAPV`;
   - `rustmpeg-image` (`jxl/`, `exr/`) vs. `libjxl`, `jxl-oxide`, `FFmpeg`;
   - `rustmpeg-audio` (`opus/`, `flac/`, `lc3/`, `iamf/`, `pcm/`) vs. `FFmpeg`, `libopus`, `libFLAC`, `Symphonia`, `liblc3`;
   - `rustmpeg-format`, `rustmpeg-core`, `rustmpeg-vulkan`, `rustmpeg-cli`, `rustmpeg` vs. `FFmpeg`, `Symphonia`.

## Results

### Dependencies and workspace manifests

- **138** cargo packages in `cargo metadata` (8 workspace crates + 130 external crates).
- License expressions are all permissive combinations of Apache-2.0, MIT,
  BSD-2-Clause, BSD-3-Clause, ISC, Zlib, Unlicense, and Unicode-3.0.
- No package offers GPL/LGPL/AGPL/MPL/SSPL/BUSL/CDLA; no forbidden token
  appears anywhere in the dependency graph.
- `Cargo.lock` contains no `cc`, `cmake`, `bindgen`, `nasm`, `ring`, `rustls`,
  `quinn`, or `webpki-root-certs`.
- The GPU stack is pure Rust: `wgpu` (safe Vulkan bindings) with `naga` (runtime
  WGSL parsing and validation). `ash` and `gpu-allocator` are transitive through
  `wgpu-hal` with no native C/C++ build step.
- All **8** workspace crates inherit `publish = true` from the root `Cargo.toml`.
  Five crates (`rustmpeg`, `rustmpeg-cli`, `rustmpeg-core`, `rustmpeg-format`,
  `rustmpeg-vulkan`) declare `Apache-2.0`; `rustmpeg-audio` and `rustmpeg-image`
  declare `Apache-2.0 AND BSD-3-Clause`; `rustmpeg-video` declares
  `Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause`.

### Source in the repository

| Component | Origin | License | Status |
| :-- | :-- | :-- | :-- |
| `rustmpeg` (facade) & `rustmpeg-cli` | Original | Apache-2.0 | Verified clean |
| `rustmpeg-core` | Original (`no_std` + `alloc`) | Apache-2.0 | Verified clean |
| `rustmpeg-format` (EBML, Matroska/WebM, ISOBMFF/CMAF, `vvcC`) | Original (RFC 8794/9559, ISO/IEC 14496-12/15) | Apache-2.0 | Verified clean vs. FFmpeg & Symphonia |
| `rustmpeg-vulkan` (WGSL kernels, scheduler) | Original (Vulkan / WGSL) | Apache-2.0 | Verified clean vs. FFmpeg & Symphonia |
| VVC module (`rustmpeg-video/src/vvc/`) | VTM 24.0 algorithms & tables + original Rust (`bits.rs`, `scaling_list.rs`, `wp_vb.rs`) | Apache-2.0 + BSD-3-Clause | Verified clean vs. FFmpeg/OpenVVC/VVdeC; recorded in `THIRD_PARTY.md` |
| AV2 encoder & decoder (`rustmpeg-video/src/av2/`) | Original Rust + `dav2d` conformance data/tables (VideoLAN, dav2d authors, Two Orioles, LLC) | Apache-2.0 + BSD-2-Clause | Verified clean vs. FFmpeg; recorded in `THIRD_PARTY.md` |
| APV encoder & decoder (`rustmpeg-video/src/apv/`) | Original (RFC 9924) | Apache-2.0 | Verified clean vs. FFmpeg & OpenAPV |
| APV conformance vector (`tests/data/apv/qp_F.apv`) | OpenAPV `test/bitstream/qp_F.apv` | BSD-3-Clause | Test data only; recorded in `THIRD_PARTY.md` & `NOTICE` |
| JPEG XL (`rustmpeg-image/src/jxl/`) | Original Rust + `jxl-oxide` portions + `libjxl` tables/spline budget + RFC 7932 Brotli data | Apache-2.0 + BSD-3-Clause | Verified clean vs. FFmpeg; `jxl-oxide`, `libjxl`, RFC 7932 recorded in `THIRD_PARTY.md` |
| OpenEXR (`rustmpeg-image/src/exr/`) | OpenEXR 3.5.2 `OpenEXRCore` algorithms/tables + independent RFC 1950/1951 `deflate.rs` | Apache-2.0 + BSD-3-Clause | Verified clean vs. FFmpeg; recorded in `THIRD_PARTY.md` |
| FLAC encoder & decoder (`rustmpeg-audio/src/flac/`) | Original (RFC 9639 / RFC 3533) | Apache-2.0 | Verified clean vs. FFmpeg, libFLAC & Symphonia |
| Opus SILK & CELT algorithms (`rustmpeg-audio/src/opus/`) | Original (RFC 6716); `RangeEncoder`, `SilkPacketDecoder`, `SilkNbEncoder`, CELT primitives | Apache-2.0 | Verified clean vs. FFmpeg & libopus algorithms |
| Opus SILK/CELT tables & defs (`silk/{tables*,define,structs}.rs`, `celt/mode_data.rs`) | RFC 6716 Appendix A / `libopus` / `rusty-opus` | Apache-2.0 + BSD-3-Clause | Recorded in `THIRD_PARTY.md` with full BSD-3-Clause notice |
| LC3 & LC3plus (`rustmpeg-audio/src/lc3/`) | `liblc3` normative tables & decoder portions (`spec/sns/tns/ltpf.rs`); original encoder (`enc*.rs`) & `plus.rs` | Apache-2.0 | Recorded in `THIRD_PARTY.md` & per-file Google LLC notices |
| IAMF, LPCM, procedural synth (`rustmpeg-audio/src/{iamf*,pcm/,synth.rs}`) | Original (IAMF v2.0.0) | Apache-2.0 | Verified clean vs. FFmpeg |
| Test fixtures (`crates/*/tests/data/`) | Generated media data (except OpenAPV vector) | N/A | Non-code oracle outputs |

### Per-file SPDX summary

- **236** Rust source files checked under `crates/`:
  - **162** files: `Apache-2.0`
  - **45** files: `Apache-2.0 AND BSD-2-Clause`
  - **29** files: `Apache-2.0 AND BSD-3-Clause`

## Fixes applied during the 2026-11-29 audit

1. **Attributed `jxl-oxide` (MIT OR Apache-2.0) and `libjxl` (BSD-3-Clause)** in
   `THIRD_PARTY.md`, `NOTICE`, `LICENSING.md`, `Licenses/README.md`, `AGENTS.md`,
   and `crates/rustmpeg-image/src/jxl/*.rs` headers; removed inaccurate
   "clean-room" claims on derived JXL/EXR files.
2. **Expanded `liblc3` (Apache-2.0) attribution** to cover the four derived LC3
   decoder files (`spec.rs`, `sns.rs`, `tns.rs`, `ltpf.rs`) alongside the
   normative tables.
3. **Completed `dav2d` (BSD-2-Clause) attribution** with `Two Orioles, LLC` and
   expanded scope to include `av2/dec/`.
4. **Completed Opus SILK BSD-3-Clause attribution** (`silk/structs.rs`,
   `silk/define.rs`, and full BSD-3-Clause license text in `THIRD_PARTY.md`).
5. **Normalized VTM copyright years** to `2010-2020` in
   `vvc/{inter,lfnst,predict,transform}.rs` and removed over-tagged
   `BSD-3-Clause` SPDX headers from original VVC example wrappers.
6. **Hardened `AGENTS.md` and `LICENSING.md`** to strictly prohibit reading
   source code from FFmpeg or any copyleft/poisonous repository during
   development (with an immediate session-stop rule).
7. **Updated `scripts/check-licenses.py`** so all 8 workspace crates (including
   `rustmpeg` and `rustmpeg-cli`) are validated in `ROOT_PACKAGES`.

## Reproduce

```bash
python3 scripts/check-licenses.py
cargo tree -i ring        # must report no matching package
grep -n 'name = "cc"\|name = "cmake"\|name = "bindgen"\|name = "nasm"' Cargo.lock
grep -rIl 'SPDX-License-Identifier' --include='*.rs' crates | wc -l
```
