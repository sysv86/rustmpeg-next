<p align="center">
  <img src="docs/icons/rustmpeg.svg" alt="rustmpeg-next" width="440">
</p>

<p align="center">
  <a href="https://github.com/sysv86/rustmpeg-next/blob/main/Cargo.toml#L15"><img src="docs/icons/version.svg" alt="version" height="32"></a>
  <a href="https://crates.io/crates/rustmpeg"><img src="docs/icons/crates.svg" alt="crates.io downloads" height="32"></a>
  <a href="https://github.com/sysv86/rustmpeg-next/releases"><img src="docs/icons/github.svg" alt="GitHub release downloads" height="32"></a>
</p>

- <a href="docs/"><img src="docs/icons/icon-books.svg" alt="" width="20" height="20" align="middle"></a>&nbsp;&nbsp;[Docs](docs/) — architecture, codecs, and status
- <a href="docs/benchmarks/BENCHMARK.md"><img src="docs/icons/icon-benchmark.svg" alt="" width="20" height="20" align="middle"></a>&nbsp;&nbsp;[Benchmarks](docs/benchmarks/BENCHMARK.md) — measured BD-rate and speed
- <a href="docs/configs/CONFIG.md"><img src="docs/icons/icon-settings.svg" alt="" width="20" height="20" align="middle"></a>&nbsp;&nbsp;[Config](docs/configs/CONFIG.md) — CLI, options, and offline build
- <a href="docs/faq/FAQ.md"><img src="docs/icons/icon-faq.svg" alt="" width="20" height="20" align="middle"></a>&nbsp;&nbsp;[FAQ](docs/faq/FAQ.md) — common build and codec questions

> **Status: archived (final release `0.1.0-beta.1`).** This repository and its
> crates are archived and no longer actively maintained. This final release is
> published as-is.

A Rust-only multimedia framework built from the standards, not ported from
FFmpeg: demux, decode, filter, encode, mux, and transport. Pre-alpha.

## Try it

```sh
cargo build --release --workspace
cargo run -p rustmpeg-cli -- version
cargo run -p rustmpeg-video --example vvc_dump -- 64 64 26 3 /tmp/out \
    --bit-depth 8 --chroma-format 420
cargo run -p rustmpeg-video --example vvc_decode -- /tmp/out.vvc /tmp/out.yuv
```

Nightly is pinned in `rust-toolchain.toml` (`std::simd`). More commands:
[docs/configs/CONFIG.md](docs/configs/CONFIG.md).

## Support

| Area | Implemented | Status |
| :-- | :-- | :-- |
| Containers | Matroska/WebM, ISOBMFF/CMAF | demux + mux |
| Video | H.266/VVC (intra + multi-tool P/B + general decoder, VTM 24.0 + VVdeC exact), AV2 (intra/inter/tiles/filters/grain, AVM + dav2d exact), APV intra | beta |
| Audio | Opus (SILK + CELT + Hybrid + Multistream + CELT/SILK encoders), FLAC, LPCM, LC3/LC3plus, IAMF/OAR | stable across all 6 audio components ([verified scopes](docs/AUDIO-STATUS.md)) |
| Image | JPEG XL (`JxlDecoder` + `JxlEncoder`), OpenEXR (`ExrDecoder` + `ExrEncoder`, 13 codecs incl. HTJ2K256/HTJ2K32), `moxcms` | stable ([JXL](docs/JXL.md), [OpenEXR](docs/OPENEXR.md)) |
| Transport | — | planned |
| GPU | Vulkan Compute (`wgpu`/`naga`, pooled VRAM pipeline: RGBA/I420, bilinear/bicubic scale, HDR10 PQ→SDR tone map, AV2 deblock, SSE/SAD metrics, calibrated scheduler) | beta (verified bit-exact, 1.8x–20x measured GPU speedup) |

## Status

Pre-alpha. Self-reported workspace completion is in the footer and in
[`docs/status.json`](docs/status.json); conformance is claimed only where an
external oracle was run ([VVC status](docs/vvc/STATUS.md)).

## Releases

A `v<version>` tag or a manual `Release` workflow run verifies the tree
(`cargo fmt`, `clippy`, tests, license audit), builds the release examples, and
publishes a GitHub Release with the source archive, the example binaries, and
their checksums. Crates are published in dependency order only when the
`CARGO_REGISTRY_TOKEN` repository secret is configured; otherwise the step
records the skip in the run summary.

## License

Apache-2.0. Recorded permissive third-party derivations: VTM 24.0 (BSD-3-Clause,
VVC), `dav2d` (BSD-2-Clause, AV2), `liblc3` (Apache-2.0, LC3 tables and decoder
portions), OpenEXR 3.5.2 `OpenEXRCore` (BSD-3-Clause, OpenEXR), `jxl-oxide`
(MIT OR Apache-2.0) and `libjxl` (BSD-3-Clause) portions plus normative RFC 7932
Brotli dictionary data (BSD-3-Clause, JPEG XL), RFC 6716 Appendix A / `libopus`
/ `rusty-opus` normative tables and definitions (BSD-3-Clause, Opus), and one
OpenAPV test vector (BSD-3-Clause). See [`THIRD_PARTY.md`](THIRD_PARTY.md) and
[`NOTICE`](NOTICE).

<p align="center"><sub><!-- STATS:START -->Rust lines: 225,816 · workspace completion: 88% · unsafe: 0 · source tokens: ~2,122,665 (chars/4)<!-- STATS:END --></sub></p>

