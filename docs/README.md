# Documentation

This directory is reader-facing: everything here is for users, integrators, and
contributors of `rustmpeg-next`. Agent working notes, wave plans, and task
briefs live in the local, git-ignored `docsagents/` workspace, which is not part
of this repository.

Start with [`CONCEPT.md`](CONCEPT.md) for the product scope and supported
standard matrix, then pick the topic you need. Each document owns one area so
status, limits, and commands are not duplicated across files.

Recorded commands use path placeholders instead of machine-specific paths:
`$REPO` is the repository root, `$ORACLE` the directory holding external oracle
builds (`dav2d`, AVM, `vvc-conf`), `$DOCS` the directory holding downloaded
specifications, and `$WORK` a scratch directory.

## Architecture and scope

| Document | Content |
| :-- | :-- |
| [`CONCEPT.md`](CONCEPT.md) | Product specification: crate layering, codec/container matrix, rolling-window policy, CPU/GPU split |
| [`../README.md`](../README.md) | Public overview, quickstart build commands, support summary |
| [`../AGENTS.md`](../AGENTS.md) | Contributor and agent rules: provenance, licensing, dependency policy, checks, GPU contract |

## Codecs

| Document | Content |
| :-- | :-- |
| [`VVC-INTRA-PROFILE.md`](VVC-INTRA-PROFILE.md) | Exact H.266/VVC intra subset that is implemented and conformant |
| [`vvc/STATUS.md`](vvc/STATUS.md) | VVC implementation status, measured conformance matrix, known failures |
| [`vvc/CITATION_LOG.md`](vvc/CITATION_LOG.md) | Per-feature citation log: H.266 clause and VTM 24.0 file for every table and algorithm |
| [`AV2-RELEASE.md`](AV2-RELEASE.md) | AV2 release readiness, per-unit conformance table, and decoder/encoder status |
| [`APV.md`](APV.md) | APV (RFC 9924) intra codec: scope, limits, bitstream, verification |
| [`AUDIO-STATUS.md`](AUDIO-STATUS.md) | Audio implementation and verification status across all 6 components (FLAC, LPCM, LC3, LC3plus, Opus, IAMF/OAR) |
| [`JXL.md`](JXL.md) | JPEG XL (ISO/IEC 18181-1 & 18181-2) decoder, encoder, `moxcms` CMS, and verification |
| [`OPENEXR.md`](OPENEXR.md) | OpenEXR v2/v3 decoder and encoder (13 codecs including clean-room ITU-T T.814 `HTJ2K256`/`HTJ2K32`), oracle verification |

## Containers, configuration, and operations

| Document | Content |
| :-- | :-- |
| [`ISOBMFF.md`](ISOBMFF.md) | ISOBMFF/CMAF reader and writers: supported boxes, limits, verification |
| [`configs/CONFIG.md`](configs/CONFIG.md) | CLI commands, examples, environment variables, configuration structs, offline build |
| [`benchmarks/BENCHMARK.md`](benchmarks/BENCHMARK.md) | CI benchmark methodology, reproduction, and historical runs |
| [`faq/FAQ.md`](faq/FAQ.md) | Short answers: toolchain, no C dependencies, conformance, oracles, adding a codec, licensing, GPU policy |

## Licensing and provenance

| Document | Content |
| :-- | :-- |
| [`../LICENSING.md`](../LICENSING.md) | Licensing policy, allowed SPDX expressions, and decision rule |
| [`../THIRD_PARTY.md`](../THIRD_PARTY.md) | Full third-party license texts, scopes, and attribution |
| [`../NOTICE`](../NOTICE) | Project and third-party attribution |
| [`../Licenses/README.md`](../Licenses/README.md) | Bundled license texts and `scripts/check-licenses.py` usage |

## Verification records

Run the generated AV2/VVC differential smoke matrix with external reference
decoders (no oracle is linked into rustmpeg):

```bash
cargo build --release -p rustmpeg-video --examples
python3 scripts/check-video-conformance.py \
    --dav2d "$DAV2D" --avmdec "$AVMDEC" --vtm "$VTM" --vvdec "$VVDEC" \
    --work-dir "$WORK"
```

The runner checks decoded frame sizes and counts, compares reconstruction bytes,
and preserves commands, outputs, and a JSON report in a fresh scratch directory.
`--av2-input` and `--vvc-input` accept independent IVF and 8/10-bit Annex-B
streams. To generate the five independent AV2 key/inter/warp/averaged-CDF probes, run
`python3 scripts/generate-av2-oracle-fixtures.py --avmenc "$AVMENC" --out "$WORK/av2-fixtures"`
with AVM v1.0.0; supply each resulting IVF separately to `--av2-input`.
To reproduce the nine independent 10-bit VVC inter probes (five-picture flat
RA, LD and LDP, LD/LDP with AUD, textured RA, and 17-picture flat RA/LD/LDP), run
`python3 scripts/generate-vvc-oracle-fixtures.py --vtmenc "$VTMENC" --config-dir "$VTM_CFG" --out "$WORK/vvc-fixtures"`
with VTM 24.0 and its stock encoder configurations. Pass
`--vvc-manifest "$WORK/vvc-fixtures/manifest.json"` to the differential runner
to verify the input SHA-256 digests and expected decoded byte counts. The
generator records geometry, frame counts, and encoder commands; it imports
no binary fixtures.
The warp probe and generated multi-superblock warp case are exact regressions. `--case` selects named cases; `--experimental-av2-12bit` separately
exercises draft syntax outside AV2 v1.0.0. For normative AV2 profiles use
`dav2d` `cef3280` or a verified compatible revision. Missing or failing oracles
are never counted as matching output. This is a smoke matrix, not full
standards conformance.

| Document | Content |
| :-- | :-- |
| [`../NOTES.md`](../NOTES.md) | Engineering notes, GPU measurements, and video/container implementation history |
| [`../VERIFICATION_DEBT.md`](../VERIFICATION_DEBT.md) | H.266/VVC verification debt and external conformance commands |
