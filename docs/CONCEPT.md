# Concept and specification of the rustmpeg-next multimedia framework formats

## Architectural doctrine and basic principles

rustmpeg-next is a high-performance, full-cycle multimedia framework (demuxing, decoding, filtering, encoding, muxing, and network transport) built independently in Rust without using the FFmpeg codebase (with recorded permissive third-party derivations in `THIRD_PARTY.md`) and without unsafe C/C++ wrappers (`*-sys` crates). The FFmpeg toolkit serves exclusively as an algorithmic and reference baseline for cross-validating output streams and verifying specification compliance.

### Rolling-Window Obsolescence policy

Classic multimedia frameworks (FFmpeg, GStreamer) carry a quarter-century of technical debt by supporting hundreds of legacy formats, which critically expands the attack surface and prevents deep optimization of the data pipeline. The rustmpeg-next architecture introduces a strict "one task — one current generation of the standard" doctrine with zero backward compatibility. Formats and codecs from previous generations (MPEG-2, H.264/AVC, H.265/HEVC, AV1, VP8, VP9, MP3, Vorbis, AAC, AC-3, DTS, JPEG, PNG, WebP, AVI, FLV) are forcibly blocked at the architectural level and are never included in the software core. The lifecycle of every supported standard follows the Hard Drop rule: once the next generation of a codec is standardized and stabilized in production, its predecessor is marked Deprecated for exactly one minor release and then physically removed from the source tree. The AOMedia slot is occupied by AV2: AV1 is not implemented and is excluded from the matrix together with the still-image profile that depends on it (AVIF).

### Memory safety, SIMD, and the hardware stack

Container and bitstream parsers have historically formed the primary memory-vulnerability zone (buffer overflow, integer overflow, use-after-free) in C/C++ multimedia libraries. In rustmpeg-next, the `#![forbid(unsafe_code)]` compiler directive is mandatory in demuxers, header parsers, and containers. Packet routing is built on the tokio asynchronous runtime and immutable shared `Arc<[u8]>` slices, which guarantees zero-copy data reads without redundant allocations or thread blocking.
To reach performance parity with low-level C implementations and external assemblers (NASM), the project rejects automatic translation via C2Rust, which produces unsafe code in early translations, relying instead on pure vectorization and a unified GPU stack. Compute cores use compiler autovectorization and the cross-platform `std::simd` module (portable_simd), which provides direct access to LLVM vector intrinsics on x86_64, aarch64, and wasm32 architectures. Reference Rust implementations (symphonia, zune-jpeg, png) demonstrate that this approach delivers decoding speed at parity with or 10–50% higher than FFmpeg's C code while fully preserving memory safety. Hardware acceleration rejects fragmented platform APIs (VA-API, NVDEC/NVENC, VideoToolbox, DXVA2) and fixed-function Vulkan Video in favour of a single cross-platform compute backend: Vulkan Compute through `wgpu`, with WGSL kernels compiled at runtime by `naga`. Vulkan Video is not used because its codec operations cover only AV1, H.264/AVC, H.265/HEVC, and VP9 — none of the codecs in the matrix. Frame-level block-parallel stages run as compute kernels when they are measured to be faster; parsing, entropy coding, block decisions, and per-block work stay on the CPU. The same GPU stack is designed to perform colour correction, scaling, and HDR tone mapping (SMPTE ST 2094-50).

## Video codec matrix

The video stack is divided strictly into three functional domains: mass delivery and web streaming, ultra-high-density broadcasting (UHD/8K), and professional studio production (Mezzanine/Production). Software support for H.264/AVC and H.265/HEVC is completely excluded, including hardware passthrough: a legacy codec does not enter the tree even as a fixed-function path. The VP8, VP9, MPEG-2, ProRes, and DNxHD codecs are rejected definitively.

| Codec | Application domain | Status in rustmpeg-next | Technical rationale and hardware profile | Hard Drop trigger |
| :---- | :---- | :---- | :---- | :---- |
| **AV2** | Next-generation streaming, AR/VR, 8K VOD | Primary (experimental software encoder/decoder; Vulkan Compute metrics) | The AOMedia specification finalized in 2026 defines 8- and 10-bit streams; the existing draft 12-bit path is experimental and outside v1.0.0. Designated as the main video codec of the architecture. The software core is written in safe Rust; frame-level metrics are accelerated and the opt-in deblocking kernel is bit-exact but currently slower than the CPU. Recorded odd and non-superblock-aligned sizes, the independent warped-inter probe and two flat single-tile averaged-CDF probes pass reconstruction checks; scaled warp and multi-tile averaging remain unsupported. | Release of the next AOMedia standard generation. |
| **H.266 / VVC** | Ultra-high resolutions (4K/8K), DVB/OTT broadcasting | Primary (intra subset + multi-tool P/B encoder + general decoder; full VVC pending) | Direct replacement for the outdated H.265/HEVC. Supports 8/10/12-bit profiles, 4:0:0/4:2:0/4:2:2/4:4:4 subsampling, and vvc1/vvcC/Annex-B packaging (ISOBMFF `vvcC` implemented in `rustmpeg-format`). Vulkan Compute accelerates RGBA→I420 and metrics; transforms, prediction, and CABAC stay on the CPU until a whole-frame VRAM-resident batch exists. Fixed-function vendor APIs are not used. | Release and hardware adoption of the ITU-T H.267 (ECM) standard. |
| **APV (RFC 9924)** | Studio editing (NLE), RAW capture, ultra-low latency | Implemented (Mezzanine / Pro Video; intra encoder + decoder, experimental, CPU) | Open SMPTE / IETF RFC 9924 standard (ASWF OpenAPV reference), displacing closed Apple ProRes and Avid DNxHR. Intra-only visually lossless compression with support for 2K/4K/8K, 10–16-bit depth, color layouts from 4:0:0 to 4:4:4:4, and independent frame tiling. Planned acceleration through Vulkan Compute shaders once the core exists. | Standardization of a new generation of SMPTE/IETF intra-frame codecs. |

## Heterogeneous CPU/GPU execution

Acceleration is scheduled per stage, not per codec. At startup the framework builds two capability profiles:

- **CPU:** available SIMD width, core count, cache sizes, and the measured cost of the baseline `std::simd` kernels.
- **GPU:** adapter limits, workgroup sizes, memory heaps, queue capabilities, and the measured cost of dispatch and read-back.

A stage is placed on the GPU only when its total cost, including transfer, dispatch, synchronization, and read-back, is lower than the CPU cost by a measured margin. The default split is:

- **CPU:** bitstream parsing, entropy coding (CABAC, range coding, APV entropy), block-level decisions, reference management, and control flow. These stages are serial or branch-heavy and do not vectorize.
- **GPU:** colour conversion, scaling, tone mapping, distortion metrics, and loop filters whose parameters are already decided, plus transforms/prediction/motion compensation only when they operate on a whole-frame or whole-tile batch that is already resident in VRAM. These stages are block-parallel but must be issued as large batches.

Per-block dispatch is forbidden: at 32x32 or 64x64 the upload, dispatch, and read-back cost more than the arithmetic. The AV2 deblocking filter was implemented on both paths as a reference; it is bit-exact on the GPU, but the transfer-bound path is slower at 640x360 through 4K, so the CPU filter remains the default.

Frames and coefficient planes should stay in VRAM between consecutive GPU stages, so a decode or encode pass performs one upload and one read-back per pass rather than a round trip per kernel. The runtime provides a batched submission recorder for this. Small pictures, short clips, and machines without a usable adapter run the same pipeline on the CPU through the `std::simd` fallback. Both paths must be bit-exact: every GPU kernel is validated against a CPU reference, and a mismatch disables the GPU path rather than changing the output.

The full mandatory rules for future codecs and codec updates are in [`AGENTS.md`](../AGENTS.md#heterogeneous-cpugpu-execution). GPU acceleration is relevant to video codecs today (AV2 and H.266/VVC; APV runs on the CPU until a measured whole-frame GPU win exists). Audio codecs, containers, and network transports stay on the CPU.

## Audio codec matrix and spatial audio

The audio subsystem completely breaks with the psychoacoustic models of the late 1990s and with proprietary object-based formats. The MP1, MP2, MP3, Vorbis, all AAC profiles (LC, HE v1/v2), the Dolby family (AC-3, E-AC-3, Atmos), DTS, ALAC, WavPack, ADPCM, and Bluetooth SBC codecs are removed from the architecture. Although the IAMF specification formally permits the use of legacy AAC-LC for backward compatibility, the rustmpeg-next parser forcibly rejects such streams, allowing only combinations with Opus, FLAC, or LPCM inside immersive containers. All six audio components are stable within their verified scopes in [`AUDIO-STATUS.md`](AUDIO-STATUS.md).

| Format / Codec | Application domain | Status in rustmpeg-next | Technical rationale and architectural features |
| :---- | :---- | :---- | :---- |
| **Opus** | Streaming, VoIP, WebRTC, game audio, media containers | Stable (SILK + CELT + Hybrid + Multistream decoder; CELT 48 kHz & SILK NB encoders; redundancy + PLC) | Outperforms AAC-LC, HE-AAC, and Vorbis at all bitrates with minimal algorithmic delay. Serves as the only universal lossy audio codec for stationary and web scenarios. |
| **IAMF (Eclipsa Audio)** | Spatial audio (3D Audio), home theater, VR/AR | Stable (LPCM/FLAC/Opus codecs, scalable channel layouts, Ambisonics FOA/HOA, Mix Presentations, Parameter Blocks, OAR renderer) | Open, royalty-free AOMedia container and metadata standard (v1.1 / v2.0) replacing Dolby Atmos and MPEG-H 3D Audio. Encapsulates Opus, FLAC, or LPCM streams with channel layers and Ambisonics scenes rendered via the Open Audio Renderer (OAR). |
| **FLAC & LPCM** | Archival storage, studio mastering, inter-node exchange | Stable (Lossless / Raw: native + Ogg FLAC with VORBIS_COMMENT/PADDING; all 10 LE/BE integer & float LPCM formats) | Lossless compression (FLAC 4–32 bit, 1–8 ch, RFC 9639) and raw interleaved LPCM streams (`S16`/`S24`/`S32`/`F32`/`F64` LE and BE). |
| **LC3 / LC3plus** | Wireless audio (Bluetooth LE Audio, Auracast), IoT | Stable (LC3 7.5/10 ms + LC3plus 2.5/5 ms normal & 48/96 kHz HR, 1–8 ch, 16/24/32-bit, PLC) | Mandatory Bluetooth LE Audio codec replacing SBC, extended with ETSI TS 103 634 LC3plus short-frame and High-Resolution modes. |

## Image format and texture matrix

Unlike FFmpeg, where image handling has historically been built as a special case of single-frame video with legacy 8-bit color spaces, rustmpeg-next separates graphics into a specialized pipeline with HDR support by default, wide color gamuts (Display P3, Rec.2020), and pure-Rust color management. All three `rustmpeg-image` components — JPEG XL (`JxlDecoder` + `JxlEncoder`), OpenEXR (`ExrDecoder` + `ExrEncoder`, 13 codecs including clean-room ITU-T T.814 `HTJ2K256`/`HTJ2K32`), and `moxcms` ICCv4/CICP CMS — are stable within their verified scopes. Classic 8-bit JPEG (JFIF), PNG, GIF, WebP, HEIC, and AVIF are excluded by architecture policy.

| Format | Application domain | Status in rustmpeg-next | Technical rationale and color handling |
| :---- | :---- | :---- | :---- |
| **JPEG XL (JXL)** | Photography, web graphics, textures, medical and scientific imaging | Stable ([JXL.md](JXL.md): v2 decoder + `ModularLossless`/`VarDctLossy` encoder) | Supports high bit depth (up to 31-bit integer and Float32), HDR, associated alpha, spot-color/extra channels, animation timecodes, and lossless/lossy compression. ICCv4/CICP color profiles are handled by `moxcms`. Legacy JPEG bitstream reconstruction (`jbrd`) is excluded. |
| **OpenEXR** | VFX, 3D rendering, compositing, studio grading (DI) | Stable ([OPENEXR.md](OPENEXR.md): v2/v3 decoder + encoder, 13 codecs including `HTJ2K256`/`HTJ2K32`) | Multi-layer HDR floating-point/integer frames (scanline, tiled, mipmap/ripmap, deep, multipart) verified 0 ULP bidirectionally against OpenEXR 3.5.4. |

## Containers and network transports

The muxing and network delivery layer is completely cleaned of 1990s containers with fixed offset tables (AVI, MPEG-TS, FLV) and TCP-based streaming protocols (RTMP, classic HLS/DASH over HTTP/1.1) that suffer from head-of-line blocking.

| Layer | Standard | Purpose in rustmpeg-next | Architectural constraints |
| :---- | :---- | :---- | :---- |
| **Media container** | **ISOBMFF / CMAF** (.mp4, .m4s) | Universal storage and fragmented streaming | Strict zero-copy parser and muxer supporting only descriptors of current formats: AV2, vvc1/vvi1 (H.266/VVC), apv1 (APV), iamf (Eclipsa Audio), Opus, and fLaC. |
| **Media container** | **Matroska v4 / WebM** (.mkv, .webm) | Streaming recording, open storage, multi-track | Implemented on top of a strict EBML primitive parser. The WebM profile forcibly allows only AV2 video streams and Opus/IAMF audio streams; the Matroska v4 profile extends support to VVC, APV, and FLAC. |
| **Network transport** | **MoQ (Media over QUIC)** | Real-time streaming, interactive broadcasting, CDN | Native implementation of the IETF moq-transport standard over the QUIC protocol. Completely replaces RTMP, RTSP, SRT, and the complex WebRTC stack, providing independent delivery and prioritization of audio and video chunks with minimal latency. |

Implementation status: EBML primitives, the Matroska v4/WebM demuxer and muxer,
and the ISOBMFF/CMAF reader and writers are implemented. MoQ is planned and not
started. The tables above describe the target scope, not every implemented
detail; limitations are listed in [`ISOBMFF.md`](ISOBMFF.md).

## Architecture comparison: FFmpeg vs rustmpeg-next

| Parameter | FFmpeg (9.x branch) | rustmpeg-next |
| :---- | :---- | :---- |
| **Language and memory model** | C11 + hand-written ASM (NASM); regular memory vulnerabilities in demuxers and decoders. | 100% Rust (`#![forbid(unsafe_code)]` in parsers and containers, portable_simd in DSP cores). |
| **Format support policy** | Infinite legacy accumulation over 25 years of the project's existence. | Rolling window: 3 video codecs, 4 audio standards, 2 image formats, 2 containers, 1 network protocol. |
| **Hardware acceleration** | A fragmented set of a dozen platform backends (VA-API, NVENC, QSV, Vulkan, etc.). | A single cross-platform backend, **Vulkan Compute** (`wgpu` / `naga`) with a capability-aware CPU fallback. Vulkan Video is not used because it has no operation for any codec in the matrix. |
| **Professional video (Intra)** | Legacy ProRes, DNxHD/DNxHR + the new APV. | Only **APV (RFC 9924)** is supported (intra encoder + decoder implemented on CPU; Vulkan Compute deferred until measured faster). |
| **Spatial audio** | Partial parsing of closed formats + IAMF integration. | Native **IAMF (Eclipsa Audio)** + the **OAR** renderer exclusively over Opus, FLAC, and LPCM. |
| **Build and distribution** | A complex tree of system C dependencies, CMake/autotools, dynamic-linking conflicts. | A monolithic self-contained binary or modular consumption through cargo add; native compilation to wasm32-unknown-unknown. |

## Architectural decomposition and layer implementation

To bring rustmpeg-next to the level of a fully featured industrial competitor to FFmpeg, the codebase is designed as a set of rigidly isolated modular crates, where each higher layer depends strictly on the layer below it, with no cyclic dependencies. The bottom layer (rustmpeg-core) is implemented as a `no_std` + `alloc`, runtime-agnostic crate: zero-copy `Arc<[u8]>` buffers, exact rational time, pixel/colour/frame/audio descriptions, packets, typed errors, and portable SIMD primitives. The input/output layer (rustmpeg-format) currently implements EBML, the in-memory Matroska v4/WebM demuxer and muxer, and the ISOBMFF/CMAF reader and writers; asynchronous streaming I/O and MoQ are planned. Above it sit the audio and graphics stacks (`rustmpeg-audio` and `rustmpeg-image`): all six audio components (Opus, FLAC, LPCM, Bluetooth LC3, LC3plus, IAMF/OAR) and all three image components (JPEG XL, OpenEXR with 13 codecs including `HTJ2K256`/`HTJ2K32`, and `moxcms` CMS) are implemented and verified stable within their documented scopes.
The video layer (rustmpeg-video and rustmpeg-vulkan) implements the AV2 encoder/decoder foundation, the VVC intra + multi-tool P/B encoder and general decoder, codec-level reference picture management, and the Vulkan Compute backend through `wgpu` and `naga`. APV (RFC 9924) is implemented on the same CPU stack as an intra-only encoder and decoder; a GPU stage is deferred until a measured whole-frame win exists. When no usable adapter is present — including serverless and WebAssembly environments — the identical pipeline runs on the CPU with `std::simd` vector primitives. The architecture is completed by an automated lifecycle-control pipeline at the CI/CD and Cargo package-manager level: as soon as a next-generation crate passes all conformance vectors (analogous to the Fluster test framework) and reaches stable-release status, build scripts automatically block compilation of the outdated module and initiate its physical removal from the repository.

| Module (Crate) | Key standards and dependencies | Memory and execution policy |
| :---- | :---- | :---- |
| rustmpeg-core | Zero-copy `Arc<[u8]>` buffers, rational time, pixel/colour/frame/audio formats, packets, typed errors, portable SIMD. | `#![forbid(unsafe_code)]`, `no_std` + alloc, runtime-agnostic, wasm32 support. |
| rustmpeg-format | EBML/Matroska v4/WebM and ISOBMFF/CMAF implemented; moq-transport planned. | `#![forbid(unsafe_code)]`, in-memory zero-copy parsing now; async streaming I/O planned. |
| rustmpeg-audio | Opus (SILK + CELT + Hybrid + Multistream + encoders), FLAC, LPCM, Bluetooth LC3, LC3plus, and IAMF/OAR (stable). | `#![forbid(unsafe_code)]`, SIMD autovectorization. |
| rustmpeg-image | JPEG XL (ISO/IEC 18181-1 & 18181-2), OpenEXR (13 codecs incl. ITU-T T.814 `HTJ2K256`/`HTJ2K32`), and `moxcms` CMS (stable). | `#![forbid(unsafe_code)]`, `std::simd` Gaborish filter. |
| rustmpeg-video | AV2/VVC/APV software cores implemented (experimental/partial); accelerator stage traits with CPU references. | Safe Rust + portable_simd for matrix transformations. |
| rustmpeg-vulkan | `wgpu`, `naga`, WGSL compute kernels, capability-aware CPU/GPU scheduling. | `#![forbid(unsafe_code)]`, safe `wgpu` bindings, zero-copy device buffers; no Vulkan Video. |
| rustmpeg-cli | Dependency-free CLI bridge over `rustmpeg-core` primitives (`rustmpeg-core` binary). | `#![forbid(unsafe_code)]`, no external runtime dependencies. |
| rustmpeg | Convenience facade re-exporting all six library crates. | `#![forbid(unsafe_code)]`, zero extra types or behavior. |
