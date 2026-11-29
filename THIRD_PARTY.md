# Third-party code and licenses

`rustmpeg-next` is licensed under Apache-2.0. Included third-party material is
limited to the VTM 24.0 reference software (BSD-3-Clause), `dav2d` conformance
data (BSD-2-Clause), `liblc3` normative tables and decoder portions
(Apache-2.0), OpenEXR 3.5.2 `OpenEXRCore` algorithms and tables (BSD-3-Clause),
`jxl-oxide` JPEG XL decoder portions (MIT OR Apache-2.0), `libjxl` transform
tables and spline budget logic (BSD-3-Clause), normative RFC 7932 Brotli
dictionary data (BSD-3-Clause), RFC 6716 Appendix A / `libopus` / `rusty-opus`
Opus SILK and CELT normative tables and definitions (BSD-3-Clause), and one
OpenAPV conformance test vector (BSD-3-Clause). Those portions remain under
their original licenses; the project license does not override their terms.

Standalone copies of the license texts are mirrored in [`Licenses/`](Licenses/).
This file, [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), and [`LICENSING.md`](LICENSING.md)
remain canonical; the mirror adds no terms and wins no argument.

The VVC codec's Rust implementation, public API, tests, examples, and integration
are original Apache-2.0 work by the rustmpeg-next contributors. Its algorithms,
integer matrices, and context tables are derived from ITU-T H.266 and VTM 24.0.

## VTM — VVC reference software

- Source: <https://vcgit.hhi.fraunhofer.de/jvet/VVCSoftware_VTM>
- Copyright (c) 2010-2020, ITU/ISO/IEC
- License: BSD 3-Clause
- Scope: the VVC CABAC engine (all 379 I/P/B context models), intra prediction
  (67 angular modes, wide-angle, PDPC, 6-MPM, MRL, ISP, CCLM, MIP, BDPCM),
  inter prediction (DPB/RPL, spatial/temporal/HMVP merge, MMVD, AMVP, 8-tap luma
  and 4-tap chroma interpolation, BCW, BDOF, DMVR, Affine/PROF, CIIP, GPM),
  transform scan/quantisation, DCT-2 (2..64-point)/DST-7/DCT-8, LFNST
  matrices/tables, Dependent Quantization, Sign Data Hiding, in-loop filters
  (LMCS, Deblocking, SAO, ALF, CCALF), residual coding, and high-level-syntax
  algorithms in `crates/rustmpeg-video/src/vvc/` are derived from VTM 24.0.
  Comments identifying the mirrored VTM functions are retained.

```text
The copyright in this software is being made available under the BSD
License, included below. This software may be subject to other third party
and contributor rights, including patent rights, and no such rights are
granted under this license.

Copyright (c) 2010-2020, ITU/ISO/IEC
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
 * Neither the name of the ITU/ISO/IEC nor the names of its contributors may
   be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
THE POSSIBILITY OF SUCH DAMAGE.
```

## liblc3 — Bluetooth LC3 reference implementation

- Source: <https://github.com/google/liblc3>
- Copyright 2022 Google LLC
- License: Apache License 2.0
- Scope: the normative tables in `crates/rustmpeg-audio/src/lc3/tables.rs`
  (band-limit tables, low-delay MDCT windows, arithmetic-coding CDFs, SNS
  codebooks and MPVQ offsets, TNS CDFs, LTPF coefficient tables) and
  `crates/rustmpeg-audio/src/lc3/enc_tables.rs` (the `ac_spec_bits`,
  `ac_tns_order_bits`, and `ac_tns_coef_bits` estimates and the LTPF resampler
  tables) are transcribed from liblc3's `src/tables.c`, and portions of the LC3
  decoder (`crates/rustmpeg-audio/src/lc3/{spec,sns,tns,ltpf}.rs`) derive from
  liblc3's `src/{spec,sns,tns,ltpf}.c`. The LC3 encoder (`enc*.rs`) and LC3plus
  primitives (`plus.rs`) are independent Rust implementations.
  liblc3 is also used as a black-box oracle to generate the conformance fixtures
  under `crates/rustmpeg-audio/tests/data/lc3/` and to validate the encoder's
  output streams.
- The full Apache License 2.0 text is in [`LICENSE`](LICENSE); it applies to the
  transcribed tables as well.

```text
Copyright 2022 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

## FFmpeg

FFmpeg is not linked, vendored, or copied. It is used only as an external
behavioral oracle for validation. No FFmpeg source code is included in this
repository.

## Test data

Files under `crates/*/tests/data/` are media data, not source code. Most are
generated fixtures produced by FFmpeg, `flac`, `libopus`, and liblc3 as black-box
generators; they are not derived from, and do not inherit the license of, those
tools. The exception is `crates/rustmpeg-video/tests/data/apv/qp_F.apv`, which is a
conformance test vector copied from OpenAPV and stays under BSD-3-Clause with the
notice below.

## Opus SILK normative tables and definitions

- Sources: RFC 6716 Appendix A (normative tables), `libopus` (`silk/define.h`,
  `silk/pitch_est_defines.h`, `silk/structs.h`), and `rusty-opus` table layout.
- Copyright: Copyright (c) 2006-2011 Skype Limited, IETF Trust, the Opus authors,
  and `rusty-opus` contributors.
- License: BSD 3-Clause
- Scope: the SILK constant tables and descriptor definitions in
  `crates/rustmpeg-audio/src/opus/silk/{tables.rs,tables_nlsf.rs,define.rs,structs.rs}`.
  The SILK decoder and encoder algorithms are independent Rust code implemented
  from RFC 6716; no `libopus` algorithm C source is copied or linked.

## Opus CELT normative mode data and conformance algorithms

- Source: RFC 6716 Appendix A, published reference archive SHA-1
  `86a927223e73d2476646a1b933fcd3fffb6ecc8c`, and RFC 8251 updates.
- License: BSD-3-Clause; full original copyright and redistribution notices
  retained in `crates/rustmpeg-audio/src/opus/celt/{mode_data.rs,decoder.rs,encoder.rs}`.
- Scope: normative mode data (`mode_data.rs`: coarse-energy models, prediction
  coefficients, energy means, TF selection table, pulse cache, static
  allocation table, and caps) and bit-exact CELT allocation, recursive PVQ
  shape coding, anti-collapse, and synthesis logic in `celt/decoder.rs` and
  `celt/encoder.rs`.

```text
Copyright 1994-2011 IETF Trust, Xiph.Org, Skype Limited, Octasic,
                    Jean-Marc Valin, Timothy B. Terriberry,
                    CSIRO, Gregory Maxwell, Mark Borgerding,
                    Erik de Castro Lopo

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer in the
  documentation and/or other materials provided with the distribution.

- Neither the name of Internet Society, IETF or IETF Trust, nor the
  names of specific contributors, may be used to endorse or promote
  products derived from this software without specific prior written
  permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER
OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## jxl-oxide — Pure-Rust JPEG XL decoder

- Source: <https://github.com/tirr-c/jxl-oxide>
- Copyright (c) Wonwoo Choi
- License: MIT OR Apache-2.0 (used under Apache-2.0; full text in [`LICENSE`](LICENSE))
- Scope: portions of `crates/rustmpeg-image/src/jxl/{bits.rs,headers.rs,entropy.rs,modular.rs,vardct.rs,decoder.rs}`
  (bitstream helpers, ICC header prediction, two-level prefix and rANS alias-table
  builders, `SelfCorrectingPredictor`, `Squeeze` defaults, VarDCT transform/dequant
  helpers, EPF/Bradford constants, and `XorShift128Plus`).

## libjxl — JPEG XL reference implementation

- Source: <https://github.com/libjxl/libjxl>
- Copyright (c) the JPEG XL Project Authors
- License: BSD 3-Clause
- Scope: DCT/AFV transform basis tables (`SEC_HALF_*`, `AFV_BASIS`) in
  `crates/rustmpeg-image/src/jxl/vardct.rs` and spline area-budget DoS validation
  in `crates/rustmpeg-image/src/jxl/decoder.rs`.

```text
Copyright (c) the JPEG XL Project Authors. All rights reserved.

Use of this source code is governed by a BSD-style license:

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Brotli normative dictionary data

- Source: [RFC 7932](https://www.rfc-editor.org/rfc/rfc7932.txt), July 2016,
  Section 8 and Appendices A/B (dictionary, word-size bits, transforms).
- Copyright (c) 2016 IETF Trust and the persons identified as authors of the code.
- License: Revised BSD, BSD-3-Clause-compatible, under the IETF Trust Legal
  Provisions [TLP 5.0, Section 4](https://trustee.ietf.org/documents/trust-legal-provisions/tlp-5/),
  effective March 25, 2015. The IETF Trust's
  [Code Components 3.0 list](https://trustee.ietf.org/documents/trust-legal-provisions/code-components-list-3/)
  includes tables of values. The RFC's reference to Simplified BSD reflects a
  naming error corrected by the Trust without changing the license terms.
- Scope: only the normative data files in
  `crates/rustmpeg-image/src/jxl/brotli_data/`; the complete applicable notice is
  retained in [brotli_data/LICENSE](crates/rustmpeg-image/src/jxl/brotli_data/LICENSE).
  The Brotli parser and dictionary transformation algorithms are independently
  implemented in Rust from RFC 7932; no third-party Brotli implementation is
  copied, compiled, or linked.
- Source RFC SHA-256: `394abd1879e016f4eac89512c2acaf92f7b2d67feb8ab58b6b118c213be07146`.

| Data | Size (bytes) | CRC-32 | SHA-256 |
| :-- | --: | :-- | :-- |
| `dictionary.bin` | 122784 | `5136cb04` | `20e42eb1b511c21806d4d227d07e5dd06877d8ce7b3a817f378f313653f35c70` |
| `word_bits.bin` | 25 | `4a924b7d` | `7e1df5f73dd3a698545922aa87c08499be5f9a4328e0b179f81c3d74865cfbe7` |
| `transforms.bin` | 648 | `3d965f81` | `5623ec99ac8ce9e1d3bbdc1fc4f893dcc31ec30f88d3b21d4615e87f0f063006` |

The dictionary and transform CRC-32 values match those published by RFC 7932.
The package's existing combined license expression is unchanged. The extracted
data is not relicensed as Apache-2.0.

## OpenEXR — OpenEXRCore reference implementation

- Source: <https://github.com/AcademySoftwareFoundation/openexr> (`src/lib/OpenEXRCore`)
- Copyright (c) Contributors to the OpenEXR Project.
- License: BSD 3-Clause
- Scope: the OpenEXR codec in `crates/rustmpeg-image/src/exr/` is derived in part
  from OpenEXR 3.5.2 `OpenEXRCore`. The derived material covers container and
  chunk layout, header validation limits, DWA v0/v1/v2 channel-classification
  rule tables, the closed-form perceptual LUT formulas and their
  rounding-boundary patches, the 8x8 DCT/IDCT butterfly constants, B44/B44A
  perceptual conversion rules, PIZ and canonical-Huffman conventions and
  constants, and the Zstd-EXR container layout with channel sorting, row delta,
  and byte shuffle. The files carrying that derivation
  (`mod.rs`, `header.rs`, `compression.rs`, `decoder.rs`, `encoder.rs`, `dwa.rs`,
  `zstd.rs`, `half.rs`, `luma_chroma.rs`) declare
  `Apache-2.0 AND BSD-3-Clause` SPDX headers. `deflate.rs` is an independent
  implementation of IETF RFC 1950/1951 and remains Apache-2.0. No OpenEXR C/C++
  source is compiled or linked; OpenEXR 3.5.2 is also used as a black-box oracle
  for the conformance results in `docs/OPENEXR.md`.

```text
Copyright (c) Contributors to the OpenEXR Project. All rights reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## OpenAPV — APV conformance test vector

- Source: <https://github.com/AcademySoftwareFoundation/openapv/tree/main/test/bitstream/qp_F.apv>
- Copyright (c) 2022 Samsung Electronics Co., Ltd.
- License: BSD 3-Clause
- Scope: `crates/rustmpeg-video/tests/data/apv/qp_F.apv`, a 20 KiB raw APV
  bitstream with two 320x240 4:2:2 12-bit frames. It is used only as decoder
  conformance input. No OpenAPV C source is copied, compiled, or linked; the APV
  codec itself is implemented from RFC 9924. Source, license, and SHA-256 are also
  recorded in `crates/rustmpeg-video/tests/data/apv/README.md`.

```text
Copyright (c) 2022 Samsung Electronics Co., Ltd.
All Rights Reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice,
  this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

- Neither the name of the copyright owner, nor the names of its contributors
  may be used to endorse or promote products derived from this software
  without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED.IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```

## dav2d — AV2 reference decoder

- Source: <https://code.videolan.org/videolan/dav2d>
- Copyright (c) 2018-2026, VideoLAN and dav2d authors; Copyright (c) 2018-2026, Two Orioles, LLC
- License: BSD 2-Clause
- Scope: the AV2 encoder and decoder conformance work in
  `crates/rustmpeg-video/src/av2/` (including `av2/dec/`) reuses coefficient CDF
  values, GDF/Wiener tables, entropy/coefficient syntax details,
  quantiser/dequantiser tables, transform restrictions, and block/header ordering
  documented by dav2d. No C source is compiled or linked.

```text
Copyright © 2018-2026, VideoLAN and dav2d authors
Copyright © 2018-2026, Two Orioles, LLC
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## External oracles (not included)

- **FFmpeg** — external black-box behavioral oracle for codec and container
  validation (including APV, FLAC, Matroska, ISOBMFF, IAMF); no source included.
- **VTM 24.0 / VVdeC 3.3** — external VVC decoder oracles (`DecoderApp`, `vvdecapp`).
- **dav2d / AVM (`avmenc`)** — external AV2 decoder/encoder oracles.
- **libjxl (`cjxl` / `djxl`) & `brotli`** — external JPEG XL / Brotli black-box oracles.
- **OpenEXR 3.5.2 (`exrinfo` / `OpenEXRCore`)** — external OpenEXR validation oracle.
- **libopus / opus-tools** — Opus fixtures and SILK final-range / packet checks;
  no algorithm source included.
- **flac / libFLAC** — FLAC fixtures and reference PCM; no source included.
- **liblc3 / `elc3` / `dlc3`** — LC3 conformance fixtures and reference PCM; no C
  source is compiled or linked.
- **OpenAPV** — APV decoder conformance vectors; one committed vector (see above),
  no source compiled or linked.

These tools are not linked or vendored. Their output is test data, not code.

## Dependency audit

All Rust dependencies are permissively licensed. The audit is reproducible with:

```bash
python3 scripts/check-licenses.py
```

It fails on GPL/LGPL/AGPL/MPL/SSPL/BUSL/CDLA or unknown licenses. `quinn` was
removed because it pulled `ring`, which requires a C/assembly build.
