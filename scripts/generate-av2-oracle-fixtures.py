#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic AV2 external-oracle fixtures using stock AVM v1.0.0.

No AVM implementation source or binary fixture is included in the repository.
The warp and averaged-CDF fixtures exercise independent decoder paths.
"""

import argparse
from pathlib import Path
import shlex
import subprocess


AVM_FLAGS = """
--ivf --cpu-used=9 --threads=1 --enable-qm=0 --qm-min=0 --qm-max=0 --enable-tcq=0 --lag-in-frames=0
--kf-max-dist=30 --tune-content=default --enable-adaptive-mvd=0 --enable-bawp=0 --enable-bru=0
--enable-ccso=0 --enable-cctx=0 --enable-cdef=0 --enable-cdef-on-skip-txfm=0
--enable-chroma-deltaq=0 --enable-cwp=0 --enable-deblocking=0 --enable-diff-wtd-comp=0
--enable-extended-sdp=0 --enable-ext-partitions=0 --enable-fsc=0 --enable-flex-mvres=0
--enable-gdf=0 --enable-global-motion=0 --enable-ibp=0 --enable-idtx-intra=0 --enable-imp-msk-bld=0
--enable-inter-ddt=0 --enable-interinter-wedge=0 --enable-interintra-comp=0
--enable-interintra-wedge=0 --enable-inter-ist=0 --enable-intrabc=0 --enable-intra-dip=0
--enable-ist=0 --enable-joint-mvd=0 --enable-lf-sub-pu=0 --enable-masked-comp=0 --enable-mhccp=0
--enable-mvd-sign-derive=0 --enable-mv-traj=0 --enable-onesided-comp=0 --enable-opfl-refine=0
--enable-palette=0 --enable-parity-hiding=0 --enable-pc-wiener=0 --enable-ref-frame-mvs=0
--enable-refinemv=0 --enable-restoration=0 --enable-sdp=0 --enable-six-param-warp-delta=0
--enable-skip-mode=0 --enable-tip=0 --enable-tip-refinemv=0 --enable-tx-partition=0
--enable-uneven-4way-partitions=0 --enable-warp-causal=0 --enable-warp-extend=0
--enable-wiener-nonsep=0 --enable-trellis-quant=0 --enable-refmvbank=0
--enable-short-refresh-frame-flags=0 --enable-ext-seg=0 --enable-avg-cdf=0
--enable-mfh-obu-signaling=0 --enable-lcr=0 --enable-operating-point-sets=0
--enable-cropping-window=0 --enable-keyframe-filtering=0 --enable-overlay=0 --enable-sframe=0
--enable-fwd-kf=0 --enable-banding-metadata=0 --enable-intra-edge-filter=0 --enable-mrls=0
--enable-cfl-intra=0 --end-usage=q --qp=100 --aq-mode=0 --reduced-tx-type-set=2
--reduced-tx-part-set=1
""".split()


def write_source(path, width, height, frames):
    with path.open("wb") as output:
        output.write(f"YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C420jpeg\n".encode())
        for t in range(frames):
            output.write(b"FRAME\n")
            output.write(bytes(
                (3*x + 5*y + 36*((x+3*t)//16 % 2) + 24*((y+2*t)//16 % 2)) % 256
                for y in range(height) for x in range(width)))
            for plane in (1, 2):
                output.write(bytes(
                    (128 + 11*plane + 2*x - 3*y + 2*t) % 256
                    for y in range(height//2) for x in range(width//2)))


def write_flat_source(path, width, height, frames):
    with path.open("wb") as output:
        output.write(f"YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C420jpeg\n".encode())
        for t in range(frames):
            output.write(b"FRAME\n")
            output.write(bytes([64 + 8*t]) * (width * height))
            output.write(bytes([115 + t]) * (width * height // 4))
            output.write(bytes([142 - t]) * (width * height // 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avmenc", required=True, help="external AVM v1.0.0 encoder")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, width, height, frames, warp, avg_cdf in (
            ("edge", 64, 64, 1, 0, 0), ("inter", 256, 192, 3, 0, 0),
            ("warp", 256, 192, 3, 1, 0),
            ("avg64", 64, 64, 4, 0, 1), ("avg256", 256, 192, 4, 0, 1)):
        source = args.out / f"{name}.y4m"
        stream = args.out / f"{name}.ivf"
        (write_flat_source if avg_cdf else write_source)(source, width, height, frames)
        flags = ([flag for flag in AVM_FLAGS if not flag.startswith("--enable-avg-cdf=")]
                 + ["--enable-avg-cdf=1", "--avg-cdf-type=0"] if avg_cdf else AVM_FLAGS)
        cmd = [args.avmenc, *flags, f"--limit={frames}",
               f"--enable-warped-motion={warp}", f"--enable-warp-delta={warp}",
               "-o", str(stream), str(source)]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)


if __name__ == "__main__":
    main()
