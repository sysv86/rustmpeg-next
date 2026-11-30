#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic AV2 external-oracle fixtures using stock AVM v1.0.0.

No AVM implementation source or binary fixture is included in the repository.
The warp, averaged-CDF, resized and film-grain fixtures exercise independent
decoder paths.
"""

import argparse
import math
from pathlib import Path
import shlex
import struct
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


def write_gradient_source(path, width, height, frames):
    with path.open("wb") as output:
        output.write(f"YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C420jpeg\n".encode())
        for t in range(frames):
            output.write(b"FRAME\n")
            output.write(bytes((64 + 2*x + y + 3*t) % 256
                               for y in range(height) for x in range(width)))
            output.write(bytes([115 + t]) * (width * height // 4))
            output.write(bytes([142 - t]) * (width * height // 4))


def write_scaled_chroma_source(path, variant):
    width, height = 256, 192
    with path.open("wb") as output:
        output.write(f"YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C420jpeg\n".encode())
        for t in range(2):
            output.write(b"FRAME\n")
            output.write(bytes((64 + 2*x + y + 3*t) % 256
                               for y in range(height) for x in range(width)))
            for plane in (1, 2):
                for y in range(height // 2):
                    if variant == "ramp-y":
                        row = [64+y+t if plane == 1 else 192-y-t] * (width // 2)
                    elif variant == "step-x":
                        row = [90+24*((x+2*t)//32%2) if plane == 1
                               else 160-24*((x+2*t)//32%2) for x in range(width // 2)]
                    elif variant == "flat-key-ramp":
                        row = [115+t*(x//4) if plane == 1 else 142-t*(y//4)
                               for x in range(width // 2)]
                    elif variant == "ramp-low":
                        row = [115+x//16+t if plane == 1 else 142-y//16-t
                               for x in range(width // 2)]
                    else:
                        raise ValueError(f"Unknown scaled chroma variant: {variant}")
                    output.write(bytes(row))


def write_textured_chroma_source(path, width, height, frames):
    with path.open("wb") as output:
        output.write(f"YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C420jpeg\n".encode())
        for t in range(frames):
            output.write(b"FRAME\n")
            output.write(bytes((64 + 2*x + y + 3*t) % 256
                               for y in range(height) for x in range(width)))
            output.write(bytes((64 + 3*x + 2*y + 7*t) % 256
                               for y in range(height//2) for x in range(width//2)))
            output.write(bytes((192 - 2*x + 3*y - 5*t) % 256
                               for y in range(height//2) for x in range(width//2)))


def write_lossless_edge_source(path, width, height):
    with path.open("wb") as output:
        output.write(f"YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C420jpeg\nFRAME\n".encode())
        output.write(bytes((64 + 2*x + y) % 256
                           for y in range(height) for x in range(width)))
        for plane in (1, 2):
            output.write(bytes((128 + 11*plane + 2*x - 3*y) % 256
                               for y in range((height+1)//2) for x in range((width+1)//2)))


def write_compound_source(path, depth, extended=False, bidirectional_frames=0):
    width, height = 128, 96
    a = [128 + int(40*math.sin(x/8) + 22*math.cos(y/6) + 15*math.sin((x+y)/5))
         for y in range(height) for x in range(width)]
    b = [128 + int(40*math.cos(x/9) + 22*math.sin(y/7) + 15*math.cos((x-y)/5))
         for y in range(height) for x in range(width)]
    c = [(x+y+1)//2 for x, y in zip(a, b)]
    with path.open("wb") as output:
        chroma = "420jpeg" if depth == 8 else "420p10"
        output.write(f"YUV4MPEG2 W{width} H{height} F30:1 Ip A1:1 C{chroma}\n".encode())
        pictures = (a, b, c, [(3*x+y+2)//4 for x, y in zip(a, b)],
                    [(x+3*y+2)//4 for x, y in zip(a, b)], c, a) if extended else (a, b, c, c)
        if bidirectional_frames:
            phases = (min(t % 12, 12 - t % 12) for t in range(bidirectional_frames))
            pictures = ([((6-phase)*x+phase*y+3)//6 for x, y in zip(a, b)]
                        for phase in phases)
        for t, luma in enumerate(pictures):
            if not extended and not bidirectional_frames:
                t = min(t, 2)
            samples = luma + [115+t]*(width*height//4) + [142-t]*(width*height//4)
            output.write(b"FRAME\n")
            output.write(bytes(samples) if depth == 8 else
                         struct.pack(f"<{len(samples)}H", *(4*x for x in samples)))


def activate_sef_grain(source, output):
    """Derive an active-grain SEF probe from a specific stock AVM fixture.

    AVM emits apply_grain=0 for both SEFs. Keep every other OBU unchanged,
    select the already transmitted model slot 0 and supply two explicit
    seeds in the normative SEF header (§5.18.10.1).
    """
    data = source.read_bytes()
    if len(data) < 32 or data[:12] != b"DKIF\x00\x00\x20\x00AV02":
        raise ValueError("expected a version-0 AV2 IVF fixture")
    result = bytearray(data[:32])
    offset = 32
    expected = {2: (0xd5, 0x1234), 4: (0xcd, 0xabcd)}
    seen = set()
    while offset < len(data):
        if offset + 12 > len(data):
            raise ValueError("truncated IVF packet header")
        size, timestamp = struct.unpack_from("<IQ", data, offset)
        pos = offset + 12
        end = pos + size
        if end > len(data):
            raise ValueError("truncated IVF packet")
        packet = bytearray()
        while pos < end:
            start = pos
            length = 0
            for shift in range(0, 56, 7):
                if pos >= end:
                    raise ValueError("truncated OBU length")
                byte = data[pos]
                pos += 1
                length |= (byte & 127) << shift
                if byte < 128:
                    break
            else:
                raise ValueError("excessive OBU length")
            if length < 1 or pos + length > end:
                raise ValueError("invalid OBU extent")
            header = data[pos]
            if (header >> 2) & 31 == 12:
                if (timestamp not in expected or timestamp in seen or length != 2
                        or data[pos+1] != expected[timestamp][0]):
                    raise ValueError("unexpected stock SEF header")
                seen.add(timestamp)
                seed = expected[timestamp][1]
                # Six preserved prefix bits, apply_grain=1, fgm_id=0,
                # seed(16), trailing one and five padding zeros.
                word = ((data[pos+1] >> 2) << 26) | (1 << 25) | (seed << 6) | (1 << 5)
                packet.extend(bytes([5, header]) + word.to_bytes(4, "big"))
            else:
                packet.extend(data[start:pos+length])
            pos += length
        result.extend(struct.pack("<IQ", len(packet), timestamp))
        result.extend(packet)
        offset = end
    if seen != set(expected):
        raise ValueError("expected exactly two derived-order SEFs")
    output.write_bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avmenc", required=True, help="external AVM v1.0.0 encoder")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, width, height, frames, warp, avg_cdf, resize in (
            ("edge", 64, 64, 1, 0, 0, False), ("inter", 256, 192, 3, 0, 0, False),
            ("warp", 256, 192, 3, 1, 0, False),
            ("avg64", 64, 64, 4, 0, 1, False), ("avg256", 256, 192, 4, 0, 1, False),
            ("grad64-0", 64, 64, 4, 0, 0, False), ("grad64-1", 64, 64, 4, 0, 1, False),
            ("grad256-0", 256, 192, 4, 0, 0, False), ("grad256-1", 256, 192, 4, 0, 1, False),
            ("scaled-trans", 256, 192, 4, 0, 0, True),
            ("scaled-warp", 256, 192, 4, 1, 0, True),
            ("gradient-scaled-mc", 256, 192, 2, 0, 0, True)):
        source = args.out / f"{name}.y4m"
        stream = args.out / f"{name}.ivf"
        writer = (write_gradient_source if name.startswith("grad")
                  else write_flat_source if avg_cdf else write_source)
        writer(source, width, height, frames)
        flags = ([flag for flag in AVM_FLAGS if not flag.startswith("--enable-avg-cdf=")]
                 + ["--enable-avg-cdf=1", "--avg-cdf-type=0"] if avg_cdf else AVM_FLAGS)
        if name == "gradient-scaled-mc":
            flags = [flag if flag != "--cpu-used=9" else "--cpu-used=3" for flag in flags]
        cmd = [args.avmenc, *flags, f"--limit={frames}",
               f"--enable-warped-motion={warp}", f"--enable-warp-delta={warp}"]
        if resize:
            cmd.extend(("--resize-mode=1", "--resize-denominator=10",
                        "--resize-kf-denominator=8"))
        cmd.extend(("-o", str(stream), str(source)))
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)

    for name, variant, denominator, key_denominator in (
            ("scaled-ramp-y", "ramp-y", 10, 8),
            ("scaled-step-x", "step-x", 10, 8),
            ("scaled-flat-key-ramp", "flat-key-ramp", 10, 8),
            ("scaled-ramp-low", "ramp-low", 10, 8),
            ("scaled-ramp-y-d16", "ramp-y", 16, 8),
            ("scaled-ramp-y-up2", "ramp-y", 8, 16),
            ("scaled-ramp-y-d12", "ramp-y", 12, 8)):
        source = args.out / f"{name}.y4m"
        stream = args.out / f"{name}.ivf"
        write_scaled_chroma_source(source, variant)
        flags = [flag if flag != "--cpu-used=9" else "--cpu-used=3" for flag in AVM_FLAGS]
        cmd = [args.avmenc, *flags, "--limit=2", "--enable-warped-motion=0",
               "--enable-warp-delta=0", "--resize-mode=1",
               f"--resize-denominator={denominator}",
               f"--resize-kf-denominator={key_denominator}",
               "-o", str(stream), str(source)]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)

    for name, width, height, columns, rows, writer in (
            ("tile-flat-2", 256, 128, 1, 0, write_flat_source),
            ("tile-grad-2", 256, 128, 1, 0, write_gradient_source),
            ("tile-flat-4", 256, 256, 1, 1, write_flat_source),
            ("tile-grad-4", 256, 256, 1, 1, write_gradient_source),
            ("tile-grad-8", 512, 256, 2, 1, write_gradient_source),
            ("tile-grad-1", 64, 64, 0, 0, write_gradient_source)):
        source = args.out / f"{name}.y4m"
        stream = args.out / f"{name}.ivf"
        writer(source, width, height, 4)
        flags = [flag for flag in AVM_FLAGS if not flag.startswith("--enable-avg-cdf=")]
        cmd = [args.avmenc, *flags, "--enable-avg-cdf=1", "--avg-cdf-type=1",
               f"--tile-columns={columns}", f"--tile-rows={rows}",
               "--limit=4", "--enable-warped-motion=0", "--enable-warp-delta=0",
               "-o", str(stream), str(source)]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)

    # Nonconstant chroma exercises wide-angle intra transform selection and
    # scaled translation. The single-key stream isolates the intra path.
    for name, width, height, frames, denominator, key_denominator in (
            ("chroma-key", 128, 96, 1, 10, 8),
            ("chroma-d10", 256, 192, 2, 10, 8),
            ("chroma-d16", 256, 192, 2, 16, 8),
            ("chroma-up2", 256, 192, 2, 8, 16)):
        source = args.out / f"{name}.y4m"
        stream = args.out / f"{name}.ivf"
        write_textured_chroma_source(source, width, height, frames)
        flags = [flag if flag != "--cpu-used=9" else "--cpu-used=3" for flag in AVM_FLAGS]
        cmd = [args.avmenc, *flags, f"--limit={frames}", "--enable-warped-motion=0",
               "--enable-warp-delta=0", "--resize-mode=1",
               f"--resize-denominator={denominator}",
               f"--resize-kf-denominator={key_denominator}",
               "-o", str(stream), str(source)]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)

    # Valid lossless pictures with partially visible edge coding blocks.
    for width, height in ((56, 40), (72, 56)):
        name = f"lossless-edge-{width}x{height}"
        source = args.out / f"{name}.y4m"
        stream = args.out / f"{name}.ivf"
        write_lossless_edge_source(source, width, height)
        flags = [flag for flag in AVM_FLAGS if not flag.startswith("--qp=")]
        cmd = [args.avmenc, *flags, "--qp=0", "--lossless=1", "--limit=1",
               "--enable-warped-motion=0", "--enable-warp-delta=0",
               "-o", str(stream), str(source)]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)

    # POC 2 selects compound references of different coded sizes.
    for depth, extended, denominator in ((8, False, 16), (10, False, 16),
                                         (8, True, 10), (10, True, 10)):
        name = f"scaled-compound-{depth}" + ("-mixed" if extended else "")
        source = args.out / f"{name}.y4m"
        stream = args.out / f"{name}.ivf"
        write_compound_source(source, depth, extended)
        flags = [flag for flag in AVM_FLAGS if not flag.startswith(
            ("--cpu-used=", "--qp=", "--enable-onesided-comp=", "--lag-in-frames="))]
        cmd = [args.avmenc, *flags, "--cpu-used=3", "--qp=100" if extended else "--qp=80",
               "--limit=7" if extended else "--limit=4",
               "--enable-onesided-comp=1", "--lag-in-frames=0", "--gf-max-pyr-height=0",
               "--auto-alt-ref=0", f"--bit-depth={depth}", f"--input-bit-depth={depth}",
               "--enable-warped-motion=0", "--enable-warp-delta=0", "--resize-mode=1",
               f"--resize-denominator={denominator}", "--resize-kf-denominator=8",
               "-o", str(stream), str(source)]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)

    # Lagged coding places several coded frames in one IVF packet. The
    # reference pictures are reconstructed before their display positions.
    for name, depth, frames, denominator, key_denominator, key_distance in (
            ("bidir", 8, 7, 10, 8, 30), ("bidirup", 8, 7, 8, 16, 30),
            ("bidir-fixed8", 8, 7, 8, 8, 30),
            ("bidir-resize10", 10, 7, 10, 8, 30),
            ("bidir-long8", 8, 17, 8, 8, 8),
            ("bidir-long10", 10, 17, 8, 8, 8)):
        source = args.out / f"{name}.y4m"
        stream = args.out / f"{name}.ivf"
        write_compound_source(source, depth, bidirectional_frames=frames)
        flags = [flag for flag in AVM_FLAGS if not flag.startswith(
            ("--cpu-used=", "--qp=", "--enable-onesided-comp=", "--lag-in-frames=",
             "--kf-max-dist="))]
        cmd = [args.avmenc, *flags, "--cpu-used=3", "--qp=100", f"--limit={frames}",
               "--enable-onesided-comp=0", "--lag-in-frames=6",
               "--gf-max-pyr-height=2", "--auto-alt-ref=1",
               f"--bit-depth={depth}", f"--input-bit-depth={depth}",
               f"--kf-max-dist={key_distance}",
               "--enable-warped-motion=0", "--enable-warp-delta=0",
               f"--resize-mode={int(denominator != 8 or key_denominator != 8)}",
               f"--resize-denominator={denominator}",
               f"--resize-kf-denominator={key_denominator}",
               "-o", str(stream), str(source)]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)

    # Monotonic output uses actual show-existing OBUs instead of implicit
    # output. The same source is used for the bidirectional pyramid cases.
    for name, depth, denominator, key_denominator, grain in (
            ("sef-down", 8, 10, 8, 0), ("sef-up", 8, 8, 16, 0),
            ("sef-unity", 8, 8, 8, 0), ("sef-down10", 10, 10, 8, 0),
            ("fg-down", 8, 10, 8, 1), ("fg-up", 8, 8, 16, 1),
            ("fg-unity", 8, 8, 8, 1), ("fg-down10", 10, 10, 8, 1),
            ("fg-down2", 8, 10, 8, 2)):
        source = args.out / f"{name}.y4m"
        stream = args.out / f"{name}.ivf"
        write_compound_source(source, depth, bidirectional_frames=7)
        flags = [flag for flag in AVM_FLAGS if not flag.startswith(
            ("--cpu-used=", "--qp=", "--enable-onesided-comp=", "--lag-in-frames="))]
        cmd = [args.avmenc, *flags, "--cpu-used=3", "--qp=100", "--limit=7",
               "--enable-onesided-comp=0", "--lag-in-frames=6",
               "--gf-max-pyr-height=2", "--auto-alt-ref=1",
               f"--bit-depth={depth}", f"--input-bit-depth={depth}",
               "--enable-warped-motion=0", "--enable-warp-delta=0",
               "--resize-mode=1", f"--resize-denominator={denominator}",
               f"--resize-kf-denominator={key_denominator}",
               "--monotonic-output-order=1",
               *([f"--film-grain-test={grain}"] if grain else []),
               "-o", str(stream), str(source)]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)
        if grain:
            active = args.out / f"{name}-active-sef.ivf"
            activate_sef_grain(stream, active)
            print(active)

    # Stock AVM's sixteen grain parameter sets exercise output synthesis
    # independently of the encoder's own grain estimator.
    source = args.out / "grain.y4m"
    write_source(source, 64, 64, 3)
    for variant in range(1, 17):
        name = f"grain-{variant}"
        stream = args.out / f"{name}.ivf"
        cmd = [args.avmenc, *AVM_FLAGS, "--limit=3",
               "--enable-warped-motion=0", "--enable-warp-delta=0",
               f"--film-grain-test={variant}", "-o", str(stream), str(source)]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        print(stream)


if __name__ == "__main__":
    main()
