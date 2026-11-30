#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic native-depth VVC inter probes with stock VTM 24.0.

The encoder and its stock configurations are external inputs. No VTM source
or configuration files are imported into the repository.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import struct
import subprocess


def write_source(path, textured, frames=5):
    with path.open("wb") as output:
        for t in range(frames):
            for plane, size in enumerate((128, 64, 64)):
                if not textured:
                    output.write(struct.pack("<H", (676, 783, 369)[plane]) * size**2)
                    continue
                for y in range(size):
                    row = [512 + 7 * ((x + t) % 32) + y % 8 if plane == 0
                           else (320, 704)[plane - 1] + 4 * ((x + t) % 16) + y % 4
                           for x in range(size)]
                    output.write(struct.pack(f"<{size}H", *row))


def write_boundary_source(path, size):
    with path.open("wb") as output:
        for t in range(2):
            for y in range(size):
                row = [256 + ((x * 11 + y * 7) % 128)
                       + (80 + ((x * 5 + y * 3) % 16) if t and x >= size // 2 else 0)
                       for x in range(size)]
                output.write(struct.pack(f"<{size}H", *row))
            output.write(struct.pack("<H", 512) * (size * size // 2))


def write_isp_source(path):
    with path.open("wb") as output:
        for t in range(2):
            for size, delta in ((32, 128), (16, 32), (16, -32)):
                row = [512 + (delta if t and x >= 3 * size // 4 else 0)
                       for x in range(size)]
                output.write(struct.pack(f"<{size}H", *row) * size)


def write_moving_stripe_source(path, size=128, ox=0, oy=0, frames=5):
    """Synthetic 10-bit I420 ramp/stripe source, cropped in the original grid."""
    if size <= 0 or size % 2 or ox % 2 or oy % 2 or min(ox, oy) < 0 or max(ox, oy) + size > 128:
        raise ValueError("invalid I420 crop")
    with path.open("wb") as output:
        for t in range(frames):
            for plane in range(3):
                scale = 1 if plane == 0 else 2
                for y in range(oy // scale, (oy + size) // scale):
                    row = []
                    for x in range(ox // scale, (ox + size) // scale):
                        if plane == 0:
                            base = 235 if 8*t <= x <= 8*t+20 else 16+(3*x+5*y+7*t)%220
                        elif plane == 1:
                            base = 96+(x+3*t)%64
                        else:
                            base = 160-(y+2*t)%48
                        row.append(4*base+x%4)
                    output.write(struct.pack(f"<{len(row)}H", *row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vtmenc", required=True, help="external VTM 24.0 EncoderApp")
    parser.add_argument("--config-dir", required=True, type=Path,
                        help="directory of stock VTM encoder configurations")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--crop-matrix", action="store_true",
                        help="also generate the full 74-stream inter crop sweep")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    flat = args.out / "flat10.yuv"
    texture = args.out / "texture10.yuv"
    long_flat = args.out / "flat10-17.yuv"
    write_source(flat, False)
    write_source(texture, True)
    write_source(long_flat, False, 17)
    cases = (
        ("flat_ra10", "randomaccess", 0, flat, 5),
        ("flat_ld10", "lowdelay", 0, flat, 5),
        ("flat_ldp10", "lowdelay_P", 0, flat, 5),
        ("flat_ld10_aud", "lowdelay", 1, flat, 5),
        ("flat_ldp10_aud", "lowdelay_P", 1, flat, 5),
        ("texture_ra10", "randomaccess", 0, texture, 5),
        ("flat_ra17", "randomaccess", 0, long_flat, 17),
        ("flat_ld17", "lowdelay", 0, long_flat, 17),
        ("flat_ldp17", "lowdelay_P", 0, long_flat, 17),
    )
    manifest = []
    cases = [(*case, 128, 26, ()) for case in cases]
    for size in (32, 64):
        source = args.out / f"boundary{size}.yuv"
        write_boundary_source(source, size)
        cases.append((f"boundary{size}_ldp10", "lowdelay_P", 0, source, 2, size, 26, ()))
    isp = args.out / "joint_isp_chroma_10bit.yuv"
    write_isp_source(isp)
    cases.append(("joint_isp_chroma_10bit", "lowdelay_P", 0, isp, 2, 32, 22, (
        "--CTUSize=32", "--MinQTNonISlice=32", "--MaxMTTHierarchyDepth=0",
        "--SBT=1", "--MaxBTNonISlice=32", "--MaxTTNonISlice=32",
        "--MaxBTChromaISlice=32", "--Log2MaxTbSize=5",
    )))
    stripe = args.out / "moving-stripe10.yuv"
    write_moving_stripe_source(stripe)
    for mode, frames in (("randomaccess", 5), ("lowdelay", 2), ("lowdelay_P", 2)):
        cases.append((f"stripe_{mode}10", mode, 0, stripe, frames, 128, 26, ()))
    for name, x, y in (
            ("sbt_implicit_mts_10bit", 0, 0),
            ("sbt_zeroout_vertical_10bit", 16, 80),
            ("sbt_zeroout_horizontal_10bit", 48, 80),
            ("local_dual_tree_10bit", 0, 32),
            ("merge_halfpel_filter_10bit", 48, 16),
            ("amvp_history_10bit", 16, 32),
            ("affine_spatial_10bit", 32, 80)):
        source = args.out / f"{name}.yuv"
        write_moving_stripe_source(source, 32, x, y, 2)
        cases.append((name, "lowdelay_P", 0, source, 2, 32, 26, ()))
    if args.crop_matrix:
        for size in (32, 64):
            for y in range(0, 129-size, 16):
                for x in range(0, 129-size, 16):
                    name = f"crop_{size}_{x}_{y}"
                    source = args.out / f"{name}.yuv"
                    write_moving_stripe_source(source, size, x, y, 2)
                    cases.append((name, "lowdelay_P", 0, source, 2, size, 26, ()))
    for name, mode, aud, source, frames, size, qp, extra in cases:
        config = args.config_dir / f"encoder_{mode}_vtm.cfg"
        stream = args.out / f"{name}.vvc"
        recon = args.out / f"{name}.recon.yuv"
        cmd = [args.vtmenc, "-c", str(config), "-i", str(source),
               "-b", str(stream), "-o", str(recon), "-wdt", str(size), "-hgt", str(size),
               "-fr", "30", "-f", str(frames), "-q", str(qp), "--InputBitDepth=10",
               "--InternalBitDepth=10", "--OutputBitDepth=10", "--InputChromaFormat=420",
               f"--AccessUnitDelimiter={aud}", *extra]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        if not stream.stat().st_size or recon.stat().st_size != frames * size * size * 3:
            raise ValueError(f"{name}: missing bitstream or incorrect reconstruction size")
        manifest.append({"case": name, "stream": stream.name,
                         "sha256": hashlib.sha256(stream.read_bytes()).hexdigest(),
                         "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                         "width": size, "height": size, "bit_depth": 10,
                         "chroma": "420", "frames": frames, "aud": bool(aud)})
        print(stream, flush=True)
    # Retain the independently verified IDR + POC 4 coded prefix of the
    # five-picture RA stream. Guard the exact external encoder output before
    # using its recorded NAL boundary; do not truncate an arbitrary stream.
    ra = (args.out / "stripe_randomaccess10.vvc").read_bytes()
    if hashlib.sha256(ra).hexdigest() != "8f7fa96244f86ece13c234a638fb9e0ae6b46d0912f47ce21796df8606b28981":
        raise ValueError("unexpected RA fixture; cannot derive verified prefix")
    prefix = args.out / "affine_ra_prefix_10bit.vvc"
    prefix.write_bytes(ra[:1460])
    reconstructed = (args.out / "stripe_randomaccess10.recon.yuv").read_bytes()
    frame_bytes = 128*128*3
    (args.out / "affine_ra_prefix_10bit.recon.yuv").write_bytes(
        reconstructed[:frame_bytes] + reconstructed[4*frame_bytes:5*frame_bytes])
    manifest.append({"case": "affine_ra_prefix_10bit", "stream": prefix.name,
                     "sha256": hashlib.sha256(prefix.read_bytes()).hexdigest(),
                     "source_sha256": hashlib.sha256(stripe.read_bytes()).hexdigest(),
                     "width": 128, "height": 128, "bit_depth": 10,
                     "chroma": "420", "frames": 2, "aud": False,
                     "derived_from": "stripe_randomaccess10.vvc",
                     "prefix_bytes": 1460})
    print(prefix, flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
