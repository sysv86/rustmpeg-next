#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate deterministic native-depth VVC inter probes with stock VTM 24.0.

The encoder and its stock configurations are external inputs. No VTM source,
configuration files, or generated bitstreams are imported into the repository.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vtmenc", required=True, help="external VTM 24.0 EncoderApp")
    parser.add_argument("--config-dir", required=True, type=Path,
                        help="directory of stock VTM encoder configurations")
    parser.add_argument("--out", required=True, type=Path)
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
    for name, mode, aud, source, frames in cases:
        config = args.config_dir / f"encoder_{mode}_vtm.cfg"
        stream = args.out / f"{name}.vvc"
        recon = args.out / f"{name}.recon.yuv"
        cmd = [args.vtmenc, "-c", str(config), "-i", str(source),
               "-b", str(stream), "-o", str(recon), "-wdt", "128", "-hgt", "128",
               "-fr", "30", "-f", str(frames), "-q", "26", "--InputBitDepth=10",
               "--InternalBitDepth=10", "--OutputBitDepth=10", "--InputChromaFormat=420",
               f"--AccessUnitDelimiter={aud}"]
        with (args.out / f"{name}.log").open("w", encoding="utf-8") as log:
            log.write(shlex.join(cmd) + "\n")
            log.flush()
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=180)
        if not stream.stat().st_size or recon.stat().st_size != frames * 49152:
            raise ValueError(f"{name}: missing bitstream or incorrect reconstruction size")
        manifest.append({"case": name, "stream": stream.name,
                         "sha256": hashlib.sha256(stream.read_bytes()).hexdigest(),
                         "width": 128, "height": 128, "bit_depth": 10,
                         "chroma": "420", "frames": frames, "aud": bool(aud)})
        print(stream, flush=True)
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                           encoding="utf-8")


if __name__ == "__main__":
    main()
