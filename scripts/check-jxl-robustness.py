#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, process-isolated JPEG XL mutation and truncation checks."""

import argparse
import os
from pathlib import Path
import random
import resource
import shutil
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True, timeout=180)


def mutate(rng, sample, index):
    mode = index % 8
    if mode == 0:
        return sample[:rng.randrange(len(sample))]
    if mode == 1:
        return b"\xff\x0a" + rng.randbytes(rng.randrange(256))
    if mode == 2:
        return rng.randbytes(rng.randrange(512))
    data = bytearray(sample)
    pos = rng.randrange(len(data))
    if mode == 3:
        data[pos] ^= 1 << rng.randrange(8)
    elif mode == 4:
        for _ in range(rng.randrange(2, 9)):
            data[rng.randrange(len(data))] ^= rng.randrange(1, 256)
    elif mode == 5:
        end = min(len(data), pos + rng.randrange(1, 33))
        data[pos:end] = rng.randbytes(end - pos)
    elif mode == 6:
        del data[pos:pos + rng.randrange(1, 33)]
    else:
        data[pos:pos] = rng.randbytes(rng.randrange(1, 33))
    return bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=18181)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--memory-mib", type=int, default=2048)
    parser.add_argument("--debug", action="store_true", help="Enable debug arithmetic checks")
    parser.add_argument("--seed-file", action="append", type=Path, default=[],
                        help="Use these valid local streams instead of the generated seed corpus")
    args = parser.parse_args()
    if args.cases < 1 or args.timeout <= 0 or args.memory_mib < 128:
        parser.error("positive cases/timeout and at least 128 MiB are required")
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    if not target.is_absolute():
        target = ROOT / target
    profile = "debug" if args.debug else "release"
    run("cargo", "build", "-p", "rustmpeg-image", "--example", "jxl_decode",
        "--example", "jxl_encode", "--target-dir", target, *(() if args.debug else ("--release",)))
    decoder = target / profile / "examples/jxl_decode"
    encoder = target / profile / "examples/jxl_encode"
    work = Path(tempfile.mkdtemp(prefix="rustmpeg-jxl-robustness-"))
    try:
        if args.seed_file:
            seeds = [path.resolve(strict=True) for path in args.seed_file]
        else:
            seeds = []
            for width, height in ((1, 1), (17, 19), (257, 3)):
                lossless = work / f"lossless-{width}.jxl"
                lossy = work / f"lossy-{width}.jxl"
                run(encoder, lossless, lossy, width, height)
                seeds.extend((lossless, lossy))
            source = work / "progressive.ppm"
            source.write_bytes(b"P6\n33 27\n255\n" + bytes(
                (i * 73 + i // 13) & 255 for i in range(33 * 27 * 3)))
            for name, options in (("container", ("--container=1", "-d", "0")),
                                  ("progressive", ("-d", "1", "-p", "--resampling=2"))):
                path = work / f"{name}.jxl"
                run("cjxl", source, path, "--num_threads=1", "--quiet", *options)
                seeds.append(path)
            integer = work / "integer31.jxl"
            run(encoder, "--integer", integer, 31)
            seeds.append(integer)
            if shutil.which("brotli"):
                compressed = subprocess.run(
                    ["brotli", "-q", "3", "-c"], input=b"<x>" + b"xyzwqj0123456789" * 64 + b"</x>",
                    capture_output=True, check=True, timeout=30).stdout
                payload = b"xml " + compressed
                box = struct.pack(">I4s", len(payload) + 8, b"brob") + payload
                metadata = work / "metadata.jxl"
                metadata.write_bytes((work / "container.jxl").read_bytes() + box)
                seeds.append(metadata)
                dictionary = subprocess.run(
                    ["brotli", "-q", "5", "-c"], input=b"<xmp><title>Sample metadata</title></xmp>",
                    capture_output=True, check=True, timeout=30).stdout
                payload = b"xml " + dictionary
                box = struct.pack(">I4s", len(payload) + 8, b"brob") + payload
                metadata = work / "metadata-dictionary.jxl"
                metadata.write_bytes((work / "container.jxl").read_bytes() + box)
                seeds.append(metadata)
            else:
                print("SKIPPED brob mutation seed: brotli executable unavailable", flush=True)
        for path in seeds:
            run(decoder, path)
        corpus = [path.read_bytes() for path in seeds]

        # Children inherit these limits. An abort, signal, unexpected exit or
        # timeout is a test failure; ordinary typed decode errors are acceptable.
        limit = args.memory_mib * 1024 * 1024
        _, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY and limit > hard:
            limit = hard
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        rng = random.Random(args.seed)
        case = work / "case.jxl"
        accepted = rejected = 0
        for index in range(args.cases):
            case.write_bytes(mutate(rng, rng.choice(corpus), index))
            result = subprocess.run([str(decoder), str(case)], cwd=ROOT,
                                    capture_output=True, timeout=args.timeout)
            if result.returncode == 0:
                accepted += 1
            elif result.returncode == 1 and result.stderr.startswith(b"Error: "):
                rejected += 1
            else:
                raise RuntimeError(f"case {index}: exit {result.returncode}\n"
                                   f"{result.stderr.decode(errors='replace')}")
            if (index + 1) % 512 == 0:
                print(f"Checked {index + 1}/{args.cases}", flush=True)
        print(f"PASS {args.cases}: {accepted} decoded, {rejected} typed errors; seed={args.seed}; profile={profile}")
    except BaseException:
        print(f"Preserved corpus and failing case: {work}", flush=True)
        raise
    else:
        shutil.rmtree(work)


if __name__ == "__main__":
    main()
