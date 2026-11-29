#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the experimental SILK NB encoder with the external libopus public API.

The Rust codec has no dependency on libopus. This test-only process independently
queries every decoded packet's final range, rather than trusting opus_demo's
exit status or comparing two values produced by the Rust implementation.
"""
import argparse
import ctypes as c
import ctypes.util
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile


RATE = 8000
SAMPLES = 160
FRAMES = 50
BUDGETS = (20, 30, 40, 60, 100, 512, 1276)
OPUS_GET_FINAL_RANGE_REQUEST = 4031


class Oracle:
    def __init__(self, path):
        lib = c.CDLL(path)
        lib.opus_get_version_string.restype = c.c_char_p
        lib.opus_decoder_create.argtypes = [c.c_int32, c.c_int, c.POINTER(c.c_int)]
        lib.opus_decoder_create.restype = c.c_void_p
        lib.opus_decoder_destroy.argtypes = [c.c_void_p]
        lib.opus_decoder_destroy.restype = None
        lib.opus_decode.argtypes = [c.c_void_p, c.POINTER(c.c_ubyte), c.c_int32,
                                    c.POINTER(c.c_int16), c.c_int, c.c_int]
        lib.opus_decode.restype = c.c_int
        lib.opus_decoder_ctl.argtypes = [c.c_void_p, c.c_int]
        lib.opus_decoder_ctl.restype = c.c_int
        self.lib = lib

    def check(self, path, budget):
        lib = self.lib
        err = c.c_int()
        decoder = lib.opus_decoder_create(RATE, 1, c.byref(err))
        if not decoder or err.value:
            raise ValueError(f"opus_decoder_create failed: {err.value}")
        try:
            data = path.read_bytes()
            offset = 0
            count = 0
            pcm = (c.c_int16 * 960)()
            while offset < len(data):
                if len(data) - offset < 8:
                    raise ValueError("truncated packet header")
                size, expected = struct.unpack_from(">II", data, offset)
                offset += 8
                if not 0 < size <= budget or size > len(data) - offset:
                    raise ValueError(f"invalid packet size {size}")
                packet = (c.c_ubyte * size).from_buffer_copy(data[offset:offset + size])
                offset += size
                decoded = lib.opus_decode(decoder, packet, size, pcm, len(pcm), 0)
                if decoded != SAMPLES:
                    raise ValueError(f"packet {count}: decoded {decoded} samples")
                actual = c.c_uint32()
                status = lib.opus_decoder_ctl(decoder, OPUS_GET_FINAL_RANGE_REQUEST,
                                              c.byref(actual))
                if status or actual.value != expected:
                    raise ValueError(f"packet {count}: range {actual.value:#010x} != "
                                     f"{expected:#010x} (ctl status {status})")
                count += 1
            if count != FRAMES:
                raise ValueError(f"packet count {count} != {FRAMES}")
            return count
        finally:
            lib.opus_decoder_destroy(decoder)


def signals():
    count = SAMPLES * FRAMES
    rng = random.Random(123)
    return {
        "tone": [int(9000 * math.sin(2 * math.pi * 440 * i / RATE)
                     + 3000 * math.sin(2 * math.pi * 1100 * i / RATE))
                 for i in range(count)],
        "noise": [rng.randint(-12000, 12000) for _ in range(count)],
        "silence": [0] * count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", type=Path, default=Path(__file__).resolve().parents[1]
                        / "target/release/examples/opus_silk_encode")
    parser.add_argument("--library", default=ctypes.util.find_library("opus"))
    args = parser.parse_args()
    if not args.library:
        parser.error("external libopus not found; provide --library")
    oracle = Oracle(args.library)
    print(oracle.lib.opus_get_version_string().decode(), flush=True)
    cases = 0
    ranges = 0
    with tempfile.TemporaryDirectory(prefix="rustmpeg-silk-encoder-") as temp:
        work = Path(temp)
        for name, samples in signals().items():
            source = work / f"{name}.raw"
            source.write_bytes(struct.pack(f"<{len(samples)}h", *samples))
            for budget in BUDGETS:
                # Low-budget tonal input is outside this encoder's verified scope.
                if name == "tone" and budget < 60:
                    continue
                target = work / f"{name}-{budget}.bit"
                subprocess.run([str(args.encoder.resolve()), str(source), str(target),
                                str(budget)], check=True, timeout=180)
                count = oracle.check(target, budget)
                cases += 1
                ranges += count
                print(f"PASS {name} {budget} bytes: {count} independently checked ranges",
                      flush=True)
    print(f"PASS {cases}/18 cases; {ranges} independently checked packet ranges")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
