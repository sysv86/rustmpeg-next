#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the pure-SILK subset of the RFC 8251 decoder conformance vectors.

Requires an external opus_compare executable and the extracted official
opus_newvectors directory. No reference implementation is linked or imported.
This is not a complete Opus conformance test: CELT and hybrid are excluded.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess
import tempfile


# RFC 8251 section 11, published corpus identities and packet counts.
VECTORS = {
    2: ("b809795ae1bcd606049d76de4ad24236257135e0",
        "48ac1ff1995250a756e1e17bd32acefa8cd2b820", 1185),
    3: ("e0c4ecaeab44d35a2f5b6575cd996848e5ee2acc",
        "d15567e919db2d0e818727092c0af8dd9df23c95", 998),
    4: ("a0f870cbe14ebb71fa9066ef3ee96e59c9a75187",
        "1249dd28f5bd1e39a66fd6d99449dca7a8316342", 1265),
}
RATES = (8000, 12000, 16000, 24000, 48000)


def verify(path, expected):
    actual = hashlib.sha1(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"RFC 8251 hash mismatch: {path}: {actual}")


def run(args, case, work):
    number, rate, channels = case
    name = f"testvector{number:02}"
    bit = args.vectors / f"{name}.bit"
    reference = args.vectors / f"{name}.dec"
    pcm = work / f"{name}-{rate}-{channels}.raw"
    try:
        decoded = subprocess.run(
            [str(args.decoder), str(bit), str(pcm), str(rate), str(channels)],
            capture_output=True, text=True, timeout=180, check=True,
        )
        count = VECTORS[number][2]
        if f"{count} packets, 0 final-range mismatches" not in decoded.stdout.splitlines():
            raise ValueError(f"unexpected packet verification: {decoded.stdout}")
        expected_bytes = reference.stat().st_size * rate * channels // 96000
        if pcm.stat().st_size != expected_bytes:
            raise ValueError(f"PCM byte count: {pcm.stat().st_size} != {expected_bytes}")
        command = [args.compare]
        if channels == 2:
            command.append("-s")
        command.extend(["-r", str(rate), str(reference), str(pcm)])
        compared = subprocess.run(command, capture_output=True, text=True,
                                  timeout=180, check=True)
        result = " | ".join((compared.stdout + compared.stderr).splitlines())
        return True, f"PASS {name} {rate} Hz {channels}ch: {count} ranges; {result}"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", "") or ""
        return False, f"FAIL {name} {rate} Hz {channels}ch: {exc} {detail}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vectors", type=Path)
    parser.add_argument("--decoder", type=Path, default=Path(__file__).resolve().parents[1]
                        / "target/release/examples/opus_silk_vectors")
    parser.add_argument("--compare", default="opus_compare")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 8:
        parser.error("--jobs must be in 1..8")
    args.decoder = args.decoder.resolve()
    args.vectors = args.vectors.resolve()
    try:
        for number, (bit_hash, dec_hash, _) in VECTORS.items():
            name = f"testvector{number:02}"
            verify(args.vectors / f"{name}.bit", bit_hash)
            verify(args.vectors / f"{name}.dec", dec_hash)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    cases = [(n, r, c) for n in VECTORS for r in RATES for c in (1, 2)]
    passed = 0
    ranges = 0
    with tempfile.TemporaryDirectory(prefix="rustmpeg-silk-rfc-") as temp:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for case, (ok, message) in zip(cases, pool.map(
                    lambda case: run(args, case, Path(temp)), cases)):
                print(message, flush=True)
                if ok:
                    passed += 1
                    ranges += VECTORS[case[0]][2]
    print(f"PASS {passed}/{len(cases)}; verified packet ranges: {ranges}")
    print("Scope: pure SILK vectors 02/03/04 only; no CELT/hybrid qualification.")
    return int(passed != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
