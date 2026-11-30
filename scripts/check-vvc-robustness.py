#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, resource-limited Annex-B VVC mutation smoke test (Linux)."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import subprocess
import tempfile


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 << 20, 8 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def mutations(data, rng):
    starts = [match.end() for match in re.finditer(rb"\x00\x00(?:\x00)?\x01", data)]
    if not starts or starts[0] + 2 > len(data):
        raise ValueError("seed has no complete Annex-B NAL header")
    yield "original", data, False
    # The payload must be ignored, even though the NAL type resembles SPS.
    # These two future-version markers must preserve the entire decoded output.
    for name, header in (("discard-reserved-bit", 0x40), ("discard-reserved-layer", 56)):
        yield name, b"\x00\x00\x00\x01" + bytes([header, 0x79, 0x80]) + data, False
    cuts = {0, 1, len(data) - 1, len(data) // 2}
    for offset in starts:
        cuts.update((offset - 1, offset, offset + 1, offset + 2))
    for cut in sorted(cuts):
        if 0 <= cut < len(data):
            yield f"cut-{cut}", data[:cut], False
    for offset in sorted(rng.sample(range(len(data)), min(48, len(data)))):
        bit = rng.randrange(8)
        changed = bytearray(data)
        changed[offset] ^= 1 << bit
        yield f"flip-{offset}-{bit}", bytes(changed), False
    # H.266 §7.4.2.2: explicitly invalid fields in otherwise intact headers.
    for offset in starts:
        if offset + 2 > len(data):
            continue
        forbidden = bytearray(data)
        forbidden[offset] |= 0x80
        yield f"forbidden-zero-{offset}", bytes(forbidden), True
        temporal = bytearray(data)
        temporal[offset + 1] &= 0xF8
        yield f"temporal-zero-{offset}", bytes(temporal), True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, action="append")
    args = parser.parse_args()
    decoder = args.decoder.resolve(strict=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="vvc-robustness-", dir=args.work_dir))
    rng = random.Random(0x48323636)
    rows = []
    for index, path in enumerate(args.input):
        data = path.read_bytes()
        seed_hash = hashlib.sha256(data).hexdigest()
        original_hash = None
        for name, payload, must_reject in mutations(data, rng):
            source = work / f"{index}-{path.stem}-{name}.vvc"
            output = source.with_suffix(".yuv")
            source.write_bytes(payload)
            try:
                proc = subprocess.run(
                    [str(decoder), str(source), str(output)],
                    capture_output=True, timeout=3, preexec_fn=limits,
                )
                code = proc.returncode
                diagnostic = proc.stderr.decode(errors="replace")
                if code == 0:
                    status = "accepted"
                elif code == 1 and diagnostic.startswith("vvc_stateful_decode: ") and "panicked at" not in diagnostic:
                    status = "rejected"
                else:
                    status = "abnormal"
            except subprocess.TimeoutExpired:
                status, code, diagnostic = "timeout", None, "Exceeded three-second limit"
            output_hash = None
            if status == "accepted":
                if not output.is_file() or output.stat().st_size == 0:
                    status = "empty-output"
                else:
                    output_hash = hashlib.sha256(output.read_bytes()).hexdigest()
            if name == "original":
                if status != "accepted":
                    status = "bad-seed"
                else:
                    original_hash = output_hash
            if name.startswith("discard-") and (
                    status != "accepted" or output_hash != original_hash or original_hash is None):
                status = "unexpected-discard-result"
            if must_reject and status == "accepted":
                status = "unexpected-accept"
            rows.append({"seed": str(path), "seed_sha256": seed_hash,
                         "case": name, "status": status, "returncode": code,
                         "diagnostic": diagnostic, "output_sha256": output_hash})
            output.unlink(missing_ok=True)
            if status in ("accepted", "rejected"):
                source.unlink()
    report = work / "report.json"
    report.write_text(json.dumps(rows, indent=2) + "\n")
    changed = [row for row in rows if row["case"] != "original"]
    counts = {status: sum(row["status"] == status for row in changed)
              for status in ("accepted", "rejected", "abnormal", "timeout",
                             "unexpected-accept", "empty-output", "unexpected-discard-result")}
    print(f"{len(changed)} mutations: {counts}; report: {report}")
    return int(any(row["status"] not in ("accepted", "rejected") for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
