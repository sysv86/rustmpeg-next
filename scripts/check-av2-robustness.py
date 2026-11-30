#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, resource-limited IVF truncation and bit-flip smoke test (Linux)."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import resource
import shutil
import subprocess
import tempfile


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 << 20, 8 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", default=[])
    parser.add_argument("--input-10bit", type=Path, action="append", default=[])
    parser.add_argument("--resized-input", type=Path, action="append", default=[])
    parser.add_argument("--resized-input-10bit", type=Path, action="append", default=[])
    args = parser.parse_args()
    seeds = [(path, depth, resized)
             for paths, depth, resized in ((args.input, 8, False),
                                           (args.input_10bit, 10, False),
                                           (args.resized_input, 8, True),
                                           (args.resized_input_10bit, 10, True))
             for path in paths]
    if not seeds:
        parser.error("at least one input is required")
    decoder = args.decoder.resolve(strict=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="av2-robustness-", dir=args.work_dir))
    rng = random.Random(0x415632)
    report = []
    for index, (path, depth, resized) in enumerate(seeds):
        data = path.read_bytes()
        seed_hash = hashlib.sha256(data).hexdigest()
        if len(data) <= 32 or data[:4] != b"DKIF":
            raise ValueError(f"Invalid IVF seed: {path}")
        cases = [("original", data)]
        cases += [(f"cut-{n}", data[:n])
                  for n in sorted({0, 1, 4, 12, 31, 32, 43, 44, len(data)-1, len(data)//2})
                  if n < len(data)]
        positions = sorted(rng.sample(range(32, len(data)), min(48, len(data)-32)))
        for n in positions:
            bit = rng.randrange(8)
            cases.append((f"flip-{n}-{bit}",
                          data[:n] + bytes([data[n] ^ (1 << bit)]) + data[n+1:]))
        invalid_headers = {
            "header-version": data[:4] + b"\x01\x00" + data[6:],
            "header-size-short": data[:6] + b"\x1f\x00" + data[8:],
            "header-size-long": data[:6] + b"\x21\x00" + data[8:],
            "header-codec": data[:8] + b"AV01" + data[12:],
        }
        cases.extend(invalid_headers.items())
        for name, payload in cases:
            stem = f"{index}-{path.stem}-{name}"
            source = work / f"{stem}.ivf"
            output = work / f"{stem}.y4m"
            source.write_bytes(payload)
            try:
                proc = subprocess.run([str(decoder), str(source), str(output), str(depth), "0",
                                       *(["--frames-dir"] if resized else [])],
                                      capture_output=True, timeout=3, preexec_fn=limits)
                diagnostic = proc.stderr.decode(errors="replace")
                if proc.returncode == 0:
                    status = "accepted"
                elif proc.returncode == 1 and "Error:" in diagnostic and "panicked at" not in diagnostic:
                    status = "rejected"
                else:
                    status = "abnormal"
                code = proc.returncode
            except subprocess.TimeoutExpired:
                status, code, diagnostic = "timeout", None, "Exceeded three-second limit"
            if name == "original" and status != "accepted":
                status = "bad-seed"
            if name in invalid_headers and status == "accepted":
                status = "unexpected-accept"
            report.append({"seed": str(path), "seed_sha256": seed_hash,
                           "depth": depth, "resized": resized, "case": name, "status": status,
                           "returncode": code, "diagnostic": diagnostic})
            if output.is_dir():
                shutil.rmtree(output)
            else:
                output.unlink(missing_ok=True)
            if status in ("accepted", "rejected"):
                source.unlink()
    (work / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    mutations = [row for row in report if row["case"] != "original"]
    counts = {status: sum(row["status"] == status for row in mutations)
              for status in ("accepted", "rejected", "abnormal", "timeout",
                             "unexpected-accept")}
    print(f"{len(mutations)} mutations: {counts}; report: {work / 'report.json'}")
    return int(any(row["status"] not in ("accepted", "rejected") for row in report))


if __name__ == "__main__":
    raise SystemExit(main())
