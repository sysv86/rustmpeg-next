#!/usr/bin/env python3
"""Audit the cargo dependency graph for license compliance.

Allowed: Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, Unlicense,
CC0-1.0, Unicode-3.0, and Apache-2.0 WITH LLVM-exception.

Forbidden anywhere in the graph: GPL, LGPL, AGPL, MPL, SSPL, BUSL, CDLA,
unknown/custom licenses.

Usage: python3 scripts/check-licenses.py [--verbose]
Exit code 0 if compliant, 1 otherwise.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ALLOWED = {
    "apache-2.0",
    "mit",
    "bsd-2-clause",
    "bsd-3-clause",
    "isc",
    "zlib",
    "unlicense",
    "cc0-1.0",
    "unicode-3.0",
}
ALLOWED_EXCEPTIONS = {"llvm-exception"}
SPDX_ALLOWED = {
    "Apache-2.0",
    "Apache-2.0 AND BSD-2-Clause",
    "Apache-2.0 AND BSD-3-Clause",
    "Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause",
}
SPDX_PREFIX = "// SPDX-License-Identifier: "
FORBIDDEN = re.compile(r"(?:^|[^a-z])(?:a?gpl|lgpl|mpl|sspl|busl|cdla)", re.I)
ROOT_PACKAGES = {"rustmpeg", "rustmpeg-cli", "rustmpeg-core", "rustmpeg-format",
                 "rustmpeg-audio", "rustmpeg-image", "rustmpeg-video", "rustmpeg-vulkan"}

# rustmpeg-video contains VTM-derived (BSD-3-Clause) and dav2d-derived
# (BSD-2-Clause) source, and rustmpeg-image contains OpenEXRCore-derived
# source and RFC 7932 normative data (BSD-3-Clause), so their expressions
# describe the combined package.
# rustmpeg-audio contains RFC 6716 normative SILK/CELT data (BSD-3-Clause).
ROOT_LICENSE_OVERRIDES = {
    "rustmpeg-audio": "Apache-2.0 AND BSD-3-Clause",
    "rustmpeg-video": "Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause",
    "rustmpeg-image": "Apache-2.0 AND BSD-3-Clause",
}


def tokenize(expr: str) -> list[str]:
    expr = expr.replace("/", " OR ")
    return re.findall(r"\(|\)|AND|OR|WITH|[A-Za-z0-9.+\-]+", expr)


class Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_or(self):
        node = self.parse_and()
        while self.peek() == "OR":
            self.take()
            node = ("or", node, self.parse_and())
        return node

    def parse_and(self):
        node = self.parse_factor()
        while self.peek() == "AND":
            self.take()
            node = ("and", node, self.parse_factor())
        return node

    def parse_factor(self):
        tok = self.peek()
        if tok == "(":
            self.take()
            node = self.parse_or()
            if self.peek() != ")":
                raise ValueError("unbalanced parentheses")
            self.take()
            return node
        if tok is None:
            raise ValueError("unexpected end of expression")
        lic = self.take()
        if self.peek() == "WITH":
            self.take()
            exc = self.take()
            return ("with", lic, exc)
        return ("lic", lic)


def allowed(node) -> bool:
    kind = node[0]
    if kind == "lic":
        return node[1].lower() in ALLOWED
    if kind == "with":
        return node[1].lower() in ALLOWED and node[2].lower() in ALLOWED_EXCEPTIONS
    if kind == "or":
        return allowed(node[1]) or allowed(node[2])
    if kind == "and":
        return allowed(node[1]) and allowed(node[2])
    raise ValueError(f"unknown node {kind}")


def evaluate(expr: str) -> bool:
    return allowed(Parser(tokenize(expr)).parse_or())


def scan_spdx_headers() -> tuple[int, list[str]]:
    """Check every Rust source file for an approved SPDX expression."""
    violations: list[str] = []
    checked = 0
    for path in sorted(Path("crates").rglob("*.rs")):
        checked += 1
        try:
            first = path.read_text(errors="replace").splitlines()[0]
        except IndexError:
            violations.append(f"{path}: empty Rust source file")
            continue
        if not first.startswith(SPDX_PREFIX):
            violations.append(f"{path}: missing SPDX header")
            continue
        expr = first[len(SPDX_PREFIX):].strip()
        if expr not in SPDX_ALLOWED:
            violations.append(f"{path}: unexpected SPDX expression {expr!r}")
        if FORBIDDEN.search(expr):
            violations.append(f"{path}: forbidden license token in {expr!r}")
    return checked, violations


def main() -> int:
    verbose = "--verbose" in sys.argv[1:]
    proc = subprocess.run(
        ["cargo", "metadata", "--format-version", "1"],
        check=True, capture_output=True, text=True,
    )
    metadata = json.loads(proc.stdout)
    violations: list[str] = []
    seen: dict[str, int] = {}

    for pkg in sorted(metadata["packages"], key=lambda p: (p["name"], p["version"])):
        name = pkg["name"]
        version = pkg["version"]
        lic = pkg.get("license") or pkg.get("license_file") or ""
        label = f"{name} {version}"

        if name in ROOT_PACKAGES:
            expected = ROOT_LICENSE_OVERRIDES.get(name, "Apache-2.0")
            if lic != expected:
                violations.append(
                    f"{label}: workspace crate must declare {expected!r}, got {lic!r}"
                )
            continue

        if not lic:
            violations.append(f"{label}: missing license")
            continue

        if FORBIDDEN.search(lic):
            violations.append(f"{label}: forbidden copyleft/data license in {lic!r}")
            continue

        try:
            ok = evaluate(lic)
        except ValueError as exc:
            violations.append(f"{label}: cannot parse {lic!r}: {exc}")
            continue

        if not ok:
            violations.append(f"{label}: no allowed license in {lic!r}")
            continue

        seen[lic] = seen.get(lic, 0) + 1

    checked, spdx_violations = scan_spdx_headers()
    violations.extend(spdx_violations)

    # Normative RFC 7932 data is not Rust source; audit its recorded provenance
    # separately. Do not accept an unrecorded replacement of the dictionary.
    data_dir = Path("crates/rustmpeg-image/src/jxl/brotli_data")
    expected_data = {
        "dictionary.bin": (122784, "20e42eb1b511c21806d4d227d07e5dd06877d8ce7b3a817f378f313653f35c70"),
        "word_bits.bin": (25, "7e1df5f73dd3a698545922aa87c08499be5f9a4328e0b179f81c3d74865cfbe7"),
        "transforms.bin": (648, "5623ec99ac8ce9e1d3bbdc1fc4f893dcc31ec30f88d3b21d4615e87f0f063006"),
    }
    for name, (size, digest) in expected_data.items():
        path = data_dir / name
        if not path.is_file():
            violations.append(f"{path}: missing normative data")
            continue
        data = path.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
            violations.append(f"{path}: normative data provenance checksum mismatch")
    notice = data_dir / "LICENSE"
    if not notice.is_file() or "SPDX-License-Identifier: BSD-3-Clause" not in notice.read_text():
        violations.append(f"{notice}: missing normative data license")

    print(f"cargo metadata: {len(metadata['packages'])} packages")
    print(f"rust sources: {checked} SPDX headers checked")
    print(f"RFC 7932 data: {len(expected_data)} files checked against recorded SHA-256 hashes")
    for lic, count in sorted(seen.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {count:4d}  {lic}")
    if verbose:
        for pkg in sorted(metadata["packages"], key=lambda p: p["name"]):
            print(f"  {pkg['name']} {pkg['version']}: {pkg.get('license')}")

    if violations:
        print("\nLICENSE VIOLATIONS:")
        for item in violations:
            print(f"  - {item}")
        return 1

    print("\nlicense audit: OK (all packages permissive, no copyleft)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
