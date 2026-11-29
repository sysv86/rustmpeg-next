# SPDX-License-Identifier: Apache-2.0
"""Extract normative RFC 7932 Appendix A/B data from a local RFC text file."""

import argparse
import ast
import hashlib
from pathlib import Path
import re
import zlib


SOURCE_SHA256 = "394abd1879e016f4eac89512c2acaf92f7b2d67feb8ab58b6b118c213be07146"
EXPECTED = {
    "dictionary.bin": (122784, 0x5136cb04, "20e42eb1b511c21806d4d227d07e5dd06877d8ce7b3a817f378f313653f35c70"),
    "word_bits.bin": (25, 0x4a924b7d, "7e1df5f73dd3a698545922aa87c08499be5f9a4328e0b179f81c3d74865cfbe7"),
    "transforms.bin": (648, 0x3d965f81, "5623ec99ac8ce9e1d3bbdc1fc4f893dcc31ec30f88d3b21d4615e87f0f063006"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def extract(raw):
    require(hashlib.sha256(raw).hexdigest() == SOURCE_SHA256, "Unexpected RFC text hash")
    text = raw.decode("ascii")
    appendix_a, remainder = text.split("\nAppendix A.  Static Dictionary Data\n", 1)[1].split(
        "\nAppendix B.  List of Word Transformations\n", 1)
    appendix_b = remainder.split("\nAppendix C.", 1)[0]
    dictionary = bytes.fromhex("".join(re.findall(r"^      ([0-9a-f]+)$", appendix_a, re.M)))
    depths = bytes(map(int, re.findall(r"\d+", appendix_a.split("NDBITS :=", 1)[1])))
    require(len(depths) == 25, "Invalid word-size table")
    require(sum(n * (1 << depths[n]) for n in range(4, 25)) == len(dictionary),
            "Dictionary layout mismatch")
    rows = re.findall(r'^\s*(\d+)\s+("(?:\\.|[^"\\])*")\s+(\w+)\s+("(?:\\.|[^"\\])*")\s*$', appendix_b, re.M)
    require(len(rows) == 121, "Invalid transform count")
    transforms = bytearray()
    operations = {"Identity": 0, "FermentFirst": 1, "FermentAll": 2}
    operations.update({f"OmitFirst{n}": 2 + n for n in range(1, 10)})
    operations.update({f"OmitLast{n}": 11 + n for n in range(1, 10)})
    for index, (identifier, prefix, operation, suffix) in enumerate(rows):
        require(index == int(identifier), "Nonsequential transform ID")
        require(operation in operations, f"Unknown dictionary operation: {operation}")
        transforms.extend(ast.literal_eval(prefix).encode("latin-1")
                          + bytes((0, operations[operation]))
                          + ast.literal_eval(suffix).encode("latin-1") + b"\0")
    result = {"dictionary.bin": dictionary, "word_bits.bin": depths, "transforms.bin": bytes(transforms)}
    for name, data in result.items():
        size, crc, sha = EXPECTED[name]
        require(len(data) == size and zlib.crc32(data) == crc
                and hashlib.sha256(data).hexdigest() == sha, f"Data verification failed: {name}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Official RFC 7932 plain text")
    parser.add_argument("destination", type=Path, help="Existing data directory with the RFC license notice")
    args = parser.parse_args()
    notice = args.destination / "LICENSE"
    require(notice.is_file() and "SPDX-License-Identifier: BSD-3-Clause" in notice.read_text(),
            "Destination must retain the RFC 7932 BSD license notice")
    for name, data in extract(args.source.read_bytes()).items():
        (args.destination / name).write_bytes(data)
        print(name, len(data), f"crc32={zlib.crc32(data):08x}", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
