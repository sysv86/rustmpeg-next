#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise JPEG XL using synthetic media and external cjxl/djxl executables."""

import itertools
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("tiny", 1, 1, 3), ("tiny_odd", 7, 5, 3), ("odd", 73, 59, 3),
    ("boundary255", 255, 257, 3), ("boundary256", 256, 256, 3),
    ("boundary257", 257, 259, 3), ("alpha", 65, 47, 4),
    ("alpha_multi", 273, 265, 4), ("gray", 91, 67, 1),
    ("gray_multi", 257, 259, 1),
)


def run(*args):
    result = subprocess.run([str(arg) for arg in args], cwd=ROOT,
                            capture_output=True, timeout=180, check=False)
    if result.returncode:
        raise RuntimeError(f"{args}: exit {result.returncode}\n"
                           f"{result.stdout.decode(errors='replace')}\n"
                           f"{result.stderr.decode(errors='replace')}")
    return result.stdout


def fixture(path, width, height, channels, depth):
    maximum = (1 << depth) - 1
    tuple_type = {1: "GRAYSCALE", 3: "RGB", 4: "RGB_ALPHA"}[channels]
    header = (f"P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH {channels}\n"
              f"MAXVAL {maximum}\nTUPLTYPE {tuple_type}\nENDHDR\n")
    values = [(x * 7 + y * 13 + c * 43 + ((x // 11 + y // 7) % 2) * 63
               + (x * y) % 27) & 255 for y in range(height)
              for x in range(width) for c in range(channels)]
    if depth == 16:
        values = [(v * 257 + i * 19) & 65535 for i, v in enumerate(values)]
    size = depth // 8
    path.write_bytes(header.encode() + b"".join(v.to_bytes(size, "big") for v in values))
    return b"".join(v.to_bytes(size, "little") for v in values)


def read_pam(path, width, height, channels, depth):
    header, data = path.read_bytes().split(b"ENDHDR\n", 1)
    if not header.startswith(b"P7\n"):
        raise ValueError(f"Not a PAM file: {path}")
    fields = dict(line.split(maxsplit=1) for line in header.splitlines()[1:]
                  if line and not line.startswith(b"#"))
    actual = tuple(int(fields[key]) for key in (b"WIDTH", b"HEIGHT", b"DEPTH", b"MAXVAL"))
    expected = (width, height, channels, (1 << depth) - 1)
    if actual != expected or len(data) != width * height * channels * (depth // 8):
        raise AssertionError(f"Unexpected PAM shape: {actual} vs {expected}, {path}")
    if depth == 16:
        data = b"".join(data[i:i + 2][::-1] for i in range(0, len(data), 2))
    return data


def compare(actual, expected, tolerance, label):
    if len(actual) != len(expected):
        raise AssertionError(f"{label}: size {len(actual)} != {len(expected)}")
    maximum = max((abs(a - b) for a, b in zip(actual, expected)), default=0)
    if maximum > tolerance:
        raise AssertionError(f"{label}: maximum difference {maximum} > {tolerance}")
    return maximum


def pfm_fixture(path, width, height, channels, values):
    rows = [b"".join(struct.pack("<f", values[(x * 3 + y * 5 + c) % len(values)])
                     for x in range(width) for c in range(channels))
            for y in range(height)]
    magic = "PF" if channels == 3 else "Pf"
    path.write_bytes(f"{magic}\n{width} {height}\n-1.0\n".encode() + b"".join(reversed(rows)))
    return b"".join(rows)


def read_pfm(path, width, height, channels):
    magic, dimensions, scale, data = path.read_bytes().split(b"\n", 3)
    if (magic != (b"PF" if channels == 3 else b"Pf")
            or tuple(map(int, dimensions.split())) != (width, height)
            or abs(float(scale)) != 1.0 or len(data) != width * height * channels * 4):
        raise AssertionError(f"Unexpected PFM format: {path}")
    if float(scale) > 0:
        data = b"".join(data[i:i + 4][::-1] for i in range(0, len(data), 4))
    stride = width * channels * 4
    return b"".join(data[y * stride:(y + 1) * stride] for y in reversed(range(height)))


def box(kind, payload):
    return struct.pack(">I4s", len(payload) + 8, kind) + payload


def metadata_fixtures(work, decoder):
    """Compare Brotli-compressed auxiliary boxes with the original payloads."""
    source = work / "metadata.ppm"
    pixels = bytes((0, 17, 34, 51, 68, 85))
    source.write_bytes(b"P6\n2 1\n255\n" + pixels)
    bare = work / "metadata-bare.jxl"
    run("cjxl", source, bare, "-d", 0, "--container=0", "--quiet")
    codestream = bare.read_bytes()
    assert codestream.startswith(b"\xff\x0a")
    base = (b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"
            + box(b"ftyp", b"jxl " + b"\0" * 4 + b"jxl ") + box(b"jxlc", codestream))
    # TIFF header and empty IFD; Exif offset skips a deliberately included prefix.
    exif = b"II*\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    exif_payload = b"\x00\x00\x00\x03abc" + exif
    xml = b"<x>" + b"xyzwqj0123456789" * 64 + b"</x>"
    exif_source, xml_source = work / "exif-source", work / "xml-source"
    exif_source.write_bytes(exif_payload)
    xml_source.write_bytes(xml)
    for quality in (0, 1, 3, 5, 9, 11):
        compressed_exif = run("brotli", "-q", quality, "-c", exif_source)
        compressed_xml = run("brotli", "-q", quality, "-c", xml_source)
        candidate = work / f"metadata-q{quality}.jxl"
        candidate.write_bytes(base + box(b"brob", b"Exif" + compressed_exif)
                              + box(b"brob", b"xml " + compressed_xml))
        raw, meta = work / f"metadata-q{quality}.raw", work / f"metadata-q{quality}"
        run(decoder, candidate, raw, meta)
        compare(raw.read_bytes(), pixels, 0, "metadata image pixels")
        compare((meta / "exif.bin").read_bytes(), exif, 0, "compressed Exif")
        compare((meta / "xmp.xml").read_bytes(), xml, 0, "compressed XML")
        print(f"PASS brob metadata q={quality}", flush=True)
    # This short XML fixture uses the static dictionary at quality 5 on brotli 1.2.1.
    dictionary_xml = b"<xmp><title>Sample metadata</title></xmp>"
    xml_source.write_bytes(dictionary_xml)
    compressed = run("brotli", "-q", 5, "-c", xml_source)
    candidate = work / "metadata-dictionary.jxl"
    candidate.write_bytes(base + box(b"brob", b"xml " + compressed))
    meta = work / "metadata-dictionary"
    run(decoder, candidate, work / "metadata-dictionary.raw", meta)
    compare((meta / "xmp.xml").read_bytes(), dictionary_xml, 0, "dictionary XML")
    print("PASS brob static dictionary metadata", flush=True)
    return 7


def retained_vectors(work, decoder):
    """Check the four existing in-tree regression streams against djxl."""
    source = (ROOT / "crates/rustmpeg-image/tests/jxl.rs").read_text()
    cases = (
        ("ext_container", 8, 8, 3, 8, 1, 1),
        ("pq_gradient", 1088, 64, 1, 16, 1, 0),
        ("splines_jxl", 2048, 2048, 3, 8, 1, 1),
        ("traffic_jxl", 50, 80, 4, 8, 4, 0),
    )
    total = 0
    for name, width, height, channels, depth, frames, tolerance in cases:
        match = re.search(r"let " + re.escape(name) + r": &\[u8\] = &\[(.*?)\];", source, re.S)
        if not match:
            raise AssertionError(f"Missing retained fixture: {name}")
        data = bytes(int(token, 16) for token in re.findall(r"0x([0-9a-fA-F]+)", match[1]))
        jxl, raw, pam = (work / f"retained-{name}.{ext}" for ext in ("jxl", "raw", "pam"))
        metadata, frame_dir = work / f"{name}-metadata", work / f"{name}-frames"
        jxl.write_bytes(data)
        run(decoder, jxl, raw, metadata, frame_dir)
        run("djxl", jxl, pam, "--output_frames", f"--bits_per_sample={depth}",
            "--num_threads=2", "--quiet")
        if len(list(frame_dir.glob("frame-*.raw"))) != frames:
            raise AssertionError(f"Unexpected frame count: {name}")
        for index in range(frames):
            ref_path = pam if frames == 1 else Path(f"{pam}-{index}.pam")
            reference = read_pam(ref_path, width, height, channels, depth)
            actual = (frame_dir / f"frame-{index}.raw").read_bytes()
            difference = compare(actual, reference, tolerance, f"{name} frame {index}")
            total += 1
            print(f"PASS retained {name} frame {index}, maximum difference {difference}", flush=True)
    return total


def main():
    for tool in ("cargo", "cjxl", "djxl"):
        if not shutil.which(tool):
            raise RuntimeError(f"Required executable not found: {tool}")
    for tool in ("cjxl", "djxl"):
        subprocess.run([tool, "--version"], check=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    if not target.is_absolute():
        target = ROOT / target
    run("cargo", "build", "-p", "rustmpeg-image", "--example", "jxl_decode",
        "--example", "jxl_encode", "--target-dir", target)
    decoder = target / "debug/examples/jxl_decode"
    encoder = target / "debug/examples/jxl_encode"
    counts = {"lossless": 0, "float_lossless": 0, "lossy": 0, "encoder": 0,
              "high_integer": 0, "brob": 0, "retained_frames": 0}
    max_lossy = 0
    with tempfile.TemporaryDirectory(prefix="rustmpeg-jxl-oracle-") as directory:
        work = Path(directory)
        for name, width, height, channels in CASES + (("rgb16", 267, 259, 3),):
            depth = 16 if name == "rgb16" else 8
            source = work / f"{name}.pam"
            expected = fixture(source, width, height, channels, depth)
            jobs = [(0, effort, ()) for effort in (1, 3, 7, 9)]
            if depth == 8:
                jobs += [(d, e, ()) for d, e in itertools.product((0.5, 1, 3), (3, 7))]
                if name in ("odd", "alpha_multi", "gray_multi"):
                    jobs += [(1, 7, opts) for opts in (
                        ("--progressive_ac", "--qprogressive_ac", "--progressive_dc=1"),
                        ("--resampling=2",), ("--resampling=4",))]
            for index, (distance, effort, options) in enumerate(jobs):
                label = f"{name} d={distance} e={effort} {options}"
                jxl, raw, pam = (work / f"case-{index}.{ext}" for ext in ("jxl", "raw", "pam"))
                flags = ("-m", 0) if distance else ()
                run("cjxl", source, jxl, "-d", distance, "-e", effort,
                    "--num_threads=2", "--quiet", *flags, *options)
                run(decoder, jxl, raw)
                run("djxl", jxl, pam, f"--bits_per_sample={depth}", "--num_threads=2", "--quiet")
                reference = read_pam(pam, width, height, channels, depth)
                actual = raw.read_bytes()
                if not distance:
                    compare(reference, expected, 0, f"oracle {label}")
                    compare(actual, expected, 0, label)
                    counts["lossless"] += 1
                else:
                    max_lossy = max(max_lossy, compare(actual, reference, 1, label))
                    counts["lossy"] += 1
                print(f"PASS {label}", flush=True)
        for name, channels, values in (
            ("float_normal", 3, (0., 0.01, 0.25, 0.5, 0.75, 1.)),
            ("float_subnormal", 1, (2.**-149, 2.**-126, 2.**-100, 0., 0.2, 1.)),
            ("float_hdr", 3, (0., 0.5, 1., 2., 10., 100.)),
        ):
            width, height = 19, 13
            source = work / f"{name}.pfm"
            expected = pfm_fixture(source, width, height, channels, values)
            for effort in (3, 7):
                label = f"{name} d=0 e={effort}"
                jxl, raw, pfm = (work / f"float-case.{ext}" for ext in ("jxl", "raw", "pfm"))
                run("cjxl", source, jxl, "-d", 0, "-e", effort, "--num_threads=2", "--quiet")
                run(decoder, jxl, raw)
                run("djxl", jxl, pfm, "--num_threads=2", "--quiet")
                compare(read_pfm(pfm, width, height, channels), expected, 0, f"oracle {label}")
                compare(raw.read_bytes(), expected, 0, label)
                counts["float_lossless"] += 1
                print(f"PASS {label}", flush=True)
        for width, height in ((1, 1), (257, 3), (3, 257), (273, 265)):
            lossless, lossy = work / "own-lossless.jxl", work / "own-lossy.jxl"
            run(encoder, lossless, lossy, width, height)
            expected = bytes(v for y in range(height) for x in range(width) for v in (
                x * 255 // max(width - 1, 1), y * 255 // max(height - 1, 1),
                (x + y) * 255 // max(width + height - 2, 1), (x * 17 + y * 19) & 255))
            for jxl in (lossless, lossy):
                raw, pam = work / "own.raw", work / "own.pam"
                run(decoder, jxl, raw)
                run("djxl", jxl, pam, "--bits_per_sample=8", "--num_threads=2", "--quiet")
                reference = read_pam(pam, width, height, 4, 8)
                label = f"own {jxl.stem} {width}x{height}"
                compare(raw.read_bytes(), reference, 0 if jxl == lossless else 1, label)
                compare(reference[3::4], expected[3::4], 0, f"{label} alpha")
                if jxl == lossless:
                    compare(reference, expected, 0, label)
                counts["encoder"] += 1
                print(f"PASS {label}", flush=True)
        for depth in (17, 20, 24, 25, 30, 31):
            maximum = (1 << depth) - 1
            mid = maximum // 2
            samples = (0, 1, mid - 1, mid, mid + 1, maximum - 2, maximum - 1, maximum, 3)
            jxl, raw, pfm = (work / f"integer-{depth}.{ext}" for ext in ("jxl", "raw", "pfm"))
            run(encoder, "--integer", jxl, depth)
            run(decoder, jxl, raw)
            compare(raw.read_bytes(), struct.pack("<9I", *samples), 0, f"nominal {depth}-bit")
            run("djxl", jxl, pfm, "--num_threads=2", "--quiet")
            # The oracle exports normalized binary32, not exact nominal u32.
            expected = struct.pack("<9f", *(value / maximum for value in samples))
            compare(read_pfm(pfm, 3, 3, 1), expected, 0, f"normalized {depth}-bit oracle")
            counts["high_integer"] += 1
            print(f"PASS {depth}-bit integer (oracle normalized Float32)", flush=True)
        if shutil.which("brotli"):
            subprocess.run(["brotli", "--version"], check=True)
            counts["brob"] = metadata_fixtures(work, decoder)
        else:
            print("SKIPPED brob oracle: brotli executable unavailable", flush=True)
        counts["retained_frames"] = retained_vectors(work, decoder)
    print(f"PASS {counts}; lossy maximum difference {max_lossy}/255")


if __name__ == "__main__":
    main()
