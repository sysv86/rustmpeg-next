#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Smoke-test a separately obtained JPEG XL corpus and compare visible frames.

This is a differential test against djxl, not the official conformance checker.
No corpus media or reference arrays are imported. Reports distinguish decoding,
frame-count agreement, and numerical pixel agreement in the selected output space.
"""

import argparse
import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SIGNATURE = b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"


def within(path, root):
    path = path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f"corpus path escapes root: {path}")
    return path


def resolve_input(path, root):
    """Resolve symlinks and archive-exported relative symlink text safely."""
    seen = set()
    while True:
        path = within(path, root)
        if path in seen:
            raise ValueError(f"cyclic input alias: {path}")
        seen.add(path)
        with path.open("rb") as stream:
            prefix = stream.read(4097)
        if prefix.startswith((b"\xff\x0a", SIGNATURE)):
            return path
        if len(prefix) > 4096:
            raise ValueError(f"invalid JXL signature: {path}")
        alias = prefix.decode("utf-8").strip()
        if not alias or "\n" in alias or "\r" in alias or "\x00" in alias:
            raise ValueError(f"invalid alias: {path}")
        relative = Path(alias)
        if relative.is_absolute() or relative.suffix != ".jxl":
            raise ValueError(f"invalid relative JXL alias: {path}")
        path = path.parent / relative


def has_jbrd(path):
    """Inspect actual container box types, never search arbitrary pixel bytes."""
    with path.open("rb") as stream:
        if stream.read(12) != SIGNATURE:
            return False
        size = path.stat().st_size
        while stream.tell() < size:
            start = stream.tell()
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError("truncated box header")
            length, kind = struct.unpack(">I4s", header)
            header_size = 8
            if length == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    raise ValueError("truncated extended box size")
                length = int.from_bytes(extended, "big")
                header_size = 16
            if length == 0:
                length = size - start
            if length < header_size or start + length > size:
                raise ValueError("invalid box length")
            if kind == b"jbrd" or (kind == b"brob" and length >= header_size + 4
                                    and stream.read(4) == b"jbrd"):
                return True
            stream.seek(start + length)
    return False


def run(args, timeout):
    try:
        proc = subprocess.run([str(arg) for arg in args], cwd=ROOT,
                              capture_output=True, timeout=timeout, check=False)
        output = proc.stdout.decode(errors="replace")
        error = proc.stderr.decode(errors="replace")
        return proc.returncode, output, error
    except subprocess.TimeoutExpired:
        return None, "", f"timeout after {timeout}s"
    except OSError as exc:
        return None, "", str(exc)


def error_text(code, output, error):
    return f"exit={code}: {(error or output).strip()[-4000:]}"


def read_reference(path, floating):
    with path.open("rb") as stream:
        if floating:
            magic = stream.readline().strip()
            if magic not in (b"PF", b"Pf"):
                raise ValueError("unexpected PFM magic")
            width, height = map(int, stream.readline().split())
            scale = float(stream.readline())
            if abs(scale) != 1:
                raise ValueError("non-unit PFM scale")
            channels = 3 if magic == b"PF" else 1
            stride = width * channels * 4
            raw = stream.read()
            if len(raw) != stride * height:
                raise ValueError("unexpected PFM payload length")
            raw = b"".join(raw[y * stride:(y + 1) * stride]
                           for y in reversed(range(height)))
            values = array.array("f")
            values.frombytes(raw)
            if (scale < 0) != (sys.byteorder == "little"):
                values.byteswap()
            return width, height, channels, 32, None, (), values
        if stream.readline().strip() != b"P7":
            raise ValueError("unexpected PAM magic")
        fields = {}
        tuple_types = []
        while True:
            line = stream.readline()
            if not line:
                raise ValueError("truncated PAM header")
            if line.strip() == b"ENDHDR":
                break
            if line.strip() and not line.startswith(b"#"):
                key, value = line.split(maxsplit=1)
                fields[key] = value.strip()
                if key == b"TUPLTYPE":
                    tuple_types.append(value.strip().decode("ascii"))
        width, height, channels, maximum = (int(fields[key]) for key in
                                              (b"WIDTH", b"HEIGHT", b"DEPTH", b"MAXVAL"))
        if not 1 <= maximum <= 65535 or maximum & (maximum + 1):
            raise ValueError(f"unexpected PAM MAXVAL {maximum}")
        depth = 8 if maximum <= 255 else 16
        values = array.array("B" if depth == 8 else "H")
        values.frombytes(stream.read())
        if depth == 16 and sys.byteorder == "little":
            values.byteswap()
        if len(values) != width * height * channels:
            raise ValueError("unexpected PAM sample count")
        return width, height, channels, depth, maximum, tuple_types, values


def reference_files(base):
    if base.is_file():
        return [base]
    numbered = []
    for path in base.parent.glob(base.name + "-*" + base.suffix):
        match = re.fullmatch(re.escape(base.name) + r"-(\d+)" + re.escape(base.suffix), path.name)
        if match:
            numbered.append((int(match[1]), path))
    numbered.sort()
    if [i for i, _ in numbered] != list(range(len(numbered))):
        raise ValueError("noncontiguous oracle frame indices")
    return [p for _, p in numbered]


def compare_frame(raw, ref, shape, depth, floating, extras):
    width, height, channels, ref_depth, maximum, tuple_types, expected = read_reference(ref, floating)
    main_channels = shape[2]
    if channels > main_channels and not floating:
        main_type = {1: "GRAYSCALE", 2: "GRAYSCALE_ALPHA", 3: "RGB", 4: "RGB_ALPHA"}[main_channels]
        # PAM can append auxiliary samples even without --output_extra_channels.
        # Only strip them when the explicit tuple labels match the manifest.
        if (channels != main_channels + len(extras)
                or tuple_types != [main_type, *extras]):
            raise ValueError(f"unexpected auxiliary PAM tuple types: {tuple_types}")
        selected = array.array(expected.typecode, [0]) * (width * height * main_channels)
        for c in range(main_channels):
            selected[c::main_channels] = expected[c::channels]
        expected = selected
        channels = main_channels
    if (width, height, channels) != shape or ref_depth != depth:
        raise ValueError(f"oracle shape/depth {(width, height, channels, ref_depth)} "
                         f"does not match decoder expectation {(*shape, depth)}")
    actual = array.array("f" if floating else ("B" if depth == 8 else "H"))
    actual.frombytes(raw.read_bytes())
    if depth > 8 and sys.byteorder != "little":
        actual.byteswap()
    if len(actual) != len(expected):
        raise ValueError(f"sample count mismatch: {len(actual)} != {len(expected)}")
    if not floating:
        # djxl PAM can retain the nominal MAXVAL even when asked for 16 bits.
        # Scale its nominal samples into rustmpeg's full-range storage domain.
        storage_max = (1 << depth) - 1
        if maximum != storage_max:
            expected = array.array(expected.typecode, ((v * storage_max + maximum // 2) // maximum
                                                       for v in expected))
    if actual.tobytes() == expected.tobytes():
        return len(actual), 0, 0.0, 0.0, 0.0, maximum
    peak = total = squares = different = 0
    for a, b in zip(actual, expected):
        if floating and not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError("nonfinite sample in non-identical float output")
        delta = abs(a - b)
        different += delta != 0
        peak = max(peak, delta)
        total += delta
        squares += delta * delta
    return len(actual), different, peak, total, squares, maximum


def compare_cmyk(source, work, args, row, raws, width, height, depth, extra_types):
    # djxl's PAM output for CMYK retains CMY+A+K even when sRGB is requested.
    # Compare native samples separately and use an independent ICC engine for
    # the display conversion, rather than comparing CMY against RGB.
    if depth != 8 or extra_types != ["Black"] or len(raws) != 1 or row["channels"] != 4:
        row.update(pixel="not_comparable", pixel_error="CMYK layout not covered by this harness")
        return row
    native_dir, metadata = work / "native", work / "native-metadata"
    code, output, error = run([args.decoder, "--native", source, work / "native.raw",
                               metadata, native_dir], args.timeout)
    if code != 0:
        row.update(pixel="not_comparable", pixel_error=error_text(code, output, error))
        return row
    native = (native_dir / "frame-0.raw").read_bytes()
    black = array.array("f")
    black.frombytes((native_dir / "extra-0-0.raw").read_bytes())
    if sys.byteorder != "little":
        black.byteswap()
    if len(native) != width * height * 4 or len(black) != width * height:
        raise ValueError("unexpected native CMYK plane size")
    k = bytes(min(255, max(0, math.floor(v * 255 + 0.5))) for v in black)
    oracle = work / "native.pam"
    code, output, error = run([args.djxl, source, oracle, "--output_extra_channels",
                               "--bits_per_sample=8", "--quiet", "--num_threads=2"], args.timeout)
    if code != 0:
        row.update(pixel="oracle_error", pixel_error=error_text(code, output, error))
        return row
    w, h, channels, ref_depth, maximum, labels, expected = read_reference(oracle, False)
    if (w, h, channels, ref_depth, maximum) != (width, height, 5, 8, 255) or labels != ["RGB_ALPHA", "Black"]:
        raise ValueError("unexpected native CMYK oracle layout")
    native_planes = [native[c::4] for c in range(4)] + [k]
    row["native_cmyka_max_errors"] = [max(abs(a - b) for a, b in zip(plane, expected[c::5]))
                                     for c, plane in enumerate(native_planes)]
    if not args.cmyk_srgb_icc or not shutil.which(args.magick):
        row.update(pixel="not_comparable", pixel_error="native CMYK compared; display ICC oracle requires --cmyk-srgb-icc and magick")
        return row
    cmyk = bytearray(width * height * 4)
    for c, plane in enumerate([*native_planes[:3], k]):
        cmyk[c::4] = plane
    raw_cmyk = work / "cmyk.raw"
    raw_cmyk.write_bytes(cmyk)
    reference = work / "lcms.rgb"
    code, output, error = run([args.magick, "-size", f"{width}x{height}", "-depth", "8",
                               f"cmyk:{raw_cmyk}", "-profile", metadata / "profile.icc",
                               "-intent", "Perceptual", "-profile", args.cmyk_srgb_icc,
                               "-depth", "8", f"rgb:{reference}"], args.timeout)
    if code != 0:
        row.update(pixel="oracle_error", pixel_error=error_text(code, output, error))
        return row
    actual, rgb = raws[0].read_bytes(), reference.read_bytes()
    if len(actual) != len(native) or len(rgb) != width * height * 3:
        raise ValueError("unexpected CMYK display output size")
    expected_rgba = bytearray(len(actual))
    for c in range(3):
        expected_rgba[c::4] = rgb[c::3]
    expected_rgba[3::4] = native[3::4]
    deltas = [abs(a - b) for a, b in zip(actual, expected_rgba)]
    row.update(pixel="exact" if max(deltas) == 0 else "different", samples=len(deltas),
               different_samples=sum(d != 0 for d in deltas), max_error=max(deltas),
               mae=sum(deltas) / len(deltas), rms=math.sqrt(sum(d*d for d in deltas) / len(deltas)),
               display_alpha_exact=actual[3::4] == native[3::4],
               oracle_space="CMYK native -> LCMS perceptual sRGB", oracle_frames=1,
               error_units="uint8_full_range_sample")
    return row


def check_case(source, spec, work, args):
    row = {"decode": "not_run", "pixel": "not_run", "expected_frames": len(spec["frames"])}
    if has_jbrd(source):
        row.update(decode="scope_excluded_jbrd", reason="legacy JPEG reconstruction excluded")
        return row
    work.mkdir()
    frame_dir = work / "frames"
    code, output, error = run([args.decoder, source, work / "first.raw", work / "metadata", frame_dir],
                              args.timeout)
    if code != 0:
        row.update(decode="timeout" if code is None and error.startswith("timeout") else "error",
                   decode_error=error_text(code, output, error))
        return row
    row["decode"] = "ok"
    raws = sorted(frame_dir.glob("frame-*.raw"), key=lambda f: int(f.stem.split("-")[-1]))
    row["decoded_frames"] = len(raws)
    row["frame_count_match"] = len(raws) == row["expected_frames"]
    match = re.search(r"Probed JXL: .*?, (\d+)x(\d+),", output)
    if not match or not raws:
        row.update(pixel="not_comparable", pixel_error="decoder did not report shape/frames")
        return row
    width, height = map(int, match.groups())
    # The example emits storage-depth pixels, not the nominal sample bit depth.
    nominal = spec["bits_per_sample"][0]
    floating = spec["exp_bits_per_sample"][0] != 0
    if not floating and nominal > 16:
        row.update(pixel="not_comparable", pixel_error="nominal high integer requires separate oracle")
        return row
    depth = 32 if floating else (8 if nominal <= 8 else 16)
    stride = width * height * (depth // 8)
    channels, remainder = divmod(raws[0].stat().st_size, stride)
    if remainder or channels not in (1, 2, 3, 4):
        row.update(pixel="not_comparable", pixel_error="unexpected main pixel storage shape")
        return row
    if floating and channels not in (1, 3):
        row.update(pixel="not_comparable", pixel_error="PFM cannot retain alpha")
        return row
    row.update(width=width, height=height, channels=channels, storage_bits=depth,
               associated_alpha="unknown")
    # jxlinfo is a black-box header probe. For embedded ICC our default decoder
    # renders sRGB; for enumerated color it retains the native encoding.
    code, info, error = run([args.jxlinfo, "-v", source], args.timeout)
    if code != 0:
        row.update(pixel="not_comparable", pixel_error=error_text(code, info, error))
        return row
    info += error
    row["associated_alpha"] = "alpha premultiplied: 1" in info
    extra_types = list(spec.get("extra_channel_type", []))
    if "Alpha" in extra_types:
        alpha_index = extra_types.index("Alpha")
        alpha_depth = spec["bits_per_sample"][alpha_index + 1]
        if row["associated_alpha"] or alpha_depth != nominal:
            row.update(pixel="not_comparable", alpha_bits=alpha_depth,
                       pixel_error="associated alpha or mixed alpha depth: PAM association/precision equivalence not established")
            return row
        extra_types.pop(alpha_index)
    if 'Color space: "CMYK"' in info:
        return compare_cmyk(source, work, args, row, raws, width, height, depth, extra_types)
    profile = []
    if re.search(r"\d+-byte ICC profile", info):
        profile = ["--color_space=" + ("Gra_D65_Per_SRG" if channels <= 2 else "RGB_D65_SRG_Per_SRG")]
        row["oracle_space"] = profile[0].split("=", 1)[1]
    else:
        row["oracle_space"] = "native"
    oracle = work / ("reference.pfm" if floating else "reference.pam")
    flags = [] if floating else [f"--bits_per_sample={depth}"]
    code, output, error = run([args.djxl, source, oracle, "--output_frames", "--num_threads=2",
                               "--quiet", *flags, *profile], args.timeout)
    if code != 0:
        row.update(pixel="oracle_timeout" if code is None and error.startswith("timeout") else "oracle_error",
                   pixel_error=error_text(code, output, error))
        return row
    references = reference_files(oracle)
    row["oracle_frames"] = len(references)
    if len(references) != len(raws):
        row.update(pixel="frame_count_mismatch", pixel_error="oracle and decoder frame counts differ")
        return row
    samples = differing = maximum = total = squares = 0
    maxima = set()
    try:
        for raw, ref in zip(raws, references):
            n, diff, peak, absolute, squared, sample_max = compare_frame(
                raw, ref, (width, height, channels), depth, floating, extra_types)
            maxima.add(sample_max)
            samples += n
            differing += diff
            maximum = max(maximum, peak)
            total += absolute
            squares += squared
    except (OSError, ValueError) as exc:
        row.update(pixel="not_comparable", pixel_error=str(exc))
        return row
    if len(maxima) != 1:
        row.update(pixel="not_comparable", pixel_error="oracle frame sample ranges differ")
        return row
    row.update(pixel="exact" if maximum == 0 else "different", samples=samples,
               different_samples=differing, max_error=maximum,
               mae=total / samples, rms=math.sqrt(squares / samples),
               oracle_maxval=maxima.pop(),
               error_units="float_sample" if floating else f"uint{depth}_full_range_sample")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="external corpus testcases directory")
    parser.add_argument("--decoder", type=Path, default=ROOT / "target/release/examples/jxl_decode")
    parser.add_argument("--djxl", default="djxl")
    parser.add_argument("--jxlinfo", default="jxlinfo")
    parser.add_argument("--magick", default="magick", help="optional independent LCMS executable")
    parser.add_argument("--cmyk-srgb-icc", type=Path, help="sRGB profile for the independent CMYK display conversion")
    parser.add_argument("--timeout", type=int, default=180, help="per subprocess seconds")
    parser.add_argument("--revision", default="unknown", help="caller-verified corpus revision")
    parser.add_argument("--report", type=Path, help="optional JSON report destination")
    parser.add_argument("--case", action="append", help="run only named cases (repeatable)")
    args = parser.parse_args()
    args.corpus = args.corpus.resolve(strict=True)
    args.decoder = args.decoder.resolve(strict=True)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    for tool in (args.djxl, args.jxlinfo):
        if not shutil.which(tool):
            parser.error(f"missing executable: {tool}")
    cases = sorted(p.parent for p in args.corpus.glob("*/test.json"))
    if args.case:
        cases = [p for p in cases if p.name in args.case]
        if set(args.case) != {p.name for p in cases}:
            parser.error("unknown case requested")
    if not cases:
        parser.error("no cases found")
    levels = {}
    for level in (5, 10):
        manifest = args.corpus / f"main_level{level}.txt"
        if manifest.is_file():
            for name in manifest.read_text().split():
                levels.setdefault(name, []).append(level)
    _, version, version_error = run([args.djxl, "--version"], args.timeout)
    report = {"revision": args.revision, "corpus": str(args.corpus),
              "decoder": str(args.decoder), "decoder_sha256": hashlib.sha256(args.decoder.read_bytes()).hexdigest(),
              "oracle_version": (version + version_error).strip(),
              "scope": "visible main pixels including first alpha, not auxiliary-plane or official reference conformance",
              "cases": []}
    cache = {}
    with tempfile.TemporaryDirectory(prefix="rustmpeg-jxl-conformance-") as directory:
        for case in cases:
            row = {"case": case.name, "levels": levels.get(case.name, [])}
            try:
                spec = json.loads(within(case / "test.json", args.corpus).read_text())
                source = resolve_input(case / "input.jxl", args.corpus)
                row["source"] = str(source.relative_to(args.corpus))
                # Alias cases share byte-identical input; preserve their separate
                # manifest expectations while avoiding repeated expensive decode.
                key = (source, tuple(spec["bits_per_sample"]), tuple(spec["exp_bits_per_sample"]),
                       len(spec["frames"]))
                if key in cache:
                    result, original = cache[key]
                    row["reused_from"] = original
                else:
                    result = check_case(source, spec, Path(directory) / case.name, args)
                    cache[key] = (result, case.name)
                row.update(result)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                row.update(decode="harness_error", pixel="not_run", decode_error=str(exc))
            report["cases"].append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    report["decode_counts"] = dict(Counter(row["decode"] for row in report["cases"]))
    report["pixel_counts"] = dict(Counter(row["pixel"] for row in report["cases"]))
    print(json.dumps({k: report[k] for k in ("decode_counts", "pixel_counts")}, sort_keys=True))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    # Smoke failures, timeouts, and comparison failures are distinct from numerical
    # differences, which are measured rather than assigned an invented tolerance.
    return int(any(row["decode"] not in ("ok", "scope_excluded_jbrd")
                   or row.get("frame_count_match") is False
                   or (row["decode"] == "ok" and row["pixel"] not in ("exact", "different"))
                   for row in report["cases"]))


if __name__ == "__main__":
    sys.exit(main())
