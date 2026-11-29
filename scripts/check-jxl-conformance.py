#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Smoke-test a separately obtained JPEG XL corpus and compare visible frames.

This is a differential test against djxl, with optional independent checks against
hash-verified external reference arrays. It is not the full official conformance
checker. No corpus media or reference arrays are imported into the repository.
Reports distinguish decoding, frame counts, pixel differences, and reference limits.
"""

import argparse
import array
import ast
from collections import Counter
import hashlib
from fractions import Fraction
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


def read_float_array(path):
    values = array.array("f")
    values.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        values.byteswap()
    return values


def read_npy(path):
    """Read the little-endian float32 raster subset used by the corpus."""
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if prefix == b"\x93NUMPY\x01\x00":
            length_bytes = 2
        elif prefix == b"\x93NUMPY\x02\x00":
            length_bytes = 4
        else:
            raise ValueError("unsupported NPY version")
        length = int.from_bytes(stream.read(length_bytes), "little")
        if not 0 < length <= 65536:
            raise ValueError("invalid NPY header size")
        header = ast.literal_eval(stream.read(length).decode("ascii"))
        shape = header["shape"]
        if (header["descr"] != "<f4" or header["fortran_order"] is not False
                or len(shape) != 4 or any(type(n) is not int or n <= 0 for n in shape)):
            raise ValueError("expected four-dimensional little-endian float32 NPY")
        values = array.array("f")
        values.frombytes(stream.read())
        if sys.byteorder != "little":
            values.byteswap()
        if len(values) != math.prod(shape):
            raise ValueError("NPY payload size mismatch")
        return shape, values


def verify_reference(case, spec, name, root):
    path = within(case / name, root)
    expected = spec["sha256sums"][name]
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"reference hash mismatch: {name}")
    return path


def read_manifest_metadata(path):
    metadata = {"extra": [], "frame": []}
    lengths = {"tone": 4, "color": 2, "extra": 3, "ticks": 2, "frame": 2}
    for line in path.read_text().splitlines():
        key, *fields = line.split("\t")
        if key not in lengths or len(fields) != lengths[key]:
            raise ValueError(f"invalid metadata TSV row: {key}")
        if key == "extra":
            metadata[key].append([fields[0], int(fields[1]), int(fields[2])])
        elif key == "frame":
            metadata[key].append([int(fields[0]), bytes.fromhex(fields[1]).decode("utf-8")])
        elif key in metadata:
            raise ValueError(f"duplicate metadata TSV row: {key}")
        elif key == "tone":
            metadata[key] = [float(fields[0]), float(fields[1]), int(fields[2]), float(fields[3])]
        else:
            metadata[key] = list(map(int, fields))
    if not all(key in metadata for key in ("tone", "color")) or not metadata["frame"]:
        raise ValueError("incomplete metadata TSV")
    return metadata


def compare_metadata(path, spec):
    actual = read_manifest_metadata(path)
    errors = []
    tone_keys = ("intensity_target", "min_nits", "relative_to_max_display", "linear_below")
    for key, value in zip(tone_keys, actual["tone"]):
        expected = spec[key]
        match = value == expected if key == "relative_to_max_display" else math.isclose(
            value, expected, rel_tol=1e-6, abs_tol=1e-7)
        if not match:
            errors.append(f"{key}: {value} != {expected}")
    extra = spec["extra_channel_type"]
    bits, exponents = spec["bits_per_sample"], spec["exp_bits_per_sample"]
    if len(bits) != len(extra) + 1 or len(exponents) != len(bits):
        raise ValueError("invalid manifest sample depths")
    if actual["color"] != [bits[0], exponents[0]]:
        errors.append(f"color depth: {actual['color']} != {[bits[0], exponents[0]]}")
    expected_extra = [[kind, b, e] for kind, b, e in zip(extra, bits[1:], exponents[1:])]
    if actual["extra"] != expected_extra:
        errors.append(f"extra channels: {actual['extra']} != {expected_extra}")
    frames = spec["frames"]
    if len(actual["frame"]) != len(frames):
        errors.append(f"metadata frame count: {len(actual['frame'])} != {len(frames)}")
    ticks = actual.get("ticks")
    if ticks and min(ticks) <= 0:
        errors.append(f"invalid tick rate: {ticks}")
        ticks = None
    if any("duration" in frame for frame in frames) != (ticks is not None):
        errors.append("animation tick rate presence differs from manifest durations")
    durations = []
    for i, ((duration, name), expected) in enumerate(zip(actual["frame"], frames)):
        if name != expected["name"]:
            errors.append(f"frame {i} name: {name!r} != {expected['name']!r}")
        seconds = Fraction(duration * ticks[1], ticks[0]) if ticks else Fraction(0)
        expected_seconds = Fraction(str(expected.get("duration", 0)))
        if duration < 0 or (not ticks and duration != 0) or not math.isclose(
                float(seconds), float(expected_seconds), rel_tol=1e-6, abs_tol=1e-9):
            errors.append(f"frame {i} duration: {seconds}s != {expected_seconds}s")
        durations.append(str(seconds))
    return dict(metadata_status="mismatch" if errors else "match", metadata_errors=errors,
                metadata_actual=actual, metadata_duration_seconds=durations)


def check_original_icc(source, spec, work, args, embedded):
    name = spec.get("original_icc")
    if not name:
        return {"original_icc_status": "not_specified"}
    if not embedded:
        # Enumerated color has no embedded byte sequence to preserve. The
        # reference profile comparison independently checks its transform.
        return {"original_icc_status": "enumerated_no_embedded_profile"}
    metadata = work / "native-metadata"
    profile = metadata / "profile.icc"
    if not profile.is_file():
        code, output, error = run([args.decoder, "--native", source, work / "icc-check.raw",
                                   metadata], args.timeout)
        if code != 0:
            raise ValueError(error_text(code, output, error))
        (work / "icc-check.raw").unlink(missing_ok=True)
    actual = hashlib.sha256(profile.read_bytes()).hexdigest()
    expected = spec["sha256sums"][name]
    return dict(original_icc_status="match" if actual == expected else "mismatch",
                original_icc_sha256=actual, original_icc_expected_sha256=expected)


def srgb_enum(info):
    return all(line in info.splitlines() for line in (
        "Color space: RGB", "White point: D65", "Primaries: sRGB",
        "Transfer function: sRGB", "Rendering intent: Relative"))


def gray_srgb_enum(info):
    return all(line in info.splitlines() for line in (
        "Color space: Grayscale", "White point: D65",
        "Transfer function: sRGB", "Rendering intent: Relative"))


def supported_enum(info):
    if srgb_enum(info) or gray_srgb_enum(info):
        return True
    lines = set(info.splitlines())
    return {"Color space: RGB", "White point: D65", "Primaries: sRGB"} <= lines and (
        {"Transfer function: 709", "Rendering intent: Perceptual"} <= lines or
        {"Transfer function: gamma(0.454550)", "Rendering intent: Relative"} <= lines)


def icc_matrix_trc(path, normalize_power=False):
    """Compare RGB matrix/TRC or grayscale TRC transforms."""
    data = path.read_bytes()
    if (len(data) < 132 or data[12:24] not in (b"mntrRGB XYZ ", b"mntrGRAYXYZ ")
            or data[36:40] != b"acsp"):
        raise ValueError("not an RGB or grayscale matrix/TRC display profile")
    count = int.from_bytes(data[128:132], "big")
    if 132 + 12 * count > len(data):
        raise ValueError("truncated ICC tag table")
    tags = {}
    for i in range(count):
        name, offset, length = struct.unpack_from(">4sII", data, 132 + 12 * i)
        if offset + length > len(data) or name in tags:
            raise ValueError("invalid ICC tag")
        tags[name] = data[offset:offset + length]
    if any(name[:3] in (b"A2B", b"B2A", b"D2B", b"B2D") for name in tags):
        raise ValueError("ICC profile has alternative LUT transforms")
    keys = ((b"wtpt", b"kTRC") if data[16:20] == b"GRAY" else
            (b"wtpt", b"rXYZ", b"gXYZ", b"bXYZ", b"rTRC", b"gTRC", b"bTRC"))
    def canonical_tag(key):
        tag = tags[key]
        # ICC parametric type 3 with a=c=1, b=d=0 is precisely the
        # type-0 power curve on the ICC domain. Preserve the exact exponent.
        if (normalize_power and key.endswith(b"TRC") and len(tag) == 32
                and tag[:12] == b"para\0\0\0\0\0\3\0\0"):
            g, a, b, c, d = struct.unpack_from(">5i", tag, 12)
            if (a, b, c, d) == (65536, 0, 65536, 0):
                return b"para\0\0\0\0\0\0\0\0" + struct.pack(">i", g)
        return tag
    return data[16:24], data[64:68], tuple(canonical_tag(key) for key in keys)


def native_float(source, work, args, native=True, render_spot=False):
    frame_dir, metadata = work / "float-frames", work / "float-metadata"
    flags = ["--native"] if native else []
    if not render_spot:
        flags.append("--no-spot")
    code, output, error = run([args.decoder, *flags, "--float", source,
                               work / "float.raw", metadata, frame_dir], args.timeout)
    if code != 0:
        raise ValueError(error_text(code, output, error))
    match = re.search(r"Probed JXL: .*?, (\d+)x(\d+),", output)
    if not match:
        raise ValueError("native float decoder did not report dimensions")
    return frame_dir, metadata, tuple(map(int, match.groups())), "xyb_encoded=true" in output


def inverse_srgb(value):
    magnitude = abs(value)
    linear = magnitude / 12.92 if magnitude <= 0.04045 else ((magnitude + 0.055) / 1.055) ** 2.4
    return math.copysign(linear, value)


def compare_float_npy(reference, frame_dir, dimensions, spec, linearize=False, unit_color_domain=False):
    shape, expected = read_npy(reference)
    frames, height, width, channels = shape
    extra_types = spec.get("extra_channel_type", [])
    color_channels = channels - len(extra_types)
    if (width, height) != dimensions or frames != len(spec["frames"]) or color_channels not in (1, 3):
        raise ValueError("reference dimensions, frames or color channels do not match manifest/decoder")
    if len(list(frame_dir.glob("frame-*.raw"))) != frames:
        raise ValueError("native float frame count mismatch")
    main_channels = color_channels + int("Alpha" in extra_types)
    results = []
    pixels = width * height
    for i in range(frames):
        main = read_float_array(frame_dir / f"frame-{i}.raw")
        if len(main) != pixels * main_channels:
            raise ValueError("native float main pixel size mismatch")
        planes = [main[c::main_channels] for c in range(color_channels)]
        planes.extend(read_float_array(frame_dir / f"extra-{i}-{c}.raw")
                      for c in range(len(extra_types)))
        if "Alpha" in extra_types and main[color_channels::main_channels] != planes[
                color_channels + extra_types.index("Alpha")]:
            raise ValueError("interleaved alpha differs from native alpha plane")
        metrics = []
        for c, plane in enumerate(planes):
            if len(plane) != pixels:
                raise ValueError("native float auxiliary plane size mismatch")
            start = i * pixels * channels + c
            target = expected[start:start + pixels * channels:channels]
            peak = absolute = squares = different = 0
            for a, b in zip(plane, target):
                if not (math.isfinite(a) and math.isfinite(b)):
                    raise ValueError("nonfinite native/reference sample")
                if unit_color_domain and c < color_channels and not (0 <= a <= 1 and 0 <= b <= 1):
                    raise ValueError("power-curve equivalence requires color samples in [0,1]")
                if linearize and c < color_channels:
                    a = inverse_srgb(a)
                delta = abs(a - b)
                peak = max(peak, delta)
                absolute += delta
                squares += delta * delta
                different += delta != 0
            metrics.append(dict(channel=c, peak=peak, rms=math.sqrt(squares / pixels),
                                mae=absolute / pixels, different_samples=different))
        results.append(metrics)
    return results, pixels


def compare_official(source, case, spec, work, args):
    """Check numeric limits; JPEG reconstruction is outside this runner's scope."""
    reference = verify_reference(case, spec, "reference_image.npy", args.corpus)
    profile = verify_reference(case, spec, "reference.icc", args.corpus)
    work.mkdir(exist_ok=True)
    frames, metadata, dimensions, xyb = native_float(source, work, args)
    actual_profile = metadata / "profile.icc"
    linearize = False
    unit_color_domain = False
    enum_original = {}
    space = "native float, unrendered spot, unclipped"
    if actual_profile.is_file():
        if actual_profile.read_bytes() == profile.read_bytes():
            profile_check = "exact_icc"
        elif xyb and "Black" not in spec.get("extra_channel_type", []):
            # Embedded-ICC XYB images can be exported directly in nonlinear sRGB
            # by the display float path. Verify that the official target is
            # linear sRGB before independently inverting its transfer function.
            generated = work / "linear.icc"
            color_space = ("Gra_D65_Rel_Lin" if profile.read_bytes()[16:20] == b"GRAY"
                           else "RGB_D65_SRG_Rel_Lin")
            code, output, error = run([args.djxl, source, work / "linear.npy",
                                       f"--color_space={color_space}", "--norender_spotcolors",
                                       f"--icc_out={generated}", "--quiet", "--num_threads=2"], args.timeout)
            if code != 0:
                raise ValueError(error_text(code, output, error))
            if icc_matrix_trc(generated) != icc_matrix_trc(profile):
                raise ValueError("reference is not matching linear sRGB")
            display = work / "display"
            display.mkdir()
            frames, _, dimensions, _ = native_float(source, display, args, native=False)
            profile_check = "linear_srgb_matching_matrix_trc"
            linearize = True
            space = "float sRGB to linear sRGB, sign-preserving inverse transfer, unclipped"
        else:
            raise ValueError("native ICC differs from reference; conversion not established")
    else:
        code, info, error = run([args.jxlinfo, "-v", source], args.timeout)
        if code != 0 or not supported_enum(info + error):
            raise ValueError("native enumerated profile equivalence not established")
        generated = work / "enum.icc"
        original = work / "enum-original.icc"
        code, output, error = run([args.djxl, source, work / "enum.npy", "--norender_spotcolors",
                                   f"--icc_out={generated}", f"--orig_icc_out={original}",
                                   "--quiet", "--num_threads=2"], args.timeout)
        if code != 0:
            raise ValueError(error_text(code, output, error))
        profile_check = "enumerated_matching_matrix_trc"
        if icc_matrix_trc(generated) != icc_matrix_trc(profile):
            if icc_matrix_trc(generated, True) != icc_matrix_trc(profile, True):
                raise ValueError("enumerated matrix/TRC differs from reference")
            profile_check = "enumerated_equivalent_power_trc_unit_domain"
            unit_color_domain = True
        if spec.get("original_icc") and original.is_file():
            expected_hash = spec["sha256sums"][spec["original_icc"]]
            actual_hash = hashlib.sha256(original.read_bytes()).hexdigest()
            enum_original = dict(oracle_generated_original_icc_sha256=actual_hash,
                                 oracle_generated_original_icc_expected_sha256=expected_hash,
                                 oracle_generated_original_icc_hash_match=actual_hash == expected_hash)
    metrics, pixels = compare_float_npy(reference, frames, dimensions, spec, linearize, unit_color_domain)
    passed = True
    for frame, limits in zip(metrics, spec["frames"]):
        for channel in frame:
            channel.update(peak_limit=limits["peak_error"], rms_limit=limits["rms_error"])
            channel["within_limits"] = (channel["peak"] <= channel["peak_limit"]
                                        and channel["rms"] <= channel["rms_limit"])
            passed &= channel["within_limits"]
    result = dict(reference_status="within_limits" if passed else "outside_limits",
                reference_profile=profile_check, reference_pixels_per_channel=pixels,
                reference_metrics=metrics, reference_space=space)
    result.update(enum_original)
    if "SpotColor" in spec.get("extra_channel_type", []) and profile_check == "exact_icc":
        # This is a separate rendered-native differential, not an official
        # reference check. It isolates spot compositing from display ICC conversion.
        rendered = work / "rendered"
        rendered.mkdir()
        rendered_frames, rendered_meta, rendered_dimensions, _ = native_float(
            source, rendered, args, render_spot=True)
        oracle = rendered / "oracle.npy"
        oracle_icc = rendered / "oracle.icc"
        code, output, error = run([args.djxl, source, oracle, f"--icc_out={oracle_icc}",
                                   "--quiet", "--num_threads=2"], args.timeout)
        if code != 0:
            result.update(rendered_native_error=error_text(code, output, error))
        elif (rendered_meta / "profile.icc").read_bytes() != oracle_icc.read_bytes():
            result.update(rendered_native_error="rendered native ICC mismatch")
        else:
            rendered_metrics, _ = compare_float_npy(oracle, rendered_frames, rendered_dimensions, spec)
            result.update(rendered_native_metrics=rendered_metrics,
                          rendered_native_space="native float with spot rendering, djxl differential")
    return result


def compare_mixed_alpha(source, spec, work, args, row, info):
    if not srgb_enum(info):
        row.update(pixel="not_comparable", pixel_error="mixed/associated alpha native profile not established")
        return row
    frames, _, dimensions, _ = native_float(source, work, args)
    oracle = work / "reference.npy"
    code, output, error = run([args.djxl, source, oracle, "--norender_spotcolors",
                               "--quiet", "--num_threads=2"], args.timeout)
    if code != 0:
        row.update(pixel="oracle_error", pixel_error=error_text(code, output, error))
        return row
    metrics, pixels = compare_float_npy(oracle, frames, dimensions, spec)
    channels = [channel for frame in metrics for channel in frame]
    maximum = max(c["peak"] for c in channels)
    row.update(pixel="exact" if maximum == 0 else "different", samples=pixels * len(channels),
               different_samples=sum(c["different_samples"] for c in channels), max_error=maximum,
               mae=sum(c["mae"] for c in channels) / len(channels),
               rms=math.sqrt(sum(c["rms"] ** 2 for c in channels) / len(channels)),
               oracle_space="native float, unrendered spot, associated alpha retained",
               oracle_frames=len(metrics), error_units="float_sample",
               float_comparison_metrics=metrics)
    return row


def compare_unreferenced_float(source, case, spec, work, args):
    """Differential only when the manifest supplies a profile but no array."""
    profile = verify_reference(case, spec, "reference.icc", args.corpus)
    work.mkdir()
    frames, metadata, dimensions, _ = native_float(source, work, args)
    oracle = work / "oracle.npy"
    oracle_icc = work / "oracle.icc"
    code, output, error = run([args.djxl, source, oracle, "--norender_spotcolors",
                               f"--icc_out={oracle_icc}", "--quiet", "--num_threads=2"], args.timeout)
    if code != 0:
        raise ValueError(error_text(code, output, error))
    actual_profile = metadata / "profile.icc"
    if actual_profile.is_file():
        equivalent = actual_profile.read_bytes() == oracle_icc.read_bytes() == profile.read_bytes()
    else:
        code, info, error = run([args.jxlinfo, "-v", source], args.timeout)
        equivalent = (code == 0 and supported_enum(info + error)
                      and icc_matrix_trc(oracle_icc) == icc_matrix_trc(profile))
    if not equivalent:
        raise ValueError("float differential profile equivalence not established")
    metrics, pixels = compare_float_npy(oracle, frames, dimensions, spec)
    return dict(float_oracle_metrics=metrics, float_oracle_pixels_per_channel=pixels,
                float_oracle_status="exact" if all(c["peak"] == 0 for f in metrics for c in f)
                else "different")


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
    row["embedded_icc"] = bool(re.search(r"\d+-byte ICC profile", info))
    row["associated_alpha"] = "alpha premultiplied: 1" in info
    extra_types = list(spec.get("extra_channel_type", []))
    if "Alpha" in extra_types:
        alpha_index = extra_types.index("Alpha")
        alpha_depth = spec["bits_per_sample"][alpha_index + 1]
        if row["associated_alpha"] or alpha_depth != nominal:
            row["alpha_bits"] = alpha_depth
            return compare_mixed_alpha(source, spec, work, args, row, info)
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
    parser.add_argument("--reference-arrays", action="store_true",
                        help="also compare external hash-verified reference NPY/ICC files to manifest limits")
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
              "scope": "metadata and visible pixel differential; optional native float reference limits include auxiliary planes, not full conformance",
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
                if row["decode"] == "ok":
                    work = Path(directory) / (row.get("reused_from") or case.name)
                    try:
                        row.update(compare_metadata(work / "metadata" / "manifest.tsv", spec))
                    except (OSError, ValueError, KeyError) as exc:
                        row.update(metadata_status="not_comparable", metadata_errors=[str(exc)])
                    try:
                        row.update(check_original_icc(source, spec, work, args, row["embedded_icc"]))
                    except (OSError, ValueError, KeyError) as exc:
                        row.update(original_icc_status="not_comparable", original_icc_error=str(exc))
                if args.reference_arrays and row["decode"] == "ok":
                    if "reference_image.npy" not in spec["sha256sums"]:
                        row.update(reference_status="not_specified", reference_error="manifest supplies no numeric reference hash")
                        try:
                            row.update(compare_unreferenced_float(source, case, spec, Path(directory) / (case.name + "-official"), args))
                        except (OSError, ValueError, KeyError, SyntaxError) as exc:
                            row.update(float_oracle_status="not_comparable", float_oracle_error=str(exc))
                    else:
                        try:
                            row.update(compare_official(source, case, spec, Path(directory) / (case.name + "-official"), args))
                        except (OSError, ValueError, KeyError, SyntaxError) as exc:
                            row.update(reference_status="not_comparable", reference_error=str(exc))
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                row.update(decode="harness_error", pixel="not_run", decode_error=str(exc))
            # Keep metadata for alias reuse, but release the large per-case rasters
            # before decoding another case. The report retains all measured errors.
            official_work = Path(directory) / (case.name + "-official")
            if official_work.is_dir():
                shutil.rmtree(official_work)
            case_work = Path(directory) / case.name
            if case_work.is_dir():
                for child in case_work.iterdir():
                    if child.name in ("metadata", "native-metadata"):
                        continue
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
            report["cases"].append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
    report["decode_counts"] = dict(Counter(row["decode"] for row in report["cases"]))
    report["pixel_counts"] = dict(Counter(row["pixel"] for row in report["cases"]))
    report["metadata_counts"] = dict(Counter(row.get("metadata_status", "not_run") for row in report["cases"]))
    report["original_icc_counts"] = dict(Counter(row.get("original_icc_status", "not_run") for row in report["cases"]))
    if args.reference_arrays:
        report["reference_counts"] = dict(Counter(row.get("reference_status", "not_run") for row in report["cases"]))
    print(json.dumps({k: v for k, v in report.items() if k.endswith("_counts")}, sort_keys=True))
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    # Smoke failures, timeouts, and comparison failures are distinct from numerical
    # differences, which are measured rather than assigned an invented tolerance.
    return int(any(row["decode"] not in ("ok", "scope_excluded_jbrd")
                   or row.get("frame_count_match") is False
                   or (row["decode"] == "ok" and row["pixel"] not in ("exact", "different"))
                   or (row["decode"] == "ok" and row.get("metadata_status") != "match")
                   or (row["decode"] == "ok" and row.get("original_icc_status") not in
                       ("match", "not_specified", "enumerated_no_embedded_profile"))
                   or (args.reference_arrays and row["decode"] == "ok"
                       and row.get("reference_status") != "within_limits"
                       and not (row.get("reference_status") == "not_specified"
                                and row.get("float_oracle_status") == "exact"))
                   for row in report["cases"]))


if __name__ == "__main__":
    sys.exit(main())
