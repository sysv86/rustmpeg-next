#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent AV2 and VVC reconstruction smoke matrix.

Build release examples first. Oracle binaries are external and never linked.
Each invocation saves commands, output and decoded samples in a fresh directory.
This is a differential test, not exhaustive standards conformance.
"""

import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Format:
    width: int
    height: int
    depth: int = 8
    chroma: str = "420"

    @property
    def frame_bytes(self):
        w, h = self.width, self.height
        chroma_samples = {
            "400": 0, "420": ((w + 1) // 2) * ((h + 1) // 2),
            "422": ((w + 1) // 2) * h, "444": w * h,
        }[self.chroma]
        return (w * h + 2 * chroma_samples) * (1 if self.depth == 8 else 2)


def y4m_format(stream):
    header = stream.readline(4096)
    fields = header.split()
    if not header.endswith(b"\n") or not fields or fields[0] != b"YUV4MPEG2":
        raise ValueError("invalid Y4M header")
    tags = {}
    for field in fields[1:]:
        if field[:1] in (b"W", b"H", b"C"):
            if field[:1] in tags:
                raise ValueError("duplicate Y4M geometry tag")
            tags[field[:1]] = field[1:]
    w, h = int(tags[b"W"]), int(tags[b"H"])
    color = tags[b"C"]
    match = re.fullmatch(rb"(420|422|444)(?:p(10|12)|jpeg|mpeg2|paldv)?", color)
    if match:
        chroma, depth = match[1].decode(), int(match[2] or b"8")
    elif color in (b"mono", b"mono10", b"mono12"):
        chroma, depth = "400", int(color[4:] or b"8")
    else:
        raise ValueError(f"unsupported Y4M chroma format {color!r}")
    fmt = Format(w, h, depth, chroma)
    if w <= 0 or h <= 0 or fmt.frame_bytes > 256 * 1024 * 1024:
        raise ValueError("invalid or excessive Y4M frame size")
    return fmt


def y4m_frames(stream, fmt):
    while marker := stream.readline(4096):
        if not marker.endswith(b"\n") or marker.split()[:1] != [b"FRAME"]:
            raise ValueError("invalid Y4M frame marker")
        payload = stream.read(fmt.frame_bytes)
        if len(payload) != fmt.frame_bytes:
            raise ValueError("truncated Y4M payload")
        yield payload


def compare_y4m(a, b, expected=None, frames=None):
    with a.open("rb") as left, b.open("rb") as right:
        fmt = y4m_format(left)
        other = y4m_format(right)
        if fmt != other or (expected is not None and fmt != expected):
            raise ValueError(f"geometry differs: {fmt}, {other}, expected {expected}")
        count = 0
        for count, pair in enumerate(itertools.zip_longest(
                y4m_frames(left, fmt), y4m_frames(right, fmt)), 1):
            x, y = pair
            if x is None or y is None:
                raise ValueError(f"frame count differs at frame {count}")
            if x != y:
                first = next(i for i, (v, z) in enumerate(zip(x, y)) if v != z)
                raise ValueError(f"frame {count}: first different byte {first}; "
                                 f"{sum(v != z for v, z in zip(x, y))} differing bytes")
        if not count or (frames is not None and frames != count):
            raise ValueError(f"decoded {count} frames; expected {frames or 'at least one'}")
    return count


def compare_raw(a, b, expected_bytes=None):
    size = a.stat().st_size
    if not size or b.stat().st_size != size or (expected_bytes is not None and size != expected_bytes):
        raise ValueError(f"length mismatch: {size}, {b.stat().st_size}; expected {expected_bytes}")
    with a.open("rb") as left, b.open("rb") as right:
        offset = 0
        while data := left.read(1024 * 1024):
            other = right.read(len(data))
            if data != other:
                first = next(i for i, (x, y) in enumerate(zip(data, other)) if x != y)
                raise ValueError(f"first different byte {offset + first}")
            offset += len(data)


def run(directory, stage, command, timeout, env=None):
    args = [str(x) for x in command]
    with (directory / f"{stage}.log").open("wb") as log:
        if env:
            log.write((repr(env) + "\n").encode())
        log.write((shlex.join(args) + "\n").encode())
        log.flush()
        try:
            result = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, **(env or {})}, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"{stage}: timeout after {timeout}s") from exc
        if result.returncode:
            raise ValueError(f"{stage}: exit {result.returncode}; see {stage}.log")


def av2_cases(experimental):
    # name, format, frame count, QP, tool configuration (CLI order)
    cases = [
        ("lossless", Format(64, 64), 3, 0, ()),
        ("lossless-edge-56x40", Format(56, 40), 1, 0, ()),
        ("lossless-edge-72x56", Format(72, 56), 1, 0, ()),
        ("edge", Format(100, 68), 3, 20, ()),
        ("10bit", Format(96, 64, 10), 3, 100, ()),
        ("deblock-10bit", Format(256, 192, 10), 3, 100, (0, 0, 1, 0, 0, 0, 0, 0, 0, 0)),
        ("422", Format(96, 64, 8, "422"), 3, 100, ()),
        ("444", Format(64, 64, 10, "444"), 3, 100, ()),
        ("odd-420", Format(65, 65), 1, 100, ()),
        ("odd-422", Format(65, 65, 8, "422"), 1, 100, ()),
        ("odd-444", Format(65, 65, 8, "444"), 1, 100, ()),
        ("restoration-chroma", Format(128, 96), 3, 100, (0, 0, 0, 0, 0, 0, "chroma", 0, 0, 0)),
        ("filters-inter", Format(128, 96), 3, 100, (0, 0, 1, 1, 1, 1, "switch", 1, 1, 1)),
        ("tiles", Format(128, 128), 3, 100, (1, 1, 1, 0, 0, 0, 0, 1, 1, 0)),
        ("warp-multisb", Format(256, 192), 3, 40, (0, 0, 0, 0, 0, 0, 0, 1, 0, 0)),
    ]
    if experimental:
        cases.append(("draft-12bit", Format(64, 64, 12), 3, 140, ()))
    return cases


def write_zoom_source(path, fmt, count):
    # Exercise warp-bank seeding across multiple superblock rows and columns.
    w, h = fmt.width, fmt.height
    with path.open("wb") as stream:
        stream.write(f"YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C420jpeg\n".encode())
        for t in range(count):
            scale = 1.0 + 0.06 * t
            xs = [int(max(0, min(w - 1, (x - w / 2) / scale + w / 2))) for x in range(w)]
            ys = [int(max(0, min(h - 1, (y - h / 2) / scale + h / 2))) for y in range(h)]
            stream.write(b"FRAME\n")
            stream.write(bytes((5 * x + 3 * y) % 180 + 40 for y in ys for x in xs))
            stream.write(bytes([128]) * (fmt.frame_bytes - w * h))


def vvc_cases():
    # name, format, frame count, QP, CTU size, B-frame count (None = strict intra)
    return [
        ("lossless", Format(200, 120), 3, 4, 32, None),
        ("intra", Format(200, 120), 3, 50, 32, None),
        ("10bit", Format(64, 64, 10), 3, 26, 64, None),
        ("12bit", Format(64, 64, 12), 3, 26, 64, None),
        ("400", Format(64, 64, 8, "400"), 3, 26, 32, None),
        ("422", Format(64, 64, 10, "422"), 3, 26, 32, None),
        ("444", Format(64, 64, 10, "444"), 3, 26, 32, None),
        ("ctu128", Format(128, 128), 3, 26, 128, None),
        ("inter-p", Format(64, 64), 5, 26, 32, 0),
        ("inter-b", Format(64, 64), 5, 26, 32, 1),
    ]


def check_av2(args, directory, case=None, source=None):
    output = directory / "ours.y4m"
    passes, failures = [], []
    if case:
        _, fmt, count, qp, tools = case
        tc, tr, deblock, cdef, ccso, gdf, rst, newmv, switch, compound = tools or (0,) * 10
        source = directory / "ours.ivf"
        recon = directory / "recon.y4m"
        command = [args.examples / "av2_encode", source, count, fmt.width, fmt.height,
                   qp, tc, tr, deblock, fmt.chroma, cdef, ccso, gdf, rst,
                   newmv, switch, compound, fmt.depth, 0, 0, recon]
        if case[0] == "warp-multisb":
            zoom = directory / "zoom.y4m"
            write_zoom_source(zoom, fmt, count)
            command.extend((0, 1, 0, zoom))  # VBR off, warp on, OBMC off, input
        run(directory, "encode", command, args.timeout)
        if case[0] == "warp-multisb":
            log = (directory / "encode.log").read_text(encoding="utf-8")
            if not any(int(n) > 0 for n in re.findall(r"warped (\d+) \(", log)):
                raise ValueError("warp regression did not select a warped block")
    else:
        fmt = count = recon = None
    decode_attempted = False
    decode_ok = False
    if fmt is not None:
        decode_attempted = True
        try:
            run(directory, "decode", [args.examples / "av2_decode", source, output, fmt.depth], args.timeout)
            decode_ok = True
            compare_y4m(output, recon, fmt, count)
        except (OSError, ValueError, KeyError) as exc:
            failures.append(f"local decode/reconstruction: {exc}")

    dav = directory / "dav2d.y4m"
    avm = directory / "avmdec.y4m"
    commands = [("dav2d", dav, [args.dav2d, "-i", source, "-o", dav,
                                "--threads", 1, "--framedelay", 1, "--strict", 1, "-q"])]
    if args.avmdec and (fmt is None or fmt.depth <= 10):
        commands.append(("avmdec", avm, [args.avmdec, "--threads=1", "-o", avm, source]))
    for name, oracle, command in commands:
        try:
            run(directory, name, command, args.timeout)
        except (OSError, ValueError) as exc:
            failures.append(f"{name} oracle execution failed: {exc}")
            continue
        try:
            with oracle.open("rb") as stream:
                oracle_format = y4m_format(stream)
            if oracle_format.depth > 10 and not args.experimental_av2_12bit:
                raise ValueError("12-bit is outside AV2 v1.0.0 (Table 6.3)")
            if fmt is None:
                fmt = oracle_format
        except (OSError, ValueError, KeyError) as exc:
            failures.append(f"{name} comparison failed: {exc}")
            continue
        if not decode_attempted:
            decode_attempted = True
            try:
                run(directory, "decode", [args.examples / "av2_decode", source, output,
                                          fmt.depth], args.timeout)
                decode_ok = True
            except (OSError, ValueError) as exc:
                failures.append(f"local decode: {exc}")
        for label, candidate in (("decoder", output if decode_ok else None),
                                 ("encoder", recon)):
            if candidate is None:
                continue
            try:
                compare_y4m(candidate, oracle, fmt, count)
                passes.append(f"{name} {label} exact")
            except (OSError, ValueError, KeyError) as exc:
                failures.append(f"{name} {label}: {exc}")
    if failures:
        raise ValueError("; ".join(passes + failures))
    if fmt.depth > 10:
        passes.append("experimental draft syntax, outside AV2 v1.0.0")
    return "; ".join(passes)


def check_av2_grain(args, directory, case=None, source=None):
    """Require exact clean and grained output, and actual grain synthesis."""
    outputs = []
    fmt = count = None
    for flag in (0, 1):
        ours = directory / f"ours-{flag}.y4m"
        dav = directory / f"dav2d-{flag}.y4m"
        avm = directory / f"avmdec-{flag}.y4m"
        run(directory, f"dav2d-{flag}", [
            args.dav2d, "-i", source, "-o", dav, "--threads", 1,
            "--framedelay", 1, "--strict", 1, "--filmgrain", flag, "-q",
        ], args.timeout)
        run(directory, f"avmdec-{flag}", [
            args.avmdec, "--threads=1", *(["--skip-film-grain"] if not flag else []),
            "-o", avm, source,
        ], args.timeout)
        if fmt is None:
            with dav.open("rb") as stream:
                fmt = y4m_format(stream)
            if fmt.depth not in (8, 10):
                raise ValueError("film-grain fixture must use AV2 v1.0.0 bit depth")
        count = compare_y4m(dav, avm, fmt, count)
        run(directory, f"decode-{flag}", [
            args.examples / "av2_decode", source, ours, fmt.depth, flag,
        ], args.timeout)
        compare_y4m(ours, dav, fmt, count)
        outputs.append(ours)

    # Compare actual samples, excluding Y4M headers and frame tags.
    changed = 0
    with outputs[0].open("rb") as clean, outputs[1].open("rb") as grained:
        y4m_format(clean)
        y4m_format(grained)
        for a, b in zip(y4m_frames(clean, fmt), y4m_frames(grained, fmt), strict=True):
            changed += a != b
    if not changed:
        raise ValueError("film-grain regression did not change any decoded samples")
    return f"{count} pictures exact in both grain modes against both oracles; {changed} changed"


def numbered_pictures(directory, pattern, first):
    """Reject gaps, duplicate indices, and unexpected files."""
    pictures = {}
    for path in directory.iterdir():
        match = re.fullmatch(pattern, path.name)
        if match is None or not path.is_file():
            raise ValueError(f"unexpected picture file {path.name}")
        index = int(match[1])
        if index in pictures:
            raise ValueError(f"duplicate picture index {index}")
        pictures[index] = (path, match.groups()[1:])
    if not pictures or sorted(pictures) != list(range(first, first + len(pictures))):
        raise ValueError(f"missing or non-contiguous pictures in {directory.name}")
    return [pictures[i] for i in sorted(pictures)]


def single_y4m_picture(path):
    with path.open("rb") as stream:
        fmt = y4m_format(stream)
        frames = y4m_frames(stream, fmt)
        payload = next(frames, None)
        if payload is None or next(frames, None) is not None:
            raise ValueError(f"{path.name}: expected exactly one picture")
    return fmt, payload


def check_av2_resized(args, directory, case=None, source=None, *, grain=0):
    """Compare variable-size 8/10-bit I420 pictures against two independent oracles."""
    ours, dav, avm = (directory / name for name in ("ours", "dav2d", "avmdec"))
    dav.mkdir()
    avm.mkdir()
    commands = [
        ("dav2d", [args.dav2d, "-i", source, "-o", dav / "%n-%w-%h.y4m",
                   "--threads", 1, "--framedelay", 1, "--strict", 1,
                   "--filmgrain", grain, "-q"]),
        ("avmdec", [args.avmdec, "--threads=1", "--i420",
                    *(["--skip-film-grain"] if not grain else []),
                    "-o", avm / "%9-%w-%h.yuv", source]),
    ]
    failures, passes, completed = [], [], set()
    for name, command in commands:
        try:
            run(directory, name, command, args.timeout)
            completed.add(name)
        except (OSError, ValueError) as exc:
            failures.append(str(exc))

    try:
        reference = numbered_pictures(dav, r"(\d+)-(\d+)-(\d+)\.y4m", 0)
        depth = single_y4m_picture(reference[0][0])[0].depth
        if depth not in (8, 10):
            raise ValueError(f"unsupported resized fixture depth {depth}")
        run(directory, "decode", [args.examples / "av2_decode", source, ours,
                                  depth, grain, "--frames-dir"], args.timeout)
        completed.add("decode")
    except (OSError, ValueError) as exc:
        failures.append(str(exc))

    pictures = {}
    for name, folder, pattern, first in (
            ("dav2d", dav, r"(\d+)-(\d+)-(\d+)\.y4m", 0),
            ("avmdec", avm, r"(\d+)-(\d+)-(\d+)\.yuv", 1),
            ("decode", ours, r"(\d{8,})\.y4m", 0)):
        try:
            pictures[name] = numbered_pictures(folder, pattern, first)
        except (OSError, ValueError) as exc:
            failures.append(f"{name}: {exc}")

    # Always compare the external oracles, even when local decoding fails.
    # A matching prefix from a failed decoder is evidence, not a passing case.
    if "dav2d" in pictures:
        reference = pictures["dav2d"]
        geometry = []
        for path, dimensions in reference:
            fmt, _ = single_y4m_picture(path)
            if (fmt.depth not in (8, 10) or fmt.chroma != "420"
                    or (fmt.width, fmt.height) != tuple(map(int, dimensions))):
                raise ValueError(f"{path.name}: expected named 8/10-bit I420 geometry")
            geometry.append((fmt.width, fmt.height))
        if len(set(geometry)) < 2:
            failures.append("resized fixture did not change picture dimensions")
        for name in ("avmdec", "decode"):
            if name not in pictures:
                continue
            candidate = pictures[name]
            matched = 0
            try:
                for i, ((ref_path, _), (path, dimensions)) in enumerate(
                        zip(reference, candidate)):
                    fmt, expected = single_y4m_picture(ref_path)
                    if name == "avmdec":
                        if (fmt.width, fmt.height) != tuple(map(int, dimensions)):
                            raise ValueError(f"picture {i + 1}: geometry differs")
                        if path.stat().st_size != fmt.frame_bytes:
                            raise ValueError(f"picture {i + 1}: raw payload length differs")
                        actual = path.read_bytes()
                    else:
                        actual_fmt, actual = single_y4m_picture(path)
                        if actual_fmt != fmt:
                            raise ValueError(f"picture {i + 1}: geometry differs")
                    if actual != expected:
                        first = next(j for j, (x, y) in enumerate(zip(actual, expected))
                                     if x != y)
                        raise ValueError(f"picture {i + 1}: first different byte {first}; "
                                         f"{sum(x != y for x, y in zip(actual, expected))} differing bytes")
                    matched += 1
                if len(candidate) != len(reference):
                    raise ValueError(f"picture count {len(candidate)} != {len(reference)}")
                if name in completed and "dav2d" in completed:
                    passes.append(f"dav2d/{name}: {matched} pictures exact")
                else:
                    failures.append(f"dav2d/{name}: {matched} matching pictures, incomplete execution")
            except (OSError, ValueError, KeyError) as exc:
                failures.append(f"dav2d/{name}: {matched} matching prefix pictures; {exc}")
    if failures:
        raise ValueError("; ".join(passes + failures))
    return "; ".join(passes)


def check_av2_resized_grain(args, directory, case=None, source=None):
    """Require exact variable-size output in both grain modes."""
    outputs = []
    for flag in (0, 1):
        mode_dir = directory / f"grain-{flag}"
        mode_dir.mkdir()
        check_av2_resized(args, mode_dir, source=source, grain=flag)
        outputs.append(numbered_pictures(mode_dir / "ours", r"(\d{8,})\.y4m", 0))
    if len(outputs[0]) != len(outputs[1]):
        raise ValueError("grain changes picture count")
    changed = 0
    for (clean, _), (grained, _) in zip(*outputs, strict=True):
        fmt, before = single_y4m_picture(clean)
        other_fmt, after = single_y4m_picture(grained)
        if fmt != other_fmt:
            raise ValueError("grain changes picture geometry")
        changed += before != after
    if not changed:
        raise ValueError("film-grain regression did not change any decoded samples")
    return (f"{len(outputs[0])} pictures exact in both grain modes against both oracles; "
            f"{changed} changed")


def check_vvc(args, directory, case=None, source=None):
    output = directory / "ours.yuv"
    oracle = directory / "vtm.yuv"
    expected_bytes = recon = None
    compare_vvdec = True
    if isinstance(case, dict):
        fmt = Format(case["width"], case["height"], case["bit_depth"], case["chroma"])
        count = case["frames"]
        expected_bytes = fmt.frame_bytes * count
        if hashlib.sha256(source.read_bytes()).hexdigest() != case["sha256"]:
            raise ValueError("external fixture SHA-256 differs from manifest")
    elif case:
        _, fmt, count, qp, ctu, bframes = case
        prefix = directory / "encoded"
        source = prefix.with_suffix(".vvc")
        recon = prefix.with_suffix(".recon.yuv")
        expected_bytes = fmt.frame_bytes * count
        compare_vvdec = fmt.depth <= 10
        common = ["--bit-depth", fmt.depth, "--chroma-format", fmt.chroma, "--ctu-size", ctu]
        if bframes is None:
            command = [args.examples / "vvc_dump", fmt.width, fmt.height, qp, count, prefix, *common]
            env = None
        else:
            command = [args.examples / "vvc_multitool_dump", fmt.width, fmt.height, qp, count,
                       count, prefix, *common, "--b-frames", bframes]
            env = {"VVC_MT_TOOLS": "all", "VVC_MT_INTRA_ONLY": "0", "VVC_MT_STATIC": "0"}
        run(directory, "encode", command, args.timeout, env)
    failures = []
    passes = []
    outputs = [("vtm", oracle, [args.vtm, "-b", source, "-o", oracle,
                                 "--SEIDecodedPictureHash=1"])]
    if compare_vvdec:
        vvdec = directory / "vvdec.yuv"
        outputs.append(("vvdec", vvdec, [args.vvdec, "-b", source, "-o", vvdec, "-t", 1]))
    outputs.append(("decode", output, [args.examples / "vvc_stateful_decode", source, output]))
    valid = {}
    for name, path, command in outputs:
        try:
            run(directory, name, command, args.timeout)
            size = path.stat().st_size
            if not size or (expected_bytes is not None and size != expected_bytes):
                raise ValueError(f"decoded {size} bytes; expected {expected_bytes or 'nonempty output'}")
            valid[name] = path
        except (OSError, ValueError) as exc:
            failures.append(f"{name}: {exc}")
    pairs = [("vtm", "vvdec"), ("vtm", "decode"), ("vvdec", "decode")]
    if recon is not None:
        valid["encoder"] = recon
        pairs.extend((("vtm", "encoder"), ("vvdec", "encoder")))
    for first, second in pairs:
        if first in valid and second in valid:
            try:
                compare_raw(valid[first], valid[second], expected_bytes)
                passes.append(f"{first}/{second} exact")
            except (OSError, ValueError) as exc:
                failures.append(f"{first}/{second}: {exc}")
    if failures:
        raise ValueError("; ".join(passes + failures))
    return "VTM + VVdeC exact" if compare_vvdec else "VTM exact; VVdeC 12-bit outside scope"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=("av2", "vvc", "both"), default="both")
    parser.add_argument("--examples", type=Path, default=ROOT / "target/release/examples")
    parser.add_argument("--dav2d", default="dav2d")
    parser.add_argument("--avmdec", help="optional independent AVM v1.0.0 decoder (8/10-bit)")
    parser.add_argument("--experimental-av2-12bit", action="store_true",
                        help="also exercise draft 12-bit syntax outside AV2 v1.0.0")
    parser.add_argument("--vtm", default="DecoderApp")
    parser.add_argument("--vvdec", default="vvdecapp")
    parser.add_argument("--av2-input", type=Path, action="append", default=[], help="independent IVF stream")
    parser.add_argument("--av2-resized-input", type=Path, action="append", default=[],
                        help="independent variable-size 8/10-bit I420 IVF stream; requires AVM")
    parser.add_argument("--av2-grain-input", type=Path, action="append", default=[],
                        help="independent IVF with active film grain; requires AVM")
    parser.add_argument("--av2-resized-grain-input", type=Path, action="append", default=[],
                        help="variable-size IVF with active film grain; requires AVM")
    parser.add_argument("--vvc-input", type=Path, action="append", default=[], help="independent 8/10-bit Annex-B stream")
    parser.add_argument("--vvc-manifest", type=Path, action="append", default=[],
                        help="manifest from generate-vvc-oracle-fixtures.py")
    parser.add_argument("--work-dir", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--case", action="append", help="run only named cases, e.g. vvc-inter-b")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    if args.av2_resized_input and not args.avmdec:
        parser.error("--av2-resized-input requires --avmdec")
    if args.av2_grain_input and not args.avmdec:
        parser.error("--av2-grain-input requires --avmdec")
    if args.av2_resized_grain_input and not args.avmdec:
        parser.error("--av2-resized-grain-input requires --avmdec")
    args.examples = args.examples.resolve()
    tasks = []
    if args.codec in ("av2", "both"):
        tasks.extend((f"av2-{case[0]}", check_av2, case, None)
                     for case in av2_cases(args.experimental_av2_12bit))
        tasks.extend((f"av2-external-{i}", check_av2, None, path.resolve())
                     for i, path in enumerate(args.av2_input, 1))
        tasks.extend((f"av2-resized-{i}", check_av2_resized, None, path.resolve())
                     for i, path in enumerate(args.av2_resized_input, 1))
        tasks.extend((f"av2-grain-{i}", check_av2_grain, None, path.resolve())
                     for i, path in enumerate(args.av2_grain_input, 1))
        tasks.extend((f"av2-resized-grain-{i}", check_av2_resized_grain, None, path.resolve())
                     for i, path in enumerate(args.av2_resized_grain_input, 1))
    if args.codec in ("vvc", "both"):
        tasks.extend((f"vvc-{case[0]}", check_vvc, case, None) for case in vvc_cases())
        tasks.extend((f"vvc-external-{i}", check_vvc, None, path.resolve())
                     for i, path in enumerate(args.vvc_input, 1))
        for manifest_path in args.vvc_manifest:
            try:
                entries = json.loads(manifest_path.read_text(encoding="utf-8"))
                if not isinstance(entries, list) or not entries:
                    raise ValueError("expected a nonempty manifest array")
                for entry in entries:
                    name, stream = entry["case"], entry["stream"]
                    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or Path(stream).name != stream:
                        raise ValueError("invalid case or stream name")
                    fmt = Format(entry["width"], entry["height"], entry["bit_depth"], entry["chroma"])
                    if (fmt.depth not in (8, 10) or fmt.width <= 0 or fmt.height <= 0
                            or not 0 < fmt.frame_bytes <= 256 * 1024 * 1024
                            or not isinstance(entry["frames"], int) or entry["frames"] <= 0
                            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
                        raise ValueError("invalid fixture geometry or digest")
                    tasks.append((f"vvc-fixture-{name}", check_vvc, entry,
                                  (manifest_path.parent / stream).resolve()))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                parser.error(f"{manifest_path}: {exc}")
    if len({task[0] for task in tasks}) != len(tasks):
        parser.error("duplicate case names")
    if args.case:
        unknown = set(args.case) - {task[0] for task in tasks}
        if unknown:
            parser.error(f"unknown case(s): {', '.join(sorted(unknown))}")
        tasks = [task for task in tasks if task[0] in args.case]
    for name, _, _, _ in tasks:
        required = [args.dav2d] if name.startswith("av2-") else [args.vtm, args.vvdec]
        if name.startswith("av2-") and args.avmdec:
            required.append(args.avmdec)
        for binary in required:
            if not shutil.which(binary):
                parser.error(f"missing external oracle: {binary}")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="video-conformance-", dir=args.work_dir.resolve()))
    print(f"Evidence directory: {work}", flush=True)
    results = []
    for name, check, case, source in tasks:
        directory = work / name
        directory.mkdir()
        try:
            detail = check(args, directory, case, source)
            status = "EXPERIMENTAL_PASS" if "experimental draft syntax" in detail else "PASS"
        except (OSError, ValueError, KeyError) as exc:
            detail = str(exc)
            status = "FAIL"
        results.append({"case": name, "status": status, "detail": detail})
        print(f"{status} {name}: {detail}", flush=True)
    (work / "report.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    failures = sum(result["status"] == "FAIL" for result in results)
    experimental = sum(result["status"] == "EXPERIMENTAL_PASS" for result in results)
    print(f"{len(results) - failures - experimental} passed, {failures} failed, "
          f"{experimental} experimental passes")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
