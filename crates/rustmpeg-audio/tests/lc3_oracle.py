#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generated LC3 interoperability sweep using external elc3/dlc3 executables.

Build the lc3_encode and lc3_decode release examples before running. This is
not the Bluetooth qualification test: it checks independent decoding and
bitstream interoperability, not SQAM/PEAQ encoder ODG. All files are temporary.
"""

import argparse
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import wave


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True, capture_output=True)


def samples(data, depth):
    width = depth // 8
    if len(data) % width:
        raise ValueError("incomplete PCM sample")
    return [int.from_bytes(data[i:i + width], "little", signed=True)
            for i in range(0, len(data), width)]


def pcm(rate, ns, channels, depth, signal):
    rng = random.Random(108)
    scale = 1 << (depth - 16)
    result = bytearray()
    for i in range(ns * 12):
        for channel in range(channels):
            phase = (i + channel * 11) * math.tau / rate
            if signal == "tone":
                value = 9000 * math.sin(433 * phase) + 4500 * math.sin(1109 * phase)
            elif signal == "noise":
                value = rng.uniform(-15000, 15000)
            elif signal == "transient":
                value = (25000 * math.exp(-(i % ns) / max(1, ns * .05))
                         * math.sin(1200 * phase) if i // ns % 3 == 1 else 0)
            else:
                value = 0
            result.extend(round(value * scale).to_bytes(depth // 8, "little", signed=True))
    return bytes(result)


def payload_sizes(data):
    if len(data) < 18 or struct.unpack_from("<H", data)[0] != 0xcc1c:
        raise ValueError("invalid LC3 binary header")
    pos = struct.unpack_from("<H", data, 2)[0]
    while pos < len(data):
        size = struct.unpack_from("<H", data, pos)[0]
        pos += 2 + size
        if pos > len(data):
            raise ValueError("truncated LC3 binary frame")
        yield size


def with_rate(data, rate):
    output = bytearray(data)
    struct.pack_into("<H", output, 4, rate // 100)
    return output


def read_wave(path, depth, rate, channels):
    with wave.open(str(path), "rb") as reader:
        if (reader.getsampwidth(), reader.getframerate(), reader.getnchannels()) != (
                depth // 8, rate, channels):
            raise ValueError("unexpected reference PCM format")
        return samples(reader.readframes(reader.getnframes()), depth)


def compare(actual, expected, depth):
    if not expected or len(actual) != len(expected):
        raise ValueError("PCM length mismatch")
    scale = 1 << (depth - 1)
    differences = [abs(a - b) / scale for a, b in zip(actual, expected)]
    peak = max(differences)
    rms = math.sqrt(sum(x * x for x in differences) / len(differences))
    # Bluetooth LC3.TS.p5 §§3.2.3, 3.2.5, applied here to liblc3 comparisons.
    if peak > .00148 or rms >= 1 / (8192 * math.sqrt(12)):
        raise ValueError(f"peak={peak:.9g}, rms={rms:.9g}")
    return peak, rms


def check(root, examples, rate, us, size, channels, depth, signal):
    # LC3 §3.2.2 specifies identical 44.1/48 kHz codec parameters. The liblc3
    # CLI rejects 44.1 kHz, so compare the exact same samples at its 48 kHz
    # codec clock and relabel only the non-standard container sampling rate.
    codec_rate = 48000 if rate == 44100 else rate
    ns = codec_rate * us // 1000000
    delay = codec_rate * (4000 if us == 7500 else 2500) // 1000000 * channels
    source = pcm(rate, ns, channels, depth, signal)
    raw = root / "input.pcm"
    wav = root / "input.wav"
    raw.write_bytes(source)
    with wave.open(str(wav), "wb") as writer:
        writer.setparams((channels, depth // 8, codec_rate, 0, "NONE", ""))
        writer.writeframes(source)
    reference = root / "reference.lc3"
    tested = root / "tested.lc3"
    reference_pcm = root / "reference.wav"
    tested_pcm = root / "tested.pcm"
    bitrate = math.ceil(size * 8 * channels * 1000000 / us)
    run("elc3", "-b", bitrate, "-m", us / 1000, wav, reference)
    ref_bytes = reference.read_bytes()
    sizes = list(payload_sizes(ref_bytes))
    if not sizes or any(n != size * channels for n in sizes):
        raise ValueError(f"reference produced incorrect frame sizes: {sizes}")
    run("dlc3", "-b", depth, reference, reference_pcm)
    tested.write_bytes(with_rate(ref_bytes, rate))
    run(examples / "lc3_decode", tested, tested_pcm, depth)
    want = read_wave(reference_pcm, depth, codec_rate, channels)
    got = samples(tested_pcm.read_bytes(), depth)
    if len(want) != ns * 12 * channels:
        raise ValueError("reference decoder signal length mismatch")
    inbound = compare(got[delay:delay + len(want)], want, depth)

    run(examples / "lc3_encode", raw, tested, rate, us, channels, size, depth)
    data = tested.read_bytes()
    if struct.unpack_from("<H", data, 4)[0] != rate // 100:
        raise ValueError("wrong encoded sample rate")
    if list(payload_sizes(data)) != [size * channels] * 12:
        raise ValueError("wrong encoded frame sizes")
    reference.write_bytes(with_rate(data, codec_rate))
    run("dlc3", "-b", depth, reference, reference_pcm)
    run(examples / "lc3_decode", tested, tested_pcm, depth)
    want = read_wave(reference_pcm, depth, codec_rate, channels)
    got = samples(tested_pcm.read_bytes(), depth)
    if len(got) != ns * 12 * channels:
        raise ValueError("Rust decoder signal length mismatch")
    # The raw Rust encoder example does not append a flush frame. Compare the
    # full overlapping, delay-aligned signal and exclude the absent tail.
    outbound = compare(got[delay:], want[:len(got) - delay], depth)
    return inbound, outbound


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path(__file__).resolve().parents[3]
                        / "target/release/examples")
    args = parser.parse_args()
    count = 0
    failures = 0
    worst = [0., 0., 0., 0.]
    with tempfile.TemporaryDirectory(prefix="rustmpeg-lc3-oracle-") as temp:
        for rate in (8000, 16000, 24000, 32000, 44100, 48000):
            for us in (7500, 10000):
                for size in (20, 26, 30, 40, 60, 80, 120, 160, 320, 400):
                    for channels in (1, 2):
                        for depth in (16, 24):
                            for signal in ("tone", "noise", "transient", "silence"):
                                case = (rate, us, size, channels, depth, signal)
                                try:
                                    inbound, outbound = check(Path(temp), args.examples.resolve(), *case)
                                    worst = [max(a, b) for a, b in zip(worst, (*inbound, *outbound))]
                                    count += 1
                                except (ValueError, OSError, subprocess.CalledProcessError) as error:
                                    failures += 1
                                    print("FAIL", case, error, flush=True)
    print(f"PASS {count}; FAIL {failures}; worst inbound peak/RMS {worst[:2]}; "
          f"worst outbound peak/RMS {worst[2:]}")
    print("No Bluetooth SIG certification or encoder ODG claim is made.")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
