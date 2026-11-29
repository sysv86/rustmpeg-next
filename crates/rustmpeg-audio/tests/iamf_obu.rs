// SPDX-License-Identifier: Apache-2.0
//! IAMF v2.0 OBU syntax checks and an opt-in external FFmpeg oracle.

use rustmpeg_audio::iamf::obu::{
    AudioFrame, MAX_OBU_BYTES, Obu, ObuError, ObuType, Trim, TypeFlag, read_leb128,
};

fn leb(mut value: u32) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let low = (value & 127) as u8;
        value >>= 7;
        out.push(low | if value == 0 { 0 } else { 128 });
        if value == 0 {
            return out;
        }
    }
}

fn obu(header: u8, body: &[u8]) -> Vec<u8> {
    let mut data = vec![header];
    data.extend(leb(body.len() as u32));
    data.extend_from_slice(body);
    data
}

fn descriptor(id: u32, samples: u32, depth: u8, little: bool, rate: u32) -> Vec<u8> {
    let mut body = leb(id);
    body.extend_from_slice(b"ipcm");
    body.extend(leb(samples));
    body.extend([0, 0, u8::from(little), depth]);
    body.extend(rate.to_be_bytes());
    obu(0, &body)
}

#[test]
fn leb128_accepts_nonminimal_encodings_and_enforces_both_limits() {
    for value in [
        0,
        1,
        127,
        128,
        16383,
        16384,
        0x0fff_ffff,
        0x1000_0000,
        u32::MAX,
    ] {
        let minimal = leb(value);
        for length in minimal.len()..=8 {
            let mut padded = minimal.clone();
            while padded.len() < length {
                *padded.last_mut().unwrap() |= 128;
                padded.push(0);
            }
            padded.push(0x55);
            assert_eq!(read_leb128(&padded).unwrap(), (value, &[0x55][..]));
        }
    }
    for n in 0..8 {
        assert!(matches!(
            read_leb128(&[0x80; 8][..n]),
            Err(ObuError::Truncated(_))
        ));
    }
    for invalid in [
        &[0xff, 0xff, 0xff, 0xff, 0x10][..],
        &[0x80, 0x80, 0x80, 0x80, 0x80, 1],
        &[0x80; 8],
        &[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0],
    ] {
        assert!(matches!(read_leb128(invalid), Err(ObuError::Malformed(_))));
    }
}

#[test]
fn header_flags_follow_all_32_obu_types() {
    for ty in 0u8..32 {
        let base = ty << 3;
        let clean = obu(base, &[]);
        let parsed = Obu::parse(&clean).unwrap().0;
        assert_eq!(
            parsed.type_flag(),
            match ty {
                2 => TypeFlag::OptionalFields(false),
                4 => TypeFlag::NotKeyFrame(false),
                5..=23 => TypeFlag::Trimming(None),
                _ => TypeFlag::Reserved,
            }
        );
        let flagged = obu(base | 2, &[1, 2]);
        match ty {
            2 => assert_eq!(
                Obu::parse(&flagged).unwrap().0.type_flag(),
                TypeFlag::OptionalFields(true)
            ),
            4 => assert_eq!(
                Obu::parse(&flagged).unwrap().0.type_flag(),
                TypeFlag::NotKeyFrame(true)
            ),
            5..=23 => assert_eq!(
                Obu::parse(&flagged).unwrap().0.type_flag(),
                TypeFlag::Trimming(Some(Trim { end: 1, start: 2 }))
            ),
            _ => assert!(Obu::parse(&flagged).is_err()),
        }
        let repeated = obu(base | 4, &[]);
        if (4..=23).contains(&ty) {
            assert!(Obu::parse(&repeated).is_err());
        } else {
            assert!(Obu::parse(&repeated).unwrap().0.redundant());
        }
    }
}

#[test]
fn header_and_payload_borrow_input_and_cannot_cross_obu_boundary() {
    // Nonminimal size and trim; extension length two, then explicit ID 18.
    let bytes = [
        0x2b, 0x89, 0, 0x81, 0, 2, 2, 0xaa, 0xbb, 18, 0x34, 0x12, 0x20, 0,
    ];
    let (parsed, remaining) = Obu::parse(&bytes).unwrap();
    assert_eq!(parsed.obu_type(), ObuType::AudioFrame);
    assert_eq!(parsed.extension(), Some(&bytes[7..9]));
    assert_eq!(parsed.extension().unwrap().as_ptr(), bytes[7..].as_ptr());
    assert_eq!(parsed.payload().as_ptr(), bytes[9..].as_ptr());
    assert_eq!(remaining, &[0x20, 0]);
    let audio = parsed.audio_frame().unwrap();
    assert_eq!(audio.substream_id, 18);
    assert_eq!(audio.trim, Trim { end: 1, start: 2 });
    assert_eq!(audio.payload, &[0x34, 0x12]);
    assert_eq!(audio.payload.as_ptr(), bytes[10..].as_ptr());
    assert_eq!(remaining.as_ptr(), bytes[12..].as_ptr());
    for i in 0..12 {
        assert!(Obu::parse(&bytes[..i]).is_err(), "prefix {i}");
    }
    // The following bytes belong to the next OBU, not this extension or trim.
    for bytes in [
        &[0x01, 1, 2, 0xaa, 0xbb][..],
        &[0x32, 1, 0x80, 0, 0],
        &[0x32, 1, 0, 0, 0],
    ] {
        assert!(Obu::parse(bytes).is_err());
    }
    let empty_extension = [1, 1, 0];
    assert_eq!(
        Obu::parse(&empty_extension).unwrap().0.extension(),
        Some(&[][..])
    );
}

#[test]
fn maximum_accepted_size_counts_the_complete_header() {
    let body = vec![0; MAX_OBU_BYTES - 4];
    let valid = obu(25 << 3, &body);
    assert_eq!(valid.len(), MAX_OBU_BYTES);
    assert_eq!(Obu::parse(&valid).unwrap().0.payload().len(), body.len());
    let mut oversize = vec![25 << 3];
    oversize.extend(leb((MAX_OBU_BYTES - 3) as u32));
    assert!(matches!(
        Obu::parse(&oversize),
        Err(ObuError::LimitExceeded)
    ));
    let mut padded_size = vec![25 << 3];
    let mut size = leb(body.len() as u32);
    *size.last_mut().unwrap() |= 0x80;
    size.push(0);
    padded_size.extend(size);
    assert!(matches!(
        Obu::parse(&padded_size),
        Err(ObuError::LimitExceeded)
    ));
}

#[test]
fn sequence_and_codec_descriptors_validate_recognized_fields() {
    let header = obu(0xfc, b"iamf\x03\xfffuture");
    let parsed = Obu::parse(&header).unwrap().0;
    assert!(parsed.redundant());
    let sequence = parsed.sequence_header().unwrap();
    assert_eq!(
        (sequence.primary_profile, sequence.additional_profile),
        (3, 255)
    );
    assert!(parsed.lpcm_config().is_err());
    for body in [&b"iam"[..], &b"bad!\x00\x00"[..], &b"iamf\x00"[..]] {
        assert!(
            Obu::parse(&obu(0xf8, body))
                .unwrap()
                .0
                .sequence_header()
                .is_err()
        );
    }
    for rate in [16_000, 32_000, 44_100, 48_000, 96_000] {
        for depth in [16, 24, 32] {
            for little in [false, true] {
                let data = descriptor(u32::MAX, 480, depth, little, rate);
                let cfg = Obu::parse(&data).unwrap().0.lpcm_config().unwrap();
                assert_eq!(cfg.id(), u32::MAX);
                assert_eq!(cfg.samples_per_frame(), 480);
                assert_eq!(cfg.config().sample_rate(), rate);
                assert_eq!(cfg.config().format().bits_per_sample(), depth);
                assert_eq!(cfg.config().format().is_big_endian(), !little);
            }
        }
    }
    let valid = descriptor(7, 4, 16, true, 48_000);
    let body = &valid[2..];
    for i in 0..body.len() {
        assert!(
            Obu::parse(&obu(0, &body[..i]))
                .unwrap()
                .0
                .lpcm_config()
                .is_err(),
            "descriptor prefix {i}"
        );
    }
    let mut extra = body.to_vec();
    extra.extend([0xaa, 0xbb]);
    assert!(Obu::parse(&obu(0, &extra)).unwrap().0.lpcm_config().is_ok());
    for (offset, value) in [(5, 0), (6, 1), (6, 255), (7, 1), (8, 2), (9, 8), (13, 0)] {
        let mut bad = body.to_vec();
        bad[offset] = value;
        assert!(
            Obu::parse(&obu(0, &bad)).unwrap().0.lpcm_config().is_err(),
            "field {offset}"
        );
    }
    let mut other = body.to_vec();
    other[1..5].copy_from_slice(b"Opus");
    assert!(
        matches!(Obu::parse(&obu(0, &other)).unwrap().0.lpcm_config(), Err(ObuError::UnsupportedCodec(id)) if id == *b"Opus")
    );
}

#[test]
fn explicit_and_implicit_audio_ids_and_trimmed_lpcm_dispatch() {
    for id in 0..=17u8 {
        let data = obu((6 + id) << 3, &[0x11, 0x22]);
        let audio = Obu::parse(&data).unwrap().0.audio_frame().unwrap();
        assert_eq!(audio.substream_id, u32::from(id));
        assert_eq!(audio.payload, &[0x11, 0x22]);
        assert_eq!(audio.trim, Trim::default());
    }
    for id in [18, 127, 128, u32::MAX] {
        let mut body = leb(id);
        body.extend([0x11, 0x22]);
        let data = obu(5 << 3, &body);
        assert_eq!(
            Obu::parse(&data)
                .unwrap()
                .0
                .audio_frame()
                .unwrap()
                .substream_id,
            id
        );
    }
    for id in 0..=17 {
        assert!(
            Obu::parse(&obu(5 << 3, &[id]))
                .unwrap()
                .0
                .audio_frame()
                .is_err()
        );
    }
    assert!(
        Obu::parse(&obu(5 << 3, &[]))
            .unwrap()
            .0
            .audio_frame()
            .is_err()
    );

    let desc = descriptor(7, 4, 16, true, 48_000);
    let cfg = Obu::parse(&desc).unwrap().0.lpcm_config().unwrap();
    let pcm = [-32768i16, 32767, -100, 101, -200, 201, -300, 301]
        .into_iter()
        .flat_map(i16::to_le_bytes)
        .collect::<Vec<_>>();
    let mut body = vec![1, 1];
    body.extend(&pcm);
    let data = obu(0x32, &body);
    let audio = Obu::parse(&data).unwrap().0.audio_frame().unwrap();
    let decoded = audio.decode_lpcm(cfg, 2).unwrap();
    assert_eq!(decoded.planes, [vec![-100, -200], vec![101, 201]]);
    assert_eq!(decoded.sample_rate, 48_000);
    assert_eq!(decoded.sample_number, 1);
    assert!(audio.decode_lpcm(cfg, 1).is_err());
    assert!(audio.decode_lpcm(cfg, 3).is_err());
    for trim in [
        Trim { end: 4, start: 0 },
        Trim { end: 0, start: 4 },
        Trim { end: 2, start: 2 },
    ] {
        let frame = AudioFrame { trim, ..audio }.decode_lpcm(cfg, 2).unwrap();
        assert_eq!(frame.planes, [Vec::<i32>::new(), Vec::new()]);
    }
    for trim in [
        Trim { end: 3, start: 2 },
        Trim {
            end: u32::MAX,
            start: 1,
        },
    ] {
        assert!(AudioFrame { trim, ..audio }.decode_lpcm(cfg, 2).is_err());
    }
    assert!(
        AudioFrame {
            payload: &pcm[..15],
            ..audio
        }
        .decode_lpcm(cfg, 2)
        .is_err()
    );
    assert!(
        AudioFrame {
            payload: &[],
            ..audio
        }
        .decode_lpcm(cfg, 2)
        .is_err()
    );
}

#[test]
fn pcm_extreme_values_and_byte_order_are_exact() {
    for (depth, min, max) in [
        (16, -32768, 32767),
        (24, -8388608, 8388607),
        (32, i32::MIN, i32::MAX),
    ] {
        for little in [false, true] {
            let desc = descriptor(0, 3, depth, little, 44_100);
            let cfg = Obu::parse(&desc).unwrap().0.lpcm_config().unwrap();
            let values = [min, max, -1, 0, 1, min];
            let mut bytes = Vec::new();
            let width = usize::from(depth / 8);
            for sample in values {
                if little {
                    bytes.extend_from_slice(&sample.to_le_bytes()[..width]);
                } else {
                    bytes.extend_from_slice(&sample.to_be_bytes()[4 - width..]);
                }
            }
            let data = obu(0x30, &bytes);
            let frame = Obu::parse(&data)
                .unwrap()
                .0
                .audio_frame()
                .unwrap()
                .decode_lpcm(cfg, 2)
                .unwrap();
            assert_eq!(frame.planes, [vec![min, -1, 1], vec![max, 0, min]]);
            assert_eq!(frame.bits_per_sample, depth);
        }
    }
}

#[test]
#[ignore = "requires FFmpeg with IAMF muxer and demuxer"]
fn ffmpeg_generated_iamf_pcm_matches_source_and_external_decoder() {
    use std::{
        fs,
        path::PathBuf,
        process::Command,
        time::{SystemTime, UNIX_EPOCH},
    };

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let scratch = Scratch(
        std::env::temp_dir().join(format!("rustmpeg-iamf-test-{}-{nonce}", std::process::id())),
    );
    fs::create_dir(&scratch.0).unwrap();
    let source = scratch.0.join("source.raw");
    let container = scratch.0.join("stream.iamf");
    let decoded = scratch.0.join("decoded.raw");
    let run = |args: &[&str]| {
        let result = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin", "-y"])
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "FFmpeg {args:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
    };
    let mut cases = 0;
    const SAMPLES: usize = 480;
    const FRAMES: usize = 3;
    for rate in [16_000, 32_000, 44_100, 48_000, 96_000] {
        for depth in [16, 24, 32] {
            for little in [true, false] {
                for channels in [1u8, 2] {
                    let format = format!("s{depth}{}", if little { "le" } else { "be" });
                    let codec = format!("pcm_{format}");
                    let rate_string = rate.to_string();
                    let channels_string = channels.to_string();
                    let layout = if channels == 1 { "mono" } else { "stereo" };
                    let element =
                        format!("type=iamf_audio_element:id=1:st=0,layer=ch_layout={layout}");
                    let mix = format!(
                        "type=iamf_mix_presentation:id=2:stg=0:annotations=en-us=Main,submix=parameter_id=100:parameter_rate={rate}|element=stg=0:parameter_id=101:parameter_rate={rate}:annotations=en-us=Main|layout=sound_system=stereo"
                    );
                    let mut values = Vec::new();
                    let mut raw = Vec::new();
                    let width = depth / 8;
                    for i in 0..SAMPLES * FRAMES * usize::from(channels) {
                        let value = (i as u32).wrapping_mul(0x9e37_79b9) as i32 >> (32 - depth);
                        values.push(value);
                        if little {
                            raw.extend_from_slice(&value.to_le_bytes()[..width]);
                        } else {
                            raw.extend_from_slice(&value.to_be_bytes()[4 - width..]);
                        }
                    }
                    fs::write(&source, &raw).unwrap();
                    run(&[
                        "-f",
                        &format,
                        "-ar",
                        &rate_string,
                        "-ac",
                        &channels_string,
                        "-i",
                        source.to_str().unwrap(),
                        "-af",
                        "asetnsamples=n=480:p=1",
                        "-c:a",
                        &codec,
                        "-stream_group",
                        &element,
                        "-stream_group",
                        &mix,
                        "-f",
                        "iamf",
                        container.to_str().unwrap(),
                    ]);
                    run(&[
                        "-i",
                        container.to_str().unwrap(),
                        "-map",
                        "0:a:0",
                        "-c:a",
                        &codec,
                        "-f",
                        &format,
                        decoded.to_str().unwrap(),
                    ]);
                    assert_eq!(
                        fs::read(&decoded).unwrap(),
                        raw,
                        "{format} {rate} {channels}"
                    );
                    let stream = fs::read(&container).unwrap();
                    let mut bytes = stream.as_slice();
                    let mut config = None;
                    let mut sequence = 0;
                    let mut frames = 0;
                    let mut actual = Vec::new();
                    while !bytes.is_empty() {
                        let (obu, remainder) = Obu::parse(bytes).unwrap();
                        bytes = remainder;
                        match obu.obu_type() {
                            ObuType::SequenceHeader => {
                                obu.sequence_header().unwrap();
                                sequence += 1;
                            }
                            ObuType::CodecConfig => {
                                let descriptor = obu.lpcm_config().unwrap();
                                assert_eq!(descriptor.samples_per_frame(), SAMPLES as u32);
                                assert_eq!(descriptor.config().sample_rate(), rate);
                                assert_eq!(
                                    descriptor.config().format().bits_per_sample(),
                                    depth as u8
                                );
                                assert_eq!(descriptor.config().format().is_big_endian(), !little);
                                assert!(config.replace(descriptor).is_none());
                            }
                            ObuType::AudioFrame | ObuType::AudioFrameId(_) => {
                                let audio = obu.audio_frame().unwrap();
                                assert_eq!(audio.substream_id, 0);
                                let frame = audio.decode_lpcm(config.unwrap(), channels).unwrap();
                                for sample in 0..frame.block_size() {
                                    for plane in &frame.planes {
                                        actual.push(plane[sample]);
                                    }
                                }
                                frames += 1;
                            }
                            _ => {}
                        }
                    }
                    assert_eq!(sequence, 1);
                    assert_eq!(frames, FRAMES);
                    assert_eq!(actual, values, "{format} {rate} {channels}");
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 60);
    eprintln!(
        "FFmpeg IAMF LPCM oracle: {cases} cases, {} frames, exact native samples",
        cases * FRAMES
    );
}
