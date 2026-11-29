// SPDX-License-Identifier: Apache-2.0
//! IAMF v2.0 Opus/FLAC/LPCM decoding, Ambisonics, Mix Presentation, and OAR rendering tests.

use std::f64::consts::PI;
use std::process::Command;

use rustmpeg_audio::{
    CeltEncoder, CeltFrameSize, OpusBandwidth,
    iamf::{
        element::ChannelLayout,
        mix::{MixGainAnimation, SoundSystem},
        oar::{OarRenderer, apply_ambisonics_projection, render_ambisonics, render_channel_layout},
        obu::{CodecConfig, Obu},
        sequence::IamfDecoder,
    },
};

fn write_leb128(mut v: u32, out: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn wrap_obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![obu_type << 3];
    write_leb128(payload.len() as u32, &mut out);
    out.extend_from_slice(payload);
    out
}

#[test]
fn iamf_opus_end_to_end_decode_and_oar_render() {
    // 1. Sequence header (type 31)
    let seq = wrap_obu(31, b"iamf\x00\x00");

    // 2. Opus CodecConfig (type 0): id=1, "Opus", spf=960, roll=-4, OpusDecoderConfig(11 bytes)
    let mut cc_pay = Vec::new();
    write_leb128(1, &mut cc_pay);
    cc_pay.extend_from_slice(b"Opus");
    write_leb128(960, &mut cc_pay);
    cc_pay.extend_from_slice(&(-4i16).to_be_bytes());
    cc_pay.push(1); // version
    cc_pay.push(2); // output_channel_count
    cc_pay.extend_from_slice(&312u16.to_be_bytes()); // pre_skip
    cc_pay.extend_from_slice(&48_000u32.to_be_bytes()); // input_sample_rate
    cc_pay.extend_from_slice(&0i16.to_be_bytes()); // output_gain
    cc_pay.push(0); // channel_mapping_family
    let cc_obu = wrap_obu(0, &cc_pay);

    // 3. Stereo AudioElement (type 1): id=10, channel-based, cc=1, 1 substream (id=0), 0 params, 1 layer stereo
    let mut ae_pay = Vec::new();
    write_leb128(10, &mut ae_pay);
    ae_pay.push(0); // type=0 (channel)
    write_leb128(1, &mut ae_pay); // codec_config_id
    write_leb128(1, &mut ae_pay); // num_substreams
    write_leb128(0, &mut ae_pay); // substream_id = 0
    write_leb128(0, &mut ae_pay); // num_parameters = 0
    ae_pay.push(1 << 5); // num_layers = 1
    ae_pay.push(1 << 4); // Stereo (1), no gains
    ae_pay.push(1); // substream_count = 1
    ae_pay.push(1); // coupled_substream_count = 1
    let ae_obu = wrap_obu(1, &ae_pay);

    // 4. Encode 3 stereo 20 ms Opus frames using CeltEncoder
    let mut enc = CeltEncoder::new(2, CeltFrameSize::Samples960, OpusBandwidth::Fullband).unwrap();
    let mut frame_obus = Vec::new();
    for f in 0..3 {
        let mut pcm = Vec::with_capacity(960 * 2);
        for i in 0..960 {
            let t = (f * 960 + i) as f64 / 48_000.0;
            pcm.push((12000.0 * (2.0 * PI * 440.0 * t).sin()) as i16);
            pcm.push((10000.0 * (2.0 * PI * 660.0 * t).sin()) as i16);
        }
        let pkt = enc.encode_packet(&pcm, 240).unwrap();
        // Implicit substream ID 0 => OBU type 6
        frame_obus.push(wrap_obu(6, &pkt));
    }

    let mut dec = IamfDecoder::new(SoundSystem::Stereo);
    let (obu, _) = Obu::parse(&seq).unwrap();
    dec.push(obu).unwrap();
    let (obu, _) = Obu::parse(&cc_obu).unwrap();
    assert!(matches!(obu.codec_config().unwrap(), CodecConfig::Opus(_)));
    dec.push(obu).unwrap();
    let (obu, _) = Obu::parse(&ae_obu).unwrap();
    dec.push(obu).unwrap();

    for f_bytes in &frame_obus {
        let (obu, _) = Obu::parse(f_bytes).unwrap();
        let sub = dec.push(obu).unwrap().expect("decoded Opus substream");
        assert_eq!(sub.frame.channels, 2);
        assert_eq!(sub.frame.block_size(), 960);
        let rendered = dec
            .render_temporal_unit()
            .unwrap()
            .expect("OAR rendered frame");
        assert_eq!(rendered.channels, 2);
        assert_eq!(rendered.block_size(), 960);
        let energy: f64 = rendered.planes[0].iter().map(|v| v * v).sum();
        assert!(energy > 0.1, "expected non-silent rendered Opus audio");
    }
}

#[test]
fn oar_ambisonics_and_channel_rendering() {
    // FOA Ambisonics (4 ACN channels): omnidirectional W + directional Y (left)
    let n = 256;
    let w = vec![0.5; n];
    let y = vec![0.5; n];
    let z = vec![0.0; n];
    let x = vec![0.0; n];
    let stereo = render_ambisonics(
        &[w.clone(), y.clone(), z.clone(), x.clone()],
        SoundSystem::Stereo,
    )
    .unwrap();
    assert_eq!(stereo.len(), 2);
    // Positive Y (+left) must make left speaker louder than right speaker.
    assert!(stereo[0][0] > stereo[1][0]);

    let s51 = render_ambisonics(&[w, y, z, x], SoundSystem::Surround51).unwrap();
    assert_eq!(s51.len(), 6);
    assert_eq!(s51[3][0], 0.0); // LFE stays silent for Ambisonics

    // Projection matrix identity check (Q15 16384 = 0.5)
    let in_planes = vec![vec![1.0; 16], vec![-1.0; 16]];
    let mat = vec![16384i16, 0, 0, 16384];
    let proj = apply_ambisonics_projection(&in_planes, 2, &mat).unwrap();
    assert!((proj[0][0] - 0.5).abs() < 1e-6);
    assert!((proj[1][0] + 0.5).abs() < 1e-6);

    // 5.1 -> Stereo downmix + OarRenderer gain automation
    let planes_51 = vec![
        vec![0.4; 64], // L
        vec![0.2; 64], // R
        vec![0.1; 64], // Ls
        vec![0.1; 64], // Rs
        vec![0.2; 64], // C
        vec![0.5; 64], // LFE (ignored in stereo fold)
    ];
    let down =
        render_channel_layout(&planes_51, ChannelLayout::Surround51, SoundSystem::Stereo).unwrap();
    assert_eq!(down.len(), 2);
    let oar = OarRenderer::new(SoundSystem::Stereo, 48_000);
    let mixed = oar
        .mix(
            &[(
                &down,
                MixGainAnimation::Linear {
                    start: 0,
                    end: -1536,
                },
            )], // 0 dB -> -6 dB
            MixGainAnimation::Constant(0),
            0,
        )
        .unwrap();
    assert!(mixed.planes[0][0] > mixed.planes[0][63] * 1.8);
}

#[test]
#[ignore = "requires external ffmpeg binary"]
fn ffmpeg_opus_iamf_decode_and_render() {
    let dir = std::env::temp_dir().join("rustmpeg_iamf_opus_oracle");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("opus_stereo.iamf");
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.2",
            "-ac",
            "2",
            "-c:a",
            "libopus",
            "-b:a",
            "96k",
            "-stream_group",
            "type=iamf_audio_element:id=1:st=0:audio_element_type=channel,layer=ch_layout=stereo",
            "-stream_group",
            "type=iamf_mix_presentation:id=2:stg=0:annotations=en-us=test,submix=parameter_id=100:parameter_rate=48000:default_mix_gain=0|element=stg=0:parameter_id=101:parameter_rate=48000:default_mix_gain=0:annotations=en-us=el|layout=sound_system=stereo:integrated_loudness=-24:digital_peak=-1",
            "-streamid",
            "0:0",
            "-map",
            "0:a",
            "-f",
            "iamf",
            path.to_str().unwrap(),
        ])
        .status()
        .expect("ffmpeg must be installed");
    assert!(status.success());

    let bytes = std::fs::read(&path).unwrap();
    let mut rest = bytes.as_slice();
    let mut dec = IamfDecoder::new(SoundSystem::Stereo);
    let mut decoded_frames = 0usize;
    let mut total_energy = 0.0f64;
    while !rest.is_empty() {
        let (obu, next) = Obu::parse(rest).unwrap();
        rest = next;
        if dec.push(obu).unwrap().is_some()
            && let Some(rendered) = dec.render_temporal_unit().unwrap()
        {
            decoded_frames += 1;
            total_energy += rendered.planes[0].iter().map(|v| v * v).sum::<f64>();
        }
    }
    assert!(decoded_frames >= 10, "decoded only {decoded_frames} frames");
    assert!(total_energy > 1.0, "expected audible Opus IAMF output");
    assert_eq!(dec.presentations().len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}
