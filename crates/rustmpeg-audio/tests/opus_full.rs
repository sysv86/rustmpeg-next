// SPDX-License-Identifier: Apache-2.0
//! End-to-end tests for unified OpusDecoder, CeltEncoder, OpusMultistreamDecoder,
//! big-endian float LPCM, and FLAC VORBIS_COMMENT/PADDING metadata encoding.

use std::f64::consts::PI;

use rustmpeg_audio::{
    CeltEncoder, CeltFrameSize, FlacDecoder, FlacEncoderConfig, FlacMetadataBlocks, FloatFrame,
    OpusBandwidth, OpusDecoder, OpusMultistreamDecoder, PcmData, PcmFormat, PcmParams, decode_pcm,
    encode_flac_with_metadata, encode_pcm,
};

#[test]
fn opus_celt_encoder_decoder_roundtrip_all_frame_sizes() {
    for &channels in &[1usize, 2] {
        for &(fs, budget) in &[
            (CeltFrameSize::Samples120, 40 * channels),
            (CeltFrameSize::Samples240, 60 * channels),
            (CeltFrameSize::Samples480, 120 * channels),
            (CeltFrameSize::Samples960, 240 * channels),
        ] {
            let mut enc = CeltEncoder::new(channels, fs, OpusBandwidth::Fullband).unwrap();
            let mut dec = OpusDecoder::new(48_000, channels).unwrap();
            let n = fs.samples();
            let mut in_all = Vec::new();
            let mut out_all = Vec::new();
            let mut out_buf = vec![0i16; n * channels];

            for f in 0..10 {
                let mut frame = Vec::with_capacity(n * channels);
                for i in 0..n {
                    let t = (f * n + i) as f64 / 48_000.0;
                    let l = (10_000.0 * (2.0 * PI * 440.0 * t).sin()) as i16;
                    frame.push(l);
                    if channels == 2 {
                        let r = (8_000.0 * (2.0 * PI * 660.0 * t).sin()) as i16;
                        frame.push(r);
                    }
                }
                let pkt = enc.encode_packet(&frame, budget).unwrap();
                let written = dec.decode_packet(&pkt, &mut out_buf).unwrap();
                assert_eq!(written, n);
                assert_eq!(
                    dec.last_range(),
                    enc.last_range(),
                    "range mismatch ch={channels} fs={n} frame={f}"
                );
                in_all.extend_from_slice(&frame);
                out_all.extend_from_slice(&out_buf);
            }

            // Compensate 120-sample CELT overlap delay.
            let delay = 120 * channels;
            let start = 2 * n * channels;
            let len = in_all.len() - start - delay;
            let sig: f64 = in_all[start..start + len]
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum();
            let err: f64 = in_all[start..start + len]
                .iter()
                .zip(&out_all[start + delay..start + delay + len])
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum();
            let snr = 10.0 * (sig / (err + 1e-9)).log10();
            assert!(snr > 20.0, "ch={channels} fs={n} SNR too low: {snr:.1} dB");

            // Verify PLC works after decoded frames.
            let plc_written = dec.conceal_last_packet(&mut out_buf).unwrap();
            assert_eq!(plc_written, n);
        }
    }
}

#[test]
fn opus_multistream_decoder_handles_single_and_coupled_streams() {
    let mut enc = CeltEncoder::new(2, CeltFrameSize::Samples960, OpusBandwidth::Fullband).unwrap();
    let mut pcm = Vec::with_capacity(960 * 2);
    for i in 0..960 {
        let t = i as f64 / 48_000.0;
        pcm.push((10_000.0 * (2.0 * PI * 440.0 * t).sin()) as i16);
        pcm.push((10_000.0 * (2.0 * PI * 880.0 * t).sin()) as i16);
    }
    let pkt = enc.encode_packet(&pcm, 240).unwrap();
    let mut ms = OpusMultistreamDecoder::new(48_000, 3, 1, 1, &[0, 1, 255]).unwrap();
    let mut out = vec![0i16; 960 * 3];
    let n = ms.decode_packet(&pkt, &mut out).unwrap();
    assert_eq!(n, 960);
    // Channel 2 mapped to 255 must remain silent.
    assert!(out.as_chunks::<3>().0.iter().all(|f| f[2] == 0));
}

#[test]
fn pcm_big_endian_float_roundtrip() {
    let frame = FloatFrame {
        sample_rate: 48_000,
        channels: 2,
        sample_number: 0,
        planes: vec![vec![-1.0, 0.0, 0.5, 1.25], vec![0.25, -0.75, 1.0, -0.125]],
    };
    for fmt in [PcmFormat::F32Be, PcmFormat::F64Be] {
        let raw = encode_pcm(&PcmData::Float(frame.clone()), fmt).unwrap();
        let dec = decode_pcm(
            &raw,
            &PcmParams {
                format: fmt,
                sample_rate: 48_000,
                channels: 2,
            },
        )
        .unwrap();
        assert_eq!(dec, PcmData::Float(frame.clone()));
    }
}

#[test]
fn flac_encode_with_vorbis_comments_and_padding_roundtrip() {
    let cfg = FlacEncoderConfig {
        sample_rate: 48_000,
        channels: 2,
        bits_per_sample: 16,
        block_size: 512,
        compression_level: 5,
    };
    let planes = vec![
        (0..1024).map(|i| (i * 37) % 1000 - 500).collect(),
        (0..1024).map(|i| (i * 53) % 1000 - 500).collect(),
    ];
    let meta = FlacMetadataBlocks {
        vendor: Some("rustmpeg-audio-test".into()),
        comments: vec![
            ("TITLE".into(), "Verification Tone".into()),
            ("ARTIST".into(), "rustmpeg-next".into()),
        ],
        padding_bytes: 128,
    };
    let mut bytes = Vec::new();
    let info = encode_flac_with_metadata(&mut bytes, &cfg, &planes, &meta).unwrap();
    assert_eq!(info.total_samples, Some(1024));

    let mut dec = FlacDecoder::new(std::io::Cursor::new(&bytes)).unwrap();
    let mut rec = vec![Vec::new(); 2];
    while let Some(frame) = dec.next_frame().unwrap() {
        rec[0].extend_from_slice(&frame.planes[0]);
        rec[1].extend_from_slice(&frame.planes[1]);
    }
    assert_eq!(rec, planes);
}
