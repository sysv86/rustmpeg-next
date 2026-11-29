// SPDX-License-Identifier: Apache-2.0

//! Example demonstrating OpenEXR v2/v3 encoding and decoding across all 13 supported codecs
//! (`None`, `Rle`, `Zips`, `Zip`, `Piz`, `Pxr24`, `B44`, `B44a`, `Dwaa`, `Dwab`,
//! `Htj2k256`, `Htj2k32`, `Zstd`), plus CLI modes for black-box oracle testing:
//! - `exr_encode` (default): self-tests all 13 codecs
//! - `exr_encode dump <dir>`: writes test `.exr` files for all 13 codecs + raw `.bin` reference planes
//! - `exr_encode decode <in.exr> <out.bin>`: decodes part 0 channel planes in header order to little-endian bytes

use rustmpeg_image::exr::{
    ExrChannelData, ExrChannelDesc, ExrChannelPlane, ExrCompression, ExrDecoder, ExrEncoder,
    ExrImage, ExrPart, ExrSampleType, f32_to_f16,
};

const ALL_CODECS: &[(ExrCompression, &str)] = &[
    (ExrCompression::None, "none"),
    (ExrCompression::Rle, "rle"),
    (ExrCompression::Zips, "zips"),
    (ExrCompression::Zip, "zip"),
    (ExrCompression::Piz, "piz"),
    (ExrCompression::Pxr24, "pxr24"),
    (ExrCompression::B44, "b44"),
    (ExrCompression::B44a, "b44a"),
    (ExrCompression::Dwaa, "dwaa"),
    (ExrCompression::Dwab, "dwab"),
    (ExrCompression::Htj2k256, "htj2k256"),
    (ExrCompression::Htj2k32, "htj2k32"),
    (ExrCompression::Zstd, "zstd"),
];

fn serialize_planes(part: &ExrPart) -> Vec<u8> {
    let mut out = Vec::new();
    for ch in &part.channels {
        match &ch.data {
            ExrChannelData::Half(v) => {
                for &s in v {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
            ExrChannelData::Float(v) => {
                for &s in v {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
            ExrChannelData::Uint(v) => {
                for &s in v {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
    }
    out
}

fn build_rgba_half_planes(width: u32, height: u32) -> Vec<ExrChannelPlane> {
    let count = (width * height) as usize;
    let mut r = Vec::with_capacity(count);
    let mut g = Vec::with_capacity(count);
    let mut b = Vec::with_capacity(count);
    let mut a = Vec::with_capacity(count);
    for y in 0..height {
        for x in 0..width {
            let fx = (x as f32) / (width as f32);
            let fy = (y as f32) / (height as f32);
            r.push(f32_to_f16(fx * 4.0 - 0.5));
            g.push(f32_to_f16(fy * 2.0));
            b.push(f32_to_f16((fx + fy) * 0.5));
            a.push(f32_to_f16(1.0));
        }
    }
    vec![
        ExrChannelPlane {
            desc: ExrChannelDesc::new("A", ExrSampleType::Half),
            width,
            height,
            data: ExrChannelData::Half(a),
        },
        ExrChannelPlane {
            desc: ExrChannelDesc::new("B", ExrSampleType::Half),
            width,
            height,
            data: ExrChannelData::Half(b),
        },
        ExrChannelPlane {
            desc: ExrChannelDesc::new("G", ExrSampleType::Half),
            width,
            height,
            data: ExrChannelData::Half(g),
        },
        ExrChannelPlane {
            desc: ExrChannelDesc::new("R", ExrSampleType::Half),
            width,
            height,
            data: ExrChannelData::Half(r),
        },
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 4 && args[1] == "decode" {
        let raw = std::fs::read(&args[2]).expect("read input exr");
        let img = ExrDecoder::default().decode(&raw).expect("decode exr");
        let bytes = serialize_planes(&img.parts[0]);
        std::fs::write(&args[3], bytes).expect("write raw planes");
        return;
    }

    if args.len() == 3 && args[1] == "dump" {
        let dir = std::path::Path::new(&args[2]);
        std::fs::create_dir_all(dir).expect("create output dir");
        for &(codec, name) in ALL_CODECS {
            let planes = build_rgba_half_planes(64, 64);
            let part = ExrPart::from_planar_channels(64, 64, codec, planes).unwrap();
            let encoded = ExrEncoder::default()
                .encode(&ExrImage::from_single_part(part))
                .unwrap();
            let decoded = ExrDecoder::default().decode(&encoded).unwrap();
            std::fs::write(dir.join(format!("our_{name}.exr")), &encoded).unwrap();
            std::fs::write(
                dir.join(format!("our_{name}.bin")),
                serialize_planes(&decoded.parts[0]),
            )
            .unwrap();
        }
        // Extra HTJ2K odd-size, Float, and Uint fixtures.
        for &(w, h, codec, tag) in &[
            (33u32, 19u32, ExrCompression::Htj2k32, "htj2k32_odd"),
            (65u32, 37u32, ExrCompression::Htj2k256, "htj2k256_odd"),
        ] {
            let planes = build_rgba_half_planes(w, h);
            let part = ExrPart::from_planar_channels(w, h, codec, planes).unwrap();
            let encoded = ExrEncoder::default()
                .encode(&ExrImage::from_single_part(part))
                .unwrap();
            let decoded = ExrDecoder::default().decode(&encoded).unwrap();
            std::fs::write(dir.join(format!("our_{tag}.exr")), &encoded).unwrap();
            std::fs::write(
                dir.join(format!("our_{tag}.bin")),
                serialize_planes(&decoded.parts[0]),
            )
            .unwrap();
        }
        let (w, h) = (32u32, 32u32);
        let fdata: Vec<f32> = (0..(w * h))
            .map(|i| {
                if i % 5 == 0 {
                    -0.0
                } else {
                    (i as f32 - 400.0) * 0.125
                }
            })
            .collect();
        let udata: Vec<u32> = (0..(w * h))
            .map(|i| i.wrapping_mul(2_654_435_761))
            .collect();
        let planes = vec![
            ExrChannelPlane {
                desc: ExrChannelDesc::new("F", ExrSampleType::Float),
                width: w,
                height: h,
                data: ExrChannelData::Float(fdata),
            },
            ExrChannelPlane {
                desc: ExrChannelDesc::new("U", ExrSampleType::Uint),
                width: w,
                height: h,
                data: ExrChannelData::Uint(udata),
            },
        ];
        let part = ExrPart::from_planar_channels(w, h, ExrCompression::Htj2k32, planes).unwrap();
        let encoded = ExrEncoder::default()
            .encode(&ExrImage::from_single_part(part))
            .unwrap();
        let decoded = ExrDecoder::default().decode(&encoded).unwrap();
        std::fs::write(dir.join("our_htj2k32_float_uint.exr"), &encoded).unwrap();
        std::fs::write(
            dir.join("our_htj2k32_float_uint.bin"),
            serialize_planes(&decoded.parts[0]),
        )
        .unwrap();
        return;
    }

    for &(codec, _) in ALL_CODECS {
        let planes = build_rgba_half_planes(64, 64);
        let part = ExrPart::from_planar_channels(64, 64, codec, planes).unwrap();
        let img = ExrImage::from_single_part(part);
        let encoded = ExrEncoder::default().encode(&img).unwrap();
        let decoded = ExrDecoder::default().decode(&encoded).unwrap();
        println!(
            "OpenEXR {:?}: encoded 64x64 RGBA HALF into {} bytes (decoded {} channels)",
            codec,
            encoded.len(),
            decoded.parts[0].channels.len()
        );
    }
}
