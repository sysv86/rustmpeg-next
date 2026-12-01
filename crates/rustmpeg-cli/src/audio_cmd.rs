// SPDX-License-Identifier: Apache-2.0
//! Audio codec CLI commands (`audio probe|encode|decode`) powered by `rustmpeg-audio`.

use std::fs;
use std::io::Cursor;
use std::path::Path;

use rustmpeg_audio::{
    FlacDecoder, FlacEncoderConfig, OggFlacDecoder, WavAudio, decode_wav, encode_flac_to_vec,
    encode_ogg_flac_to_vec, encode_wav,
};

pub fn cmd_audio_probe(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or("usage: rustmpeg-core audio probe <file.wav|file.flac|file.oga>")?;
    let data = fs::read(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    if data.starts_with(b"RIFF") {
        let wav = decode_wav(&data).map_err(|e| format!("WAV probe failed: {e}"))?;
        println!("format wav");
        println!("sample_rate {}", wav.sample_rate);
        println!("channels {}", wav.channels);
        println!("bits_per_sample {}", wav.bits_per_sample);
        println!("samples {}", wav.sample_count());
        Ok(())
    } else if data.starts_with(b"fLaC") {
        let dec =
            FlacDecoder::new(Cursor::new(&data)).map_err(|e| format!("FLAC probe failed: {e}"))?;
        let info = dec.stream_info();
        println!("format flac");
        println!("sample_rate {}", info.sample_rate);
        println!("channels {}", info.channels);
        println!("bits_per_sample {}", info.bits_per_sample);
        println!("total_samples {}", info.total_samples.unwrap_or(0));
        Ok(())
    } else if data.starts_with(b"OggS") {
        let dec = OggFlacDecoder::new(Cursor::new(&data))
            .map_err(|e| format!("Ogg FLAC probe failed: {e}"))?;
        let info = dec.stream_info();
        println!("format ogg-flac");
        println!("sample_rate {}", info.sample_rate);
        println!("channels {}", info.channels);
        println!("bits_per_sample {}", info.bits_per_sample);
        println!("total_samples {}", info.total_samples.unwrap_or(0));
        Ok(())
    } else {
        Err(format!("unrecognized audio container for '{path}'"))
    }
}

pub fn cmd_audio_encode(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: rustmpeg-core audio encode <in.wav> <out.flac|out.oga> [--level 0..8]".into(),
        );
    }
    let input_path = &args[0];
    let output_path = &args[1];
    let mut level: u8 = 5;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--level" => {
                let v = args.get(i + 1).ok_or("--level requires 0..=8")?;
                level = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid --level '{v}'"))?;
                i += 2;
            }
            other => return Err(format!("unknown audio encode option '{other}'")),
        }
    }

    let wav_bytes =
        fs::read(input_path).map_err(|e| format!("failed to read '{input_path}': {e}"))?;
    let wav = decode_wav(&wav_bytes).map_err(|e| format!("WAV decode failed: {e}"))?;
    let cfg = FlacEncoderConfig {
        sample_rate: wav.sample_rate,
        channels: wav.channels,
        bits_per_sample: wav.bits_per_sample,
        compression_level: level,
        ..FlacEncoderConfig::default()
    };
    let ext = Path::new(output_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let (encoded, _info) = match ext.as_str() {
        "flac" => {
            encode_flac_to_vec(&cfg, &wav.planes).map_err(|e| format!("FLAC encode failed: {e}"))?
        }
        "oga" | "ogg" => encode_ogg_flac_to_vec(&cfg, &wav.planes)
            .map_err(|e| format!("Ogg FLAC encode failed: {e}"))?,
        _ => {
            return Err(format!(
                "unsupported audio output extension '.{ext}'; expected .flac or .oga"
            ));
        }
    };
    fs::write(output_path, &encoded)
        .map_err(|e| format!("failed to write '{output_path}': {e}"))?;
    println!(
        "encoded {} Hz {}ch {}-bit ({} samples) -> {} ({} bytes)",
        wav.sample_rate,
        wav.channels,
        wav.bits_per_sample,
        wav.sample_count(),
        output_path,
        encoded.len()
    );
    Ok(())
}

pub fn cmd_audio_decode(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("usage: rustmpeg-core audio decode <in.flac|in.oga> <out.wav>".into());
    }
    let input_path = &args[0];
    let output_path = &args[1];
    let data = fs::read(input_path).map_err(|e| format!("failed to read '{input_path}': {e}"))?;

    let frames = if data.starts_with(b"OggS") {
        let mut dec = OggFlacDecoder::new(Cursor::new(&data))
            .map_err(|e| format!("Ogg FLAC open failed: {e}"))?;
        let mut out = Vec::new();
        while let Some(frame) = dec
            .next_frame()
            .map_err(|e| format!("Ogg FLAC decode failed: {e}"))?
        {
            out.push(frame);
        }
        out
    } else if data.starts_with(b"fLaC") {
        let mut dec =
            FlacDecoder::new(Cursor::new(&data)).map_err(|e| format!("FLAC open failed: {e}"))?;
        let mut out = Vec::new();
        while let Some(frame) = dec
            .next_frame()
            .map_err(|e| format!("FLAC decode failed: {e}"))?
        {
            out.push(frame);
        }
        out
    } else {
        return Err(format!("unsupported audio input format for '{input_path}'"));
    };

    let wav =
        WavAudio::from_pcm_frames(&frames).map_err(|e| format!("WAV assembly failed: {e}"))?;
    let out_bytes = encode_wav(&wav).map_err(|e| format!("WAV encode failed: {e}"))?;
    fs::write(output_path, &out_bytes)
        .map_err(|e| format!("failed to write '{output_path}': {e}"))?;
    println!(
        "decoded {} Hz {}ch {}-bit ({} samples) -> {} ({} bytes)",
        wav.sample_rate,
        wav.channels,
        wav.bits_per_sample,
        wav.sample_count(),
        output_path,
        out_bytes.len()
    );
    Ok(())
}
