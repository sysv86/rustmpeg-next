// SPDX-License-Identifier: Apache-2.0
//! Container CLI commands (`format info|remux`) powered by `rustmpeg-format`.

use std::fs;
use std::path::Path;

use rustmpeg_format::{
    Bytes, DflaConfig, DocType, DopsConfig, IsobmffReader, MatroskaReader, MatroskaWriter,
    Mp4Config, Mp4Writer, MuxerConfig,
};

pub fn cmd_format(args: &[String]) -> Result<(), String> {
    let sub = args
        .first()
        .ok_or("usage: rustmpeg-core format <info|remux> ...")?;
    match sub.as_str() {
        "info" => cmd_info(&args[1..]),
        "remux" => cmd_remux(&args[1..]),
        other => Err(format!(
            "unknown format subcommand '{other}'; expected info or remux"
        )),
    }
}

fn is_ebml(data: &[u8]) -> bool {
    data.starts_with(&[0x1A, 0x45, 0xDF, 0xA3])
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or("usage: rustmpeg-core format info <file.mp4|m4s|mkv|webm|mka>")?;
    let data = Bytes::from(fs::read(path).map_err(|e| format!("failed to read '{path}': {e}"))?);

    if is_ebml(&data) {
        let mut reader =
            MatroskaReader::new(data).map_err(|e| format!("Matroska parse failed: {e}"))?;
        println!("container matroska");
        println!(
            "doc_type {} v{}",
            reader.doc_type(),
            reader.doc_type_version()
        );
        println!("timestamp_scale_ns {}", reader.timestamp_scale_ns());
        if let Some(dur) = reader.duration_ns() {
            println!("duration_ns {dur}");
        }
        println!("seekable {}", reader.is_seekable());
        println!("tracks {}", reader.tracks().len());
        for t in reader.tracks() {
            println!(
                "track {} kind={:?} codec={} private={}B",
                t.number,
                t.track_type,
                t.codec_id.as_str(),
                t.codec_private.len()
            );
        }
        let mut packets = 0usize;
        while reader
            .next_packet()
            .map_err(|e| format!("Matroska packet read failed: {e}"))?
            .is_some()
        {
            packets += 1;
        }
        println!("packets {packets}");
        return Ok(());
    }

    let reader = IsobmffReader::new(data).map_err(|e| format!("ISOBMFF parse failed: {e}"))?;
    println!("container isobmff");
    println!("fragmented {}", reader.is_fragmented());
    println!("movie_timescale {}", reader.movie_timescale());
    if let Some(dur) = reader.duration() {
        println!("duration_ticks {dur}");
    }
    println!("sidx_boxes {}", reader.sidx().len());
    println!("tracks {}", reader.tracks().len());
    println!("samples {}", reader.sample_count());
    for t in reader.tracks() {
        let fourcc = String::from_utf8_lossy(&t.sample_entry.format);
        let cfg = t
            .sample_entry
            .config_box
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_else(|| "-".into());
        println!(
            "track {} kind={:?} codec={} config={} ({}B) timescale={}",
            t.id,
            t.kind,
            fourcc,
            cfg,
            t.sample_entry.config.len(),
            t.timescale
        );
        if t.sample_entry.config_box == Some(*b"dOps")
            && let Ok(dops) = DopsConfig::parse(&t.sample_entry.config)
        {
            println!(
                "  dOps ch={} pre_skip={} input_rate={} family={}",
                dops.output_channel_count,
                dops.pre_skip,
                dops.input_sample_rate,
                dops.channel_mapping_family
            );
        }
        if t.sample_entry.config_box == Some(*b"dfLa")
            && let Ok(dfla) = DflaConfig::parse(&t.sample_entry.config)
        {
            println!(
                "  dfLa blocks={} streaminfo={}B",
                dfla.blocks.len(),
                dfla.streaminfo().map_or(0, <[u8]>::len)
            );
        }
    }
    Ok(())
}

fn cmd_remux(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err(
            "usage: rustmpeg-core format remux <in.mp4|m4s|mkv|webm|mka> <out.mp4|mkv|webm|mka>"
                .into(),
        );
    }
    let input_path = &args[0];
    let output_path = &args[1];
    let data = Bytes::from(
        fs::read(input_path).map_err(|e| format!("failed to read '{input_path}': {e}"))?,
    );
    let out_ext = Path::new(output_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    let (out_bytes, count) = if is_ebml(&data) {
        if !matches!(out_ext.as_str(), "mkv" | "mka" | "webm") {
            return Err(format!(
                "Matroska input currently remuxes to .mkv/.mka/.webm (got '.{out_ext}')"
            ));
        }
        let mut reader =
            MatroskaReader::new(data).map_err(|e| format!("Matroska open failed: {e}"))?;
        let doc_type = if out_ext == "webm" {
            DocType::Webm
        } else {
            DocType::Matroska
        };
        let mut writer = MatroskaWriter::new(MuxerConfig {
            doc_type,
            timestamp_scale_ns: reader.timestamp_scale_ns(),
        })
        .map_err(|e| format!("Matroska writer init failed: {e}"))?;
        for track in reader.tracks().to_vec() {
            writer
                .add_track(track)
                .map_err(|e| format!("add_track failed: {e}"))?;
        }
        let mut n = 0usize;
        while let Some(pkt) = reader
            .next_packet()
            .map_err(|e| format!("packet read failed: {e}"))?
        {
            writer
                .write_packet(pkt)
                .map_err(|e| format!("write_packet failed: {e}"))?;
            n += 1;
        }
        let bytes = writer
            .finish()
            .map_err(|e| format!("Matroska finish failed: {e}"))?;
        (bytes, n)
    } else {
        if !matches!(out_ext.as_str(), "mp4" | "m4a" | "m4v") {
            return Err(format!(
                "ISOBMFF input currently remuxes to .mp4/.m4a/.m4v (got '.{out_ext}')"
            ));
        }
        let mut reader =
            IsobmffReader::new(data).map_err(|e| format!("ISOBMFF open failed: {e}"))?;
        let mut writer = Mp4Writer::new(Mp4Config {
            movie_timescale: reader.movie_timescale(),
            ..Mp4Config::default()
        });
        for track in reader.tracks().to_vec() {
            writer
                .add_track(track)
                .map_err(|e| format!("add_track failed: {e}"))?;
        }
        let mut n = 0usize;
        while let Some(mut sample) = reader
            .next_sample()
            .map_err(|e| format!("sample read failed: {e}"))?
        {
            if sample.dts < 0 {
                sample.dts = 0;
            }
            writer
                .write_sample(sample)
                .map_err(|e| format!("write_sample failed: {e}"))?;
            n += 1;
        }
        let bytes = writer
            .finish()
            .map_err(|e| format!("MP4 finish failed: {e}"))?;
        (bytes, n)
    };

    fs::write(output_path, &out_bytes)
        .map_err(|e| format!("failed to write '{output_path}': {e}"))?;
    println!(
        "remuxed {} units -> {} ({} bytes)",
        count,
        output_path,
        out_bytes.len()
    );
    Ok(())
}
