use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use torahime_core::{EngineMode, ToraHimeEngine};
use torahime_tensor::SimdCaps;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mitsume_dir: Option<PathBuf> = None;
    let mut nagamochi_gguf: Option<PathBuf> = None;
    let mut torahime_engine_gguf: Option<PathBuf> = None;
    let mut addon_dicts: Vec<PathBuf> = Vec::new();
    let mut export_layouts: Option<PathBuf> = None;
    let mut bench = false;
    let mut test_rag = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mitsume-dir" => {
                i += 1;
                mitsume_dir = args.get(i).map(PathBuf::from);
            }
            "--nagamochi-gguf" => {
                i += 1;
                nagamochi_gguf = args.get(i).map(PathBuf::from);
            }
            "--torahime-engine-gguf" => {
                i += 1;
                torahime_engine_gguf = args.get(i).map(PathBuf::from);
            }
            "--addon-dict" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    addon_dicts.push(PathBuf::from(p));
                }
            }
            "--export-layouts" => {
                i += 1;
                export_layouts = args.get(i).map(PathBuf::from);
            }
            "--bench" => bench = true,
            "--test-rag" => test_rag = true,
            _ => {}
        }
        i += 1;
    }

    if let Some(out_dir) = export_layouts {
        std::fs::create_dir_all(&out_dir).expect("failed to create layout export dir");
        let presets = [
            ("default_12key.json", torahime_layout::default_12key_layout()),
            ("default_12key_en.json", torahime_layout::default_12key_en_layout()),
            ("default_qwerty.json", torahime_layout::default_qwerty_layout()),
            ("compact_qwerty.json", torahime_layout::compact_qwerty_layout()),
            ("pc_jis_qwerty.json", torahime_layout::pc_jis_qwerty_layout()),
            ("pc_us_qwerty.json", torahime_layout::pc_us_qwerty_layout()),
        ];
        for (name, spec) in presets {
            let path = out_dir.join(name);
            let json = spec.to_json_pretty().expect("serialize layout");
            std::fs::write(&path, json).expect("write layout json");
            println!("Exported {}", path.display());
        }
        return;
    }

    println!("=== 寅姫 (ToraHime) CLI / Benchmark ===");
    println!("SIMD backend: {:?}", SimdCaps::detect());

    let mut engine = ToraHimeEngine::new_fallback();
    if let Some(dir) = mitsume_dir {
        let t0 = Instant::now();
        match engine.load_mitsume_bundle(&dir, None) {
            Ok(()) => println!("Loaded Mitsume bundle from {} in {:.1} ms", dir.display(), t0.elapsed().as_secs_f64() * 1000.0),
            Err(e) => eprintln!("Failed to load Mitsume: {e}"),
        }
    }
    if let Some(path) = nagamochi_gguf {
        let t0 = Instant::now();
        match engine.load_nagamochi_gguf(&path, true, 64, None) {
            Ok(()) => println!("Loaded Nagamochi GGUF from {} in {:.1} ms", path.display(), t0.elapsed().as_secs_f64() * 1000.0),
            Err(e) => eprintln!("Failed to load Nagamochi: {e}"),
        }
    }
    if let Some(path) = torahime_engine_gguf {
        let t0 = Instant::now();
        match engine.load_torahime_engine_gguf(&path, true, 64, None) {
            Ok(()) => println!("Loaded torahime-engine GGUF from {} in {:.1} ms", path.display(), t0.elapsed().as_secs_f64() * 1000.0),
            Err(e) => eprintln!("Failed to load torahime-engine: {e}"),
        }
    }
    if !addon_dicts.is_empty() {
        let refs: Vec<&std::path::Path> = addon_dicts.iter().map(|p| p.as_path()).collect();
        let cnt = engine.set_addon_dict_files(&refs);
        println!("Loaded {cnt} add-on dictionary entries from {} file(s)", refs.len());
    }

    if test_rag {
        run_rag_test(&mut engine);
        return;
    }
    if bench {
        run_benchmark(&mut engine);
        return;
    }

    println!("Commands: :mode <torahime_engine|hybrid|mitsume|nagamochi|lexicon>, :ctx <left>|<right>, :split <idx>, :cand <seg>, :select <seg> <surf>, :commit, :bench, :quit");
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    loop {
        print!("torahime ({:?})> ", engine.mode);
        let _ = stdout.flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == ":quit" || line == ":q" {
            break;
        } else if let Some(rest) = line.strip_prefix(":mode ") {
            if let Some(m) = EngineMode::from_str_name(rest.trim()) {
                engine.set_mode(m);
                println!("mode -> {m:?}");
            } else {
                println!("unknown mode: {rest}");
            }
        } else if let Some(rest) = line.strip_prefix(":ctx ") {
            let (l, r) = rest.split_once('|').unwrap_or((rest, ""));
            engine.update_surrounding_text(l, r);
            println!("context left={l:?} right={r:?}");
        } else if let Some(rest) = line.strip_prefix(":split ") {
            if let Ok(idx) = rest.trim().parse::<usize>() {
                let st = engine.toggle_boundary_at_display_char(idx);
                println!("{}  ({:.2} ms)", st.segmented_text, st.latency_us as f64 / 1000.0);
            }
        } else if let Some(rest) = line.strip_prefix(":cand ") {
            if let Ok(seg) = rest.trim().parse::<usize>() {
                for (i, c) in engine.segment_candidates(seg).iter().enumerate() {
                    println!("  [{i}] {} (score={:.3}, src={})", c.text, c.score, c.source);
                }
            }
        } else if let Some(rest) = line.strip_prefix(":select ") {
            if let Some((seg_s, surf)) = rest.split_once(' ') {
                if let Ok(seg) = seg_s.trim().parse::<usize>() {
                    let st = engine.select_segment_candidate(seg, surf.trim());
                    println!("{}  (corrected={})", st.segmented_text, engine.has_explicit_correction);
                }
            }
        } else if line == ":commit" {
            let committed = engine.commit();
            println!("committed: {committed}");
        } else if line == ":bench" {
            run_benchmark(&mut engine);
        } else {
            engine.set_reading(line);
            let st = engine.convert_live();
            println!(
                "{}  (mitsume_nn={}, nagamochi={}, rag={}, {:.2} ms)",
                st.segmented_text,
                st.used_mitsume_neural,
                st.used_nagamochi,
                st.used_correction_rag,
                st.latency_us as f64 / 1000.0
            );
        }
    }
}

fn run_rag_test(engine: &mut ToraHimeEngine) {
    engine.set_mode(EngineMode::NagamochiOnly);
    engine.set_reading("かなえ");
    let before = engine.convert_live();
    println!("[RAG before] かなえ -> {} (rag={}, {:.2} ms)", before.segmented_text, before.used_correction_rag, before.latency_us as f64 / 1000.0);
    let _ = engine.select_segment_candidate(0, "佳苗");
    let committed = engine.commit();
    println!("[RAG corrected & committed] {committed}");
    engine.set_reading("かなえさんにれんらくする");
    let after = engine.convert_live();
    println!("[RAG after] かなえさんにれんらくする -> {} (rag={}, {:.2} ms)", after.segmented_text, after.used_correction_rag, after.latency_us as f64 / 1000.0);
}

fn run_benchmark(engine: &mut ToraHimeEngine) {
    let samples = [
        ("きょうはいいてんきです", "", ""),
        ("わたしはきょうとではたらく", "はじめまして。", "よていです。"),
        ("かなえさんにれんらくする", "さきほどの", ""),
        ("かれのうごきはせいさいをかいた", "", ""),
        ("にほんごにゅうりょくのせいどをたかめる", "", ""),
    ];
    for mode in [EngineMode::MitsumeOnly, EngineMode::NagamochiOnly, EngineMode::Hybrid] {
        engine.set_mode(mode);
        let mut times_us = Vec::new();
        for (reading, left, right) in samples {
            engine.update_surrounding_text(left, right);
            engine.set_reading(reading);
            let st = engine.convert_live();
            times_us.push(st.latency_us);
            println!(
                "[{:?}] {} -> {}  ({:.2} ms, nn={}, ng={}, rag={})",
                st.mode,
                reading,
                st.segmented_text,
                st.latency_us as f64 / 1000.0,
                st.used_mitsume_neural,
                st.used_nagamochi,
                st.used_correction_rag
            );
        }
        times_us.sort_unstable();
        let p50 = times_us[times_us.len() / 2] as f64 / 1000.0;
        let p95 = times_us[(times_us.len() * 95 / 100).min(times_us.len() - 1)] as f64 / 1000.0;
        println!("==> {:?} latency p50={p50:.2} ms, p95={p95:.2} ms", mode);
    }
    // Also benchmark live keystroke prefix cache hit speed (NagamochiOnly)
    engine.set_mode(EngineMode::NagamochiOnly);
    engine.update_surrounding_text("きょうのてんきは", "");
    engine.set_reading("はれ");
    let st1 = engine.convert_live();
    engine.append_kana("です");
    let st2 = engine.convert_live();
    println!(
        "[PrefixCache] はれ -> {} ({:.2} ms), +です -> {} ({:.2} ms)",
        st1.segmented_text,
        st1.latency_us as f64 / 1000.0,
        st2.segmented_text,
        st2.latency_us as f64 / 1000.0
    );
}
