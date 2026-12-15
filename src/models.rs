//! Model management (macOS): where models live, which are installed and active, and how to find
//! and download compatible ones from Hugging Face.
//!
//! Layout (override the root with VOICE_RS_MODELS):
//!   ~/Library/Application Support/voice-rs/models/
//!     config.json                       {"asr": "<id>", "vad": "<id>"}   the active choices
//!     vad/<id>/model.json + files       e.g. istupakov__silero-vad-onnx
//!     asr/<id>/model.json + files       e.g. istupakov__parakeet-tdt-0.6b-v3-onnx--int8
//!
//! "Compatible" means something this app can actually run. Hugging Face has thousands of ONNX
//! speech models and each family needs its own decoding code, so we only list:
//!   ASR  NeMo Conformer-TDT exports (config.json `model_type` = nemo-conformer-tdt, 128 mel bins)
//!   VAD  Silero VAD (`silero_vad.onnx`)
//! The check uses the file list plus the repo's config.json, never the model name.

use anyhow::{anyhow, bail, Context, Result};
use ort::environment::Environment;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

const HF: &str = "https://huggingface.co";

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Vad,
    Asr,
}

impl Kind {
    pub fn dir(self) -> &'static str {
        match self {
            Kind::Vad => "vad",
            Kind::Asr => "asr",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Kind::Vad => "VAD",
            Kind::Asr => "ASR",
        }
    }
    /// The Hugging Face `pipeline_tag` for this kind.
    fn pipeline_tag(self) -> &'static str {
        match self {
            Kind::Vad => "voice-activity-detection",
            Kind::Asr => "automatic-speech-recognition",
        }
    }
    /// Extra search term, so repos that lack a pipeline tag are still found.
    fn search_term(self) -> &'static str {
        match self {
            Kind::Vad => "silero",
            Kind::Asr => "parakeet",
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Paths and config
// ---------------------------------------------------------------------------------------------

pub fn models_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("VOICE_RS_MODELS") {
        return PathBuf::from(p);
    }
    crate::history::data_dir().join("models")
}

#[derive(Default, Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Config {
    pub asr: Option<String>,
    pub vad: Option<String>,
}

impl Config {
    pub fn load() -> Self {
        std::fs::read_to_string(models_dir().join("config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }
    pub fn save(&self) -> Result<()> {
        let dir = models_dir();
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }
    pub fn get(&self, k: Kind) -> Option<&str> {
        match k {
            Kind::Vad => self.vad.as_deref(),
            Kind::Asr => self.asr.as_deref(),
        }
    }
    pub fn set(&mut self, k: Kind, id: &str) {
        match k {
            Kind::Vad => self.vad = Some(id.into()),
            Kind::Asr => self.asr = Some(id.into()),
        }
    }
}

/// What is stored next to the model files, so a model can be described without loading it.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Manifest {
    pub id: String,
    pub kind: Kind,
    /// "silero-vad" or "transducer-tdt".
    pub arch: String,
    pub repo: String,
    /// "int8" / "fp32" / "".
    pub variant: String,
    /// role -> file name: asr: pre, enc, dec, vocab; vad: model.
    pub files: BTreeMap<String, String>,
    pub size: u64,
    pub license: String,
    pub languages: Vec<String>,
    pub max_audio_secs: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct Installed {
    pub manifest: Manifest,
    pub dir: PathBuf,
    /// The old `./models` folder from before the model manager existed.
    pub legacy: bool,
}

/// The pre-model-manager layout: ./models/{nemo128,encoder-model.int8,decoder_joint-model.int8}.onnx etc.
fn legacy(kind: Kind) -> Option<Installed> {
    let dir = PathBuf::from("models");
    let (files, arch): (&[(&str, &str)], &str) = match kind {
        Kind::Vad => (&[("model", "silero_vad.onnx")], "silero-vad"),
        Kind::Asr => (
            &[
                ("pre", "nemo128.onnx"),
                ("enc", "encoder-model.int8.onnx"),
                ("dec", "decoder_joint-model.int8.onnx"),
                ("vocab", "vocab.txt"),
            ],
            "transducer-tdt",
        ),
    };
    if !files.iter().all(|(_, f)| dir.join(f).exists()) {
        return None;
    }
    let size = files.iter().filter_map(|(_, f)| std::fs::metadata(dir.join(f)).ok()).map(|m| m.len()).sum();
    Some(Installed {
        manifest: Manifest {
            id: "legacy".into(),
            kind,
            arch: arch.into(),
            repo: "./models (local folder)".into(),
            variant: if kind == Kind::Asr { "int8".into() } else { String::new() },
            files: files.iter().map(|(r, f)| (r.to_string(), f.to_string())).collect(),
            size,
            license: String::new(),
            languages: vec![],
            max_audio_secs: None,
        },
        dir,
        legacy: true,
    })
}

/// Everything installed for `kind`, sorted by id (the legacy folder, if present, comes last).
pub fn installed(kind: Kind) -> Vec<Installed> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(models_dir().join(kind.dir())) {
        for e in rd.flatten() {
            let dir = e.path();
            if let Some(m) = std::fs::read_to_string(dir.join("model.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<Manifest>(&s).ok())
            {
                out.push(Installed { manifest: m, dir, legacy: false });
            }
        }
    }
    out.sort_by(|a, b| a.manifest.id.cmp(&b.manifest.id));
    out.extend(legacy(kind));
    out
}

/// The model to use for `kind`: the configured one, else the legacy folder, else the first installed.
pub fn active(kind: Kind) -> Result<Installed> {
    let all = installed(kind);
    let cfg = Config::load();
    if let Some(id) = cfg.get(kind) {
        return all
            .into_iter()
            .find(|i| i.manifest.id == id)
            .ok_or_else(|| anyhow!("the selected {} model {id:?} is not installed (see `voice-rs models list`)", kind.label()));
    }
    all.into_iter().next().ok_or_else(|| {
        anyhow!(
            "no {} model installed. Run `voice-rs models pull {}` (or press Tab in the app for the Models screen).",
            kind.label(),
            kind.dir()
        )
    })
}

// ---------------------------------------------------------------------------------------------
// Hugging Face discovery
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct RemoteFile {
    pub name: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// One downloadable, compatible model (a repo can offer several variants, e.g. int8 and fp32).
#[derive(Clone, Debug)]
pub struct Candidate {
    pub id: String,
    pub kind: Kind,
    pub arch: String,
    pub repo: String,
    pub variant: String,
    pub files: Vec<RemoteFile>,
    pub roles: BTreeMap<String, String>,
    pub size: u64,
    pub license: String,
    pub languages: Vec<String>,
    pub downloads: u64,
    pub likes: u64,
    pub max_audio_secs: Option<f32>,
}

impl Candidate {
    pub fn manifest(&self) -> Manifest {
        Manifest {
            id: self.id.clone(),
            kind: self.kind,
            arch: self.arch.clone(),
            repo: self.repo.clone(),
            variant: self.variant.clone(),
            files: self.roles.clone(),
            size: self.size,
            license: self.license.clone(),
            languages: self.languages.clone(),
            max_audio_secs: self.max_audio_secs,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RepoInfo {
    pub id: String,
    pub downloads: u64,
    pub likes: u64,
    pub tags: Vec<String>,
    pub files: Vec<RemoteFile>,
}

impl RepoInfo {
    fn from_json(v: &Value) -> Option<Self> {
        let id = v["id"].as_str()?.to_string();
        let files = v["siblings"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|s| {
                        Some(RemoteFile {
                            name: s["rfilename"].as_str()?.to_string(),
                            size: s["lfs"]["size"].as_u64().or(s["size"].as_u64()).unwrap_or(0),
                            sha256: s["lfs"]["sha256"].as_str().map(String::from),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(Self {
            id,
            downloads: v["downloads"].as_u64().unwrap_or(0),
            likes: v["likes"].as_u64().unwrap_or(0),
            tags: v["tags"].as_array().map(|a| a.iter().filter_map(|t| t.as_str().map(String::from)).collect()).unwrap_or_default(),
            files,
        })
    }
    fn file(&self, name: &str) -> Option<&RemoteFile> {
        self.files.iter().find(|f| f.name == name)
    }
    fn license(&self) -> String {
        self.tags.iter().find_map(|t| t.strip_prefix("license:")).unwrap_or("unknown").to_string()
    }
    /// Two-letter language tags ("en", "de", ...).
    fn languages(&self) -> Vec<String> {
        self.tags.iter().filter(|t| t.len() == 2 && t.chars().all(|c| c.is_ascii_lowercase())).cloned().collect()
    }
}

/// Cheap file-name test, so we only fetch config.json for repos that could be compatible.
fn asr_prefilter(r: &RepoInfo) -> bool {
    r.file("vocab.txt").is_some()
        && r.file("nemo128.onnx").is_some()
        && r.files.iter().any(|f| f.name.starts_with("encoder-model") && f.name.ends_with(".onnx"))
        && r.files.iter().any(|f| f.name.starts_with("decoder_joint-model") && f.name.ends_with(".onnx"))
}

fn vad_prefilter(r: &RepoInfo) -> bool {
    r.file("silero_vad.onnx").is_some()
}

/// Turn a repo plus its config.json into 0..2 compatible candidates (int8 and/or fp32).
pub fn classify_asr(r: &RepoInfo, config: &Value) -> Vec<Candidate> {
    if config["model_type"].as_str() != Some("nemo-conformer-tdt") || config["features_size"].as_u64() != Some(128) {
        return vec![];
    }
    let max_audio_secs = config["max_audio_samples"].as_f64().map(|s| (s / 16_000.0) as f32);
    let mut out = vec![];
    for (variant, ext) in [("int8", ".int8.onnx"), ("fp32", ".onnx")] {
        let (enc, dec) = (format!("encoder-model{ext}"), format!("decoder_joint-model{ext}"));
        let mut names = vec!["nemo128.onnx".to_string(), enc.clone()];
        if r.file(&format!("{enc}.data")).is_some() {
            names.push(format!("{enc}.data")); // fp32 encoders keep their weights in a side file
        }
        names.extend([dec.clone(), "vocab.txt".into(), "config.json".into()]);
        let files: Vec<RemoteFile> = names.iter().filter_map(|n| r.file(n).cloned()).collect();
        if files.len() != names.len() {
            continue; // this variant is missing a file
        }
        out.push(Candidate {
            id: format!("{}--{variant}", r.id.replace('/', "__")),
            kind: Kind::Asr,
            arch: "transducer-tdt".into(),
            repo: r.id.clone(),
            variant: variant.into(),
            size: files.iter().map(|f| f.size).sum(),
            files,
            roles: [("pre", "nemo128.onnx"), ("enc", &enc), ("dec", &dec), ("vocab", "vocab.txt")]
                .iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect(),
            license: r.license(),
            languages: r.languages(),
            downloads: r.downloads,
            likes: r.likes,
            max_audio_secs,
        });
    }
    out
}

pub fn classify_vad(r: &RepoInfo) -> Option<Candidate> {
    let f = r.file("silero_vad.onnx")?.clone();
    Some(Candidate {
        id: r.id.replace('/', "__"),
        kind: Kind::Vad,
        arch: "silero-vad".into(),
        repo: r.id.clone(),
        variant: String::new(),
        size: f.size,
        files: vec![f],
        roles: [("model".to_string(), "silero_vad.onnx".to_string())].into(),
        license: r.license(),
        languages: vec![],
        downloads: r.downloads,
        likes: r.likes,
        max_audio_secs: None,
    })
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .build()
        .into()
}

fn request(agent: &ureq::Agent, url: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
    let mut req = agent.get(url).header("User-Agent", "voice-rs");
    if let Ok(t) = std::env::var("HF_TOKEN") {
        req = req.header("Authorization", format!("Bearer {t}")); // gated / private repos
    }
    req
}

fn get_json(agent: &ureq::Agent, url: &str) -> Result<Value> {
    let mut resp = request(agent, url).call().with_context(|| format!("GET {url}"))?;
    let text = resp.body_mut().with_config().limit(64 * 1024 * 1024).read_to_string()?;
    Ok(serde_json::from_str(&text)?)
}

fn list_repos(agent: &ureq::Agent, query: &str) -> Result<Vec<RepoInfo>> {
    let v = get_json(agent, &format!("{HF}/api/models?{query}&filter=onnx&sort=downloads&direction=-1&limit=100&full=true"))?;
    Ok(v.as_array().map(|a| a.iter().filter_map(RepoInfo::from_json).collect()).unwrap_or_default())
}

/// Ask Hugging Face for models of `kind` that this app can run. `search` narrows by name.
/// Slow (a handful of HTTP requests): call it from a background thread.
pub fn discover(kind: Kind, search: Option<&str>) -> Result<Vec<Candidate>> {
    let agent = agent();
    let mut repos: Vec<RepoInfo> = Vec::new();
    let queries = match search {
        Some(q) if !q.trim().is_empty() => vec![format!("search={}", url_encode(q.trim()))],
        _ => vec![format!("pipeline_tag={}", kind.pipeline_tag()), format!("search={}", kind.search_term())],
    };
    for q in queries {
        for r in list_repos(&agent, &q).unwrap_or_default() {
            if !repos.iter().any(|x| x.id == r.id) {
                repos.push(r);
            }
        }
    }
    let pre: Vec<RepoInfo> = repos
        .into_iter()
        .filter(|r| match kind {
            Kind::Asr => asr_prefilter(r),
            Kind::Vad => vad_prefilter(r),
        })
        .take(12)
        .collect();
    // For each plausible repo: file sizes + checksums (blobs=true) and, for ASR, config.json.
    let results: Vec<Vec<Candidate>> = std::thread::scope(|s| {
        let hs: Vec<_> = pre
            .iter()
            .map(|r| {
                let agent = &agent;
                s.spawn(move || -> Vec<Candidate> {
                    let detail = get_json(agent, &format!("{HF}/api/models/{}?blobs=true", r.id)).ok().and_then(|v| RepoInfo::from_json(&v));
                    let mut full = detail.unwrap_or_else(|| r.clone());
                    full.downloads = r.downloads;
                    full.likes = r.likes;
                    if full.tags.is_empty() {
                        full.tags = r.tags.clone();
                    }
                    match kind {
                        Kind::Vad => classify_vad(&full).into_iter().collect(),
                        Kind::Asr => match get_json(agent, &format!("{HF}/{}/resolve/main/config.json", r.id)) {
                            Ok(cfg) => classify_asr(&full, &cfg),
                            Err(_) => vec![],
                        },
                    }
                })
            })
            .collect();
        hs.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    let mut out: Vec<Candidate> = results.into_iter().flatten().collect();
    out.sort_by(|a, b| b.downloads.cmp(&a.downloads).then(a.variant.cmp(&b.variant)));
    Ok(out)
}

fn url_encode(s: &str) -> String {
    s.bytes()
        .map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") })
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Download and install
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Progress {
    /// Downloading `file`: bytes done / total across the whole model.
    Bytes { file: String, done: u64, total: u64 },
    Verifying(String),
    Checking,
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Download one file to `dest`, resuming a partial `<dest>.part`, reporting bytes via `on_bytes`.
fn download_file(agent: &ureq::Agent, repo: &str, file: &RemoteFile, dest: &Path, on_bytes: &mut dyn FnMut(u64)) -> Result<()> {
    let url = format!("{HF}/{repo}/resolve/main/{}", file.name);
    let part = dest.with_extension(format!("{}part", dest.extension().map(|e| format!("{}.", e.to_string_lossy())).unwrap_or_default()));
    let have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    let have = if file.size > 0 && have >= file.size { 0 } else { have }; // stale or oversized: start over
    let mut req = request(agent, &url);
    if have > 0 {
        req = req.header("Range", format!("bytes={have}-"));
    }
    let mut resp = req.call().with_context(|| format!("downloading {}", file.name))?;
    let resumed = have > 0 && resp.status().as_u16() == 206;
    let mut out = if resumed {
        std::fs::OpenOptions::new().append(true).open(&part)?
    } else {
        std::fs::File::create(&part)?
    };
    let mut done = if resumed { have } else { 0 };
    on_bytes(done);
    let mut reader = resp.body_mut().as_reader();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = reader.read(&mut buf).with_context(|| format!("reading {}", file.name))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        on_bytes(done);
    }
    out.flush()?;
    drop(out);
    if file.size > 0 && done != file.size {
        bail!("{}: got {done} bytes, expected {} (partial file kept, run again to resume)", file.name, file.size);
    }
    std::fs::rename(&part, dest)?;
    Ok(())
}

/// Download every file of `c` into `models/<kind>/<id>/`, verify checksums, sanity-check the
/// model, and write its manifest. The folder only appears once everything succeeded.
pub fn install(c: &Candidate, env: &Environment, progress: &mut dyn FnMut(Progress)) -> Result<Manifest> {
    let root = models_dir().join(c.kind.dir());
    let staging = root.join(format!("{}.partial", c.id));
    let final_dir = root.join(&c.id);
    std::fs::create_dir_all(&staging)?;
    let agent = agent();
    let total: u64 = c.files.iter().map(|f| f.size).sum();
    let mut before = 0u64;
    for f in &c.files {
        let dest = staging.join(&f.name);
        if !dest.exists() {
            let name = f.name.clone();
            download_file(&agent, &c.repo, f, &dest, &mut |d| {
                progress(Progress::Bytes { file: name.clone(), done: before + d, total });
            })?;
        }
        if let Some(want) = &f.sha256 {
            progress(Progress::Verifying(f.name.clone()));
            let got = sha256_file(&dest)?;
            if &got != want {
                let _ = std::fs::remove_file(&dest);
                bail!("{}: checksum mismatch (the file was deleted, run again)", f.name);
            }
        }
        before += f.size;
    }
    progress(Progress::Checking);
    if c.kind == Kind::Vad {
        if let Err(e) = check_vad(env, &staging.join(&c.roles["model"])) {
            let _ = std::fs::remove_dir_all(&staging); // don't keep a model we know can't run
            return Err(e.context(format!("{} is not a Silero VAD this app can run (it was removed)", c.repo)));
        }
    }
    let m = c.manifest();
    std::fs::write(staging.join("model.json"), serde_json::to_string_pretty(&m)?)?;
    if final_dir.exists() {
        std::fs::remove_dir_all(&final_dir)?;
    }
    std::fs::rename(&staging, &final_dir)?;
    // First model of its kind and nothing chosen yet: make it the active one.
    let mut cfg = Config::load();
    if cfg.get(c.kind).is_none() && installed(c.kind).iter().all(|i| i.manifest.id == c.id) {
        cfg.set(c.kind, &c.id);
        cfg.save()?;
    }
    Ok(m)
}

/// Run a VAD model on a moment of silence: proves the tensor names and shapes match.
pub fn check_vad(env: &Environment, path: &Path) -> Result<()> {
    let mut v = crate::vad::Vad::load(env, path)?;
    let probs = v.probabilities(&vec![0.0; 16_000 / 2])?;
    if probs.is_empty() || probs.iter().any(|p| !p.is_finite() || *p < 0.0 || *p > 1.0) {
        bail!("output is not a probability");
    }
    Ok(())
}

pub fn pretty_size(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1} GB", bytes as f64 / (1u64 << 30) as f64)
    } else {
        format!("{:.0} MB", bytes as f64 / (1u64 << 20) as f64)
    }
}

/// Short, honest limits of a model, for the Models screen and `models list`.
pub fn limitations(arch: &str, variant: &str, max_audio_secs: Option<f32>, languages: &[String]) -> Vec<String> {
    let mut v = vec![];
    match arch {
        "transducer-tdt" => {
            v.push("Transcribes a finished utterance; live captions re-run it on the growing audio.".to_string());
            if let Some(s) = max_audio_secs {
                v.push(format!("Handles up to about {:.0} s of audio per call.", s));
            }
            match variant {
                "int8" => v.push("int8: small and fast, tiny accuracy loss versus fp32.".into()),
                "fp32" => v.push("fp32: most accurate, but several times bigger and slower to load.".into()),
                _ => {}
            }
            if languages.len() == 1 {
                v.push(format!("Single language ({}).", languages[0]));
            } else if languages.len() > 1 {
                v.push(format!("{} languages; the model detects the language itself.", languages.len()));
            }
            v.push("Output punctuation and casing come from the model, not this app.".into());
        }
        "silero-vad" => {
            v.push("Speech probability only: no speaker, music or language detection.".to_string());
            v.push("16 kHz audio in 512-sample (32 ms) chunks.".into());
        }
        _ => {}
    }
    v
}

// ---------------------------------------------------------------------------------------------
// CLI: voice-rs models ...
// ---------------------------------------------------------------------------------------------

fn mark(kind: Kind, id: &str, cfg: &Config, all: &[Installed]) -> &'static str {
    match cfg.get(kind) {
        Some(c) if c == id => "● active",
        None if all.first().is_some_and(|f| f.manifest.id == id) => "● active (default)",
        _ => "  installed",
    }
}

pub fn cli_list(env: &Environment, online: bool) -> Result<()> {
    let cfg = Config::load();
    println!("models folder: {}", models_dir().display());
    for kind in [Kind::Vad, Kind::Asr] {
        println!("\n{} models", kind.label());
        let all = installed(kind);
        if all.is_empty() {
            println!("  (none installed)");
        }
        for i in &all {
            let m = &i.manifest;
            println!("  {}  {}  {}{}  {}", mark(kind, &m.id, &cfg, &all), m.id, pretty_size(m.size), if m.variant.is_empty() { String::new() } else { format!(" {}", m.variant) }, m.license);
        }
        if online {
            match discover(kind, None) {
                Ok(c) => {
                    println!("  available on Hugging Face (compatible with this app):");
                    for c in c.iter().filter(|c| !all.iter().any(|i| i.manifest.id == c.id)) {
                        println!("    {}  {}{}  {}  {} downloads", c.id, pretty_size(c.size), if c.variant.is_empty() { String::new() } else { format!(" {}", c.variant) }, c.license, c.downloads);
                    }
                }
                Err(e) => println!("  (could not reach Hugging Face: {e:#})"),
            }
        }
    }
    let _ = env;
    Ok(())
}

/// `models pull <vad|asr> [id | hf-repo]`
pub fn cli_pull(env: &Environment, kind: Kind, what: Option<&str>) -> Result<()> {
    println!("asking Hugging Face for compatible {} models…", kind.label());
    let search = what.filter(|w| w.contains('/')); // a repo name narrows the search
    let cands = discover(kind, search)?;
    let c = match what {
        Some(w) => cands.iter().find(|c| c.id == w || c.repo == w || c.id.ends_with(&format!("{w}--int8"))).cloned(),
        None => None,
    };
    let c = match c {
        Some(c) => c,
        None if what.is_some() && !cands.is_empty() && what.is_some_and(|w| w.contains('/')) => {
            // a repo with several variants: take the first (int8 sorts first alphabetically)
            cands[0].clone()
        }
        None => {
            if cands.is_empty() {
                bail!("no compatible {} models found", kind.label());
            }
            println!("pick one:");
            for (i, c) in cands.iter().enumerate() {
                println!("  {}) {}  {}{}  {}  {} downloads", i + 1, c.repo, pretty_size(c.size), if c.variant.is_empty() { String::new() } else { format!(" {}", c.variant) }, c.license, c.downloads);
            }
            print!("number (Enter cancels): ");
            std::io::stdout().flush()?;
            let mut line = String::new();
            std::io::stdin().read_line(&mut line)?;
            let Some(n) = line.trim().parse::<usize>().ok().filter(|n| (1..=cands.len()).contains(n)) else {
                println!("cancelled");
                return Ok(());
            };
            cands[n - 1].clone()
        }
    };
    println!("downloading {} ({}) …", c.id, pretty_size(c.size));
    let mut last = 0u64;
    let m = install(&c, env, &mut |p| match p {
        Progress::Bytes { done, total, .. } => {
            if done - last.min(done) > 8 << 20 || done == total {
                last = done;
                print!("\r  {:>5.1}%  {} / {}   ", 100.0 * done as f64 / total.max(1) as f64, pretty_size(done), pretty_size(total));
                let _ = std::io::stdout().flush();
            }
        }
        Progress::Verifying(f) => {
            print!("\r  verifying {f}…                    ");
            let _ = std::io::stdout().flush();
        }
        Progress::Checking => println!("\n  checking the model…"),
    })?;
    println!("installed {} in {}", m.id, models_dir().join(kind.dir()).join(&m.id).display());
    println!("use it with: voice-rs models use {} {}", kind.dir(), m.id);
    Ok(())
}

/// `models use <vad|asr> <id>`
pub fn cli_use(kind: Kind, id: &str) -> Result<()> {
    if !installed(kind).iter().any(|i| i.manifest.id == id) {
        bail!("{id:?} is not installed; see `voice-rs models list`");
    }
    let mut cfg = Config::load();
    cfg.set(kind, id);
    cfg.save()?;
    println!("{} model is now {id} (takes effect the next time the app starts)", kind.label());
    Ok(())
}

pub fn parse_kind(s: &str) -> Result<Kind> {
    match s {
        "vad" => Ok(Kind::Vad),
        "asr" => Ok(Kind::Asr),
        _ => bail!("expected `vad` or `asr`, got {s:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn repo(id: &str, files: &[&str]) -> RepoInfo {
        RepoInfo {
            id: id.into(),
            downloads: 10,
            likes: 1,
            tags: vec!["license:cc-by-4.0".into(), "en".into(), "de".into(), "onnx".into()],
            files: files.iter().map(|n| RemoteFile { name: n.to_string(), size: 100, sha256: None }).collect(),
        }
    }

    const PARAKEET: &[&str] = &[
        "config.json", "decoder_joint-model.int8.onnx", "decoder_joint-model.onnx", "encoder-model.int8.onnx",
        "encoder-model.onnx", "encoder-model.onnx.data", "nemo128.onnx", "vocab.txt",
    ];

    #[test]
    fn tdt_repo_gives_int8_and_fp32_candidates() {
        let r = repo("a/parakeet", PARAKEET);
        let cfg = json!({"model_type": "nemo-conformer-tdt", "features_size": 128, "max_audio_samples": 6399999});
        assert!(asr_prefilter(&r));
        let c = classify_asr(&r, &cfg);
        assert_eq!(c.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["a__parakeet--int8", "a__parakeet--fp32"]);
        assert_eq!(c[0].roles["enc"], "encoder-model.int8.onnx");
        assert!(c[1].files.iter().any(|f| f.name == "encoder-model.onnx.data"), "fp32 needs its side file");
        assert!(!c[0].files.iter().any(|f| f.name.ends_with(".data")));
        assert_eq!(c[0].languages, ["en", "de"]);
        assert_eq!(c[0].license, "cc-by-4.0");
        assert!((c[0].max_audio_secs.unwrap() - 400.0).abs() < 0.1);
    }

    #[test]
    fn rnnt_ctc_and_80_bin_models_are_rejected() {
        let r = repo("a/rnnt", PARAKEET);
        for cfg in [
            json!({"model_type": "nemo-conformer-rnnt", "features_size": 80}),
            json!({"model_type": "nemo-conformer-tdt", "features_size": 80}),
            json!({"model_type": "nemo-conformer-ctc", "features_size": 128}),
            json!({}),
        ] {
            assert!(classify_asr(&r, &cfg).is_empty(), "{cfg}");
        }
    }

    #[test]
    fn a_variant_missing_a_file_is_skipped() {
        let r = repo("a/p", &["config.json", "decoder_joint-model.int8.onnx", "encoder-model.int8.onnx", "nemo128.onnx", "vocab.txt"]);
        let c = classify_asr(&r, &json!({"model_type": "nemo-conformer-tdt", "features_size": 128}));
        assert_eq!(c.len(), 1);
        assert_eq!(c[0].variant, "int8");
    }

    #[test]
    fn unrelated_repos_fail_the_prefilter() {
        assert!(!asr_prefilter(&repo("a/whisper", &["model.onnx", "tokens.txt"])));
        assert!(!vad_prefilter(&repo("a/ten-vad", &["model.onnx"])));
        assert!(vad_prefilter(&repo("a/silero", &["silero_vad.onnx", "silero_vad_16k_op15.onnx"])));
    }

    #[test]
    fn silero_candidate_uses_the_plain_model_file() {
        let c = classify_vad(&repo("istupakov/silero-vad-onnx", &["silero_vad.onnx", "config.json"])).unwrap();
        assert_eq!(c.id, "istupakov__silero-vad-onnx");
        assert_eq!(c.roles["model"], "silero_vad.onnx");
        assert_eq!(c.files.len(), 1);
    }

    #[test]
    fn repo_info_parses_hub_json_with_blobs() {
        let v = json!({"id": "x/y", "downloads": 5, "likes": 2, "tags": ["license:mit"],
            "siblings": [{"rfilename": "a.onnx", "size": 7, "lfs": {"sha256": "abc", "size": 9}}, {"rfilename": "b.txt", "size": 3}]});
        let r = RepoInfo::from_json(&v).unwrap();
        assert_eq!(r.files[0], RemoteFile { name: "a.onnx".into(), size: 9, sha256: Some("abc".into()) });
        assert_eq!(r.files[1].size, 3);
        assert_eq!(r.license(), "mit");
    }

    #[test]
    fn config_round_trips_and_picks_per_kind() {
        let mut c = Config::default();
        c.set(Kind::Asr, "x");
        assert_eq!(c.get(Kind::Asr), Some("x"));
        assert_eq!(c.get(Kind::Vad), None);
        let back: Config = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!(back, c);
    }

    #[test]
    fn url_encoding_escapes_spaces_and_slashes() {
        assert_eq!(url_encode("a b/c"), "a%20b%2Fc");
    }

    #[test]
    fn limitations_mention_the_real_limits() {
        let l = limitations("transducer-tdt", "int8", Some(400.0), &["en".into()]).join(" ");
        assert!(l.contains("400 s") && l.contains("Single language") && l.contains("int8"));
    }
}
