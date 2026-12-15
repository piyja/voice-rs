//! Local transcription history in a SQLite database.
//!
//! One row per finished dictation. The file lives in the platform's per-user data directory
//! (override with `--db <path>` or the VOICE_RS_DB environment variable):
//!   macOS    ~/Library/Application Support/voice-rs/history.db
//!   Linux    $XDG_DATA_HOME/voice-rs/history.db  (default ~/.local/share/voice-rs/history.db)
//!   Windows  %APPDATA%\voice-rs\history.db
//! Inspect it with any SQLite tool:  sqlite3 <path> 'select * from entries order by id desc limit 5'

use anyhow::{Context, Result};
use rusqlite::{params, Connection};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub id: i64,
    /// Unix time in seconds (UTC).
    pub created_at: i64,
    pub text: String,
    pub audio_secs: f32,
    pub infer_secs: f32,
    /// WAV file of the recording (16 kHz mono), if it was saved.
    pub audio_path: Option<String>,
}

pub struct History {
    conn: Connection,
    /// Folder for saved recordings (`recordings/` next to the database). None for in-memory test DBs.
    audio_dir: Option<PathBuf>,
}

/// The per-user data folder this app uses (macOS: ~/Library/Application Support/voice-rs).
pub fn data_dir() -> PathBuf {
    let home = || std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    let base = if cfg!(target_os = "macos") {
        home().join("Library/Application Support")
    } else if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(home)
    } else {
        std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".local/share"))
    };
    base.join("voice-rs")
}

/// Where the database lives unless told otherwise.
pub fn default_path() -> PathBuf {
    if let Some(p) = std::env::var_os("VOICE_RS_DB") {
        return PathBuf::from(p);
    }
    data_dir().join("history.db")
}

impl History {
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        }
        let conn = Connection::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut h = Self::init(conn)?;
        h.audio_dir = path.parent().map(|d| d.join("recordings"));
        Ok(h)
    }

    /// Write the recording as a 16 kHz mono 16-bit WAV. `last.wav` is always overwritten with the
    /// newest recording (even if no speech was found); `keep` also keeps a permanent timestamped copy.
    pub fn save_audio(&self, pcm: &[f32], keep: bool) -> Option<PathBuf> {
        let dir = self.audio_dir.as_ref()?;
        std::fs::create_dir_all(dir).ok()?;
        let name = if keep {
            let now = chrono::Local::now().format("%Y%m%d-%H%M%S-%3f");
            format!("{now}.wav")
        } else {
            "last.wav".to_string()
        };
        let path = dir.join(name);
        write_wav(&path, pcm).ok()?;
        if keep {
            let _ = write_wav(&dir.join("last.wav"), pcm);
        }
        Some(path)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS entries (
                 id         INTEGER PRIMARY KEY AUTOINCREMENT,
                 created_at INTEGER NOT NULL,
                 text       TEXT    NOT NULL,
                 audio_secs REAL    NOT NULL,
                 infer_secs REAL    NOT NULL
             );
             CREATE INDEX IF NOT EXISTS entries_created ON entries(created_at);",
        )?;
        // Migration: databases created before audio saving have no audio_path column.
        let has: bool = conn
            .prepare("SELECT 1 FROM pragma_table_info('entries') WHERE name = 'audio_path'")?
            .exists([])?;
        if !has {
            conn.execute("ALTER TABLE entries ADD COLUMN audio_path TEXT", [])?;
        }
        Ok(Self { conn, audio_dir: None })
    }

    pub fn add(&self, text: &str, audio_secs: f32, infer_secs: f32, audio_path: Option<&Path>) -> Result<i64> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
        self.conn.execute(
            "INSERT INTO entries (created_at, text, audio_secs, infer_secs, audio_path) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![now, text, audio_secs, infer_secs, audio_path.map(|p| p.to_string_lossy().into_owned())],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    /// The newest `limit` entries matching `query` (all if None), returned oldest first.
    pub fn recent(&self, limit: usize, query: Option<&str>) -> Result<Vec<Entry>> {
        let pattern = query.map(|q| {
            // Escape LIKE wildcards so the search is a plain substring match.
            let esc = q.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_");
            format!("%{esc}%")
        });
        let mut stmt = self.conn.prepare(
            "SELECT id, created_at, text, audio_secs, infer_secs, audio_path FROM entries
             WHERE (?1 IS NULL OR text LIKE ?1 ESCAPE '\\')
             ORDER BY id DESC LIMIT ?2",
        )?;
        let mut rows: Vec<Entry> = stmt
            .query_map(params![pattern, limit as i64], |r| {
                Ok(Entry {
                    id: r.get(0)?,
                    created_at: r.get(1)?,
                    text: r.get(2)?,
                    audio_secs: r.get(3)?,
                    infer_secs: r.get(4)?,
                    audio_path: r.get(5)?,
                })
            })?
            .collect::<std::result::Result<_, _>>()?;
        rows.reverse();
        Ok(rows)
    }
}

fn write_wav(path: &Path, samples: &[f32]) -> Result<()> {
    let spec = hound::WavSpec { channels: 1, sample_rate: 16_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    w.finalize()?;
    Ok(())
}

/// `voice-rs history play <id>`: play a saved recording (macOS `afplay`, Linux `aplay`).
pub fn play(db: &Path, id: i64) -> Result<()> {
    let h = History::open(db)?;
    let e = h.recent(usize::MAX >> 1, None)?.into_iter().find(|e| e.id == id).context("no entry with that id")?;
    let path = e.audio_path.context("that entry has no saved audio")?;
    let player = if cfg!(target_os = "macos") { "afplay" } else { "aplay" };
    println!("playing {path}");
    std::process::Command::new(player).arg(&path).status().with_context(|| format!("running {player}"))?;
    Ok(())
}

/// `voice-rs history [--limit N] [--search text]`
pub fn print(db: &Path, limit: usize, query: Option<&str>) -> Result<()> {
    let h = History::open(db)?;
    let entries = h.recent(limit, query)?;
    if entries.is_empty() {
        println!("(no history in {})", db.display());
    }
    for e in entries {
        let when = chrono::DateTime::from_timestamp(e.created_at, 0)
            .map(|t| t.with_timezone(&chrono::Local).format("%Y-%m-%d %H:%M:%S").to_string())
            .unwrap_or_default();
        let mark = if e.audio_path.is_some() { "♪" } else { " " };
        println!("#{:<4} {when}  ({:.1}s) {mark} {}", e.id, e.audio_secs, e.text);
        if let Some(p) = &e.audio_path {
            println!("        {p}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem() -> History {
        History::init(Connection::open_in_memory().unwrap()).unwrap()
    }

    #[test]
    fn add_then_read_back_oldest_first() {
        let h = mem();
        h.add("first", 1.0, 0.1, None).unwrap();
        h.add("second", 2.0, 0.2, None).unwrap();
        let all = h.recent(10, None).unwrap();
        assert_eq!(all.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(), ["first", "second"]);
        assert_eq!(all[1].audio_secs, 2.0);
    }

    #[test]
    fn limit_keeps_the_newest() {
        let h = mem();
        for i in 0..5 {
            h.add(&format!("n{i}"), 1.0, 0.1, None).unwrap();
        }
        let got = h.recent(2, None).unwrap();
        assert_eq!(got.iter().map(|e| e.text.as_str()).collect::<Vec<_>>(), ["n3", "n4"]);
    }

    #[test]
    fn search_is_a_plain_substring_match() {
        let h = mem();
        h.add("buy milk", 1.0, 0.1, None).unwrap();
        h.add("100% done", 1.0, 0.1, None).unwrap();
        assert_eq!(h.recent(10, Some("milk")).unwrap().len(), 1);
        assert_eq!(h.recent(10, Some("%")).unwrap().len(), 1); // wildcard is not special
        assert_eq!(h.recent(10, Some("zzz")).unwrap().len(), 0);
    }

    #[test]
    fn survives_reopening_the_file() {
        let path = std::env::temp_dir().join(format!("voice-rs-test-{}.db", std::process::id()));
        let _ = std::fs::remove_file(&path);
        History::open(&path).unwrap().add("kept", 1.0, 0.1, None).unwrap();
        let again = History::open(&path).unwrap();
        assert_eq!(again.recent(10, None).unwrap()[0].text, "kept");
        let _ = std::fs::remove_file(&path);
    }
}
