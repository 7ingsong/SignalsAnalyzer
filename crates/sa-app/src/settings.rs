//! Options remembered between runs (`settings.json` in the configuration directory): how new
//! windows open and whether windows are coloured by source file (G-10). Unknown or missing
//! fields take their defaults, so older and newer files both load.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The remembered options.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Options ▸ New windows: Maximized (`true`, the default) or Cascaded.
    pub new_windows_maximized: bool,
    /// Options ▸ Colour windows by file (G-10).
    pub file_colors: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            new_windows_maximized: true,
            file_colors: true,
        }
    }
}

/// The program's configuration directory (macOS: `~/Library/Application Support/Signals
/// Analyzer`, Windows: `%APPDATA%\Signals Analyzer`, else `$XDG_CONFIG_HOME/signals-analyzer`
/// or `~/.config/signals-analyzer`).
pub fn config_dir() -> Option<PathBuf> {
    if cfg!(target_os = "macos") {
        std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join("Library/Application Support/Signals Analyzer"))
    } else if cfg!(windows) {
        std::env::var_os("APPDATA").map(|a| PathBuf::from(a).join("Signals Analyzer"))
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
            .map(|c| c.join("signals-analyzer"))
    }
}

fn settings_file() -> Option<PathBuf> {
    config_dir().map(|d| d.join("settings.json"))
}

impl Settings {
    /// The remembered options (defaults if there are none or the file is broken).
    pub fn load() -> Settings {
        settings_file()
            .map(|f| Settings::load_from(&f))
            .unwrap_or_default()
    }

    /// The options in `path` (defaults if missing or broken).
    pub fn load_from(path: &Path) -> Settings {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    /// Remember the options (errors are ignored: the options then apply to this run only).
    pub fn save(&self) {
        if let Some(f) = settings_file() {
            let _ = self.save_to(&f);
        }
    }

    /// Write the options to `path`, creating its directory. Atomic: written to a temporary
    /// file next to it and renamed, so a crash never leaves a half-written file.
    pub fn save_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        let tmp = path.with_extension(format!("json.tmp{}", std::process::id()));
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, path).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_defaults() {
        let dir = std::env::temp_dir().join(format!("sa-settings-{}", std::process::id()));
        let f = dir.join("sub").join("settings.json");
        assert_eq!(Settings::load_from(&f), Settings::default());
        let s = Settings {
            new_windows_maximized: false,
            file_colors: false,
        };
        s.save_to(&f).unwrap();
        assert_eq!(Settings::load_from(&f), s);
        // Saving again replaces the file; no temporary file is left behind.
        s.save_to(&f).unwrap();
        let names: Vec<_> = std::fs::read_dir(f.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, vec![std::ffi::OsString::from("settings.json")]);
        // Missing fields take their defaults, unknown ones are ignored; broken files too.
        std::fs::write(&f, r#"{"file_colors": false, "future": 1}"#).unwrap();
        assert_eq!(
            Settings::load_from(&f),
            Settings {
                new_windows_maximized: true,
                file_colors: false
            }
        );
        std::fs::write(&f, "not json").unwrap();
        assert_eq!(Settings::load_from(&f), Settings::default());
        let _ = std::fs::remove_dir_all(&dir);
        assert!(Settings::default().new_windows_maximized);
    }
}
