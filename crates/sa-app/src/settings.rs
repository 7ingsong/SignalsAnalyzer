//! Options remembered between runs (`settings.json` in the configuration directory): how new
//! windows open and whether windows are coloured by source file (G-10), the theme and the
//! bright toolbar icons (U-12), markers that stay on screen when scrolling (U-13), Info by
//! default, Show scales (U-21), Cursor marks (U-34), Default palette (U-35),
//! Help ▸ Show tooltips (U-36), the busy indicator and its sound (U-38), Drag to change values
//! (U-39), the last used filter rows of the WF window
//! and of the FSK dem (U-32), the Open Recent list (U-31), the order of the Open file list
//! (U-40). Unknown or missing fields take their defaults, so
//! older and newer files both load.

use std::path::{Path, PathBuf};

use eframe::egui;
use serde::{Deserialize, Serialize};

/// Options ▸ Theme (U-12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeChoice {
    /// Always light.
    Light,
    /// Always dark.
    Dark,
    /// Follow the system's light / dark setting (the default; also any unknown name, so a
    /// newer file's choice does not reset the other options).
    #[default]
    #[serde(other)]
    System,
}

impl ThemeChoice {
    /// Every choice in menu order with its label.
    pub const ALL: [(ThemeChoice, &'static str); 3] = [
        (ThemeChoice::System, "System"),
        (ThemeChoice::Light, "Light"),
        (ThemeChoice::Dark, "Dark"),
    ];

    /// The egui theme preference of this choice.
    pub fn preference(self) -> egui::ThemePreference {
        match self {
            ThemeChoice::System => egui::ThemePreference::System,
            ThemeChoice::Light => egui::ThemePreference::Light,
            ThemeChoice::Dark => egui::ThemePreference::Dark,
        }
    }
}

/// The remembered options.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Options ▸ New windows: Maximized (`true`, the default) or Cascaded.
    pub new_windows_maximized: bool,
    /// Options ▸ Colour windows by file (G-10).
    pub file_colors: bool,
    /// Options ▸ Theme (U-12).
    pub theme: ThemeChoice,
    /// Options ▸ Bright icons (U-12): brighter toolbar buttons.
    pub bright_icons: bool,
    /// Options ▸ Markers stay on screen when scrolling (U-13, SA's behaviour; on by default,
    /// also for a file written before U-13): panning the time axis keeps the V markers at
    /// their screen place. Off: they keep their times and ride with the signal.
    pub markers_on_screen: bool,
    /// Options ▸ Info by default: the Info overlay is on in new sonogram, Harmonics and WF
    /// windows. Off by default, also for a file written before this option.
    pub info_default: bool,
    /// Options ▸ Show scales (U-21): X / Y scales in the WF and ACF / CCF windows. On by
    /// default, also for a file written before this option.
    pub show_scales: bool,
    /// Options ▸ Show annotations (F-11): SigMF annotations drawn on the sonogram and
    /// spectrum. On by default, also for a file written before this option.
    pub show_annotations: bool,
    /// Options ▸ Cursor marks (U-34): Normal (the small plain triangles, the default, also
    /// for a file written before this option or with an unknown value) or Large.
    #[serde(deserialize_with = "lenient")]
    pub cursor_marks: crate::marker_tri::MarkSize,
    /// Options ▸ Default palette ▸ Sonogram (U-35): the palette of new sonogram windows
    /// without an inherited (U-19) or saved one. SA by default, also for a file written
    /// before this option or with an unknown name.
    #[serde(deserialize_with = "lenient")]
    pub sonogram_palette: sa_render::Palette,
    /// Options ▸ Default palette ▸ VMW (U-35): the palette of new VMW rasters; `None` (the
    /// default, also for an unknown name) is Auto (SA), the V-14 rule.
    #[serde(deserialize_with = "lenient")]
    pub vmw_palette: Option<sa_render::Palette>,
    /// Help ▸ Show tooltips (U-36, GitHub #37): hover tooltips everywhere. Off by default,
    /// also for a file written before this option or with a value that is not a boolean.
    #[serde(deserialize_with = "lenient")]
    pub show_tooltips: bool,
    /// Options ▸ Busy indicator / Sound when a long job finishes and the panel's collapsed
    /// state (U-38, GitHub #38). Indicator and sound off by default; each broken field takes
    /// its default.
    #[serde(deserialize_with = "lenient")]
    pub busy: crate::busy::BusyOptions,
    /// Options ▸ Drag to change values (U-39, GitHub #47): a pointer drag changes the numeric
    /// controls. On by default, also for a file written before this option or with a value
    /// that is not a boolean.
    #[serde(deserialize_with = "lenient_true")]
    pub drag_values: bool,
    /// The last used filter row of the WF window (U-32: LPF / RRC, values, α, cycles); `None`
    /// until one is used (new windows copy Br). A broken value is dropped (not the file).
    #[serde(deserialize_with = "lenient")]
    pub wf_filter: Option<crate::wave_view::WfFilterMemory>,
    /// The last input filter group of the FSK dem set by hand (U-32); `None` until one is set.
    #[serde(deserialize_with = "lenient")]
    pub fsk_filter: Option<crate::fsk_view::FskFilterMemory>,
    /// The last state of the WF window's `Sum` checkbox (W-10, GitHub #42): new WaveForm
    /// windows open with it. Off by default, also for a file written before this option or
    /// with a value that is not a boolean.
    #[serde(deserialize_with = "lenient")]
    pub wf_sum: bool,
    /// File ▸ Open Recent (U-31): the last files and sessions opened, most recent first.
    #[serde(deserialize_with = "lenient")]
    pub recent: crate::recent::RecentFiles,
    /// The order of the Open file list (U-40, GitHub #48): the column and direction last
    /// chosen by a click on a header. Name ascending by default, also for a file written
    /// before this option or with a broken value.
    #[serde(deserialize_with = "lenient")]
    pub explorer_sort: crate::explorer::ListSort,
}

/// A field that falls back to its default when its value does not parse (a hand-edited or
/// newer file), instead of failing the whole file and resetting every option.
fn lenient<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned + Default,
{
    let v = serde_json::Value::deserialize(d)?;
    Ok(T::deserialize(v).unwrap_or_default())
}

/// A boolean that is `true` when its value is not a boolean.
fn lenient_true<'de, D>(d: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = serde_json::Value::deserialize(d)?;
    Ok(v.as_bool().unwrap_or(true))
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            new_windows_maximized: true,
            file_colors: true,
            theme: ThemeChoice::System,
            bright_icons: false,
            markers_on_screen: true,
            info_default: false,
            show_scales: true,
            show_annotations: true,
            cursor_marks: crate::marker_tri::MarkSize::Normal,
            sonogram_palette: sa_render::Palette::Sa,
            vmw_palette: None,
            show_tooltips: false,
            busy: crate::busy::BusyOptions::default(),
            drag_values: true,
            wf_filter: None,
            fsk_filter: None,
            wf_sum: false,
            recent: crate::recent::RecentFiles::default(),
            explorer_sort: crate::explorer::ListSort::default(),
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
            .and_then(|s| serde_json::from_str::<Settings>(&s).ok())
            .map(|mut s| {
                // The list may have been edited by hand: no duplicates, at most ten.
                s.recent = s.recent.sanitized();
                s
            })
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

    /// A broken filter memory or recent list drops only that field (U-32, U-31).
    #[test]
    fn broken_filter_memory_or_recent_list_keeps_the_other_options() {
        let dir = std::env::temp_dir().join(format!("sa-settings-lenient-{}", std::process::id()));
        let f = dir.join("settings.json");
        std::fs::create_dir_all(&dir).unwrap();
        for (field, bad) in [
            (
                "wf_filter",
                serde_json::json!({"filter": "sepia", "lpf_fc": "x"}),
            ),
            ("wf_filter", serde_json::json!(12)),
            ("fsk_filter", serde_json::json!({"rrc": "yes"})),
            ("fsk_filter", serde_json::json!([1, 2])),
            ("recent", serde_json::json!({"a": 1})),
            ("recent", serde_json::json!([1, 2])),
        ] {
            let mut json = serde_json::json!({
                "new_windows_maximized": false,
                "theme": "dark",
                "fsk_filter": {"rrc": true, "value": 600.0, "alpha": 0.25},
                "recent": ["/nowhere/a.wav"],
            });
            json[field] = bad;
            std::fs::write(&f, json.to_string()).unwrap();
            let s = Settings::load_from(&f);
            assert!(!s.new_windows_maximized, "{field}");
            assert_eq!(s.theme, ThemeChoice::Dark, "{field}");
            match field {
                "wf_filter" => assert_eq!(s.wf_filter, None),
                "fsk_filter" => assert_eq!(s.fsk_filter, None),
                _ => assert!(s.recent.is_empty()),
            }
            if field != "fsk_filter" {
                assert!(s.fsk_filter.is_some(), "{field}: the good field is kept");
            }
            if field != "recent" {
                assert!(!s.recent.is_empty(), "{field}: the good field is kept");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn round_trip_and_defaults() {
        let dir = std::env::temp_dir().join(format!("sa-settings-{}", std::process::id()));
        let f = dir.join("sub").join("settings.json");
        assert_eq!(Settings::load_from(&f), Settings::default());
        let s = Settings {
            new_windows_maximized: false,
            file_colors: false,
            theme: ThemeChoice::Dark,
            bright_icons: true,
            markers_on_screen: false,
            info_default: true,
            show_scales: false,
            show_annotations: false,
            cursor_marks: crate::marker_tri::MarkSize::Large,
            sonogram_palette: sa_render::Palette::Bipolar,
            vmw_palette: Some(sa_render::Palette::Viridis),
            show_tooltips: true,
            busy: crate::busy::BusyOptions {
                indicator: false,
                sound: false,
                collapsed: true,
            },
            explorer_sort: crate::explorer::ListSort {
                key: crate::explorer::SortKey::Date,
                descending: true,
            },
            drag_values: false,
            wf_filter: Some(crate::wave_view::WfFilterMemory {
                filter: crate::wave_view::WfFilter::Rrc,
                lpf_fc: 300.0,
                lpf_cycles: 3,
                rrc_br: 1200.0,
                rrc_alpha: 0.35,
            }),
            fsk_filter: Some(crate::fsk_view::FskFilterMemory {
                rrc: true,
                value: Some(600.0),
                alpha: 0.25,
            }),
            wf_sum: true,
            recent: crate::recent::RecentFiles::from_paths([
                PathBuf::from("/nowhere/b.wav"),
                PathBuf::from("/nowhere/a.sasession"),
            ]),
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
                file_colors: false,
                ..Settings::default()
            }
        );
        std::fs::write(&f, "not json").unwrap();
        assert_eq!(Settings::load_from(&f), Settings::default());
        let _ = std::fs::remove_dir_all(&dir);
        assert!(Settings::default().new_windows_maximized);
    }

    /// U-13: Markers stay on screen when scrolling defaults to on, also for a settings.json
    /// written before U-13; off is remembered.
    #[test]
    fn markers_on_screen_defaults_on_and_round_trips() {
        assert!(Settings::default().markers_on_screen);
        let dir = std::env::temp_dir().join(format!("sa-settings-u13-{}", std::process::id()));
        let f = dir.join("settings.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&f, r#"{"file_colors": false, "bright_icons": true}"#).unwrap();
        let old = Settings::load_from(&f);
        assert!(old.markers_on_screen, "older files load as on");
        assert!(!old.file_colors && old.bright_icons);
        for on in [false, true] {
            let s = Settings {
                markers_on_screen: on,
                ..Settings::default()
            };
            s.save_to(&f).unwrap();
            assert_eq!(Settings::load_from(&f), s);
        }
        let text = std::fs::read_to_string(&f).unwrap();
        assert!(text.contains(r#""markers_on_screen": true"#), "{text}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Info by default is off by default, also for a settings.json written before the
    /// option; on is remembered.
    #[test]
    fn info_default_off_and_round_trips() {
        assert!(!Settings::default().info_default);
        let dir = std::env::temp_dir().join(format!("sa-settings-info-{}", std::process::id()));
        let f = dir.join("settings.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &f,
            r#"{"file_colors": false, "markers_on_screen": false, "theme": "dark"}"#,
        )
        .unwrap();
        let old = Settings::load_from(&f);
        assert!(!old.info_default, "older files load as off");
        assert!(!old.file_colors && !old.markers_on_screen);
        assert_eq!(old.theme, ThemeChoice::Dark);
        for on in [true, false] {
            let s = Settings {
                info_default: on,
                ..Settings::default()
            };
            s.save_to(&f).unwrap();
            assert_eq!(Settings::load_from(&f), s);
            let text = std::fs::read_to_string(&f).unwrap();
            assert!(text.contains(&format!(r#""info_default": {on}"#)), "{text}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// U-21: Show scales is on by default, also for a settings.json written before the
    /// option; off is remembered.
    #[test]
    fn show_scales_defaults_on_and_round_trips() {
        assert!(Settings::default().show_scales);
        let dir = std::env::temp_dir().join(format!("sa-settings-u21-{}", std::process::id()));
        let f = dir.join("settings.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&f, r#"{"file_colors": false, "info_default": true}"#).unwrap();
        let old = Settings::load_from(&f);
        assert!(old.show_scales, "older files load as on");
        assert!(!old.file_colors && old.info_default);
        for on in [false, true] {
            let s = Settings {
                show_scales: on,
                ..Settings::default()
            };
            s.save_to(&f).unwrap();
            assert_eq!(Settings::load_from(&f), s);
            let text = std::fs::read_to_string(&f).unwrap();
            assert!(text.contains(&format!(r#""show_scales": {on}"#)), "{text}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// F-11: Show annotations is on by default (also for an older file) and off is remembered.
    #[test]
    fn show_annotations_defaults_on_and_round_trips() {
        assert!(Settings::default().show_annotations);
        let dir = std::env::temp_dir().join(format!("sa-settings-ann-{}", std::process::id()));
        let f = dir.join("settings.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&f, r#"{"show_scales": false}"#).unwrap();
        assert!(Settings::load_from(&f).show_annotations);
        let s = Settings {
            show_annotations: false,
            ..Settings::default()
        };
        s.save_to(&f).unwrap();
        assert!(!Settings::load_from(&f).show_annotations);
        let text = std::fs::read_to_string(&f).unwrap();
        assert!(text.contains(r#""show_annotations": false"#), "{text}");
    }

    /// U-35: the default palettes round-trip (every palette, Auto for the VMW); a file
    /// without them loads SA / Auto; a bad value falls back to the default and keeps the
    /// other options.
    #[test]
    fn default_palettes_round_trip_and_lenient() {
        use sa_render::Palette;
        let dir = std::env::temp_dir().join(format!("sa-settings-u35-{}", std::process::id()));
        let f = dir.join("settings.json");
        assert_eq!(
            (
                Settings::default().sonogram_palette,
                Settings::default().vmw_palette
            ),
            (Palette::Sa, None)
        );
        for p in Palette::ALL {
            for v in [None, Some(p)] {
                let s = Settings {
                    sonogram_palette: p,
                    vmw_palette: v,
                    ..Settings::default()
                };
                s.save_to(&f).unwrap();
                assert_eq!(Settings::load_from(&f), s, "{p:?} {v:?}");
            }
        }
        let text = std::fs::read_to_string(&f).unwrap();
        assert!(text.contains(r#""vmw_palette": "Bipolar""#), "{text}");
        std::fs::write(&f, r#"{"show_scales": false}"#).unwrap();
        let old = Settings::load_from(&f);
        assert_eq!((old.sonogram_palette, old.vmw_palette), (Palette::Sa, None));
        for bad in [r#""Sepia""#, "12", r#"{"a": 1}"#, "[1]", "true"] {
            std::fs::write(
                &f,
                format!(
                    r#"{{"show_scales": false, "theme": "dark", "sonogram_palette": {bad}, "vmw_palette": {bad}, "recent": ["/nowhere/a.wav"]}}"#
                ),
            )
            .unwrap();
            let s = Settings::load_from(&f);
            assert_eq!(
                (s.sonogram_palette, s.vmw_palette),
                (Palette::Sa, None),
                "{bad}"
            );
            assert!(!s.show_scales && s.theme == ThemeChoice::Dark, "{bad}");
            assert!(!s.recent.is_empty(), "{bad}");
        }
        std::fs::write(
            &f,
            r#"{"vmw_palette": null, "sonogram_palette": "Inferno"}"#,
        )
        .unwrap();
        let s = Settings::load_from(&f);
        assert_eq!(
            (s.sonogram_palette, s.vmw_palette),
            (Palette::Inferno, None)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// U-12: theme and bright icons round-trip; a settings.json written before U-12 (without
    /// them) loads with System / off and keeps its other options.
    #[test]
    fn theme_and_bright_icons_round_trip() {
        let dir = std::env::temp_dir().join(format!("sa-settings-u12-{}", std::process::id()));
        let f = dir.join("settings.json");
        for (theme, _) in ThemeChoice::ALL {
            for bright_icons in [false, true] {
                let s = Settings {
                    theme,
                    bright_icons,
                    ..Settings::default()
                };
                s.save_to(&f).unwrap();
                assert_eq!(Settings::load_from(&f), s);
            }
        }
        let text = std::fs::read_to_string(&f).unwrap();
        assert!(text.contains(r#""theme": "dark""#), "{text}");
        std::fs::write(
            &f,
            r#"{"new_windows_maximized": false, "file_colors": false}"#,
        )
        .unwrap();
        let old = Settings::load_from(&f);
        assert_eq!(old.theme, ThemeChoice::System);
        assert!(!old.bright_icons);
        assert!(!old.new_windows_maximized && !old.file_colors);
        // A theme name of a newer version falls back to System; the other options stay.
        std::fs::write(&f, r#"{"theme": "sepia", "bright_icons": true}"#).unwrap();
        let newer = Settings::load_from(&f);
        assert_eq!(newer.theme, ThemeChoice::System);
        assert!(newer.bright_icons);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            ThemeChoice::Light.preference(),
            egui::ThemePreference::Light
        );
    }

    /// U-36 (GitHub #37): Show tooltips round-trips; off for a fresh install, a file written
    /// before the option and a bad value (which keeps the other options).
    #[test]
    fn show_tooltips_round_trip_default_off() {
        let dir = std::env::temp_dir().join(format!("sa-settings-u36-{}", std::process::id()));
        let f = dir.join("settings.json");
        assert!(!Settings::default().show_tooltips);
        for on in [true, false] {
            let s = Settings {
                show_tooltips: on,
                ..Settings::default()
            };
            s.save_to(&f).unwrap();
            assert_eq!(Settings::load_from(&f), s);
            let text = std::fs::read_to_string(&f).unwrap();
            assert!(
                text.contains(&format!(r#""show_tooltips": {on}"#)),
                "{text}"
            );
        }
        std::fs::write(&f, r#"{"show_scales": false}"#).unwrap();
        let old = Settings::load_from(&f);
        assert!(!old.show_tooltips && !old.show_scales);
        std::fs::write(&f, r#"{"show_scales": false, "show_tooltips": "yes"}"#).unwrap();
        let bad = Settings::load_from(&f);
        assert!(!bad.show_tooltips && !bad.show_scales);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// U-39 (GitHub #47): Drag to change values round-trips; on for a fresh install, a file
    /// written before the option and a bad value (which keeps the other options).
    #[test]
    fn drag_values_round_trip_default_on() {
        let dir = std::env::temp_dir().join(format!("sa-settings-u39-{}", std::process::id()));
        let f = dir.join("settings.json");
        assert!(Settings::default().drag_values);
        for on in [false, true] {
            let s = Settings {
                drag_values: on,
                ..Settings::default()
            };
            s.save_to(&f).unwrap();
            assert_eq!(Settings::load_from(&f), s);
            let text = std::fs::read_to_string(&f).unwrap();
            assert!(text.contains(&format!(r#""drag_values": {on}"#)), "{text}");
        }
        std::fs::write(&f, r#"{"show_scales": false}"#).unwrap();
        let old = Settings::load_from(&f);
        assert!(old.drag_values && !old.show_scales);
        for bad in [r#""no""#, "0", "null"] {
            std::fs::write(
                &f,
                format!(r#"{{"show_scales": false, "drag_values": {bad}}}"#),
            )
            .unwrap();
            let s = Settings::load_from(&f);
            assert!(s.drag_values && !s.show_scales, "{bad}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// W-10 (GitHub #42): the WF `Sum` state round-trips; off for a fresh install, a file
    /// written before the option and a bad value (which keeps the other options).
    #[test]
    fn wf_sum_round_trip_default_off() {
        let dir = std::env::temp_dir().join(format!("sa-settings-w10-{}", std::process::id()));
        let f = dir.join("settings.json");
        assert!(!Settings::default().wf_sum);
        for on in [true, false] {
            let s = Settings {
                wf_sum: on,
                ..Settings::default()
            };
            s.save_to(&f).unwrap();
            assert_eq!(Settings::load_from(&f), s);
            let text = std::fs::read_to_string(&f).unwrap();
            assert!(text.contains(&format!(r#""wf_sum": {on}"#)), "{text}");
        }
        std::fs::write(&f, r#"{"show_scales": false}"#).unwrap();
        let old = Settings::load_from(&f);
        assert!(!old.wf_sum && !old.show_scales);
        std::fs::write(&f, r#"{"show_scales": false, "wf_sum": "on"}"#).unwrap();
        let bad = Settings::load_from(&f);
        assert!(!bad.wf_sum && !bad.show_scales);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// D-2: a settings file written while the FSK dem had a `Track` check box (`fsk_track`,
    /// now gone: the window works as SA's, without Br tracking) still loads with its other
    /// options, and saving it drops the field.
    #[test]
    fn old_fsk_track_field_is_ignored() {
        let dir = std::env::temp_dir().join(format!("sa-settings-d2-{}", std::process::id()));
        let f = dir.join("settings.json");
        std::fs::create_dir_all(&dir).unwrap();
        for v in ["true", "false", "1"] {
            std::fs::write(&f, format!(r#"{{"show_scales": false, "fsk_track": {v}}}"#)).unwrap();
            let s = Settings::load_from(&f);
            assert!(!s.show_scales, "fsk_track {v}: the other options are kept");
            s.save_to(&f).unwrap();
            let text = std::fs::read_to_string(&f).unwrap();
            assert!(!text.contains("fsk_track"), "{text}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// U-38 (GitHub #38): the busy options round-trip; off / off / expanded for a fresh
    /// install or a file written before them; a broken field takes its default (off) and keeps
    /// the others.
    #[test]
    fn busy_options_round_trip_and_defaults() {
        let dir = std::env::temp_dir().join(format!("sa-settings-u38-{}", std::process::id()));
        let f = dir.join("settings.json");
        let d = Settings::default().busy;
        assert!(!d.indicator && !d.sound && !d.collapsed);
        for (indicator, sound, collapsed) in [(true, true, false), (true, false, true)] {
            let s = Settings {
                busy: crate::busy::BusyOptions {
                    indicator,
                    sound,
                    collapsed,
                },
                ..Settings::default()
            };
            s.save_to(&f).unwrap();
            assert_eq!(Settings::load_from(&f), s);
        }
        std::fs::write(&f, r#"{"show_scales": false}"#).unwrap();
        let old = Settings::load_from(&f);
        assert_eq!(old.busy, d);
        assert!(!old.show_scales);
        std::fs::write(
            &f,
            r#"{"show_scales": false, "busy": {"indicator": 1, "sound": true}}"#,
        )
        .unwrap();
        let bad = Settings::load_from(&f);
        assert!(!bad.busy.indicator && bad.busy.sound && !bad.busy.collapsed);
        assert!(!bad.show_scales);
        std::fs::write(&f, r#"{"show_scales": false, "busy": "yes"}"#).unwrap();
        let bad = Settings::load_from(&f);
        assert_eq!(bad.busy, d);
        assert!(!bad.show_scales);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// U-40 (GitHub #48): the order of the Open file list round-trips; Name ascending for a
    /// fresh install, a file written before it, or a broken value (the other options kept).
    #[test]
    fn explorer_sort_round_trip_and_defaults() {
        use crate::explorer::{ListSort, SortKey};
        let dir = std::env::temp_dir().join(format!("sa-settings-u40-{}", std::process::id()));
        let f = dir.join("settings.json");
        let d = Settings::default().explorer_sort;
        assert_eq!(
            d,
            ListSort {
                key: SortKey::Name,
                descending: false
            }
        );
        for (key, descending) in [
            (SortKey::Date, true),
            (SortKey::Date, false),
            (SortKey::Size, true),
            (SortKey::Type, false),
            (SortKey::Name, true),
        ] {
            let s = Settings {
                explorer_sort: ListSort { key, descending },
                show_scales: false,
                ..Settings::default()
            };
            s.save_to(&f).unwrap();
            assert_eq!(Settings::load_from(&f), s, "{key:?} {descending}");
        }
        for text in [
            r#"{"show_scales": false}"#,
            r#"{"show_scales": false, "explorer_sort": "date"}"#,
            r#"{"show_scales": false, "explorer_sort": {"key": "colour", "descending": true}}"#,
            r#"{"show_scales": false, "explorer_sort": {"key": "date", "descending": "yes"}}"#,
        ] {
            std::fs::write(&f, text).unwrap();
            let s = Settings::load_from(&f);
            assert_eq!(s.explorer_sort, d, "{text}");
            assert!(!s.show_scales, "{text}: the other options are kept");
        }
        // A partial value keeps the field given.
        std::fs::write(&f, r#"{"explorer_sort": {"key": "size"}}"#).unwrap();
        assert_eq!(
            Settings::load_from(&f).explorer_sort,
            ListSort {
                key: SortKey::Size,
                descending: false
            }
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
