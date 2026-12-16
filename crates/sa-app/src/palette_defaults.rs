//! Options ▸ Default palette (U-35): the palette a newly opened sonogram window and a newly
//! opened VMW raster start with. The app sets both from the settings (or `--palette` /
//! `--vmw-palette` for one run); [`crate::sonogram_view::SonogramView::new`] and
//! [`crate::vmw_view::VmwPanel::new`] read them. A palette inherited from the source window
//! (U-19) or restored from a session replaces the default afterwards, so the default only
//! applies to windows that have neither. Per thread, as the cursor marks (U-34): the UI runs
//! on one thread, and parallel tests do not see each other's choice.

use std::cell::Cell;

use sa_render::Palette;

thread_local! {
    static SONO: Cell<Palette> = const { Cell::new(Palette::Sa) };
    static VMW: Cell<Option<Palette>> = const { Cell::new(None) };
}

/// Set the default palette of new sonogram windows.
pub fn set_sonogram(p: Palette) {
    SONO.with(|c| c.set(p));
}

/// The default palette of new sonogram windows (SA unless set).
pub fn sonogram() -> Palette {
    SONO.with(Cell::get)
}

/// Set the default palette of new VMW rasters; `None`: Auto (SA), the V-14 rule (SA red,
/// SA violet on a Hz source).
pub fn set_vmw(p: Option<Palette>) {
    VMW.with(|c| c.set(p));
}

/// The default palette of new VMW rasters (`None`: Auto (SA), V-14).
pub fn vmw() -> Option<Palette> {
    VMW.with(Cell::get)
}

/// Menu label of a VMW default (`None`: Auto (SA)).
pub fn vmw_label(p: Option<Palette>) -> &'static str {
    p.map_or("Auto (SA)", Palette::name)
}

/// Parse a `--vmw-palette` value: `auto` or a palette name ([`Palette::parse`]).
pub fn parse_vmw(s: &str) -> Option<Option<Palette>> {
    if s.eq_ignore_ascii_case("auto") || s.eq_ignore_ascii_case("auto (sa)") {
        Some(None)
    } else {
        Palette::parse(s).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_per_thread_and_parse() {
        assert_eq!((sonogram(), vmw()), (Palette::Sa, None));
        set_sonogram(Palette::Bipolar);
        set_vmw(Some(Palette::Viridis));
        assert_eq!(
            (sonogram(), vmw()),
            (Palette::Bipolar, Some(Palette::Viridis))
        );
        std::thread::spawn(|| assert_eq!((sonogram(), vmw()), (Palette::Sa, None)))
            .join()
            .unwrap();
        set_sonogram(Palette::Sa);
        set_vmw(None);
        assert_eq!(parse_vmw("AUTO"), Some(None));
        assert_eq!(parse_vmw("bipolar"), Some(Some(Palette::Bipolar)));
        assert_eq!(parse_vmw("sa-violet"), Some(Some(Palette::SaVmwPhase)));
        assert_eq!(parse_vmw("sepia"), None);
        assert_eq!(vmw_label(None), "Auto (SA)");
        assert_eq!(vmw_label(Some(Palette::Bipolar)), "Bipolar (blue–red)");
    }
}
