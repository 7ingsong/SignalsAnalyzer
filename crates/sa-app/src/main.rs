//! Signals Analyzer desktop application.

mod app;
mod loader;
mod overview;

fn main() -> eframe::Result {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Signals Analyzer")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([640.0, 400.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "Signals Analyzer",
        options,
        Box::new(|cc| Ok(Box::new(app::SaApp::new(cc)))),
    )
}
