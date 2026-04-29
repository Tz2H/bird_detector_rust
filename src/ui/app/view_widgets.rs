use eframe::egui;

pub(super) fn section_card(
    ui: &mut egui::Ui,
    title: &str,
    add_contents: impl FnOnce(&mut egui::Ui),
) {
    egui::Frame::new()
        .fill(egui::Color32::from_rgb(252, 254, 255))
        .stroke(egui::Stroke::new(
            1.0,
            egui::Color32::from_rgb(205, 217, 230),
        ))
        .corner_radius(12)
        .inner_margin(egui::Margin::symmetric(12, 10))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new(title)
                    .strong()
                    .size(15.0)
                    .color(egui::Color32::from_rgb(36, 54, 74)),
            );
            ui.add_space(8.0);
            add_contents(ui);
        });
    ui.add_space(10.0);
}

pub(super) fn metric_row(ui: &mut egui::Ui, label: &str, value: String) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).color(egui::Color32::from_rgb(82, 101, 121)));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(value)
                    .monospace()
                    .strong()
                    .color(egui::Color32::from_rgb(36, 54, 73)),
            );
        });
    });
}

pub(super) fn status_chip(
    ui: &mut egui::Ui,
    label: &str,
    value: String,
    background: egui::Color32,
    foreground: egui::Color32,
) {
    egui::Frame::new()
        .fill(background)
        .stroke(egui::Stroke::new(1.0, background.gamma_multiply(0.85)))
        .corner_radius(255)
        .inner_margin(egui::Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(label)
                        .size(11.0)
                        .color(foreground.gamma_multiply(0.85)),
                );
                ui.label(
                    egui::RichText::new(value)
                        .size(12.5)
                        .strong()
                        .color(foreground),
                );
            });
        });
}
