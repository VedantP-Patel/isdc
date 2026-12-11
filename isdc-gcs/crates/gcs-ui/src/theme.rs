//! Impeccable Operate-mode OLED-dark color tokens & typography styling.

use egui::{Color32, Rounding, Stroke, Style, Visuals};

pub const BG_CANVAS: Color32 = Color32::from_rgb(11, 15, 20);      // #0B0F14
pub const BG_PANEL: Color32 = Color32::from_rgb(18, 24, 33);       // #121821
pub const BG_ELEVATED: Color32 = Color32::from_rgb(26, 34, 46);    // #1A222E
pub const BORDER_HAIRLINE: Color32 = Color32::from_rgb(34, 43, 56);// #222B38

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(232, 238, 245);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(142, 156, 174);

pub const SEMANTIC_SAFE: Color32 = Color32::from_rgb(16, 185, 129);    // #10B981
pub const SEMANTIC_WARN: Color32 = Color32::from_rgb(245, 158, 11);    // #F59E0B
pub const SEMANTIC_CRIT: Color32 = Color32::from_rgb(239, 68, 68);     // #EF4444
pub const SEMANTIC_MESH: Color32 = Color32::from_rgb(56, 189, 248);    // #38BDF8
pub const SEMANTIC_TARGET: Color32 = Color32::from_rgb(34, 211, 238);  // #22D3EE

pub fn apply_tactical_theme(ctx: &egui::Context) {
    let mut visuals = Visuals::dark();
    visuals.window_fill = BG_PANEL;
    visuals.panel_fill = BG_CANVAS;
    visuals.extreme_bg_color = BG_CANVAS;
    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_HAIRLINE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_fill = BG_ELEVATED;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER_HAIRLINE);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(35, 47, 64);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, SEMANTIC_MESH);
    visuals.widgets.active.bg_fill = Color32::from_rgb(24, 58, 84);
    visuals.window_rounding = Rounding::same(4.0);

    let mut style: Style = (*ctx.style()).clone();
    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.window_margin = egui::Margin::same(10.0);
    ctx.set_style(style);
}
