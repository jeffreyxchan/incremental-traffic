//! Compact contextual dialogue box opened when clicking an upgraded intersection.
//!
//! Designed with an extensible option list (`IntersectionDialogOption`) so future
//! upgrades (such as "2-lane roundabout") can live alongside `"Remove {upgrade}"`.

use macroquad::prelude::*;

use crate::intersection_menu::rule_accent_color;
use crate::road_graph::{NodeId, RoadGraph, TrafficRuleKind};

/// Actions selectable inside [`IntersectionDialog`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntersectionDialogAction {
    /// Downgrade the intersection back to a base All-Way Stop.
    RemoveUpgrade,
}

/// Single selectable option inside [`IntersectionDialog`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntersectionDialogOption {
    pub action: IntersectionDialogAction,
    pub label: &'static str,
}

/// Frame outcome produced by [`IntersectionDialog::update`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntersectionDialogOutcome {
    pub consumes_mouse: bool,
    pub consumed_escape: bool,
    pub selected_action: Option<(NodeId, IntersectionDialogAction)>,
    pub dismissed_by_outside_click: bool,
}

/// Screen-space layout metrics for [`IntersectionDialog`].
#[derive(Clone, Debug)]
pub struct IntersectionDialogLayout {
    pub panel: Rect,
    pub header: Rect,
    pub close_button: Rect,
    pub option_rects: Vec<Rect>,
}

impl IntersectionDialogLayout {
    pub fn compute(anchor_screen: Vec2, option_count: usize, sw: f32, sh: f32) -> Self {
        let w = 204.0f32;
        let header_h = 24.0f32;
        let pad = 6.0f32;
        let opt_h = 28.0f32;
        let opt_gap = 5.0f32;
        let count = option_count.max(1);
        let h = header_h + pad * 2.0 + (count as f32) * opt_h + ((count - 1) as f32) * opt_gap;

        let margin = 10.0f32;
        let preferred_x = if anchor_screen.x + 24.0 + w <= sw - margin {
            anchor_screen.x + 24.0
        } else {
            anchor_screen.x - 24.0 - w
        };
        let x = preferred_x.clamp(margin, (sw - w - margin).max(margin));
        let y = (anchor_screen.y - h * 0.5).clamp(margin, (sh - h - margin).max(margin));

        let panel = Rect::new(x, y, w, h);
        let header = Rect::new(x, y, w, header_h);
        let close_button = Rect::new(x + w - 21.0, y + 4.0, 16.0, 16.0);

        let mut option_rects = Vec::with_capacity(option_count);
        let mut opt_y = y + header_h + pad;
        for _ in 0..option_count {
            option_rects.push(Rect::new(x + pad, opt_y, w - pad * 2.0, opt_h));
            opt_y += opt_h + opt_gap;
        }

        Self {
            panel,
            header,
            close_button,
            option_rects,
        }
    }
}

/// Returns the options shown in [`IntersectionDialog`] for an intersection rule kind.
pub fn dialog_options_for_rule(kind: TrafficRuleKind) -> Vec<IntersectionDialogOption> {
    match kind {
        TrafficRuleKind::Roundabout => vec![IntersectionDialogOption {
            action: IntersectionDialogAction::RemoveUpgrade,
            label: "Remove roundabout",
        }],
        TrafficRuleKind::TrafficLight => vec![IntersectionDialogOption {
            action: IntersectionDialogAction::RemoveUpgrade,
            label: "Remove traffic light",
        }],
        TrafficRuleKind::Yield => vec![IntersectionDialogOption {
            action: IntersectionDialogAction::RemoveUpgrade,
            label: "Remove yield",
        }],
        TrafficRuleKind::StopSign => Vec::new(),
    }
}

/// Small floating card docked near an upgraded intersection.
#[derive(Clone, Debug, Default)]
pub struct IntersectionDialog {
    pub inspected_node: Option<NodeId>,
    pressed_option: Option<usize>,
    pressed_close: bool,
}

impl IntersectionDialog {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open(&mut self, node_id: NodeId, graph: &RoadGraph) -> bool {
        let Some(node) = graph.nodes.get(node_id) else {
            return false;
        };
        if node.rule.kind() == TrafficRuleKind::StopSign {
            self.dismiss();
            return false;
        }
        self.inspected_node = Some(node_id);
        self.clear_transient_state();
        true
    }

    pub fn clear_transient_state(&mut self) {
        self.pressed_option = None;
        self.pressed_close = false;
    }

    pub fn dismiss(&mut self) {
        self.inspected_node = None;
        self.clear_transient_state();
    }

    pub fn panel_rect(&self, camera: &Camera2D, graph: &RoadGraph) -> Option<Rect> {
        let node_id = self.inspected_node?;
        let node = graph.nodes.get(node_id)?;
        let options = dialog_options_for_rule(node.rule.kind());
        if options.is_empty() {
            return None;
        }
        let anchor = camera.world_to_screen(node.position);
        Some(
            IntersectionDialogLayout::compute(
                anchor,
                options.len(),
                screen_width(),
                screen_height(),
            )
            .panel,
        )
    }

    /// Processes clicks and `Esc` dismissal for the open upgraded-intersection dialog.
    pub fn update(
        &mut self,
        camera: &Camera2D,
        graph: &RoadGraph,
        modal_blocking: bool,
        hud_pointer_captured: bool,
    ) -> IntersectionDialogOutcome {
        let Some(node_id) = self.inspected_node else {
            return IntersectionDialogOutcome::default();
        };
        let Some(node) = graph.nodes.get(node_id) else {
            self.dismiss();
            return IntersectionDialogOutcome::default();
        };
        let options = dialog_options_for_rule(node.rule.kind());
        if options.is_empty() {
            self.dismiss();
            return IntersectionDialogOutcome::default();
        }
        if modal_blocking {
            self.clear_transient_state();
            return IntersectionDialogOutcome::default();
        }

        if is_key_pressed(KeyCode::Escape) {
            self.dismiss();
            return IntersectionDialogOutcome {
                consumes_mouse: false,
                consumed_escape: true,
                selected_action: None,
                dismissed_by_outside_click: false,
            };
        }

        let anchor = camera.world_to_screen(node.position);
        let layout = IntersectionDialogLayout::compute(
            anchor,
            options.len(),
            screen_width(),
            screen_height(),
        );
        let mouse = Vec2::from(mouse_position());
        let over_panel = !hud_pointer_captured && layout.panel.contains(mouse);

        let mut selected_action = None;

        if is_mouse_button_pressed(MouseButton::Left) && !hud_pointer_captured {
            if layout.close_button.contains(mouse) {
                self.pressed_close = true;
                self.pressed_option = None;
            } else if let Some(idx) = layout.option_rects.iter().position(|r| r.contains(mouse)) {
                self.pressed_option = Some(idx);
                self.pressed_close = false;
            } else {
                self.clear_transient_state();
            }
        }

        if is_mouse_button_released(MouseButton::Left) {
            if self.pressed_close && layout.close_button.contains(mouse) {
                self.dismiss();
            } else if let Some(idx) = self.pressed_option {
                if let Some(opt_rect) = layout.option_rects.get(idx) {
                    if opt_rect.contains(mouse) {
                        if let Some(opt) = options.get(idx) {
                            selected_action = Some((node_id, opt.action));
                        }
                    }
                }
            }
            self.clear_transient_state();
        }

        if !is_mouse_button_down(MouseButton::Left) && !is_mouse_button_released(MouseButton::Left) {
            self.clear_transient_state();
        }

        let active_over = self.inspected_node.is_some() && over_panel;
        IntersectionDialogOutcome {
            consumes_mouse: active_over || self.pressed_close || self.pressed_option.is_some(),
            consumed_escape: false,
            selected_action,
            dismissed_by_outside_click: false,
        }
    }

    pub fn draw(&self, camera: &Camera2D, graph: &RoadGraph, modal_blocking: bool) {
        let Some(node_id) = self.inspected_node else {
            return;
        };
        let Some(node) = graph.nodes.get(node_id) else {
            return;
        };
        let kind = node.rule.kind();
        let options = dialog_options_for_rule(kind);
        if options.is_empty() {
            return;
        }

        let anchor = camera.world_to_screen(node.position);
        let layout = IntersectionDialogLayout::compute(
            anchor,
            options.len(),
            screen_width(),
            screen_height(),
        );
        let mouse = if modal_blocking {
            Vec2::new(-1000.0, -1000.0)
        } else {
            Vec2::from(mouse_position())
        };

        let p = layout.panel;
        let accent = rule_accent_color(kind);

        // Soft drop shadow + panel background
        draw_rectangle(
            p.x + 3.0,
            p.y + 4.0,
            p.w,
            p.h,
            Color::new(0.0, 0.0, 0.0, 0.42),
        );
        draw_rectangle(p.x, p.y, p.w, p.h, Color::new(0.055, 0.082, 0.125, 0.96));
        draw_rectangle_lines(
            p.x,
            p.y,
            p.w,
            p.h,
            1.4,
            Color::new(accent.r, accent.g, accent.b, 0.85),
        );

        // Header strip
        let hd = layout.header;
        draw_rectangle(hd.x, hd.y, hd.w, hd.h, Color::new(0.08, 0.12, 0.18, 0.98));
        draw_line(
            hd.x,
            hd.y + hd.h,
            hd.x + hd.w,
            hd.y + hd.h,
            1.0,
            Color::new(0.22, 0.32, 0.44, 0.85),
        );
        draw_circle(hd.x + 11.0, hd.y + hd.h * 0.5, 4.0, accent);
        draw_text(
            kind.label(),
            hd.x + 20.0,
            hd.y + 16.5,
            14.5,
            Color::new(0.92, 0.95, 1.0, 1.0),
        );

        // Close button
        let cb = layout.close_button;
        let cb_hovered = cb.contains(mouse);
        draw_rectangle(
            cb.x,
            cb.y,
            cb.w,
            cb.h,
            if cb_hovered {
                Color::new(0.28, 0.14, 0.16, 0.95)
            } else {
                Color::new(0.11, 0.16, 0.23, 0.90)
            },
        );
        draw_rectangle_lines(
            cb.x,
            cb.y,
            cb.w,
            cb.h,
            1.0,
            if cb_hovered {
                Color::new(0.94, 0.42, 0.44, 0.95)
            } else {
                Color::new(0.24, 0.34, 0.46, 0.80)
            },
        );
        draw_line(
            cb.x + 4.0,
            cb.y + 4.0,
            cb.x + cb.w - 4.0,
            cb.y + cb.h - 4.0,
            1.4,
            Color::new(0.88, 0.92, 0.98, 1.0),
        );
        draw_line(
            cb.x + cb.w - 4.0,
            cb.y + 4.0,
            cb.x + 4.0,
            cb.y + cb.h - 4.0,
            1.4,
            Color::new(0.88, 0.92, 0.98, 1.0),
        );

        // Option rows
        for (idx, (opt, rect)) in options.iter().zip(layout.option_rects.iter()).enumerate() {
            let hovered = rect.contains(mouse);
            let pressed = self.pressed_option == Some(idx) && hovered;
            let (bg, border, text_col) = match opt.action {
                IntersectionDialogAction::RemoveUpgrade => {
                    if pressed {
                        (
                            Color::new(0.32, 0.12, 0.14, 0.98),
                            Color::new(0.96, 0.44, 0.44, 1.0),
                            Color::new(1.0, 0.92, 0.92, 1.0),
                        )
                    } else if hovered {
                        (
                            Color::new(0.23, 0.10, 0.12, 0.96),
                            Color::new(0.92, 0.40, 0.42, 0.95),
                            Color::new(0.98, 0.84, 0.84, 1.0),
                        )
                    } else {
                        (
                            Color::new(0.14, 0.08, 0.10, 0.92),
                            Color::new(0.48, 0.22, 0.25, 0.85),
                            Color::new(0.94, 0.72, 0.72, 1.0),
                        )
                    }
                }
            };

            draw_rectangle(rect.x, rect.y, rect.w, rect.h, bg);
            draw_rectangle_lines(rect.x, rect.y, rect.w, rect.h, 1.1, border);
            let dims = measure_text(opt.label, None, 14, 1.0);
            let tx = rect.x + (rect.w - dims.width) * 0.5;
            let ty = rect.y + (rect.h + dims.height) * 0.5 - 1.0;
            draw_text(opt.label, tx, ty, 14.0, text_col);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::road_graph::hash_seed;

    #[test]
    fn options_match_upgraded_intersections_only() {
        assert!(dialog_options_for_rule(TrafficRuleKind::StopSign).is_empty());

        let rb = dialog_options_for_rule(TrafficRuleKind::Roundabout);
        assert_eq!(rb.len(), 1);
        assert_eq!(rb[0].label, "Remove roundabout");
        assert_eq!(rb[0].action, IntersectionDialogAction::RemoveUpgrade);

        let tl = dialog_options_for_rule(TrafficRuleKind::TrafficLight);
        assert_eq!(tl.len(), 1);
        assert_eq!(tl[0].label, "Remove traffic light");

        let yl = dialog_options_for_rule(TrafficRuleKind::Yield);
        assert_eq!(yl.len(), 1);
        assert_eq!(yl[0].label, "Remove yield");
    }

    #[test]
    fn dialog_layout_clamps_inside_viewport() {
        for (anchor, opt_count) in [
            (Vec2::new(5.0, 5.0), 1),
            (Vec2::new(1275.0, 795.0), 1),
            (Vec2::new(640.0, 400.0), 2),
        ] {
            let layout = IntersectionDialogLayout::compute(anchor, opt_count, 1280.0, 800.0);
            assert!(layout.panel.x >= 10.0);
            assert!(layout.panel.y >= 10.0);
            assert!(layout.panel.x + layout.panel.w <= 1270.0);
            assert!(layout.panel.y + layout.panel.h <= 790.0);
            assert_eq!(layout.option_rects.len(), opt_count);
            for r in &layout.option_rects {
                assert!(layout.panel.contains(Vec2::new(r.x + 1.0, r.y + 1.0)));
                assert!(layout
                    .panel
                    .contains(Vec2::new(r.x + r.w - 1.0, r.y + r.h - 1.0)));
            }
        }
    }

    #[test]
    fn dialog_opens_on_upgraded_nodes_and_rejects_all_way_stops() {
        let mut graph = RoadGraph::new_organic(hash_seed("cedar-42"), 1);
        let mut dialog = IntersectionDialog::new();
        assert_eq!(dialog.inspected_node, None);

        // Unupgraded node stays closed.
        assert!(!dialog.open(0, &graph));
        assert_eq!(dialog.inspected_node, None);

        // Upgraded roundabout opens cleanly.
        graph.set_intersection_rule(0, TrafficRuleKind::Roundabout);
        assert!(dialog.open(0, &graph));
        assert_eq!(dialog.inspected_node, Some(0));

        // Opening on an All-Way Stop closes any prior dialog.
        graph.set_intersection_rule(0, TrafficRuleKind::StopSign);
        assert!(!dialog.open(0, &graph));
        assert_eq!(dialog.inspected_node, None);
    }
}
