//! Shared visual state for the toolbar, notebook cells and Diagnostics.
use super::*;

pub(crate) struct Status {
    pub icon: &'static str,
    pub title: &'static str,
    pub color: u32,
}

pub(crate) fn status(report: Option<&V>) -> Status {
    let p = palette();
    let (icon, title, color) = match report {
        Some(r) if r["pending"] == true => ("shield-ellipsis", "Checking…", p.gold),
        Some(r) if r["error"].is_string() || r["ok"] == false => {
            ("shield-x", "Last check failed", p.red)
        }
        Some(r) if r["ok"] == true && r["missing"].as_array().is_some_and(|a| !a.is_empty()) => {
            ("shield-alert", "Passed with warnings", p.gold)
        }
        Some(r) if r["ok"] == true => ("shield-check", "Last check passed", p.green),
        _ => ("shield", "Awaiting check", p.cyan),
    };
    Status { icon, title, color }
}

pub(crate) fn emblem(name: &str, color: u32) -> Div {
    row()
        .justify_center()
        .flex_none()
        .size(px(34.))
        .rounded(px(9.))
        .bg(rgba((color << 8) | 26))
        .child(icon(name, color).size(px(21.)))
}

pub(crate) fn roles_list() -> [(&'static str, &'static str, &'static str, u32); 5] {
    let p = palette();
    [
        ("network", "Model", "model", p.cyan),
        ("sigma", "Loss", "loss_fn", p.purple),
        ("layers", "Inputs", "X", p.blue),
        ("target", "Labels", "y", p.gold),
        ("fingerprint-pattern", "IDs", "Optional", p.sub),
    ]
}

#[derive(Default)]
pub(crate) struct Picker {
    names: [String; 5],
    open: Option<usize>,
    manual: bool,
    pub(crate) rows: ScrollHandle,
}

impl Picker {
    pub(crate) fn new(value: &str) -> Self {
        let mut names = value.split_whitespace();
        Self {
            names: std::array::from_fn(|_| names.next().unwrap_or_default().to_owned()),
            ..Default::default()
        }
    }

    pub(crate) fn value(&self, typed: &str) -> Option<String> {
        if self.manual {
            return matches!(typed.split_whitespace().count(), 4 | 5).then(|| typed.to_owned());
        }
        if self.open.is_some() || self.names[..4].iter().any(String::is_empty) {
            return None;
        }
        Some(self.names.join(" ").trim_end().to_owned())
    }
}

fn detail(v: &V) -> String {
    let kind = v["type"].as_str().unwrap_or_default();
    if let Some(shape) = v["shape"].as_array() {
        let dtype = v["dtype"]
            .as_str()
            .unwrap_or(kind)
            .trim_start_matches("torch.");
        let dims = shape
            .iter()
            .map(V::to_string)
            .collect::<Vec<_>>()
            .join(" × ");
        format!("{dims} · {dtype}")
    } else {
        kind.to_owned()
    }
}

pub(crate) fn candidates<'a>(vars: &'a [V], slot: usize, query: &str) -> Vec<&'a V> {
    let role = ["model", "loss", "batch", "batch", "ids"][slot];
    let query = query.trim().to_lowercase();
    let mut options = vars
        .iter()
        .filter(|v| {
            v["preflight_roles"]
                .as_array()
                .is_some_and(|rs| rs.iter().any(|r| r == role))
                && v["name"].as_str().is_some_and(|name| {
                    query.is_empty()
                        || name.to_lowercase().contains(&query)
                        || detail(v).to_lowercase().contains(&query)
                })
        })
        .collect::<Vec<_>>();
    // Keep custom modules available as losses, after ordinary loss functions.
    options.sort_by_key(|v| (v["preflight_roles"][0] != role, v["name"].as_str()));
    options
}

impl Axon {
    fn preflight_menu(&mut self, slot: Option<usize>, w: &mut Window, cx: &mut Context<Self>) {
        let Some(d) = self.dialog.as_mut() else {
            return;
        };
        let Some(picker) = d.preflight.as_mut() else {
            return;
        };
        picker.open = slot;
        d.index = 0;
        d.scroll.set_offset(point(px(0.), px(0.)));
        d.field.update(cx, |f, cx| {
            f.set_value("", w, cx);
            f.set_placeholder("Filter variables", w, cx);
            if slot.is_some() {
                f.focus(w, cx);
            }
        });
        if let Some(i) = slot {
            picker.rows.scroll_to_item(i);
        } else {
            self.focus.focus(w, cx);
        }
        cx.notify();
    }

    fn choose_preflight(
        &mut self,
        slot: usize,
        name: String,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(picker) = self.dialog.as_mut().and_then(|d| d.preflight.as_mut()) {
            picker.names[slot] = name;
            self.preflight_menu(None, w, cx);
        }
    }

    fn toggle_preflight_entry(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        let Some(d) = self.dialog.as_mut() else {
            return;
        };
        let Some(picker) = d.preflight.as_mut() else {
            return;
        };
        if picker.manual {
            let input = d.field.read(cx).value();
            if !input.trim().is_empty() || picker.names[..4].iter().all(|n| !n.is_empty()) {
                *picker = Picker::new(&input);
            }
            picker.manual = false;
            self.preflight_menu(None, w, cx);
        } else {
            picker.manual = true;
            picker.open = None;
            let value = if picker.names[..4].iter().all(|n| !n.is_empty()) {
                picker.names.join(" ").trim_end().to_owned()
            } else {
                String::new()
            };
            d.field.update(cx, |f, cx| {
                f.set_placeholder("model loss_fn X y [ids]", w, cx);
                f.set_value(value, w, cx);
                f.focus(w, cx);
                f.select_all(w, cx);
            });
            cx.notify();
        }
    }

    pub(crate) fn preflight_key(
        &mut self,
        k: &str,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        let Some(d) = &self.dialog else { return false };
        let Some(slot) = d.preflight.as_ref().and_then(|p| p.open) else {
            return false;
        };
        if k == "escape" {
            self.preflight_menu(None, w, cx);
            return true;
        }
        if !matches!(k, "enter" | "up" | "down") {
            return false;
        }
        let options = candidates(&self.tab().lens.vars, slot, &d.field.read(cx).value());
        let len = options.len();
        if len == 0 {
            return true;
        }
        let index = d.index.min(len - 1);
        if k == "enter" {
            let name = options[index]["name"].as_str().unwrap().to_owned();
            self.choose_preflight(slot, name, w, cx);
        } else {
            let next = (index + if k == "up" { len - 1 } else { 1 }) % len;
            d.scroll.scroll_to_item(next);
            self.dialog.as_mut().unwrap().index = next;
            cx.notify();
        }
        true
    }
}

fn variable_row(name: &str, v: Option<&V>) -> Div {
    let p = palette();
    row()
        .min_w_0()
        .flex_1()
        .gap_2()
        .child(label(name.to_owned(), p.text).flex_1().truncate())
        .when_some(v, |r, v| {
            r.child(label(detail(v), p.sub).text_size(px(11.)).truncate())
        })
}

fn menu(d: &Prompt, vars: &[V], slot: usize, selected: &str, cx: &Context<Axon>) -> Div {
    let p = palette();
    let query = d.field.read(cx).value();
    let choices = candidates(vars, slot, &query);
    let mut list = col()
        .id(("preflight-options", slot))
        .max_h(px(132.))
        .overflow_y_scroll()
        .track_scroll(&d.scroll);
    if choices.is_empty() {
        let message = if !query.is_empty() {
            "No matching variables"
        } else {
            [
                "No PyTorch modules in this kernel",
                "No callable losses in this kernel",
                "No nonempty batch tensors",
                "No nonempty batch tensors",
                "No integer ID vectors",
            ][slot]
        };
        list = list.child(label(message, p.sub).p_2());
    }
    for (i, v) in choices.iter().enumerate() {
        let name = v["name"].as_str().unwrap().to_owned();
        list = list.child(
            hit(format!("preflight-{slot}-{i}"))
                .h(px(31.))
                .flex_none()
                .when(i == d.index, |r| r.bg(rgb(p.selected)))
                .child(variable_row(&name, Some(v)))
                .when(selected == name, |r| r.child(icon("check", p.cyan)))
                .on_click(
                    cx.listener(move |s, _, w, cx| s.choose_preflight(slot, name.clone(), w, cx)),
                ),
        );
    }
    col()
        .gap_1()
        .p_1()
        .rounded(px(8.))
        .bg(rgb(p.raised))
        .child(
            row()
                .gap_2()
                .child(div().min_w_0().flex_1().child(Input::new(&d.field)))
                .child(
                    label(format!("{} found", choices.len()), p.sub)
                        .text_size(px(11.))
                        .pr_1(),
                ),
        )
        .child(list)
}

pub(super) fn setup(d: &Prompt, vars: &[V], height: f32, cx: &Context<Axon>) -> Div {
    let p = palette();
    let picker = d.preflight.as_ref().unwrap();
    let ready = picker.value(&d.field.read(cx).value()).is_some();
    let mut body = col()
        .gap_2()
        .child(label(
            "Test up to 32 rows on a model copy before every run. Failure stops the queue.",
            p.text,
        ))
        .child(
            row()
                .justify_between()
                .child(label(
                    if picker.manual {
                        "Variable names"
                    } else {
                        "Kernel variables"
                    },
                    p.sub,
                ))
                .child(
                    hit("preflight-mode")
                        .child(icon(
                            if picker.manual { "list" } else { "keyboard" },
                            p.cyan,
                        ))
                        .child(label(
                            if picker.manual {
                                "Use dropdowns"
                            } else {
                                "Type names"
                            },
                            p.cyan,
                        ))
                        .on_click(cx.listener(|s, _, w, cx| s.toggle_preflight_entry(w, cx))),
                ),
        );
    if picker.manual {
        body = body.child(Input::new(&d.field)).child(label(
            "Enter model, loss, inputs, labels and optional IDs, separated by spaces.",
            p.sub,
        ));
    } else {
        let mut rows = col()
            .gap_2()
            .id("preflight-rows")
            .track_scroll(&picker.rows)
            .max_h(px((height - 315.).max(125.)))
            .overflow_y_scroll();
        for (i, (glyph, role, _, color)) in roles_list().into_iter().enumerate() {
            let selected = &picker.names[i];
            let open = picker.open == Some(i);
            let var = vars.iter().find(|v| v["name"] == *selected);
            let control = hit(format!("preflight-slot-{i}"))
                .flex_1()
                .min_w_0()
                .h(px(34.))
                .bg(rgb(p.bg))
                .border_1()
                .border_color(rgb(if open { p.cyan } else { p.border }))
                .when_else(
                    selected.is_empty(),
                    |r| {
                        r.child(
                            label(
                                if i == 4 {
                                    "None · optional".to_string()
                                } else {
                                    format!("Select {}", role.to_lowercase())
                                },
                                p.sub,
                            )
                            .flex_1()
                            .truncate(),
                        )
                    },
                    |r| r.child(variable_row(selected, var)),
                )
                .child(icon(
                    if open { "chevron-up" } else { "chevron-down" },
                    p.sub,
                ))
                .on_click(
                    cx.listener(move |s, _, w, cx| s.preflight_menu((!open).then_some(i), w, cx)),
                );
            rows = rows.child(
                col()
                    .flex_none()
                    .gap_1()
                    .child(
                        row()
                            .gap_2()
                            .child(
                                row()
                                    .gap_2()
                                    .w(px(88.))
                                    .flex_none()
                                    .child(icon(glyph, color))
                                    .child(label(role, p.text)),
                            )
                            .child(control)
                            .when(i == 4 && !selected.is_empty(), |r| {
                                r.child(
                                    hit("clear-preflight-ids")
                                        .child(icon("x", p.sub))
                                        .tooltip(|w, cx| {
                                            component::tooltip::Tooltip::new("Clear IDs")
                                                .build(w, cx)
                                        })
                                        .on_click(cx.listener(|s, _, w, cx| {
                                            s.choose_preflight(4, String::new(), w, cx)
                                        })),
                                )
                            }),
                    )
                    .when(open, |r| r.child(menu(d, vars, i, selected, cx))),
            );
        }
        body = body.child(rows).child(label(
            if !vars.iter().any(|v| v["preflight_roles"].is_array()) {
                "Run your setup cells to populate these lists."
            } else if picker.names[4].is_empty() {
                "Use registered IDs to verify labels, or leave IDs empty."
            } else {
                "IDs must match a registered dataset."
            },
            p.sub,
        ));
    }
    body.child(
        row()
            .mt_1()
            .border_t_1()
            .border_color(rgb(p.border))
            .pt_3()
            .gap_2()
            .child(icon("info", p.sub))
            .child(label("Use trusted model and loss code only.", p.sub).flex_1())
            .child(
                row()
                    .id("enable-preflight")
                    .flex_none()
                    .px_3()
                    .py_2()
                    .gap_2()
                    .rounded(px(7.))
                    .bg(rgb(p.raised))
                    .text_color(rgb(p.sub))
                    .when(ready, |b| {
                        b.bg(rgb(p.cyan))
                            .text_color(rgb(p.bg))
                            .cursor_pointer()
                            .hover(|b| b.opacity(0.88))
                            .on_click(cx.listener(|s, _, w, cx| s.submit(None, w, cx)))
                    })
                    .child("Check & guard")
                    .child(
                        icon("corner-down-left", if ready { p.bg } else { p.sub }).size(px(13.)),
                    ),
            ),
    )
}

#[cfg(test)]
mod tests {
    use super::{Picker, candidates, status};
    use serde_json::json;

    #[test]
    fn choices_respect_roles_and_search_and_prioritize_losses() {
        let vars = [
            json!({"name":"model","type":"Linear","preflight_roles":["model","loss"]}),
            json!({"name":"objective","type":"MSELoss","preflight_roles":["loss"]}),
            json!({"name":"x","shape":[32, 2],"dtype":"torch.float32","preflight_roles":["batch"]}),
            json!({"name":"ids","preflight_roles":["ids"]}),
        ];
        assert_eq!(candidates(&vars, 0, "").len(), 1);
        assert_eq!(candidates(&vars, 1, "")[0]["name"], "objective");
        assert_eq!(candidates(&vars, 1, "lineAR")[0]["name"], "model");
        assert_eq!(candidates(&vars, 2, "float")[0]["name"], "x");
        assert!(candidates(&vars, 3, "model").is_empty());
        assert_eq!(candidates(&vars, 4, "")[0]["name"], "ids");
    }

    #[test]
    fn selections_preserve_order_and_optional_ids() {
        let mut picker = Picker::new("net loss inputs labels ids");
        assert_eq!(picker.value("").unwrap(), "net loss inputs labels ids");
        picker.names[4].clear();
        assert_eq!(picker.value("").unwrap(), "net loss inputs labels");
        picker.names[1].clear();
        assert!(picker.value("").is_none());
        picker.manual = true;
        assert_eq!(picker.value("n f x y").unwrap(), "n f x y");
        assert!(picker.value("n f x").is_none());
    }

    #[test]
    fn shield_distinguishes_unchecked_pending_failed_and_partial_gradients() {
        assert_eq!(status(None).icon, "shield");
        for (report, glyph) in [
            (json!({"pending": true}), "shield-ellipsis"),
            (json!({"error":"Bad input"}), "shield-x"),
            (json!({"ok":false}), "shield-x"),
            (json!({"ok":true, "missing":["layer.bias"]}), "shield-alert"),
            (json!({"ok":true, "missing":[]}), "shield-check"),
        ] {
            assert_eq!(status(Some(&report)).icon, glyph);
        }
    }
}
