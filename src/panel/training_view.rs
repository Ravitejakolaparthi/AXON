use super::report::{card, number};
use super::*;
use std::collections::BTreeSet;

pub(super) fn overlay(a: &[f64], b: &[f64]) -> AnyElement {
    let p = palette();
    let n = a.len().max(b.len()).saturating_sub(1).max(1);
    let lo = a.iter().chain(b).copied().fold(f64::INFINITY, f64::min);
    let hi = a.iter().chain(b).copied().fold(f64::NEG_INFINITY, f64::max);
    let mut body = format!(
        r##"<path d="M4 36H316" stroke="#{:06x}" stroke-dasharray="3 5"/>"##,
        p.border
    );
    for (values, color) in [(b, p.gold), (a, p.cyan)] {
        let mut path = String::new();
        for (i, v) in values.iter().enumerate() {
            let x = 5. + 310. * i as f64 / n as f64;
            let y = if hi > lo {
                66. - 60. * (v - lo) / (hi - lo)
            } else {
                36.
            };
            let _ = write!(path, "{x:.2},{y:.2} ");
            if i + 1 == values.len() {
                let _ = write!(
                    body,
                    r##"<circle cx="{x}" cy="{y}" r="3" fill="#{color:06x}"/>"##
                );
            }
        }
        if values.len() > 1 {
            let _ = write!(
                body,
                r##"<polyline points="{path}" stroke="#{color:06x}" stroke-width="2.2" fill="none"/>"##
            );
        }
    }
    show_svg(svg(&body, 72), 68.)
}

fn value(v: Option<f64>) -> String {
    v.map_or_else(|| "—".into(), |x| number(&json!(x)))
}

impl Axon {
    pub(super) fn training_panel(&self, cx: &Context<Self>) -> Div {
        let p = palette();
        let s = &self.tab().lens.study;
        let mut area = col().gap_2();
        if !s.feedback.is_empty() {
            area = area.child(label(s.feedback.clone(), p.gold))
        }
        match s.section {
            0 => {
                area = area.child(label(
                    "Set expectations for this notebook. Use Visualize to check them.",
                    p.sub,
                ));
                let observed = s
                    .active
                    .captures
                    .last()
                    .into_iter()
                    .flat_map(|c| &c.steps)
                    .flat_map(|step| &step.targets)
                    .map(|t| t.name.as_str())
                    .filter(|name| !name.contains(char::is_whitespace))
                    .collect::<BTreeSet<_>>();
                if !observed.is_empty() {
                    area = area.child(heading("OBSERVED BACKWARD TARGETS"));
                }
                for name in observed {
                    let mut choice =
                        row().child(label(name.to_string(), p.text).flex_1().truncate());
                    for (direction, title) in [("min", "Minimize"), ("max", "Maximize")] {
                        let value = format!("{direction} {name}");
                        let selected = s.intent.get("objective") == Some(&value);
                        choice = choice.child(
                            hit(format!("objective-{value}"))
                                .child(label(title, if selected { p.accent } else { p.cyan }))
                                .when(selected, |r| r.bg(rgb(p.raised)))
                                .on_click(cx.listener(move |s, _, _, cx| {
                                    if let Err(err) =
                                        s.training_submit("Objective direction", &value, cx)
                                    {
                                        s.current().lens.study.feedback = err.to_string();
                                    }
                                    cx.notify()
                                })),
                        );
                    }
                    area = area.child(choice);
                }
                for (cmd, key, hint) in training::FIELDS {
                    let configured = s.intent.get(key);
                    area = area.child(card().child(button(cmd, "", cmd, p.text, cx).px_0()).child(
                        label(
                            configured.cloned().unwrap_or(hint.into()),
                            if configured.is_some() { p.cyan } else { p.sub },
                        ),
                    ));
                }
                area = area.child(label(
                    "Use * for any size or an unspecified axis. Submit an empty field to clear it.",
                    p.sub,
                ));
                if !s.evidence.is_empty() {
                    area = area
                        .child(heading("LAST TRACE"))
                        .children(s.evidence.iter().map(|text| label(text.clone(), p.cyan)));
                }
                area
            }
            1 => area.child(self.gradient_history(cx)),
            2 => area.child(self.experiment_comparison(cx)),
            _ => {
                area = area.child(self.preflight_card(cx));
                area = area.child(card()
                    .child(row().gap_2().child(icon("database",p.blue))
                        .child(label("Dataset integrity", p.text).font_weight(FontWeight::SEMIBOLD)))
                    .child(label("Register X y ids before shuffling. Audit a batch or two splits with the same IDs. Registering again replaces the reference.",p.sub))
                    .when(s.registered>0,|r|r.child(label(format!("{} reference samples",s.registered),p.cyan)))
                    .child(row().flex_wrap().child(button("Register dataset","database-plus","Register",p.text,cx)).child(button("Audit dataset","scan","Audit dataset",p.cyan,cx))));
                let data = &s.audit;
                if data["pending"] == true {
                    return area.child(label("Scanning rows…", p.gold));
                }
                if let Some(msg) = data["error"].as_str() {
                    return area.child(label(msg.to_string(), p.red));
                }
                if let Some(issues) = data["issues"].as_array() {
                    if issues.is_empty() {
                        area = area.child(label("No issues found in these checks.", p.green))
                    }
                    for issue in issues {
                        area = area.child(card().child(label(fmt(&issue["message"]), p.gold)))
                    }
                    area = area.child(label(
                        if data["identity_checked"] == true {
                            "Compared each ID with the registered features and labels."
                        } else {
                            "IDs unchecked. Shuffled labels can pass this audit."
                        },
                        p.sub,
                    ));
                }
                for (i, split) in data["splits"].as_array().into_iter().flatten().enumerate() {
                    let mut c = card().child(
                        row()
                            .justify_between()
                            .child(label(
                                format!(
                                    "{} · {}",
                                    if i == 0 { "Train" } else { "Validation" },
                                    fmt(&split["name"])
                                ),
                                p.cyan,
                            ))
                            .child(fmt(&split["shape"])),
                    );
                    for (key, title) in [
                        ("unique", "Unique finite rows"),
                        ("duplicates", "Repeated rows"),
                        ("overlap", "Rows in train"),
                        ("classes", "Integer classes"),
                        ("min_count", "Smallest class"),
                        ("max_count", "Largest class"),
                    ] {
                        if (key != "overlap" || i > 0) && split.get(key).is_some() {
                            c = c.child(statistic(title, &split[key]))
                        }
                    }
                    area = area.child(c)
                }
                area
            }
        }
    }

    fn preflight_card(&self, cx: &Context<Self>) -> Div {
        let p = palette();
        let t = self.tab();
        let study = &t.lens.study;
        let key = t.book.cells.get(t.current).map_or("", |c| c.key.as_str());
        let names = study.guards.get(key);
        let report = names.and_then(|_| study.checks.get(key));
        let state = preflight::status(report);
        let (glyph, title) = if names.is_some() {
            (state.icon, state.title)
        } else {
            ("shield-plus", "No guard set")
        };
        let mut guard = card()
            .gap_2()
            .border_1()
            .border_color(rgba((state.color << 8) | 56))
            .child(
                row()
                    .gap_2()
                    .child(preflight::emblem(glyph, state.color))
                    .child(
                        col()
                            .flex_1()
                            .child(
                                row()
                                    .flex_wrap()
                                    .child(
                                        label("Pre-flight", p.text)
                                            .text_size(px(14.))
                                            .font_weight(FontWeight::SEMIBOLD),
                                    )
                                    .child(
                                        label(format!("Cell {}", t.current + 1), p.sub)
                                            .text_size(px(11.)),
                                    ),
                            )
                            .child(label(title, state.color)),
                    ),
            );
        let Some(names) = names else {
            return guard
                .child(label("Check up to 32 rows on a model copy before each run. A failure stops the queue.", p.sub))
                .child(row().child(button("Guard training cell", "shield-plus", "Guard training cell", p.cyan, cx)
                    .bg(rgba((p.cyan << 8) | 24))));
        };
        guard = guard.child(
            row()
                .flex_wrap()
                .gap_1()
                .children(names.iter().zip(preflight::roles_list()).map(
                    |(name, (glyph, _, _, color))| {
                        row()
                            .min_w_0()
                            .px_1()
                            .py(px(2.))
                            .rounded(px(4.))
                            .bg(rgb(p.raised))
                            .child(icon(glyph, color).size(px(13.)))
                            .child(
                                label(name.clone(), p.text)
                                    .truncate()
                                    .font_family(self.settings.font_family.clone())
                                    .text_size(px(11.)),
                            )
                    },
                )),
        );
        if let Some(r) = report {
            if let Some(err) = r["error"].as_str() {
                guard = guard.child(
                    label(err.to_owned(), p.red)
                        .bg(rgba((p.red << 8) | 16))
                        .p_2()
                        .rounded(px(6.)),
                );
            } else if r["ok"] == true {
                let mut metrics = col().bg(rgb(p.bg)).p_2().gap_1().rounded(px(7.));
                for (glyph, name, value) in [
                    ("rows-3", "Rows checked", fmt(&r["rows"])),
                    ("box", "Output shape", fmt(&r["shape"])),
                    ("sigma", "Loss", number(&r["loss"])),
                    ("activity", "Gradients", fmt(&r["gradients"])),
                ] {
                    metrics = metrics.child(
                        row()
                            .gap_2()
                            .child(icon(glyph, p.sub).size(px(14.)))
                            .child(label(name, p.sub).flex_1())
                            .child(
                                label(value, p.text).font_family(self.settings.font_family.clone()),
                            ),
                    );
                }
                let verified = r["identity_checked"] == true;
                guard = guard.child(metrics).child(
                    row()
                        .child(icon(
                            if verified {
                                "badge-check"
                            } else {
                                "circle-dashed"
                            },
                            if verified { p.green } else { p.sub },
                        ))
                        .child(label(
                            if verified {
                                "Sample IDs verified"
                            } else {
                                "Sample IDs unchecked"
                            },
                            p.sub,
                        )),
                );
                if let Some(missing) = r["missing"].as_array().filter(|a| !a.is_empty()) {
                    guard = guard.child(
                        row()
                            .items_start()
                            .child(icon("triangle-alert", p.gold))
                            .child(
                                label(
                                    format!(
                                        "No gradient · {}",
                                        missing.iter().map(fmt).collect::<Vec<_>>().join(", ")
                                    ),
                                    p.gold,
                                )
                                .flex_1(),
                            ),
                    );
                }
            }
        }
        guard.child(
            row()
                .flex_wrap()
                .justify_between()
                .child(
                    button("Guard training cell", "pencil", "Edit guard", p.cyan, cx)
                        .bg(rgba((p.cyan << 8) | 24)),
                )
                .child(button(
                    "Remove pre-flight",
                    "shield-off",
                    "Remove",
                    p.sub,
                    cx,
                )),
        )
    }

    fn gradient_history(&self, cx: &Context<Self>) -> Div {
        let p = palette();
        let study = &self.tab().lens.study;
        let run = &study.active;
        let steps = run.steps();
        let mut area = col().gap_2();
        if steps.is_empty() {
            return area.child(card().child("No optimizer steps yet").child(label(
                "Create your model and optimizer, then visualize a cell that calls step().",
                p.sub,
            )));
        }
        let current = study.cursor.unwrap_or(steps.len() - 1).min(steps.len() - 1);
        let (capture, step) = steps[current];
        let cell = self
            .tab()
            .book
            .cells
            .iter()
            .position(|c| c.key == run.captures[capture].cell);
        let mut nav = row().justify_between();
        for (icon_name, i) in [
            ("chevron-left", current.saturating_sub(1)),
            ("chevron-right", (current + 1).min(steps.len() - 1)),
        ] {
            if icon_name == "chevron-right" {
                nav = nav.child(format!("Step {} / {}", current + 1, steps.len()))
            }
            nav = nav.child(
                hit(format!("step-{icon_name}"))
                    .child(icon(icon_name, p.cyan))
                    .on_click(cx.listener(move |s, _, _, cx| {
                        s.current().lens.study.cursor = Some(i);
                        cx.notify()
                    })),
            );
        }
        area = area.child(nav).child(label(
            format!(
                "{}   ·   capture {}   ·   {}",
                step.optimizer,
                capture + 1,
                cell.map_or("removed cell".to_owned(), |i| format!("cell {}", i + 1))
            ),
            p.sub,
        ));
        for t in &step.targets {
            area = area.child(statistic(&t.name, &json!(t.value)));
        }
        let history = run.gradients();
        let baseline = study
            .baseline
            .as_ref()
            .map(|(_, run)| run.gradients())
            .unwrap_or_default();
        for group in &step.groups {
            area = area.child(heading(&format!(
                "GROUP {}   ·   LR {}   ·   {}",
                group.index,
                value(group.lr),
                if group.maximize { "ASCENT" } else { "DESCENT" }
            )));
            for (name, stats) in &group.params {
                let key = format!("{} / {name}", step.optimizer);
                let samples = &history[&key];
                let prefix = &samples[..samples.partition_point(|(index, _)| *index <= current)];
                let shift = training::shift(prefix);
                let expanded = study.focus == key;
                let mut item = card().p_2().child(
                    hit(format!("parameter-{}-{name}", group.index))
                        .px_0()
                        .w_full()
                        .justify_between()
                        .child(label(name.clone(), p.text).truncate().flex_1())
                        .child(label(
                            if stats.norm.is_some() {
                                value(stats.norm)
                            } else {
                                stats.state.clone()
                            },
                            if shift.is_some() { p.gold } else { p.cyan },
                        ))
                        .child(icon(
                            if expanded {
                                "chevron-up"
                            } else {
                                "chevron-down"
                            },
                            p.sub,
                        ))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            s.current().lens.study.focus =
                                if expanded { String::new() } else { key.clone() };
                            cx.notify()
                        })),
                );
                if let Some(msg) = shift {
                    item = item.child(label(msg, p.gold))
                }
                if expanded {
                    let key = format!("{} / {name}", step.optimizer);
                    let series = prefix
                        .iter()
                        .filter_map(|(_, s)| s.norm)
                        .collect::<Vec<_>>();
                    let old = baseline
                        .get(&key)
                        .into_iter()
                        .flatten()
                        .filter_map(|(_, s)| s.norm)
                        .collect::<Vec<_>>();
                    item = item
                        .child(overlay(&series, &old))
                        .child(label(
                            format!("L2 · {} measured steps", series.len()),
                            p.cyan,
                        ))
                        .child(statistic("Median |g|", &json!(stats.median)))
                        .child(statistic("95th percentile |g|", &json!(stats.p95)))
                        .child(statistic("Zero %", &json!(stats.zeros)));
                    if let Some(v) = old.last() {
                        item = item.child(label(
                            format!("Baseline final L2 · {}", value(Some(*v))),
                            p.gold,
                        ))
                    }
                }
                area = area.child(item);
            }
        }
        area.child(label("Before step · select a parameter for its distribution and trend. Shifts compare L2 with the preceding 3–20 measurements.",p.sub))
    }

    fn experiment_comparison(&self, cx: &Context<Self>) -> Div {
        let p = palette();
        let s = &self.tab().lens.study;
        let run = &s.active;
        let mut area = col()
            .gap_2()
            .child(
                row()
                    .flex_wrap()
                    .child(button("Save experiment", "save", "Save", p.cyan, cx))
                    .child(button("Load baseline", "", "Baseline", p.gold, cx))
                    .child(button("Start new run", "plus", "New run", p.text, cx)),
            )
            .child(label(
                format!(
                    "Current · {} captures · {} steps",
                    run.captures.len(),
                    run.steps().len()
                ),
                p.cyan,
            ));
        let history = &s.history;
        let mut log=card().child("Local run history")
            .child(label(if self.settings.run_history {"Saving cell source and experiment metadata locally. Source may include secrets."} else {"Automatic recording paused."},p.sub))
            .child(row().flex_wrap().child(button("Run history","","Browse records",p.cyan,cx))
                .child(button("Toggle run history","",if self.settings.run_history{"Pause"}else{"Enable"},p.gold,cx)));
        if let Some(error) = history["error"].as_str() {
            log = log.child(label(format!("Could not save · {error}"), p.red));
        } else if history["file"].is_string() {
            let commit = history["commit"]
                .as_str()
                .and_then(|v| v.get(..8))
                .unwrap_or("no Git commit");
            log = log.child(label(
                format!(
                    "Latest · {} · {commit} · {} datasets",
                    fmt(&history["status"]),
                    history["datasets"]
                ),
                p.text,
            ));
            for error in history["errors"].as_array().into_iter().flatten().take(3) {
                log = log.child(label(fmt(error), p.gold));
            }
        }
        area = area.child(log);
        if let Some((name, base)) = &s.baseline {
            area = area.child(label(
                format!(
                    "{name} · {} captures · {} steps",
                    base.captures.len(),
                    base.steps().len()
                ),
                p.gold,
            ));
        }
        if let Some(curves) = s.intent.get("curves") {
            let fields = curves.split_whitespace().collect::<Vec<_>>();
            let pairs = run.pairs(fields[1], fields[2]);
            if let Some((index, gap, diverging)) = training::gap(&pairs, fields[0] == "min") {
                let train = pairs.iter().map(|(_, x, _)| *x).collect::<Vec<_>>();
                let valid = pairs.iter().map(|(_, _, y)| *y).collect::<Vec<_>>();
                let mut pair = card()
                    .child(label(format!("Train · {}", fields[1]), p.cyan))
                    .child(label(format!("Validation · {}", fields[2]), p.gold))
                    .child(overlay(&train, &valid))
                    .child(label(
                        format!("Capture {}   ·   gap {gap:+.5}", index + 1),
                        p.text,
                    ))
                    .child(label("Positive gap means weaker validation.", p.sub));
                if diverging {
                    pair=pair.child(label("Training improved while validation worsened for two consecutive intervals. Check overfitting and split drift.",p.gold))
                }
                area = area.child(pair)
            } else {
                area = area.child(label(
                    "Track both scores in one cell to pair observations.",
                    p.sub,
                ))
            }
        } else {
            area = area.child(button(
                "Training curves",
                "chart-line",
                "Pair training and validation",
                p.blue,
                cx,
            ))
        }
        let baseline_targets = s
            .baseline
            .as_ref()
            .map(|(_, b)| b.targets())
            .unwrap_or_default();
        let targets = run.targets();
        for (name, series) in &targets {
            let old = baseline_targets
                .get(name)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let mut plot = card()
                .child(label(format!("Backward · {name}"), p.text))
                .when(series.len().max(old.len()) > 1, |c| {
                    c.child(overlay(series, old))
                })
                .child(label(
                    format!(
                        "{} observations · latest {}",
                        series.len(),
                        value(series.last().copied())
                    ),
                    p.cyan,
                ));
            if !old.is_empty() {
                plot = plot.child(label(
                    format!("Baseline · {}", value(old.last().copied())),
                    p.gold,
                ));
            }
            area = area.child(plot);
        }
        let names = run
            .captures
            .iter()
            .chain(s.baseline.iter().flat_map(|(_, r)| &r.captures))
            .flat_map(|c| c.metrics.keys())
            .collect::<BTreeSet<_>>();
        for name in names {
            let series = run.readings(name);
            let old = s
                .baseline
                .as_ref()
                .map(|(_, r)| r.readings(name))
                .unwrap_or_default();
            if old.is_empty()
                && let [reading] = series.as_slice()
            {
                if targets.get(name).and_then(|v| v.last()) != Some(reading) {
                    area = area.child(card().child(statistic(name, &json!(reading))));
                }
                continue;
            }
            let mut item = card()
                .child(label(name.clone(), p.text))
                .when(series.len().max(old.len()) > 1, |c| {
                    c.child(overlay(&series, &old))
                })
                .child(label(
                    format!("Current   {}", value(series.last().copied())),
                    p.cyan,
                ));
            if let Some(b) = old.last() {
                item = item.child(label(format!("Baseline   {}", value(Some(*b))), p.gold));
                if let Some(a) = series.last() {
                    item = item.child(label(format!("Δ   {:+.6}", a - b), p.text))
                }
            }
            area = area.child(item)
        }
        area.child(label("Curves share a scale by reading number. New run keeps the previous run as a temporary baseline. Save to keep it across sessions.",p.sub))
    }
}
