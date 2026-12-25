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
                area=area.child(card().child("Check live arrays")
                    .child(label("Enter train features and labels, then optionally validation features and labels. Checks full rows for overlap, duplicates and conflicting targets.",p.sub))
                    .child(button("Audit dataset","scan","Audit dataset",p.cyan,cx)));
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
                    area=area.child(label("Exact matches only. Check split provenance and label semantics separately.",p.sub));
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
