//! All controls here navigate stored snapshots. The kernel owns measurements.
use super::*;

pub(super) fn card() -> Div {
    col()
        .flex_none()
        .p_3()
        .gap_1()
        .rounded(px(10.))
        .bg(rgb(palette().paper))
}

pub(super) fn number(value: &V) -> String {
    match value.as_f64() {
        Some(v) if v != 0. && !(0.0001..1e6).contains(&v.abs()) => format!("{v:.6e}"),
        Some(v) => format!("{v:.8}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_owned(),
        None => fmt(value),
    }
}

fn trend_line(series: &[f64]) -> String {
    let low = series.iter().copied().fold(f64::INFINITY, f64::min);
    let high = series.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut points = String::new();
    for (i, v) in series.iter().enumerate() {
        let x = 4. + 312. * i as f64 / series.len().saturating_sub(1).max(1) as f64;
        let y = if high > low {
            50. - 44. * (v - low) / (high - low)
        } else {
            28.
        };
        let _ = write!(points, "{x:.1},{y:.1} ");
    }
    let p = palette();
    svg(
        &format!(
            r##"<path d="M0 28H320" stroke="#{:06x}" stroke-dasharray="3 4"/><polyline points="{points}" stroke="#{:06x}" stroke-width="2" fill="none"/>"##,
            p.border, p.cyan
        ),
        56,
    )
}

impl Axon {
    pub(super) fn comparisons(&self, checks: &[V], cx: &Context<Self>) -> Div {
        let p = palette();
        let mut area = col().gap_2();
        if checks.is_empty() {
            return area.child(card().child("No matching gradient pairs")
                .child(label("Run backward first. Lens matches names such as dlogprobs and log_probs.grad. Choose two names manually for other conventions.",p.sub))
                .child(button("Compare tensors","","Choose tensors",p.blue,cx)));
        }
        let failed = checks.iter().filter(|v| v["mismatches"] != 0).count();
        area = area.child(
            row()
                .justify_between()
                .child(
                    label(
                        format!("{} / {} passed", checks.len() - failed, checks.len()),
                        if failed > 0 { p.gold } else { p.green },
                    )
                    .font_weight(FontWeight::SEMIBOLD),
                )
                .child(
                    label(
                        format!(
                            "rtol {}   atol {}",
                            fmt(&checks[0]["rtol"]),
                            fmt(&checks[0]["atol"])
                        ),
                        p.sub,
                    )
                    .text_size(px(11.)),
                ),
        );
        for (i, check) in checks.iter().enumerate() {
            let (status, tint) = if check["error"].is_string() {
                ("Unavailable", p.gold)
            } else if check["mismatches"] != 0 {
                ("Mismatch", p.red)
            } else if check["exact"] == true {
                ("Exact", p.green)
            } else {
                ("Close", p.cyan)
            };
            let mut item = card()
                .child(
                    row()
                        .justify_between()
                        .child(label(status, tint).font_weight(FontWeight::SEMIBOLD))
                        .child(label(lines_shape(check), p.sub).truncate()),
                )
                .child(label(fmt(&check["left"]), p.text).text_size(px(15.)))
                .child(label(format!("vs  {}", fmt(&check["right"])), p.blue));
            if let Some(error) = check["error"].as_str() {
                item = item.child(label(error.to_owned(), p.gold));
            } else {
                item = item.child(statistic(
                    "Outside tolerance",
                    &json!(format!("{} / {}", check["mismatches"], check["elements"])),
                ));
                if check["invalid"].as_u64().unwrap_or(0) > 0 {
                    item = item.child(label(
                        format!("{} non-finite pairs", check["invalid"]),
                        p.red,
                    ));
                } else if check["max_abs"].is_number() {
                    item = item
                        .child(statistic("Max |error|", &json!(number(&check["max_abs"]))))
                        .child(statistic(
                            "Mean |error|",
                            &json!(number(&check["mean_abs"])),
                        ));
                }
                if check["exact"] != true && check["index"].is_array() {
                    item = item
                        .child(heading(&format!(
                            "{}   {}",
                            if check["invalid"] == 0 {
                                "LARGEST ERROR"
                            } else {
                                "FIRST NON-FINITE"
                            },
                            check["index"]
                        )))
                        .child(statistic("Actual", &json!(number(&check["actual"]))))
                        .child(statistic("Reference", &json!(number(&check["expected"]))));
                    if check["scale"].is_number() {
                        item = item.child(label(
                            format!(
                                "Actual ≈ {} × reference. Check signs and sum vs mean reductions.",
                                number(&check["scale"])
                            ),
                            p.gold,
                        ));
                    }
                    let open = self.tab().lens.selected == Some(i);
                    item = item.child(
                        hit(format!("difference-{i}"))
                            .child(label(
                                if open {
                                    "Hide difference"
                                } else {
                                    "Explore actual − reference"
                                },
                                p.cyan,
                            ))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.current().lens.selected = (!open).then_some(i);
                                cx.notify()
                            })),
                    );
                    if open {
                        item = item
                            .child(label(
                                format!("Difference window starts at {}", check["origin"]),
                                p.sub,
                            ))
                            .child(self.tensor_view(&check["difference"], cx));
                    }
                }
            }
            area = area.child(item)
        }
        area.child(label("Full element comparison in float64. Non-finite pairs fail. Difference windows include the largest error.",p.sub))
    }

    pub(super) fn source_link(&self, e: &V, cx: &Context<Self>) -> Div {
        let t = self.tab();
        let l = &t.lens;
        let Some(line) = e["line"].as_u64().filter(|n| *n > 0) else {
            return div();
        };
        let Some((i, cell)) = t
            .book
            .cells
            .iter()
            .enumerate()
            .find(|(_, c)| c.key == l.recording_key)
        else {
            return div();
        };
        if cell.source() != l.recording_source {
            return label("Source has changed since recording", palette().gold);
        }
        let Some(code) = l.recording_source.lines().nth(line as usize - 1) else {
            return div();
        };
        div().child(
            hit("recorded-line")
                .w_full()
                .bg(rgb(palette().paper))
                .child(label(format!("L{line}"), palette().accent))
                .child(
                    label(code.trim().to_string(), palette().text)
                        .truncate()
                        .flex_1(),
                )
                .on_click(cx.listener(move |s, _, w, cx| {
                    let t = s.current();
                    t.folds.input.remove(&t.lens.recording_key);
                    t.jump(i);
                    s.action("Edit", w, cx);
                    if let Some(editor) = s.editor(w, cx) {
                        editor.update(cx, |e, cx| {
                            e.set_cursor_position(
                                component::input::Position::new(line as u32 - 1, 0),
                                w,
                                cx,
                            )
                        })
                    }
                })),
        )
    }

    fn finding(&self, i: usize, detail: String, tint: u32, cx: &Context<Self>) -> Stateful<Div> {
        let event = &self.tab().lens.trace[i];
        let title = format!(
            "#{}   {}   {}",
            i + 1,
            fmt(&event["op"]),
            lines(&event["name"])
        );
        hit(format!("finding-{i}-{tint}"))
            .w_full()
            .p_2()
            .bg(rgb(palette().paper))
            .child(
                col()
                    .flex_1()
                    .gap_1()
                    .child(label(title, tint).truncate())
                    .child(label(detail, palette().text)),
            )
            .child(icon("chevron-right", tint))
            .on_click(cx.listener(move |s, _, _, cx| {
                let l = &mut s.current().lens;
                l.step_to(i);
                l.network_page = 1;
                l.page = 1;
                cx.notify()
            }))
    }

    pub(super) fn overview(&self, cx: &Context<Self>) -> Div {
        let t = self.tab();
        let l = &t.lens;
        let p = palette();
        let mut area = col().gap_2();
        if matches!(t.state.as_str(), "Recording" | "Inspecting" | "Tracking") {
            return area.child(
                card()
                    .child(label(format!("{}…", t.state), p.accent))
                    .child("Results will appear when this cell finishes.")
                    .child(button("Interrupt", "square", "Interrupt", p.red, cx)),
            );
        }
        if l.recording_key.is_empty() {
            return area
                .child(card().child(label("Record a training step",p.text).font_weight(FontWeight::SEMIBOLD))
                    .child(label("Visualize runs the selected cell once. Follow operations, gradients and parameter updates back to your code.",p.sub))
                    .child(button("Visualize","workflow","Visualize selected cell",p.cyan,cx)))
                .child(card().child("Compare manual gradients")
                    .child(label("After backward, match derivatives with stored gradients or enter any two tensor names.",p.sub))
                    .child(button("Check gradients","scan","Check gradients",p.purple,cx)))
                .child(card().child("Track training and validation")
                    .child(label("Run a cell and chart its new scalar values across runs. Works with Python, NumPy and PyTorch.",p.sub))
                    .child(button("Track metrics","chart-line","Run with metrics",p.green,cx)));
        }
        let origin = t
            .book
            .cells
            .iter()
            .position(|c| c.key == l.recording_key)
            .map_or("Removed cell".into(), |i| format!("Cell {}", i + 1));
        let label_mode = match l.mode.as_str() {
            "inspect" => "Module hooks",
            "metrics" => "Scalar tracking",
            _ => "PyTorch trace",
        };
        area = area.child(
            row()
                .justify_between()
                .child(label(format!("{origin}  ·  {label_mode}"), p.text))
                .child(label(format!("{} ops", l.trace.len()), p.sub)),
        );
        if !l.failure.is_empty() {
            area = area.child(card().child(label(l.failure.clone(), p.red)));
        }
        if !l.notice.is_empty() {
            area = area.child(label(l.notice.clone(), p.gold))
        }
        if l.trace.is_empty() && l.failure.is_empty() && l.mode != "metrics" {
            area=area.child(label(if l.mode=="inspect"{"No module calls observed. Run model setup before Inspect run, or use Visualize for manual tensor operations."}else{"No PyTorch operations captured. For existing tensors, use Inspect."},p.gold));
        }
        if let Some(issues) = l.findings.as_array().filter(|v| !v.is_empty()) {
            area = area.child(heading("FINDINGS"));
            for (id, issue) in issues.iter().enumerate() {
                let review = issue["severity"] == "review";
                let tint = if review { p.gold } else { p.red };
                let message = if review {
                    format!("Review · {}", lines(&issue["message"]))
                } else {
                    lines(&issue["message"])
                };
                if let Some(i) = issue["step"]
                    .as_u64()
                    .map(|x| x as usize)
                    .filter(|i| *i < l.trace.len())
                {
                    area = area.child(self.finding(i, message, tint, cx).id(("issue", id)));
                } else {
                    area = area.child(card().child(label(message, tint)))
                }
            }
        }
        // Count occurrences in checked outputs only. Views can repeat values
        // and attention masks can deliberately contain negative infinity.
        let mut checked = 0;
        let mut nan = 0;
        let mut inf = 0;
        let mut saturation = None;
        for (i, e) in l.trace.iter().enumerate() {
            for out in std::iter::once(&e["output"])
                .chain(e["extra_outputs"].as_array().into_iter().flatten())
            {
                if let Some(n) = out["nan"].as_u64() {
                    checked += 1;
                    nan += n;
                    inf +=
                        out["pos_inf"].as_u64().unwrap_or(0) + out["neg_inf"].as_u64().unwrap_or(0);
                }
            }
            if e["phase"] == "forward"
                && e["op"] == "tanh"
                && let Some(pct) = e["output"]["abs_gt_097_pct"].as_f64()
                && saturation.is_none_or(|(_, previous)| pct > previous)
            {
                saturation = Some((i, pct));
            }
        }
        if checked > 0 {
            area = area.child(
                card()
                    .child(
                        row()
                            .justify_between()
                            .child("Numerical stability")
                            .child(label(
                                format!("{nan} NaN   ·   {inf} Inf"),
                                if nan > 0 {
                                    p.red
                                } else if inf > 0 {
                                    p.gold
                                } else {
                                    p.cyan
                                },
                            )),
                    )
                    .child(
                        label(format!("Across {checked} recorded outputs"), p.sub)
                            .text_size(px(11.)),
                    ),
            );
        }
        if let Some(curves) = l.study.intent.get("curves") {
            let fields = curves.split_whitespace().collect::<Vec<_>>();
            let pairs = l.study.active.pairs(fields[1], fields[2]);
            if let Some((_, a, b)) = pairs.last() {
                let train = pairs.iter().map(|(_, x, _)| *x).collect::<Vec<_>>();
                let valid = pairs.iter().map(|(_, _, y)| *y).collect::<Vec<_>>();
                area = area.child(
                    card()
                        .child(
                            row()
                                .justify_between()
                                .child("Training & validation")
                                .child(label(format!("{} pairs", pairs.len()), p.sub)),
                        )
                        .child(super::training_view::overlay(&train, &valid))
                        .child(
                            row()
                                .justify_between()
                                .flex_wrap()
                                .child(label(
                                    format!("{}   {}", fields[1], number(&json!(a))),
                                    p.cyan,
                                ))
                                .child(label(
                                    format!("{}   {}", fields[2], number(&json!(b))),
                                    p.gold,
                                )),
                        ),
                );
            }
        }
        if let Some((i, pct)) = saturation {
            area = area.child(
                hit("tanh-peak")
                    .p_3()
                    .bg(rgb(p.paper))
                    .child(
                        col()
                            .gap_2()
                            .flex_1()
                            .child(
                                row()
                                    .justify_between()
                                    .child("Peak tanh saturation")
                                    .child(label(format!("{pct:.1}%"), p.gold)),
                            )
                            .child(
                                div().h(px(4.)).bg(rgb(p.border)).rounded_full().child(
                                    div()
                                        .h_full()
                                        .w(relative((pct / 100.) as f32))
                                        .bg(rgb(p.gold))
                                        .rounded_full(),
                                ),
                            )
                            .child(
                                label(format!("Step {}   ·   sampled |x| > 0.97", i + 1), p.sub)
                                    .text_size(px(11.)),
                            ),
                    )
                    .on_click(cx.listener(move |s, _, _, cx| {
                        let l = &mut s.current().lens;
                        l.step_to(i);
                        l.page = 5;
                        l.network_page = 5;
                        cx.notify()
                    })),
            );
        }
        let mut signals = Vec::new();
        for (i, e) in l.trace.iter().enumerate() {
            let out = &e["output"];
            let signal =
                if e["op"] == "tanh" && out["abs_gt_097_pct"].as_f64().is_some_and(|v| v > 50.) {
                    Some(format!(
                        "{}% near ±1. Check preactivation scale.",
                        fmt(&out["abs_gt_097_pct"])
                    ))
                } else if e["op"] == "relu" && out["zero_pct"].as_f64().is_some_and(|v| v > 95.) {
                    Some(format!(
                        "{}% zero this batch. Compare more batches.",
                        fmt(&out["zero_pct"])
                    ))
                } else if e["ratio"]
                    .as_f64()
                    .is_some_and(|v| v > self.settings.update_warning)
                {
                    Some(format!(
                        "Update / weight {}. Check the learning rate.",
                        fmt(&e["ratio"])
                    ))
                } else {
                    None
                };
            if let Some(reason) = signal
                && signals.len() < 4
            {
                signals.push(self.finding(i, reason, p.gold, cx))
            }
        }
        if let Some(metrics) = l.measures.as_object().filter(|m| !m.is_empty()) {
            area = area.child(heading("SCALARS   /   THIS CELL"));
            for (name, value) in metrics {
                let mut item = card().child(
                    row()
                        .justify_between()
                        .child(label(name.clone(), p.text).truncate())
                        .child(
                            label(
                                number(value),
                                if value.is_number() { p.cyan } else { p.red },
                            )
                            .text_size(px(17.)),
                        ),
                );
                if value.is_number()
                    && let Some(series) = l.trends.get(&(l.recording_key.clone(), name.clone()))
                    && series.len() >= 2
                {
                    let delta = series[series.len() - 1] - series[series.len() - 2];
                    item = item.child(show_svg(trend_line(series), 50.)).child(label(
                        format!("{} readings    Δ {delta:+.5}", series.len()),
                        p.sub,
                    ))
                }
                area = area.child(item);
            }
        } else if l.mode == "metrics" {
            area=area.child(label("No new scalar values. Assign a score or a one-element tensor in the selected cell.",p.sub))
        }
        if !signals.is_empty() {
            area = area
                .child(heading("POSSIBLE ISSUES   /   SAMPLED"))
                .children(signals)
        }
        if !l.parameters.is_empty() {
            let count = l.parameters.iter().filter(|v| v["grad"] == true).count();
            let peak = l
                .parameters
                .iter()
                .filter_map(|v| v["norm"].as_f64())
                .fold(0., f64::max);
            let mut item = card().child(row().justify_between().child("Gradient L2").child(label(
                format!("{count} / {} stored", l.parameters.len()),
                p.sub,
            )));
            for v in &l.parameters {
                let norm = v["norm"].as_f64();
                let (text, tint) = if v["invalid"] == true {
                    ("Non-finite".into(), p.red)
                } else if v["grad"] != true {
                    if v["received"] == true {
                        ("Cleared".into(), p.sub)
                    } else {
                        ("None".into(), p.gold)
                    }
                } else if norm == Some(0.) {
                    ("Zero".into(), p.gold)
                } else if norm
                    .is_some_and(|x| x > self.settings.large_grad || x < self.settings.small_grad)
                {
                    (format!("{} · outside range", fmt(&v["norm"])), p.gold)
                } else {
                    (fmt(&v["norm"]), p.purple)
                };
                item = item
                    .child(
                        row()
                            .justify_between()
                            .child(label(fmt(&v["name"]), p.text).truncate())
                            .child(label(text, tint)),
                    )
                    .child(div().h(px(3.)).rounded_full().bg(rgb(p.border)).when_some(
                        norm.filter(|_| peak > 0.),
                        |d, v| {
                            d.child(
                                div()
                                    .h_full()
                                    .w(relative((v / peak) as f32))
                                    .bg(rgb(tint))
                                    .rounded_full(),
                            )
                        },
                    ));
            }
            item = item.child(
                label(
                    "End of cell · bar length relative to the largest norm",
                    p.sub,
                )
                .text_size(px(11.)),
            );
            area = area.child(item);
        }
        if !l.study.evidence.is_empty() {
            area = area.child(
                card().children(
                    l.study
                        .evidence
                        .iter()
                        .map(|line| label(line.clone(), p.cyan)),
                ),
            );
        }
        for phase in ["update", "layer"] {
            let mut rows = col().gap_1();
            let mut n = 0;
            for (i, e) in l
                .trace
                .iter()
                .enumerate()
                .filter(|(_, e)| e["phase"] == phase)
            {
                n += 1;
                let desc = if phase == "update" {
                    format!(
                        "Δ L2   {}     Δ / weight   {}",
                        fmt(&e["update_norm"]),
                        fmt(&e["ratio"])
                    )
                } else {
                    format!(
                        "{}   μ {}   σ {}",
                        fmt(&e["output"]["shape"]),
                        fmt(&e["output"]["mean"]),
                        fmt(&e["output"]["std"])
                    )
                };
                rows = rows.child(self.finding(i, desc, color(phase), cx));
            }
            if n > 0 {
                area = area
                    .child(heading(if phase == "update" {
                        "PARAMETER WRITES"
                    } else {
                        "LAYER OUTPUTS   /   SAMPLED"
                    }))
                    .child(rows)
            }
        }
        area
    }
}

fn lines_shape(v: &V) -> String {
    if v["shape"].is_null() {
        String::new()
    } else if v["shape"] == v["reference_shape"] {
        fmt(&v["shape"])
    } else {
        format!("{} ≠ {}", v["shape"], v["reference_shape"])
    }
}
