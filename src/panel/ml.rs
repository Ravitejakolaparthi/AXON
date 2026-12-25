//! Read-only ML views. Requests contain names and numeric selectors only.
use super::report::card;
use super::*;

fn items(v: &V) -> &[V] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}
fn join(v: &V, sep: &str) -> String {
    items(v).iter().map(fmt).collect::<Vec<_>>().join(sep)
}
fn index(v: &V) -> usize {
    v.as_u64().unwrap_or_default() as usize
}

pub(super) fn request_button(
    id: impl Into<SharedString>,
    title: impl Into<SharedString>,
    request: V,
    cx: &Context<Axon>,
) -> Stateful<Div> {
    hit(id)
        .px_1()
        .text_size(px(11.))
        .text_color(rgb(palette().cyan))
        .child(title.into())
        .on_click(cx.listener(move |s, _, _, cx| s.send(request.clone(), cx)))
}

fn query(o: &V) -> V {
    let mut req = json!({"cmd":"ml"});
    if o["names"].is_array() {
        req["task"] = o["ml"].clone();
        req["names"] = o["names"].clone();
    } else {
        req["name"] = o["name"].clone();
    }
    for key in ["path", "offset", "column", "threshold", "cell"] {
        if let Some(v) = o.get(key) {
            req[key] = v.clone();
        }
    }
    req
}

fn pager(o: &V, title: &str, key: &str, count: usize, step: usize, cx: &Context<Axon>) -> Div {
    let start = index(&o[key]);
    let end = (start + step).min(count);
    let mut bar = row().justify_between().child(
        label(
            format!(
                "{title}  {start}–{}  ·  {count} total",
                end.saturating_sub(1)
            ),
            palette().sub,
        )
        .text_size(px(11.)),
    );
    let mut nav = row();
    for (text, offset, visible) in [
        ("←", start.saturating_sub(step), start > 0),
        ("→", end, end < count),
    ] {
        if visible {
            let mut req = query(o);
            req[key] = json!(offset);
            nav = nav.child(
                request_button(format!("ml-{key}-{text}"), text, req, cx)
                    .px_2()
                    .bg(rgb(palette().raised)),
            );
        }
    }
    bar = bar.child(nav);
    bar
}

fn properties(v: &V) -> Div {
    let p = palette();
    let mut rows = col().gap_1();
    if let Some(pairs) = v.as_object() {
        for (key, value) in pairs {
            let text = if value.is_array() {
                join(value, ", ")
            } else {
                fmt(value)
            };
            rows = rows.child(
                row()
                    .flex_wrap()
                    .justify_between()
                    .child(label(key.clone(), p.sub))
                    .child(label(text, p.text)),
            );
        }
    }
    rows
}

fn model(o: &V, cx: &Context<Axon>) -> Div {
    let p = palette();
    let path = items(&o["path"]);
    let mut area = col().gap_2();
    if !path.is_empty() {
        let mut req = query(o);
        req["path"] = json!(&path[..path.len() - 1]);
        area = area.child(request_button(
            "ml-parent",
            format!("←  {}", join(&o["trail"], " › ")),
            req,
            cx,
        ));
    }
    area = area.child(
        row()
            .justify_between()
            .flex_wrap()
            .child(
                label(fmt(&o["type"]), p.text)
                    .text_size(px(15.))
                    .font_weight(FontWeight::SEMIBOLD),
            )
            .child(label(
                fmt(&o["status"]),
                if o["status"] == "Fitted" {
                    p.green
                } else {
                    p.sub
                },
            )),
    );
    if let Some(message) = o["notice"].as_str() {
        area = area.child(label(message.to_owned(), p.gold));
    }
    let mut pipeline = col()
        .rounded(px(9.))
        .border_1()
        .border_color(rgb(p.border))
        .bg(rgb(p.bg))
        .p_1();
    for (i, step) in items(&o["steps"]).iter().enumerate() {
        let mut next = path.to_vec();
        next.push(json!(i));
        let req = json!({"cmd":"ml","name":o["name"],"path":next});
        let mut subtitle = fmt(&step["status"]);
        if step["inputs"].is_number() {
            let _ = write!(subtitle, "   ·   {} inputs", step["inputs"]);
        }
        if step["outputs"].is_number() {
            let _ = write!(subtitle, " → {}", step["outputs"]);
        }
        if i > 0 {
            pipeline = pipeline.child(div().h(px(1.)).mx_2().bg(rgb(p.border)));
        }
        pipeline = pipeline.child(
            hit(format!("ml-step-{i}"))
                .p_2()
                .gap_2()
                .child(label(format!("{:02}", i + 1), p.sub))
                .child(
                    col()
                        .flex_1()
                        .gap_1()
                        .child(
                            row()
                                .gap_2()
                                .child(label(fmt(&step["type"]), p.text).truncate())
                                .when(
                                    fmt(&step["name"]).to_lowercase()
                                        != fmt(&step["type"]).to_lowercase(),
                                    |r| r.child(label(fmt(&step["name"]), p.sub).truncate()),
                                ),
                        )
                        .child(label(subtitle, p.sub).text_size(px(11.))),
                )
                .when(step["available"] == true, |b| {
                    b.child(icon("chevron-right", p.cyan))
                        .on_click(cx.listener(move |s, _, _, cx| s.send(req.clone(), cx)))
                }),
        );
    }
    if !items(&o["steps"]).is_empty() {
        area = area.child(pipeline);
    }
    for (key, title) in [("best", "BEST PARAMETERS"), ("facts", "LEARNED STATE")] {
        if o[key].as_object().is_some_and(|m| !m.is_empty()) {
            area = area
                .child(heading(title))
                .child(card().child(properties(&o[key])));
        }
    }
    let search = &o["search"];
    if let Some(notice) = search["notice"].as_str() {
        area = area.child(label(notice.to_string(), p.gold));
    } else if search.is_object() {
        area = area
            .child(heading("CROSS-VALIDATION   ·   TOP SCORES"))
            .child(label(
                format!(
                    "{} of {} trials checked  ·  {} non-finite",
                    search["checked"], search["total"], search["failed"]
                ),
                p.sub,
            ));
        for trial in items(&search["trials"]) {
            area = area.child(
                card()
                    .child(
                        row()
                            .flex_wrap()
                            .justify_between()
                            .child(label(
                                format!(
                                    "#{}   {} ± {}",
                                    trial["index"],
                                    fmt(&trial["score"]),
                                    fmt(&trial["std"])
                                ),
                                p.green,
                            ))
                            .child(label(format!("{} s / fit", fmt(&trial["seconds"])), p.sub)),
                    )
                    .child(properties(&trial["params"])),
            );
        }
    }
    for series in items(&o["vectors"]) {
        let vals = items(&series["values"]);
        let max = vals
            .iter()
            .filter_map(V::as_f64)
            .map(f64::abs)
            .fold(f64::EPSILON, f64::max);
        let mut group = card()
            .child(label(fmt(&series["title"]), p.text).font_weight(FontWeight::SEMIBOLD))
            .child(
                label(
                    format!(
                        "{}   ·   {}{}",
                        fmt(&series["shape"]),
                        if series["ranked"] == true {
                            "Ranked by |value| over "
                        } else {
                            "Showing "
                        },
                        series["checked"]
                    ),
                    p.sub,
                )
                .text_size(px(11.)),
            );
        if series["title"]
            .as_str()
            .is_some_and(|t| t.starts_with("Training loss"))
        {
            let values = vals.iter().filter_map(V::as_f64).collect::<Vec<_>>();
            area = area.child(group.child(training_view::overlay(&values, &[])));
            continue;
        }
        for (i, v) in vals.iter().enumerate() {
            let x = v.as_f64().unwrap_or_default();
            let color = if x < 0. { p.purple } else { p.cyan };
            group = group.child(
                row()
                    .gap_2()
                    .child(
                        label(fmt(&series["labels"][i]), p.sub)
                            .w(relative(0.32))
                            .truncate(),
                    )
                    .child(
                        div().flex_1().rounded_md().bg(rgb(p.raised)).child(
                            div()
                                .rounded_md()
                                .h(px(5.))
                                .w(relative((x.abs() / max) as f32))
                                .bg(rgb(color)),
                        ),
                    )
                    .child(label(fmt(v), color).w(px(74.)).text_right()),
            );
        }
        area = area.child(group);
    }
    area.child(heading("CONFIGURATION"))
        .child(card().child(properties(&o["params"])))
}

fn table_cell(text: String, color: u32, width: f32) -> Div {
    label(text, color)
        .text_size(px(11.))
        .flex_none()
        .w(px(width))
        .text_right()
        .truncate()
}

fn array(o: &V, cx: &Context<Axon>) -> Div {
    let p = palette();
    let start = index(&o["column"]);
    let mut area = col()
        .gap_2()
        .child(
            row()
                .justify_between()
                .flex_wrap()
                .child(
                    label(
                        format!("{}   ·   {}", fmt(&o["shape"]), fmt(&o["dtype"])),
                        p.text,
                    )
                    .text_size(px(14.)),
                )
                .child(request_button(
                    "ml-tensor",
                    "Tensor view ↗",
                    json!({"cmd":"inspect","name":o["name"]}),
                    cx,
                )),
        )
        .child(label(
            format!(
                "{} B   ·   {}   ·   {}   ·   strides {}",
                o["bytes"],
                if o["owns"] == true { "owner" } else { "view" },
                if o["writable"] == true {
                    "writable"
                } else {
                    "read only"
                },
                fmt(&o["strides"])
            ),
            p.sub,
        ));
    if !items(&o["aliases"]).is_empty() {
        area = area.child(label(
            format!("May share storage with {}", join(&o["aliases"], ", ")),
            p.gold,
        ));
    }
    area = area.child(pager(o, "Columns", "column", index(&o["width"]), 6, cx));
    let columns = items(&o["columns"]);
    let header = |width| {
        row()
            .flex_none()
            .child(table_cell("#".into(), p.sub, 45.))
            .children(
                columns
                    .iter()
                    .map(|v| table_cell(fmt(&v["index"]), p.cyan, width)),
            )
    };
    let mut table = col().gap_1().child(header(66.));
    for (i, values) in items(&o["preview"]).iter().enumerate() {
        let mut line = row().flex_none().child(table_cell(
            (i + index(&o["offset"])).to_string(),
            p.sub,
            45.,
        ));
        for (j, v) in items(values).iter().enumerate() {
            let tip = fmt(v);
            line = line.child(
                table_cell(tip.clone(), if v.is_null() { p.gold } else { p.text }, 66.)
                    .id(format!("ml-value-{i}-{j}"))
                    .tooltip(move |w, cx| {
                        component::tooltip::Tooltip::new(tip.clone()).build(w, cx)
                    }),
            );
        }
        table = table.child(line);
    }
    area = area
        .child(
            table
                .id("ml-preview")
                .overflow_x_scroll()
                .bg(rgb(p.paper))
                .rounded_md()
                .p_2(),
        )
        .child(pager(o, "Rows", "offset", index(&o["rows"]), 10, cx))
        .child(heading(&format!(
            "PROFILE   ·   {} / {} ROWS",
            o["sampled"], o["rows"]
        )));
    if o["correlation"].is_array() {
        let mut matrix = col().gap_1().child(header(39.));
        for (i, values) in items(&o["correlation"]).iter().enumerate() {
            let mut line = row().child(table_cell((i + start).to_string(), p.cyan, 45.));
            for v in items(values) {
                let x = v.as_f64().unwrap_or_default();
                line = line.child(
                    table_cell(
                        if v.is_null() {
                            "—".into()
                        } else {
                            format!("{x:.2}")
                        },
                        if x.abs() > 0.5 { 0x10161e } else { 0xffffff },
                        39.,
                    )
                    .bg(rgb(heat(x, 0)))
                    .rounded_sm()
                    .pr_1(),
                );
            }
            matrix = matrix.child(line);
        }
        area = area
            .child(label(
                format!("Pearson correlation  ·  {} complete rows", o["complete"]),
                p.sub,
            ))
            .child(matrix.id("ml-correlation").overflow_x_scroll());
    }
    for c in columns {
        let bad = index(&c["invalid"]);
        let mut block = card().child(
            row()
                .justify_between()
                .flex_wrap()
                .child(label(format!("Column {}", c["index"]), p.cyan))
                .child(label(
                    format!("{} unique  ·  {bad} invalid", c["unique"]),
                    if bad > 0 { p.gold } else { p.sub },
                )),
        );
        if c["hist"].is_array() {
            block = block.child(show_svg(chart(c, 2, 0), 64.)).child(
                row()
                    .justify_between()
                    .child(label(fmt(&c["min"]), p.sub))
                    .child(label(fmt(&c["max"]), p.sub)),
            );
        }
        if c["mean"].is_number() {
            block = block
                .child(
                    row()
                        .flex_wrap()
                        .justify_between()
                        .child(label(
                            format!("μ {}   σ {}", fmt(&c["mean"]), fmt(&c["std"])),
                            p.text,
                        ))
                        .child(label(format!("Median {}", fmt(&c["median"])), p.text)),
                )
                .child(
                    label(format!("{} outside 1.5 × IQR fences", c["outliers"]), p.sub)
                        .text_size(px(11.)),
                );
        }
        for pair in items(&c["frequencies"]) {
            block = block.child(
                row()
                    .justify_between()
                    .child(label(fmt(&pair[0]), p.sub).truncate())
                    .child(label(
                        format!(
                            "{}   ·   {:.1}%",
                            pair[1],
                            100. * index(&pair[1]) as f64 / index(&o["sampled"]).max(1) as f64
                        ),
                        p.text,
                    )),
            );
        }
        area = area.child(block);
    }
    area.child(button(
        "Audit dataset",
        "",
        "Audit duplicates and splits",
        p.cyan,
        cx,
    ))
}

fn paired_plot(values: &V, curve: bool) -> Div {
    let p = palette();
    let pairs = items(values);
    let (mut lo, mut hi) = if curve {
        (0., 1.)
    } else {
        (f64::INFINITY, f64::NEG_INFINITY)
    };
    for v in pairs.iter().flat_map(items).filter_map(V::as_f64) {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let normalize = |v: f64| if hi > lo { (v - lo) / (hi - lo) } else { 0.5 };
    let mut body = format!(
        r##"<path d="M6 128 L314 6" stroke="#{:06x}" stroke-dasharray="4 4"/>"##,
        p.sub
    );
    let mut points = String::new();
    for pair in pairs {
        if let (Some(a), Some(b)) = (pair[0].as_f64(), pair[1].as_f64()) {
            let x = 6. + 308. * normalize(a);
            let y = 128. - 122. * normalize(b);
            if curve {
                let _ = write!(points, "{x:.2},{y:.2} ");
            } else {
                let _ = write!(
                    body,
                    r##"<circle cx="{x:.2}" cy="{y:.2}" r="2.5" fill="#{:06x}" opacity=".65"/>"##,
                    p.cyan
                );
            }
        }
    }
    if curve {
        let _ = write!(
            body,
            r##"<polyline points="{points}" stroke="#{:06x}" stroke-width="2" fill="none"/>"##,
            p.cyan
        );
    }
    col().child(show_svg(svg(&body, 134), 134.)).child(
        row()
            .justify_between()
            .child(label(fmt(&json!(lo)), p.sub))
            .child(
                label(
                    if curve {
                        "False positive rate →   ·   True positive rate ↑".into()
                    } else {
                        format!("Actual →   ·   Predicted ↑   ·   {} points", pairs.len())
                    },
                    p.sub,
                )
                .text_size(px(10.)),
            )
            .child(label(fmt(&json!(hi)), p.sub)),
    )
}

fn evaluation(o: &V, cx: &Context<Axon>) -> Div {
    let p = palette();
    let mut area = col().gap_2().child(
        card()
            .child(label(
                format!("{} rows   ·   {}", o["rows"], join(&o["names"], "  →  ")),
                p.cyan,
            ))
            .child(properties(&o["metrics"])),
    );
    if let Some(t) = o["threshold"].as_u64() {
        let mut bar = row()
            .child(label(format!("Threshold   {t}%"), p.text))
            .child(div().flex_1());
        for (label, v) in [
            ("−5", t.saturating_sub(5)),
            ("50", 50),
            ("+5", (t + 5).min(100)),
        ] {
            let mut req = query(o);
            req["threshold"] = json!(v);
            req["offset"] = json!(0);
            bar = bar.child(
                request_button(format!("ml-threshold-{label}"), label, req, cx)
                    .px_2()
                    .bg(rgb(p.raised)),
            );
        }
        area = area.child(bar);
        if o["roc"]["auc"].is_number() {
            area = area
                .child(heading(&format!("ROC   ·   AUC {}", fmt(&o["roc"]["auc"]))))
                .child(paired_plot(&o["roc"]["points"], true));
        } else {
            area = area.child(label("ROC needs examples of both classes.", p.sub));
        }
    }
    let labels = items(&o["labels"]);
    if o["matrix"].is_array() {
        area = area.child(heading("Actual ↓    /    Predicted →"));
        let mut matrix = col().gap_1().child(
            row().child(table_cell("".into(), p.sub, 54.)).children(
                labels
                    .iter()
                    .map(|v| table_cell(fmt(v), p.cyan, 50.).text_center()),
            ),
        );
        let max = items(&o["matrix"])
            .iter()
            .flat_map(items)
            .map(index)
            .max()
            .unwrap_or(1)
            .max(1);
        for (i, counts) in items(&o["matrix"]).iter().enumerate() {
            let mut line = row().child(table_cell(fmt(&o["labels"][i]), p.cyan, 54.));
            for (j, count) in items(counts).iter().enumerate() {
                let mut req = query(o);
                req["cell"] = json!([i, j]);
                req["offset"] = json!(0);
                let selected = o["cell"] == req["cell"];
                let intensity = index(count) as f64 / max as f64;
                let tip = format!(
                    "{} → {}   ·   {}",
                    fmt(&o["labels"][i]),
                    fmt(&o["labels"][j]),
                    count
                );
                line = line.child(
                    request_button(format!("ml-count-{i}-{j}"), fmt(count), req, cx)
                        .w(px(50.))
                        .h(px(32.))
                        .justify_center()
                        .flex_none()
                        .px_0()
                        .bg(rgb(heat(if i == j { intensity } else { -intensity }, 0)))
                        .text_color(rgb(if intensity > 0.45 { 0x11161b } else { 0xffffff }))
                        .when(selected, |b| b.border_2().border_color(rgb(p.gold)))
                        .tooltip(move |w, cx| {
                            component::tooltip::Tooltip::new(tip.clone()).build(w, cx)
                        }),
                );
            }
            matrix = matrix.child(line);
        }
        area = area.child(card().child(matrix.id("ml-matrix").overflow_x_scroll()));
        if o["cell"].is_array() {
            let mut req = query(o);
            if let Some(m) = req.as_object_mut() {
                m.remove("cell");
            }
            req["offset"] = json!(0);
            area = area.child(
                row()
                    .flex_wrap()
                    .justify_between()
                    .child(label(
                        format!(
                            "{} → {}",
                            fmt(&o["labels"][index(&o["cell"][0])]),
                            fmt(&o["labels"][index(&o["cell"][1])])
                        ),
                        p.gold,
                    ))
                    .child(request_button("ml-errors", "All mistakes", req, cx)),
            );
        } else {
            area = area.child(heading("MISCLASSIFIED ROWS"));
        }
        let n = index(&o["matches"]);
        area = if n > 0 {
            area.child(pager(o, "Matches", "offset", n, 10, cx))
        } else {
            area.child(label("No matching rows", p.sub))
        };
    } else {
        area = area
            .child(heading("ACTUAL VS PREDICTED"))
            .child(paired_plot(&o["scatter"], false))
            .child(heading("RESIDUALS   ·   ACTUAL − PREDICTED"))
            .child(show_svg(chart(o, 2, 0), 95.))
            .child(
                row()
                    .justify_between()
                    .child(label(fmt(&o["low"]), p.sub))
                    .child(label(fmt(&o["high"]), p.sub)),
            )
            .child(heading("LARGEST ABSOLUTE ERRORS"));
    }
    if o["names"][2].is_string() {
        area = area.child(label(
            format!("{}   ·   first six columns", fmt(&o["names"][2])),
            p.sub,
        ));
    }
    for sample in items(&o["examples"]) {
        let mut line = row()
            .flex_wrap()
            .child(label(format!("#{}", sample["index"]), p.sub))
            .child(label(
                format!(
                    "{}  →  {}",
                    fmt(&sample["actual"]),
                    fmt(&sample["predicted"])
                ),
                p.text,
            ));
        if sample["probability"].is_number() {
            line = line.child(label(
                format!("P(1) {}", fmt(&sample["probability"])),
                p.sub,
            ));
        }
        if sample["error"].is_number() {
            line = line.child(label(format!("Δ {}", fmt(&sample["error"])), p.gold));
        }
        area = area.child(
            card()
                .p_2()
                .child(line)
                .when(!items(&sample["values"]).is_empty(), |c| {
                    c.child(label(join(&sample["values"], "   "), p.sub))
                }),
        );
    }
    if !labels.is_empty() {
        area = area.child(heading("PER CLASS   ·   UNDEFINED SCORES USE ZERO"));
        for (i, stats) in items(&o["classes"]).iter().enumerate() {
            area = area.child(
                card()
                    .child(label(
                        format!("{}   ·   {} actual", fmt(&o["labels"][i]), stats[0]),
                        p.cyan,
                    ))
                    .child(label(
                        format!(
                            "Precision {}   Recall {}   F1 {}",
                            fmt(&stats[1]),
                            fmt(&stats[2]),
                            fmt(&stats[3])
                        ),
                        p.text,
                    )),
            );
        }
    }
    area
}

impl Axon {
    pub(super) fn ml_tabs(&self, width: f32, cx: &Context<Self>) -> Div {
        let p = palette();
        let mut tabs = row()
            .px_3()
            .gap_3()
            .border_b_1()
            .border_color(rgb(p.border))
            .flex_none()
            .when(width < 385., |r| r.px_1().gap_1().text_size(px(11.)));
        let task = self.tab().lens.ml["ml"].as_str().unwrap_or_default();
        for (key, title, action) in [
            ("", "Inspect", "ML inspector"),
            ("classification", "Classify", "Evaluate classification"),
            (
                "probability",
                if width < 320. {
                    "Prob."
                } else {
                    "Probabilities"
                },
                "Evaluate probabilities",
            ),
            (
                "regression",
                if width < 320. {
                    "Regress"
                } else {
                    "Regression"
                },
                "Evaluate regression",
            ),
        ] {
            let active = if key.is_empty() {
                matches!(task, "" | "model" | "array")
            } else {
                task == key
            };
            tabs = tabs.child(
                hit(format!("ml-tab-{key}"))
                    .px_1()
                    .py_2()
                    .rounded_none()
                    .border_b_2()
                    .border_color(rgb(if active { p.text } else { p.side }))
                    .child(label(title, if active { p.text } else { p.sub }))
                    .on_click(cx.listener(move |s, _, w, cx| s.action(action, w, cx))),
            );
        }
        tabs
    }

    pub(super) fn ml_panel(&self, cx: &Context<Self>) -> Div {
        let lens = &self.tab().lens;
        let o = &lens.ml;
        let p = palette();
        let mut area = col().gap_2();
        if let Some(error) = o["error"].as_str() {
            area = area.child(label(error.to_owned(), p.red));
        }
        if !o["ml"].is_string() {
            area = area.child(
                row()
                    .justify_between()
                    .child(label("Live variables", p.text).font_weight(FontWeight::SEMIBOLD))
                    .child(button("ML inspector", "search", "Choose variable", p.sub, cx).px_1()),
            );
            if !lens.vars.iter().any(|v| v["ml_kind"].is_string()) {
                area = area.child(label(
                    "Run a cell to inspect a NumPy array or a fitted model.",
                    p.sub,
                ));
            }
            for (i, v) in lens
                .vars
                .iter()
                .filter(|v| v["ml_kind"].is_string())
                .take(16)
                .enumerate()
            {
                let description = if v["shape"].is_array() {
                    format!("{}   {}", fmt(&v["dtype"]), fmt(&v["shape"]))
                } else {
                    fmt(&v["type"])
                };
                area = area.child(
                    request_button(
                        format!("ml-var-{i}"),
                        fmt(&v["name"]),
                        json!({"cmd":"ml","name":v["name"]}),
                        cx,
                    )
                    .justify_between()
                    .child(label(description, p.sub).truncate()),
                );
            }
            return area.child(button("Open ML example", "", "Open ML example", p.cyan, cx).px_1());
        }
        let title = match o["ml"].as_str() {
            Some("classification") => "Classification".into(),
            Some("probability") => "Binary probabilities".into(),
            Some("regression") => "Regression".into(),
            _ => fmt(&o["name"]),
        };
        area = area.child(
            row()
                .child(
                    label(title, p.text)
                        .font_weight(FontWeight::SEMIBOLD)
                        .flex_1()
                        .truncate(),
                )
                .child(button("ML inspector", "search", "", p.sub, cx).px_1())
                .child(
                    request_button("ml-refresh", "", query(o), cx)
                        .child(icon("refresh-cw", p.sub))
                        .tooltip(|w, cx| component::tooltip::Tooltip::new("Refresh").build(w, cx)),
                ),
        );
        if lens.ml_stale {
            return area.child(label(
                "The kernel ran another cell. Refresh to inspect current values.",
                p.gold,
            ));
        }
        area.child(match o["ml"].as_str() {
            Some("model") => model(o, cx),
            Some("array") => array(o, cx),
            _ => evaluation(o, cx),
        })
    }
}
