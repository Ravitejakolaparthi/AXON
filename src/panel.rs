//! Replay reads only recorded JSON. It never sends an execution request.
use super::*;
use std::fmt::Write;
use ui::*;

const SPEEDS: [&str; 5] = ["¼×", "½×", "1×", "2×", "4×"];
const PHASES: [&str; 5] = ["forward", "layer", "backward", "accumulate", "update"];
fn color(phase: &str) -> u32 {
    match phase {
        "forward" => palette().cyan,
        "layer" => palette().blue,
        "backward" | "accumulate" => palette().purple,
        "update" => palette().green,
        _ => palette().sub,
    }
}
fn fmt(v: &V) -> String {
    match v {
        V::Null => "—".into(),
        V::String(s) => s.clone(),
        V::Number(n) if n.is_f64() => {
            let x = n.as_f64().unwrap_or_default();
            if x != 0. && !(0.001..10000.).contains(&x.abs()) {
                format!("{x:.3e}")
            } else {
                format!("{x:.4}")
            }
        }
        _ => v.to_string(),
    }
}
fn statistic(k: &str, v: &V) -> Div {
    row()
        .justify_between()
        .py(px(2.))
        .child(label(k.to_owned(), palette().sub))
        .child(label(fmt(v), palette().text))
}
fn heading(s: &str) -> Div {
    label(s.to_string(), palette().sub)
        .text_size(px(11.))
        .mt_2()
        .mb_1()
}
fn heat(x: f64, scale: usize) -> u32 {
    let rgb = match scale {
        1 => [139., 156., 255.],
        2 => [93., 214., 160.],
        _ if x < 0. => [231., 113., 152.],
        _ => [86., 200., 216.],
    };
    rgb.iter().fold(0, |n, c| {
        n * 256 + (26. + (c - 26.) * x.abs().clamp(0., 1.).sqrt()) as u32
    })
}
fn svg(body: &str, height: usize) -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="640" height="{}" viewBox="0 0 320 {height}"><rect width="320" height="{height}" fill="#101218"/>{body}</svg>"##,
        height * 2
    )
}
fn show_svg(data: String, h: f32) -> AnyElement {
    img(Arc::new(Image::from_bytes(
        ImageFormat::Svg,
        data.into_bytes(),
    )))
    .object_fit(ObjectFit::Contain)
    .w_full()
    .h(px(h))
    .into_any_element()
}
fn architecture(v: &V) -> String {
    let mut body = String::new();
    let mut y = 10;
    for layer in v["layers"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|l| l["weight"]["rank"] == 2)
        .take(10)
    {
        let w = layer.get("tile").unwrap_or(&layer["weight"]);
        let width = w["shape"][1].as_u64().unwrap_or(0) as usize;
        let rows = w["shape"][0].as_u64().unwrap_or(0) as usize;
        if width == 0 || rows == 0 {
            continue;
        }
        let left = width.min(8);
        let right = rows.min(8);
        let mut nodes = String::new();
        for (x, n) in [(56, left), (264, right)] {
            for i in 0..n {
                let cy = y + 10 + i * 16 + (8 - n) * 8;
                let _ = write!(
                    nodes,
                    r##"<circle cx="{x}" cy="{cy}" r="5" fill="#202939" stroke="#8b9cff" stroke-width="1.5"/>"##
                );
            }
        }
        for a in 0..left {
            for b in 0..right {
                let index = b * width + a;
                if w["sampled"] == true {
                    continue;
                }
                if let Some(value) = w["values"][index].as_f64() {
                    let c = heat(
                        value
                            / w["max"]
                                .as_f64()
                                .unwrap_or(1.)
                                .abs()
                                .max(w["min"].as_f64().unwrap_or(0.).abs())
                                .max(1e-12),
                        0,
                    );
                    let _ = write!(
                        body,
                        r##"<path d="M56 {} L264 {}" stroke="#{c:06x}" stroke-opacity=".72"/>"##,
                        y + 10 + a * 16 + (8 - left) * 8,
                        y + 10 + b * 16 + (8 - right) * 8
                    );
                }
            }
        }
        body += &nodes;
        y += 143;
    }
    svg(&body, y)
}
fn chart(v: &V, view: usize, scale: usize) -> String {
    let Some(vals) = v[if view == 2 { "hist" } else { "values" }].as_array() else {
        return svg("", 120);
    };
    let mut s = String::new();
    let max = vals
        .iter()
        .filter_map(V::as_f64)
        .map(f64::abs)
        .fold(1e-15, f64::max);
    let n = vals.len().max(1);
    let width = 320. / n as f64;
    let mut prev = None;
    for (i, val) in vals.iter().enumerate() {
        let Some(value) = val.as_f64() else {
            prev = None;
            continue;
        };
        let x = i as f64 * width;
        let y = if view == 2 {
            119. - value / max * 116.
        } else {
            60. - value / max * 56.
        };
        if view == 1 {
            if let Some((a, b)) = prev {
                let _ = write!(
                    s,
                    r##"<path d="M{a} {b} L{x} {y}" stroke="#56c8d8" fill="none" stroke-width="1.5"/>"##
                );
            }
            prev = Some((x, y));
        } else {
            let base = if view == 2 { 120. } else { 60. };
            let fill = heat(value / max, scale);
            let _ = write!(
                s,
                r##"<rect x="{x}" y="{}" width="{}" height="{}" fill="#{fill:06x}"/>"##,
                y.min(base),
                width * 0.92,
                (base - y).abs().max(0.7)
            );
        }
    }
    svg(&s, 120)
}
fn columns(v: &V) -> usize {
    v["grid"][1]
        .as_u64()
        .or_else(|| v["shape"].as_array()?.last()?.as_u64())
        .unwrap_or(1)
        .clamp(1, 32) as usize
}
fn heatmap(v: &V, scale: usize) -> String {
    let vals = v["values"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let n = columns(v);
    let unit = 320. / n as f64;
    let max = vals
        .iter()
        .filter_map(V::as_f64)
        .map(f64::abs)
        .fold(1e-15, f64::max);
    let mut body = String::new();
    for (i, value) in vals.iter().enumerate() {
        let c = value
            .as_f64()
            .map(|x| heat(x / max, scale))
            .unwrap_or(palette().gold);
        let _ = write!(
            body,
            r##"<rect x="{}" y="{}" width="{unit}" height="{unit}" fill="#{c:06x}"/>"##,
            (i % n) as f64 * unit,
            (i / n) as f64 * unit
        );
    }
    svg(
        &body,
        (unit * vals.len().div_ceil(n) as f64).ceil().max(1.) as usize,
    )
}
fn plot(v: &V, view: usize, scale: usize) -> String {
    if v["layers"].is_array() {
        architecture(v)
    } else if view == 0 && v["rank"].as_u64().unwrap_or(0) >= 2 {
        heatmap(v, scale)
    } else {
        chart(v, view, scale)
    }
}
fn formula(op: &str) -> &'static str {
    match op {
        "mm" | "bmm" => "Cᵢⱼ = Σₖ Aᵢₖ Bₖⱼ",
        "addmm" => "Y = βB + α(XW)",
        "tanh" | "tanh_backward" => "y = tanh(x)   ·   ∂y/∂x = 1 − y²",
        "relu" | "threshold_backward" => "y = max(0, x)   ·   ReLU slope = 1[x > 0]",
        "sigmoid" | "sigmoid_backward" => "σ(x) = 1 / (1 + exp(−x))   ·   σ′ = σ(1 − σ)",
        "_softmax" => "pᵢ = exp(xᵢ) / Σⱼ exp(xⱼ)",
        "native_batch_norm" => "γ (x − μ) / √(σ² + ε) + β",
        "_log_softmax" => "log pᵢ = xᵢ − log Σⱼ exp(xⱼ)",
        "nll_loss_forward" => "Negative log likelihood on target classes",
        "index" | "embedding" => "Gather entries at the supplied indices",
        "view" | "reshape" => "Change shape while preserving element order",
        "permute" | "transpose" | "t" => "Reorder axes using tensor strides",
        "sum" | "mean" => "Reduce across the selected dimensions",
        "cat" => "Join inputs along one axis",
        "add" | "mul" => "Elementwise operation with compatible dimensions broadcast",
        _ => "",
    }
}
fn operands(e: &V) -> Vec<(String, &V)> {
    let mut sources = vec![("Output".to_owned(), &e["output"])];
    if let Some(inputs) = e["operands"].as_array() {
        for (i, t) in inputs.iter().enumerate() {
            sources.push((format!("Input {}", i + 1), t))
        }
    }
    for k in [
        "before",
        "gradient",
        "momentum_buffer",
        "exp_avg",
        "exp_avg_sq",
    ] {
        if let Some(v) = e.get(k) {
            sources.push((k.into(), v))
        }
    }
    sources
}
fn png(svg: &str) -> anyhow::Result<Vec<u8>> {
    let tree = resvg::usvg::Tree::from_str(svg, &Default::default())?;
    let size = tree.size().to_int_size();
    let mut pixmap = resvg::tiny_skia::Pixmap::new(size.width(), size.height())
        .ok_or_else(|| anyhow::anyhow!("Invalid dimensions"))?;
    resvg::render(&tree, Default::default(), &mut pixmap.as_mut());
    Ok(pixmap.encode_png()?)
}
fn graph_svg(l: &Lens) -> String {
    let mut body = String::new();
    let start = l.step.saturating_sub(12);
    let end = (l.step + 14).min(l.trace.len());
    for index in start..end {
        let e = &l.trace[index];
        let c = color(&lines(&e["phase"]));
        let y = (index - start) * 36 + 17;
        let op = lines(&e["op"])
            .chars()
            .filter(|c| c.is_alphanumeric() || matches!(c, '_' | '.'))
            .take(22)
            .collect::<String>();
        let _ = write!(
            body,
            r##"<rect x="92" y="{}" width="220" height="26" rx="4" stroke="#{c:06x}" fill="{}"/><text x="99" y="{}" font-size="12" fill="#e6eaf0" font-family="monospace">#{}  {op}</text>"##,
            y - 13,
            if index == l.step {
                "#343c57"
            } else {
                "#171a22"
            },
            y + 4,
            index + 1
        );
        for parent in e["parents"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(V::as_u64)
            .map(|v| v as usize)
            .filter(|p| *p >= start && *p < index)
        {
            let py = (parent - start) * 36 + 17;
            let x = 84 - (index - parent).min(25) * 3;
            let _ = write!(
                body,
                r##"<path d="M92 {py} H{x} V{y} H92 l-5 -4 m5 4 l-5 4" stroke="#{c:06x}" fill="none"/>"##
            );
        }
    }
    svg(&body, (end - start) * 36)
}
impl Lens {
    pub fn step_to(&mut self, target: usize) {
        self.playing = false;
        self.step = target.min(self.trace.len().saturating_sub(1));
        self.operand = 0;
    }
}
impl Axon {
    pub fn export_view(&mut self, cmd: &str, cx: &mut Context<Self>) {
        let l = &self.tab().lens;
        let data = if cmd == "Export graph" && !l.trace.is_empty() {
            graph_svg(l)
        } else {
            let v = if l.page == 0 {
                &l.object
            } else if let Some(event) = l.trace.get(l.step) {
                operands(event)
                    .get(l.operand)
                    .map(|x| x.1)
                    .unwrap_or(&event["output"])
            } else {
                return;
            };
            if !v["values"].is_array() && !v["layers"].is_array() {
                self.message = "Select a tensor or model".into();
                return;
            }
            plot(v, l.view, l.scale)
        };
        let raster = cmd == "Export PNG";
        let ext = if raster { "png" } else { "svg" };
        let p = self.dir.join(format!(
            "axon-{}.{ext}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis()
        ));
        cx.spawn(async move |weak, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let bytes = if raster {
                        png(&data)?
                    } else {
                        data.into_bytes()
                    };
                    axon_notebook::create_new(&p, &bytes)?;
                    Ok::<_, anyhow::Error>(format!("Saved {}", p.display()))
                })
                .await;
            let _ = weak.update(cx, |s, cx| {
                s.message = result.unwrap_or_else(|e| e.to_string());
                cx.notify()
            });
        })
        .detach()
    }
    fn play(&mut self, cx: &mut Context<Self>) {
        let t = self.current();
        let id = t.id;
        let l = &mut t.lens;
        l.playing = !l.playing;
        if !l.playing {
            return;
        }
        if l.step + 1 >= l.trace.len() {
            l.step = 0
        }
        cx.spawn(async move |weak, cx| {
            loop {
                let Ok(Some(speed)) = weak.update(cx, |s, _| {
                    s.tabs
                        .iter()
                        .find(|t| t.id == id && t.lens.playing)
                        .map(|t| t.lens.speed)
                }) else {
                    break;
                };
                cx.background_executor()
                    .timer(Duration::from_millis(1800 >> speed))
                    .await;
                if weak
                    .update(cx, |s, cx| {
                        let Some(t) = s.tabs.iter_mut().find(|t| t.id == id && t.lens.playing)
                        else {
                            return false;
                        };
                        if t.lens.step + 1 < t.lens.trace.len() {
                            t.lens.step += 1
                        } else {
                            t.lens.playing = false
                        }
                        cx.notify();
                        t.lens.playing
                    })
                    .ok()
                    != Some(true)
                {
                    break;
                }
            }
        })
        .detach()
    }
    fn timeline(&self, cx: &Context<Self>) -> Div {
        let l = &self.tab().lens;
        let n = l.trace.len();
        let mut controls = row().justify_between();
        for (i, name) in [
            "skip-back",
            "chevron-left",
            if l.playing { "pause" } else { "play" },
            "chevron-right",
            "skip-forward",
        ]
        .iter()
        .enumerate()
        {
            controls = controls.child(
                hit(format!("replay-{i}"))
                    .child(icon(
                        name,
                        if i == 2 {
                            palette().green
                        } else {
                            palette().text
                        },
                    ))
                    .on_click(cx.listener(move |s, _, _, cx| {
                        if i == 2 {
                            s.play(cx)
                        } else {
                            let l = &mut s.current().lens;
                            l.playing = false;
                            l.step_to(match i {
                                0 => 0,
                                1 => l.step.saturating_sub(1),
                                3 => (l.step + 1).min(n - 1),
                                _ => n - 1,
                            })
                        }
                        cx.notify()
                    })),
            )
        }
        controls = controls.child(hit("speed").child(SPEEDS[l.speed]).on_click(cx.listener(
            |s, _, _, cx| {
                let l = &mut s.current().lens;
                l.speed = (l.speed + 1) % SPEEDS.len();
                cx.notify()
            },
        )));
        let mut bar = row().gap_0().h(px(17.)).w_full();
        let steps = n.min(80);
        for j in 0..steps {
            let idx = j * (n - 1) / (steps - 1).max(1);
            let phase = lines(&l.trace[idx]["phase"]);
            bar = bar.child(
                div()
                    .id(("bar", j))
                    .flex_1()
                    .h(px(if j == l.step * (steps - 1) / (n - 1).max(1) {
                        16.
                    } else {
                        6.
                    }))
                    .cursor_pointer()
                    .bg(rgb(color(&phase)))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |s, _, _, cx| {
                            let l = &mut s.current().lens;
                            l.step_to(idx);
                            l.playing = false;
                            cx.notify()
                        }),
                    )
                    .on_mouse_move(cx.listener(move |s, e: &MouseMoveEvent, _, cx| {
                        if e.pressed_button.is_some() {
                            let l = &mut s.current().lens;
                            l.step_to(idx);
                            l.playing = false;
                            cx.notify()
                        }
                    })),
            )
        }
        let mut jumps = row().flex_wrap();
        for phase in PHASES {
            if let Some(index) = l.trace.iter().position(|v| v["phase"] == phase) {
                jumps = jumps.child(self.node(index, phase.to_string(), cx))
            }
        }
        col()
            .gap_1()
            .child(label(
                format!("RECORDED     {} / {n}", l.step + 1),
                palette().sub,
            ))
            .child(controls)
            .child(bar)
            .child(jumps)
    }
    fn node(&self, index: usize, text: String, cx: &Context<Self>) -> Stateful<Div> {
        let l = &self.tab().lens;
        hit(format!("node-{index}-{text}"))
            .text_color(rgb(color(&lines(&l.trace[index]["phase"]))))
            .when(l.step == index, |r| r.bg(rgb(palette().border)))
            .child(text)
            .on_click(cx.listener(move |s, _, _, cx| {
                let l = &mut s.current().lens;
                l.step_to(index);
                l.playing = false;
                cx.notify()
            }))
    }
    fn tensor_view(&self, v: &V, cx: &Context<Self>) -> Div {
        let l = &self.tab().lens;
        let mut area = col().gap_1();
        if v.is_null() {
            return area;
        }
        area = area.child(
            row()
                .child(label(fmt(&v["shape"]), palette().cyan))
                .child(label(fmt(&v["dtype"]), palette().sub))
                .child(label(fmt(&v["device"]), palette().sub)),
        );
        if v["sampled"] == true {
            area = area.child(label(
                format!("Sampled • {} of {}", v["samples"], v["elements"]),
                palette().gold,
            ))
        }
        if v["notice"].is_string() {
            area = area.child(label(lines(&v["notice"]), palette().gold))
        }
        if v["values"].is_array() {
            let rank = v["rank"].as_u64().unwrap_or(0);
            if rank == 0 {
                area = area.child(label(fmt(&v["values"][0]), palette().cyan).text_size(px(23.)))
            } else {
                let mut views = row().flex_wrap();
                for (i, text) in [
                    if rank >= 2 { "Matrix" } else { "Bars" },
                    "Line",
                    "Histogram",
                    "Grid",
                ]
                .iter()
                .enumerate()
                {
                    views = views.child(
                        hit(format!("view-{i}"))
                            .text_color(rgb(if i == l.view {
                                palette().blue
                            } else {
                                palette().sub
                            }))
                            .child(*text)
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.current().lens.view = i;
                                cx.notify()
                            })),
                    )
                }
                area = area.child(views);
                if (rank >= 2 && l.view == 0) || l.view == 3 {
                    let vals = v["values"].as_array().unwrap();
                    let n = columns(v);
                    let mut grid = col().gap(px(1.));
                    let unit = if l.view == 3 {
                        62.
                    } else {
                        ((self.settings.right - 48.) / n as f32).clamp(6., 42.)
                    } * l.zoom;
                    let max = vals
                        .iter()
                        .filter_map(V::as_f64)
                        .map(f64::abs)
                        .fold(1e-15, f64::max);
                    for (r, chunk) in vals.chunks(n).enumerate() {
                        let mut line = row().gap(px(1.)).flex_none();
                        for (j, x) in chunk.iter().enumerate() {
                            let value = fmt(x);
                            let tip = format!("Preview [{}]   {value}", r * n + j);
                            line = line.child(
                                div()
                                    .id(("val", r * n + j))
                                    .flex_none()
                                    .w(px(unit))
                                    .h(px(unit.min(26.)))
                                    .bg(rgb(x
                                        .as_f64()
                                        .map(|x| heat(x / max, l.scale))
                                        .unwrap_or(palette().gold)))
                                    .hover(|d| d.border_1().border_color(rgb(palette().text)))
                                    .tooltip(move |w, cx| {
                                        component::tooltip::Tooltip::new(tip.clone()).build(w, cx)
                                    })
                                    .when(l.view == 3, |d| d.text_size(px(10.)).child(value)),
                            )
                        }
                        grid = grid.child(line)
                    }
                    area = area.child(
                        div()
                            .id("grid")
                            .min_h(px(26.))
                            .max_h(px(315.))
                            .w_full()
                            .overflow_scroll()
                            .child(grid),
                    );
                } else {
                    area = area.child(show_svg(chart(v, l.view, l.scale), 125.))
                }
                let mut opts = row();
                for (i, k) in ["−", "+", "Palette"].iter().enumerate() {
                    opts = opts.child(hit(format!("plot{i}")).child(*k).on_click(cx.listener(
                        move |s, _, _, cx| {
                            let l = &mut s.current().lens;
                            match i {
                                0 => l.zoom = (l.zoom / 1.3).max(0.45),
                                1 => l.zoom = (l.zoom * 1.3).min(4.),
                                _ => l.scale = (l.scale + 1) % 3,
                            }
                            cx.notify()
                        },
                    )))
                }
                area = area.child(
                    opts.flex_wrap()
                        .child(button("Export PNG", "", "PNG", palette().sub, cx))
                        .child(button(
                            "Export visualization",
                            "download",
                            "SVG",
                            palette().sub,
                            cx,
                        )),
                )
            }
        }
        for k in [
            "rank",
            "elements",
            "bytes",
            "storage_bytes",
            "offset",
            "strides",
            "strides_bytes",
            "contiguous",
            "leaf",
            "requires_grad",
            "grad_fn",
            "grad",
            "projection",
            "min",
            "max",
            "mean",
            "std",
            "median",
            "l1",
            "l2",
            "zero_pct",
            "nan",
            "pos_inf",
            "neg_inf",
        ] {
            if v.get(k).is_some() {
                area = area.child(statistic(k, &v[k]))
            }
        }
        area
    }
    fn inspect_panel(&self, cx: &Context<Self>) -> Div {
        let l = &self.tab().lens;
        let o = &l.object;
        let mut area = col().gap_1().child(button(
            "Inspect",
            "scan",
            "Inspect variable",
            palette().blue,
            cx,
        ));
        if o.is_null() {
            return area
                .child(label(
                    "Select a name in the editor and press Ctrl+I, or choose a live variable.",
                    palette().sub,
                ))
                .child(button(
                    "Variables",
                    "boxes",
                    "Variables",
                    palette().cyan,
                    cx,
                ));
        }
        area = area.child(
            row()
                .child(label(lines(&o["name"]), palette().cyan).text_size(px(17.)))
                .child(label(lines(&o["type"]), palette().sub))
                .child(div().flex_1())
                .child(
                    hit("pin")
                        .child(icon("pin", palette().blue))
                        .on_click(cx.listener(|s, _, _, cx| {
                            let l = &mut s.current().lens;
                            l.pins.insert(0, l.object.clone());
                            l.pins.truncate(6);
                            cx.notify()
                        })),
                ),
        );
        if let Some(layers) = o["layers"].as_array() {
            for k in ["total", "trainable", "frozen", "bytes", "gradient_bytes"] {
                area = area.child(statistic(k, &o[k]))
            }
            if layers.iter().any(|v| v["weight"]["rank"] == 2) {
                area = area
                    .child(heading("DENSE WEIGHTS   ·   UP TO 8 × 8"))
                    .child(show_svg(architecture(o), 230.))
                    .child(label(
                        "Cyan positive · rose negative. Only captured entries have edges.",
                        palette().sub,
                    ))
                    .child(
                        row()
                            .child(button(
                                "Export visualization",
                                "download",
                                "SVG",
                                palette().sub,
                                cx,
                            ))
                            .child(button("Export PNG", "", "PNG", palette().sub, cx)),
                    );
            }
            for (i, layer) in layers.iter().enumerate() {
                area = area.child(
                    hit(format!("layer-{i}"))
                        .child(label(
                            format!("{}  {}", fmt(&layer["name"]), fmt(&layer["type"])),
                            palette().blue,
                        ))
                        .child(fmt(&layer["params"]))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            let l = &mut s.current().lens;
                            l.selected = if l.selected == Some(i) { None } else { Some(i) };
                            cx.notify()
                        })),
                );
                if l.selected == Some(i) {
                    for key in ["training", "device", "inputs", "shared", "bias"] {
                        if layer.get(key).is_some() {
                            area = area.child(statistic(key, &layer[key]))
                        }
                    }
                    if layer["missing_grad"] == true {
                        area =
                            area.child(label("No weight gradient currently stored", palette().gold))
                    }
                    for key in [
                        "output",
                        "weight",
                        "gradient",
                        "running_mean",
                        "running_var",
                    ] {
                        if let Some(x) = layer.get(key) {
                            area = area
                                .child(heading(key))
                                .child(statistic("shape", &x["shape"]))
                                .child(show_svg(chart(x, 2, 0), 80.))
                                .child(statistic("mean", &x["mean"]))
                                .child(statistic("std", &x["std"]))
                                .child(statistic("L2", &x["l2"]))
                        }
                    }
                }
            }
        } else {
            if o.get("preview").is_some() {
                area = area.child(label(fmt(&o["preview"]), palette().text))
            }
            if o["grad"] == true || l.grad {
                area = area.child(
                    hit("grad")
                        .child(label(
                            if l.grad {
                                "Show value"
                            } else {
                                "Show gradient"
                            },
                            palette().purple,
                        ))
                        .on_click(cx.listener(|s, _, _, cx| {
                            let l = &mut s.current().lens;
                            l.grad = !l.grad;
                            let req =
                                json!({"cmd":"inspect","name":l.object["name"],"grad":l.grad});
                            s.send(req, cx)
                        })),
                )
            }
            if let Some(axes) = o["axes"].as_array() {
                for (pos, axis) in axes.iter().enumerate() {
                    let dim = axis.as_u64().unwrap() as usize;
                    let value = o["indices"][pos].as_u64().unwrap_or(0);
                    let mut r = row()
                        .child(label(format!("Axis {dim}   [{value}]"), palette().sub))
                        .child(div().flex_1());
                    for (j, button) in ["−", "+", "Swap ↕"].iter().enumerate() {
                        r = r.child(hit(format!("axis-{pos}-{j}")).child(*button).on_click(
                            cx.listener(move |s, _, _, cx| {
                                let lens = &s.tab().lens;
                                let v = &lens.object;
                                let mut req = json!({
                                    "cmd":"inspect", "name":v["name"], "grad":lens.grad,
                                    "indices":v["indices"], "axes":v["axes"]
                                });
                                let Some(axes) = req["axes"].as_array_mut() else {
                                    return;
                                };
                                let n = axes.len();
                                if pos >= n {
                                    return;
                                }
                                if j == 2 {
                                    let other = (pos + 1) % n;
                                    axes.swap(pos, other);
                                    if let Some(indices) = req["indices"].as_array_mut()
                                        && indices.len() == n
                                    {
                                        indices.swap(pos, other)
                                    }
                                } else {
                                    let step = if pos + 2 >= n { 32 } else { 1 };
                                    req["indices"][pos] = json!(if j == 0 {
                                        value.saturating_sub(step)
                                    } else {
                                        value.saturating_add(step)
                                    });
                                }
                                s.send(req, cx)
                            }),
                        ))
                    }
                    area = area.child(r)
                }
            }
            if let Some(graph) = o["graph"].as_array()
                && let Some(current) = graph.get(l.graph_node)
            {
                area = area.child(heading("AUTOGRAD   ·   UP TO 256 NODES"));
                let edge = |i: usize, arrow: &str| {
                    let v = &graph[i];
                    hit(format!("edge-{arrow}-{i}"))
                        .child(label(
                            format!(
                                "{arrow} #{}   {}   {}",
                                i + 1,
                                fmt(&v["op"]),
                                v["name"].as_str().unwrap_or_default()
                            ),
                            palette().purple,
                        ))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            s.current().lens.graph_node = i;
                            cx.notify()
                        }))
                };
                let mut visited = HashSet::new();
                for p in current["parents"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(V::as_u64)
                {
                    if visited.insert(p) {
                        area = area.child(edge(p as usize, "↓"))
                    }
                }
                area = area.child(
                    label(
                        format!("#{}   {}", l.graph_node + 1, fmt(&current["op"])),
                        palette().text,
                    )
                    .p_2()
                    .bg(rgb(palette().border)),
                );
                for k in ["shape", "name", "grad"] {
                    if current.get(k).is_some() {
                        area = area.child(statistic(k, &current[k]))
                    }
                }
                for (i, v) in graph.iter().enumerate() {
                    if v["parents"]
                        .as_array()
                        .is_some_and(|a| a.contains(&json!(l.graph_node)))
                    {
                        area = area.child(edge(i, "↳"))
                    }
                }
            }
            area = area.child(self.tensor_view(o, cx))
        }
        if !l.pins.is_empty() {
            area = area.child(heading("PINNED SNAPSHOTS"));
            for p in &l.pins {
                area = area.child(label(
                    format!(
                        "{}   {}   μ {}   σ {}",
                        fmt(&p["name"]),
                        fmt(&p["shape"]),
                        fmt(&p["mean"]),
                        fmt(&p["std"])
                    ),
                    palette().cyan,
                ))
            }
        }
        area
    }
    fn trace_panel(&self, cx: &Context<Self>) -> Div {
        let l = &self.tab().lens;
        let mut area = col().gap_1();
        let Some(e) = l.trace.get(l.step) else {
            return area.child(label("Visualize one code cell to record PyTorch operations. Recording is bounded by the configured limits.",palette().sub)).child(button("Visualize","workflow","Visualize selected",palette().cyan,cx));
        };
        area = area.child(self.timeline(cx)).child(button(
            "Search graph",
            "search",
            "Find operation",
            palette().sub,
            cx,
        ));
        if !l.notice.is_empty() {
            area = area.child(label(l.notice.clone(), palette().gold))
        }
        let op = lines(&e["op"]);
        let phase = lines(&e["phase"]);
        area = area
            .child(
                label(
                    format!("{}   ·   {op}", phase.to_uppercase()),
                    color(&phase),
                )
                .text_size(px(15.)),
            )
            .child(label(formula(&op), palette().sub));
        if l.page == 2 {
            area = area
                .child(button(
                    "Export graph",
                    "download",
                    "Export local graph",
                    palette().sub,
                    cx,
                ))
                .child(heading("INPUT DEPENDENCIES"));
            for idx in e["parents"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(V::as_u64)
            {
                let i = idx as usize;
                area = area.child(self.node(
                    i,
                    format!("#{}   {}   ↓", i + 1, fmt(&l.trace[i]["op"])),
                    cx,
                ))
            }
            area = area.child(
                label(
                    format!("→  #{}  {op}  {}", l.step + 1, fmt(&e["output"]["shape"])),
                    palette().text,
                )
                .bg(rgb(palette().border))
                .p_2(),
            );
            for (i, v) in l.trace.iter().enumerate().filter(|(_, v)| {
                v["parents"]
                    .as_array()
                    .is_some_and(|a| a.contains(&json!(l.step)))
            }) {
                area = area.child(self.node(i, format!("  ↳   #{}   {}", i + 1, fmt(&v["op"])), cx))
            }
        } else {
            let mut flow = col().id("flow").max_h(px(160.)).overflow_y_scroll();
            for (i, v) in l.trace.iter().enumerate() {
                flow = flow.child(self.node(
                    i,
                    format!(
                        "{}  {}  →  {}",
                        i + 1,
                        fmt(&v["op"]),
                        fmt(&v["output"]["shape"])
                    ),
                    cx,
                ))
            }
            area = area.child(flow)
        }
        for k in [
            "inputs",
            "name",
            "host_us",
            "optimizer",
            "lr",
            "update_norm",
            "ratio",
        ] {
            if e.get(k).is_some() {
                area = area.child(statistic(k, &e[k]))
            }
        }
        if phase == "update" {
            for key in ["before", "gradient", "output"] {
                area = area.child(statistic(&format!("{key} [0]"), &e[key]["values"][0]))
            }
            area = area.child(statistic("Δ [0]", &e["delta"][0]))
        }
        if op == "mm"
            && let Some(dot) = dot_product(e)
        {
            area = area.child(label(dot, palette().blue))
        }
        if let Some(old) = l.previous.get(l.step)
            && old["op"] == e["op"]
        {
            area = area.child(statistic("Previous recording μ", &old["output"]["mean"]))
        }
        let sources = operands(e);
        let selected = if l.operand < sources.len() {
            l.operand
        } else {
            0
        };
        if sources.len() > 1 {
            let mut opts = row().flex_wrap();
            for (i, (name, _)) in sources.iter().enumerate() {
                opts = opts.child(
                    hit(format!("operand-{i}"))
                        .child(label(
                            name.clone(),
                            if i == selected {
                                palette().cyan
                            } else {
                                palette().sub
                            },
                        ))
                        .on_click(cx.listener(move |s, _, _, cx| {
                            s.current().lens.operand = i;
                            cx.notify()
                        })),
                )
            }
            area = area.child(opts)
        }
        area.child(self.tensor_view(sources[selected].1, cx))
    }
    fn diagnostics(&self) -> Div {
        let l = &self.tab().lens;
        let mut area = col().gap_2().child(heading("RECORDED LOSS"));
        if let Some(last) = l.losses.last() {
            area = area
                .child(label(format!("{last:.6}"), palette().green).text_size(px(21.)))
                .child(show_svg(chart(&json!({"values":l.losses}), 1, 0), 104.))
        } else {
            area = area.child(label(
                "Record steps with a scalar tensor named loss.",
                palette().sub,
            ))
        }
        for (i, e) in l.trace.iter().enumerate() {
            let o = &e["output"];
            let norm = o["l2"].as_f64().unwrap_or(0.);
            let warning = if ["nan", "neg_inf", "pos_inf"]
                .iter()
                .any(|k| o[*k].as_u64().unwrap_or(0) > 0)
            {
                Some("Non-finite values. Inspect inputs and learning rate.")
            } else if e["op"] == "tanh" && o["abs_gt_097_pct"].as_f64().unwrap_or(0.) > 50. {
                Some("Possible saturation. Check initialization.")
            } else if e["op"] == "relu" && o["zero_pct"].as_f64().unwrap_or(0.) > 95. {
                Some("Mostly inactive in this batch. Compare more batches.")
            } else if e["ratio"].as_f64().unwrap_or(0.) > self.settings.update_warning {
                Some("Large relative update. Review learning rate.")
            } else if e["phase"] == "backward"
                && (norm > self.settings.large_grad || norm < self.settings.small_grad)
            {
                Some("Extreme backward norm. Check gradient scaling.")
            } else {
                None
            };
            if let Some(reason) = warning {
                area = area.child(label(
                    format!("#{} {} · {reason}", i + 1, fmt(&e["op"])),
                    palette().gold,
                ))
            }
            if matches!(e["phase"].as_str(), Some("layer" | "update")) {
                area = area
                    .child(heading(&fmt(&e["op"])))
                    .child(statistic("μ", &o["mean"]))
                    .child(statistic("σ", &o["std"]))
                    .child(statistic("L2", &o["l2"]))
                    .child(statistic("Δ / weight", &e["ratio"]))
                    .child(show_svg(chart(o, 2, 0), 64.))
            }
        }
        area.child(label(
            "Threshold warnings are heuristics. Statistics may use sampled values.",
            palette().sub,
        ))
    }
    pub fn panel(&self, cx: &Context<Self>) -> AnyElement {
        let page = self.tab().lens.page;
        let mut tabs = row().gap_0().flex_wrap();
        for (i, name) in ["Inspect", "Flow", "Graph", "Metrics"].iter().enumerate() {
            tabs = tabs.child(
                hit(format!("lens-{i}"))
                    .text_color(rgb(if page == i {
                        palette().cyan
                    } else {
                        palette().sub
                    }))
                    .child(*name)
                    .on_click(cx.listener(move |s, _, _, cx| {
                        s.current().lens.page = i;
                        cx.notify()
                    })),
            )
        }
        let area = match page {
            0 => self.inspect_panel(cx),
            3 => self.diagnostics(),
            _ => self.trace_panel(cx),
        };
        col()
            .flex_none()
            .h_full()
            .w(px(self.settings.right))
            .rounded(px(13.))
            .overflow_hidden()
            .bg(rgb(palette().side))
            .p_3()
            .gap_2()
            .text_size(px(12.))
            .child(
                row()
                    .child(icon("brain-circuit", palette().cyan))
                    .child("Neural Lens")
                    .child(div().flex_1())
                    .child(button("Lens", "x", "", palette().sub, cx)),
            )
            .child(tabs)
            .child(
                div()
                    .id(("lens", page))
                    .flex_1()
                    .overflow_y_scroll()
                    .child(area),
            )
            .into_any_element()
    }
}
fn dot_product(e: &V) -> Option<String> {
    let a = &e["operands"][0];
    let b = &e["operands"][1];
    if a["sampled"] == true || b["sampled"] == true {
        return None;
    }
    let n = a["shape"][1].as_u64()? as usize;
    let m = b["shape"][1].as_u64()? as usize;
    if n == 0 || n > 8 {
        return None;
    }
    let pairs = (0..n)
        .map(|i| {
            Some(format!(
                "{:.2}×{:.2}",
                a["values"][i].as_f64()?,
                b["values"][i * m].as_f64()?
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    Some(format!(
        "C₀₀ ≈ {} ≈ {}",
        pairs.join(" + "),
        fmt(&e["output"]["values"][0])
    ))
}
#[cfg(test)]
mod tests {
    use super::{Lens, graph_svg, heatmap, json, png};
    #[test]
    fn replay_and_export() {
        let mut lens = Lens {
            trace: vec![
                json!({"op":"mm","phase":"forward"}),
                json!({"op":"<tanh>","parents":[0],"phase":"forward"}),
            ],
            ..Default::default()
        };
        let before = lens.trace.clone();
        lens.step_to(4);
        assert_eq!(lens.step, 1);
        lens.step_to(0);
        assert_eq!(lens.trace, before);
        let svg = graph_svg(&lens);
        assert!(!svg.contains("<tanh>"));
        assert!(svg.contains("<path"));
        let image = png(&heatmap(&json!({"shape":[2,2],"values":[1,-1,0,0.5]}), 0)).unwrap();
        assert!(image.starts_with(b"\x89PNG"))
    }
}
