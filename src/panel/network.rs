//! Architecture is the recorded forward DAG. The raw trace remains independently navigable.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Frame {
    pub step: usize,
    // A reverse frame addresses the output port whose gradient actually arrived.
    pub gradient: Option<usize>,
}

#[derive(Default)]
pub struct Connections {
    pub start: usize,
    parents: Vec<Vec<usize>>,
    children: Vec<Vec<usize>>,
    pub(super) frames: Vec<Frame>,
    nodes: Vec<usize>,
    edges: Vec<(usize, usize, usize)>,
    positions: Vec<(f32, f32)>,
    ranks: usize,
    lanes: usize,
}

fn outputs(e: &V) -> impl Iterator<Item = &V> {
    std::iter::once(&e["output"]).chain(e["extra_outputs"].as_array().into_iter().flatten())
}

impl Connections {
    pub fn new(trace: &[V]) -> Self {
        let n = trace.len();
        let mut parents = vec![vec![]; n];
        let mut children = vec![vec![]; n];
        let mut edges = vec![];
        let mut visible = vec![false; n];
        for (i, e) in trace.iter().enumerate() {
            for p in e["parents"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(V::as_u64)
                .map(|v| v as usize)
                .filter(|&p| p < i)
            {
                parents[i].push(p);
                children[p].push(i);
            }
            if !matches!(e["phase"].as_str(), Some("forward" | "layer")) || e["auxiliary"] == true {
                continue;
            }
            visible[i] = e["internal"] != true;
            if let Some(sources) = e["sources"].as_array() {
                for wire in sources {
                    if let (Some(from), Some(port)) = (wire[0].as_u64(), wire[1].as_u64())
                        && from < i as u64
                    {
                        edges.push((from as usize, i, port as usize));
                    }
                }
            } else {
                edges.extend(parents[i].iter().map(|&p| (p, i, 0)));
            }
        }
        // Suppress unused aliases saved internally by autograd. An alias
        // consumed by a visible op (or explicitly named) stays in the graph.
        for (i, e) in trace.iter().enumerate() {
            if e["op"] == "detach" && e["name"].is_null() {
                visible[i] = false
            }
        }
        for &(from, to, _) in edges.iter().rev() {
            visible[from] |= visible[to];
        }
        edges.retain(|&(_, to, _)| visible[to]);
        let nodes = (0..n).filter(|&i| visible[i]).collect::<Vec<_>>();
        let mut ranks = vec![0; n];
        for &(a, b, _) in &edges {
            ranks[b] = ranks[b].max(ranks[a] + 1);
        }
        // Keep short branches close to the join they feed.
        let mut next = vec![usize::MAX; n];
        for &(a, b, _) in edges.iter().rev() {
            next[a] = next[a].min(if next[b] == usize::MAX {
                ranks[b]
            } else {
                next[b] - 1
            });
        }
        for &i in &nodes {
            if next[i] != usize::MAX {
                ranks[i] = next[i] - 1;
            }
        }
        let width = ranks.iter().max().copied().unwrap_or(0) + 1;
        let mut columns = vec![vec![]; width];
        let mut ordered = vec![];
        for &i in &nodes {
            columns[ranks[i]].push(i);
            ordered.push((
                (i, 1, 0),
                Frame {
                    step: i,
                    gradient: None,
                },
            ));
            for (slot, output) in outputs(&trace[i]).enumerate() {
                if let (Some(at), Some(order)) =
                    (output["grad_at"].as_u64(), output["grad_order"].as_u64())
                    && output["gradient_snapshot"].is_object()
                {
                    ordered.push((
                        (at as usize, 0, order),
                        Frame {
                            step: i,
                            gradient: Some(slot),
                        },
                    ));
                }
            }
        }
        ordered.sort_by_key(|v| v.0);
        let lanes = columns.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let mut positions = vec![(0f32, 0f32); n];
        let mut incoming = vec![vec![]; n];
        for &(from, to, _) in &edges {
            incoming[to].push(from)
        }
        for (x, column) in columns.iter_mut().enumerate() {
            // Keep parallel branches in their parents' vertical order.
            column.sort_by_cached_key(|&i| {
                if incoming[i].is_empty() {
                    return usize::MAX;
                }
                let sum = incoming[i].iter().map(|&a| positions[a].1).sum::<f32>();
                (sum * 1024. / incoming[i].len() as f32) as usize
            });
            for (y, &i) in column.iter().enumerate() {
                positions[i] = (
                    x as f32 + 0.5,
                    y as f32 + 0.5 + (lanes - column.len()) as f32 / 2.,
                );
            }
        }
        Self {
            start: nodes.first().copied().unwrap_or(0),
            parents,
            children,
            nodes,
            edges,
            positions,
            ranks: width,
            lanes,
            frames: ordered.into_iter().map(|v| v.1).collect(),
        }
    }
}

impl Lens {
    #[cfg(feature = "ui-smoke")]
    pub fn graph_point(&self, op: &str, width: f32) -> (f32, f32) {
        let i = *self
            .links
            .nodes
            .iter()
            .find(|&&i| self.trace[i]["op"] == op)
            .unwrap();
        Diagram::new(self, width - 28.).at(self.links.positions[i])
    }
    pub(super) fn architecture(&self) -> bool {
        self.page == 5 && !self.links.frames.is_empty()
    }
    pub(crate) fn reverse_port(&self) -> Option<usize> {
        self.architecture()
            .then(|| self.links.frames.get(self.frame)?.gradient)
            .flatten()
    }
    pub(super) fn cursor(&self) -> (usize, usize) {
        if self.architecture() {
            (self.frame, self.links.frames.len())
        } else {
            (self.step, self.trace.len())
        }
    }
    pub(super) fn seek(&mut self, index: usize) {
        if !self.architecture() {
            self.step_to(index);
            return;
        }
        let frame = index.min(self.links.frames.len() - 1);
        let f = self.links.frames[frame];
        self.step_to(f.step);
        self.frame = frame;
        if let Some(port) = f.gradient {
            self.operand = operands(&self.trace[f.step])
                .iter()
                .position(|(_, v)| {
                    std::ptr::eq(
                        *v,
                        &outputs(&self.trace[f.step]).nth(port).unwrap()["gradient_snapshot"],
                    )
                })
                .unwrap_or(0);
        }
    }
}

fn shape(v: &V) -> String {
    match v.as_array() {
        None => "—".into(),
        Some(a) if a.is_empty() => "scalar".into(),
        Some(a) => a.iter().map(fmt).collect::<Vec<_>>().join("×"),
    }
}

fn title(e: &V) -> String {
    e["module_type"]
        .as_str()
        .or_else(|| e["op"].as_str())
        .unwrap_or("—")
        .to_string()
}

const HEIGHT: f32 = 206.;
const PITCH: f32 = 84.;

struct Diagram {
    center: (f32, f32),
    dx: f32,
    dy: f32,
    width: f32,
}
impl Diagram {
    fn new(l: &Lens, width: f32) -> Self {
        let net = &l.links;
        let fit = (width / net.ranks as f32).min(PITCH);
        let dx = fit.max(l.graph_zoom);
        let dy = (HEIGHT / net.lanes as f32)
            .min(122.)
            .max(l.graph_zoom.min(122.));
        let focus = l.graph_center.unwrap_or(net.positions[l.step]);
        let center = |a: f32, n: usize, span: f32| {
            let half = (span.min(n as f32)) / 2.;
            a.clamp(half, (n as f32 - half).max(half))
        };
        Self {
            width,
            dx,
            dy,
            center: (
                center(focus.0, net.ranks, width / dx),
                center(focus.1, net.lanes, HEIGHT / dy),
            ),
        }
    }
    fn at(&self, (x, y): (f32, f32)) -> (f32, f32) {
        (
            (x - self.center.0) * self.dx + self.width / 2.,
            (y - self.center.1) * self.dy + HEIGHT / 2.,
        )
    }
}

fn dots(v: &V, n: usize) -> Vec<Option<f64>> {
    let values = v["values"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let peak = values
        .iter()
        .filter_map(V::as_f64)
        .map(f64::abs)
        .fold(1e-15, f64::max);
    let count = values.len().clamp(1, n);
    (0..count)
        .map(|j| {
            values
                .get(j * values.len() / count)
                .and_then(V::as_f64)
                .map(|v| v / peak)
        })
        .collect()
}

impl Axon {
    fn architecture_view(&self, width: f32, cx: &Context<Self>) -> Div {
        let l = &self.tab().lens;
        let net = &l.links;
        let p = palette();
        let layout = Diagram::new(l, width);
        let Diagram { dx, dy, center, .. } = layout;
        let backward = l.reverse_port().is_some();
        let tint = if backward { p.purple } else { p.cyan };
        let active = l.step;
        let pulse = l.playing.then_some(l.progress);
        let scale = (dx / 48.).min(dy / 78.).min(1.);
        let radius = 4. * scale;
        let labels = dx >= 33. && dy >= 56.;
        let label_h = if labels {
            if dx >= 60. && dy >= 91. { 31. } else { 16. }
        } else {
            0.
        };
        let coords = net
            .positions
            .iter()
            .map(|&pos| {
                let (x, y) = layout.at(pos);
                (x, y - label_h / 2. + 2.)
            })
            .collect::<Vec<_>>();
        let mut edges = vec![];
        for &(from, to, port) in &net.edges {
            let a = coords[from];
            let b = coords[to];
            if a.0 > width || b.0 < 0. {
                continue;
            }
            let reached = outputs(&l.trace[from])
                .nth(port)
                .is_some_and(|v| v["gradient_snapshot"].is_object());
            let lit = if backward {
                from == active
                    && l.reverse_port() == Some(port)
                    && outputs(&l.trace[to]).any(|v| v["gradient_snapshot"].is_object())
            } else {
                to == active
            };
            let near = lit
                || if backward {
                    to == active && reached
                } else {
                    from == active
                };
            let bypass = b.0 - a.0 > dx * 1.5;
            edges.push((from, to, a, b, lit, near, bypass));
        }
        let mut nodes = vec![];
        let mut spreads = vec![0.; net.positions.len()];
        let mut zones = div().absolute().inset_0();
        for &i in &net.nodes {
            let (x, y) = coords[i];
            if x < -dx || x > width + dx || y < -dy || y > HEIGHT + dy {
                continue;
            }
            let e = &l.trace[i];
            let grad = outputs(e).find_map(|o| o.get("gradient_snapshot"));
            let value = if backward {
                if i == active {
                    &outputs(e).nth(l.reverse_port().unwrap()).unwrap()["gradient_snapshot"]
                } else {
                    grad.unwrap_or(&V::Null)
                }
            } else {
                &e["output"]
            };
            let values = dots(value, ((dy - label_h) / 11.).clamp(1., 8.) as usize);
            spreads[i] = (values.len() - 1) as f32
                * ((dy - label_h - 7.).max(1.) / values.len() as f32).min(11.)
                / 2.;
            nodes.push((x, y, i == active, values));
            let name = if e["phase"] == "layer" {
                let path = e["op"].as_str().unwrap_or_default();
                let short = path.rsplit('.').next().unwrap_or(path);
                if short.parse::<usize>().is_ok() {
                    format!("{}·{short}", title(e))
                } else {
                    short.to_owned()
                }
            } else {
                title(e)
            };
            let limit = (dx / 6.2).floor() as usize;
            let name = if name.chars().count() > limit {
                format!(
                    "{}…",
                    name.chars()
                        .take(limit.saturating_sub(1))
                        .collect::<String>()
                )
            } else {
                name
            };
            let dims = shape(&e["output"]["shape"]);
            let tip = format!(
                "#{}  {}  ·  {}  ·  {}",
                i + 1,
                lines(&e["op"]),
                dims,
                if grad.is_some() {
                    "Gradient captured"
                } else {
                    "No output gradient"
                }
            );
            let mut zone = col()
                .id(("network-layer", i))
                .absolute()
                .left(px(x - dx / 2.))
                .top(px(y + label_h / 2. - dy / 2. - 2.))
                .w(px(dx))
                .h(px(dy))
                .justify_end()
                .items_center()
                .rounded_md()
                .cursor_pointer()
                .hover(|d| d.bg(rgba((p.sub << 8) | 20)))
                .tooltip(move |w, cx| component::tooltip::Tooltip::new(tip.clone()).build(w, cx))
                .on_click(cx.listener(move |s, _, _, cx| {
                    let l = &mut s.current().lens;
                    if l.graph_moved {
                        return;
                    }
                    let port = if backward {
                        l.links
                            .frames
                            .iter()
                            .position(|f| f.step == i && f.gradient.is_some())
                    } else {
                        None
                    };
                    if let Some(frame) = port {
                        l.seek(frame)
                    } else {
                        l.step_to(i)
                    }
                    l.graph_center = Some(center);
                    cx.notify()
                }));
            if labels {
                zone = zone.child(
                    label(name, if i == active { tint } else { p.text })
                        .w_full()
                        .text_center()
                        .truncate()
                        .text_size(px(10.)),
                );
                if label_h > 20. {
                    zone = zone.child(
                        label(dims, p.sub)
                            .w_full()
                            .text_center()
                            .truncate()
                            .text_size(px(10.)),
                    );
                }
            }
            zones = zones.child(zone);
        }
        let drawing = canvas(
            |_, _, _| (),
            move |bounds, _, w, _| {
                let at = |x, y| bounds.origin + point(px(x), px(y));
                let disc = |x, y, r, c, alpha: u32| {
                    quad(
                        Bounds::new(at(x - r, y - r), size(px(2. * r), px(2. * r))),
                        px(r),
                        rgba((c << 8) | alpha),
                        px(0.),
                        rgb(c),
                        BorderStyle::default(),
                    )
                };
                for x in (6..width as usize).step_by(14) {
                    for y in (5..HEIGHT as usize).step_by(14) {
                        w.paint_quad(fill(
                            Bounds::new(at(x as f32, y as f32), size(px(1.), px(1.))),
                            rgb(p.border),
                        ));
                    }
                }
                for &(from, to, (x, y), (u, v), lit, near, bypass) in &edges {
                    let c = (x + u) / 2.;
                    let along = |t: f32| {
                        let ease = |t: f32| t * t * (3. - 2. * t);
                        if bypass {
                            // Route residuals above intermediate columns.
                            let run = (u - x) * t;
                            let lift =
                                |distance: f32| ease((1. - distance / (dx * 0.68)).clamp(0., 1.));
                            (
                                x + run,
                                3. + (y - 3.) * lift(run) + (v - 3.) * lift(u - x - run),
                            )
                        } else {
                            let q = 1. - t;
                            (
                                q * q * q * x + 3. * q * t * c + t * t * t * u,
                                y + (v - y) * ease(t),
                            )
                        }
                    };
                    // A fine bundle between sampled columns shows a single tensor dependency.
                    if dx > 24. && !bypass && (spreads[from] > 0. || spreads[to] > 0.) {
                        let mut strands = PathBuilder::stroke(px(0.75));
                        for offset in [-1., -0.5, 0.5, 1.] {
                            let start = y + offset * spreads[from];
                            let end = v + offset * spreads[to];
                            strands.move_to(at(x, start));
                            strands.cubic_bezier_to(at(u, end), at(c, start), at(c, end));
                            if spreads[from] > 0. && spreads[to] > 0. {
                                strands.move_to(at(x, start));
                                strands.cubic_bezier_to(
                                    at(u, 2. * v - end),
                                    at(c, start),
                                    at(c, 2. * v - end),
                                );
                            }
                        }
                        if let Ok(path) = strands.build() {
                            w.paint_path(
                                path,
                                rgba(if near {
                                    (tint << 8) | 86
                                } else {
                                    (p.sub << 8) | 40
                                }),
                            );
                        }
                    }
                    let mut path = PathBuilder::stroke(px(if near { 1.65 } else { 1.1 }));
                    path.move_to(at(x, y));
                    if bypass {
                        let bend = dx * 0.68 / (u - x);
                        for j in 1..=12 {
                            let (xx, yy) = along(bend * j as f32 / 12.);
                            path.line_to(at(xx, yy));
                        }
                        for j in (0..=12).rev() {
                            let (xx, yy) = along(1. - bend * j as f32 / 12.);
                            path.line_to(at(xx, yy));
                        }
                    } else {
                        path.cubic_bezier_to(at(u, v), at(c, y), at(c, v));
                    }
                    if let Ok(path) = path.build() {
                        w.paint_path(
                            path,
                            rgba(if near {
                                (tint << 8) | 182
                            } else {
                                (p.sub << 8) | 104
                            }),
                        );
                    }
                    if lit && let Some(t) = pulse {
                        let t = if backward { 1. - t } else { t };
                        let (xx, yy) = along(t);
                        if !bypass && dx > 24. {
                            let mix = t * t * (3. - 2. * t);
                            let radius = spreads[from] * (1. - mix) + spreads[to] * mix;
                            for d in [-radius, radius] {
                                w.paint_quad(disc(xx, yy + d, 2., tint, 225));
                            }
                        }
                        w.paint_quad(disc(xx, yy, 8., tint, 56));
                        w.paint_quad(disc(xx, yy, 3.4, tint, 255));
                        w.paint_quad(disc(xx, yy, 1.6, p.text, 255));
                    }
                }
                for (x, y, focus, values) in nodes {
                    let r = if focus { radius * 1.18 } else { radius };
                    let pitch = ((dy - label_h - 7.).max(1.) / values.len() as f32).min(11.);
                    let h = (values.len() - 1) as f32 * pitch / 2.;
                    if focus {
                        let bw = dx.min(31.) * 0.45;
                        w.paint_quad(quad(
                            Bounds::new(
                                at(x - bw, y - h - r - 4.),
                                size(px(2. * bw), px(2. * (h + r + 4.))),
                            ),
                            px(8.),
                            rgba((tint << 8) | 30),
                            px(1.),
                            rgba((tint << 8) | 100),
                            BorderStyle::default(),
                        ));
                    }
                    for (j, value) in values.into_iter().enumerate() {
                        let yy = y - h + j as f32 * pitch;
                        let col = match value {
                            Some(a) if a < 0. => p.purple,
                            Some(_) => p.cyan,
                            None => p.sub,
                        };
                        let opacity = value.map_or(0, |a| (48. + 207. * a.abs().sqrt()) as u32);
                        w.paint_quad(disc(x, yy, r, p.bg, 255));
                        w.paint_quad(quad(
                            Bounds::new(at(x - r, yy - r), size(px(2. * r), px(2. * r))),
                            px(r),
                            rgba((col << 8) | opacity),
                            px(1.),
                            rgb(col),
                            BorderStyle::default(),
                        ));
                    }
                }
            },
        )
        .size_full();
        let viewport = div()
            .id("architecture-map")
            .relative()
            .overflow_hidden()
            .w_full()
            .h(px(HEIGHT))
            .child(drawing)
            .child(zones)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |s, e: &MouseDownEvent, _, _| {
                    s.current().lens.graph_moved = false;
                    s.current().lens.graph_drag = Some((e.position, center))
                }),
            )
            .on_mouse_move(cx.listener(move |s, e: &MouseMoveEvent, _, cx| {
                let l = &mut s.current().lens;
                if e.pressed_button == Some(MouseButton::Left)
                    && let Some((start, origin)) = l.graph_drag
                {
                    let delta = e.position - start;
                    if f32::from(delta.x).abs() + f32::from(delta.y).abs() > 3. {
                        l.graph_moved = true;
                        l.graph_center = Some((
                            origin.0 - f32::from(delta.x) / dx,
                            origin.1 - f32::from(delta.y) / dy,
                        ));
                        cx.notify()
                    }
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|s, _, _, _| s.current().lens.graph_drag = None),
            );
        col().child(viewport)
    }

    fn dependency_view(&self, cx: &Context<Self>) -> Div {
        let l = &self.tab().lens;
        let p = palette();
        let mut area = col().gap_1().p_2();
        for (name, edges) in [
            ("Inputs", &l.links.parents[l.step]),
            ("Consumers", &l.links.children[l.step]),
        ] {
            if name == "Consumers" {
                area = area.child(
                    self.node(
                        l.step,
                        format!(
                            "#{}   {}   ·   {}",
                            l.step + 1,
                            title(&l.trace[l.step]),
                            shape(&l.trace[l.step]["output"]["shape"])
                        ),
                        cx,
                    )
                    .justify_center(),
                );
            }
            let mut group = row().flex_wrap().justify_center();
            for &i in edges {
                let e = &l.trace[i];
                group = group.child(
                    self.node(i, format!("#{}  {}", i + 1, title(e)), cx)
                        .bg(rgb(p.paper)),
                );
            }
            let text = if edges.is_empty() {
                format!("No recorded {}", name.to_lowercase())
            } else {
                format!("↓  {name}  ·  {}", edges.len())
            };
            let heading = label(text, p.sub).text_size(px(11.)).text_center();
            area = if name == "Inputs" {
                area.child(group).child(heading)
            } else {
                area.child(heading).child(group)
            };
        }
        area
    }

    fn flow_view(&self, cx: &Context<Self>) -> Div {
        let l = &self.tab().lens;
        let start = l
            .step
            .saturating_sub(2)
            .min(l.trace.len().saturating_sub(5));
        let mut area = col().px_2().gap_1();
        for (i, e) in l.trace.iter().enumerate().skip(start).take(5) {
            area = area.child(
                hit(format!("flow-{i}"))
                    .when(i == l.step, |r| r.bg(rgb(palette().raised)))
                    .child(label(format!("#{}", i + 1), palette().sub).text_size(px(10.)))
                    .child(
                        label(title(e), color(&lines(&e["phase"])))
                            .flex_1()
                            .truncate(),
                    )
                    .child(label(shape(&e["output"]["shape"]), palette().text).truncate())
                    .on_click(cx.listener(move |s, _, _, cx| {
                        s.current().lens.step_to(i);
                        cx.notify()
                    })),
            );
        }
        area
    }

    pub(super) fn network(&self, width: f32, cx: &Context<Self>) -> Div {
        let l = &self.tab().lens;
        let p = palette();
        if self
            .tab()
            .inflight
            .as_ref()
            .is_some_and(|run| run.visualize)
        {
            return col()
                .gap_2()
                .child(label("Recording network…", p.cyan).font_weight(FontWeight::SEMIBOLD))
                .child(label(
                    "The graph will appear when the cell finishes.",
                    p.sub,
                ))
                .child(button("Interrupt", "square", "Interrupt", p.red, cx));
        }
        let Some(e) = l.trace.get(l.step) else {
            let captured = l.mode == "visualize";
            let heading = if !l.failure.is_empty() {
                "Recording failed"
            } else if captured {
                "No PyTorch operations recorded"
            } else {
                "Record a forward or training pass"
            };
            return col().gap_2()
                .child(label(heading,p.text).font_weight(FontWeight::SEMIBOLD))
                .when(!l.failure.is_empty(),|d|d.child(label(l.failure.clone(),p.red)))
                .when(!l.notice.is_empty(),|d|d.child(label(l.notice.clone(),p.gold)))
                .child(label("Select a code cell that calls the model or performs tensor operations. Defining a function alone won’t run its forward pass.",p.sub))
                .child(button("Visualize","workflow","Visualize cell",p.cyan,cx).bg(rgb(p.raised)).justify_center())
                .child(label("Visualize runs the selection once. Playback uses the saved values.",p.sub));
        };
        let phase = if l.reverse_port().is_some() {
            "backward".into()
        } else {
            lines(&e["phase"])
        };
        let tint = color(&phase);
        let params = l
            .parameters
            .iter()
            .filter(|r| r["received"] == true || r["called"] == true || r["stepped"] == true)
            .filter_map(|r| r["shape"].as_array())
            .map(|s| {
                s.iter()
                    .filter_map(V::as_u64)
                    .fold(1u64, u64::saturating_mul)
            })
            .fold(0u64, u64::saturating_add);
        let mut area = col().gap_1().child(
            row()
                .child(label("Model overview", p.text).font_weight(FontWeight::SEMIBOLD))
                .child(div().flex_1())
                .when(params > 0, |r| {
                    r.child(label(format!("{params} params"), p.sub).text_size(px(11.)))
                })
                .child(button("Search graph", "search", "", p.sub, cx).px_1()),
        );
        let mut modes = segment();
        for (page, name) in [(5, "Architecture"), (2, "Graph"), (1, "Tensor flow")] {
            modes = modes.child(
                option(format!("network-{page}"), name, l.page == page).on_click(cx.listener(
                    move |s, _, _, cx| {
                        let l = &mut s.current().lens;
                        l.page = page;
                        l.network_page = page;
                        l.playing = false;
                        if page == 5 && l.architecture() && l.links.frames[l.frame].step != l.step {
                            l.seek(0);
                        }
                        cx.notify()
                    },
                )),
            );
        }
        area = area.child(modes);
        if !l.failure.is_empty() {
            area = area.child(
                row()
                    .child(
                        label(format!("Partial recording · {}", l.failure), p.red)
                            .flex_1()
                            .truncate(),
                    )
                    .child(
                        hit("trace-error-details")
                            .child(label("Details", p.sub).text_size(px(11.)))
                            .on_click(cx.listener(|s, _, _, cx| {
                                let l = &mut s.current().lens;
                                l.playing = false;
                                l.page = 3;
                                l.revision += 1;
                                cx.notify();
                            })),
                    ),
            );
        }
        if l.page == 5 && !l.architecture() {
            area=area.child(label("No forward pass captured. Showing recorded events. Include the model call when using Visualize.",p.gold));
        }
        if !l.notice.is_empty() {
            area = area.child(label(l.notice.clone(), p.gold));
        }
        let graph = match l.page {
            2 => self.dependency_view(cx),
            1 => self.flow_view(cx),
            _ if l.architecture() => self.architecture_view(width, cx),
            _ => self.flow_view(cx),
        };
        let pass = match phase.as_str() {
            "layer" if l.architecture() => "Forward",
            "layer" => "Module",
            "accumulate" => "Accumulate",
            "update" => "Update",
            "backward" => "Backward",
            _ => "Forward",
        };
        let (index, n) = l.cursor();
        let mut tools = row().gap_1();
        if l.architecture() {
            for (id, text) in [(0, "−"), (1, "Fit"), (2, "+")] {
                tools = tools.child(
                    hit(format!("scale-{id}"))
                        .py_0()
                        .px_1()
                        .text_color(rgb(p.sub))
                        .child(text)
                        .on_click(cx.listener(move |s, _, _, cx| {
                            let l = &mut s.current().lens;
                            let size = Diagram::new(l, width).dx;
                            l.graph_zoom = match id {
                                0 => (size / 1.4).max(1.),
                                1 => 0.,
                                _ => (size * 1.4).clamp(46., 150.),
                            };
                            l.graph_center = None;
                            cx.notify()
                        })),
                );
            }
        }
        area = area.child(
            col()
                .rounded(px(9.))
                .overflow_hidden()
                .border_1()
                .border_color(rgb(p.border))
                .bg(rgb(p.bg))
                .child(
                    row()
                        .p_2()
                        .justify_between()
                        .child(
                            label(pass.to_uppercase(), tint)
                                .text_size(px(10.))
                                .bg(rgba((tint << 8) | 26))
                                .px_2()
                                .py(px(3.))
                                .rounded_md(),
                        )
                        .child(tools)
                        .child(label(format!("{} / {}", index + 1, n), p.sub).text_size(px(11.))),
                )
                .child(graph)
                .child(self.timeline(cx)),
        );
        if l.page == 2 {
            area = area.child(button(
                "Export graph",
                "download",
                "Export local graph",
                p.sub,
                cx,
            ));
        }
        if e["error"].is_string() {
            area = area.child(label(lines(&e["error"]), p.red));
        }
        let sources = operands(e);
        let selected = l.operand.min(sources.len() - 1);
        if sources.len() > 1 {
            let mut opts = row().flex_wrap().gap_1();
            let mut grads = row()
                .flex_wrap()
                .gap_1()
                .child(label("Gradients", p.purple).text_size(px(11.)).px_1());
            let mut captured = false;
            for (i, (name, _)) in sources.iter().enumerate() {
                let grad = name.strip_prefix("∂ ");
                let choice = hit(format!("operand-{i}"))
                    .px_2()
                    .text_size(px(11.))
                    .child(label(
                        grad.unwrap_or(name).to_owned(),
                        if selected != i {
                            p.sub
                        } else if grad.is_some() {
                            p.purple
                        } else {
                            p.cyan
                        },
                    ))
                    .when(selected == i, |r| r.bg(rgb(p.raised)))
                    .on_click(cx.listener(move |s, _, _, cx| {
                        let l = &mut s.current().lens;
                        l.playing = false;
                        l.operand = i;
                        cx.notify()
                    }));
                if grad.is_some() {
                    captured = true;
                    grads = grads.child(choice)
                } else {
                    opts = opts.child(choice)
                }
            }
            area = area.child(opts).when(captured, |a| a.child(grads))
        }
        let sub = sources[selected].1;
        if sources[selected].0.starts_with("∂ ") && !sources[selected].0.starts_with("∂ Output")
        {
            area = area.child(
                label(
                    "Tensor gradient includes all uses in this backward pass.",
                    p.sub,
                )
                .text_size(px(10.)),
            );
        } else if selected == 0 && l.architecture() && !sub["gradient_snapshot"].is_object() {
            area =
                area.child(label("No gradient captured for this output", p.sub).text_size(px(10.)));
        }
        area = area
            .child(self.tensor_view(sub, cx))
            .child(self.source_link(e, cx));
        if l.details {
            let op = lines(&e["op"]);
            if !formula(&op).is_empty() {
                area = area.child(label(formula(&op), p.sub));
            }
            for k in [
                "inputs",
                "axis",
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
                area = area.child(label(dot, p.blue))
            }
            if let Some(old) = l.previous.get(l.step)
                && old["op"] == e["op"]
                && old["phase"] == e["phase"]
                && old["line"] == e["line"]
                && old["output"]["shape"] == e["output"]["shape"]
                && old["output"]["mean"].is_number()
            {
                area = area.child(statistic("Previous recording μ", &old["output"]["mean"]));
            }
        }
        area
    }
}
#[cfg(test)]
mod tests {
    use super::{Connections, Diagram, HEIGHT, Lens, json, operands};

    #[test]
    fn complete_dag_keeps_branches_ports_and_only_observed_reverse_steps() {
        let trace = vec![
            json!({"phase":"forward","op":"split","output":{},"extra_outputs":[{"gradient_snapshot":{"values":[2]},"grad_at":9,"grad_order":3}]}),
            json!({"phase":"forward","internal":true,"parents":[0]}),
            json!({"phase":"layer","sources":[[0,1]],"output":{"gradient_snapshot":{},"grad_at":9,"grad_order":2}}),
            json!({"phase":"layer","sources":[[0,0]]}),
            json!({"phase":"forward","sources":[[2,0],[3,0]],"output":{"gradient_snapshot":{},"grad_at":8,"grad_order":1}}),
            json!({"phase":"forward","sources":[[4,0],[0,1]]}),
            json!({"phase":"forward","sources":[[5,0]]}),
            json!({"phase":"forward","sources":[[6,0]]}),
            json!({"phase":"backward","parents":[4]}),
            json!({"phase":"forward","auxiliary":true}),
            json!({"phase":"forward","sources":[]}),
        ];
        let links = Connections::new(&trace);
        assert_eq!(links.nodes, [0, 2, 3, 4, 5, 6, 7, 10]);
        assert_eq!(
            links.edges,
            [
                (0, 2, 1),
                (0, 3, 0),
                (2, 4, 0),
                (3, 4, 0),
                (4, 5, 0),
                (0, 5, 1),
                (5, 6, 0),
                (6, 7, 0)
            ]
        );
        assert_eq!(
            links.frames.iter().map(|f| f.step).collect::<Vec<_>>(),
            [0, 2, 3, 4, 5, 6, 7, 4, 2, 0, 10]
        );
        assert_eq!(links.children[0], [1]);
        assert_ne!(links.positions[2], links.positions[3]);
        let mut l = Lens {
            trace,
            links,
            page: 5,
            ..Default::default()
        };
        l.seek(9);
        assert_eq!(l.reverse_port(), Some(1));
        assert_eq!(
            operands(&l.trace[l.step])[l.operand].1["values"],
            json!([2])
        );
        l.step_to(3);
        assert_eq!(l.cursor(), (2, 11));
        assert_eq!(l.reverse_port(), None);
        l.page = 1;
        assert_eq!(l.cursor(), (3, 11));
    }

    #[test]
    fn fit_keeps_every_node_in_bounds_and_zoom_follows_selection() {
        let trace = (0..100)
            .map(|i| json!({"phase":"forward","parents":[i-1]}))
            .collect::<Vec<_>>();
        let links = Connections::new(&trace);
        let mut l = Lens {
            trace,
            links,
            page: 5,
            ..Default::default()
        };
        let layout = Diagram::new(&l, 320.);
        for &pos in &l.links.positions {
            let (x, y) = layout.at(pos);
            assert!((0.0..320.).contains(&x) && (0.0..HEIGHT).contains(&y))
        }
        l.graph_zoom = 120.;
        l.step_to(76);
        let layout = Diagram::new(&l, 320.);
        assert_eq!(layout.at(l.links.positions[76]).0, 160.);
    }
}
