use super::*;
pub const BG: u32 = 0x0d0f14;
pub const SIDE: u32 = 0x0b0d12;
pub const PAPER: u32 = 0x101218;
pub const RAISED: u32 = 0x171a22;
pub const BORDER: u32 = 0x252936;
pub const TEXT: u32 = 0xe6eaf0;
pub const SUB: u32 = 0x929bad;
pub const BLUE: u32 = 0x8b9cff;
pub const GREEN: u32 = 0x5dd6a0;
pub const RED: u32 = 0xf07178;
pub const GOLD: u32 = 0xe9b872;
pub const CYAN: u32 = 0x56c8d8;
pub const PURPLE: u32 = 0xc792ea;
pub fn row() -> Div {
    div().flex().flex_row().items_center().gap_1()
}
pub fn col() -> Div {
    div().flex().flex_col().min_w_0()
}
pub fn icon(name: &str, color: u32) -> Svg {
    svg()
        .path(format!("icons/{name}.svg"))
        .size(px(15.))
        .flex_none()
        .text_color(rgb(color))
}
pub fn label(text: impl Into<SharedString>, color: u32) -> Div {
    div().text_color(rgb(color)).child(text.into())
}
pub fn hit(id: impl Into<SharedString>) -> Stateful<Div> {
    row()
        .id(id.into())
        .rounded(px(4.))
        .px_2()
        .py_1()
        .cursor_pointer()
        .hover(|d| d.bg(rgb(BORDER)).text_color(rgb(TEXT)))
}
pub fn button(
    cmd: &'static str,
    name: &str,
    text: &str,
    color: u32,
    cx: &Context<Axon>,
) -> Stateful<Div> {
    let mut b = hit(format!("{cmd}-{text}"))
        .text_color(rgb(color))
        .tooltip(move |w, cx| component::tooltip::Tooltip::new(cmd).build(w, cx))
        .flex_none()
        .whitespace_nowrap();
    if !name.is_empty() {
        b = b.child(icon(name, color))
    }
    if !text.is_empty() {
        b = b.child(text.to_string())
    }
    b.on_click(cx.listener(move |s, _, w, cx| s.action(cmd, w, cx)))
}
#[derive(Clone)]
struct CellDrag(usize, String);
impl Render for CellDrag {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        label("Move cell", TEXT).bg(rgb(BORDER)).p_2().rounded_sm()
    }
}
pub struct Miniature {
    source: std::sync::Weak<V>,
    lines: Arc<Vec<(usize, u32)>>,
}
impl Axon {
    fn cell(&mut self, i: usize, w: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = self.tab();
        let c = t.book.cells[i].clone();
        let k = c.key.clone();
        let code = c.kind() == "code";
        let selected = t.selection().contains(&i);
        let active = i == t.current;
        let running = t.running == k;
        let border = if running {
            GOLD
        } else if selected {
            self.settings.primary
        } else {
            BORDER
        };
        let count = if running {
            "•".to_owned()
        } else {
            c.data["execution_count"]
                .as_u64()
                .map_or(" ".to_owned(), |n| n.to_string())
        };
        let folded = t.folds.input.contains(&k);
        let hide = t.folds.output.contains(&k);
        let mut head = row()
            .h(px(28.))
            .px_1()
            .text_size(px(11.))
            .text_color(rgb(SUB));
        let btn = |cmd: &'static str, name: &str, title: &str, color| {
            hit(format!("{cmd}-{i}"))
                .px_1()
                .text_color(rgb(color))
                .when(!name.is_empty(), |d| d.child(icon(name, color)))
                .child(title.to_owned())
                .on_click(cx.listener(move |s, e: &ClickEvent, w, cx| {
                    let t = s.current();
                    if !t.selection().contains(&i) {
                        t.anchor = None
                    }
                    t.current = i;
                    if e.modifiers().shift {
                        t.anchor = Some(i)
                    }
                    s.action(cmd, w, cx)
                }))
        };
        if c.heading().is_some() {
            head = head.child(btn(
                "Fold section",
                if t.folds.section.contains(&k) {
                    "chevron-right"
                } else {
                    "chevron-down"
                },
                "",
                PURPLE,
            ))
        }
        if code {
            head = head
                .child(btn("Run", "play", "", if selected { GREEN } else { SUB }))
                .child(format!("[{count}]"))
        } else {
            head = head.child(label(
                if c.kind() == "markdown" {
                    "MARKDOWN"
                } else {
                    "RAW"
                },
                PURPLE,
            ))
        }
        if let Some(d) = t.times.get(&k) {
            head = head.child(label(format!("  {d:.2}s"), GREEN))
        }
        if t.stale.contains(&k) {
            head = head.child(label("  stale?", GOLD))
        }
        head = head.child(
            div()
                .id(("grip", i))
                .h_full()
                .flex_1()
                .cursor_move()
                .on_drag(CellDrag(t.id, k.clone()), |value, _, _, cx| {
                    cx.new(|_| value.clone())
                }),
        );
        if active {
            head = head
                .child(btn("Move up", "arrow-up", "", SUB))
                .child(btn("Move down", "arrow-down", "", SUB))
                .child(btn("Duplicate", "copy", "", SUB))
                .child(btn("Insert below", "plus", "", SUB))
                .child(btn("Delete", "trash", "", SUB));
        }
        if !c.outputs().is_empty() {
            head = head.child(btn(
                "Fold output",
                if hide { "eye-off" } else { "eye" },
                "Output",
                SUB,
            ))
        }
        head = head.child(btn(
            "Fold input",
            if folded { "chevron-down" } else { "chevron-up" },
            "",
            SUB,
        ));
        let mut card = col()
            .id(format!("cell-{i}"))
            .on_drop(cx.listener(move |s, drag: &CellDrag, w, cx| {
                let t = s.current();
                if t.id == drag.0
                    && let Some(from) = t.book.cells.iter().position(|c| c.key == drag.1)
                    && from != i
                {
                    t.checkpoint();
                    let c = t.book.cells.remove(from);
                    t.book.cells.insert(i, c);
                    t.refresh();
                    t.jump(i);
                    s.focus.focus(w, cx);
                    s.dirty(s.active, cx);
                    cx.notify()
                }
            }))
            .w_full()
            .border_l_2()
            .border_color(rgb(border))
            .bg(rgb(if selected { PAPER } else { BG }))
            .px_2()
            .pb_2()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |s, e: &MouseDownEvent, w, cx| {
                    let t = s.current();
                    if e.modifiers.shift {
                        t.anchor = Some(t.anchor.unwrap_or(t.current))
                    } else {
                        t.anchor = None
                    }
                    if t.current != i || !t.editing {
                        t.editing = false;
                        t.current = i;
                        s.focus.focus(w, cx)
                    }
                    cx.notify()
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |s, _, w, cx| {
                    s.current().current = i;
                    s.action("Inspect", w, cx)
                }),
            )
            .child(head);
        if folded {
            card = card.child(label(
                format!("  …   {} lines", c.source().lines().count()),
                SUB,
            ));
        } else if c.kind() == "markdown" && !(active && t.editing) {
            card = card.child(
                div()
                    .id(format!("md{i}"))
                    .px_3()
                    .text_size(px(15.))
                    .on_click(cx.listener(move |s, e: &ClickEvent, w, cx| {
                        s.current().current = i;
                        if e.click_count() >= 2 {
                            s.action("Edit", w, cx)
                        }
                    }))
                    .child(self.markdown(&k, &c.source(), &c.data["attachments"], cx)),
            )
        } else {
            let lines = c.source().split('\n').count().clamp(1, 36);
            let height =
                px(lines as f32 * self.settings.font_size * self.settings.line_height + 16.);
            let e = self.ensure_editor(i, w, cx).unwrap();
            card = card.child(
                Editor::new(&e)
                    .appearance(false)
                    .bordered(false)
                    .text_size(px(self.settings.font_size))
                    .h(height),
            );
        }
        if !hide && !c.outputs().is_empty() {
            card = card.child(self.outputs(&c, i, cx))
        }
        div().w_full().px_4().pt_3().child(card).into_any_element()
    }
    fn sidebar(&self, cx: &Context<Self>) -> AnyElement {
        let t = self.tab();
        let section = [
            "",
            "EXPLORER",
            "OUTLINE",
            "VARIABLES",
            "EXECUTIONS",
            "LANGUAGE",
        ][self.side];
        let mut area = col()
            .id("sidebar")
            .size_full()
            .overflow_y_scroll()
            .gap_1()
            .px_2();
        let mut head = row()
            .px_3()
            .py_2()
            .text_size(px(11.))
            .text_color(rgb(SUB))
            .child(section)
            .child(div().flex_1());
        match self.side {
            1 => {
                head = head
                    .child(button("New", "file-plus", "", SUB, cx))
                    .child(button("Recent", "clock", "", SUB, cx));
                let parent = self.dir.parent().unwrap_or(&self.dir).to_owned();
                area = area.child(
                    hit("parent")
                        .child(icon("folder-up", SUB))
                        .child(
                            self.dir
                                .file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .into_owned(),
                        )
                        .on_click(cx.listener(move |s, _, _, cx| {
                            s.open(parent.clone(), cx);
                            cx.notify()
                        })),
                );
                for (i, p) in self.files.iter().enumerate() {
                    let p = p.clone();
                    let folder = p.extension().is_none_or(|e| e != "ipynb");
                    area = area.child(
                        hit(format!("path-{i}"))
                            .when(t.path.as_ref() == Some(&p), |d| d.bg(rgb(BORDER)))
                            .overflow_hidden()
                            .child(icon(
                                if folder { "folder" } else { "notebook" },
                                if folder { SUB } else { BLUE },
                            ))
                            .child(
                                div().truncate().child(
                                    p.file_name()
                                        .unwrap_or_default()
                                        .to_string_lossy()
                                        .into_owned(),
                                ),
                            )
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.open(p.clone(), cx);
                                cx.notify()
                            })),
                    )
                }
            }
            2 => {
                for (i, c) in t.book.cells.iter().enumerate() {
                    if let Some((depth, name)) = c.heading() {
                        area = area.child(
                            hit(format!("head-{i}"))
                                .pl(px(depth as f32 * 9.))
                                .child(label(format!("H{depth}"), PURPLE))
                                .child(name)
                                .on_click(cx.listener(move |s, _, _, cx| {
                                    s.current().jump(i);
                                    cx.notify()
                                })),
                        )
                    }
                }
            }
            3 => {
                head = head
                    .child(button("Sort variables", "arrow-down-up", "", SUB, cx))
                    .child(button("Search variables", "search", "", SUB, cx))
                    .child(button("Variables", "refresh-cw", "", SUB, cx));
                if t.lens.vars.is_empty() {
                    area = area.child(label("Run a cell to explore its variables.", SUB))
                }
                let mut variables = t.lens.vars.iter().enumerate().collect::<Vec<_>>();
                match t.lens.sort {
                    1 => variables.sort_by_key(|(_, v)| v["name"].as_str()),
                    2 => variables.sort_by_key(|(_, v)| v["type"].as_str()),
                    3 => variables.sort_by_key(|(_, v)| std::cmp::Reverse(v["bytes"].as_u64())),
                    _ => {}
                }
                for (i, v) in variables {
                    let name = v["name"].as_str().unwrap_or("").to_owned();
                    let kind = v["type"].as_str().unwrap_or("");
                    if !format!("{name} {kind}")
                        .to_lowercase()
                        .contains(&t.lens.filter.to_lowercase())
                    {
                        continue;
                    }
                    let detail = if v["shape"].is_array() && v["bytes"].is_null() {
                        v["shape"].to_string()
                    } else if v["shape"].is_array() {
                        format!(
                            "{}   {}   {} B",
                            v["shape"],
                            v["device"].as_str().unwrap_or(""),
                            v["bytes"]
                        )
                    } else {
                        v["preview"].as_str().unwrap_or("").into()
                    };
                    area = area.child(
                        hit(format!("var-{i}"))
                            .child(
                                col()
                                    .overflow_hidden()
                                    .child(
                                        row()
                                            .child(label(name.clone(), CYAN))
                                            .child(label(kind.to_string(), SUB))
                                            .when(v["grad"] == true, |r| {
                                                r.child(label("∇", PURPLE))
                                            }),
                                    )
                                    .child(label(detail, SUB).text_size(px(11.)).truncate()),
                            )
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.current().lens.grad = false;
                                s.send(json!({"cmd":"inspect","name":name}), cx)
                            })),
                    )
                }
            }
            5 => {
                for (i, issue) in self.issues.iter().enumerate() {
                    let idx = issue["index"].as_u64().unwrap_or(0) as usize;
                    area = area.child(
                        hit(format!("issue-{i}"))
                            .child(label(lines(&issue["label"]), GOLD))
                            .on_click(cx.listener(move |s, _, _, cx| {
                                s.current().jump(idx);
                                cx.notify()
                            })),
                    );
                }
            }
            _ => {
                for entry in &t.history {
                    area = area.child(label(entry.clone(), SUB))
                }
            }
        }
        col()
            .h_full()
            .flex_none()
            .w(px(self.settings.left))
            .bg(rgb(SIDE))
            .child(head)
            .child(area)
            .into_any_element()
    }
    fn minimap(&self, cx: &Context<Self>) -> AnyElement {
        let t = self.tab();
        let n = t.visible.len().max(1);
        let list = t.list.clone();
        let mut cache = t.mini_cache.borrow_mut();
        let data = t
            .visible
            .iter()
            .map(|&i| {
                let c = &t.book.cells[i];
                let code = c.kind() == "code";
                let status = if t.running == c.key {
                    GOLD
                } else if c.outputs().iter().any(|v| v["output_type"] == "error") {
                    RED
                } else if c.data["execution_count"].is_number() {
                    GREEN
                } else {
                    SUB
                };
                let lines = if t.folds.input.contains(&c.key) {
                    Arc::new(vec![(4, SUB)])
                } else if let Some(entry) = cache.get(&c.key)
                    && entry.source.as_ptr() == Arc::as_ptr(&c.data)
                {
                    entry.lines.clone()
                } else {
                    let lines = Arc::new(
                        c.source()
                            .lines()
                            .take(9)
                            .map(|s| {
                                (
                                    s.len().clamp(2, 48),
                                    if !code {
                                        PURPLE
                                    } else if s.trim().starts_with('#') {
                                        SUB
                                    } else if s.contains("import") || s.contains("def ") {
                                        BLUE
                                    } else if s.contains('=') {
                                        CYAN
                                    } else {
                                        0x697594
                                    },
                                )
                            })
                            .collect::<Vec<_>>(),
                    );
                    cache.insert(
                        c.key.clone(),
                        Miniature {
                            source: Arc::downgrade(&c.data),
                            lines: lines.clone(),
                        },
                    );
                    lines
                };
                (lines, status, !c.outputs().is_empty(), i == t.current)
            })
            .collect::<Vec<_>>();
        let go = move |s: &mut Self, y: Pixels, cx: &mut Context<Self>| {
            let bounds = s.tab().list.viewport_bounds();
            let f = ((y - bounds.origin.y) / bounds.size.height).clamp(0., 0.9999);
            let idx = (n as f32 * f) as usize;
            if let Some(&i) = s.tab().visible.get(idx) {
                s.current().jump(i);
                cx.notify()
            }
        };
        div()
            .id("map")
            .tooltip({
                let entity = cx.weak_entity();
                move |w, cx| {
                    let text = entity
                        .upgrade()
                        .and_then(|s| {
                            let t = s.read(cx).tab();
                            let bounds = t.list.viewport_bounds();
                            let fraction = ((w.mouse_position().y - bounds.origin.y)
                                / bounds.size.height)
                                .clamp(0., 0.9999);
                            let i = *t
                                .visible
                                .get((fraction * t.visible.len() as f32) as usize)?;
                            let preview = t.book.cells[i]
                                .source()
                                .chars()
                                .take(120)
                                .collect::<String>();
                            Some(format!("Cell {}   ·   {}", i + 1, preview))
                        })
                        .unwrap_or_default();
                    component::tooltip::Tooltip::new(text).build(w, cx)
                }
            })
            .w(px(self.settings.minimap))
            .h_full()
            .flex_none()
            .cursor_pointer()
            .bg(rgb(SIDE))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |s, e: &MouseDownEvent, _, cx| go(s, e.position.y, cx)),
            )
            .on_mouse_move(cx.listener(move |s, e: &MouseMoveEvent, _, cx| {
                if e.pressed_button == Some(MouseButton::Left) {
                    go(s, e.position.y, cx)
                }
            }))
            .child(
                canvas(
                    |_, _, _| (),
                    move |bounds, _, w, _| {
                        let step = bounds.size.height / n as f32;
                        let width = bounds.size.width;
                        let top = list.logical_scroll_top().item_ix;
                        let mut end = top;
                        while end < n
                            && list
                                .bounds_for_item(end)
                                .is_some_and(|b| b.origin.y < bounds.bottom())
                        {
                            end += 1
                        }
                        let rect = Bounds::new(
                            bounds.origin + point(px(0.), step * top as f32),
                            size(width, (step * (end - top).max(1) as f32).max(px(3.))),
                        );
                        w.paint_quad(fill(rect, rgb(0x141823)));
                        w.paint_quad(fill(
                            Bounds::new(rect.origin, size(width, px(1.))),
                            rgb(0x414965),
                        ));
                        w.paint_quad(fill(
                            Bounds::new(
                                point(rect.origin.x, rect.bottom() - px(1.)),
                                size(width, px(1.)),
                            ),
                            rgb(0x414965),
                        ));
                        let stride = (n / 350).max(1);
                        for (j, (lines, status, output, active)) in data.iter().enumerate() {
                            if j % stride != 0 && !*active && *status != RED && *status != GOLD {
                                continue;
                            }
                            let p = bounds.origin + point(px(0.), step * j as f32);
                            let mut paint =
                                |x: f32, y: Pixels, b: Pixels, h: Pixels, color: u32| {
                                    w.paint_quad(fill(
                                        Bounds::new(p + point(px(x), y), size(b, h)),
                                        rgb(color),
                                    ))
                                };
                            if *active {
                                paint(0., px(0.), width, step.min(px(45.)), 0x252e47)
                            }
                            paint(0., px(0.), px(2.), step.min(px(34.)), *status);
                            if step <= px(3.)
                                && let Some((n, color)) = lines.first()
                            {
                                paint(
                                    5.,
                                    px(0.),
                                    (width - px(8.)) * (*n as f32 / 48.),
                                    (step * stride as f32).max(px(0.75)),
                                    *color,
                                )
                            }
                            for (l, (len, color)) in lines.iter().enumerate() {
                                let y = px(3. + l as f32 * 3.);
                                if y >= step {
                                    break;
                                }
                                paint(
                                    6.,
                                    y,
                                    (width - px(9.)) * (*len as f32 / 48.),
                                    px(1.5),
                                    *color,
                                )
                            }
                            if *output && step > px(10.) {
                                paint(
                                    6.,
                                    step.min(px(35.)) - px(3.),
                                    width * 0.6,
                                    px(2.),
                                    0x394252,
                                )
                            }
                        }
                    },
                )
                .size_full(),
            )
            .into_any_element()
    }
    fn resize(&self, side: usize) -> Stateful<Div> {
        div()
            .id(("resize", side))
            .w(px(4.))
            .h_full()
            .flex_none()
            .cursor_col_resize()
            .bg(rgb(SIDE))
            .hover(|s| s.bg(rgb(BLUE)))
    }
}
impl Render for Axon {
    fn render(&mut self, w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if !self.suggestions.is_empty() && self.dialog.is_none() {
            let opts = std::mem::take(&mut self.suggestions);
            self.prompt("Complete", opts, "", w, cx)
        }
        if self.tab().prompt.is_some() && self.dialog.is_none() {
            self.prompt(
                if self.tab().password {
                    "Password"
                } else {
                    "Input"
                },
                vec![],
                "",
                w,
                cx,
            )
        }
        let t = self.tab();
        let current = t.current;
        let mut tabs = row()
            .id("tabs")
            .flex_1()
            .min_w_0()
            .overflow_x_scroll()
            .h_full();
        for (j, tab) in self.tabs.iter().enumerate() {
            tabs = tabs.child(
                hit(format!("tab-{j}"))
                    .flex_none()
                    .h_full()
                    .px_3()
                    .rounded_none()
                    .border_b_2()
                    .border_color(rgb(if j == self.active { BLUE } else { SIDE }))
                    .when(j == self.active, |d| d.bg(rgb(RAISED)))
                    .child(icon("notebook", BLUE))
                    .child(format!(
                        "{}{}",
                        tab.title(),
                        if tab.dirty { " •" } else { "" }
                    ))
                    .child(
                        hit(format!("close-{j}"))
                            .px_1()
                            .child(icon("x", SUB))
                            .on_click(cx.listener(move |s, _, w, cx| {
                                cx.stop_propagation();
                                s.active = j;
                                s.action("Close tab", w, cx)
                            })),
                    )
                    .on_click(cx.listener(move |s, _, w, cx| {
                        s.active = j;
                        s.focus.focus(w, cx);
                        s.current().editing = false;
                        cx.notify()
                    })),
            )
        }
        let top = row()
            .h(px(40.))
            .px_2()
            .bg(rgb(SIDE))
            .border_b_1()
            .border_color(rgb(BORDER))
            .flex_none()
            .child(
                row()
                    .px_2()
                    .gap_2()
                    .child(icon("waypoints", BLUE))
                    .child(div().font_weight(FontWeight::BOLD).child("AXON")),
            )
            .child(button("Sidebar", "panel-left", "", SUB, cx))
            .child(tabs)
            .child(button("New", "plus", "", SUB, cx))
            .child(button("Commands", "command", "Commands", SUB, cx))
            .child(button("Lens", "brain-circuit", "Neural Lens", CYAN, cx));
        let tools = row()
            .px_3()
            .h(px(40.))
            .flex_none()
            .border_b_1()
            .border_color(rgb(BORDER))
            .child(button("Open", "folder-open", "", SUB, cx))
            .child(button("Save", "save", "", SUB, cx))
            .child(button("Insert below", "plus", "Cell", TEXT, cx))
            .child(button("Run", "play", "Run", GREEN, cx))
            .child(button("Run all", "fast-forward", "Run all", SUB, cx))
            .child(button("Interrupt", "square", "", SUB, cx))
            .child(button("Restart", "rotate-cw", "", SUB, cx))
            .child(button("Visualize", "workflow", "Visualize", CYAN, cx))
            .child(div().flex_1())
            .child(button("Minimap", "map", "", SUB, cx))
            .child(button("Zen", "maximize", "", SUB, cx));
        let rail = col()
            .h_full()
            .flex_none()
            .py_2()
            .gap_3()
            .px_1()
            .bg(rgb(SIDE))
            .border_r_1()
            .border_color(rgb(BORDER))
            .child(button(
                "Files",
                "files",
                "",
                if self.side == 1 { BLUE } else { SUB },
                cx,
            ))
            .child(button(
                "Outline",
                "list-tree",
                "",
                if self.side == 2 { BLUE } else { SUB },
                cx,
            ))
            .child(button(
                "Variables",
                "boxes",
                "",
                if self.side == 3 { CYAN } else { SUB },
                cx,
            ))
            .child(button("History", "clock", "", SUB, cx))
            .child(div().flex_1())
            .child(button("Settings", "settings", "", SUB, cx));
        let entity = cx.entity();
        let items = list(t.list.clone(), move |pos, w, cx| {
            entity.update(cx, |s, cx| {
                if let Some(&i) = s.tab().visible.get(pos) {
                    s.cell(i, w, cx)
                } else {
                    div().into_any_element()
                }
            })
        })
        .size_full();
        let mut center = col().flex_1().h_full().overflow_hidden();
        if !self.zen {
            center = center.child(tools)
        }
        if t.path.is_none()
            && t.book.cells.len() == 1
            && t.book.cells[0].source().is_empty()
            && !self.zen
        {
            center = center.child(
                row()
                    .px_5()
                    .pt_4()
                    .pb_1()
                    .gap_3()
                    .child(label("Write. Execute. Visualize. Understand.", TEXT).text_size(px(16.)))
                    .child(div().flex_1())
                    .child(
                        label("Ctrl+Enter   Run     /     Ctrl+Shift+P   Commands", SUB)
                            .text_size(px(11.)),
                    ),
            );
        }
        if t.visible.is_empty() {
            center = center.child(button(
                "Insert below",
                "plus",
                "Insert first cell",
                BLUE,
                cx,
            ))
        } else {
            center = center.child(
                row()
                    .gap_0()
                    .flex_1()
                    .min_h_0()
                    .child(div().h_full().flex_1().min_w_0().child(items))
                    .when(self.mini && !self.zen, |r| r.child(self.minimap(cx))),
            )
        }
        let mut body = row().gap_0().flex_1().min_h_0().w_full();
        if !self.zen {
            body = body.child(rail);
            if self.side != 0 {
                body = body
                    .child(self.sidebar(cx))
                    .child(self.resize(0).on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|s, e: &MouseDownEvent, _, _| {
                            s.drag = Some((0, e.position.x.into(), s.settings.left))
                        }),
                    ))
            }
        }
        body = body.child(center);
        if self.right && !self.zen {
            body = body
                .child(self.resize(1).on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|s, e: &MouseDownEvent, _, _| {
                        s.drag = Some((1, e.position.x.into(), s.settings.right))
                    }),
                ))
                .child(self.panel(cx))
        }
        let cursor = t
            .book
            .cells
            .get(current)
            .and_then(|c| t.editors.get(&c.key))
            .map(|e| {
                let p = e.read(cx).cursor_position();
                format!("Ln {}   Col {}", p.line + 1, p.character + 1)
            })
            .unwrap_or_default();
        let python_label = if t.python.chars().count() > 46 {
            let suffix = t.python.chars().rev().take(43).collect::<String>();
            format!("…{}", suffix.chars().rev().collect::<String>())
        } else {
            t.python.clone()
        };
        let status = row()
            .h(px(27.))
            .flex_none()
            .px_3()
            .gap_3()
            .bg(rgb(SIDE))
            .border_t_1()
            .border_color(rgb(BORDER))
            .text_size(px(11.))
            .text_color(rgb(SUB))
            .child(label(
                format!("●  {}", t.state),
                match t.state.as_str() {
                    "Busy" | "Starting" | "Recording" | "Inspecting" => GOLD,
                    "Idle" => GREEN,
                    _ => SUB,
                },
            ))
            .child(
                button("Python environment", "terminal", &python_label, SUB, cx)
                    .max_w(px(330.))
                    .overflow_hidden(),
            )
            .child(self.rss.clone())
            .child(label(self.message.clone(), GOLD).flex_1().truncate())
            .child(cursor)
            .child(format!(
                "Cell {} / {}",
                (current + 1).min(t.book.cells.len()),
                t.book.cells.len()
            ))
            .child(label(if t.editing { "EDIT" } else { "COMMAND" }, BLUE));
        let mut root = col()
            .id("axon")
            .size_full()
            .relative()
            .track_focus(&self.focus)
            .bg(rgb(BG))
            .text_color(rgb(TEXT))
            .text_size(px(13.))
            .capture_key_down(cx.listener(Self::key))
            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                if let Some((side, start, width)) = s.drag {
                    if e.pressed_button.is_none() {
                        s.drag = None;
                        return;
                    }
                    let dx = f32::from(e.position.x) - start;
                    if side == 0 {
                        s.settings.left = (width + dx).clamp(150., 460.)
                    } else {
                        s.settings.right = (width - dx).clamp(270., 760.)
                    }
                    cx.notify()
                }
            }))
            .on_mouse_up(MouseButton::Left, cx.listener(|s, _, _, _| s.drag = None));
        if !self.zen {
            root = root.child(top)
        }
        root = root.child(body).child(status);
        if self.zen {
            root = root.child(
                div()
                    .absolute()
                    .top_1()
                    .right_2()
                    .child(button("Zen", "minimize", "Exit Zen", SUB, cx)),
            )
        }
        if let Some(d) = &self.dialog {
            let hint = match d.kind.as_str() {
                "Settings" => "Code font size · More options in settings.toml",
                "Input" | "Password" => t.prompt.as_deref().unwrap_or("Input"),
                "Python environment" => "Select Python or type an absolute executable path",
                "Open" => "Open notebook or directory • type a path",
                "Visualize" => "Record",
                other => other,
            };
            let mut dialog = col()
                .w(px(530.))
                .p_3()
                .gap_2()
                .bg(rgb(RAISED))
                .border_1()
                .border_color(rgb(BORDER))
                .rounded_md()
                .shadow_lg()
                .child(label(hint.to_owned(), BLUE))
                .child(Input::new(&d.field));
            for (j, value) in self.choices(cx).into_iter().enumerate() {
                dialog = dialog.child(
                    hit(format!("pick-{j}"))
                        .when(d.index == j, |b| b.bg(rgb(0x29314b)))
                        .child(value.clone())
                        .on_click(
                            cx.listener(move |s, _, w, cx| s.submit(Some(value.clone()), w, cx)),
                        ),
                )
            }
            root = root.child(
                div()
                    .absolute()
                    .inset_0()
                    .occlude()
                    .bg(rgba(0x05070c88))
                    .flex()
                    .justify_center()
                    .items_start()
                    .pt(px(62.))
                    .child(dialog),
            )
        }
        root
    }
}
