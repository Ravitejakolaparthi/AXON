//! GPUI terminal surface. Release the VT lock before text shaping or GPU work.
use super::*;
use alacritty_terminal::{
    term::cell::Flags,
    vte::ansi::{Color, CursorShape},
};
use ui::*;

pub(super) fn indexed(i: usize, p: theme::Palette) -> u32 {
    match i {
        0..=15 if p.name == theme::AYU_DARK => [
            0x1b1f29, 0xf06b73, 0x70bf56, 0xfdb04c, 0x4fbfff, 0xd0a1ff, 0x93e2c8, 0xc7c7c7,
            0x686868, p.red, p.green, p.gold, p.blue, p.purple, p.cyan, 0xffffff,
        ][i],
        0..=15 => [
            p.bg, p.red, p.green, p.gold, p.blue, p.purple, p.cyan, p.text, p.comment, 0xff91a4,
            0xb9e988, 0xffda95, 0x98baff, 0xd7b3ff, 0xa0e4ff, 0xffffff,
        ][i],
        16..=231 => {
            let level = |n: usize| if n == 0 { 0 } else { 55 + n as u32 * 40 };
            (level((i - 16) / 36) << 16) | (level((i - 16) / 6 % 6) << 8) | level((i - 16) % 6)
        }
        232..=255 => (8 + (i as u32 - 232) * 10) * 0x010101,
        257 => p.side,
        258 => p.accent,
        259..=266 => indexed(i - 259, p),
        _ => p.text,
    }
}
fn color(c: Color, p: theme::Palette) -> u32 {
    match c {
        Color::Spec(rgb) => ((rgb.r as u32) << 16) | ((rgb.g as u32) << 8) | rgb.b as u32,
        Color::Named(name) => indexed(name as usize, p),
        Color::Indexed(i) => indexed(i as usize, p),
    }
}
struct Span {
    x: usize,
    y: i32,
    cols: usize,
    text: String,
    flags: Flags,
    fg: u32,
    bg: u32,
}
struct Surface {
    term: Arc<FairMutex<Term<Proxy>>>,
    proxy: Proxy,
    geo: Rc<LocalCell<Geometry>>,
    family: String,
    font_size: Pixels,
    focused: bool,
}
impl Surface {
    fn paint(&self, b: Bounds<Pixels>, w: &mut Window, cx: &mut App) {
        let p = palette();
        *self.proxy.colors.lock().unwrap() = p;
        let base = font(self.family.clone());
        let id = cx.text_system().resolve_font(&base);
        let cw = f32::from(
            cx.text_system()
                .advance(id, self.font_size, 'M')
                .map(|s| s.width)
                .unwrap_or(px(8.)),
        )
        .max(4.);
        let ch = (f32::from(self.font_size) * 1.4).ceil();
        let cols = (f32::from(b.size.width) / cw).floor().clamp(2., 1000.) as usize;
        let rows = (f32::from(b.size.height) / ch).floor().clamp(1., 500.) as usize;
        self.geo.set(Geometry {
            origin: b.origin,
            width: cw,
            height: ch,
        });
        let mut t = self.term.lock();
        let size = WindowSize {
            num_cols: cols as u16,
            num_lines: rows as u16,
            cell_width: cw.round() as u16,
            cell_height: ch as u16,
        };
        if t.columns() != cols || t.screen_lines() != rows {
            t.resize(TermSize::new(cols, rows));
            *self.proxy.size.lock().unwrap() = size;
            if let Some(tx) = self.proxy.sender.get() {
                let _ = tx.send(Msg::Resize(size));
            }
        }
        let history = t.history_size();
        let screen = t.renderable_content();
        let mut spans = Vec::<Span>::new();
        let cursor = screen.cursor;
        let offset = screen.display_offset;
        for cell in screen.display_iter {
            let flags = cell.flags;
            if flags.contains(Flags::WIDE_CHAR_SPACER) {
                continue;
            }
            let mut fg = color(cell.fg, p);
            let mut bg = color(cell.bg, p);
            if flags.contains(Flags::INVERSE) {
                std::mem::swap(&mut fg, &mut bg)
            }
            if flags.contains(Flags::DIM) {
                fg = p.sub
            }
            if screen.selection.is_some_and(|s| s.contains(cell.point)) {
                bg = p.selected
            }
            if self.focused && cell.point == cursor.point && cursor.shape == CursorShape::Block {
                fg = p.bg;
                bg = p.accent
            }
            let c = if flags.contains(Flags::HIDDEN) || cell.c.is_control() {
                ' '
            } else {
                cell.c
            };
            if c == ' '
                && bg == p.side
                && !flags.intersects(Flags::ALL_UNDERLINES | Flags::STRIKEOUT)
            {
                continue;
            }
            let x = cell.point.column.0;
            let y = cell.point.line.0 + offset as i32;
            if spans.last().is_none_or(|s| {
                s.y != y
                    || s.x + s.cols != x
                    || s.fg != fg
                    || s.bg != bg
                    || s.flags != flags
                    || !c.is_ascii()
                    || !s.text.is_ascii()
            }) {
                spans.push(Span {
                    x,
                    y,
                    cols: 0,
                    fg,
                    bg,
                    flags,
                    text: String::new(),
                });
            }
            let span = spans.last_mut().unwrap();
            span.cols += if flags.contains(Flags::WIDE_CHAR) {
                2
            } else {
                1
            };
            span.text.push(c);
            if let Some(extra) = cell.zerowidth() {
                span.text.extend(extra)
            }
        }
        drop(t);
        if history > 0 {
            let height = f32::from(b.size.height);
            let thumb = (height * rows as f32 / (history + rows) as f32)
                .max(12.)
                .min(height);
            let top = (height - thumb) * (1. - offset as f32 / history as f32);
            let pos = point(b.right() - px(3.), b.origin.y + px(top));
            w.paint_quad(fill(
                Bounds::new(pos, size_px(3., thumb)),
                rgb(if offset > 0 { p.comment } else { p.border }),
            ));
        }
        for s in spans {
            let pos = b.origin + point(px(s.x as f32 * cw), px(s.y as f32 * ch));
            if s.bg != p.side {
                w.paint_quad(fill(
                    Bounds::new(pos, size_px(s.cols as f32 * cw, ch)),
                    rgb(s.bg),
                ))
            }
            let mut font = base.clone();
            if s.flags.contains(Flags::BOLD) {
                font.weight = FontWeight::BOLD;
            }
            if s.flags.contains(Flags::ITALIC) {
                font.style = FontStyle::Italic;
            }
            let run = TextRun {
                len: s.text.len(),
                font,
                color: rgb(s.fg).into(),
                background_color: None,
                underline: s
                    .flags
                    .intersects(Flags::ALL_UNDERLINES)
                    .then(|| UnderlineStyle {
                        thickness: px(1.),
                        ..Default::default()
                    }),
                strikethrough: s
                    .flags
                    .contains(Flags::STRIKEOUT)
                    .then(|| StrikethroughStyle {
                        thickness: px(1.),
                        ..Default::default()
                    }),
            };
            let line = w
                .text_system()
                .shape_line(s.text.into(), self.font_size, &[run], None);
            let _ = line.paint(pos, px(ch), TextAlign::Left, None, w, cx);
        }
        if cursor.shape != CursorShape::Hidden
            && (cursor.shape != CursorShape::Block || !self.focused)
        {
            let pos = b.origin
                + point(
                    px(cursor.point.column.0 as f32 * cw),
                    px((cursor.point.line.0 + offset as i32) as f32 * ch),
                );
            let rect = if cursor.shape == CursorShape::Beam {
                Bounds::new(pos, size_px(2., ch))
            } else {
                Bounds::new(pos + point(px(0.), px(ch - 2.)), size_px(cw, 2.))
            };
            w.paint_quad(fill(
                rect,
                rgb(if self.focused { p.accent } else { p.comment }),
            ));
        }
    }
}
fn size_px(x: f32, y: f32) -> Size<Pixels> {
    size(px(x), px(y))
}

impl Session {
    fn pointer(&self, pos: Point<Pixels>, shift: bool, action: u8, count: usize) {
        let g = self.geometry.get();
        if g.width == 0. {
            return;
        }
        let mut t = self.term.lock();
        let x = f32::from(pos.x - g.origin.x) / g.width;
        let col = (x as usize).min(t.columns() - 1);
        let y = ((f32::from(pos.y - g.origin.y) / g.height) as usize).min(t.screen_lines() - 1);
        if !shift
            && t.mode().intersects(TermMode::MOUSE_MODE)
            && t.mode().contains(TermMode::SGR_MOUSE)
        {
            if action == 32
                && !t
                    .mode()
                    .intersects(TermMode::MOUSE_DRAG | TermMode::MOUSE_MOTION)
            {
                return;
            }
            let code = if action == 3 { 0 } else { action };
            self.write(
                format!(
                    "\x1b[<{code};{};{}{}",
                    col + 1,
                    y + 1,
                    if action == 3 { 'm' } else { 'M' }
                )
                .into_bytes(),
            );
            return;
        }
        let point = GridPoint::new(
            Line(y as i32 - t.grid().display_offset() as i32),
            Column(col),
        );
        let side = if x.fract() > 0.5 {
            Side::Right
        } else {
            Side::Left
        };
        if action == 0 {
            let kind = match count {
                2 => SelectionType::Semantic,
                3.. => SelectionType::Lines,
                _ => SelectionType::Simple,
            };
            t.selection = Some(Selection::new(kind, point, side));
        } else if action == 32
            && let Some(s) = &mut t.selection
        {
            s.update(point, side)
        }
    }
    fn wheel(&self, e: &ScrollEvent) {
        let step = self.geometry.get().height.max(1.);
        let lines = self.wheel.get() + f32::from(e.delta.pixel_delta(px(step * 3.)).y) / step;
        self.wheel.set(lines.fract());
        let n = (lines as i32).clamp(-80, 80);
        if n == 0 {
            return;
        }
        let mode = *self.term.lock().mode();
        if !e.modifiers.shift
            && mode.intersects(TermMode::MOUSE_MODE)
            && mode.contains(TermMode::SGR_MOUSE)
        {
            for _ in 0..n.abs() {
                self.pointer(e.position, false, if n > 0 { 64 } else { 65 }, 0)
            }
        } else if !e.modifiers.shift
            && mode.contains(TermMode::ALT_SCREEN | TermMode::ALTERNATE_SCROLL)
        {
            let prefix = if mode.contains(TermMode::APP_CURSOR) {
                "\x1bO"
            } else {
                "\x1b["
            };
            self.write(
                format!("{prefix}{}", if n > 0 { 'A' } else { 'B' })
                    .repeat(n.unsigned_abs() as usize)
                    .into_bytes(),
            )
        } else {
            self.term.lock().scroll_display(Scroll::Delta(n))
        }
    }
}
impl Axon {
    pub fn terminal_panel(&self, w: &Window, cx: &Context<Self>) -> AnyElement {
        let p = palette();
        let dock = &self.dock;
        let focus = self.terminal_focus.is_focused(w);
        let mut tabs = row()
            .id("shell-tabs")
            .flex_1()
            .min_w_0()
            .overflow_x_scroll();
        let mut panes = row().gap_0().flex_1().min_h_0();
        let mut prior: Option<&Session> = None;
        let group = dock.group();
        for session in &dock.sessions {
            let id = session.id;
            let active = id == dock.active;
            let title = session.proxy.title.lock().unwrap().clone();
            let name = if session.exited() {
                "exited".into()
            } else if title.is_empty() {
                session.shell.clone()
            } else {
                title
            };
            tabs = tabs.child(
                hit(format!("shell-tab-{id}"))
                    .flex_none()
                    .gap_2()
                    .max_w(px(240.))
                    .when(active, |r| r.bg(rgb(p.selected)))
                    .child(icon("terminal", if active { p.accent } else { p.sub }))
                    .child(
                        label(
                            format!("{id}   {name}"),
                            if active { p.text } else { p.sub },
                        )
                        .truncate(),
                    )
                    .on_click(cx.listener(move |s, _, w, cx| {
                        s.dock.active = id;
                        s.terminal_focus.focus(w, cx);
                        cx.notify()
                    })),
            );
            if session.group != group {
                continue;
            }
            if let Some(left) = prior {
                let a = left.id;
                let start = left.weight;
                let both = start + session.weight;
                let unit =
                    ((f32::from(session.geometry.get().origin.x - left.geometry.get().origin.x))
                        / start)
                        .max(1.);
                panes = panes.child(
                    div()
                        .id(("pane-boundary", a))
                        .w(px(5.))
                        .h_full()
                        .cursor_col_resize()
                        .flex_none()
                        .bg(rgb(p.border))
                        .hover(|d| d.bg(rgb(p.accent)))
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |s, e: &MouseDownEvent, _, _| {
                                s.dock.splitter =
                                    Some((a, id, e.position.x.into(), unit, start, both))
                            }),
                        ),
                );
            }
            prior = Some(session);
            let surface = Surface {
                term: session.term.clone(),
                proxy: session.proxy.clone(),
                geo: session.geometry.clone(),
                family: self.settings.font_family.clone(),
                font_size: px((self.settings.font_size + dock.zoom).clamp(8., 42.)),
                focused: active && focus,
            };
            panes = panes.child(
                col()
                    .id(("shell", id))
                    .h_full()
                    .flex_1()
                    .flex_grow(session.weight)
                    .min_w_0()
                    .p_2()
                    .overflow_hidden()
                    .cursor_text()
                    .border_t_1()
                    .border_color(rgb(if active && focus { p.accent } else { p.border }))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |s, e: &MouseDownEvent, w, cx| {
                            s.dock.active = id;
                            s.terminal_focus.focus(w, cx);
                            s.current().editing = false;
                            if let Some(term) = s.dock.current() {
                                term.pointer(e.position, e.modifiers.shift, 0, e.click_count)
                            }
                            cx.notify()
                        }),
                    )
                    .on_mouse_down(
                        MouseButton::Right,
                        cx.listener(move |s, _, w, cx| {
                            s.dock.active = id;
                            s.action("Terminal actions", w, cx)
                        }),
                    )
                    .on_mouse_up(
                        MouseButton::Left,
                        cx.listener(move |s, e: &MouseUpEvent, _, cx| {
                            if let Some(term) = s.dock.current().filter(|t| t.id == id) {
                                term.pointer(e.position, e.modifiers.shift, 3, 0)
                            }
                            cx.notify()
                        }),
                    )
                    .on_mouse_move(cx.listener(move |s, e: &MouseMoveEvent, _, cx| {
                        if e.pressed_button == Some(MouseButton::Left)
                            && let Some(term) = s.dock.current().filter(|t| t.id == id)
                        {
                            term.pointer(e.position, e.modifiers.shift, 32, 0);
                            cx.notify()
                        }
                    }))
                    .on_scroll(cx.listener(move |s, e: &ScrollEvent, _, cx| {
                        if e.modifiers.control {
                            s.dock.zoom = (s.dock.zoom
                                + f32::from(e.delta.pixel_delta(px(20.)).y).signum())
                            .clamp(-8., 12.);
                            cx.notify();
                            cx.stop_propagation();
                            return;
                        }
                        if let Some(term) = s.dock.sessions.iter().find(|t| t.id == id) {
                            term.wheel(e);
                            cx.notify()
                        }
                        cx.stop_propagation();
                    }))
                    .child(
                        canvas(
                            |_, _, _| (),
                            move |bounds, _, w, cx| surface.paint(bounds, w, cx),
                        )
                        .w_full()
                        .flex_1(),
                    )
                    .when(session.exited(), |r| {
                        r.child(label(
                            "Process exited   ·   Press Enter to start a new shell",
                            p.sub,
                        ))
                    }),
            );
        }
        let height = self
            .settings
            .terminal_height
            .clamp(115., (f32::from(w.viewport_size().height) - 250.).max(115.));
        col()
            .id("terminal-panel")
            .track_focus(&self.terminal_focus)
            .min_h_0()
            .when(dock.expanded, |r| r.flex_1())
            .when(!dock.expanded, |r| r.flex_none().h(px(height)))
            .child(
                div()
                    .id("drag-terminal")
                    .h(px(7.))
                    .flex_none()
                    .cursor_row_resize()
                    .hover(|r| r.bg(rgb(p.accent)))
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |s, e: &MouseDownEvent, _, _| {
                            s.drag = Some((2, e.position.y.into(), height))
                        }),
                    ),
            )
            .child(
                col()
                    .flex_1()
                    .min_h_0()
                    .bg(rgb(p.side))
                    .rounded(px(13.))
                    .overflow_hidden()
                    .child(
                        row()
                            .px_3()
                            .h(px(39.))
                            .flex_none()
                            .text_size(px(12.))
                            .child(
                                label("Terminal", p.text)
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .mr_2(),
                            )
                            .child(tabs)
                            .child(button("New terminal", "plus", "", p.text, cx))
                            .child(button("Terminal shell", "chevron-down", "", p.sub, cx).px_0())
                            .child(button("Split terminal", "columns-2", "", p.sub, cx))
                            .child(button("Find in terminal", "search", "", p.sub, cx))
                            .child(button("Clear terminal", "eraser", "", p.sub, cx))
                            .child(button("Kill terminal", "trash", "", p.sub, cx))
                            .child(button(
                                "Maximize terminal",
                                if dock.expanded {
                                    "minimize"
                                } else {
                                    "maximize"
                                },
                                "",
                                p.sub,
                                cx,
                            ))
                            .child(button("Terminal", "x", "", p.sub, cx)),
                    )
                    .child(panes),
            )
            .into_any_element()
    }
}
