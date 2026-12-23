//! A single settings window with live previews. Apply advances the Cancel checkpoint.
use super::*;
use ui::*;

const PAGES: [(&str, &str, &str); 6] = [
    (
        "Appearance",
        "palette",
        "theme colors font size corners syntax",
    ),
    (
        "Editor",
        "file-pen",
        "wrap notebook autosave minimap plots matplotlib seaborn",
    ),
    (
        "Workspace",
        "folder-open",
        "files explorer hidden directory sidebar",
    ),
    (
        "Terminal",
        "square-terminal",
        "shell scrollback history height",
    ),
    (
        "Neural Lens",
        "brain-circuit",
        "recording memory events limit",
    ),
    ("Keymap", "keyboard", "keyboard shortcuts keybindings"),
];
pub struct Preferences {
    baseline: Settings,
    original_mini: bool,
    page: usize,
    filter: Entity<InputState>,
}
fn title(name: &'static str) -> Div {
    label(name, palette().text)
        .font_weight(FontWeight::SEMIBOLD)
        .text_size(px(14.))
}
fn setting(name: &'static str, detail: &'static str) -> Div {
    row().w_full().min_h(px(54.)).gap_3().flex_none().child(
        col()
            .flex_1()
            .gap_1()
            .child(label(name, palette().text))
            .child(label(detail, palette().sub).text_size(px(12.))),
    )
}
fn line() -> Div {
    div()
        .w_full()
        .flex_none()
        .h(px(1.))
        .bg(rgb(palette().border))
}
fn choose(cmd: &'static str, value: &str, cx: &Context<Axon>) -> Stateful<Div> {
    let p = palette();
    button(cmd, "", "", p.text, cx)
        .gap_2()
        .h(px(32.))
        .max_w(px(220.))
        .rounded(px(8.))
        .bg(rgb(p.raised))
        .border_1()
        .border_color(rgb(p.border))
        .child(div().truncate().child(value.to_owned()))
        .child(icon("chevron-down", p.sub))
}
fn switch(name: &'static str, on: bool, cx: &Context<Axon>) -> Stateful<Div> {
    let p = palette();
    hit(name)
        .rounded_full()
        .w(px(38.))
        .h(px(22.))
        .p(px(3.))
        .flex_none()
        .bg(rgb(if on { p.accent } else { p.border }))
        .when(on, |r| r.justify_end())
        .child(
            div()
                .size(px(16.))
                .rounded_full()
                .bg(rgb(if on { p.bg } else { p.text })),
        )
        .on_click(cx.listener(move |s, _, w, cx| s.adjust(name, 1, w, cx)))
}
fn stepper(name: &'static str, value: String, cx: &Context<Axon>) -> Div {
    let p = palette();
    let step = |i: i32| {
        hit(format!("{name}{i}"))
            .size(px(28.))
            .px_0()
            .justify_center()
            .child(icon(if i < 0 { "minus" } else { "plus" }, p.sub))
            .on_click(cx.listener(move |s, _, w, cx| s.adjust(name, i, w, cx)))
    };
    row()
        .h(px(32.))
        .bg(rgb(p.raised))
        .border_1()
        .border_color(rgb(p.border))
        .rounded(px(8.))
        .flex_none()
        .child(step(-1))
        .child(label(value, p.text).min_w(px(55.)).text_center())
        .child(step(1))
}
impl Axon {
    pub fn show_settings(&mut self, keymap: bool, w: &mut Window, cx: &mut Context<Self>) {
        let field = cx.new(|cx| InputState::new(w, cx).placeholder("Search settings"));
        cx.subscribe(&field, |s, field, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change)
                && let Some(prefs) = &mut s.prefs
            {
                let q = field.read(cx).value().to_lowercase();
                if !q.is_empty()
                    && let Some(i) = PAGES.iter().position(|(name, _, keys)| {
                        name.to_lowercase().contains(&q) || keys.contains(&q)
                    })
                {
                    prefs.page = i;
                }
                cx.notify()
            }
        })
        .detach();
        self.prefs = Some(Preferences {
            baseline: self.settings.clone(),
            original_mini: self.mini,
            page: if keymap { 5 } else { 0 },
            filter: field,
        });
        self.current().editing = false;
        self.focus.focus(w, cx);
        cx.notify();
    }
    pub fn apply_interface(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        theme::apply(&self.settings, cx);
        for t in &mut self.tabs {
            t.list.remeasure();
            t.mini_cache.borrow_mut().clear();
        }
        w.refresh();
        cx.notify()
    }
    pub fn save_settings(&mut self) -> bool {
        let saved = toml::to_string_pretty(&self.settings)
            .map_err(anyhow::Error::from)
            .and_then(|s| atomic(&home().join("settings.toml"), s.as_bytes(), None));
        match saved {
            Ok(()) => {
                self.message = "Settings saved".into();
                true
            }
            Err(e) => {
                self.message = format!("Could not save settings • {e}");
                false
            }
        }
    }
    pub fn finish_settings(&mut self, cmd: &str, w: &mut Window, cx: &mut Context<Self>) {
        let Some(mut prefs) = self.prefs.take() else {
            return;
        };
        if cmd == "Cancel" {
            self.settings = prefs.baseline;
            self.mini = prefs.original_mini;
            self.message.clear();
        } else if !self.save_settings() {
            self.prefs = Some(prefs);
            cx.notify();
            return;
        } else if cmd == "Apply" {
            prefs.baseline = self.settings.clone();
            prefs.original_mini = self.mini;
            self.prefs = Some(prefs);
        }
        self.apply_interface(w, cx);
        self.update_wrap(w, cx);
        self.refresh_project(false, cx);
        self.focus.focus(w, cx);
    }
    fn update_wrap(&self, w: &mut Window, cx: &mut Context<Self>) {
        for tab in &self.tabs {
            for cell in &tab.book.cells {
                if let Some(editor) = tab.editors.get(&cell.key) {
                    let wrap = self.settings.wrap || (!tab.is_text() && cell.kind() != "code");
                    editor.update(cx, |e, cx| e.set_soft_wrap(wrap, w, cx));
                }
            }
        }
    }
    pub fn adjust(&mut self, key: &str, delta: i32, w: &mut Window, cx: &mut Context<Self>) {
        self.message.clear();
        let d = delta as f32;
        let cfg = &mut self.settings;
        match key {
            "Font size" => cfg.font_size = (cfg.font_size + d).clamp(9., 32.),
            "Corners" => cfg.cell_radius = (cfg.cell_radius + 2. * d).clamp(0., 24.),
            "Explorer width" => cfg.left = (cfg.left + d * 12.).clamp(170., 460.),
            "Autosave" => cfg.autosave_ms = if cfg.autosave_ms == 0 { 1800 } else { 0 },
            "Delay" => {
                cfg.autosave_ms = cfg
                    .autosave_ms
                    .saturating_add_signed(delta as i64 * 200)
                    .clamp(200, 60000)
            }
            "Minimap" => {
                self.mini = !self.mini;
                cfg.show_minimap = self.mini
            }
            "Wrap" => {
                cfg.wrap = !cfg.wrap;
                self.update_wrap(w, cx)
            }
            "Hidden" => {
                cfg.hidden = !cfg.hidden;
                self.refresh_project(false, cx)
            }
            "Scrollback" => {
                cfg.scrollback = cfg
                    .scrollback
                    .saturating_add_signed(delta as isize * 1000)
                    .clamp(0, 100_000)
            }
            "Height" => cfg.terminal_height = (cfg.terminal_height + d * 20.).clamp(115., 1200.),
            "Events" => {
                cfg.trace_ops = cfg
                    .trace_ops
                    .saturating_add_signed(delta as isize * 64)
                    .clamp(64, 4096)
            }
            "Memory" => {
                cfg.trace_mb = cfg
                    .trace_mb
                    .saturating_add_signed(delta as isize * 32)
                    .clamp(32, 2048)
            }
            "Reset colors" => cfg.syntax.clear(),
            "Reset page" => {
                let defaults = Settings::default();
                match self.prefs.as_ref().map(|p| p.page) {
                    Some(0) => {
                        cfg.theme = defaults.theme;
                        cfg.font_family = defaults.font_family;
                        cfg.font_size = defaults.font_size;
                        cfg.cell_radius = defaults.cell_radius;
                        cfg.syntax.clear();
                        cfg.primary = defaults.primary;
                    }
                    Some(1) => {
                        cfg.plot_style = defaults.plot_style;
                        cfg.wrap = defaults.wrap;
                        cfg.autosave_ms = defaults.autosave_ms;
                        self.mini = true;
                        cfg.show_minimap = true;
                        self.update_wrap(w, cx)
                    }
                    Some(2) => {
                        cfg.left = defaults.left;
                        cfg.hidden = false;
                        self.refresh_project(false, cx)
                    }
                    Some(3) => {
                        cfg.shell.clear();
                        cfg.terminal_height = defaults.terminal_height;
                        cfg.scrollback = defaults.scrollback;
                    }
                    Some(4) => {
                        cfg.trace_mb = defaults.trace_mb;
                        cfg.trace_ops = defaults.trace_ops;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        self.apply_interface(w, cx)
    }
    pub fn settings_key(&mut self, e: &KeyDownEvent, w: &mut Window, cx: &mut Context<Self>) {
        let key = e.keystroke.key.as_str();
        let m = e.keystroke.modifiers;
        let prefs = self.prefs.as_mut().unwrap();
        match key {
            "escape" => self.finish_settings("Cancel", w, cx),
            "enter" => self.finish_settings("OK", w, cx),
            "s" if m.control => self.finish_settings("Apply", w, cx),
            "f" if m.control => prefs.filter.update(cx, |f, cx| f.focus(w, cx)),
            "down" | "up" => {
                prefs.page =
                    (prefs.page + if key == "up" { PAGES.len() - 1 } else { 1 }) % PAGES.len()
            }
            _ => return,
        }
        cx.stop_propagation();
        w.prevent_default();
        cx.notify();
    }
    pub fn preferences(&self, w: &Window, cx: &Context<Self>) -> AnyElement {
        let prefs = self.prefs.as_ref().unwrap();
        let p = palette();
        let cfg = &self.settings;
        let mut nav = col()
            .gap_1()
            .p_3()
            .h_full()
            .w(px(198.))
            .flex_none()
            .bg(rgb(p.side))
            .child(div().mb_2().child(Input::new(&prefs.filter)));
        for (i, (name, symbol, _)) in PAGES.iter().enumerate() {
            let active = prefs.page == i;
            nav = nav.child(
                hit(format!("pref-{name}"))
                    .gap_2()
                    .h(px(34.))
                    .rounded(px(8.))
                    .when(active, |r| r.bg(rgb(p.selected)))
                    .child(icon(symbol, if active { p.accent } else { p.sub }))
                    .child(*name)
                    .on_click(cx.listener(move |s, _, _, cx| {
                        s.prefs.as_mut().unwrap().page = i;
                        s.message.clear();
                        cx.notify()
                    })),
            );
        }
        let mut content = col()
            .id(("preference-page", prefs.page))
            .overflow_y_scroll()
            .h_full()
            .flex_1()
            .px_5()
            .py_4()
            .gap_2()
            .child(
                row()
                    .mb_1()
                    .child(title(PAGES[prefs.page].0).text_size(px(18.)))
                    .child(div().flex_1())
                    .when(prefs.page != 5, |r| {
                        r.child(
                            hit("pref-default")
                                .child(icon("rotate-ccw", p.sub))
                                .child(label("Reset page", p.sub).text_size(px(12.)))
                                .on_click(
                                    cx.listener(|s, _, w, cx| s.adjust("Reset page", 1, w, cx)),
                                ),
                        )
                    }),
            );
        match prefs.page {
            0 => {
                let mut themes = row().gap_2().flex_none();
                for name in theme::THEMES {
                    let scheme = theme::Palette::named(name);
                    let active = name == cfg.theme;
                    let mut swatches = row()
                        .gap_1()
                        .p_2()
                        .bg(rgb(scheme.paper))
                        .rounded(px(6.))
                        .justify_between();
                    for color in [
                        scheme.purple,
                        scheme.blue,
                        scheme.cyan,
                        scheme.green,
                        scheme.number,
                    ] {
                        swatches = swatches
                            .child(div().flex_1().h(px(16.)).rounded(px(4.)).bg(rgb(color)));
                    }
                    themes = themes.child(
                        col()
                            .id(name)
                            .flex_1()
                            .rounded(px(11.))
                            .p_2()
                            .gap_2()
                            .bg(rgb(scheme.bg))
                            .border_1()
                            .border_color(rgb(if active { p.accent } else { p.border }))
                            .cursor_pointer()
                            .hover(|r| r.border_color(rgb(p.accent)))
                            .child(swatches)
                            .child(
                                row()
                                    .px_1()
                                    .child(
                                        label(name, scheme.text)
                                            .text_size(px(12.))
                                            .truncate()
                                            .flex_1(),
                                    )
                                    .when(active, |r| r.child(icon("circle-check", p.accent))),
                            )
                            .on_click(cx.listener(move |s, _, w, cx| {
                                s.appearance("Color theme", name.to_string(), w, cx)
                            })),
                    );
                }
                let token =
                    |text: &'static str, key: &str| label(text, theme::token_color(cfg, key));
                let preview = col()
                    .rounded(px(cfg.cell_radius))
                    .bg(rgb(p.side))
                    .border_1()
                    .border_color(rgb(p.border))
                    .px_3()
                    .py_2()
                    .flex_none()
                    .font_family(cfg.font_family.clone())
                    .text_size(px(cfg.font_size.min(22.)))
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .child(
                        row()
                            .gap_0()
                            .child(token("def ", "keyword"))
                            .child(token("forward", "function"))
                            .child("(x, w):"),
                    )
                    .child(
                        row()
                            .gap_0()
                            .pl_5()
                            .child(token("return ", "keyword"))
                            .child("x ")
                            .child(token("@", "operator"))
                            .child(" w ")
                            .child(token("+ ", "operator"))
                            .child(token("0.1", "number")),
                    );
                content = content
                    .child(themes)
                    .child(preview)
                    .child(setting("Font family", "Editor and terminal").child(choose(
                        "Font family",
                        &cfg.font_family,
                        cx,
                    )))
                    .child(line())
                    .child(setting("Font size", "Measured in pixels").child(stepper(
                        "Font size",
                        format!("{} px", cfg.font_size),
                        cx,
                    )))
                    .child(line())
                    .child(
                        setting("Cell corners", "Set to zero for square cells").child(stepper(
                            "Corners",
                            format!("{} px", cfg.cell_radius),
                            cx,
                        )),
                    )
                    .child(line())
                    .child(
                        setting("Syntax colors", "Overrides follow you across themes")
                            .child(choose("Syntax colors", "Customize", cx)),
                    );
            }
            1 => {
                content =
                    content
                        .child(
                            setting("Plot style", "Matplotlib and Seaborn · next run")
                                .child(choose("Plot style", &cfg.plot_style, cx)),
                        )
                        .child(line())
                        .child(
                            setting("Word wrap", "Wrap long lines in the editor")
                                .child(switch("Wrap", cfg.wrap, cx)),
                        )
                        .child(line())
                        .child(
                            setting("Notebook minimap", "Show a scrollable outline beside cells")
                                .child(switch("Minimap", self.mini, cx)),
                        )
                        .child(line())
                        .child(
                            setting("Auto save", "Update named files after editing stops")
                                .child(switch("Autosave", cfg.autosave_ms != 0, cx)),
                        )
                        .when(cfg.autosave_ms != 0, |r| {
                            r.child(
                                setting("Save delay", "Time since the last edit").child(stepper(
                                    "Delay",
                                    format!("{} ms", cfg.autosave_ms),
                                    cx,
                                )),
                            )
                        });
            }
            2 => {
                content = content
                    .child(
                        setting(
                            "Show hidden files",
                            "Include dotfiles in the tree and searches",
                        )
                        .child(switch("Hidden", cfg.hidden, cx)),
                    )
                    .child(line())
                    .child(
                        setting("Explorer width", "Initial width of the project panel").child(
                            stepper("Explorer width", format!("{} px", cfg.left as u32), cx),
                        ),
                    )
                    .child(line())
                    .child(title("Open folders"))
                    .children(self.project.roots.iter().map(|root| {
                        row()
                            .gap_2()
                            .child(icon("folder-open", p.gold))
                            .child(label(root.display().to_string(), p.sub).truncate())
                    }))
            }
            3 => {
                content =
                    content
                        .child(
                            setting("Default shell", "Applies to new sessions").child(choose(
                                "Terminal shell",
                                if cfg.shell.is_empty() {
                                    "Login shell"
                                } else {
                                    &cfg.shell
                                },
                                cx,
                            )),
                        )
                        .child(line())
                        .child(
                            setting("Panel height", "Height when the terminal is docked").child(
                                stepper("Height", format!("{} px", cfg.terminal_height as u32), cx),
                            ),
                        )
                        .child(line())
                        .child(
                            setting("Scrollback", "Lines retained in each new session")
                                .child(stepper("Scrollback", cfg.scrollback.to_string(), cx)),
                        )
            }
            4 => {
                content = content
                    .child(
                        setting("Recorded operations", "Maximum events per recording")
                            .child(stepper("Events", cfg.trace_ops.to_string(), cx)),
                    )
                    .child(line())
                    .child(
                        setting("Snapshot budget", "Estimated storage per recording")
                            .child(stepper("Memory", format!("{} MiB", cfg.trace_mb), cx)),
                    )
            }
            _ => {
                content = content.child(label("Workspace shortcuts", p.sub));
                for (name, keys) in [
                    ("Open folder", "Ctrl K   Ctrl O"),
                    ("Open file", "Ctrl O"),
                    ("Focus explorer", "Ctrl Shift E"),
                    ("Quick open", "Ctrl P"),
                    ("Search in files", "Ctrl Shift F"),
                    ("Toggle sidebar", "Ctrl B"),
                    ("Rename item", "F2"),
                    ("Move to Trash", "Delete"),
                    ("Next / previous tab", "Ctrl Tab  /  Ctrl Shift Tab"),
                    ("Reopen tab", "Ctrl Shift T"),
                    ("Save all", "Ctrl K   S"),
                    ("Keyboard shortcuts", "Ctrl K   Ctrl S"),
                    ("Terminal", "Ctrl `"),
                    ("Settings", "Ctrl ,"),
                    ("Format", "Ctrl Shift I"),
                    ("Run cell", "Ctrl Enter"),
                    ("Visualize", "Ctrl Shift V"),
                ] {
                    content = content.child(
                        row()
                            .flex_none()
                            .h(px(29.))
                            .child(name)
                            .child(div().flex_1())
                            .child(
                                label(keys, p.accent)
                                    .rounded(px(6.))
                                    .bg(rgb(p.raised))
                                    .px_2()
                                    .py_1()
                                    .text_size(px(12.)),
                            ),
                    );
                }
            }
        }
        let action = |cmd: &'static str| {
            hit(format!("preferences-{cmd}"))
                .px_4()
                .h(px(31.))
                .rounded(px(8.))
                .border_1()
                .border_color(rgb(p.border))
                .when(cmd == "OK", |b| b.bg(rgb(p.accent)).text_color(rgb(p.bg)))
                .child(cmd)
                .on_click(cx.listener(move |s, _, w, cx| s.finish_settings(cmd, w, cx)))
        };
        let dims = w.viewport_size();
        let modal =
            col()
                .rounded(px(18.))
                .overflow_hidden()
                .border_1()
                .border_color(rgb(p.border))
                .shadow_lg()
                .bg(rgb(p.paper))
                .w(px((f32::from(dims.width) - 54.).clamp(320., 824.)))
                .h(px((f32::from(dims.height) - 62.).clamp(280., 620.)))
                .child(
                    row()
                        .px_4()
                        .h(px(48.))
                        .gap_2()
                        .flex_none()
                        .child(icon("settings", p.accent))
                        .child(title("Settings"))
                        .child(div().flex_1())
                        .child(hit("preferences-close").child(icon("x", p.sub)).on_click(
                            cx.listener(|s, _, w, cx| s.finish_settings("Cancel", w, cx)),
                        )),
                )
                .child(line())
                .child(row().gap_0().flex_1().min_h_0().child(nav).child(content))
                .child(line())
                .child(
                    row()
                        .h(px(56.))
                        .px_4()
                        .flex_none()
                        .gap_2()
                        .child(label(self.message.clone(), p.sub).truncate().flex_1())
                        .child(action("Cancel"))
                        .child(action("Apply"))
                        .child(action("OK")),
                );
        div()
            .absolute()
            .inset_0()
            .occlude()
            .bg(rgba(0x0405109c))
            .flex()
            .items_center()
            .justify_center()
            .child(modal)
            .into_any_element()
    }
}
