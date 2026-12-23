use super::*;
pub const COMMANDS: &[&str] = &[
    "New",
    "Open",
    "Recent",
    "Save",
    "Save As",
    "Recover",
    "Export Python",
    "Export stripped copy",
    "Close tab",
    "Python environment",
    "Run",
    "Run selected",
    "Run all",
    "Run above",
    "Run below",
    "Restart and run all",
    "Interrupt",
    "Restart",
    "Inspect",
    "Inspect run",
    "Evaluate expression",
    "Visualize",
    "Variables",
    "Search variables",
    "Sort variables",
    "Lens",
    "Files",
    "Outline",
    "History",
    "Zen",
    "Sidebar",
    "Minimap",
    "Settings",
    "Terminal",
    "New terminal",
    "Split terminal",
    "Maximize terminal",
    "Kill terminal",
    "Find in terminal",
    "Clear terminal",
    "Select all terminal text",
    "Copy terminal",
    "Paste terminal",
    "Color theme",
    "Syntax colors",
    "Font family",
    "Font size",
    "Cell corners",
    "Terminal shell",
    "Find",
    "Replace",
    "Add Markdown",
    "Insert above",
    "Insert below",
    "Duplicate",
    "Delete",
    "Move up",
    "Move down",
    "Copy cells",
    "Paste cells",
    "Split",
    "Merge",
    "Markdown",
    "Code",
    "Raw",
    "Fold input",
    "Fold output",
    "Fold section",
    "Clear outputs",
    "Clear all outputs",
    "Undo",
    "Redo",
    "Format",
    "Diagnostics",
    "Complete",
    "Documentation",
    "Definition",
    "Toggle comment",
    "Run dependents",
    "Search graph",
    "Export visualization",
    "Export PNG",
    "Export graph",
    "Statistics",
];

impl Axon {
    pub fn prompt(
        &mut self,
        kind: &str,
        options: Vec<String>,
        value: &str,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let field = cx.new(|cx| {
            InputState::new(w, cx)
                .placeholder(match kind {
                    "Settings" => "Search settings",
                    "Commands" => "Type a command",
                    "Font family" => "Search installed fonts",
                    "Terminal shell" => "Search shells or enter a path",
                    "Find in terminal" => "Search scrollback",
                    "Syntax colors" => "Filter by token name",
                    _ if !options.is_empty() => "Filter options",
                    _ => "",
                })
                .masked(kind == "Password")
                .default_value(value.to_owned())
        });
        cx.subscribe(&field, |s, _, _: &InputEvent, cx| {
            if let Some(d) = s.dialog.as_mut() {
                d.scroll.set_offset(point(px(0.), px(0.)));
                d.index = 0
            }
            cx.notify()
        })
        .detach();
        field.update(cx, |e, cx| {
            e.focus(w, cx);
            if !value.is_empty() {
                e.select_all(w, cx)
            }
        });
        self.dialog = Some(Prompt {
            kind: kind.into(),
            field,
            index: 0,
            options,
            scroll: ScrollHandle::new(),
        });
        cx.notify()
    }
    pub fn choices(&self, cx: &App) -> Vec<String> {
        let Some(d) = &self.dialog else { return vec![] };
        let s = d.field.read(cx).value().to_lowercase();
        d.options
            .iter()
            .filter(|x| x.to_lowercase().contains(&s))
            .take(
                if matches!(
                    d.kind.as_str(),
                    "Font family" | "Syntax colors" | "Commands" | "Terminal shell"
                ) {
                    128
                } else {
                    10
                },
            )
            .cloned()
            .collect()
    }
    pub fn submit(&mut self, pick: Option<String>, w: &mut Window, cx: &mut Context<Self>) {
        let opts = self.choices(cx);
        let Some(d) = self.dialog.take() else { return };
        self.focus.focus(w, cx);
        self.current().editing = false;
        let raw = d.field.read(cx).value().to_string();
        let value = pick
            .or_else(|| {
                if matches!(
                    d.kind.as_str(),
                    "Open" | "Python environment" | "Terminal shell"
                ) && raw.starts_with('/')
                    && Path::new(&raw).exists()
                {
                    None
                } else {
                    opts.get(d.index).cloned()
                }
            })
            .unwrap_or(raw);
        let kind = d.kind.as_str();
        match kind {
            "Terminal actions" | "Commands" | "Settings" | "Close window" | "Close tab"
                if COMMANDS.contains(&value.as_str()) || d.options.contains(&value) =>
            {
                if value == "Commands" {
                    return;
                }
                self.action(&value, w, cx)
            }
            "Open" | "Recent" | "Quick open" | "Recover" if !value.is_empty() => {
                self.open(self.dir.join(value), cx)
            }
            "Save As" | "Export Python" | "Export stripped copy" if !value.is_empty() => {
                let mut p = self.dir.join(value);
                if p.extension().is_none() {
                    p.set_extension(if kind == "Export Python" {
                        "py"
                    } else {
                        "ipynb"
                    });
                }
                self.write(
                    self.active,
                    Some(p),
                    kind == "Export Python",
                    kind == "Export stripped copy",
                    cx,
                )
            }
            "Python environment" if !value.is_empty() => {
                let t = self.current();
                t.tx = None;
                t.generation += 1;
                t.event(json!({"event":"reset"}));
                t.python = value;
                self.message = "Environment selected • Run to start".into()
            }
            "Input" | "Password" => {
                self.current().prompt = None;
                self.send(json!({"cmd":"input","text":value}), cx)
            }
            "Inspect" | "Evaluate expression" => {
                self.current().lens.grad = false;
                self.send(
                    json!({"cmd":"inspect","name":value,"explicit":kind=="Evaluate expression"}),
                    cx,
                )
            }
            "Search variables" => self.current().lens.filter = value,
            "Search graph" => {
                let lens = &mut self.current().lens;
                if let Some(i) = lens
                    .trace
                    .iter()
                    .position(|v| v["op"].as_str().unwrap_or("").contains(&value))
                {
                    lens.step = i;
                    lens.page = 2
                }
            }
            "Find" if !value.is_empty() => {
                self.find = value.clone();
                let t = self.current();
                let n = t.book.cells.len();
                if let Some(i) = (1..=n)
                    .map(|j| (j + t.current) % n)
                    .find(|&i| t.book.cells[i].source().contains(&value))
                {
                    t.jump(i);
                    if let Some(start) = t.book.cells[i].source().find(&value) {
                        self.action("Edit", w, cx);
                        if let Some(editor) = self.editor(w, cx) {
                            editor.update(cx, |e, cx| {
                                e.set_selected_range(start..start + value.len(), cx)
                            })
                        }
                    }
                } else {
                    self.message = "No matches".into()
                }
            }
            "Replace" if !value.is_empty() => {
                self.find = value;
                self.prompt("Replace all with", vec![], "", w, cx)
            }
            "Replace all with" => {
                let from = self.find.clone();
                let t = self.current();
                t.checkpoint();
                for c in &mut t.book.cells {
                    c.set(&c.source().replace(&from, &value))
                }
                t.editors.clear();
                t.refresh();
                self.dirty(self.active, cx)
            }
            "Complete" => {
                if let Some(editor) = self.editor(w, cx) {
                    editor.update(cx, |e, cx| {
                        e.focus(w, cx);
                        e.insert(value, w, cx)
                    })
                }
            }
            "Syntax colors" if d.options.contains(&value) => {
                self.prompt(
                    &format!("Color · {value}"),
                    vec![],
                    &format!("#{:06x}", theme::token_color(&self.settings, &value)),
                    w,
                    cx,
                );
            }
            k if k.starts_with("Color · ") => self.appearance(k, value, w, cx),
            "Find in terminal" | "Paste multiple lines?" => {
                self.terminal_submit(kind, value, w, cx)
            }
            "Color theme" | "Font family" | "Font size" | "Cell corners" | "Terminal shell" => {
                self.appearance(kind, value, w, cx)
            }
            _ => {}
        }
        cx.notify()
    }
    pub fn key(&mut self, e: &KeyDownEvent, w: &mut Window, cx: &mut Context<Self>) {
        let k = e.keystroke.key.as_str();
        let m = &e.keystroke.modifiers;
        if let Some(d) = &self.dialog {
            match k {
                "escape" => {
                    let terminal = matches!(
                        d.kind.as_str(),
                        "Terminal actions" | "Find in terminal" | "Paste multiple lines?"
                    );
                    if matches!(d.kind.as_str(), "Input" | "Password") {
                        self.send(json!({"cmd":"interrupt"}), cx);
                        self.current().prompt = None;
                    }
                    self.pending_paste = None;
                    self.dialog = None;
                    if terminal {
                        self.terminal_focus.focus(w, cx)
                    } else {
                        self.focus.focus(w, cx);
                    }
                }
                "enter" => self.submit(None, w, cx),
                "up" | "down" => {
                    let len = self.choices(cx).len().max(1);
                    let i = d.index;
                    let next = (i + if k == "up" { len - 1 } else { 1 }) % len;
                    d.scroll.scroll_to_item(next);
                    self.dialog.as_mut().unwrap().index = next;
                }
                _ => return,
            }
            cx.stop_propagation();
            cx.notify();
            return;
        }
        let key = format!(
            "{}{}{}{}",
            if m.control { "ctrl-" } else { "" },
            if m.shift { "shift-" } else { "" },
            if m.alt { "alt-" } else { "" },
            k
        );
        if self.terminal_key(e, &key, w, cx) {
            return;
        }
        let editing = self.tab().editing;
        let action = match key.as_str() {
            "ctrl-n" => "New",
            "ctrl-o" => "Open",
            "ctrl-s" => "Save",
            "ctrl-shift-s" => "Save As",
            "ctrl-p" => "Quick open",
            "ctrl-shift-p" => "Commands",
            "ctrl-b" => "Sidebar",
            "ctrl-i" => "Inspect",
            "ctrl-shift-v" => "Visualize",
            "ctrl-enter" => "Run",
            "shift-enter" => "Advance",
            "alt-enter" => "Run insert",
            "ctrl-/" => "Toggle comment",
            "ctrl-f" => "Find",
            "ctrl-h" => "Replace",
            "ctrl-w" => "Close tab",
            "ctrl-," => "Settings",
            "ctrl-space" => "Complete",
            "f12" => "Definition",
            "shift-f1" => "Documentation",
            "ctrl-shift-f" => "Format",
            "escape" => "Command mode",
            "ctrl-z" if !editing => "Undo",
            "ctrl-shift-z" if !editing => "Redo",
            "a" if !editing => "Insert above",
            "b" if !editing => "Insert below",
            "m" if !editing => "Markdown",
            "y" if !editing => "Code",
            "j" if !editing => "Next",
            "k" if !editing => "Previous",
            "shift-j" if !editing => "Select next",
            "shift-k" if !editing => "Select previous",
            "enter" if !editing => "Edit",
            "z" if !editing => "Undo",
            "d" if !editing => {
                if self
                    .last_d
                    .take()
                    .is_some_and(|t| t.elapsed() < Duration::from_millis(650))
                {
                    "Delete"
                } else {
                    self.last_d = Some(Instant::now());
                    return;
                }
            }
            _ => "",
        };
        let cmd = self
            .settings
            .shortcuts
            .get(&key)
            .cloned()
            .unwrap_or_else(|| action.to_string());
        if !cmd.is_empty() {
            cx.stop_propagation();
            w.prevent_default();
            self.action(&cmd, w, cx)
        }
    }
    pub fn editor(
        &mut self,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<Entity<EditorState>> {
        let i = self.tab().current;
        self.ensure_editor(i, w, cx)
    }
    pub fn ensure_editor(
        &mut self,
        i: usize,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<Entity<EditorState>> {
        let t = self.tab();
        let c = t.book.cells.get(i)?;
        let key = c.key.clone();
        let id = t.id;
        if let Some(e) = t.editors.get(&key) {
            return Some(e.clone());
        }
        let code = c.kind() == "code";
        let text = c.source();
        let e = cx.new(|cx| {
            EditorState::new(w, cx)
                .language(if code { "python" } else { "plain" })
                .line_number(code)
                .folding(code)
                .soft_wrap(self.settings.wrap || !code)
                .default_value(text)
        });
        // Never evict an editor which has held a user's cursor, selection or undo history.
        let t = self.current();
        t.cold_editors.push_back(key.clone());
        while t.cold_editors.len() > 48 {
            if let Some(old) = t.cold_editors.pop_front()
                && old != key
                && !t.touched.contains(&old)
            {
                t.editors.remove(&old);
            }
        }
        t.editors.insert(key.clone(), e.clone());
        cx.subscribe(&e, move |s, editor, event: &InputEvent, cx| {
            let Some(index) = s.tabs.iter().position(|t| t.id == id) else {
                return;
            };
            let t = &mut s.tabs[index];
            let Some(i) = t.book.cells.iter().position(|c| c.key == key) else {
                return;
            };
            if matches!(event, InputEvent::Focus | InputEvent::Change) {
                t.touched.insert(key.clone());
            }
            match event {
                InputEvent::Focus => {
                    t.current = i;
                    t.anchor = None;
                    t.editing = true
                }
                InputEvent::Change => {
                    let text = editor.read(cx).value();
                    if t.book.cells[i].source() == text.as_ref() {
                        return;
                    }
                    t.book.cells[i].set(&text);
                    t.stale.extend(
                        t.book.cells[i..]
                            .iter()
                            .filter(|c| c.data["execution_count"].is_number())
                            .map(|c| c.key.clone()),
                    );
                    if let Some(j) = t.visible.iter().position(|x| *x == i) {
                        t.list.remeasure_items(j..j + 1)
                    }
                    s.dirty(index, cx);
                }
                _ => return,
            }
            cx.notify()
        })
        .detach();
        Some(e)
    }
    pub fn run_indices(&mut self, indices: Vec<usize>, mode: &str, cx: &mut Context<Self>) {
        let lens = &self.tab().lens;
        let watch = if self.right
            && lens.page == 0
            && lens.object["name"].is_string()
            && lens.object["name"]
                .as_str()
                .is_some_and(|n| n.chars().all(|c| c.is_alphanumeric() || c == '_'))
        {
            Some(json!({"name":lens.object["name"],"grad":lens.grad}))
        } else {
            None
        };
        let mut tasks = vec![];
        for i in indices {
            if let Some(c) = self.tab().book.cells.get(i)
                && c.kind() == "code"
            {
                tasks.push(json!({"cmd":"run","mode":mode,"code":c.source(),"key":c.key,"refresh":self.side==3,"watch":watch,"limit":self.settings.trace_ops,"budget":self.settings.trace_mb}))
            }
        }
        if tasks.is_empty() {
            return;
        }
        if self.tab().queue.len() + tasks.len() > 8192 {
            self.message = "Queue limit reached (8192 cells)".into();
            return;
        }
        if mode != "normal" {
            self.message = format!(
                "Capture limit • {} operations per cell",
                self.settings.trace_ops.clamp(1, 4096)
            )
        }
        self.current().queue.extend(tasks);
        self.pump(self.active, cx);
    }
    pub fn pump(&mut self, i: usize, cx: &mut Context<Self>) {
        let active = self.active;
        self.active = i;
        let t = self.current();
        if t.inflight.is_none() {
            while let Some(task) = t.queue.pop_front() {
                let key = lines(&task["key"]);
                if !t
                    .book
                    .cells
                    .iter()
                    .any(|c| c.key == key && c.kind() == "code")
                {
                    continue;
                }
                t.inflight = Some((key, lines(&task["code"])));
                if t.tx.is_none() {
                    t.state = "Starting".into()
                }
                self.send(task, cx);
                break;
            }
        }
        self.active = active;
    }
    pub fn action(&mut self, cmd: &str, w: &mut Window, cx: &mut Context<Self>) {
        let t = self.tab();
        let i = t.current;
        let n = t.book.cells.len();
        let range = t.selection();
        let key = t
            .book
            .cells
            .get(i)
            .map(|c| c.key.clone())
            .unwrap_or_default();
        self.message.clear();
        if cmd == "Merge"
            && self
                .tab()
                .book
                .cells
                .get(i + 1)
                .is_some_and(|c| c.data.get("attachments").is_some() || !c.outputs().is_empty())
        {
            self.message =
                "Keep attachments and outputs by copying the next cell’s source instead.".into();
            return;
        }
        if cmd == "Code"
            && self.tab().book.cells[range.clone()]
                .iter()
                .any(|c| c.data.get("attachments").is_some())
        {
            self.message="This cell contains attachments. Copy its text into a new code cell to keep the attachments.".into();
            return;
        }
        match cmd {
            "Terminal"
            | "New terminal"
            | "Split terminal"
            | "Maximize terminal"
            | "Kill terminal"
            | "Find in terminal"
            | "Clear terminal"
            | "Copy terminal"
            | "Terminal actions"
            | "Select all terminal text"
            | "Paste terminal" => self.terminal_action(cmd, w, cx),
            "New" => {
                self.focus.focus(w, cx);
                self.add(Book::default(), None, None)
            }
            "Open" | "Quick open" | "Recent" | "Recover" => {
                let files = match cmd {
                    "Recent" => self.session.recent.clone(),
                    "Recover" => scan(&home())
                        .into_iter()
                        .filter(|p| {
                            p.file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .starts_with("recovery-")
                        })
                        .collect(),
                    _ => self.files.clone(),
                };
                self.prompt(
                    cmd,
                    files.iter().map(|p| p.display().to_string()).collect(),
                    "",
                    w,
                    cx,
                )
            }
            "Commands" => self.prompt(
                cmd,
                COMMANDS.iter().map(|s| s.to_string()).collect(),
                "",
                w,
                cx,
            ),
            "Save" if self.tab().path.is_some() => {
                self.write(self.active, self.tab().path.clone(), false, false, cx)
            }
            "Save" | "Save As" | "Export Python" | "Export stripped copy" => self.prompt(
                if cmd == "Save" { "Save As" } else { cmd },
                vec![],
                if cmd == "Export Python" {
                    "notebook.py"
                } else {
                    "Untitled.ipynb"
                },
                w,
                cx,
            ),
            "Settings" => self.prompt(
                cmd,
                [
                    "Color theme",
                    "Syntax colors",
                    "Font family",
                    "Font size",
                    "Cell corners",
                    "Terminal shell",
                ]
                .into_iter()
                .map(String::from)
                .collect(),
                "",
                w,
                cx,
            ),
            "Syntax colors" => self.prompt(
                cmd,
                theme::tokens(theme::palette())
                    .iter()
                    .map(|(name, _)| name.to_string())
                    .collect(),
                "",
                w,
                cx,
            ),
            "Color theme" => self.prompt(
                cmd,
                theme::THEMES.iter().map(|s| s.to_string()).collect(),
                "",
                w,
                cx,
            ),
            "Font family" => {
                let mut names = cx.text_system().all_font_names();
                names.sort();
                names.retain(|s| s != theme::FONT);
                names.insert(0, theme::FONT.to_owned());
                self.prompt(cmd, names, "", w, cx)
            }
            "Font size" => self.prompt(cmd, vec![], &self.settings.font_size.to_string(), w, cx),
            "Cell corners" => {
                self.prompt(cmd, vec![], &self.settings.cell_radius.to_string(), w, cx)
            }
            "Terminal shell" => {
                let mut shells: Vec<String> = fs::read_to_string("/etc/shells")
                    .unwrap_or_default()
                    .lines()
                    .filter(|s| s.starts_with('/') && Path::new(s).is_file())
                    .map(str::to_owned)
                    .collect();
                shells.insert(0, "Use login shell".into());
                self.prompt(cmd, shells, "", w, cx)
            }
            "Close tab" if self.tab().dirty => self.prompt(
                "Close tab",
                vec!["Save".into(), "Discard tab".into()],
                "",
                w,
                cx,
            ),
            "Close tab" | "Discard tab" => {
                if !self.tab().saving {
                    let t = self.tabs.remove(self.active);
                    if cmd == "Discard tab" {
                        let _ = fs::remove_file(recovery(t.id));
                    }
                    if self.tabs.is_empty() {
                        self.add(Book::default(), None, None)
                    }
                    self.active = self.active.min(self.tabs.len() - 1)
                }
            }
            "Discard unsaved changes and exit" | "End terminal sessions and exit" => {
                self.dock = Default::default();
                self.persist();
                cx.quit()
            }
            "Python environment" => {
                let opts = self.envs.clone();
                self.prompt(cmd, opts, "", w, cx);
                let dir = self.dir.clone();
                cx.spawn(async move |weak, cx| {
                    let envs = cx
                        .background_executor()
                        .spawn(async move {
                            let output = std::process::Command::new(kernel::bridge_python())
                                .current_dir(dir)
                                .args(["-I", "-c", include_str!("../python/bridge.py"), "--list"])
                                .output()
                                .ok()?;
                            serde_json::from_slice::<Vec<String>>(&output.stdout).ok()
                        })
                        .await;
                    let _ = weak.update(cx, |s, cx| {
                        if let Some(list) = envs {
                            s.envs = list.clone();
                            if let Some(d) = &mut s.dialog
                                && d.kind == "Python environment"
                            {
                                d.options = list;
                                cx.notify()
                            }
                        }
                    });
                })
                .detach()
            }
            "Sort variables" => {
                let l = &mut self.current().lens;
                l.sort = (l.sort + 1) % 4;
                self.message =
                    ["Execution order", "Name", "Type", "Memory, largest first"][l.sort].into();
            }
            "Files" | "Outline" | "History" | "Variables" => {
                self.side = match cmd {
                    "Files" => 1,
                    "Outline" => 2,
                    "Variables" => 3,
                    _ => 4,
                };
                if cmd == "Variables" && self.tab().tx.is_some() {
                    self.send(json!({"cmd":"variables"}), cx)
                }
            }
            "Sidebar" => self.side = if self.side == 0 { 1 } else { 0 },
            "Minimap" => self.mini = !self.mini,
            "Lens" => self.right = !self.right,
            "Zen" => self.zen = !self.zen,
            "Find" | "Replace" | "Evaluate expression" | "Search variables" | "Search graph" => {
                self.prompt(cmd, vec![], "", w, cx)
            }
            "Inspect" => {
                let name = self
                    .tab()
                    .editors
                    .get(&key)
                    .map(|e| e.read(cx).selected_text().to_string())
                    .unwrap_or_default();
                if name.is_empty() {
                    self.prompt(cmd, vec![], "", w, cx)
                } else {
                    self.current().lens.grad = false;
                    self.send(json!({"cmd":"inspect","name":name}), cx)
                }
            }
            "Interrupt" => {
                self.current().queue.clear();
                if self.tab().tx.is_some() {
                    self.send(json!({"cmd":"interrupt"}), cx)
                }
            }
            "Restart" | "Restart and run all" => {
                let t = self.current();
                t.generation += 1;
                t.tx = None;
                t.event(json!({"event":"reset"}));
                if cmd == "Restart and run all" {
                    self.run_indices((0..n).collect(), "normal", cx)
                } else {
                    self.send(json!({"cmd":"variables"}), cx)
                }
            }
            "Run" | "Run selected" | "Run all" | "Run above" | "Run below" | "Advance"
            | "Run insert" | "Visualize" | "Inspect run" => {
                let indices = match cmd {
                    "Run all" => 0..n,
                    "Run above" => 0..i,
                    "Run below" => i..n,
                    _ => range,
                };
                let mode = match cmd {
                    "Visualize" => "visualize",
                    "Inspect run" => "inspect",
                    _ => "normal",
                };
                self.run_indices(indices.collect(), mode, cx);
                if matches!(cmd, "Advance" | "Run insert")
                    || self
                        .tab()
                        .book
                        .cells
                        .get(i)
                        .is_some_and(|c| c.kind() == "markdown")
                {
                    self.action("Command mode", w, cx);
                    if cmd == "Run insert" || cmd == "Advance" && i + 1 == n {
                        self.action("Insert below", w, cx)
                    } else if cmd == "Advance" {
                        self.action("Next", w, cx)
                    }
                }
            }
            "Command mode" => {
                self.current().editing = false;
                self.focus.focus(w, cx);
                self.current().list.remeasure()
            }
            "Edit" => {
                self.current().editing = true;
                self.current().folds.input.remove(&key);
                if let Some(e) = self.editor(w, cx) {
                    e.update(cx, |e, cx| e.focus(w, cx))
                }
                self.current().list.remeasure()
            }
            "Next" | "Previous" | "Select next" | "Select previous" => {
                let t = self.current();
                t.anchor = if cmd.starts_with("Select") {
                    Some(t.anchor.unwrap_or(i))
                } else {
                    None
                };
                let pos = t.visible.iter().position(|x| *x == i).unwrap_or(0);
                let next = if cmd.ends_with("ext") {
                    pos + 1
                } else {
                    pos.saturating_sub(1)
                };
                if let Some(idx) = t.visible.get(next) {
                    t.jump(*idx)
                }
            }
            "Fold input" | "Fold output" | "Fold section" => {
                let t = self.current();
                let set = match cmd {
                    "Fold input" => &mut t.folds.input,
                    "Fold output" => &mut t.folds.output,
                    _ => &mut t.folds.section,
                };
                if !set.remove(&key) {
                    set.insert(key);
                }
                t.refresh()
            }
            "Copy cells" => self.clipboard = self.tab().book.cells[range].to_vec(),
            "Undo" | "Redo" => {
                self.current().replay(cmd == "Redo");
                self.dirty(self.active, cx)
            }
            "Statistics" => {
                self.message = format!(
                    "{n} cells   •   {} code   •   {} lines",
                    self.tab()
                        .book
                        .cells
                        .iter()
                        .filter(|c| c.kind() == "code")
                        .count(),
                    self.tab()
                        .book
                        .cells
                        .iter()
                        .map(|c| c.source().lines().count())
                        .sum::<usize>()
                )
            }
            "Format" | "Diagnostics" | "Complete" | "Documentation" | "Definition"
            | "Run dependents" => self.language(cmd, cx),
            "Export visualization" | "Export PNG" | "Export graph" => self.export_view(cmd, cx),
            "Add Markdown" | "Insert above" | "Insert below" | "Duplicate" | "Delete"
            | "Move up" | "Move down" | "Paste cells" | "Split" | "Merge" | "Code" | "Markdown"
            | "Raw" | "Clear outputs" | "Clear all outputs" | "Toggle comment" => {
                if n == 0 && !cmd.starts_with("Insert") && cmd != "Add Markdown" {
                    return;
                }
                let clip = self.clipboard.clone();
                let t = self.current();
                t.checkpoint();
                let cells = &mut t.book.cells;
                let mut dest = i;
                match cmd {
                    "Add Markdown" | "Insert above" | "Insert below" => {
                        dest = if cmd == "Insert above" {
                            i
                        } else {
                            (i + 1).min(n)
                        };
                        cells.insert(
                            dest,
                            Cell::new(
                                if cmd == "Add Markdown" {
                                    "markdown"
                                } else {
                                    "code"
                                },
                                "",
                            ),
                        )
                    }
                    "Duplicate" => {
                        dest = range.end;
                        let copies = cells[range].iter().map(Cell::copy).collect::<Vec<_>>();
                        cells.splice(dest..dest, copies);
                    }
                    "Paste cells" => {
                        cells.splice(i + 1..i + 1, clip.iter().map(Cell::copy));
                        dest = i + 1
                    }
                    "Delete" => {
                        dest = range.start;
                        cells.drain(range);
                        if cells.is_empty() {
                            cells.push(Cell::new("code", ""))
                        }
                    }
                    "Move up" if range.start > 0 => {
                        cells[range.start - 1..range.end].rotate_left(1);
                        dest -= 1
                    }
                    "Move down" if range.end < n => {
                        cells[range.start..=range.end].rotate_right(1);
                        dest += 1
                    }
                    "Split" => {
                        let mut s = cells[i].source();
                        let cursor = t
                            .editors
                            .get(&key)
                            .map(|e| e.read(cx).cursor())
                            .unwrap_or(s.len());
                        let tail = s.split_off(s.floor_char_boundary(cursor.min(s.len())));
                        cells[i].set(&s);
                        let c = Cell::new(cells[i].kind(), &tail);
                        cells.insert(i + 1, c);
                        t.editors.remove(&key);
                    }
                    "Merge" if i + 1 < n => {
                        let next = cells.remove(i + 1);
                        let s = format!("{}\n{}", cells[i].source(), next.source());
                        cells[i].set(&s);
                        t.editors.remove(&key);
                    }
                    "Code" | "Markdown" | "Raw" => {
                        for c in &mut cells[range] {
                            c.convert(&cmd.to_lowercase());
                            t.editors.remove(&c.key);
                        }
                    }
                    "Clear outputs" => {
                        for c in &mut cells[range] {
                            c.clear()
                        }
                    }
                    "Clear all outputs" => {
                        for c in cells {
                            c.clear()
                        }
                    }
                    "Toggle comment" => {
                        let s = cells[i].source();
                        let uncomment = s.lines().all(|l| l.starts_with("# "));
                        cells[i].set(
                            &s.split('\n')
                                .map(|l| {
                                    if uncomment {
                                        l.trim_start_matches("# ").to_owned()
                                    } else {
                                        format!("# {l}")
                                    }
                                })
                                .collect::<Vec<_>>()
                                .join("\n"),
                        );
                        t.editors.remove(&key);
                    }
                    _ => {}
                }
                t.refresh();
                t.jump(dest);
                self.focus.focus(w, cx);
                self.dirty(self.active, cx);
                if cmd == "Add Markdown" {
                    self.action("Edit", w, cx)
                }
            }
            _ => {}
        }
        cx.notify()
    }
}
