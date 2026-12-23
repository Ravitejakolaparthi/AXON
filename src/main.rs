mod commands;
mod kernel;
mod language;
mod math;
mod panel;
mod rich;
#[cfg(feature = "ui-smoke")]
mod smoke;
mod state;
mod terminal;
mod theme;
mod ui;
use axon_notebook::{Book, Cell, atomic, lines};
use gpui_kit::{
    component::input::{Editor, EditorState, Input, InputEvent, InputState},
    prelude::FluentBuilder,
    *,
};
use serde_json::{Value as V, json};
use state::*;
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant},
};

struct Prompt {
    kind: String,
    field: Entity<InputState>,
    index: usize,
    options: Vec<String>,
    scroll: ScrollHandle,
}
struct Axon {
    math: math::Math,
    tabs: Vec<Tab>,
    active: usize,
    next_id: usize,
    dir: PathBuf,
    files: Vec<PathBuf>,
    session: Session,
    settings: Settings,
    dock: terminal::Dock,
    terminal_focus: FocusHandle,
    pending_paste: Option<(usize, String)>,
    focus: FocusHandle,
    dialog: Option<Prompt>,
    message: String,
    side: usize,
    right: bool,
    mini: bool,
    zen: bool,
    clipboard: Vec<Cell>,
    last_d: Option<Instant>,
    drag: Option<(usize, f32, f32)>,
    find: String,
    envs: Vec<String>,
    rss: String,
    suggestions: Vec<String>,
    issues: Vec<V>,
}
fn scan(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<_> = fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            !p.file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .starts_with('.')
                && (p.is_dir() || p.extension().is_some_and(|e| e == "ipynb"))
        })
        .collect();
    files.sort();
    files
}
fn default_python(s: &Settings) -> String {
    if !s.python.is_empty() {
        return s.python.clone();
    }
    std::env::var_os("VIRTUAL_ENV")
        .map(|p| PathBuf::from(p).join("bin/python"))
        .unwrap_or_else(kernel::bridge_python)
        .display()
        .to_string()
}
fn recovery(id: usize) -> PathBuf {
    home().join(format!("recovery-{}-{id}.ipynb", std::process::id()))
}
impl Axon {
    fn tab(&self) -> &Tab {
        &self.tabs[self.active]
    }
    fn current(&mut self) -> &mut Tab {
        &mut self.tabs[self.active]
    }
    fn new(
        dir: PathBuf,
        paths: Vec<PathBuf>,
        settings: Settings,
        session: Session,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus = cx.focus_handle();
        focus.focus(w, cx);
        let mut this = Self {
            math: Default::default(),
            tabs: vec![],
            active: 0,
            next_id: 1,
            files: scan(&dir),
            dir,
            session,
            settings,
            dock: Default::default(),
            terminal_focus: cx.focus_handle(),
            pending_paste: None,
            focus,
            dialog: None,
            message: String::new(),
            side: 1,
            right: false,
            mini: true,
            zen: false,
            clipboard: vec![],
            last_d: None,
            drag: None,
            find: String::new(),
            envs: vec![],
            rss: String::new(),
            suggestions: vec![],
            issues: vec![],
        };
        for path in paths {
            match read_book(&path) {
                Ok((b, bytes)) => this.add(b, Some(path), Some(bytes)),
                Err(e) => this.message = format!("{} • {e}", path.display()),
            }
        }
        if this.tabs.is_empty() {
            this.add(Book::default(), None, None)
        }
        let weak = cx.weak_entity();
        w.on_window_should_close(cx, move |w, cx| {
            weak.update(cx, |s, cx| {
                if let Some(i) = s.tabs.iter().position(|t| t.dirty || t.saving) {
                    s.active = i;
                    s.prompt(
                        "Close window",
                        vec!["Save", "Discard unsaved changes and exit"]
                            .into_iter()
                            .map(String::from)
                            .collect(),
                        "",
                        w,
                        cx,
                    );
                    false
                } else if s.dock.has_shells() {
                    s.prompt(
                        "Close window",
                        vec!["Cancel".into(), "End terminal sessions and exit".into()],
                        "",
                        w,
                        cx,
                    );
                    false
                } else {
                    s.persist();
                    true
                }
            })
            .unwrap_or(true)
        });
        cx.spawn(async move |weak, cx| {
            loop {
                cx.background_executor().timer(Duration::from_secs(3)).await;
                let Ok((pid, paths)) = weak.update(cx, |s, _| {
                    (
                        s.tab().pid,
                        s.tabs
                            .iter()
                            .filter_map(|t| {
                                Some((t.id, t.path.clone()?, t.original.clone()?, t.last_check))
                            })
                            .collect::<Vec<_>>(),
                    )
                }) else {
                    break;
                };
                let (rss, conflicts) = cx
                    .background_executor()
                    .spawn(async move {
                        let rss = fs::read_to_string(format!("/proc/{pid}/status"))
                            .ok()
                            .and_then(|s| {
                                s.lines()
                                    .find(|l| l.starts_with("VmRSS:"))?
                                    .split_whitespace()
                                    .nth(1)?
                                    .parse::<u64>()
                                    .ok()
                            })
                            .map(|n| format!("{} MB", n / 1024))
                            .unwrap_or_default();
                        let conflicts = paths
                            .into_iter()
                            .filter(|(_, p, b, stamp)| {
                                fs::metadata(p).ok().and_then(|m| m.modified().ok()) != *stamp
                                    && fs::read(p).ok().is_none_or(|v| v != **b)
                            })
                            .map(|(id, _, _, _)| id)
                            .collect::<Vec<_>>();
                        (rss, conflicts)
                    })
                    .await;
                let _ = weak.update(cx, |s, cx| {
                    if conflicts.contains(&s.tab().id) && !s.tab().saving {
                        s.message = "External changes detected • Reopen or Save As".into();
                        cx.notify()
                    }
                    if s.rss != rss {
                        s.rss = rss;
                        cx.notify()
                    }
                });
            }
        })
        .detach();
        this
    }
    fn add(&mut self, b: Book, path: Option<PathBuf>, bytes: Option<Vec<u8>>) {
        let folds = path
            .as_ref()
            .and_then(|p| self.session.folds.get(p))
            .cloned()
            .unwrap_or_default();
        if let Some(p) = &path {
            self.session.recent.retain(|x| x != p);
            self.session.recent.insert(0, p.clone());
            self.session.recent.truncate(25);
        }
        self.tabs.push(Tab::new(
            self.next_id,
            b,
            path,
            bytes,
            default_python(&self.settings),
            folds,
        ));
        self.next_id += 1;
        self.active = self.tabs.len() - 1
    }
    fn persist(&mut self) {
        self.session.open = self.tabs.iter().filter_map(|t| t.path.clone()).collect();
        for t in &self.tabs {
            if let Some(p) = &t.path {
                self.session.folds.insert(p.clone(), t.folds.clone());
            }
        }
        if let Ok(bytes) = serde_json::to_vec(&self.session) {
            let _ = atomic(&home().join("session.json"), &bytes, None);
        }
    }
    fn open(&mut self, p: PathBuf, cx: &mut Context<Self>) {
        if let Some(i) = self.tabs.iter().position(|t| t.path.as_ref() == Some(&p)) {
            self.active = i;
            return;
        }
        if p.is_dir() {
            self.dir = p;
            self.files = scan(&self.dir);
            return;
        }
        cx.spawn(async move |weak, cx| {
            let r = cx
                .background_executor()
                .spawn(async move { (read_book(&p), p) })
                .await;
            let _ = weak.update(cx, |s, cx| {
                match r {
                    (Ok((b, bytes)), path) => {
                        s.add(b, Some(path), Some(bytes));
                        s.message.clear()
                    }
                    (Err(e), _) => s.message = e.to_string(),
                }
                cx.notify()
            });
        })
        .detach()
    }
    fn dirty(&mut self, index: usize, cx: &mut Context<Self>) {
        let t = &mut self.tabs[index];
        t.rev += 1;
        t.dirty = true;
        let (id, rev) = (t.id, t.rev);
        let delay = self.settings.autosave_ms;
        cx.spawn(async move |weak, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(if delay == 0 {
                    1500
                } else {
                    delay.max(200)
                }))
                .await;
            let _ = weak.update(cx, |s, cx| {
                if let Some(i) = s
                    .tabs
                    .iter()
                    .position(|t| t.id == id && t.rev == rev && t.dirty && !t.saving)
                {
                    let target = if delay > 0 {
                        s.tabs[i].path.clone()
                    } else {
                        None
                    };
                    s.write(i, target, false, false, cx);
                }
            });
        })
        .detach()
    }
    fn write(
        &mut self,
        i: usize,
        target: Option<PathBuf>,
        export: bool,
        strip: bool,
        cx: &mut Context<Self>,
    ) {
        let t = &mut self.tabs[i];
        if t.saving {
            return;
        }
        let path = target.clone().unwrap_or_else(|| recovery(t.id));
        let (id, rev, book) = (t.id, t.rev, t.book.clone());
        let expected = if t.path.as_ref() == Some(&path) {
            t.original.clone()
        } else {
            None
        };
        if expected.is_some() && !t.dirty && !export && !strip {
            self.message = "Already saved".into();
            return;
        }
        if target.is_some() && (expected.is_none() || export || strip) && path.exists() {
            self.message = "File already exists • Choose another name".into();
            return;
        }
        t.saving = true;
        let named = target.is_some();
        cx.spawn(async move |weak, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let bytes = if export {
                        book.script().into_bytes()
                    } else {
                        book.encode(strip)?
                    };
                    if named && !export && !strip {
                        atomic(&recovery(id), &bytes, None)?;
                    }
                    if named && expected.is_none() {
                        axon_notebook::create_new(&path, &bytes)?;
                    } else {
                        atomic(&path, &bytes, expected.as_ref().map(|v| v.as_slice()))?;
                    }
                    if named && !export && !strip {
                        let _ = fs::remove_file(recovery(id));
                    }
                    Ok::<_, anyhow::Error>(bytes)
                })
                .await;
            let _ = weak.update(cx, |s, cx| {
                if let Some(i) = s.tabs.iter().position(|t| t.id == id) {
                    let t = &mut s.tabs[i];
                    t.saving = false;
                    match result {
                        Ok(bytes) => {
                            if let Some(p) = target {
                                s.message = format!("Saved {}", p.display());
                                if !export && !strip {
                                    t.last_check =
                                        fs::metadata(&p).ok().and_then(|m| m.modified().ok());
                                    t.path = Some(p);
                                    t.original = Some(Arc::new(bytes));
                                    t.dirty = t.rev != rev;
                                    s.files = scan(&s.dir);
                                }
                            }
                        }
                        Err(e) => s.message = format!("Save failed • {e}"),
                    }
                    if t.rev != rev {
                        s.dirty(i, cx)
                    }
                    cx.notify();
                }
            });
        })
        .detach();
    }
    fn send(&mut self, mut m: V, cx: &mut Context<Self>) {
        let t = self.current();
        if t.tx.is_none() {
            let dir = t
                .path
                .as_deref()
                .and_then(Path::parent)
                .map(Path::to_path_buf);
            let id = t.id;
            let generation = t.generation;
            let (tx, inbox) = kernel::launch(dir.unwrap_or_else(|| self.dir.clone()));
            self.current().tx = Some(tx);
            cx.spawn(async move |weak, cx| {
                while let Ok(msg) = inbox.recv().await {
                    if !weak
                        .update(cx, |s, cx| {
                            let Some(i) = s
                                .tabs
                                .iter()
                                .position(|t| t.id == id && t.generation == generation)
                            else {
                                return false;
                            };
                            if let Some(e) = msg["message"].as_str() {
                                s.message = e.into()
                            }
                            if msg["event"] == "lens"
                                && (msg["data"]["trace"].is_array()
                                    || msg["data"]["object"].is_object())
                                && i == s.active
                            {
                                s.right = true
                            }
                            let done = msg["event"] == "done";
                            if matches!(
                                msg["event"].as_str(),
                                Some("warning" | "cancelled" | "crash")
                            ) {
                                s.tabs[i].queue.clear();
                                s.tabs[i].inflight = None;
                            }
                            if s.tabs[i].event(msg) {
                                s.dirty(i, cx)
                            }
                            if done {
                                s.tabs[i].inflight = None;
                                s.pump(i, cx)
                            }
                            cx.notify();
                            true
                        })
                        .unwrap_or(false)
                    {
                        break;
                    }
                }
                let _ = weak.update(cx, |s, cx| {
                    if let Some(t) = s
                        .tabs
                        .iter_mut()
                        .find(|t| t.id == id && t.generation == generation)
                    {
                        t.tx = None;
                        t.state = "Offline".into();
                        cx.notify()
                    }
                });
            })
            .detach();
        }
        let t = self.tab();
        m["v"] = json!(1);
        m["python"] = json!(t.python);
        if m.get("key").is_none() {
            m["key"] = json!(
                t.book
                    .cells
                    .get(t.current)
                    .map(|c| c.key.as_str())
                    .unwrap_or("")
            )
        }
        if let Err(e) = t.tx.as_ref().unwrap().try_send(m) {
            self.current().inflight = None;
            self.current().queue.clear();
            self.message = format!("Kernel queue • {e}")
        }
    }
}
fn read_book(path: &Path) -> anyhow::Result<(Book, Vec<u8>)> {
    let bytes = fs::read(path)?;
    Ok((Book::parse(&bytes)?, bytes))
}
fn scroll_test(view: Entity<Axon>, w: &mut Window, frame: usize, start: Instant) {
    w.on_next_frame(move |w, cx| {
        if frame == 120 {
            eprintln!(
                "120 scroll callbacks in {:.3}s, end item {}, resident editors {}",
                start.elapsed().as_secs_f32(),
                view.read(cx).tab().list.logical_scroll_top().item_ix,
                view.read(cx).tab().editors.len()
            );
            cx.quit();
            return;
        }
        view.update(cx, |s, cx| {
            s.tab().list.scroll_by(px(60.));
            cx.notify()
        });
        scroll_test(
            view,
            w,
            frame + 1,
            if frame == 0 { Instant::now() } else { start },
        );
    });
}
fn main() {
    let now = Instant::now();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::ERROR)
        .init();
    let arg = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .map(|p| std::path::absolute(&p).unwrap_or(p));
    let dir = arg
        .as_ref()
        .map(|p| {
            if p.is_dir() {
                p.clone()
            } else {
                p.parent().unwrap_or(p).into()
            }
        })
        .unwrap_or_else(|| std::env::current_dir().unwrap());
    let mut settings = Settings::load();
    let session = Session::load();
    let paths = match arg {
        Some(p) if !p.is_dir() => vec![p],
        Some(_) => vec![],
        None => session.open.clone(),
    };
    application()
        .with_assets(gpui_kit::assets::AllAssets)
        .run(move |cx| {
            gpui_kit::init(cx);
            component::Theme::change(component::ThemeMode::Dark, None, cx);
            theme::install(cx);
            if settings.font_family != theme::FONT
                && !cx
                    .text_system()
                    .all_font_names()
                    .contains(&settings.font_family)
            {
                settings.font_family = theme::FONT.into();
            }
            theme::apply(&settings, cx);
            let bounds = Bounds::centered(None, size(px(1280.), px(800.)), cx);
            let opts = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("AXON".into()),
                    ..Default::default()
                }),
                ..Default::default()
            };
            cx.on_window_closed(|cx, _| {
                if cx.windows().is_empty() {
                    cx.quit()
                }
            })
            .detach();
            gpui_kit::open_window(opts, cx, move |w, cx| {
                if let Ok(seconds) = std::env::var("AXON_SMOKE_SECONDS") {
                    w.on_next_frame(move |_, _| {
                        eprintln!("First frame callback {:?}", now.elapsed())
                    });
                    let secs = seconds.parse().unwrap_or(4);
                    cx.spawn(async move |cx| {
                        cx.background_executor()
                            .timer(Duration::from_secs(secs))
                            .await;
                        cx.update(|cx| cx.quit());
                    })
                    .detach()
                }
                cx.activate(true);
                let view = cx.new(|cx| Axon::new(dir, paths, settings, session, w, cx));
                if std::env::var_os("AXON_PROFILE_SCROLL").is_some() {
                    scroll_test(view.clone(), w, 0, Instant::now())
                }
                #[cfg(feature = "ui-smoke")]
                if std::env::var_os("AXON_RUN_TEST").is_some() {
                    smoke::start(view.clone(), w, cx);
                }
                #[cfg(feature = "ui-smoke")]
                if std::env::var_os("AXON_TERMINAL_TEST").is_some() {
                    terminal::smoke(view.clone(), w, cx)
                }
                view
            })
            .detach_and_log_err(cx);
        });
}
