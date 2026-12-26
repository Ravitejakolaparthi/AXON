use super::*;
use crate::ui::*;
use repo::{Change, Commit};

pub(super) const PAGE: usize = 100;

pub(super) struct Line {
    old: Option<usize>,
    new: Option<usize>,
    pub(super) text: String,
}

// Line numbers apply only inside a unified hunk, not to metadata or a
// commit message which happens to begin with a plus or minus.
pub(super) fn lines(data: &str) -> Vec<Line> {
    let mut out = vec![];
    let mut cursor = None;
    for line in data.lines().take(40_000) {
        if line.starts_with("@@ ") {
            let mut fields = line.split_ascii_whitespace().skip(1);
            let mut number = || {
                fields
                    .next()?
                    .get(1..)?
                    .split(',')
                    .next()?
                    .parse::<usize>()
                    .ok()
            };
            cursor = number().zip(number());
        } else if line.starts_with("diff --git ") {
            cursor = None;
        }
        let (mut old, mut new) = (None, None);
        if let Some((a, b)) = &mut cursor {
            if line.starts_with([' ', '-']) {
                old = Some(*a);
                *a = a.saturating_add(1);
            }
            if line.starts_with([' ', '+']) {
                new = Some(*b);
                *b = b.saturating_add(1);
            }
        }
        let mut text: String = line.chars().take(1024).collect();
        if text.len() < line.len() {
            text.push('…');
        }
        out.push(Line { old, new, text });
    }
    if out.len() == 40_000 || out.is_empty() {
        let msg = if out.is_empty() {
            "No text changes to display"
        } else {
            "Preview limited to 40,000 lines"
        };
        out.push(Line {
            old: None,
            new: None,
            text: msg.into(),
        });
    }
    out
}

fn graph(commit: &Commit) -> impl IntoElement {
    let (lane, edges, incoming) = (commit.lane, commit.edges.clone(), commit.incoming);
    let width = edges
        .iter()
        .map(|(a, b)| (*a).max(*b))
        .max()
        .unwrap_or(0)
        .max(lane)
        .min(5);
    canvas(
        |_, _, _| (),
        move |bounds, _, w, _| {
            let p = palette();
            let color = |i: usize| [p.blue, p.purple, p.gold, p.green, p.cyan, p.red][i % 6];
            let at =
                |i: usize, y: f32| bounds.origin + point(px(7. + i.min(5) as f32 * 10.), px(y));
            let mut link = |from: usize, to: usize, y: f32, end: f32| {
                let mut path = PathBuilder::stroke(px(1.5));
                path.move_to(at(from, y));
                path.cubic_bezier_to(
                    at(to, end),
                    at(from, (y + end) / 2.),
                    at(to, (y + end) / 2.),
                );
                if let Ok(path) = path.build() {
                    w.paint_path(path, rgb(color(from.max(to))));
                }
            };
            for (from, to) in edges {
                link(from, to, if from == lane { 21. } else { 0. }, 42.);
            }
            if incoming {
                link(lane, lane, 0., 21.);
            }
            w.paint_quad(quad(
                Bounds::new(at(lane, 17.) - point(px(4.), px(0.)), size(px(8.), px(8.))),
                px(4.),
                rgb(p.side),
                px(2.),
                rgb(color(lane)),
                BorderStyle::default(),
            ));
        },
    )
    .w(px(16. + 10. * width as f32))
    .h(px(42.))
    .flex_none()
}

impl Axon {
    pub fn sidebar_width(&self) -> f32 {
        if self.side == 4 {
            self.settings.left.max(296.)
        } else {
            self.settings.left
        }
    }
    pub fn git_status(&self, cx: &Context<Self>) -> impl IntoElement {
        let title = self
            .git
            .repo
            .as_ref()
            .filter(|_| self.side == 4)
            .map(|r| {
                format!(
                    "{}{}",
                    r.title(),
                    if r.changes.is_empty() { "" } else { " *" }
                )
            })
            .or_else(|| {
                self.git
                    .badge
                    .as_ref()
                    .filter(|(dir, _)| *dir == self.git_folder())
                    .map(|(_, name)| name.clone())
            })
            .unwrap_or_else(|| "Git".into());
        button("Source Control", "git-branch", "", palette().sub, cx)
            .id("git-status")
            .px_1()
            .child(label(title, palette().sub).max_w(px(135.)).truncate())
    }
    fn git_section(&self, title: &'static str, count: usize, cx: &Context<Self>) -> Stateful<Div> {
        let p = palette();
        let closed = self.git.folded.contains(title);
        hit(format!("git-{title}"))
            .px_1()
            .gap_1()
            .h(px(30.))
            .flex_none()
            .child(
                icon(
                    if closed {
                        "chevron-right"
                    } else {
                        "chevron-down"
                    },
                    p.sub,
                )
                .size(px(13.)),
            )
            .child(
                label(title, p.text)
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_size(px(12.)),
            )
            .child(
                label(count.to_string(), p.sub)
                    .rounded_full()
                    .px_1()
                    .bg(rgb(p.raised))
                    .text_size(px(11.)),
            )
            .child(div().flex_1())
            .on_click(cx.listener(move |s, _, _, cx| {
                if !s.git.folded.remove(title) {
                    s.git.folded.insert(title);
                }
                cx.notify();
            }))
    }

    fn git_change(&self, c: &Change, staged: bool, i: usize, cx: &Context<Self>) -> Stateful<Div> {
        let p = palette();
        let code = if staged { c.index } else { c.work };
        let tint = match code {
            'A' | '?' => p.green,
            'U' | 'D' => p.red,
            'R' => p.purple,
            _ => p.gold,
        };
        let name = c
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let mut folder = c
            .path
            .parent()
            .unwrap_or(Path::new(""))
            .display()
            .to_string();
        if let Some(old) = &c.old {
            folder = format!("← {}", old.display());
        }
        let item = Review::File(c.clone(), staged);
        let selected = self.git.preview.as_ref().is_some_and(|v| v.item == item);
        let file = self.git.repo.as_ref().unwrap().root.join(&c.path);
        let change = c.clone();
        let title = c.path.display().to_string();
        let sources = project::files::notebook(&c.path) && !c.conflict;
        row()
            .id(format!("git-file-{staged}-{i}"))
            .h(px(27.))
            .flex_none()
            .gap_0()
            .rounded(px(5.))
            .when(selected, |r| r.bg(rgb(p.selected)))
            .hover(|r| r.bg(rgb(p.raised)))
            .child(
                hit(format!("git-review-{staged}-{i}"))
                    .px_1()
                    .min_w_0()
                    .flex_1()
                    .gap_1()
                    .tooltip(move |w, cx| {
                        component::tooltip::Tooltip::new(title.clone()).build(w, cx)
                    })
                    .child(symbols::icon(&self.settings.icon_theme, &c.path, None))
                    .child(label(name, tint).truncate().min_w_0())
                    .child(
                        label(folder, p.comment)
                            .text_size(px(10.))
                            .min_w_0()
                            .flex_1()
                            .truncate(),
                    )
                    .on_click(
                        cx.listener(move |s, _, w, cx| s.review(item.clone(), sources, w, cx)),
                    ),
            )
            .when(code != 'D', |r| {
                r.child(
                    hit(format!("git-open-{staged}-{i}"))
                        .px_1()
                        .child(icon("file-text", p.sub).size(px(13.)))
                        .tooltip(|w, cx| {
                            component::tooltip::Tooltip::new("Open working file").build(w, cx)
                        })
                        .on_click(cx.listener(move |s, _, _, cx| {
                            s.git.close();
                            s.open(file.clone(), cx);
                        })),
                )
            })
            .child(
                hit(format!("git-stage-{staged}-{i}"))
                    .px_1()
                    .child(icon(if staged { "minus" } else { "plus" }, p.text))
                    .tooltip(move |w, cx| {
                        component::tooltip::Tooltip::new(if staged { "Unstage" } else { "Stage" })
                            .build(w, cx)
                    })
                    .on_click(cx.listener(move |s, _, w, cx| {
                        s.change_git(
                            if staged {
                                Action::Unstage(Some(change.clone()))
                            } else {
                                Action::Stage(Some(change.clone()))
                            },
                            w,
                            cx,
                        )
                    })),
            )
            .child(
                label(code.to_string(), tint)
                    .w(px(19.))
                    .text_center()
                    .font_weight(FontWeight::SEMIBOLD),
            )
    }

    pub fn git_sidebar(&self, cx: &Context<Self>) -> AnyElement {
        let g = &self.git;
        let p = palette();
        let small = |cmd: &'static str, name: &str| button(cmd, name, "", p.sub, cx).px_1();
        let root = g.repo.as_ref().map(|r| &r.root).unwrap_or(&g.directory);
        let mut panel = island()
            .flex_none()
            .w(px(self.sidebar_width()))
            .h_full()
            .p_2()
            .gap_1()
            .child(
                row()
                    .h(px(26.))
                    .flex_none()
                    .gap_1()
                    .pl_1()
                    .child(
                        label("SOURCE CONTROL", p.sub)
                            .text_size(px(11.))
                            .font_weight(FontWeight::SEMIBOLD)
                            .flex_1(),
                    )
                    .child(small("Git repositories", "folders"))
                    .child(small("Git refresh", "refresh-cw")),
            )
            .child(
                button("Git repositories", "folder-git-2", "", p.sub, cx)
                    .id("repo-path")
                    .px_1()
                    .min_w_0()
                    .child(
                        label(root.display().to_string(), p.sub)
                            .truncate()
                            .flex_1()
                            .text_size(px(11.)),
                    )
                    .child(icon("chevron-down", p.comment).size(px(12.))),
            );
        if !g.notice.is_empty() {
            panel = panel.child(
                row()
                    .px_1()
                    .flex_none()
                    .child(
                        label(
                            g.notice.clone(),
                            if g.notice.contains("failed") {
                                p.red
                            } else {
                                p.gold
                            },
                        )
                        .flex_1()
                        .text_size(px(11.)),
                    )
                    .child(hit("git-dismiss").px_1().child(icon("x", p.sub)).on_click(
                        cx.listener(|s, _, _, cx| {
                            s.git.notice.clear();
                            cx.notify();
                        }),
                    )),
            );
        }
        let Some(r) = &g.repo else {
            return panel
                .child(
                    col()
                        .gap_2()
                        .p_2()
                        .child(label(
                            if !g.error.is_empty() {
                                g.error.clone()
                            } else if !g.checked {
                                "Reading repository…".into()
                            } else {
                                "This folder has no Git repository.".into()
                            },
                            p.sub,
                        ))
                        .when(g.checked && g.error.is_empty(), |c| {
                            c.child(
                                button(
                                    "Git initialize",
                                    "git-branch-plus",
                                    "Initialize repository",
                                    p.accent,
                                    cx,
                                )
                                .bg(rgb(p.raised)),
                            )
                        })
                        .child(button(
                            "Open folder",
                            "folder-open",
                            "Open folder",
                            p.text,
                            cx,
                        )),
                )
                .into_any_element();
        };
        panel = panel
            .child(
                row()
                    .gap_0()
                    .flex_none()
                    .child(
                        button("Git switch branch", "git-branch", "", p.blue, cx)
                            .px_1()
                            .flex_1()
                            .min_w_0()
                            .child(
                                label(r.title().to_owned(), p.text)
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .truncate(),
                            )
                            .child(icon("chevron-down", p.sub).size(px(12.))),
                    )
                    .child(small("Git create branch", "git-branch-plus"))
                    .when(!r.remotes.is_empty(), |b| {
                        b.child(small("Git fetch", "cloud-download"))
                            .when(!r.upstream.is_empty(), |b| {
                                b.child(small("Git pull", "arrow-down"))
                            })
                            .child(small("Git push", "arrow-up"))
                    }),
            )
            .when(!r.upstream.is_empty(), |c| {
                c.child(
                    row()
                        .px_1()
                        .flex_none()
                        .text_size(px(11.))
                        .child(icon("cloud", p.sub).size(px(13.)))
                        .child(label(r.upstream.clone(), p.sub).flex_1().truncate())
                        .child(label(format!("↓ {}   ↑ {}", r.behind, r.ahead), p.blue)),
                )
            })
            .child(Input::new(g.message.as_ref().unwrap()))
            .child(
                button(
                    "Git commit",
                    "check",
                    &format!("Commit staged  ({})", r.staged()),
                    if r.staged() > 0 { p.bg } else { p.sub },
                    cx,
                )
                .justify_center()
                .h(px(28.))
                .bg(rgb(if r.staged() > 0 { p.blue } else { p.raised })),
            );
        let mut list = col()
            .id("git-scroll")
            .min_h_0()
            .flex_1()
            .overflow_y_scroll();
        if r.changes.is_empty() {
            list = list.child(
                row()
                    .flex_none()
                    .px_1()
                    .py_2()
                    .child(icon("circle-check", p.green))
                    .child(label("Working tree clean", p.sub)),
            );
        }
        for (title, staged, count, cmd, name) in [
            (
                "Staged changes",
                true,
                r.staged(),
                "Git unstage all",
                "minus",
            ),
            ("Changes", false, r.unstaged(), "Git stage all", "plus"),
        ] {
            if count == 0 {
                continue;
            }
            list = list.child(
                row()
                    .flex_none()
                    .gap_0()
                    .child(self.git_section(title, count, cx).flex_1())
                    .child(small(cmd, name)),
            );
            if !g.folded.contains(title) {
                let rows = r.changes.iter().filter(|c| {
                    if staged {
                        c.index != '.'
                    } else {
                        c.work != '.'
                    }
                });
                let slot = usize::from(staged);
                let last = (count - 1) / PAGE;
                let page = g.file_page[slot].min(last);
                if last > 0 {
                    let mut controls = row().flex_none().justify_center().gap_2();
                    for (icon_name, next) in [
                        ("chevron-left", page.saturating_sub(1)),
                        ("chevron-right", (page + 1).min(last)),
                    ] {
                        if icon_name == "chevron-right" {
                            controls = controls
                                .child(label(format!("Page {} of {}", page + 1, last + 1), p.sub));
                        }
                        controls = controls.child(
                            hit(format!("git-page-{slot}-{icon_name}"))
                                .child(icon(
                                    icon_name,
                                    if page == next { p.comment } else { p.text },
                                ))
                                .on_click(cx.listener(move |s, _, _, cx| {
                                    s.git.file_page[slot] = next;
                                    cx.notify();
                                })),
                        );
                    }
                    list = list.child(controls);
                }
                for (i, c) in rows.enumerate().skip(page * PAGE).take(PAGE) {
                    list = list.child(self.git_change(c, staged, i, cx));
                }
            }
        }
        list = list.child(
            row()
                .mt_1()
                .border_t_1()
                .border_color(rgb(p.border))
                .flex_none()
                .child(self.git_section("Branches", r.branches.len(), cx).flex_1())
                .child(small("Git switch branch", "search")),
        );
        if !g.folded.contains("Branches") {
            for (i, b) in r.branches.iter().take(5).enumerate() {
                let active = !b.remote && b.name == r.branch;
                let branch = b.clone();
                let reference = b.reference();
                let compare = b.clone();
                list = list.child(
                    row()
                        .flex_none()
                        .h(px(25.))
                        .gap_0()
                        .child(
                            hit(format!("git-branch-{i}"))
                                .px_1()
                                .flex_1()
                                .min_w_0()
                                .gap_2()
                                .child(
                                    icon(
                                        if b.remote { "cloud" } else { "git-branch" },
                                        if active { p.blue } else { p.sub },
                                    )
                                    .size(px(14.)),
                                )
                                .child(
                                    label(b.name.clone(), if active { p.blue } else { p.text })
                                        .flex_1()
                                        .truncate(),
                                )
                                .when(active, |r| r.child(icon("check", p.green).size(px(13.))))
                                .tooltip(move |w, cx| {
                                    component::tooltip::Tooltip::new(if active {
                                        "Current branch"
                                    } else if branch.remote {
                                        "Track and switch"
                                    } else {
                                        "Switch branch"
                                    })
                                    .build(w, cx)
                                })
                                .on_click(cx.listener(move |s, _, w, cx| {
                                    if !active {
                                        s.change_git(Action::Switch(branch.clone()), w, cx);
                                    }
                                })),
                        )
                        .when(!active, |r| {
                            r.child(
                                hit(format!("branch-compare-{i}"))
                                    .px_1()
                                    .child(icon("git-compare", p.sub).size(px(14.)))
                                    .tooltip(|w, cx| {
                                        component::tooltip::Tooltip::new("Compare with HEAD")
                                            .build(w, cx)
                                    })
                                    .on_click(cx.listener(move |s, _, w, cx| {
                                        s.review(Review::Compare(compare.clone()), false, w, cx)
                                    })),
                            )
                        })
                        .child(
                            hit(format!("branch-log-{i}"))
                                .px_1()
                                .child(icon("git-graph", p.sub).size(px(14.)))
                                .tooltip(|w, cx| {
                                    component::tooltip::Tooltip::new("Show branch commits")
                                        .build(w, cx)
                                })
                                .on_click(cx.listener(move |s, _, _, cx| {
                                    s.git.scope = Some(reference.clone());
                                    s.git.loading = false;
                                    s.refresh_git(cx);
                                    cx.notify();
                                })),
                        ),
                );
            }
            if r.branches.len() > 5 {
                list = list.child(
                    button("Git switch branch", "", "View all branches…", p.blue, cx)
                        .id("all-branches"),
                );
            }
        }
        list = list.child(
            row()
                .flex_none()
                .mt_1()
                .border_t_1()
                .border_color(rgb(p.border))
                .gap_0()
                .child(self.git_section("Commits", r.commits.len(), cx).flex_1())
                .child(small("Git find commit", "search"))
                .child(small("Git filter commits", "list-filter")),
        );
        if !g.folded.contains("Commits") {
            if let Some(scope) = &g.scope {
                list = list.child(
                    hit("clear-commit-filter")
                        .flex_none()
                        .child(
                            label(scope.splitn(3, '/').last().unwrap_or("").to_owned(), p.blue)
                                .flex_1()
                                .truncate(),
                        )
                        .child(icon("x", p.sub))
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.git.scope = None;
                            s.git.loading = false;
                            s.refresh_git(cx);
                            cx.notify();
                        })),
                );
            }
            if r.commits.is_empty() {
                list = list.child(label("No commits yet", p.sub).px_2());
            }
            for (i, c) in r.commits.iter().enumerate() {
                let id = c.id.clone();
                let title = format!("{}\n{} · {}\n{}", c.subject, c.author, c.age, c.labels);
                let active = g
                    .preview
                    .as_ref()
                    .is_some_and(|v| matches!(&v.item,Review::Commit(hash) if hash==&id));
                list = list.child(
                    hit(format!("git-commit-{i}"))
                        .flex_none()
                        .h(px(42.))
                        .px_1()
                        .py_0()
                        .gap_1()
                        .when(active, |b| b.bg(rgb(p.selected)))
                        .child(graph(c))
                        .child(
                            col()
                                .flex_1()
                                .gap_0()
                                .child(
                                    row()
                                        .gap_1()
                                        .child(label(c.subject.clone(), p.text).truncate().flex_1())
                                        .when(!c.labels.is_empty(), |r| {
                                            r.child(
                                                label(
                                                    c.labels
                                                        .split(", ")
                                                        .next()
                                                        .unwrap_or("")
                                                        .trim_start_matches("HEAD -> ")
                                                        .to_owned(),
                                                    p.blue,
                                                )
                                                .text_size(px(10.))
                                                .bg(rgb(p.raised))
                                                .px_1()
                                                .rounded_sm()
                                                .truncate()
                                                .max_w(px(88.)),
                                            )
                                        }),
                                )
                                .child(
                                    row()
                                        .text_size(px(10.))
                                        .gap_2()
                                        .child(
                                            label(c.id[..7].to_owned(), p.cyan)
                                                .font_family(self.settings.font_family.clone()),
                                        )
                                        .child(label(c.author.clone(), p.sub).flex_1().truncate())
                                        .child(label(c.age.clone(), p.sub)),
                                ),
                        )
                        .tooltip(move |w, cx| {
                            component::tooltip::Tooltip::new(title.clone()).build(w, cx)
                        })
                        .on_click(cx.listener(move |s, _, w, cx| {
                            s.review(Review::Commit(id.clone()), false, w, cx)
                        })),
                );
            }
            if r.more && g.limit < 600 {
                list = list.child(
                    hit("git-more")
                        .flex_none()
                        .child(label("Load more commits", p.blue))
                        .on_click(cx.listener(|s, _, _, cx| {
                            s.git.limit += 60;
                            s.git.loading = false;
                            s.refresh_git(cx);
                        })),
                );
            }
        }
        panel.child(list).into_any_element()
    }

    pub fn git_diff(&self, cx: &Context<Self>) -> Div {
        let preview = self.git.preview.as_ref().unwrap();
        let p = palette();
        let mut bar = row()
            .flex_none()
            .h(px(42.))
            .px_2()
            .border_b_1()
            .border_color(rgb(p.border));
        match &preview.item {
            Review::Compare(branch) => {
                bar = bar.child(icon("git-compare", p.blue)).child(
                    label(format!("HEAD  →  {}", branch.name), p.text)
                        .truncate()
                        .flex_1(),
                );
            }
            Review::Commit(id) => {
                let hash = id.clone();
                bar = bar
                    .child(icon("git-commit-horizontal", p.blue))
                    .child(label(format!("Commit  {}", &id[..12]), p.text).flex_1())
                    .child(
                        hit("copy-commit")
                            .child(icon("copy", p.sub))
                            .child("Copy SHA")
                            .on_click(move |_, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(hash.clone()))
                            }),
                    );
            }
            Review::File(c, staged) => {
                let item = preview.item.clone();
                let sources = preview.sources;
                let action = if *staged {
                    Action::Unstage(Some(c.clone()))
                } else {
                    Action::Stage(Some(c.clone()))
                };
                bar = bar
                    .child(icon("file-diff", p.blue))
                    .child(label(
                        if *staged { "Staged" } else { "Working tree" },
                        p.sub,
                    ))
                    .child(
                        label(c.path.display().to_string(), p.text)
                            .truncate()
                            .flex_1(),
                    )
                    .when(project::files::notebook(&c.path) && !c.conflict, |b| {
                        b.child(
                            hit("git-source-mode")
                                .child(if sources { "Show JSON" } else { "Cell sources" })
                                .on_click(cx.listener(move |s, _, w, cx| {
                                    s.review(item.clone(), !sources, w, cx)
                                })),
                        )
                    })
                    .child(
                        hit("diff-stage")
                            .bg(rgb(p.raised))
                            .child(if *staged { "− Unstage" } else { "+ Stage" })
                            .on_click(
                                cx.listener(move |s, _, w, cx| s.change_git(action.clone(), w, cx)),
                            ),
                    );
            }
        }
        let additions = preview
            .lines
            .iter()
            .filter(|l| l.old.is_none() && l.new.is_some())
            .count();
        let deletions = preview
            .lines
            .iter()
            .filter(|l| l.old.is_some() && l.new.is_none())
            .count();
        if additions + deletions > 0 {
            bar = bar
                .child(label(format!("+{additions}"), p.green).ml_2())
                .child(label(format!("−{deletions}"), p.red).mr_2());
        }
        bar = bar.child(button("Git close diff", "x", "", p.sub, cx));
        let list = uniform_list(
            "diff-rows",
            preview.lines.len(),
            cx.processor(|s, range: std::ops::Range<usize>, _, _| {
                let mut rows = vec![];
                if let Some(preview) = &s.git.preview {
                    let p = palette();
                    for line in preview.lines.get(range).unwrap_or_default() {
                        let (fg, bg) = match (line.old, line.new) {
                            (Some(_), None) => (p.red, rgba((p.red << 8) | 25)),
                            (None, Some(_)) => (p.green, rgba((p.green << 8) | 22)),
                            _ if line.text.starts_with("@@")
                                || line.text.starts_with("diff --git") =>
                            {
                                (p.blue, rgba((p.blue << 8) | 24))
                            }
                            _ => (p.text, rgba(0)),
                        };
                        let number = |n: Option<usize>| {
                            label(n.map(|i| i.to_string()).unwrap_or_default(), p.comment)
                                .w(px(48.))
                                .text_right()
                                .pr_2()
                                .flex_none()
                        };
                        rows.push(
                            row()
                                .gap_0()
                                .w_full()
                                .bg(bg)
                                .h(px(22.))
                                .child(number(line.old))
                                .child(number(line.new))
                                .child(
                                    label(line.text.replace('\t', "    "), fg)
                                        .pl_2()
                                        .whitespace_nowrap()
                                        .flex_none(),
                                ),
                        );
                    }
                }
                rows
            }),
        )
        .track_scroll(&preview.scroll)
        .size_full();
        let width = preview
            .lines
            .iter()
            .map(|l| l.text.len())
            .max()
            .unwrap_or(0)
            .min(1024) as f32
            * 8.
            + 120.;
        island()
            .flex_1()
            .h_full()
            .child(bar)
            .when(preview.sources, |c| {
                c.child(
                    label(
                        "Cell sources only · Staging includes outputs and metadata",
                        p.gold,
                    )
                    .px_3()
                    .py_1()
                    .flex_none(),
                )
            })
            .child(
                div()
                    .id("diff-x")
                    .flex_1()
                    .min_h_0()
                    .overflow_x_scroll()
                    .font_family(self.settings.font_family.clone())
                    .text_size(px(13.))
                    .child(div().size_full().min_w(px(width)).child(list)),
            )
    }
}
