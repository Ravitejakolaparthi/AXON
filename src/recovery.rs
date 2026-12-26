//! Recovery files are independent of the document path and survive process ID reuse.
use super::*;
use anyhow::{Result, ensure};
use similar::TextDiff;

pub fn snapshot(path: Option<&Path>) -> PathBuf {
    let name = path
        .and_then(Path::file_stem)
        .and_then(|s| s.to_str())
        .unwrap_or("Untitled");
    let name: String = name.chars().filter(|c| !c.is_control()).take(40).collect();
    let ext = if path.is_none_or(project::files::notebook) {
        "ipynb"
    } else {
        "txt"
    };
    home().join(format!(
        "recovery-{name}-{}.{ext}",
        uuid::Uuid::new_v4().simple()
    ))
}

pub fn available() -> Vec<String> {
    let mut files = fs::read_dir(home())
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            if !name.starts_with("recovery-")
                || !(name.ends_with(".ipynb") || name.ends_with(".txt"))
                || !entry.file_type().ok()?.is_file()
            {
                return None;
            }
            Some((entry.metadata().ok()?.modified().ok()?, name))
        })
        .collect::<Vec<_>>();
    files.sort_unstable_by(|a, b| b.cmp(a));
    files.into_iter().map(|(_, name)| name).collect()
}

pub struct Comparison {
    id: usize,
    rev: u64,
    path: PathBuf,
    editor_path: Option<PathBuf>,
    book: Book,
    bytes: Vec<u8>,
    pub lines: Vec<String>,
    pub recovered: bool,
}

pub(crate) fn sources(book: &Book, text: bool) -> String {
    let mut out = String::new();
    for (i, cell) in book.cells.iter().enumerate() {
        if !text {
            out.push_str(&format!("\n[{} · {}]\n", i + 1, cell.kind()));
        }
        out.push_str(&cell.source());
    }
    out
}

pub(crate) fn differences(before: &str, after: &str) -> Vec<String> {
    if before == after {
        return vec!["Sources match.".into()];
    }
    if before.len() + after.len() > 4 * 1024 * 1024 {
        return vec!["Source comparison exceeds 4 MiB. Open a separate copy to inspect it.".into()];
    }
    let diff = TextDiff::configure()
        .timeout(Duration::from_millis(250))
        .diff_lines(before, after);
    let mut output = Vec::new();
    for line in diff.unified_diff().context_radius(2).to_string().lines() {
        if output.len() == 500 {
            output.push("… Preview limited to 500 lines".into());
            break;
        }
        let mut chars = line.chars();
        let mut row: String = chars.by_ref().take(240).collect();
        if chars.next().is_some() {
            row.push('…');
        }
        output.push(row);
    }
    output
}

impl Axon {
    pub fn compare(&mut self, recovery: Option<PathBuf>, w: &mut Window, cx: &mut Context<Self>) {
        let t = self.tab();
        let recovered = recovery.is_some();
        let editor_path = t.path.clone();
        let Some(path) = recovery.or_else(|| editor_path.clone()) else {
            self.message = "Save the document first to compare with disk".into();
            return;
        };
        let (id, rev, current, text) = (t.id, t.rev, t.book.clone(), t.is_text());
        let title = if recovered {
            "Recovery comparison"
        } else {
            "Compare with disk"
        };
        self.prompt(title, vec!["Cancel".into()], "", w, cx);
        let prompt = self.dialog.as_ref().unwrap().field.entity_id();
        cx.spawn(async move |weak, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    let (book, bytes) = read_book(&path)?;
                    let other = sources(&book, !project::files::notebook(&path));
                    let buffer = sources(&current, text);
                    let lines = if recovered {
                        differences(&buffer, &other)
                    } else {
                        differences(&other, &buffer)
                    };
                    Ok::<_, anyhow::Error>(Comparison {
                        id,
                        rev,
                        path,
                        editor_path,
                        book,
                        bytes,
                        lines,
                        recovered,
                    })
                })
                .await;
            let _ = weak.update(cx, |s, cx| {
                let Some(d) = s.dialog.as_mut().filter(|d| d.field.entity_id() == prompt) else {
                    return;
                };
                match result {
                    Ok(data) => {
                        if recovered {
                            d.options.push("Open recovery copy".into());
                        } else {
                            d.options
                                .extend(["Keep snapshot and reload".into(), "Save As".into()]);
                        }
                        d.comparison = Some(data);
                    }
                    Err(err) => {
                        s.dialog = None;
                        s.message = format!("Cannot compare • {err}");
                    }
                }
                cx.notify()
            });
        })
        .detach();
    }

    pub fn resolve_comparison(
        &mut self,
        data: Comparison,
        choice: &str,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if choice == "Cancel" {
            return;
        }
        let t = self.tab();
        if t.id != data.id || t.rev != data.rev || t.path != data.editor_path || t.saving {
            self.message = "Document changed or saving • Compare again".into();
            return;
        }
        if choice == "Save As" {
            self.action("Save As", w, cx);
            return;
        }
        if data.recovered {
            // A recovery file can belong to another live window. Never edit it in place.
            self.add(data.book, None, Some(data.bytes));
            self.current().snapshot = snapshot(Some(&data.path));
            self.dirty(self.active, cx);
            self.message = "Recovered in a new tab • Save As to keep a separate file".into();
            return;
        }
        if t.inflight.is_some() || !t.queue.is_empty() || t.prompt.is_some() {
            self.message = "Finish or interrupt execution before reloading".into();
            return;
        }
        let backup = t.dirty.then(|| {
            (
                t.snapshot.clone(),
                t.book.clone(),
                t.original.clone(),
                t.is_text(),
            )
        });
        self.current().saving = true;
        cx.spawn(async move |weak, cx| {
            let (data, result) = cx
                .background_executor()
                .spawn(async move {
                    let result = (|| -> Result<()> {
                        ensure!(
                            fs::read(&data.path)? == data.bytes,
                            "Disk changed again. Compare again."
                        );
                        if let Some((path, book, original, text)) = backup {
                            let bytes = if text {
                                project::files::text_bytes(
                                    &book,
                                    original.as_deref().map(Vec::as_slice),
                                )
                            } else {
                                book.encode(false)?
                            };
                            atomic(&path, &bytes, None)?;
                        }
                        Ok(())
                    })();
                    (data, result)
                })
                .await;
            let _ = weak.update(cx, |s, cx| {
                let Some(i) = s.tabs.iter().position(|t| t.id == data.id) else {
                    return;
                };
                let t = &mut s.tabs[i];
                t.saving = false;
                if t.rev != data.rev
                    || t.inflight.is_some()
                    || !t.queue.is_empty()
                    || t.prompt.is_some()
                    || t.path != data.editor_path
                {
                    s.message = "Reload cancelled • Document changed".into();
                    if t.dirty {
                        s.dirty(i, cx);
                    }
                } else if let Err(e) = result {
                    s.message = format!("Reload cancelled • {e}");
                } else {
                    let dirty = t.dirty;
                    *t = Tab::new(
                        s.next_id,
                        data.book,
                        Some(data.path),
                        Some(data.bytes),
                        t.python.clone(),
                        t.folds.clone(),
                    );
                    s.next_id += 1;
                    if s.active == i {
                        s.issues.clear();
                        s.viewer = None;
                    }
                    s.message = if dirty {
                        "Reloaded • Previous edits available in Recover"
                    } else {
                        "Reloaded from disk"
                    }
                    .into();
                }
                cx.notify()
            });
        })
        .detach();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[::core::prelude::v1::test]
    fn snapshot_names_and_source_diff() {
        let p = Path::new("a.py");
        assert_ne!(snapshot(Some(p)), snapshot(Some(p)));
        assert!(!project::files::notebook(&snapshot(Some(p))));
        assert!(project::files::notebook(&snapshot(None)));
        let lines = differences("one\nπ\n", "one\nλ\n");
        assert!(lines.contains(&"-π".to_string()) && lines.contains(&"+λ".to_string()));
        assert_eq!(differences("one", "one"), ["Sources match."]);
        assert_eq!(differences("", &"x\n".repeat(900)).len(), 501);
    }
}
