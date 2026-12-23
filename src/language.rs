use super::*;
use std::io::Write;
use std::process::{Command, Stdio};
fn analyze(input: V) -> anyhow::Result<V> {
    let mut child = Command::new(kernel::bridge_python())
        .args(["-I", "-c", include_str!("../python/language.py")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.to_string().as_bytes())?;
    Ok(serde_json::from_slice(&child.wait_with_output()?.stdout)?)
}
impl Axon {
    pub fn language(&mut self, cmd: &str, cx: &mut Context<Self>) {
        let t = self.tab();
        let i = t.current;
        let Some(c) = t.book.cells.get(i) else { return };
        if c.kind() != "code" {
            self.message = "Select a code cell for Python tools".into();
            return;
        }
        let (id, rev) = (t.id, t.rev);
        let pos = t
            .editors
            .get(&c.key)
            .map(|e| e.read(cx).cursor_position())
            .unwrap_or_default();
        let cells = t
            .book
            .cells
            .iter()
            .map(|c| {
                if c.kind() == "code" {
                    c.source()
                } else {
                    String::new()
                }
            })
            .collect::<Vec<_>>();
        let input =
            json!({"cells":cells,"index":i,"action":cmd,"line":pos.line,"col":pos.character});
        cx.spawn(async move |weak, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { analyze(input) })
                .await;
            let _ = weak.update(cx, |s, cx| {
                if s.tab().id != id || s.tab().rev != rev || s.tab().current != i {
                    return;
                }
                match result {
                    Err(e) => s.message = e.to_string(),
                    Ok(v) => {
                        if let Some(text) = v["text"].as_str() {
                            let t = s.current();
                            t.checkpoint();
                            let c = &mut t.book.cells[i];
                            c.set(text);
                            t.editors.remove(&c.key);
                            t.refresh();
                            s.dirty(s.active, cx)
                        } else if let Some(a) = v["indices"].as_array() {
                            s.run_indices(
                                a.iter()
                                    .filter_map(|x| x.as_u64().map(|v| v as usize))
                                    .collect(),
                                "normal",
                                cx,
                            )
                        } else if let Some(i) = v["index"].as_u64() {
                            s.current().jump(i as usize)
                        } else if let Some(options) = v["options"].as_array() {
                            s.suggestions = options
                                .iter()
                                .filter_map(|o| o.as_str().map(str::to_string))
                                .collect();
                            if s.suggestions.is_empty() {
                                s.message = "No completions".into()
                            }
                        } else if let Some(issues) = v["issues"].as_array() {
                            s.issues = issues.clone();
                            s.side = 5;
                            s.message = format!("{} Ruff diagnostics", issues.len())
                        } else if let Some(text) = v["info"].as_str() {
                            s.issues = vec![json!({"label":text,"index":i})];
                            s.side = 5
                        }
                    }
                }
                cx.notify()
            });
        })
        .detach()
    }
}
