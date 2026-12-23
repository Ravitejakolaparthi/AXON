use super::*;
use base64::Engine;
use ui::*;
pub fn markdown(id: &str, s: &str) -> AnyElement {
    component::text::TextView::markdown(SharedString::from(format!("md-view-{id}")), s.to_owned())
        .scrollable(false)
        .on_link_click(|url, _, _, cx| {
            if url.starts_with("https://") || url.starts_with("http://") {
                cx.open_url(url)
            }
        })
        .image_source(|_| {
            Arc::new(Image::from_bytes(
                ImageFormat::Svg,
                b"<svg xmlns='http://www.w3.org/2000/svg' width='1' height='1'/>".to_vec(),
            ))
            .into()
        })
        .into_any_element()
}
fn plain(o: &V) -> String {
    let d = &o["data"];
    let s = match o["output_type"].as_str() {
        Some("stream") => lines(&o["text"]),
        Some("error") => o["traceback"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(V::as_str)
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_else(|| lines(&o["evalue"])),
        _ if d.get("application/json").is_some() => {
            serde_json::to_string_pretty(&d["application/json"]).unwrap_or_default()
        }
        _ if d.get("text/html").is_some() => {
            let html = lines(&d["text/html"]);
            regex::Regex::new("<[^>]*>")
                .unwrap()
                .replace_all(
                    &html
                        .replace("</tr>", "\n")
                        .replace("</td>", "  ")
                        .replace("</th>", "  "),
                    "",
                )
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        }
        _ if d.get("text/latex").is_some() => lines(&d["text/latex"]),
        _ => lines(&d["text/plain"]),
    };
    regex::Regex::new("\x1b\\[[0-9;:?]*[a-zA-Z]")
        .unwrap()
        .replace_all(&s, "")
        .to_string()
}
impl Axon {
    pub fn outputs(&self, c: &Cell, i: usize, cx: &Context<Self>) -> AnyElement {
        let mut output = col()
            .id(format!("outputs-{i}"))
            .mt_2()
            .mx_2()
            .max_h(px(460.))
            .overflow_y_scroll()
            .bg(rgb(SIDE))
            .p_3()
            .gap_2();
        for (j, o) in c.outputs().iter().enumerate() {
            let id = format!("out-{i}-{j}");
            let key = format!("{}-{j}", c.key);
            let d = &o["data"];
            let expand = self.tab().expanded.contains(&key);
            let toggle = hit(format!("toggle-{id}"))
                .text_color(rgb(BLUE))
                .on_click(cx.listener(move |s, _, _, cx| {
                    let t = s.current();
                    if !t.expanded.remove(&key) {
                        t.expanded.insert(key.clone());
                    }
                    t.list.remeasure();
                    cx.notify()
                }));
            if let Some((mime, format, ext)) = [
                ("image/png", ImageFormat::Png, "png"),
                ("image/jpeg", ImageFormat::Jpeg, "jpeg"),
            ]
            .into_iter()
            .find(|(m, _, _)| d.get(*m).is_some())
            {
                let raw = lines(&d[mime]);
                if raw.len() < 32 * 1024 * 1024
                    && let Ok(bytes) =
                        base64::engine::general_purpose::STANDARD.decode(raw.replace('\n', ""))
                {
                    let image = Arc::new(Image::from_bytes(format, bytes));
                    output = output
                        .child(
                            img(image.clone())
                                .w_full()
                                .h(px(if expand { 740. } else { 310. }))
                                .object_fit(ObjectFit::Contain),
                        )
                        .child(
                            row()
                                .child(toggle.child(if expand { "Fit" } else { "Zoom" }))
                                .child(hit(format!("save-{id}")).child("Save image").on_click(
                                    cx.listener(move |s, _, _, cx| {
                                        let p = s.dir.join(format!("plot-{}-{j}.{ext}", i + 1));
                                        s.message = if p.exists() {
                                            "Image already exists".into()
                                        } else {
                                            atomic(&p, &image.bytes, None)
                                                .map(|_| format!("Saved {}", p.display()))
                                                .unwrap_or_else(|e| e.to_string())
                                        };
                                        cx.notify()
                                    }),
                                )),
                        );
                    continue;
                }
            }
            if d.get("text/markdown").is_some() {
                output = output.child(markdown(&id, &lines(&d["text/markdown"])));
                continue;
            }
            let text = plain(o);
            let truncated = text.len() > 4096 || text.lines().count() > 32;
            let preview = if truncated && !expand {
                text.chars()
                    .take(4096)
                    .collect::<String>()
                    .lines()
                    .take(32)
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                text.clone()
            };
            let color = if o["output_type"] == "error" || o["name"] == "stderr" {
                RED
            } else {
                TEXT
            };
            output =
                output
                    .child(label(preview, color).font_family("monospace"))
                    .child(
                        row()
                            .text_size(px(11.))
                            .text_color(rgb(SUB))
                            .when(truncated, |r| {
                                r.child(toggle.child(if expand { "Less" } else { "Show more" }))
                            })
                            .child(hit(format!("copy-{id}")).child("Copy").on_click(
                                move |_, _, cx| {
                                    cx.write_to_clipboard(ClipboardItem::new_string(text.clone()))
                                },
                            ))
                            .child(hit(format!("clear-{id}")).child("Clear").on_click(
                                cx.listener(move |s, _, w, cx| {
                                    s.current().current = i;
                                    s.action("Clear outputs", w, cx)
                                }),
                            )),
                    )
        }
        output.into_any_element()
    }
}
