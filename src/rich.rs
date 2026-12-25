use super::*;
use base64::Engine;
use ui::*;
pub fn decode_raster(raw: &str, format: ImageFormat) -> Option<Arc<Image>> {
    if raw.len() > 32 * 1024 * 1024 {
        return None;
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(raw.replace(['\n', '\r'], ""))
        .ok()?;
    raster(bytes, format)
}
fn raster(bytes: Vec<u8>, format: ImageFormat) -> Option<Arc<Image>> {
    let size = imagesize::blob_size(&bytes).ok()?;
    if size.width.saturating_mul(size.height) > 16_000_000
        || size.width > 8192
        || size.height > 8192
    {
        return None;
    }
    Some(Arc::new(Image::from_bytes(format, bytes)))
}
fn safe_svg(s: &str) -> bool {
    if s.len() > 512_000 || s.contains("<!") || s.contains("<?") {
        return false;
    }
    let Ok(doc) = roxmltree::Document::parse(s) else {
        return false;
    };
    let root = doc.root_element();
    if !root.has_tag_name("svg")
        || !["width", "height"].iter().all(|k| {
            root.attribute(*k)
                .and_then(|v| v.trim_end_matches("px").parse::<f32>().ok())
                .is_some_and(|n| n > 0. && n <= 2048.)
        })
    {
        return false;
    }
    doc.descendants().filter(|n| n.is_element()).all(|node| {
        matches!(
            node.tag_name().name(),
            "svg"
                | "g"
                | "rect"
                | "path"
                | "circle"
                | "ellipse"
                | "line"
                | "polyline"
                | "polygon"
                | "text"
                | "title"
                | "desc"
        ) && node.attributes().all(|a| {
            matches!(
                a.name(),
                "xmlns"
                    | "viewBox"
                    | "width"
                    | "height"
                    | "x"
                    | "y"
                    | "x1"
                    | "x2"
                    | "y1"
                    | "y2"
                    | "d"
                    | "r"
                    | "rx"
                    | "ry"
                    | "cx"
                    | "cy"
                    | "points"
                    | "fill"
                    | "stroke"
                    | "stroke-width"
                    | "opacity"
                    | "font-size"
                    | "transform"
            ) && !a.value().to_ascii_lowercase().contains("url")
        })
    })
}
type Sources = HashMap<String, Arc<Image>>;
#[derive(Clone)]
pub struct Preview {
    source: std::sync::Weak<V>,
    key: String,
    revision: usize,
    state: Entity<component::text::TextViewState>,
    images: Arc<Sources>,
}
// Keep one live, scrollable view per Markdown tab. Updating its source preserves
// selection and scroll state across repaints and avoids rebuilding on cursor moves.
pub struct DocumentPreview {
    pub state: Entity<component::text::TextViewState>,
    revision: (u64, usize),
    images: Arc<Sources>,
}
impl Axon {
    pub fn markdown_file(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let revision = (self.tab().rev, self.math.revision);
        if self
            .tab()
            .document_preview
            .as_ref()
            .is_none_or(|v| v.revision != revision)
        {
            let (text, images) = self.math.prepare(&self.tab().book.cells[0].source());
            self.math(cx);
            let preview = self
                .current()
                .document_preview
                .get_or_insert_with(|| DocumentPreview {
                    state: cx.new(|cx| {
                        component::text::TextViewState::markdown(&text, cx).scrollable(true)
                    }),
                    revision,
                    images: Default::default(),
                });
            preview
                .state
                .update(cx, |state, cx| state.set_text(&text, cx));
            preview.revision = revision;
            preview.images = Arc::new(images);
        }
        let preview = self.tab().document_preview.as_ref().unwrap();
        markdown_view(
            component::text::TextView::new(&preview.state),
            preview.images.clone(),
            self.tab()
                .path
                .as_deref()
                .and_then(Path::parent)
                .map(Path::to_owned),
        )
    }

    // Hold parsed Markdown independently of the virtual list. Repainting or
    // scrolling a cell back into view can reuse its document and image handles.
    fn preview(&mut self, c: &Cell, cx: &mut Context<Self>) -> Preview {
        let source = Arc::downgrade(&c.data);
        if let Some(hit) = self.markdown_cache.iter().find(|v| {
            v.key == c.key
                && v.source.ptr_eq(&source)
                && (v.revision == usize::MAX || v.revision == self.math.revision)
        }) {
            return hit.clone();
        }
        let text = c.source();
        let revision = if text.contains(['$', '\\']) {
            self.math.revision
        } else {
            usize::MAX
        };
        let (s, mut images) = self.math.prepare(&text);
        let attachments = &c.data["attachments"];
        if let Some(map) = attachments.as_object() {
            for (name, entry) in map.iter().take(16) {
                for (mime, kind) in [
                    ("image/png", ImageFormat::Png),
                    ("image/jpeg", ImageFormat::Jpeg),
                ] {
                    if let Some(value) = entry.get(mime)
                        && let Some(image) = decode_raster(&lines(value), kind)
                    {
                        images.insert(format!("attachment:{name}"), image);
                        break;
                    }
                }
            }
        }

        let preview = Preview {
            source,
            key: c.key.clone(),
            revision,
            state: cx.new(|cx| component::text::TextViewState::markdown(&s, cx)),
            images: Arc::new(images),
        };
        self.markdown_cache
            .retain(|v| v.source.strong_count() > 0 && !v.source.ptr_eq(&preview.source));
        let mut size = self
            .markdown_cache
            .iter()
            .chain(std::iter::once(&preview))
            .flat_map(|v| v.images.values())
            .map(|img| img.bytes.len())
            .sum::<usize>();
        while !self.markdown_cache.is_empty()
            && (self.markdown_cache.len() >= 64 || size > 32 * 1024 * 1024)
        {
            let item = self.markdown_cache.pop_front().unwrap();
            size -= item
                .images
                .values()
                .map(|img| img.bytes.len())
                .sum::<usize>();
        }
        self.markdown_cache.push_back(preview.clone());
        preview
    }
    pub fn prime_markdown(&mut self, cx: &mut Context<Self>) {
        let t = self.tab();
        let start = t.visible.iter().position(|&i| i == t.current).unwrap_or(0);
        let cells = t
            .visible
            .iter()
            .skip(start)
            .take(64)
            .map(|&i| &t.book.cells[i])
            .filter(|c| c.kind() == "markdown" && !t.folds.input.contains(&c.key))
            .cloned()
            .collect::<Vec<_>>();
        for (index, c) in cells.iter().enumerate() {
            if index < 6 && c.data.get("attachments").is_none() {
                self.preview(c, cx);
            } else {
                let source = c.source();
                if source.len() < 32768 && source.contains(['$', '\\']) {
                    self.math.prepare(&source);
                }
            }
        }
        self.math(cx);
    }
    pub fn markdown_cell(&mut self, c: &Cell, cx: &mut Context<Self>) -> AnyElement {
        let preview = self.preview(c, cx);
        self.math(cx);
        markdown_view(
            component::text::TextView::new(&preview.state),
            preview.images,
            None,
        )
    }
    fn markdown_output(&mut self, id: &str, text: &str, cx: &mut Context<Self>) -> AnyElement {
        let (s, images) = self.math.prepare(text);
        self.math(cx);
        markdown_view(
            component::text::TextView::markdown(SharedString::from(format!("md-view-{id}")), s),
            Arc::new(images),
            None,
        )
    }
}
struct PreviewImage;
impl Asset for PreviewImage {
    type Source = (PathBuf, PathBuf);
    type Output = Option<Arc<RenderImage>>;
    fn load(
        (root, path): Self::Source,
        cx: &mut App,
    ) -> impl Future<Output = Self::Output> + Send + 'static {
        let renderer = cx.svg_renderer();
        async move {
            let format = match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
                "png" => ImageFormat::Png,
                "jpg" | "jpeg" => ImageFormat::Jpeg,
                _ => return None,
            };
            let bytes = project::files::preview_image(&root, &path)?;
            raster(bytes, format)?.to_image_data(renderer).ok()
        }
    }
}

fn markdown_view(
    view: component::text::TextView,
    images: Arc<Sources>,
    directory: Option<PathBuf>,
) -> AnyElement {
    let p = palette();
    view.style(component::text::TextViewStyle {
        is_dark: true,
        table_head: StyleRefinement::default()
            .bg(rgb(p.raised))
            .text_color(rgb(p.text))
            .font_weight(FontWeight::SEMIBOLD),
        table: StyleRefinement::default()
            .bg(rgb(p.side))
            .border_color(rgb(p.border)),
        code_block: StyleRefinement::default().bg(rgb(p.side)),
        inline_code: HighlightStyle {
            background_color: Some(rgb(p.raised).into()),
            color: Some(rgb(p.cyan).into()),
            ..Default::default()
        },
        ..Default::default()
    })
    .scrollable(directory.is_some())
    .on_link_click(|url, _, _, cx| {
        if url.starts_with("https://") || url.starts_with("http://") {
            cx.open_url(url)
        }
    })
    .image_source(move |url| {
        if let Some(image) = images.get(url.as_ref()) {
            return image.clone().into();
        }
        if let Some(root) = &directory
            && !url.contains(':')
            && !url.starts_with('/')
        {
            let source = (root.clone(), PathBuf::from(url.replace("%20", " ")));
            return ImageSource::Custom(Arc::new(move |w, cx| {
                w.use_asset::<PreviewImage>(&source, cx)?.map(Ok)
            }));
        }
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
                .lines()
                .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join("\n")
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
    pub fn outputs(&mut self, c: &Cell, i: usize, cx: &mut Context<Self>) -> AnyElement {
        let mut output = col()
            .id(format!("outputs-{i}"))
            .mt_1()
            .mx_2()
            .rounded(px(8.))
            .flex_none()
            .bg(rgb(palette().side))
            .p_3()
            .gap_2();
        for (j, o) in c.outputs().iter().enumerate() {
            let id = format!("out-{i}-{j}");
            let key = format!("{}-{j}", c.key);
            let d = &o["data"];
            let expand = self.tab().expanded.contains(&key);
            let toggle = hit(format!("toggle-{id}"))
                .text_color(rgb(palette().blue))
                .on_click(cx.listener(move |s, _, _, cx| {
                    let t = s.current();
                    if !t.expanded.remove(&key) {
                        t.expanded.insert(key.clone());
                    }
                    t.list.remeasure();
                    cx.notify()
                }));
            if let Some((image, ext)) = self.rasters.get(c, j) {
                let dim = imagesize::blob_size(&image.bytes).unwrap();
                let p = palette();
                let height =
                    (740. * dim.height as f32 / (dim.width.max(1) as f32)).clamp(160., 365.);
                let open =
                    move |s: &mut Self, _: &ClickEvent, w: &mut Window, cx: &mut Context<Self>| {
                        cx.stop_propagation();
                        s.open_plot(i, j, w, cx);
                    };
                let dark = o["metadata"]["image/png"].get("axon_axes").is_some()
                    && self.settings.plot_style == "Ember";
                let caption = if o["metadata"]["image/png"].get("axon_axes").is_some() {
                    "Figure"
                } else {
                    "Image"
                };
                output = output.child(
                    col()
                        .rounded(px(9.))
                        .overflow_hidden()
                        .border_1()
                        .border_color(rgb(p.border))
                        .flex_none()
                        .child(
                            div()
                                .id(format!("image-{id}"))
                                .flex()
                                .justify_center()
                                .items_center()
                                .flex_none()
                                .w_full()
                                .h(px(height))
                                .bg(rgb(if dark { 0x101015 } else { p.side }))
                                .cursor_pointer()
                                .child(
                                    img(image.clone())
                                        .w(px(740.))
                                        .max_w_full()
                                        .h(px(height))
                                        .max_h(px(height))
                                        .object_fit(ObjectFit::Contain),
                                )
                                .on_click(cx.listener(open)),
                        )
                        .child(
                            row()
                                .gap_2()
                                .px_2()
                                .h(px(34.))
                                .bg(rgb(p.paper))
                                .text_size(px(12.))
                                .child(icon("chart-line", p.number))
                                .child(
                                    label(
                                        format!("{caption}   ·   {} × {}", dim.width, dim.height),
                                        p.sub,
                                    )
                                    .truncate()
                                    .flex_1(),
                                )
                                .child(
                                    hit(format!("copy-{id}"))
                                        .child(icon("copy", p.sub))
                                        .child("Copy")
                                        .on_click(cx.listener(move |s, _, _, cx| {
                                            cx.stop_propagation();
                                            cx.write_to_clipboard(ClipboardItem::new_image(&image));
                                            s.message = "Image copied".into();
                                            cx.notify()
                                        })),
                                )
                                .child(
                                    hit(format!("save-{id}"))
                                        .child(icon("download", p.sub))
                                        .child(ext.to_uppercase())
                                        .on_click(cx.listener(move |s, _, w, cx| {
                                            cx.stop_propagation();
                                            s.open_plot(i, j, w, cx);
                                            s.plot_action("Export", w, cx)
                                        })),
                                )
                                .child(
                                    hit(format!("view-{id}"))
                                        .child(icon("expand", p.blue))
                                        .child(label("Explore", p.blue))
                                        .on_click(cx.listener(open)),
                                ),
                        ),
                );
                continue;
            }
            if let Some(raw) = d["image/svg+xml"].as_str()
                && safe_svg(raw)
            {
                output = output.child(
                    img(Arc::new(Image::from_bytes(
                        ImageFormat::Svg,
                        raw.as_bytes().to_vec(),
                    )))
                    .object_fit(ObjectFit::Contain)
                    .w_full()
                    .h(px(280.)),
                );
                continue;
            }
            if d.get("text/latex").is_some() {
                let mut expr = lines(&d["text/latex"]);
                if !expr.contains('$') {
                    expr = ["$$", &expr, "$$"].concat()
                }
                output = output.child(self.markdown_output(&id, &expr, cx));
                continue;
            }
            if d.get("text/markdown").is_some() {
                output = output.child(self.markdown_output(&id, &lines(&d["text/markdown"]), cx));
                continue;
            }
            let text = plain(o);
            if o["output_type"] == "error" {
                static LOCATION: std::sync::LazyLock<regex::Regex> =
                    std::sync::LazyLock::new(|| {
                        regex::Regex::new(r"Cell In\[(\d+)\], line (\d+)").unwrap()
                    });
                for (j, capture) in LOCATION.captures_iter(&text).take(8).enumerate() {
                    let count = capture[1].parse::<u64>().unwrap_or_default();
                    let line = capture[2].parse::<u32>().unwrap_or(1);
                    if let Some(index) = self
                        .tab()
                        .book
                        .cells
                        .iter()
                        .position(|c| c.data["execution_count"] == count)
                    {
                        output = output.child(
                            hit(format!("{id}-jump-{j}"))
                                .child(label(
                                    format!("Go to cell {} · line {line}", index + 1),
                                    palette().blue,
                                ))
                                .on_click(cx.listener(move |s, _, w, cx| {
                                    s.current().jump(index);
                                    s.action("Edit", w, cx);
                                    if let Some(editor) = s.editor(w, cx) {
                                        editor.update(cx, |e, cx| {
                                            e.set_cursor_position(
                                                component::input::Position::new(
                                                    line.saturating_sub(1),
                                                    0,
                                                ),
                                                w,
                                                cx,
                                            )
                                        })
                                    }
                                })),
                        )
                    }
                }
            }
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
                palette().red
            } else {
                palette().text
            };
            output =
                output
                    .child(label(preview, color).font_family(self.settings.font_family.clone()))
                    .child(
                        row()
                            .text_size(px(11.))
                            .text_color(rgb(palette().sub))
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

#[cfg(test)]
mod tests {
    use super::{json, plain, safe_svg};
    #[test]
    fn svg_subset() {
        assert!(safe_svg(
            "<svg width='24' height='24'><path d='M0 0L4 4'/></svg>"
        ));
        for payload in [
            "<script>alert(1)</script>",
            "<image href='file:///etc/passwd'/>",
            "<rect onclick='x'/>",
            "<path fill='url(http://x)'/>",
        ] {
            assert!(!safe_svg(&format!(
                "<svg width='32' height='32'>{payload}</svg>"
            )));
        }
    }
    #[test]
    fn strips_ansi() {
        assert_eq!(
            plain(&json!({"output_type":"stream","text":"\u{1b}[31mHi\u{1b}[0m"})),
            "Hi"
        )
    }
}
