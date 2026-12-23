use super::*;
use sha2::{Digest, Sha256};
use std::{
    io::Write,
    process::{Command, Stdio},
    sync::LazyLock,
};
static MATH: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(
        r"(?s)\x60\x60\x60.*?\x60\x60\x60|~~~.*?~~~|\x60[^\x60\n]*\x60|\\\$|\$\$(.{1,1024}?)\$\$|\$\[(.{1,1024}?)\]\$|\$([^\n$]{1,1024})\$|\\\[(.{1,1024}?)\\\]|\\\((.{1,1024}?)\\\)",
    )
    .unwrap()
});
// Only store versioned digests and bounded PNG previews. The cache can be
// removed at any time without touching notebook sources or saved outputs.
const CACHE_LIMIT: u64 = 4 * 1024 * 1024;
fn cache_path() -> PathBuf {
    home().join("equations-v1.json")
}
fn digest(value: &str) -> String {
    base64::Engine::encode(
        &base64::engine::general_purpose::STANDARD,
        Sha256::digest(value.as_bytes()),
    )
}
fn load_cache(path: &Path) -> HashMap<String, String> {
    if fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() <= CACHE_LIMIT) {
        return fs::read(path)
            .ok()
            .and_then(|data| serde_json::from_slice(&data).ok())
            .unwrap_or_default();
    }
    HashMap::new()
}
fn save_cache(path: &Path, rendered: &HashMap<String, String>) {
    let mut entries = load_cache(path);
    for (value, png) in rendered {
        if png.len() < 256 * 1024 {
            entries.insert(digest(value), png.clone());
        }
    }
    let mut size: usize = entries
        .iter()
        .map(|(key, value)| key.len() + value.len() + 8)
        .sum();
    entries.retain(|_, png| {
        if size < CACHE_LIMIT as usize {
            return true;
        }
        size = size.saturating_sub(png.len());
        false
    });
    if let Ok(bytes) = serde_json::to_vec(&entries)
        && bytes.len() as u64 <= CACHE_LIMIT
    {
        let _ = atomic(path, &bytes, None);
    }
}
fn render(values: &[String]) -> anyhow::Result<HashMap<String, Arc<Image>>> {
    let dir = tempfile::tempdir()?;
    let mut child = Command::new(kernel::bridge_python())
        .args(["-I", "-c", include_str!("../python/math_render.py")])
        .current_dir(dir.path())
        .env("MPLCONFIGDIR", dir.path())
        .env("MPLBACKEND", "Agg")
        .env("OPENBLAS_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(values)?)?;
    let out = child.wait_with_output()?;
    let json: HashMap<String, String> = serde_json::from_slice(&out.stdout)?;
    if !json.is_empty() {
        save_cache(&cache_path(), &json);
    }
    Ok(json
        .into_iter()
        .filter_map(|(k, v)| Some((k, rich::decode_raster(&v, ImageFormat::Png)?)))
        .collect())
}
#[derive(Default)]
pub struct Math {
    cache: HashMap<String, Option<Arc<Image>>>,
    pending: Vec<String>,
    loading: HashSet<String>,
    busy: bool,
    saved: HashMap<String, String>,
    pub revision: usize,
}
impl Math {
    pub fn open() -> Self {
        Self {
            saved: load_cache(&cache_path()),
            ..Self::default()
        }
    }
    pub fn prepare(&mut self, text: &str) -> (String, HashMap<String, Arc<Image>>) {
        let mut images = HashMap::new();
        if !text.contains(['$', '\\']) {
            return (text.to_owned(), images);
        }
        let updated = MATH.replace_all(text, |c: &regex::Captures| {
            let Some(formula) = c.iter().skip(1).flatten().next() else {
                return c[0].to_string();
            };
            let value = formula.as_str();
            if self.cache.len() < 512 && !self.cache.contains_key(value) {
                let saved = if self.saved.is_empty() {
                    None
                } else {
                    self.saved
                        .remove(&digest(value))
                        .and_then(|png| rich::decode_raster(&png, ImageFormat::Png))
                };
                if saved.is_none() {
                    self.loading.insert(value.into());
                    self.pending.push(value.into());
                }
                self.cache.insert(value.into(), saved);
            }
            let content = if let Some(Some(img)) = self.cache.get(value) {
                let url = format!("axon://equation/{}", images.len());
                images.insert(url.clone(), img.clone());
                format!("![Equation]({url})")
            } else if self.loading.contains(value) {
                // Avoid flashing a block of raw TeX while the first raster is built.
                "⋯".to_owned()
            } else {
                return c[0].to_owned();
            };
            if c[0].starts_with("$$") || c[0].starts_with(r"\[") || c[0].starts_with("$[") {
                format!("\n\n{content}\n\n")
            } else {
                content
            }
        });
        (updated.into_owned(), images)
    }
}
impl Axon {
    pub fn math(&mut self, cx: &mut Context<Self>) {
        if self.math.busy || self.math.pending.is_empty() {
            return;
        }
        self.math.busy = true;
        cx.spawn(async move |weak, cx| {
            let Ok(values) = weak.update(cx, |s, _| {
                let n = s.math.pending.len().min(64);
                s.math.pending.drain(..n).collect::<Vec<_>>()
            }) else {
                return;
            };
            let (values, result) = cx
                .background_executor()
                .spawn(async move {
                    let result = render(&values);
                    (values, result)
                })
                .await;
            let _ = weak.update(cx, |s, cx| {
                s.math.busy = false;
                for value in values {
                    s.math.loading.remove(&value);
                }
                if let Ok(images) = result {
                    for (key, image) in images {
                        s.math.cache.insert(key, Some(image));
                    }
                }
                s.math.revision += 1;
                for tab in &mut s.tabs {
                    tab.list.remeasure();
                }
                cx.notify();
                s.math(cx)
            });
        })
        .detach()
    }
}

#[cfg(test)]
mod tests {
    use super::Math;

    #[test]
    fn warm_cache_skips_the_renderer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.json");
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        super::save_cache(&path, &[(String::from("x"), png.to_owned())].into());
        let mut math = Math {
            saved: super::load_cache(&path),
            ..Default::default()
        };
        assert_eq!(math.prepare("$x$").1.len(), 1);
        assert!(math.pending.is_empty());
        math.prepare("$y$");
        assert_eq!(math.pending, ["y"]);
    }
    #[test]
    fn preserves_code_and_escaped_dollars() {
        let mut math = Math::default();
        let text = "Price \\$5 and $x$.\n`$literal$`\n```py\n'$s$'\n```\n$[\ny\n]$\n\\[z\\]\n$$a$$";
        let (pending, _) = math.prepare(text);
        assert!(
            pending.contains("and ⋯.")
                && pending.contains("`$literal$`")
                && pending.contains("'$s$'")
        );
        math.loading.clear();
        assert_eq!(math.prepare(text).0, text);
        assert_eq!(math.pending, ["x", "\ny\n", "z", "a"]);
    }
}
