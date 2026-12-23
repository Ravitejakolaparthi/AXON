use super::*;
use base64::Engine;
use std::{
    io::Write,
    process::{Command, Stdio},
    sync::LazyLock,
};
static MATH: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(
        r"(?s)\$\$(.{1,1024}?)\$\$|\$([^\n$]{1,1024})\$|\\\[(.{1,1024}?)\\\]|\\\((.{1,1024}?)\\\)",
    )
    .unwrap()
});
fn render(values: Vec<String>) -> anyhow::Result<HashMap<String, Arc<Image>>> {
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
        .write_all(&serde_json::to_vec(&values)?)?;
    let out = child.wait_with_output()?;
    let json: HashMap<String, String> = serde_json::from_slice(&out.stdout)?;
    Ok(json
        .into_iter()
        .filter_map(|(k, v)| {
            Some((
                k,
                Arc::new(Image::from_bytes(
                    ImageFormat::Png,
                    base64::engine::general_purpose::STANDARD.decode(v).ok()?,
                )),
            ))
        })
        .collect())
}
#[derive(Default)]
pub struct Math {
    cache: HashMap<String, Option<Arc<Image>>>,
    pending: Vec<String>,
    busy: bool,
}
impl Math {
    pub fn prepare(&mut self, text: &str) -> (String, HashMap<String, Arc<Image>>) {
        let mut images = HashMap::new();
        let updated = MATH.replace_all(text, |c: &regex::Captures| {
            let value = c.iter().skip(1).flatten().next().unwrap().as_str();
            if self.cache.len() < 512 && !self.cache.contains_key(value) {
                self.cache.insert(value.into(), None);
                self.pending.push(value.into());
            }
            if let Some(Some(img)) = self.cache.get(value) {
                let url = format!("axon://equation/{}", images.len());
                images.insert(url.clone(), img.clone());
                format!("![Equation]({url})")
            } else {
                c[0].to_string()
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
            cx.background_executor()
                .timer(Duration::from_millis(60))
                .await;
            let Ok(values) = weak.update(cx, |s, _| {
                let n = s.math.pending.len().min(64);
                s.math.pending.drain(..n).collect()
            }) else {
                return;
            };
            let result = cx
                .background_executor()
                .spawn(async move { render(values) })
                .await;
            let _ = weak.update(cx, |s, cx| {
                s.math.busy = false;
                if let Ok(images) = result {
                    for (key, image) in images {
                        s.math.cache.insert(key, Some(image));
                    }
                    s.current().list.remeasure();
                    cx.notify()
                }
                s.math(cx)
            });
        })
        .detach()
    }
}
