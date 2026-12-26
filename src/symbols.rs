//! Symbols 1.2.0 (MIT). The importer packages only static SVGs and associations.
use super::*;
use std::sync::LazyLock;

pub const THEMES: [&str; 2] = ["Symbols", "AXON"];

#[derive(serde::Deserialize)]
struct Symbols {
    names: HashMap<String, String>,
    suffixes: HashMap<String, String>,
    folders: HashMap<String, [String; 2]>,
    default_folder: [String; 2],
    icons: HashMap<String, String>,
}

static THEME: LazyLock<Symbols> =
    LazyLock::new(|| serde_json::from_str(include_str!("../assets/symbols.json")).unwrap());

impl Symbols {
    fn lookup(&self, path: &Path, folder: Option<bool>) -> &str {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_ascii_lowercase();
        if let Some(open) = folder {
            return &self.folders.get(&name).unwrap_or(&self.default_folder)[open as usize];
        }
        if let Some(key) = self.names.get(&name) {
            return key;
        }
        // Try compound extensions before their final component.
        for (i, _) in name.match_indices('.') {
            let ext = &name[i + 1..];
            if let Some(key) = self.suffixes.get(ext) {
                return key;
            }
            match ext {
                "pyi" => return "python",
                "markdown" | "mdown" | "mkd" => return "markdown",
                _ => {}
            }
        }
        "text"
    }
}

thread_local! {
    static IMAGES: std::cell::RefCell<HashMap<&'static str, Arc<Image>>> = Default::default();
}

pub fn icon(theme: &str, path: &Path, folder: Option<bool>) -> AnyElement {
    if theme == "AXON" {
        let (name, color) = match folder {
            Some(open) => (
                if open { "folder-open" } else { "folder" },
                theme::palette().gold,
            ),
            None => project::tree::file_icon(path),
        };
        return ui::icon(name, color).into_any_element();
    }
    let key = THEME.lookup(path, folder);
    let image = IMAGES.with_borrow_mut(|cache| {
        cache
            .entry(key)
            .or_insert_with(|| {
                let svg = THEME.icons.get(key).unwrap_or(&THEME.icons["text"]);
                Arc::new(Image::from_bytes(ImageFormat::Svg, svg.as_bytes().to_vec()))
            })
            .clone()
    });
    img(image).size(px(18.)).flex_none().into_any_element()
}

#[cfg(test)]
mod tests {
    use super::{Path, THEME};
    #[test]
    fn bundled_icons_are_renderable() {
        let options = resvg::usvg::Options::default();
        for (name, svg) in &THEME.icons {
            let tree = resvg::usvg::Tree::from_str(svg, &options)
                .unwrap_or_else(|err| panic!("{name}: {err}"));
            assert!(!tree.root().children().is_empty(), "{name}");
        }
    }

    #[test]
    fn symbols_cover_names_folders_and_suffixes() {
        for (path, expected) in [
            ("notes.IPYNB", "notebook"),
            ("hello.py", "python"),
            ("README.md", "markdown"),
            (".gitignore", "git"),
            ("file.unknown", "text"),
        ] {
            assert_eq!(THEME.lookup(Path::new(path), None), expected);
        }
        assert_ne!(
            THEME.lookup(Path::new("src"), Some(true)),
            THEME.lookup(Path::new("unknown"), Some(true))
        );
        assert_ne!(THEME.default_folder[0], THEME.default_folder[1]);
        for key in THEME
            .names
            .values()
            .chain(THEME.suffixes.values())
            .chain(THEME.folders.values().flatten())
            .chain(&THEME.default_folder)
        {
            assert!(THEME.icons.contains_key(key), "{key}");
        }
    }
}
