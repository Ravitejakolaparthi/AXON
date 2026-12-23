//! AXON's UI runs on one GPUI thread. Keep paint callbacks and editor styles in sync.
use super::*;
use std::{borrow::Cow, cell::Cell};

pub const THEMES: [&str; 3] = ["Tokyo Night", "One Dark Pro", "Nord"];
pub const FONT: &str = "JetBrains Mono";

#[derive(Clone, Copy)]
pub struct Palette {
    pub bg: u32,
    pub side: u32,
    pub paper: u32,
    pub raised: u32,
    pub border: u32,
    pub text: u32,
    pub sub: u32,
    pub blue: u32,
    pub green: u32,
    pub red: u32,
    pub gold: u32,
    pub cyan: u32,
    pub purple: u32,
    pub accent: u32,
    pub comment: u32,
    pub number: u32,
    pub selected: u32,
}
impl Palette {
    pub fn named(name: &str) -> Self {
        match name {
            "One Dark Pro" => Self {
                bg: 0x191c22,
                side: 0x21252b,
                paper: 0x282c34,
                raised: 0x303640,
                border: 0x393f4b,
                text: 0xabb2bf,
                sub: 0x929baa,
                blue: 0x61afef,
                green: 0x98c379,
                red: 0xe06c75,
                gold: 0xe5c07b,
                cyan: 0x56b6c2,
                purple: 0xc678dd,
                accent: 0x61afef,
                comment: 0x7f8797,
                number: 0xd19a66,
                selected: 0x31445b,
            },
            "Nord" => Self {
                bg: 0x222732,
                side: 0x282e3a,
                paper: 0x2e3440,
                raised: 0x3b4252,
                border: 0x434c5e,
                text: 0xe5e9f0,
                sub: 0xa4afc4,
                blue: 0x81a1c1,
                green: 0xa3be8c,
                red: 0xbf616a,
                gold: 0xebcb8b,
                cyan: 0x88c0d0,
                purple: 0xb48ead,
                accent: 0x88c0d0,
                comment: 0x8996ac,
                number: 0xd08770,
                selected: 0x404e65,
            },
            _ => Self {
                bg: 0x101119,
                side: 0x171923,
                paper: 0x1e2130,
                raised: 0x262a3b,
                border: 0x303449,
                text: 0xc0caf5,
                sub: 0x949fbe,
                blue: 0x7aa2f7,
                green: 0x9ece6a,
                red: 0xf7768e,
                gold: 0xe0af68,
                cyan: 0x7dcfff,
                purple: 0xbb9af7,
                accent: 0x8faeff,
                comment: 0x7785ab,
                number: 0xff9e64,
                selected: 0x2b395a,
            },
        }
    }
}
thread_local! {static CURRENT: Cell<Palette> = Cell::new(Palette::named(THEMES[0]));}
pub fn palette() -> Palette {
    CURRENT.get()
}

pub fn install(cx: &App) {
    if let Err(err) = cx.text_system().add_fonts(vec![
        Cow::Borrowed(include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf")),
        Cow::Borrowed(include_bytes!("../assets/fonts/JetBrainsMono-Bold.ttf")),
        Cow::Borrowed(include_bytes!("../assets/fonts/JetBrainsMono-Italic.ttf")),
        Cow::Borrowed(include_bytes!(
            "../assets/fonts/JetBrainsMono-BoldItalic.ttf"
        )),
    ]) {
        eprintln!("JetBrains Mono could not load: {err}");
    }
}
pub fn tokens(p: Palette) -> [(&'static str, u32); 19] {
    [
        ("keyword", p.purple),
        ("string", p.green),
        ("string.escape", p.cyan),
        ("comment", p.comment),
        ("comment_doc", p.comment),
        ("number", p.number),
        ("boolean", p.number),
        ("constant", p.number),
        ("operator", p.cyan),
        ("constructor", p.gold),
        ("type", p.gold),
        ("function", p.blue),
        ("property", p.red),
        ("attribute", p.gold),
        ("variable", p.text),
        ("variable.special", p.red),
        ("punctuation", p.sub),
        ("punctuation.bracket", p.text),
        ("punctuation.delimiter", p.sub),
    ]
}
pub fn token_color(cfg: &Settings, token: &str) -> u32 {
    cfg.syntax
        .get(token)
        .and_then(|s| hex(s))
        .or_else(|| {
            tokens(palette())
                .into_iter()
                .find(|(name, _)| *name == token)
                .map(|(_, c)| c)
        })
        .unwrap_or(palette().text)
}
fn hex(s: &str) -> Option<u32> {
    let s = s.trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    u32::from_str_radix(s, 16).ok()
}
pub fn apply(cfg: &Settings, cx: &mut App) {
    let mut p = Palette::named(&cfg.theme);
    if cfg.primary != 0x8B9CFF {
        p.accent = cfg.primary & 0xffffff
    }
    CURRENT.set(p);
    let t = component::Theme::global_mut(cx);
    t.mono_font_family = cfg.font_family.clone().into();
    t.mono_font_size = px(cfg.font_size);
    t.colors.foreground = rgb(p.text).into();
    t.colors.background = rgb(p.side).into();
    t.colors.muted_foreground = rgb(p.sub).into();
    t.colors.caret = rgb(p.accent).into();
    t.colors.selection = rgb(p.selected).into();
    let h = Arc::make_mut(&mut t.highlight_theme);
    h.name = cfg.theme.clone();
    let style = &mut h.style;
    style.editor_foreground = Some(rgb(p.text).into());
    style.editor_background = Some(rgb(p.paper).into());
    style.editor_gutter_background = Some(rgb(p.paper).into());
    style.editor_line_number = Some(rgb(p.comment).into());
    style.editor_active_line_number = Some(rgb(p.accent).into());
    style.editor_active_line = Some(rgb(p.raised).into());
    let mut syntax = serde_json::Map::new();
    for (token, base) in tokens(p) {
        let color = cfg.syntax.get(token).and_then(|x| hex(x)).unwrap_or(base);
        syntax.insert(token.into(), json!({"color":format!("#{color:06x}"), "font_style": if token.starts_with("comment") {Some("italic")}else{None}}));
    }
    style.syntax = serde_json::from_value(V::Object(syntax)).expect("valid syntax palette");
}

impl Axon {
    pub fn appearance(
        &mut self,
        kind: &str,
        value: String,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match kind {
            key if key.starts_with("Color · ") => {
                let token = key.trim_start_matches("Color · ");
                if value.is_empty() {
                    self.settings.syntax.remove(token);
                } else if let Some(color) = hex(&value) {
                    self.settings
                        .syntax
                        .insert(token.to_owned(), format!("#{color:06x}"));
                } else {
                    self.message = "Enter a six-digit hex color or leave empty to reset".into();
                    return;
                }
            }
            "Color theme" if THEMES.contains(&value.as_str()) => self.settings.theme = value,
            "Font family"
                if value == FONT || cx.text_system().all_font_names().contains(&value) =>
            {
                self.settings.font_family = value
            }
            "Font size" => match value.parse::<f32>() {
                Ok(n) if n.is_finite() => self.settings.font_size = n.clamp(9., 32.),
                _ => {
                    self.message = "Enter a size from 9 to 32".into();
                    return;
                }
            },
            "Terminal shell" if value == "Use login shell" => self.settings.shell.clear(),
            "Terminal shell" if value.is_empty() || Path::new(&value).is_file() => {
                self.settings.shell = value
            }
            "Cell corners" => match value.parse::<f32>() {
                Ok(n) if n.is_finite() => self.settings.cell_radius = n.clamp(0., 24.),
                _ => {
                    self.message = "Enter a radius from 0 to 24".into();
                    return;
                }
            },
            _ => {
                self.message = "Choose an available option".into();
                return;
            }
        };
        apply(&self.settings, cx);
        for tab in &mut self.tabs {
            tab.list.remeasure();
            tab.mini_cache.borrow_mut().clear()
        }
        let saved = toml::to_string_pretty(&self.settings)
            .map_err(anyhow::Error::from)
            .and_then(|s| atomic(&home().join("settings.toml"), s.as_bytes(), None));
        self.message = match saved {
            Ok(()) => "Settings saved".into(),
            Err(e) => format!("Could not save settings • {e}"),
        };
        w.refresh();
    }
}
#[cfg(test)]
mod tests {
    use super::{Palette, THEMES, hex};
    #[test]
    fn syntax_overrides_are_rgb() {
        assert_eq!(hex("#ffbc6d"), Some(0xffbc6d));
        assert_eq!(hex("invalid"), None);
        assert_ne!(
            Palette::named(THEMES[0]).blue,
            Palette::named(THEMES[1]).blue
        );
    }
}
