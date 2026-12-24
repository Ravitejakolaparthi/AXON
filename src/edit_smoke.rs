//! Drive pointer and keyboard input against isolated notebook copies. Never run cells.
use super::*;
use gpui_kit::InputEvent as _;
fn click(view: &Entity<Axon>, w: &mut Window, cx: &mut App, cell: usize, count: usize) {
    let bounds = view.read(cx).tab().list.bounds_for_item(cell).unwrap();
    let position = point(bounds.center().x, bounds.top() + px(69.));
    w.dispatch_event(
        MouseMoveEvent {
            position,
            ..Default::default()
        }
        .to_platform_input(),
        cx,
    );
    w.dispatch_event(
        MouseDownEvent {
            position,
            button: MouseButton::Left,
            click_count: count,
            ..Default::default()
        }
        .to_platform_input(),
        cx,
    );
    w.dispatch_event(
        MouseUpEvent {
            position,
            button: MouseButton::Left,
            click_count: count,
            ..Default::default()
        }
        .to_platform_input(),
        cx,
    );
}
async fn key(k: &'static str, cx: &mut AsyncWindowContext) {
    cx.update(|w, cx| {
        w.dispatch_keystroke(Keystroke::parse(k).unwrap(), cx);
    })
    .unwrap();
    cx.background_executor()
        .timer(Duration::from_millis(155))
        .await;
}
pub fn start(view: Entity<Axon>, w: &mut Window, cx: &mut App) {
    w.spawn(cx, async move |cx| exercise(view, cx).await)
        .detach();
}
async fn exercise(view: Entity<Axon>, cx: &mut AsyncWindowContext) {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("editing.ipynb");
    let delay = |ms| Duration::from_millis(ms);
    let mut b = Book::default();
    b.cells = vec![
        Cell::new("code", "x = 14"),
        Cell::new("markdown", "# Training notes\n\n**Loss** and gradients."),
        Cell::new("code", "y = 23"),
    ];
    fs::write(&path, b.encode(false).unwrap()).unwrap();
    cx.background_executor().timer(delay(550)).await;
    cx.update(|_, cx| view.update(cx, |s, cx| s.open(path.clone(), cx)))
        .unwrap();
    cx.background_executor().timer(delay(500)).await;
    cx.update(|w, cx| {
        click(&view, w, cx, 0, 1);
    })
    .unwrap();
    cx.background_executor().timer(delay(230)).await;
    key("x", cx).await;
    cx.update(|w, cx| {
        let t = view.read(cx).tab();
        assert!(
            t.editing
                && t.editors[&t.book.cells[0].key]
                    .focus_handle(cx)
                    .is_focused(w)
        );
        assert_eq!(t.book.cells[0].source(), "x = 14x");
        w.on_next_frame(|_, _| eprintln!("EDIT CODE"));
    })
    .unwrap();
    cx.background_executor().timer(delay(1200)).await;
    for count in 1..=2 {
        cx.update(|w, cx| click(&view, w, cx, 1, count)).unwrap();
        cx.background_executor().timer(delay(120)).await;
    }
    cx.background_executor().timer(delay(240)).await;
    key("ctrl-end", cx).await;
    key("q", cx).await;
    let expected = "# Training notes\n\n**Loss** and gradients.q";
    cx.update(|w, cx| {
        let t = view.read(cx).tab();
        assert!(
            t.editing
                && t.current == 1
                && t.editors[&t.book.cells[1].key]
                    .focus_handle(cx)
                    .is_focused(w)
        );
        assert_eq!(t.book.cells[1].source(), expected);
    })
    .unwrap();
    key("ctrl-enter", cx).await;
    key("ctrl-s", cx).await;
    cx.background_executor().timer(delay(450)).await;
    cx.update(|w, cx| {
        let t = view.read(cx).tab();
        assert!(!t.editing && t.tx.is_none() && view.read(cx).focus.is_focused(w));
        assert_eq!(t.current, 1);
    })
    .unwrap();
    let (saved, _) = read_book(&path).unwrap();
    assert_eq!(saved.cells[0].source(), "x = 14x");
    assert_eq!(saved.cells[1].source(), expected);
    assert_eq!(saved.cells[2].source(), "y = 23");
    eprintln!("EDIT PREVIEW");
    cx.background_executor().timer(delay(1100)).await;
    key("enter", cx).await;
    key("shift-enter", cx).await;
    cx.update(|_, cx| {
        let t = view.read(cx).tab();
        assert!(!t.editing && t.current == 2 && t.tx.is_none());
        assert_eq!(t.book.cells[1].source(), expected);
    })
    .unwrap();
    key("b", cx).await;
    key("j", cx).await;
    cx.update(|_, cx| {
        let t = view.read(cx).tab();
        assert!(t.editing);
        assert_eq!(t.book.cells[3].source(), "j");
    })
    .unwrap();
    key("enter", cx).await;
    key("ctrl-shift-p", cx).await;
    key("escape", cx).await;
    key("k", cx).await;
    key("escape", cx).await;
    cx.update(|_, cx| {
        let t = view.read(cx).tab();
        assert!(!t.editing);
        assert_eq!(t.book.cells[3].source(), "j\nk");
    })
    .unwrap();
    if let Some(dir) = std::env::var_os("AXON_NOTEBOOK_FIXTURES") {
        let mut checked = 0;
        for file in fs::read_dir(&dir).unwrap() {
            let file = file.unwrap().path();
            if file.extension().is_some_and(|ext| ext == "ipynb") {
                let (book, bytes) = read_book(&file).unwrap();
                let before: V = serde_json::from_slice(&bytes).unwrap();
                let after: V = serde_json::from_slice(&book.encode(false).unwrap()).unwrap();
                assert!(before == after, "Round trip changed {}", file.display());
                checked += 1;
            }
        }
        eprintln!("EDIT round-tripped {checked} notebooks");
        for (name, index, tag) in [
            ("bengio_mlp", 0, "BENGIO"),
            ("linear_reg", 4, "LINEAR"),
            ("backprop", 4, "GRAD"),
            ("mlp_batchnorm_cleaned_observations", 14, "TABLE"),
        ] {
            let p = PathBuf::from(&dir).join(format!("{name}.ipynb"));
            if !p.exists() {
                continue;
            }
            let copy = tmp.path().join(p.file_name().unwrap());
            fs::copy(p, &copy).unwrap();
            let (b, bytes) = read_book(&copy).unwrap();
            let original = b.cells[index].source();
            cx.update(|w, cx| {
                view.update(cx, |s, cx| {
                    s.add(b, Some(copy), Some(bytes));
                    s.current().jump(index);
                    s.focus.focus(w, cx);
                    cx.notify();
                })
            })
            .unwrap();
            cx.background_executor().timer(delay(2100)).await;
            cx.update(|_, cx| {
                let t = view.read(cx).tab();
                let row = t.list.bounds_for_item(index).unwrap();
                assert!(
                    row.intersects(&t.list.viewport_bounds()),
                    "Missing row {tag}"
                );
                assert!(t.tx.is_none());
            })
            .unwrap();
            eprintln!("EDIT {tag}");
            cx.background_executor().timer(delay(1450)).await;
            key("enter", cx).await;
            key("ctrl-end", cx).await;
            key("x", cx).await;
            cx.update(|_, cx| {
                let t = view.read(cx).tab();
                assert!(
                    t.editing && t.book.cells[index].source() == format!("{original}x"),
                    "Typing failed in {tag}"
                );
            })
            .unwrap();
            key("ctrl-z", cx).await;
            key("escape", cx).await;
            cx.update(|_, cx| {
                let t = view.read(cx).tab();
                assert!(
                    !t.editing && t.book.cells[index].source() == original,
                    "Undo failed in {tag}"
                );
                assert!(t.tx.is_none());
            })
            .unwrap();
        }
    }
    cx.update(|w, cx| view.update(cx, |s, cx| s.action("Settings", w, cx)))
        .unwrap();
    cx.background_executor().timer(delay(520)).await;
    eprintln!("EDIT SETTINGS");
    cx.background_executor().timer(delay(1400)).await;
    cx.update(|w, cx| {
        view.update(cx, |s, cx| {
            assert_eq!(theme::palette().name, "Ayu Dark");
            s.action("Color theme", w, cx);
            s.submit(Some("Nord".into()), w, cx);
            assert!(s.prefs.is_some());
            assert_eq!(theme::palette().name, "Nord");
        })
    })
    .unwrap();
    cx.background_executor().timer(delay(400)).await;
    eprintln!("EDIT NORD");
    cx.background_executor().timer(delay(1150)).await;
    key("ctrl-f", cx).await;
    for k in ["s", "h", "e", "l", "l"] {
        key(k, cx).await;
    }
    cx.update(|_, cx| assert_eq!(view.read(cx).prefs.as_ref().unwrap().page, 3))
        .unwrap();
    key("escape", cx).await;
    cx.update(|_, cx| assert!(view.read(cx).prefs.is_some()))
        .unwrap();
    key("escape", cx).await;
    cx.update(|_, cx| {
        assert!(view.read(cx).prefs.is_none());
        assert_eq!(theme::palette().name, "Ayu Dark");
        assert_eq!(Settings::load().theme, "Ayu Dark");
        eprintln!("AXON EDIT PASS");
        cx.quit()
    })
    .unwrap()
}
