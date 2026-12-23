//! Exercise the workspace against temporary files and an isolated AXON_HOME.
use super::*;
fn key(binding: &'static str, w: &mut Window, cx: &mut App) {
    w.dispatch_keystroke(Keystroke::parse(binding).unwrap(), cx);
}
pub fn start(view: Entity<Axon>, w: &mut Window, cx: &mut App) {
    w.spawn(cx, async move |cx| exercise(view, cx).await)
        .detach();
}

async fn exercise(view: Entity<Axon>, cx: &mut AsyncWindowContext) {
    if let Some(path) = std::env::var_os("AXON_CHOOSER_DIR") {
        let path = PathBuf::from(path);
        let wait = Duration::from_millis(800);
        cx.background_executor().timer(wait).await;
        for binding in ["ctrl-k", "ctrl-o"] {
            cx.update(|w, cx| key(binding, w, cx)).unwrap();
            cx.background_executor().timer(wait).await;
        }
        cx.update(|w, cx| {
            assert_eq!(view.read(cx).dir, path);
            key("ctrl-o", w, cx);
        })
        .unwrap();
        cx.background_executor().timer(wait).await;
        cx.update(|_, cx| {
            assert_eq!(view.read(cx).tab().path, Some(path.join("README.md")));
            eprintln!("AXON CHOOSER PASS");
            cx.quit();
        })
        .unwrap();
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("neural-lab");
    let studies = root.join("notebooks");
    let models = root.join("models");
    fs::create_dir_all(&studies).unwrap();
    fs::create_dir(&models).unwrap();
    fs::create_dir(root.join("data")).unwrap();
    fs::write(
        studies.join("bigram.ipynb"),
        include_bytes!("../../examples/bigram.ipynb"),
    )
    .unwrap();
    fs::write(
        studies.join("attention.ipynb"),
        include_bytes!("../../examples/transformer.ipynb"),
    )
    .unwrap();
    fs::write(root.join("README.md"), "# Neural lab").unwrap();
    fs::write(root.join("config.toml"), "seed = 42").unwrap();
    let file = models.join("model.py");
    fs::write(&file,"import torch\n\nclass Classifier(torch.nn.Module):\n    def forward(self, x):\n        return torch.softmax(x, dim=-1)\n").unwrap();
    let wait = |ms| Duration::from_millis(ms);
    cx.background_executor().timer(wait(650)).await;
    cx.update(|w, cx| {
        view.update(cx, |s, cx| {
            s.action("Folder path", w, cx);
            s.submit(Some(root.display().to_string()), w, cx);
            assert_eq!(s.dir, root);
            s.project.expanded.insert(studies.clone());
            s.open(studies.join("bigram.ipynb"), cx);
        })
    })
    .unwrap();
    cx.background_executor().timer(wait(650)).await;
    cx.update(|w, cx| {
        assert_eq!(view.read(cx).tab().title(), "bigram.ipynb");
        key("ctrl-shift-e", w, cx);
        assert!(view.read(cx).project.focus.is_focused(w));
        key("home", w, cx);
        key("down", w, cx);
        key("down", w, cx);
        assert_eq!(view.read(cx).project.selected, models);
        key("right", w, cx);
    })
    .unwrap();
    cx.background_executor().timer(wait(400)).await;
    cx.update(|w, cx| {
        key("down", w, cx);
        key("enter", w, cx);
        assert_eq!(view.read(cx).project.selected, file);
    })
    .unwrap();
    cx.background_executor().timer(wait(550)).await;
    cx.update(|w, cx| {
        assert_eq!(view.read(cx).tab().title(), "model.py");
        w.on_next_frame(|_, _| eprintln!("PROJECT TEXT"));
    })
    .unwrap();
    for binding in ["ctrl-end", "enter", "x", "ctrl-s"] {
        cx.update(|w, cx| key(binding, w, cx)).unwrap();
        cx.background_executor().timer(wait(200)).await;
    }
    cx.background_executor().timer(wait(600)).await;
    cx.update(|w, cx| {
        let saved = fs::read_to_string(&file).unwrap();
        assert!(
            saved.contains("import torch") && saved.trim_end().ends_with('x'),
            "{saved} editor {:?}",
            view.read(cx).tab().book.cells[0].source()
        );
        key("ctrl-shift-e", w, cx);
        key("f2", w, cx);
        view.update(cx, |s, cx| {
            assert_eq!(s.dialog.as_ref().unwrap().kind, "Rename");
            s.submit(Some("network.py".into()), w, cx);
            assert_eq!(s.tab().title(), "network.py");
            assert!(!file.exists());
            s.project.selected = root.clone();
            s.action("New folder", w, cx);
            s.submit(Some("experiments".into()), w, cx);
            assert!(root.join("experiments").is_dir());
            s.action("New notebook", w, cx);
            s.submit(Some("loss".into()), w, cx);
            assert!(read_book(&root.join("experiments/loss.ipynb")).is_ok());
        });
    })
    .unwrap();
    cx.background_executor().timer(wait(450)).await;
    for binding in ["ctrl-p", "b", "g", "r", "m"] {
        cx.update(|w, cx| {
            key(binding, w, cx);
            assert_eq!(
                view.read(cx).dialog.as_ref().map(|d| d.kind.as_str()),
                Some("Quick open"),
                "after {binding}"
            );
        })
        .unwrap();
        cx.background_executor().timer(wait(120)).await;
    }
    cx.background_executor().timer(wait(450)).await;
    cx.update(|w, cx| {
        assert_eq!(
            view.read(cx).choices(cx).first().map(String::as_str),
            Some("notebooks/bigram.ipynb")
        );
        key("enter", w, cx);
        assert_eq!(view.read(cx).tab().title(), "bigram.ipynb");
        key("ctrl-shift-f", w, cx);
        view.update(cx, |s, cx| s.submit(Some("softmax".into()), w, cx));
    })
    .unwrap();
    cx.background_executor().timer(wait(450)).await;
    cx.update(|w, cx| {
        view.update(cx, |s, cx| {
            let result = s
                .choices(cx)
                .into_iter()
                .find(|x| x.contains("network.py"))
                .unwrap();
            s.submit(Some(result), w, cx);
        });
    })
    .unwrap();
    cx.background_executor().timer(wait(450)).await;
    cx.update(|w, cx| {
        let t = view.read(cx).tab();
        assert_eq!(t.title(), "network.py");
        assert_eq!(
            t.editors[&t.book.cells[0].key]
                .read(cx)
                .selected_text()
                .to_string(),
            "softmax"
        );
        key("ctrl-tab", w, cx);
        key("ctrl-tab", w, cx);
        assert_eq!(view.read(cx).tab().title(), "bigram.ipynb");
        w.on_next_frame(|_, _| eprintln!("PROJECT TREE"));
    })
    .unwrap();
    cx.background_executor().timer(wait(2300)).await;
    cx.update(|w, cx| {
        key("ctrl-,", w, cx);
        assert!(view.read(cx).prefs.is_some());
        w.on_next_frame(|_, _| eprintln!("PROJECT SETTINGS"));
    })
    .unwrap();
    cx.background_executor().timer(wait(2600)).await;
    for _ in 0..5 {
        cx.update(|w, cx| key("down", w, cx)).unwrap();
        cx.background_executor().timer(wait(190)).await;
    }
    cx.update(|w, cx| {
        let initial = view.read(cx).settings.font_size;
        view.update(cx, |s, cx| s.adjust("Font size", 1, w, cx));
        key("escape", w, cx);
        assert_eq!(view.read(cx).settings.font_size, initial);
        key("ctrl-k", w, cx);
        key("ctrl-s", w, cx);
        assert!(view.read(cx).prefs.is_some());
        view.update(cx, |s, cx| {
            s.adjust("Font size", 1, w, cx);
            s.finish_settings("Apply", w, cx);
            assert_eq!(Settings::load().font_size, initial + 1.);
            s.adjust("Font size", 1, w, cx);
            s.finish_settings("Cancel", w, cx);
            assert_eq!(s.settings.font_size, initial + 1.);
            s.persist();
            assert_eq!(Session::load().roots, vec![root.clone()]);
            s.project.menu = Some(point(px(145.), px(230.)));
            cx.notify();
        });
    })
    .unwrap();
    cx.background_executor().timer(wait(750)).await;
    cx.update(|w, cx| {
        key("escape", w, cx);
        assert!(view.read(cx).project.menu.is_none());
        view.update(cx, |s, cx| {
            let extra = tmp.path().join("shared");
            fs::create_dir(&extra).unwrap();
            s.set_folder(extra.clone(), true, cx);
            assert_eq!(s.project.roots.len(), 2);
            s.project.selected = root.join("config.toml");
            s.action("Copy", w, cx);
            s.project.selected = extra;
            s.action("Paste", w, cx);
        });
    })
    .unwrap();
    cx.background_executor().timer(wait(500)).await;
    cx.update(|w, cx| {
        view.update(cx, |s, cx| {
            let extra = tmp.path().join("shared");
            assert_eq!(
                fs::read_to_string(extra.join("config.toml")).unwrap(),
                "seed = 42"
            );
            s.project.selected = extra.join("config.toml");
            s.action("Cut", w, cx);
            s.project.selected = models.clone();
            s.action("Paste", w, cx);
            assert!(models.join("config.toml").exists());
            assert!(!extra.join("config.toml").exists());
            let copy = models.join("config.toml");
            s.project.selected = copy.clone();
            s.action("Move to Trash", w, cx);
            s.submit(None, w, cx);
            assert!(copy.exists(), "confirmation must default to Cancel");
            if std::env::var_os("AXON_TEST_TRASH").is_some() {
                s.action("Move to Trash", w, cx);
                s.submit(Some("Move to Trash".into()), w, cx);
                assert!(!copy.exists(), "{}", s.message);
                assert!(root.join("config.toml").exists());
                eprintln!("AXON TRASH PASS");
            }
            s.project.selected = extra;
            s.action("Remove folder from workspace", w, cx);
            assert_eq!(s.project.roots, vec![root]);
        });
        eprintln!("AXON PROJECT PASS");
        cx.quit();
    })
    .unwrap();
}
