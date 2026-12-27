use super::{
    Arc, Book, Cell, Filters, HashMap, LIMIT, Path, PathBuf, Paths, files, find_in_book, fs,
    workspace,
};

#[test]
fn repeated_unicode_matches_keep_cell_and_byte_ranges() {
    let line = format!("{}🔥 loss LOSS", "β".repeat(180));
    let source = format!("first\n{line}");
    let mut book = Book::default();
    book.cells.push(Cell::new("code", &source));
    let mut items = vec![];
    let token = Arc::new(());
    assert!(find_in_book(
        &mut items,
        Path::new("work.ipynb"),
        "work.ipynb",
        &book,
        &Filters::default().compile("loss").unwrap(),
        &Arc::downgrade(&token),
    ));
    assert_eq!(items.len(), 2);
    for (i, hit) in items.iter().enumerate() {
        let loc = hit.location.as_ref().unwrap();
        assert_eq!(loc.cell, 1);
        assert_eq!(loc.position, format!("Cell 2  ·  2:{}", 183 + 5 * i));
        assert_eq!(&source[loc.range.clone()], ["loss", "LOSS"][i]);
        assert_eq!(hit.preview[hit.highlights[0].clone()], loc.text);
        assert!(hit.preview.starts_with('…'));
    }
}

#[test]
fn filters_escape_literals_and_validate_patterns() {
    let mut f = Filters::default();
    assert!(!f.compile("a.b").unwrap().is_match("acb"));
    f.word = true;
    let word = f.compile("loss").unwrap();
    assert!(word.is_match("Loss()"));
    assert!(!word.is_match("losses loss_fn"));
    f.case = true;
    assert!(!f.compile("loss").unwrap().is_match("LOSS"));
    f.regex = true;
    assert!(f.compile("[").is_err());
    let pattern = f.compile("loss|score[0-9]").unwrap();
    assert!(pattern.is_match("score2"));
    assert!(!pattern.is_match("gloss score25"));
}

#[test]
fn workspace_uses_open_sources_and_respects_exclusions_and_limit() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let file = root.join("train.py");
    fs::write(&file, "old text").unwrap();
    fs::write(root.join(".private"), "loss").unwrap();
    fs::create_dir(root.join("target")).unwrap();
    fs::write(root.join("target/ignored.py"), "loss").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&file, root.join("link.py")).unwrap();
    let roots = [root.to_owned()];
    let pattern = Filters::default().compile("LOSS").unwrap();
    let token = Arc::new(());
    let run = |open: &HashMap<PathBuf, Book>| {
        workspace(&roots, false, open, &pattern, &Arc::downgrade(&token))
    };
    assert!(run(&HashMap::new()).items.is_empty());
    let (mut book, _) = files::read_document(&file).unwrap();
    book.cells[0].set("loss");
    let mut open = HashMap::from([(file.clone(), book)]);
    assert_eq!(run(&open).items.len(), 1);
    open.get_mut(&file).unwrap().cells[0].set(&"loss ".repeat(LIMIT + 1));
    let capped = run(&open);
    assert!(capped.limited);
    assert_eq!(capped.items.len(), LIMIT);
    assert!(capped.items.iter().all(|hit| hit.path == file));
}

#[test]
fn quick_open_ranks_names_and_recent_paths_and_marks_fuzzy_hits() {
    let paths = Paths {
        entries: [
            "bigram.ipynb",
            "other/bigram.ipynb",
            "bigram.ipynb.py",
            "bigram.ipynb/a.py",
        ]
        .map(|label| (PathBuf::from(label), label.to_owned()))
        .into(),
        limited: false,
    };
    let recent = [PathBuf::from("other/bigram.ipynb")];
    let hits = paths.filter("BIGRAM.IPYNB", &recent).items;
    assert_eq!(hits[0].path, recent[0]);
    assert_eq!(hits[1].label, "bigram.ipynb");
    assert_eq!(hits[2].label, "bigram.ipynb.py");
    let first = &paths.filter("bgrm", &[]).items[0];
    let marked: String = first
        .highlights
        .iter()
        .map(|r| &first.preview[r.clone()])
        .collect();
    assert_eq!(marked, "bgrm");
}
