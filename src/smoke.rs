//! Explicit development test on a fresh in-memory tab. Never run a supplied notebook.
use super::*;
pub fn start(view: Entity<Axon>, w: &mut Window, cx: &mut App) {
    w.spawn(cx, async move |cx| {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("verified.ipynb");
        cx.background_executor()
            .timer(Duration::from_millis(900))
            .await;
        cx.update(|w, cx| {
            view.update(cx, |s, cx| {
                s.action("New", w, cx);
                s.current().path = Some(path.clone());
                s.focus.focus(w, cx)
            })
        })
        .unwrap();
        for key in ["enter", "4", "2", "ctrl-enter"] {
            cx.background_executor()
                .timer(Duration::from_millis(200))
                .await;
            cx.update(|w, cx| {
                w.dispatch_keystroke(Keystroke::parse(key).unwrap(), cx);
            })
            .unwrap();
        }
        for stage in 0..5 {
            let mut passed = false;
            for _ in 0..160 {
                cx.background_executor()
                    .timer(Duration::from_millis(200))
                    .await;
                passed = cx
                    .update(|_, cx| {
                        let t = view.read(cx).tab();
                        match stage {
                            0 => t.book.cells[0]
                                .outputs()
                                .first()
                                .is_some_and(|o| lines(&o["data"]["text/plain"]) == "42"),
                            1 => !t.lens.trace.is_empty() && t.state == "Idle",
                            2 => t.lens.object["shape"] == json!([30, 100]),
                            3 => {
                                t.book
                                    .cells
                                    .last()
                                    .unwrap()
                                    .outputs()
                                    .iter()
                                    .any(|o| o["data"]["image/png"].is_string())
                                    && t.state == "Idle"
                            }
                            _ => !t.dirty && !t.saving && path.is_file(),
                        }
                    })
                    .unwrap();
                if passed {
                    break;
                }
            }
            cx.update(|w, cx| {
                view.update(cx, |s, cx| {
                    let t = s.current();
                    assert!(
                        passed,
                        "stage {stage} failed, first source {:?}, {}, state {}",
                        t.book.cells[0].source(),
                        t.title(),
                        t.state
                    );
                    eprintln!("AXON SMOKE stage {stage} passed, kernel {}", t.pid);
                    match stage {
                        0 => {
                            let b =
                                Book::parse(include_bytes!("../examples/makemore.ipynb")).unwrap();
                            t.book.cells.push(b.cells[1].clone());
                            t.refresh();
                            t.jump(1);
                            s.action("Visualize", w, cx);
                        }
                        1 => {
                            assert_eq!(
                                t.lens
                                    .trace
                                    .iter()
                                    .filter(|e| e["phase"] == "update")
                                    .count(),
                                5
                            );
                            t.lens.step =
                                t.lens.trace.iter().position(|e| e["op"] == "mm").unwrap();
                            t.lens.page = 2;
                        }
                        2 => {
                            t.book.cells.push(Cell::new(
                                "code",
                                "import matplotlib.pyplot as plt\nplt.plot([0,1])\nplt.show()",
                            ));
                            t.refresh();
                            t.jump(2);
                            s.action("Run", w, cx)
                        }
                        3 => s.action("Save", w, cx),
                        _ => {
                            let (b, _) = read_book(&path).unwrap();
                            assert_eq!(b.cells.len(), 3);
                            assert_eq!(b.cells[0].source(), "42");
                            assert!(
                                b.cells[2]
                                    .outputs()
                                    .iter()
                                    .any(|o| o["data"]["image/png"].is_string())
                            );
                            t.tx = None;
                        }
                    }
                    cx.notify()
                })
            })
            .unwrap();
            if stage == 1 {
                cx.background_executor().timer(Duration::from_secs(3)).await;
                cx.update(|_, cx| {
                    view.update(cx, |s, cx| {
                        s.side = 3;
                        s.send(json!({"cmd":"inspect","name":"W1","grad":true}), cx)
                    })
                })
                .unwrap()
            }
            if stage == 2 {
                cx.background_executor().timer(Duration::from_secs(2)).await
            }
        }
        cx.background_executor().timer(Duration::from_secs(2)).await;
        let _ = cx.update(|_, cx| {
            eprintln!("AXON UI PASS");
            cx.quit()
        });
    })
    .detach()
}
