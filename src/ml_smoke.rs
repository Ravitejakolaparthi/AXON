//! Exercise the ML panel against an isolated, in-memory notebook.
use super::*;

pub fn start(view: Entity<Axon>, w: &mut Window, cx: &mut App) {
    w.spawn(cx, async move |cx| {
        cx.background_executor()
            .timer(Duration::from_millis(700))
            .await;
        cx.update(|w, cx| {
            view.update(cx, |s, cx| {
                s.action("New", w, cx);
                let t = s.current();
                t.book.cells[0] = Cell::new(
                    "code",
                    r#"import numpy as np
from sklearn.datasets import load_iris
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

X, y = load_iris(return_X_y=True)
pipe = make_pipeline(StandardScaler(), LogisticRegression())
search = GridSearchCV(pipe, {"standardscaler__with_std": [True, False]}, cv=3)
search.fit(X, y)
model = search.best_estimator_
pred = model.predict(X)
binary = (y == 2).astype(int)
prob = model.predict_proba(X)[:, 2]"#,
                );
                t.refresh();
                t.lens.page = 5;
                s.right = true;
                s.side = 0;
                s.action("Run", w, cx);
            })
        })
        .unwrap();
        // The title switch should round-trip without running the cell again.
        for expected in [6, 5, 6] {
            cx.background_executor()
                .timer(Duration::from_millis(350))
                .await;
            cx.update(|w, cx| {
                let width = f32::from(w.viewport_size().width);
                let left = width - 8. - view.read(cx).lens_width(width);
                crate::edit_smoke::click_at(point(px(left + 65.), px(61.)), 1, w, cx);
            })
            .unwrap();
            cx.background_executor()
                .timer(Duration::from_millis(200))
                .await;
            cx.update(|_, cx| assert_eq!(view.read(cx).tab().lens.page, expected))
                .unwrap();
        }
        for stage in 0..9 {
            let mut ready = false;
            for _ in 0..150 {
                cx.background_executor()
                    .timer(Duration::from_millis(200))
                    .await;
                ready = cx
                    .update(|_, cx| {
                        let t = view.read(cx).tab();
                        let o = &t.lens.ml;
                        assert!(o["error"].is_null(), "{o}");
                        match stage {
                            0 => {
                                t.state == "Idle"
                                    && t.lens
                                        .vars
                                        .iter()
                                        .any(|v| v["name"] == "model" && v["ml_kind"] == "model")
                            }
                            1 => o["type"] == "Pipeline" && o["steps"][1]["inputs"] == 4,
                            2 => {
                                o["type"] == "LogisticRegression"
                                    && o["vectors"][0]["values"].is_array()
                            }
                            3 => o["ml"] == "array" && o["columns"][3]["hist"].is_array(),
                            4 => o["search"]["checked"] == 2,
                            5 => o["matrix"].is_array() && o["cell"].is_null(),
                            6 => o["cell"] == json!([0, 0]) && o["examples"][0]["values"][0] == 5.1,
                            7 => o["threshold"] == 50,
                            _ => o["metrics"]["RMSE"].is_number(),
                        }
                    })
                    .unwrap();
                if ready {
                    break;
                }
            }
            assert!(ready, "ML smoke stage {stage} timed out");
            eprintln!("AXON ML stage {stage}");
            cx.background_executor()
                .timer(Duration::from_millis(1100))
                .await;
            cx.update(|w, cx| {
                if matches!(stage, 1 | 5) {
                    let width = f32::from(w.viewport_size().width);
                    let left = width - 8. - view.read(cx).lens_width(width);
                    let (x, y) = if stage == 1 {
                        (110., 284.)
                    } else {
                        (110., 398.)
                    };
                    crate::edit_smoke::click_at(point(px(left + x), px(y)), 1, w, cx);
                    return;
                }
                view.update(cx, |s, cx| {
                    let t = s.tab();
                    assert_eq!(t.lens.page, 6);
                    assert_eq!(t.book.cells[0].data["execution_count"], 1);
                    match stage {
                        0 => s.send(json!({"cmd":"inspect","name":"model"}), cx),
                        2 | 3 | 4 | 6 | 7 => {
                            let (cmd, names) = match stage {
                                2 => ("ML inspector", "X"),
                                3 => ("ML inspector", "search"),
                                4 => ("Evaluate classification", "y pred X"),
                                6 => ("Evaluate probabilities", "binary prob X"),
                                _ => ("Evaluate regression", "binary prob X"),
                            };
                            s.action(cmd, w, cx);
                            s.submit(Some(names.into()), w, cx)
                        }
                        _ => {
                            s.current().tx = None;
                            s.action("Open ML example", w, cx);
                            assert_eq!(s.tab().book.cells.len(), 8);
                            assert_eq!(s.tab().lens.page, 6);
                            assert!(s.tab().book.cells.iter().all(|c| c.outputs().is_empty()));
                        }
                    }
                })
            })
            .unwrap();
        }
        cx.background_executor().timer(Duration::from_secs(1)).await;
        cx.update(|_, cx| {
            assert!(view.read(cx).tab().tx.is_none());
            eprintln!("AXON ML PASS");
            cx.quit()
        })
        .unwrap()
    })
    .detach();
}
