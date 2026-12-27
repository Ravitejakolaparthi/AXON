//! Per-tab measurements. Only an explicit save writes a run to AXON's profile.
use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const FIELDS: [(&str, &str, &str); 4] = [
    (
        "Objective direction",
        "objective",
        "min cost   or   max reward",
    ),
    (
        "Prediction shape",
        "prediction",
        "output axis [shape]   e.g. scores -1 * 10",
    ),
    (
        "Optimizer scope",
        "ownership",
        "optimizer name then module or parameter paths",
    ),
    (
        "Training curves",
        "curves",
        "min train_loss val_loss   or   max train_f1 val_f1",
    ),
];

#[derive(Default)]
pub struct Study {
    pub intent: BTreeMap<String, String>,
    pub evidence: Vec<String>,
    pub active: Run,
    pub baseline: Option<(String, Run)>,
    pub audit: V,
    pub registered: u64,
    pub guards: BTreeMap<String, Vec<String>>,
    pub checks: BTreeMap<String, V>,
    pub history: V,
    pub section: usize,
    pub focus: String,
    pub cursor: Option<usize>,
    pub feedback: String,
}

#[derive(Default, Serialize, Deserialize, Clone)]
pub struct Run {
    pub captures: Vec<Capture>,
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Capture {
    pub cell: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub record: Option<String>,
    pub metrics: BTreeMap<String, f64>,
    pub steps: Vec<Step>,
    pub intent: BTreeMap<String, String>,
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Step {
    pub optimizer: String,
    pub groups: Vec<Group>,
    pub event: usize,
    #[serde(default)]
    pub targets: Vec<Target>,
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Target {
    pub name: String,
    pub value: f64,
}
#[derive(Serialize, Deserialize, Clone)]
pub struct Group {
    pub index: usize,
    pub lr: Option<f64>,
    pub maximize: bool,
    pub params: BTreeMap<String, Stats>,
}
#[derive(Serialize, Deserialize, Clone, Default)]
pub struct Stats {
    pub state: String,
    pub norm: Option<f64>,
    pub p95: Option<f64>,
    pub median: Option<f64>,
    pub zeros: Option<f64>,
}

impl Run {
    pub fn targets(&self) -> BTreeMap<String, Vec<f64>> {
        let mut result: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for (_, s) in self.steps() {
            for t in &s.targets {
                result.entry(t.name.clone()).or_default().push(t.value)
            }
        }
        result
    }
    pub fn readings(&self, name: &str) -> Vec<f64> {
        self.captures
            .iter()
            .filter_map(|c| c.metrics.get(name).copied())
            .collect()
    }
    pub fn steps(&self) -> Vec<(usize, &Step)> {
        self.captures
            .iter()
            .enumerate()
            .flat_map(|(i, c)| c.steps.iter().map(move |s| (i, s)))
            .collect()
    }
    pub fn gradients(&self) -> BTreeMap<String, Vec<(usize, &Stats)>> {
        let mut result: BTreeMap<String, Vec<_>> = BTreeMap::new();
        for (i, (_, step)) in self.steps().iter().enumerate() {
            for g in &step.groups {
                for (name, stats) in &g.params {
                    result
                        .entry(format!("{} / {}", step.optimizer, name))
                        .or_default()
                        .push((i, stats));
                }
            }
        }
        result
    }
    pub fn pairs(&self, train: &str, valid: &str) -> Vec<(usize, f64, f64)> {
        self.captures
            .iter()
            .enumerate()
            .filter_map(|(i, c)| Some((i, *c.metrics.get(train)?, *c.metrics.get(valid)?)))
            .collect()
    }
}

/// Positive gap means validation is weaker, for either score convention.
pub fn gap(pairs: &[(usize, f64, f64)], minimize: bool) -> Option<(usize, f64, bool)> {
    let &(index, train, valid) = pairs.last()?;
    let sign = if minimize { 1. } else { -1. };
    let diverging = pairs.len() >= 3
        && pairs[pairs.len() - 3..]
            .windows(2)
            .all(|w| sign * (w[1].1 - w[0].1) < 0. && sign * (w[1].2 - w[0].2) > 0.);
    Some((index, sign * (valid - train), diverging))
}

pub fn shift(samples: &[(usize, &Stats)]) -> Option<String> {
    let (_, latest) = samples.last()?;
    let mut prior = samples
        .iter()
        .rev()
        .skip(1)
        .take(20)
        .filter_map(|(_, v)| v.norm)
        .collect::<Vec<_>>();
    if prior.len() < 3 {
        return None;
    }
    prior.sort_by(f64::total_cmp);
    let middle = prior[prior.len() / 2] * 0.5 + prior[(prior.len() - 1) / 2] * 0.5;
    match latest.norm {
        None if middle > 0. => Some(format!("Now {} · previously {middle:.2e}", latest.state)),
        Some(0.) if middle > 0. => Some("Dropped to zero".into()),
        Some(n) if middle > 0. && !(0.1..=10.).contains(&(n / middle)) => {
            Some(format!("{:.2e}× recent median", n / middle))
        }
        _ => None,
    }
}

impl Study {
    pub fn record(&mut self, key: &str, data: &mut V) {
        self.feedback.clear();
        self.evidence = serde_json::from_value(data["evidence"].take()).unwrap_or_default();
        if data["failure"].is_string() {
            return;
        }
        let metrics = data["metrics"]
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(name, value)| Some((name.clone(), value.as_f64()?)))
            .collect();
        let steps = serde_json::from_value(data["steps"].take()).unwrap_or_default();
        self.active.captures.push(Capture {
            cell: key.to_string(),
            record: None,
            metrics,
            steps,
            intent: serde_json::from_value(data["intent"].take()).unwrap_or_default(),
        });
        self.cursor = None;
    }
    fn set(&mut self, key: &str, value: &str) -> anyhow::Result<()> {
        let fields = value.split_whitespace().collect::<Vec<_>>();
        if fields.is_empty() {
            self.intent.remove(key);
            return Ok(());
        }
        let ident = |s: &str| {
            s.chars()
                .next()
                .is_some_and(|c| c == '_' || c.is_alphabetic())
                && s.chars().all(|c| c == '_' || c.is_alphanumeric())
        };
        let valid = match (key, fields.as_slice()) {
            ("objective", ["min" | "max", n]) => ident(n),
            ("curves", ["min" | "max", a, b]) => ident(a) && ident(b) && a != b,
            ("prediction", [n, axis, dims @ ..]) => {
                ident(n)
                    && (*axis == "*" || axis.parse::<i32>().is_ok())
                    && dims.iter().all(|d| *d == "*" || d.parse::<usize>().is_ok())
            }
            ("ownership", [owner, paths @ ..]) => {
                ident(owner)
                    && !paths.is_empty()
                    && paths.iter().all(|p| {
                        p.split('.')
                            .all(|part| ident(part) || part.parse::<usize>().is_ok())
                    })
            }
            _ => false,
        };
        anyhow::ensure!(
            valid,
            "Use the format shown in the prompt. Clear the field to remove it."
        );
        self.intent.insert(key.into(), fields.join(" "));
        Ok(())
    }
}

fn run_dir() -> PathBuf {
    home().join("lens-runs")
}
fn run_path(dir: &Path, name: &str) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        !name.is_empty()
            && name.len() <= 96
            && name
                .chars()
                .all(|c| c.is_alphanumeric() || " _-".contains(c)),
        "Use a short run name with letters, digits, spaces, _ or -"
    );
    Ok(dir.join(format!("{name}.json")))
}

impl Axon {
    pub fn training_command(&mut self, cmd: &str, w: &mut Window, cx: &mut Context<Self>) {
        self.right = true;
        self.zen = false;
        let busy = self.tab().inflight.is_some();
        let cell = self
            .tab()
            .book
            .cells
            .get(self.tab().current)
            .filter(|c| c.kind() == "code")
            .map(|c| c.key.clone());
        let l = &mut self.current().lens;
        l.page = 4;
        l.playing = false;
        let study = &mut l.study;
        study.feedback.clear();
        if let Some((_, key, _)) = FIELDS.iter().find(|f| f.0 == cmd) {
            study.section = 0;
            let value = study.intent.get(*key).cloned().unwrap_or_default();
            self.prompt(cmd, vec![], &value, w, cx);
        } else {
            match cmd {
                "Guard training cell" | "Remove pre-flight" => {
                    study.section = 3;
                    let Some(key) = cell else {
                        study.feedback = "Select a training code cell.".into();
                        return;
                    };
                    if busy {
                        study.feedback = "Wait for execution to finish.".into();
                        return;
                    }
                    if cmd == "Remove pre-flight" {
                        study.guards.remove(&key);
                        study.checks.remove(&key);
                    } else {
                        let value = study
                            .guards
                            .get(&key)
                            .map(|n| n.join(" "))
                            .unwrap_or_default();
                        // A deferred type preview from another cell can cover the dialog.
                        for editor in self.tab().editors.values() {
                            editor.update(cx, |e, cx| e.clear_hover_state(cx));
                        }
                        self.prompt(cmd, vec![], &value, w, cx);
                        self.focus.focus(w, cx);
                        if self.tab().pid != 0 && self.tab().state == "Idle" {
                            self.send(json!({"cmd":"variables"}), cx);
                        }
                    }
                }
                "Run history" => {
                    study.section = 2;
                    let mut files = fs::read_dir(home().join("run-history"))
                        .into_iter()
                        .flatten()
                        .flatten()
                        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
                        .filter_map(|e| e.file_name().into_string().ok())
                        .filter(|n| n.ends_with(".json"))
                        .collect::<Vec<_>>();
                    files.sort_unstable_by(|a, b| b.cmp(a));
                    if files.is_empty() {
                        study.feedback = "No saved executions yet.".into();
                    } else {
                        self.prompt(cmd, files, "", w, cx);
                    }
                }
                "Audit dataset" | "Register dataset" => {
                    study.section = 3;
                    self.prompt(cmd, vec![], "", w, cx);
                }
                "Training intent" => study.section = 0,
                "Start new run" => {
                    study.section = 2;
                    if busy {
                        study.feedback = "Wait for the running cell to finish.".into();
                    } else if !study.active.captures.is_empty() {
                        study.baseline =
                            Some(("Previous run".into(), std::mem::take(&mut study.active)));
                        study.cursor = None;
                        study.evidence.clear();
                        l.trends.clear();
                        l.previous.clear();
                        l.findings = V::Null;
                        l.measures = V::Null;
                        l.parameters.clear();
                        l.notice.clear();
                        l.failure.clear();
                        l.recording_source.clear();
                        l.mode.clear();
                        l.trace.clear();
                        l.links = Default::default();
                        l.recording_key.clear();
                        l.step_to(0);
                        l.revision += 1;
                    }
                }
                "Load baseline" => {
                    study.section = 2;
                    let options = fs::read_dir(run_dir())
                        .into_iter()
                        .flatten()
                        .flatten()
                        .map(|e| e.path())
                        .filter(|p| p.extension().is_some_and(|e| e == "json"))
                        .filter_map(|p| Some(p.file_stem()?.to_str()?.to_owned()))
                        .collect::<Vec<_>>();
                    if options.is_empty() {
                        study.feedback = "Save a named run first.".into()
                    } else {
                        self.prompt(cmd, options, "", w, cx)
                    }
                }
                "Save experiment" => {
                    study.section = 2;
                    if study.active.captures.is_empty() {
                        study.feedback = "Visualize or track a cell before saving.".into()
                    } else {
                        self.prompt(cmd, vec![], "", w, cx)
                    }
                }
                _ => {}
            }
        }
    }
    pub fn training_submit(
        &mut self,
        cmd: &str,
        value: &str,
        cx: &mut Context<Self>,
    ) -> anyhow::Result<()> {
        let t = self.current();
        let study = &mut t.lens.study;
        if let Some((_, key, _)) = FIELDS.iter().find(|f| f.0 == cmd) {
            study.set(key, value)?;
            study.feedback = "Updated. Use Visualize to check the next execution.".into();
        } else if matches!(
            cmd,
            "Audit dataset" | "Register dataset" | "Guard training cell"
        ) {
            anyhow::ensure!(
                t.inflight.is_none(),
                "Wait for the current execution to finish."
            );
            let names = value
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>();
            let action = match cmd {
                "Guard training cell" => {
                    anyhow::ensure!(
                        matches!(names.len(), 4 | 5),
                        "Enter model loss_fn X y [ids]."
                    );
                    let Some(cell) = t.book.cells.get(t.current).filter(|c| c.kind() == "code")
                    else {
                        anyhow::bail!("Choose a training cell.")
                    };
                    study.guards.insert(cell.key.clone(), names.clone());
                    study
                        .checks
                        .insert(cell.key.clone(), json!({"pending":true}));
                    "preflight"
                }
                "Register dataset" => {
                    anyhow::ensure!(
                        names.len() == 3,
                        "Enter original features, labels and sample IDs."
                    );
                    "register"
                }
                _ => {
                    anyhow::ensure!(
                        matches!(names.len(), 1..=4 | 6),
                        "Enter X, X y, or one or two sets of X y [ids]."
                    );
                    "audit"
                }
            };
            study.section = 3;
            if action != "preflight" {
                study.audit = json!({"pending":true});
            }
            self.send(json!({"cmd":action,"names":names}), cx)
        } else {
            let path = run_path(&run_dir(), value)?;
            if cmd == "Save experiment" {
                fs::create_dir_all(run_dir())?;
                axon_notebook::create_new(&path, &serde_json::to_vec(&study.active)?)?;
                study.feedback = format!("Saved {value} locally.")
            } else {
                let meta = fs::symlink_metadata(&path)?;
                anyhow::ensure!(meta.is_file(), "Choose a saved run.");
                let run: Run =
                    serde_json::from_reader(std::io::BufReader::new(fs::File::open(path)?))?;
                study.baseline = Some((value.into(), run));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Path, Run, Study, gap, json, run_path, shift};
    #[test]
    fn validates_fields_and_local_run_names() {
        let mut s = Study::default();
        for (k, v) in [
            ("objective", "max reward"),
            ("prediction", "scores -1 * 12"),
            ("ownership", "train encoder.0 head"),
            ("curves", "min err err_test"),
        ] {
            s.set(k, v).unwrap();
            assert_eq!(s.intent[k], v);
            s.set(k, "").unwrap();
            assert!(!s.intent.contains_key(k));
        }
        assert!(s.set("objective", "max f(x)").is_err());
        assert!(s.set("prediction", "a 0 -3").is_err());
        assert!(s.set("curves", "min a a").is_err());
        assert!(run_path(Path::new("runs"), "../elsewhere").is_err());
    }

    #[test]
    fn pair_only_simultaneous_observations() {
        let mut study = Study::default();
        for m in [json!({"a":3.0}), json!({"b":2.0}), json!({"a":1.0,"b":1.5})] {
            study.record("cell", &mut json!({"metrics":m}));
        }
        study.record(
            "cell",
            &mut json!({"failure":"interrupted","metrics":{"a":0,"b":0}}),
        );
        let run: Run = serde_json::from_slice(&serde_json::to_vec(&study.active).unwrap()).unwrap();
        assert_eq!(run.pairs("a", "b"), vec![(2, 1., 1.5)]);
        assert_eq!(run.readings("a"), vec![3., 1.]);
    }

    #[test]
    fn divergence_needs_two_intervals_and_correct_polarity() {
        let scores = [(1, 1., 1.), (3, 2., 0.), (4, 3., -1.)];
        assert_eq!(gap(&scores, false), Some((4, 4., true)));
        assert_eq!(gap(&scores, true), Some((4, -4., false)));
        assert_eq!(gap(&scores[..2], false), Some((3, 2., false)));
        assert_eq!(gap(&[], true), None);
    }

    #[test]
    fn history_separates_optimizers_and_detects_shifts() {
        let mut study = Study::default();
        for (optimizer, norm) in [("a", 3.), ("b", 2.), ("a", 4.), ("a", 5.), ("a", 0.)] {
            study.record("cell",&mut json!({"steps":[{"event":3,"optimizer":optimizer,"groups":[{"index":0,"maximize":false,"lr":0.01,"params":{"layer":{"norm":norm,"state":"seen"}}}]}]}));
        }
        let history = study.active.gradients();
        assert_eq!(history["b / layer"].len(), 1);
        assert!(shift(&history["a / layer"][..3]).is_none());
        assert_eq!(
            shift(&history["a / layer"]).as_deref(),
            Some("Dropped to zero")
        );
    }
}
