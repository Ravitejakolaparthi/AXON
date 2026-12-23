# Working on AXON

Keep native GPUI presentation in src, lossless notebook transformations in crates/notebook,
and kernel ownership and instrumentation in python. Pin GPUI with GPUI Kit and commit Cargo.lock.
Never run notebook content on open, evaluate automatic selections as expressions, trust rich
output, or retain live tensors in recordings. Use an isolated Python environment.
Check scripts/test.sh and cargo build --release before a release. Test real kernels and compare
instrumented gradients against plain PyTorch. Record measured results and gaps in PROGRESS.md
and adjust ROADMAP.md. Keep changes local unless explicitly asked to publish.
Keep Explorer file operations in src/project and the settings popup in src/preferences.rs.
Use scripts/smoke-project.sh for isolated file and settings checks and scripts/smoke-chooser.sh
for native picker requests on a private test bus. Keep user-edited examples out of packages
by setting AXON_EXAMPLES_DIR to a clean copy of the tracked examples when staging releases.
Run scripts/smoke-plots.sh to exercise plot output and a temporary uv environment.
Keep interpreter discovery passive and package writes isolated to user-selected virtual environments.
Run scripts/smoke-edit.sh for native notebook typing, Markdown preview and settings search.
Supply only temporary notebook copies to AXON_NOTEBOOK_FIXTURES. Keep rendering independent of kernel execution.
