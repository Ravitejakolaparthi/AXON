# Working on AXON

Keep native GPUI presentation in src, lossless notebook transformations in crates/notebook,
and kernel ownership and instrumentation in python. Pin GPUI with GPUI Kit and commit Cargo.lock.
Never run notebook content on open, evaluate automatic selections as expressions, trust rich
output, or retain live tensors in recordings. Use an isolated Python environment.
Check scripts/test.sh and cargo build --release before a release. Test real kernels and compare
instrumented gradients against plain PyTorch. Record measured results and gaps in PROGRESS.md
and adjust ROADMAP.md. Keep changes local unless explicitly asked to publish.
