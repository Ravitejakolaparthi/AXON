# Architecture

- A Rust workspace separates the notebook document from GPUI entities and IPC. Retain the
  original JSON tree including metadata and MIME bundles. Stable IDs anchor queued work.
- Use [GPUI](https://gpui.rs/) via [GPUI Kit](https://github.com/longbridge/gpui-kit)
  for GPU rendering and the reusable Tree-sitter editor. A variable-height list creates
  visible editors on demand. Avoid a vendored editor or browser runtime.
- One lazily started local bridge per active kernel owns Jupyter channels and matches parent
  message IDs. Versioned JSON lines travel over owned pipes. Kernel credentials remain in
  jupyter_client. Avoid arbitrary serialization. Keep commands separate from output data.
- Explicit inspection uses the live IPython namespace. Trace with PyTorch dispatch and bounded
  numerical snapshots instead of symbolic tracing. Replay reads immutable data in Rust.
- References checked during implementation include the [Jupyter protocol](https://jupyter-client.readthedocs.io/en/stable/messaging.html),
  [notebook schema](https://nbformat.readthedocs.io/en/latest/format_description.html) and
  [PyTorch extension modes](https://docs.pytorch.org/docs/stable/notes/extending.html).
