# AXON 0.1.0 development report

This local development release runs on the tested Arch Linux desktop. It is suitable for evaluating real notebooks on copies of your files. The complete research IDE described in the brief remains unfinished.

## Build and launch

From the checkout, run `./scripts/setup.sh`, then `cargo run --release`. On this workstation the private environment and release binary have already been built. For the manual PyTorch workflow run `target/release/axon examples/makemore.ipynb`, select the first code cell and press Ctrl+Shift+V. Autosave is on. Use a copy to keep the sample unchanged.

See [README](README.md) for Linux dependencies, environment selection, commands, recovery and removal. The [architecture notes](docs/architecture.md) describe design choices and [the roadmap](ROADMAP.md) lists remaining work.

## Delivered

- Notebook cells span the available editor pane. Code and output scroll together. Input height follows visual rows after wrapping or folding. Cells over 512 displayed rows retain an inner scrollbar to limit rendering work.

- Notebook editors retain keyboard focus on pointer input. Markdown has explicit Edit and Preview controls. The outline and minimap can reveal distant cells before their heights have been measured.
- Nearby Markdown previews are prepared on open. AXON keeps up to 64 parsed previews and reuses rendered equations through a bounded 4 MiB local image cache. Previously unseen formulas can take longer on first paint and fall back to source if MathText fails.
- A monospace Settings window offers expandable categories, filtered navigation and shortcuts, compact controls, a live Python sample and direct access to settings.toml.

- High-resolution Matplotlib and Seaborn figures, three plot presets, a native figure viewer with zoom, pan, coordinate inspection, copy and original-image export, and a runnable training diagnostics example.
- Project interpreter manager with uv and standard venv creation, package listing and filtering, installation, removal confirmation, notebook package setup and per-folder defaults for new tabs and terminal sessions.
- Multi-folder Explorer with a native chooser, session and expansion restore, recent projects, lazy tree, file and folder operations, drag and drop, guarded Trash and a terminal in the chosen folder. Quick Open and workspace search include notebook sources. File tabs edit UTF-8 text and highlight Python.
- Keyboard navigation and two-step workspace shortcuts. A rounded Settings popup groups appearance, editor, workspace, terminal, Neural Lens and keymap controls. Apply establishes the point to which Cancel reverts.
- Rounded cells, inset panels, a searchable settings dialog, Ayu Dark (default), Tokyo Night, One Dark Pro, Nord, 19 editable syntax colors and four bundled JetBrains Mono faces.
- Native Alacritty terminal sessions, configurable shell executable, tabs, split panes, panel resizing, zoom, selection, scrollback, search, copy and paste. See the [terminal shortcuts](README.md#integrated-terminal).

- Native Rust and GPUI Kit shell, multiple tabs, local file navigation, section outline, command palette, keyboard modes, draggable cell headers, resize handles, Zen, TOML configuration, session paths and collapse state.
- Notebook v4 JSON preservation, stable cell keys, atomic replacement, debounced autosave, recovery copies, external change checks, undo of structural edits, range selection, split, merge, copy, paste, conversion, search, replace, folding, script export and stripped copies.
- Virtual cells, Tree-sitter Python editor, Markdown, inline and display equations including basic matrices, interactive minimap and explicit Jedi and Ruff requests across cells.
- Private per-tab Jupyter IPC, interpreter selection, interrupt, restart, execution ranges, input prompts, counters, duration, memory, run history, display updates, clear-output handling and native rendering of plots, text, JSON and errors.
- Tensor and array summaries, gradients, axis permutation, slice and page controls, heatmap, numerical preview, bars, lines, histogram, pinning, SVG and PNG export, nested model inspection, shared-parameter accounting and dense-weight diagrams.
- Module observations, manual network recording, backward/accumulation classification, measured in-place updates, optimizer state, autograd traversal, local operation graph, recorded playback, selected numerical formulas, loss history and heuristic diagnostic warnings.
- Seven notebooks, scriptable development and test commands, desktop entry, SVG icon, Arch package, Linux tarball tooling and an unexecuted hosted CI definition. No push, publication, global Python installation or system-wide installation was performed.

## Acceptance evidence

Tested on Arch Linux with the Ryzen 5 5500U, Rust 1.100.1, GPUI 0.3.0 via gpui-kit 1.1.0, Python 3.13.14, jupyter_client 8.10.0, ipykernel 7.4.0, nbformat 5.11.1, NumPy 2.5.5, PyTorch 2.16.0+cpu, Matplotlib 3.11.2, Seaborn 0.13.2, SciPy 1.18.1, uv 0.14.0, Jedi 0.20.2 and Ruff 0.17.8. The renderer used native Linux windows. Tensor tests ran on CPU.

| Check | Observed result |
| --- | --- |
| Setup, Cargo lock and optimized build | Passed. Release binary in target/release |
| Cargo fmt, check, Clippy with warnings denied | Passed, including test-only code for Clippy |
| Rust tests | 20 passed. Theme defaults, saved selections and syntax overrides. Markdown delimiter handling, cached equation reuse, settings search, plot coordinate transforms, terminal environment selection, project file safety, directory expansion, links, CRLF, text search, keyboard sequences, RGB overrides and a real PTY test covering resize, history search, alternate screen and exit. Round trips, nested sections, malformed and large input, concurrent destination protection, display updates, ANSI, SVG restrictions, replay and PNG export |
| Ruff format, Ruff check, ty 1.5.0, pytest | Runtime source type checks passed. 20 Python tests passed including real kernel subprocesses |
| Manual Makemore and BatchNorm | Matched plain loss, gradients, parameters and RNG state. Five actual manual writes captured. Weak-reference cleanup checked |
| Modules and optimizers | Sequential layer observations, non-leaf hooks, shared and disconnected parameters, SGD momentum, Adam and AdamW verified against reference updates |
| Kernel lifecycle | Variables persisted, input succeeded, sleep interrupted, restart cleared variables, forced kernel death was detected and a fresh execution succeeded |
| Plot and environment smoke | AXON created a fresh uv environment, persisted its interpreter, ran Matplotlib and Seaborn cells, read back linear-axis metadata, opened both figures, exported distinct PNG files and reloaded the saved notebook with nbformat. Independent uv and standard venv checks created environments, installed a pinned package and removed it. Discovery left a test executable untouched. |
| Desktop smoke | Passed on X11 and Wayland. GPUI opened the palette, typed 42, executed it, recorded Makemore, stepped stored data, inspected W1.grad, ran Matplotlib, saved and reopened a temporary file. Python nbformat validated it. Jupyter Server 2.21.3 reopened the three cells, the result 42 and the PNG through FileContentsManager. The kernel PID disappeared after disconnect |
| Workspace smoke | A temporary project opened, a Python file was edited, saved and renamed, a notebook was created, a search match selected and tabs switched. The driver traversed the Settings pages, checked Apply and Cancel, copied and moved files across two roots, then removed the additional root. A separate private D-Bus fixture received native Open Folder and Open File requests and returned working paths. The Trash prompt defaulted to Cancel. Confirming moved a disposable copy to isolated GIO Trash on ext4 while preserving its original. GIO refused Trash on the system temporary mount. The installed desktop picker and pointer-driven drag and drop were not exercised end to end. |
| Ayu Dark | An isolated profile started in Ayu Dark. Checked Python highlighting visually and verified the terminal yellow, theme picker and saved switch to One Dark Pro. Visually checked Settings in Ayu Dark and Nord. The native edit smoke test verified that canceling the Nord preview restored Ayu Dark in the UI and on disk. |
| Terminal smoke | A native window started Fish, executed pwd, split the terminal, ran Python and ls, checked the resized grid, searched, expanded, hid, reopened and closed sessions. Theme, syntax and font settings persisted in a temporary profile. |
| Notebook scrolling | In a 1660 × 830 X11 test window with a temporary BatchNorm notebook copy, the 42-line cell used 1222 pixels of a 1288-pixel pane. A 245-pixel input scrolled the notebook by 245 pixels, with zero inner movement. Ctrl+Home and Ctrl+End kept the caret in view. A generated wrapped line grew from four rows to ten when resized to 950 × 720. |
| Notebook editing | Native mouse and keyboard checks covered click to type, double-click to edit Markdown, preview, save and reopen, Shift+Enter, new cells and cancelling command search. Sixteen temporary notebook copies round-tripped with matching JSON. Four were opened for typing and undo checks without running their cells. All 29 distinct formulas in the local sample rendered. A fresh process displayed cached gradients with the Python bridge disabled. |
| Visual review | X11 captures showed real syntax colours, native Markdown, matrix and fraction rendering, dependency rows, sampled previews, gradient heatmap and inline Matplotlib output |
| Packaging | Desktop entry validated, user-prefix staging tested. The Linux bundle launched a sample notebook with a separately provisioned runtime. The previous Arch build opened the MLP example. Both new packages were checked against the committed MLP sample. The archive executable matched the release build byte for byte. makepkg succeeded with AXON_PREBUILT=1 using the project release binary. The independent Arch-flag rebuild was interrupted to reuse the completed release build |

## Release measurements

`scripts/profile.py` generated simple two-line code cells, started the release build under Wayland and sampled only the AXON process. The measurements below are from an isolated run with the third local build, warm filesystem caches and the terminal closed. Time starts at entry to main and ends at GPUI's first frame callback. This is not a cold machine boot or a display presentation timestamp. Idle CPU was sampled for four seconds after three seconds of startup time.

| Cells | First frame callback | Idle RSS, decimal MB | Idle CPU | Children |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 251 ms | 149.4 | 0.0% | 0 |
| 1,200 | 412 ms | 146.7 | 1.0% | 0 |

The synthetic scroll advanced 60 logical pixels per callback for 120 callbacks. It took 2.045 seconds to reach item 63, approximately 58.7 callbacks/s. A separate run overlapping other desktop work took 5.479 seconds for the same distance. These samples show substantial variability. The final sample retained 48 untouched editors. This misses the 60 FPS target. No compositor presentation measurements were taken. A separate debug parser fixture with 1,200 cells and a 1 MB stream parsed in 29 ms in an early run.

## Partial features and engineering risks

- The plot viewer inspects raster snapshots. Values describe cursor positions on the axes. Live widget backends, point snapping, 3D interactions and native vector export are outstanding. Metadata covers up to 32 rectilinear axes with linear or log scales. Raster limits are 16 megapixels and 8192 pixels per side.
- The project environment manager leaves dependency manifests and lockfiles to the terminal. The package editor supports simple names and exact pins, and lists the first 200 matches. Environments require user selection. Failed provisioning can leave a partially created local environment.

- The terminal covers interactive local shells. Extension-driven shell integration, remote session restoration, automatic command navigation, clickable links and comprehensive IME support are outstanding. Keyboard support targets common VT sequences. SGR mouse tracking covers left-button events and scrolling. The PTY supports alternate screens, but broad compatibility with full-screen programs remains untested. Font overrides should use a monospace family. Zoom and split proportions are session-local.

- The tree refreshes every three seconds when visible. Search reads saved files with size and result limits. Full Git ignore rules, cross-filesystem moves, a custom keybinding editor and an exhaustive VS Code keymap are outstanding. Trash requires a supported filesystem. Some startup reads, file operations, small exports, image decoding and session writes still occur on the foreground thread. Notebook JSON and saved MIME bundles are materialized in memory. Edited editors and up to 64 structural checkpoints can consume additional memory. There has been no long-session leak or power-loss test.
- Only Python kernels are supported. Discovery extracts executable paths. Full kernelspec options, widget comms, late out-of-band output, complex interactive displays and nonlocal kernels are unsupported. New cell output capture stops at 32 MiB of JSON or 4,096 messages and inserts a notice. Existing outputs are preserved. HTML becomes inert text, SVG accepts only a restricted shape subset, external Markdown images are blocked, and MathText covers a subset of LaTeX.
- The editor uses the GPUI Kit engine. Language requests are on demand with Jedi and Ruff in the bridge environment. There is no persistent Pyright connection or automatic hover. Definition and diagnostic jumps primarily target cells. Static dependencies are approximate and stale flags conservatively include later executed cells. Heading sections use the first heading at the start of a Markdown cell. Minimap colours are line heuristics. Panel placement remains fixed. All four presets use dark palettes.
- Tensor previews are bounded. A live matrix page is at most 32 × 32. A recorded matrix preview can be a packed sequence of deterministic samples, so its preview positions need not be original tensor indices. Complex statistics use magnitude. Sparse, quantized and unsupported inputs may provide metadata only. GPU transfers, mixed precision and nonstandard tensor subclasses have not been validated. Pinning compares summaries. Full 3D stacks, feature-map mosaics and arbitrary colour normalization remain open.
- The recorder uses eager ATen dispatch and depends on PyTorch internals. It captures a prefix limited by a configurable operation count and estimated snapshot budget. The default is 384 events and 256 MiB per recording. A previous recording can coexist with the latest one. The estimate is not a process RSS cap. Sampling and Python dispatch can substantially slow training. Use one short step. A stop in recording does not interrupt training. Module hooks and optimizer context require objects to exist before the recorded cell. Some aliases, fused operations, writes, scalar operands and multi-output edges may be absent. Updates identify observed writes to trainable leaves with gradients. Multiple writes can belong to a single optimizer step. Update ratios can use samples and timings measure host calls.
- The diagram shows bounded dense weights, and graph navigation follows nearby captured edges. The exported dependency diagram includes a window around the selected operation. Full graph layout, source maps, smooth animated neuron and derivative lessons, breakpoints, selective iteration capture, named run comparison, persistent training diagnostics and comprehensive anomaly detection remain incomplete.
- No clean-machine, Windows, macOS, hosted CI, GPU training, VS Code UI or full JupyterLab GUI validation was performed. Notebook interoperability was checked with nbformat and the Jupyter Server file loader. Use version control and keep originals when testing.
