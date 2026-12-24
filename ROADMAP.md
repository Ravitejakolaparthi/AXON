# AXON engineering roadmap

A checked task describes a delivered path. Remaining work under each phase includes acceptance checks that have not been demonstrated.

## 0–1 · Native foundation

- [x] Pin upstream GPUI through GPUI Kit, compile on Arch, verify IPC, dispatch and native windows.
- [x] Add tabs, explorer, outline, status, resizable side panels, commands, settings and Zen.
- [x] Add rounded notebook cells, inset panels, four theme presets with Ayu Dark as the default, per-token color overrides and embedded JetBrains Mono with a font picker.
- [x] Integrate Alacritty PTYs, tabs, resizable splits, scrollback search, selection, copy, paste, shell choice and terminal focus handling.
- [x] Add a multi-root explorer, native file and folder choosers, project and tab shortcuts, recursive expansion, safe file operations, workspace search and text editing.
- [x] Add a rounded, categorized settings popup with live previews, search, per-page defaults and Apply and Cancel.
- [ ] Add a keybinding editor, Git ignore support, incremental indexing, cross-filesystem moves and desktop-specific picker and Trash testing.
- [ ] Add full keyboard accessibility, panel docking, shell integration for command navigation, URL detection and richer terminal input method support.

## 2–4 · Editor and notebooks

- [x] Implement v4 document round trips, atomic saves, conflict checks, recovery, cell operations, folding, session files and a variable-height list.
- [x] Add project interpreter management, uv and venv creation, package checks, installation and removal, terminal inheritance and saved project selections.
- [x] Add high-resolution Matplotlib and Seaborn, Ember and editor palettes, native zoom, pan, cursor coordinates, gallery and PNG export.
- [ ] Add point snapping, vector and widget viewers, environment lockfile controls, explicit cancellation and dependency conflict previews.
- [x] Integrate Python environment selection, queues, standard Jupyter outputs, stream handling, stdin, plots, kernel lifecycle and crash recovery.
- [x] Size cells to the editor pane and displayed lines. Check vertical scrolling, wrapping after resize and keyboard navigation in tall cells.
- [x] Prepare Markdown on open, reuse parsed previews and cache rendered equations. Exercise real pointer events, typing, undo and preview with notebook copies.
- [x] Add native Markdown, equations, a minimap, Tree-sitter, Ruff and notebook-wide Jedi requests.
- [x] Fix the notebook footer buttons and verify insertion and focus with native pointer events.
- [x] Connect Pyrefly to the caret menu and hover popover, with cross-cell type inference and PyTorch and NumPy tensor shapes.
- [ ] Exercise concurrent saves and simulated power loss. Add recovery diffing and file reload.
- [ ] Handle multiple headings in a single cell, recursive directory expansion, optimized rich tables, widgets, broad SVG and more math syntax.
- [ ] Add live Pyrefly diagnostics, signature help, auto-import edits, multi-cursor workflows, richer search and full syntax-coloured minimap tokens.

## 5–8 · Neural Lens

- [x] Measure tensors and arrays, slice by axis, inspect gradients, pin measurements and export previews.
- [x] Traverse module hierarchies and autograd dependencies. Capture real manual, module and optimizer execution.
- [x] Add recorded flow and dependency views, step, seek, play, speed presets, metrics, formulas and warnings.
- [ ] Add graph layout across entire traces, source mapping, alias and multi-output tracking, neuron selection, animated transitions and detailed operation lessons.
- [ ] Add iteration and layer filters, in-flight cancellation, persistent runs, named validation metrics and per-unit longitudinal diagnostics.
- [ ] Validate ROCm and CUDA, mixed precision, distributed, fused, compiled and memory-constrained workloads.

## 9–10 · Quality and release

- [x] Test 1,200-cell files, measure first frame and idle resource use separately, bound queues and snapshots and evict untouched editors.
- [x] Build and exercise a native release, ship examples, local installer, Linux archive tooling, desktop files, an Arch packaging recipe and CI definition.
- [ ] Reach 60 FPS throughout a long scroll, measure cold-cache startup, add soak tests, profile foreground data work and reduce large-output memory use.
- [ ] Verify clean machines, the hosted pipeline, long-running sessions, multiple displays, keyboard layouts, accessibility and safe packaging upgrades.
