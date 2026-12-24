# AXON

**Write. Execute. Visualize. Understand.**

AXON is a native Linux notebook editor for Python and PyTorch. It runs a local Jupyter kernel per active notebook. Neural Lens can record a training step, show its tensor operations and play back stored values.

This is an early development release. Read [the development report](PROGRESS.md) for the measured limits, compatibility and unfinished features. The [roadmap](ROADMAP.md) tracks follow-up work.

## Start from this checkout

From the repository root on Linux, run the following. The setup script creates a private Python environment and fetches development dependencies. It installs CPU PyTorch by default. All scripts are executable from Fish or Bash.

```sh
./scripts/setup.sh
cargo run --release -- examples/makemore.ipynb
```

To use an existing PyTorch environment, run `env AXON_TORCH=skip ./scripts/setup.sh` and select that environment in the status bar. Plain notebooks work without torch. The Lens tests require it.

The other entry points are `cargo run --release`, `./scripts/dev.sh`, `./scripts/build.sh`, and `target/release/axon /path/to/workspace`. Use one path at a time. With no argument AXON restores saved paths from the previous session. Opening a notebook does not run its cells. Treat **Run**, **Visualize**, **Inspect run**, **Run dependents** and **Evaluate expression** as local code execution. Run only notebooks and interpreters you trust.

### Arch Linux prerequisites

Use a current Rust toolchain with Cargo, rustfmt and Clippy, plus uv. The native build needs a C/C++ toolchain, pkg-config, Clang, fontconfig, libxcb, libxkbcommon with X11 support, Wayland and OpenSSL. Install a Vulkan loader and GPU driver. The expected Arch package names include `base-devel rust clang pkgconf uv fontconfig libxcb libxkbcommon-x11 wayland openssl vulkan-icd-loader`. Radeon users normally use `vulkan-radeon`. AXON embeds JetBrains Mono 2.304 with its SIL Open Font License. System fonts supply the interface and missing glyphs. Check [Zed GPUI](https://gpui.rs/) and the [GPUI Kit repository](https://github.com/longbridge/gpui-kit) if your distribution differs.

The tested interpreter is CPython 3.13. The bridge uses jupyter_client and the selected interpreter needs ipykernel. Setup includes Pyrefly with PyTorch and NumPy shape stubs, NumPy, Matplotlib, Seaborn, SciPy and pandas. Add PyTorch to a project interpreter when needed. The setup script chooses Python 3.13 via uv. Set `AXON_PYTHON_VERSION` before first setup to request a different supported interpreter. Development dependencies live under `.venv`. No activation is required.

### Install or use the binary bundle

- `./scripts/install.sh` builds and installs under `~/.local`, including a separate virtual environment in `share/axon/venv`. Put `~/.local/bin` on your desktop session's PATH. Choose an alternate user-owned location with `PREFIX`.
- For the **Linux archive**, extract it, enter `axon-linux-x86_64`, run `./setup-runtime.sh` once, then `./bin/axon share/axon/examples/mlp.ipynb`. The archive needs compatible Linux system libraries and uv for setup. The native program embeds the bridge sources. Keep its directory structure intact after setup.
- The [Arch PKGBUILD](packaging/arch/PKGBUILD) builds from the checkout. Run `makepkg` inside `packaging/arch`. The package uses system Python unless `AXON_PYTHON` points to a separate bridge environment. Install it with your usual package manager. The package does not install PyTorch.
- To uninstall a user installation, remove the AXON-specific files under the chosen prefix. These are `bin/axon`, `share/applications/axon.desktop`, `share/icons/hicolor/scalable/apps/axon.svg`, `share/licenses/axon` and `share/axon`. Save any edited example notebooks before removing that directory. For an Arch package, uninstall `axon` with your package manager. Leave `~/.config/axon` intact until any recovery files have been checked.

## First recorded step

1. Open a **copy** of [Makemore](examples/makemore.ipynb). Autosave includes outputs, so a run can modify the file.
2. Select the first code cell. Click **Visualize** or press **Ctrl+Shift+V**. That executes the cell once. Prefer one training step per cell. A recording limit stops capture, while Python continues until completion or interruption.
3. In **Flow**, click an operation, scrub, or step. **Graph** shows its recorded producers and consumers. Click **update** to examine a parameter before and after an in-place write. **Metrics** uses a scalar tensor named `loss` when available. The backward pass computes gradients. The manual update loop changes the parameters.
4. Click the boxes icon on the left, then select `W1`. Try **Show gradient**, **Histogram**, and **Grid**. Use the axis controls for higher ranks. Select `loss` to browse its autograd dependencies. Select an identifier and press **Ctrl+I** to inspect it directly. Complex expressions require the explicit **Evaluate expression** command.
5. For [the Sequential example](examples/mlp.ipynb), run setup normally first. Visualize the training cell, then inspect `model`. Hooks observe modules that already exist at capture start. **Inspect run** observes module activations and backward gradients. Normal execution does not install recorder hooks.

Other examples cover [manual BatchNorm](examples/batchnorm.ipynb), [bigram counts and plots](examples/bigram.ipynb), [convolutions](examples/cnn.ipynb), and [attention](examples/transformer.ipynb).

## Matplotlib and Seaborn

Open **Plots → Open plotting example** in an empty notebook, then press **Run all**. The [plotting example](examples/plots.ipynb) uses seeded synthetic data and demonstrates training curves and a Seaborn activation heatmap. It requires the plotting packages, without PyTorch or a GPU.

Normal `plt.show()`, inline figures and Seaborn charts use high-resolution PNG output. Under **Settings → Editor → Plot style**, choose **Ember** for orange and lavender on charcoal, **Match editor** to use your IDE colors, or **Library defaults**. Run the plotting cell again after changing styles. Saved images stay unchanged. Your own Matplotlib or Seaborn styling takes precedence until you switch presets or restart the kernel.

Click a figure or **Explore** to open the viewer. Use the wheel or **+ / −** to zoom up to 8×, drag to pan, press **0** to fit, and use **← / →** to browse figures. **Ctrl+C** copies the raster, **Ctrl+S** exports its original pixels and **Escape** closes the viewer. Export paths are relative to the primary workspace folder unless absolute. Existing destinations are protected.

The crosshair shows interpolated axis coordinates on supported linear and logarithmic plots. It works from saved axis metadata even after the kernel exits. Values describe the cursor location and may fall between data points. Category, time and heatmap axes use numeric coordinates. For vector export use `fig.savefig("figure.svg")` from the notebook.

## Projects and files

Click **Open Folder** in Explorer or press **Ctrl+K** followed by **Ctrl+O**. The Linux file chooser needs a working XDG desktop portal. You can also drop a local directory onto AXON, pass a directory on the command line, or open **Folder path** from the command palette. **Open path** accepts a filename. Relative paths start at the first workspace folder.

Opening a folder switches Explorer and keeps existing tabs open. Use **Add folder to workspace** to work across several independent roots. Right-click a root to remove it from a multi-folder workspace. Closing AXON remembers open files, roots and expanded directories. The clock above the tree opens recent folders.

| Action | Linux shortcut |
| --- | --- |
| Open a folder | Ctrl+K then Ctrl+O, or Ctrl+Alt+O |
| Toggle Explorer focus, return to editor | Ctrl+Shift+E, Ctrl+1 |
| Search file paths, search file contents | Ctrl+P, Ctrl+Shift+F |
| Command palette, keyboard shortcuts | F1 or Ctrl+Shift+P, Ctrl+K then Ctrl+S |
| Next tab, previous tab, reopen closed file | Ctrl+Tab, Ctrl+Shift+Tab, Ctrl+Shift+T |
| Save all named files, close all saved tabs | Ctrl+K then S, Ctrl+K then Ctrl+W |
| Reveal in Explorer, copy active path, toggle Zen | Ctrl+K then R, Ctrl+K then P, Ctrl+K then Z |

With Explorer focused, use arrows to navigate, **Enter** to open, **F2** to rename and **Delete** to request Trash. **Ctrl+N** creates a file, **Ctrl+Shift+N** creates a folder, **Ctrl+D** duplicates, and **Ctrl+X/C/V** cuts, copies and pastes within AXON. Drag an item to move it or right-click for actions such as **Open in terminal**. Moves require a shared filesystem. AXON protects existing destinations and uses `gio trash` after confirmation. If the filesystem lacks Trash support the file stays in place. Recursive copies stop when encountering symlinks.

Open Python modules and UTF-8 text files up to 8 MiB beside notebooks. The workspace search checks saved text and notebook sources, skipping links and common dependency and build directories. It returns the first match on each matching line. Searches stop at 25,000 files, about 96 MiB of input or 500 results and skip files over 4 MiB. Hidden entries are configurable under **Settings → Workspace**.

## Editor

| Action | Shortcut |
| --- | --- |
| New, open, save, save a copy, close tab | Ctrl+N, Ctrl+O, Ctrl+S, Ctrl+Shift+S, Ctrl+W |
| Quick open, commands, sidebar, settings | Ctrl+P, Ctrl+Shift+P, Ctrl+B, Ctrl+, |
| Execute, advance, insert below and advance | Ctrl+Enter, Shift+Enter, Alt+Enter |
| Inspect, visualize | Ctrl+I, Ctrl+Shift+V |
| Find a matching cell, replace all across cells | Ctrl+F, Ctrl+H |
| Show inferred type and shape | Hover or Ctrl+K then Ctrl+I |
| Complete, documentation, definition, format | Ctrl+Space, Shift+F1, F12, Ctrl+Shift+I |
| Toggle cell comments, undo, redo | Ctrl+/, Ctrl+Z, Ctrl+Shift+Z |
| Edit, command mode | Enter, Escape |
| Move or extend cell selection in command mode | J / K, Shift+J / Shift+K |
| Insert above or below, delete, undo cell operation | A / B, D D, Z |
| Markdown or code in command mode | M / Y |

Click in code to type. Use **+ Code** or **Markdown** under the last cell to append a cell, or use the **+** in the selected cell's header to insert below it. Newly inserted cells take keyboard focus. Select a cell and press **Enter** to edit, or double-click a Markdown preview. The **Edit** button also opens Markdown source. Use **Preview**, **Esc** or **Ctrl+Enter** to render Markdown. **Shift+Enter** renders and advances. These Markdown shortcuts do not execute adjacent Python cells.

Markdown opens in preview mode alongside saved outputs. AXON prepares nearby previews on open and reuses parsed cells while scrolling. New equations render in the background using the bridge's Matplotlib, independently of the notebook kernel. Aligned equations, basic matrices and boxed formulas are supported. Unsupported formulas fall back to source. Delete `equations-v1.json` under the AXON settings directory while AXON is closed to clear the local equation image cache, which is limited to 4 MiB. Rendering leaves notebook JSON unchanged.

Drag a cell's empty header area to reorder. The command palette also exposes split, merge, duplicate, raw cells, folding, diagnostics, run ranges, script export, stripped copies, recent files, recovery, and Zen mode. Use a unique filename for Save As and exports. Existing destinations are protected.

### Python suggestions and types

AXON uses a local Pyrefly language server in Python files and code cells. Type two letters, enter a dot after a name, or press **Ctrl+Space** to open suggestions at the caret. Use **↑** and **↓** to select, **Enter** or **Tab** to accept, and **Esc** to dismiss. The menu displays symbols and their kinds. It sends no code to an AI service.

Hover a name or press **Ctrl+K** then **Ctrl+I** to see its inferred type. For example, put `import torch` and `features = torch.randn(32, 128)` in one cell and `logits = features @ torch.randn(128, 10)` in the next. Hovering `logits` shows `torch.Tensor[[32, 10]]` without executing either cell. [Pyrefly shape stubs](https://pyrefly.org/en/docs/tensor-shapes-setup/) cover supported PyTorch and NumPy operations. Unknown dimensions and unsupported operations may produce incomplete types. Inspect a running kernel for actual values.

Pyrefly reads code in notebook order through the target cell. It can see unsaved source, local modules and packages in the selected environment. Out-of-order kernel state, magics and dynamic imports can differ from this static view. AXON installs its own analysis tools separately from project environments. Rerun `./scripts/setup.sh` when upgrading an older checkout.

### Appearance

Press **Ctrl+,** or use the gear on the left rail. Expand a category to jump to a section. **Ctrl+F** filters categories and shortcuts. **Esc** clears a search first. Use **Ctrl+Shift+E** to focus the navigation pane, **↑/↓** to switch categories, **Apply** or **Ctrl+S** to save and stay open, **OK** to save and close, or **Escape** to discard changes since the last save. Under **Appearance** choose Ayu Dark, Tokyo Night, One Dark Pro or Nord from **Color Theme**. AXON defaults to [Ayu Dark](https://github.com/ayu-theme/ayu-colors/blob/master/themes/dark.yaml) unless you have saved a theme. Each preset sets the notebook chrome, Settings popup, editor syntax, terminal palette and selection colors. Choose **Syntax colors** to override individual tokens such as keywords or comments with a six-digit hex value. Clear a token's value to return to the current preset. Overrides persist across theme changes.

**Font family** searches installed fonts and includes a preview. The editor and terminal share the selected family and size. JetBrains Mono ships in regular, italic, bold and bold italic. Use a monospace family to keep the terminal grid aligned. **Corner Radius** accepts 0–24 pixels. Appearance changes preview live. The Keymap page lists default shortcuts. To add custom bindings, use **Edit in settings.toml** and relaunch after saving.

### Integrated terminal

Press **Ctrl+J** or **Ctrl+grave** to show or hide the bottom panel. The first open starts an interactive shell in the explorer directory. Further toggles preserve the session. The down arrow beside **+** sets the default executable for new shells. The system login shell is used by default. The shell inherits the app environment independently of the notebook kernel. Activate your virtual environment in the shell if needed.

| Terminal action | Control |
| --- | --- |
| Start a separate session | Ctrl+Shift+grave or **+** |
| Split the active group | Ctrl+Shift+5 or the columns icon |
| Switch between shells | Ctrl+PageUp / Ctrl+PageDown or click a tab |
| Resize or maximize | Drag the top edge or a pane divider, or use the expand icon |
| Copy and paste | Ctrl+Shift+C / Ctrl+Shift+V |
| Select a word, a line or all history | Double-click, triple-click or Ctrl+Shift+A |
| Search backward, repeat search | Ctrl+Shift+F, F3 |
| Scroll a page, jump to top or bottom | Shift+PageUp / PageDown, Shift+Home / End |
| Zoom the terminal, reset zoom | Ctrl+wheel, Ctrl+0 |
| Clear scrollback and request a redraw | Ctrl+Shift+K |
| End the active shell | Ctrl+Shift+W or the trash icon |

Click inside a pane to focus it. Ctrl+C interrupts the foreground program. Right-click for terminal actions. Hold Shift for text selection while an application captures mouse input. Closing the panel with **×** hides running shells. Closing AXON ends them. Shell commands run with your own permissions.

### Environments and recovery

Open **Python environments** with the Python button at the top, the status bar interpreter, or **Ctrl+Shift+P → Python environment**. The heading shows the target folder. Opening the manager discovers paths without running project interpreters. Selecting a row runs that Python to read package information. Only select trusted executables and install trusted packages.

1. Choose **Create with uv**, enter a fresh directory name such as `.venv` or `.venv 3.13` to request a version, and press Enter. **Create with venv** uses the selected interpreter and pip. Both include ipykernel, Matplotlib, Seaborn and SciPy. Installation needs a package index or populated caches. AXON leaves existing directories alone.
2. To reuse an environment, select its row or enter the absolute path to its Python executable. AXON lists project environments, installed uv interpreters, common Conda paths, active environments and Python kernelspec executables. Missing dependencies appear beside their names. **Kernel + plots** installs the notebook dependencies in a writable virtual environment. After an interrupted setup, refresh and inspect the folder before retrying.
3. Use **Install** for space-separated names or exact pins such as `numpy pandas==3.0.0`. Filter installed packages by name. The minus button requests confirmation before uninstalling. These changes target the selected venv directly. Use the terminal for project dependency declarations, `uv add` and `uv sync`. AXON leaves `pyproject.toml` and `uv.lock` unchanged.
4. Choose **Use for project** to switch the current tab and remember the interpreter for future tabs under this project root. Switching a running kernel requires confirmation and clears its live variables. Other open tabs keep their kernels. Open a new terminal to inherit the selected venv through PATH and VIRTUAL_ENV. Existing shells stay unchanged. Restart kernels after changing packages.

System Python, Conda environments and AXON's private bridge are read-only in the package manager. Kernels require ipykernel and use the selected executable directly. Kernelspec wrapper arguments and non-Python kernels are unsupported.

Settings, session data and recovery notebooks live under `~/.config/axon` or `AXON_HOME`. Edit the generated `settings.toml` and relaunch for other settings. Examples of accepted keys follow.

```toml
theme = "Ayu Dark"
plot_style = "Ember"
font_family = "JetBrains Mono"
font_size = 14.0
cell_radius = 12.0
terminal_height = 264.0
shell = ""
scrollback = 10000
line_height = 1.5
wrap = false
autosave_ms = 1800
trace_mb = 256
trace_ops = 384
minimap = 64.0
primary = 0x8b9cff
large_grad = 100.0
small_grad = 0.0000001
update_warning = 0.2

[syntax]
keyword = "#bb9af7"
function = "#7aa2f7"

[shortcuts]
ctrl-alt-r = "Restart and run all"
```

Set `autosave_ms = 0` for recovery snapshots only. Unsaved tabs also use recovery snapshots. **Recover** lists saved copies. Use Save As to write the selected copy to a new file. The interval before the first snapshot is unprotected. If a file changes on disk, use Save As and reconcile it with the changed file. AXON refuses to replace a symlink.

To diagnose a missing kernel, check that `/absolute/path/to/python -m ipykernel --version` works. Use `AXON_PYTHON` to override the bridge executable independently of a tab's kernel. Markdown math uses the bridge's Matplotlib. For testing, see [CONTRIBUTING.md](CONTRIBUTING.md).
