# Development

Use a recent stable Rust and uv. Read [AGENTS.md](AGENTS.md), [the design](docs/architecture.md) and [the test record](PROGRESS.md). Run from the checkout root.

```sh
./scripts/setup.sh
./scripts/dev.sh examples/mlp.ipynb
./scripts/test.sh
./scripts/build.sh
./scripts/smoke.sh
./scripts/smoke-edit.sh
./scripts/smoke-scroll.sh
./scripts/smoke-project.sh
./scripts/smoke-git.sh
./scripts/smoke-plots.sh
./scripts/smoke-chooser.sh
AXON_TEST_SHELL=/usr/bin/fish ./scripts/smoke-terminal.sh
.venv/bin/python scripts/profile.py
./scripts/bundle.sh
```

The main test script checks formatting, workspace compilation, Clippy with warnings denied, Rust tests, Ruff, ty and pytest. The bridge tests require local Unix sockets and CPU PyTorch. The smoke script requires a working native display. It builds a test-only driver, creates a temporary notebook, drives GPUI, validates the result with nbformat and checks kernel exit. Set `AXON_JUPYTER_TEST_PYTHON` to the path of a Python interpreter with jupyter_server installed to also verify the saved code, result and image through Jupyter Server. The scroll smoke checks full-width layout, wheel input, caret visibility and wrapping after resizing. It uses a generated 42-line cell by default. For the BatchNorm fixture, point AXON_NOTEBOOK_FIXTURES at a temporary directory containing a copy of mlp_batchnorm.ipynb with its 42-line code cell. The project smoke script creates temporary folders and tests the Explorer, file tabs, workspace search, shortcuts and settings. The chooser smoke uses a private D-Bus session with a test portal. It requires dbus-run-session and the system Python bindings for D-Bus and GLib. The plots smoke creates a disposable uv environment with Python 3.13 and the notebook plotting packages. It needs a populated cache or network access. It tests the interpreter selection, a real kernel, both charts, coordinates, export and nbformat validation. The terminal smoke script opens the MLP example, types a working-directory command, splits the panel, checks both PTYs, exercises settings in an isolated directory and exits. Run it in a trusted checkout with a trusted shell. The profiling script generates its own fixtures. Record the display backend, build type, GPU and sample window with any performance numbers.

Do not add a notebook to CI which imports private data, calls external services or installs packages. Keep code execution opt-in. Pass structured JSON over the bridge, avoid Python repr of arbitrary objects and test dispatch against an uninstrumented reference. Keep graph and gradient data independent of the live autograd graph. Recheck compatibility before updating the pinned GPUI release or lockfile.

## Application icon

The toolbars and Linux desktop use `assets/axon.svg`. After editing it, regenerate the Windows icon with librsvg and ImageMagick. Keep resource ID 1 in `axon.rc` so GPUI can load it from the executable.

```sh
rsvg-convert -w 1024 assets/axon.svg | magick png:- -define icon:format=png -define icon:auto-resize=256,128,64,48,40,32,24,20,16 assets/axon.ico
```
