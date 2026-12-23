# Development record

Arch Linux, Rust 1.100.1, isolated CPython 3.13.14, gpui-kit 1.1.0 with GPUI 0.3.0.
Kernel probe passed with jupyter_client 8.10, ipykernel 7.4 and torch 2.16 CPU.
TorchDispatchMode observed aten.dot and real backward operations on a leaf tensor.
Initial native window building. Next verify document round trips and implement the shell.

Storage and execution milestone. Four Rust document tests and seven Python tests passed.
The real IPC test ran the supplied manual network, observed five parameter writes and
inspected W1.grad. Standalone tests compared loss, gradients, updated parameters and RNG
state for both manual examples. Tested a Sequential AdamW step and hook cleanup. The
trace records low-level ATen operations. Revisit tensor aliases and multi-output edges.

Native milestone. Isolated X11 smoke harness typed 42 with GPUI keyboard dispatch, ran it,
recorded the manual example, found five updates, inspected W1.grad, plotted a Matplotlib
figure, saved a temporary notebook and parsed it back. Captured and reviewed both the graph
and inspector windows. Next tighten file/queue handling, add safe math and packaging.
