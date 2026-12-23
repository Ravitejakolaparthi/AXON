"""Time a release window independently of kernel execution."""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import psutil

with tempfile.TemporaryDirectory() as tmp:
    for count in (1, 1200):
        path = Path(tmp) / f"{count}.ipynb"
        path.write_text(
            json.dumps(
                {
                    "nbformat": 4,
                    "nbformat_minor": 5,
                    "metadata": {},
                    "cells": [
                        {
                            "id": f"c{i}",
                            "source": f"x = {i}\nprint(x)",
                            "cell_type": "code",
                            "metadata": {},
                            "outputs": [],
                            "execution_count": None,
                        }
                        for i in range(count)
                    ],
                }
            )
        )
        with subprocess.Popen(
            ["target/release/axon", str(path)],
            env=dict(os.environ, AXON_HOME=tmp, AXON_SMOKE_SECONDS="9"),
            stderr=subprocess.PIPE,
            text=True,
        ) as p:
            proc = psutil.Process(p.pid)
            time.sleep(3)
            proc.cpu_percent()
            cpu = proc.cpu_percent(interval=4)
            rss = proc.memory_info().rss
            children = len(proc.children(recursive=True))
            stderr = p.communicate(timeout=12)[1]
            if p.returncode:
                raise RuntimeError(stderr)
            print(
                f"{count} cells: {stderr.strip().splitlines()[-1]}, idle {rss / 1e6:.1f} MB RSS, {cpu:.1f}% CPU, children {children}",
                flush=True,
            )
    result = subprocess.run(
        ["target/release/axon", str(path)],
        env=dict(os.environ, AXON_HOME=tmp, AXON_PROFILE_SCROLL="1"),
        stderr=subprocess.PIPE,
        text=True,
        timeout=35,
        check=True,
    )
    print(result.stderr.strip().splitlines()[-1])
