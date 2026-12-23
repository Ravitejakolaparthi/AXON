import json
import subprocess
import sys
from pathlib import Path

import nbformat

root = Path(__file__).parents[2]


def tool(name, request):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", str(root / "python" / (name + ".py"))],
            input=json.dumps(request).encode(),
        )
    )


def test_notebooks():
    for path in (root / "examples").glob("*.ipynb"):
        nbformat.validate(nbformat.read(path, as_version=4))


def test_language():
    def query(action, last):
        return tool(
            "language",
            {
                "action": action,
                "cells": ["x = 2", "", "y = x + 1", last],
                "index": 3,
                "line": 0,
                "col": 1,
            },
        )

    assert query("Format", "x=2")["text"] == "x = 2"
    assert query("Diagnostics", "print(unknown)")["issues"][0]["index"] == 3
    assert query("Definition", "x + y")["index"] == 0
    assert tool(
        "language",
        {
            "action": "Run dependents",
            "cells": ["x=1", "y=x+1", "z=0", "print(y)"],
            "index": 0,
        },
    )["indices"] == [0, 1, 3]


def test_math():
    items = [
        r"x^2",
        r"\frac{a}{b}",
        r"\begin{bmatrix}1&2\\3&4\end{bmatrix}",
        r"\begin{align}\sum\limits_{i=0}^n i &= x \tag{4}\\ y &= \frac{1}{m}\end{align}",
        r"\begin{aligned}a &= b\\[4pt] c &= d\end{aligned}",
        r"\boxed{\frac{1}{\text{batch\_size}}}",
    ]
    images = tool("math_render", items)
    assert set(images) == set(items)
    assert all(v.startswith("iVBOR") for v in images.values())
