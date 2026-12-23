"""Bounded MathText renderer. No external TeX, shell escapes or evaluation."""

import base64
import io
import json
import re
import resource
import sys

resource.setrlimit(resource.RLIMIT_CPU, (10, 12))
resource.setrlimit(resource.RLIMIT_AS, (1024**3, 1024**3))
import matplotlib as mpl  # noqa: E402
from matplotlib import mathtext  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

mpl.rcParams.update({"text.usetex": False, "savefig.transparent": True})


def render(s):
    buf = io.BytesIO()
    s = " ".join(s.strip().splitlines())
    if len(s) > 1024 or "$" in s:
        raise ValueError("Outside math subset")
    matrix = re.fullmatch(r"\\begin\{[bp]?matrix\}(.*?)\\end\{[bp]?matrix\}", s)
    if matrix:
        rows = [row.split("&") for row in matrix[1].split(r"\\")]
        if max(map(len, rows)) > 12 or len(rows) > 12:
            raise ValueError("Matrix too large")
        tiles = [
            [Image.open(io.BytesIO(render(x))).convert("RGBA") for x in row]
            for row in rows
        ]
        width = max(x.width for row in tiles for x in row) + 10
        height = max(x.height for row in tiles for x in row) + 10
        w, h = width * max(map(len, tiles)) + 24, height * len(rows)
        if w * h > 4000000:
            raise ValueError("Matrix too large")
        image = Image.new("RGBA", (w, h))
        draw = ImageDraw.Draw(image)
        for i, row in enumerate(tiles):
            for j, tile in enumerate(row):
                image.paste(tile, (12 + width * j, height * i + 4))
        for x, d in [(1, 6), (w - 2, -6)]:
            draw.line(
                [(x + d, 1), (x, 1), (x, h - 2), (x + d, h - 2)], fill="white", width=2
            )
        image.save(buf, "png")
    else:
        mathtext.math_to_image(
            "$" + s + "$", buf, dpi=132, format="png", color="#e6eaf0"
        )
    return buf.getvalue()


out = {}
for formula in json.load(sys.stdin)[:64]:
    try:
        out[formula] = base64.b64encode(render(formula)).decode()
    except Exception:
        continue
print(json.dumps(out))
