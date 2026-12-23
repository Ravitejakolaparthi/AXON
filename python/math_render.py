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
import numpy as np  # noqa: E402
from matplotlib import mathtext  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

mpl.rcParams.update({"text.usetex": False, "savefig.transparent": True})


parser = mathtext.MathTextParser("agg")


def tile(s):
    # Agg gives a pixel mask and baseline without constructing a figure.
    if not s.strip():
        return Image.new("RGBA", (1, 1)), 0
    result = parser.parse("$" + s.strip() + "$", dpi=132)
    alpha = Image.fromarray(np.asarray(result.image))
    image = Image.new("RGBA", alpha.size, "#e6eaf0")
    image.putalpha(alpha)
    return image, round(result.depth)


def aligned(body):
    rows = [
        line.strip()
        for line in re.split(r"\\\\(?:\[\d+(?:\.\d+)?pt\])?|\\newline\b", body)
        if line.strip()
    ]
    if not 0 < len(rows) <= 32:
        raise ValueError("Invalid alignment size")
    grid = []
    for row in rows:
        cells = re.split(r"(?<!\\)&", row)
        if len(cells) > 8:
            raise ValueError("Too many alignment columns")
        grid.append([tile(cell) for cell in cells])
    widths = [
        max(row[j][0].width for row in grid if len(row) > j)
        for j in range(max(map(len, grid)))
    ]
    above = [max(im.height - d for im, d in row) for row in grid]
    below = [max(d for _, d in row) for row in grid]
    width, height = (
        sum(widths) + 8 * len(widths),
        sum(above) + sum(below) + 12 * len(rows),
    )
    if width * height > 4000000:
        raise ValueError("Alignment too large")
    image = Image.new("RGBA", (width, height))
    y = 6
    for line, asc, desc in zip(grid, above, below, strict=True):
        x = 4
        for j, (im, depth) in enumerate(line):
            pad = widths[j] - im.width if j % 2 == 0 and len(line) > 1 else 0
            image.paste(im, (x + pad, y + asc - im.height + depth))
            x += widths[j] + 8
        y += asc + desc + 12
    return image


def render(s, nested=False):
    buf = io.BytesIO()
    s = " ".join(s.strip().splitlines())
    if len(s) > 1024 or "$" in s:
        raise ValueError("Outside math subset")
    s = re.sub(r"\\limits(?![A-Za-z])", "", s)
    s = re.sub(r"\\tag\{([^{}]{1,32})\}", r"\\qquad(\1)", s)
    boxed = re.fullmatch(r"\\boxed\{(.*)\}", s)
    if boxed:
        s = boxed[1]
    group = re.fullmatch(r"\\begin\{(aligned|align\*?|gather\*?)\}(.*?)\\end\{\1\}", s)
    matrix = re.fullmatch(r"\\begin\{[bp]?matrix\}(.*?)\\end\{[bp]?matrix\}", s)
    if group:
        image = aligned(group[2])
    elif matrix:
        if nested:
            raise ValueError("Nested matrix")
        rows = [row.split("&") for row in matrix[1].split(r"\\")]
        if max(map(len, rows)) > 12 or len(rows) > 12:
            raise ValueError("Matrix too large")
        tiles = [
            [Image.open(io.BytesIO(render(x, True))).convert("RGBA") for x in row]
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
            for j, cell in enumerate(row):
                image.paste(cell, (12 + width * j, height * i + 4))
        for x, d in [(1, 6), (w - 2, -6)]:
            draw.line(
                [(x + d, 1), (x, 1), (x, h - 2), (x + d, h - 2)], fill="white", width=2
            )
    else:
        image, _ = tile(s)
    if boxed:
        frame = Image.new("RGBA", (image.width + 18, image.height + 16))
        frame.paste(image, (9, 8))
        ImageDraw.Draw(frame).rounded_rectangle(
            (1, 1, frame.width - 2, frame.height - 2), radius=3, outline="#a4b6ea"
        )
        image = frame
    image.save(buf, "png")
    return buf.getvalue()


out = {}
for formula in json.load(sys.stdin)[:64]:
    try:
        out[formula] = base64.b64encode(render(formula)).decode()
    except Exception:
        continue
print(json.dumps(out))
