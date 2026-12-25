"""Convert a local zed-symbols 1.2.0 checkout into AXON's embedded icon map."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
theme = json.loads((root / "icon_themes/symbols-icon-theme.json").read_text())[
    "themes"
][0]
icons = {}


def icon(path):
    key = Path(path).stem
    svg = (root / path).read_text()
    assert icons.setdefault(key, svg) == svg
    return key


def folder(pair):
    return [icon(pair["collapsed"]), icon(pair["expanded"])]


for name, entry in theme["file_icons"].items():
    icons[name] = (root / entry["path"]).read_text()

data = {
    "default_folder": folder(theme["directory_icons"]),
    "folders": {
        name.lower(): folder(v) for name, v in theme["named_directory_icons"].items()
    },
    "names": {name.lower(): v for name, v in theme["file_stems"].items()},
    "suffixes": {name.lower(): v for name, v in theme["file_suffixes"].items()},
    "icons": icons,
}
# These two mappings reference missing IDs in 1.2.0.
icons["git"] = (root / "icons/files/git.svg").read_text()
data["suffixes"]["less"] = data["suffixes"]["css"]
dest = Path(__file__).resolve().parents[1] / "assets"
(dest / "symbols.json").write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
(dest / "licenses/Symbols-MIT.txt").write_bytes((root / "LICENSE").read_bytes())
