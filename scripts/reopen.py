"""Read the native smoke fixture through Jupyter Server's notebook loader."""

import sys
from pathlib import Path

from jupyter_server.services.contents.filemanager import FileContentsManager

path = Path(sys.argv[1])
manager = FileContentsManager(root_dir=str(path.parent))
model = manager.get(path.name, content=True)
assert model["type"] == "notebook" and not model.get("message")
cells = model["content"]["cells"]
assert len(cells) == 4 and cells[0]["source"] == "42"
assert not cells[3]["outputs"] and cells[3]["execution_count"] is None
assert cells[0]["outputs"][0]["data"]["text/plain"] == "42"
assert any("image/png" in o.get("data", {}) for o in cells[2]["outputs"])
print("Jupyter Server reopened code, execution result and PNG")
