import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "environments.py"


def call(root, action, value="", python=sys.executable, uv=True):
    return json.loads(
        subprocess.check_output(
            [sys.executable, "-I", str(SCRIPT)],
            cwd=root,
            input=json.dumps(
                dict(action=action, python=str(python), value=value, uv=uv)
            ).encode(),
        )
    )


def test_read_only_discovery(tmp_path):
    fake = tmp_path / ".venv/bin/python"
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\ntouch leaked\n")
    fake.chmod(0o755)
    assert str(fake) in call(tmp_path, "scan")["choices"]
    assert not (tmp_path / "leaked").exists()
    assert not call(tmp_path, "check")["writable"]
    assert "error" in call(tmp_path, "install", "numpy")
    assert "error" in call(tmp_path, "create", "../unsafe")
    assert "error" in call(tmp_path, "create", ".venv")
    assert fake.read_text().startswith("#!/bin/sh")


@pytest.mark.parametrize("use_uv", [True, False])
def test_venv(tmp_path, use_uv):
    if use_uv and not shutil.which("uv"):
        pytest.skip("uv unavailable")
    python = tmp_path / ".venv/bin/python"
    command = (
        ["uv", "venv", "--no-project", "--python", sys.executable]
        if use_uv
        else [sys.executable, "-I", "-m", "venv", "--without-pip"]
    )
    subprocess.run([*command, str(python.parent.parent)], check=True, cwd=tmp_path)
    info = call(tmp_path, "check", python=python)
    assert info["writable"]
    assert info["choices"][str(python)] == ("uv" if use_uv else "venv")
    assert "error" in call(tmp_path, "install", "--system", python)
    assert "error" in call(tmp_path, "remove", "pip; exit", python)
    assert os.path.samefile(info["prefix"], python.parent.parent)
