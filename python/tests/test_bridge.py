import json
import select
import subprocess
import sys
from pathlib import Path

import psutil
import pytest


@pytest.fixture
def kernel(tmp_path):
    p = subprocess.Popen(
        [sys.executable, "-u", "-I", str(Path(__file__).parents[1] / "bridge.py")],
        cwd=tmp_path,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )

    def send(cmd="run", code="", **kw):
        p.stdin.write(
            (
                json.dumps(
                    dict(cmd=cmd, code=code, key="x", v=1, python=sys.executable, **kw)
                )
                + "\n"
            ).encode()
        )
        p.stdin.flush()

    def until(event="done"):
        out = []
        while True:
            assert select.select([p.stdout], [], [], 40)[0], out
            item = json.loads(p.stdout.readline())
            out.append(item)
            if item["event"] == event:
                return out
            assert item["event"] not in ("warning", "crash"), out

    try:
        yield send, until
    finally:
        p.stdin.close()
        p.wait(12)
        assert p.returncode == 0


def test_real(kernel):
    send, until = kernel
    send(code="x=41")
    assert until()[-1]["count"] == 1
    send(code="print(x+1)")
    assert until()[1]["output"]["text"].strip() == "42"
    send(code="import matplotlib.pyplot as plt; plt.plot([x,0]); plt.show()")
    assert any("image/png" in a.get("output", {}).get("data", {}) for a in until())
    send(code="print(input('Number?'))")
    until("prompt")
    send("input", text="seven")
    assert "seven" in str(until())
    send(code="import time; time.sleep(90)")
    until("busy")
    import time

    time.sleep(0.25)
    send("interrupt")
    assert "KeyboardInterrupt" in str(until())
    send("restart")
    until("reset")
    send(code="x")
    events = until()
    pid = next(e["pid"] for e in events if e["event"] == "ready")
    assert "NameError" in str(events)
    send(code="import os;os._exit(2)")
    until("crash")
    assert not psutil.pid_exists(pid)
    send(code="2+2")
    assert until()[-1]["status"] == "ok"


def test_lens(kernel):
    send, until = kernel
    src = json.loads(
        (Path(__file__).parents[2] / "examples/makemore.ipynb").read_text()
    )["cells"][1]["source"]
    send(code="".join(src), mode="visualize")
    data = next(e["data"] for e in until() if e["event"] == "lens")
    assert len([e for e in data["trace"] if e["phase"] == "update"]) == 5
    send("inspect", name="W1", grad=True)
    assert until("lens")[-1]["data"]["object"]["shape"] == [30, 100]


def test_no_auto_trace_and_output_messages(kernel):
    send, until = kernel
    send(code="import sys;print('_axon' in globals(), 'torch' in sys.modules)")
    assert "False False" in str(until())
    send(
        code="from IPython.display import display, clear_output\na=display(1,display_id=True)\na.update(2)\nclear_output(wait=True)\nprint(3)"
    )
    events = until()
    assert [e["output"]["output_type"] for e in events if e["event"] == "output"] == [
        "display_data",
        "update_display_data",
        "clear_output",
        "stream",
    ]
