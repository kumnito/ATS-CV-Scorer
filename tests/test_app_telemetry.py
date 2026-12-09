"""Gradio telemetry off whatever the environment (lot 5, defence in depth).

The Space sets GRADIO_ANALYTICS_ENABLED=False; app.py forces it too, before
importing Gradio: gradio/strings.py reads it at import time.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_app_forces_the_variable_before_importing_gradio():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    forced = 'os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"'
    assert forced in src
    assert src.index(forced) < src.index("import gradio")
    assert "analytics_enabled=False" in src


def test_app_import_disables_telemetry_even_if_the_environment_enables_it():
    # Separate process: app.py must win over GRADIO_ANALYTICS_ENABLED=True
    # set by the environment (a Space variable, for instance).
    code = (
        "import os, app, gradio.analytics as a; "
        "print(os.environ['GRADIO_ANALYTICS_ENABLED'], a.analytics_enabled(), "
        "app.demo.analytics_enabled)"
    )
    env = {**os.environ, "GRADIO_ANALYTICS_ENABLED": "True", "VISION_LLM_ENABLED": "false"}
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False False False"
