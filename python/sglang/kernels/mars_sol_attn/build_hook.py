"""Build hook for the Mars SOL extensions.

Compiles the .hpcc sources with htcc into the runtime package dir
(multimodal_gen/runtime/layers/attention/mars_sol{,/quantization}/*.so) so
both install paths produce them:

- ``pip install -e .`` / wheel build of the sglang main package
  (python/setup.py runs this hook), and
- installing the sgl-kernel package (kernels/aot/setup.py, the only other
  native build step on a HPCC host).

Skipped when the runtime .so files already exist; run build.sh by hand to
force a rebuild. Foreign trees (no csrc/) and non-HPCC hosts (no htcc) are
ignored. stdlib-only: this runs inside setup.py where sglang is not
importable yet.
"""

import os
import subprocess
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_RUNTIME_DIR = _HERE.parents[1] / "multimodal_gen/runtime/layers/attention/mars_sol"
_SO_FILES = ("online.so", "sol_attn_fp8.so", "select_proxy.so", "anchor_proxy.so")


def ensure_built() -> None:
    if not (_HERE / "csrc").is_dir():
        return
    htcc = (
        Path(os.environ.get("HPCC_PATH", "/opt/hpcc"))
        / "htgpu_llvm"
        / "bin"
        / "htcc"
    )
    if not htcc.is_file():
        return  # not a HPCC host
    if all((_RUNTIME_DIR / name).exists() for name in _SO_FILES):
        return
    # pip build isolation hides torch from sys.executable (and its PYTHONPATH
    # sitecustomize hijacks spawned pythons); probe via metadata and fall back
    # to the conda python the HPCC images ship.
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in ("PYTHONPATH", "PYTHONHOME")
    }
    python_bin = sys.executable
    probe = subprocess.run(
        [
            python_bin,
            "-c",
            "import importlib.metadata; importlib.metadata.version('torch')",
        ],
        capture_output=True,
        env=env,
    )
    if probe.returncode != 0:
        python_bin = "/opt/conda/bin/python"
    print("Building mars_sol_attn extensions", file=sys.stderr)
    try:
        subprocess.run(
            ["bash", "build.sh"],
            cwd=_HERE,
            check=True,
            env=dict(env, PYTHON_BIN=python_bin),
        )
    except subprocess.CalledProcessError as exc:
        # mars_sol_attn backs multimodal_gen (image/video) attention, not the
        # text-generation path. Its build.sh defaults to vendor arch ids
        # (xcore1600) that are not valid htcc targets, so the build fails on
        # this stack. Warn and skip instead of aborting the whole sglang wheel
        # build; text generation is unaffected. Build by hand once a
        # compatible htcc target id/flags are available.
        print(
            f"WARNING: mars_sol_attn build skipped (exit {exc.returncode}); "
            "multimodal_gen SOL attention unavailable (text generation "
            "unaffected). See .build/mars_sol_attn build.log files.",
            file=sys.stderr,
        )
