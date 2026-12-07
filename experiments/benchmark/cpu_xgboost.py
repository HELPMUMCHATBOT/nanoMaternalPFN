#!/usr/bin/env python3
"""Install and verify a CPU-only XGBoost overlay for *isolated* E4 benchmarks.

The long retrospective GPU evaluation keeps the original versioned xgboost
distribution. Only E4's XGBoost child process prepends this overlay on
PYTHONPATH. The CPU library must be built without CUDA. A CPU-only device
parameter alone is NOT sufficient on the observed SageMaker image.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path


def cpu_overlay_env(base: dict[str, str], overlay: Path) -> dict[str, str]:
    env = dict(base)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["NMPFN_EVAL_DEVICE"] = "cpu"
    env["NMPFN_CPU_XGBOOST_OVERLAY"] = str(overlay.resolve())
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(overlay.resolve()), env.get("PYTHONPATH", "")) if part
    )
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


PROBE_CODE = """
import json
from pathlib import Path
import numpy as np
import xgboost
from xgboost import XGBClassifier
import os

overlay = Path(os.environ['NMPFN_CPU_XGBOOST_OVERLAY']).resolve()
loaded = Path(xgboost.__file__).resolve()
if not loaded.is_relative_to(overlay):
    raise RuntimeError(f'Incorrect XGBoost import location: {loaded}; expected {overlay}')
build = xgboost.build_info()
if build.get('USE_CUDA') is not False:
    raise RuntimeError('XGBoost CPU-only overlay unexpectedly has CUDA enabled: ' + repr(build))
x = np.array([[i % 5, i / 2] for i in range(24)], dtype=np.float32)
y = np.array([i % 2 for i in range(24)], dtype=np.int32)
model = XGBClassifier(n_estimators=8, n_jobs=1, tree_method='hist',
                      device='cpu', eval_metric='logloss')
model.fit(x, y)
device = json.loads(model.get_booster().save_config())['learner']['generic_param']['device']
if device != 'cpu':
    raise RuntimeError(f'XGBoost reported device={device}, not CPU')
print(json.dumps({'version': xgboost.__version__, 'cuda_enabled': False,
                  'device': device, 'library': build.get('libxgboost'),
                  'module_path': str(loaded)}))
"""


def prepare_cpu_overlay(overlay: Path, *, expected_version: str | None = None) -> dict:
    if platform.system() != "Linux":
        raise RuntimeError("XGBoost CPU-wheel preflight is for Linux SageMaker/CI, not Mac")
    version = expected_version or importlib.metadata.version("xgboost")
    if not version or any(ch not in "0123456789." for ch in version):
        raise RuntimeError(f"Unrecognized XGBoost version: {version!r}")
    if overlay.exists() and any(overlay.iterdir()):
        raise RuntimeError(f"Refusing to overwrite existing E4 package overlay: {overlay}")
    overlay.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-deps",
        "--no-cache-dir",
        "--only-binary=:all:",
        "--target",
        str(overlay),
        f"xgboost-cpu=={version}",
    ]
    print("INSTALL OFFICIAL CPU-ONLY XGBOOST (ISOLATED)", version, flush=True)
    subprocess.run(cmd, check=True)
    env = cpu_overlay_env(os.environ, overlay)
    proc = subprocess.run(
        [sys.executable, "-c", PROBE_CODE],
        check=True,
        text=True,
        capture_output=True,
        env=env,
        timeout=120,
    )
    verified = json.loads(proc.stdout.strip().splitlines()[-1])
    if verified["version"] != version:
        raise RuntimeError("GPU-vs-CPU XGBoost version mismatch")
    print("VERIFIED CPU-ONLY XGBOOST LIBRARY", json.dumps(verified), flush=True)
    return verified


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--overlay", type=Path, required=True)
    args = p.parse_args()
    prepare_cpu_overlay(args.overlay)


if __name__ == "__main__":
    main()
