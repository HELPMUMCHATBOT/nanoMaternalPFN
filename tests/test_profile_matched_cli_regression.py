"""Prevent local Path imports from breaking the E4 multi-method CLI.

This catches the UnboundLocalError that stopped AWS evaluation attempt 3
before the CPU-only XGBoost verification could execute.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from scripts.experiments import profile_matched


def test_all_method_cli_resolves_module_level_path(monkeypatch, tmp_path):
    class Frozen:
        contexts = {"16": [[0, 1, 2, 3]]}
        y = __import__("numpy").array([0, 1, 0, 1])

    monkeypatch.setattr(profile_matched, "load_frozen", lambda _: Frozen())
    monkeypatch.setenv("NMPFN_CPU_XGBOOST_OVERLAY", str(tmp_path / "fake_cpu_overlay"))
    calls = []

    def fake_subprocess(cmd, capture_output, text, env):
        method = cmd[cmd.index("--method") + 1]
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"method": method}))
        calls.append((method, env))
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(profile_matched.subprocess, "run", fake_subprocess)
    outfile = tmp_path / "matched_cpu.json"
    profile_matched.main(
        [
            "--all",
            "--manifest",
            "synthetic-test-manifest.json",
            "--context",
            "16",
            "--methods",
            "logistic",
            "xgboost",
            "--warmup",
            "1",
            "--repeats",
            "10",
            "--out",
            str(outfile),
        ]
    )
    assert [record["method"] for record in json.loads(outfile.read_text())["method_results"]] == [
        "logistic",
        "xgboost",
    ]
    assert calls[0][1]["NMPFN_EVAL_DEVICE"] == "cpu"
    assert calls[1][1]["NMPFN_EVAL_DEVICE"] == "cpu"
    assert calls[1][1]["CUDA_VISIBLE_DEVICES"] == ""
    assert calls[1][1]["PYTHONPATH"].split(__import__("os").pathsep)[0] == str(
        (tmp_path / "fake_cpu_overlay").resolve()
    )
