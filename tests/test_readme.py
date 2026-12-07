"""Run the README example with a synthetic checkpoint fixture."""

import re
from pathlib import Path

import torch

from nanomaternalpfn import checkpoints
from nanomaternalpfn.model import ModelConfig, NanoMaternalPFN


def test_readme_example(tmp_path, monkeypatch):
    import hashlib
    from dataclasses import asdict

    name = "nanoMaternalPFN-Tiny-Generic-v2"
    path = tmp_path / "fixture.pt"
    config = ModelConfig()
    torch.save({"config": asdict(config), "state_dict": NanoMaternalPFN(config).state_dict()}, path)
    monkeypatch.setitem(
        checkpoints._WEIGHTS, name, (path.name, hashlib.sha256(path.read_bytes()).hexdigest())
    )
    monkeypatch.setenv("NANOMATERNALPFN_CHECKPOINT_DIR", str(tmp_path))
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    example = re.search(r"```python\n(.*?)\n```", readme, flags=re.DOTALL)
    assert example is not None
    namespace = {}
    exec(example.group(1), namespace)
    assert namespace["probabilities"].shape == (1, 2)
