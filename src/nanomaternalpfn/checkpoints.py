"""Resolve the two published-paper checkpoint identities."""

import hashlib
import os
from pathlib import Path

_WEIGHTS = {
    "nanoMaternalPFN-Tiny-Generic-v2": (
        "tiny_generic.best.inference.pt",
        "439b4cbdc752ffd4e8370361fe6689d2c9aa0a56ff79d7b9abfdafff594be381",
    ),
    "nanoMaternalPFN-Tiny-Mix70-v2": (
        "tiny_mixture.best.inference.pt",
        "9925caf0c78c88ab34e89826bae669fd6342c234ce1c4fc2ae29494576ca640b",
    ),
}


def load_checkpoint(name: str, directory=None) -> Path:
    """Return a hash-verified local checkpoint, or fetch it with the optional hub extra."""
    filename, expected = _WEIGHTS[name]
    root = Path(directory or os.environ.get("NANOMATERNALPFN_CHECKPOINT_DIR", "checkpoints"))
    path = root / filename
    if not path.is_file():
        if directory is not None:
            raise FileNotFoundError(path)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise FileNotFoundError(f"Place {filename} in {root} or install the hub extra") from exc
        path = Path(hf_hub_download("HelpMumAfrica/nanoMaternalPFN", filename))
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checkpoint checksum mismatch for {filename}")
    return path
