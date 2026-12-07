import argparse

import torch

from nanomaternalpfn.export import export
from nanomaternalpfn.model import ModelConfig, NanoMaternalPFN

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = NanoMaternalPFN(ModelConfig(**state["config"]))
    model.load_state_dict(state["state_dict"], strict=True)
    export(model, args.output)
