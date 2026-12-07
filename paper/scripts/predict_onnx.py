"""Run released Tiny Generic with NumPy and ONNX Runtime."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort


def predict(model, support, labels, query):
    support = np.asarray(support, dtype=np.float32)
    labels = np.asarray(labels)
    query = np.asarray(query, dtype=np.float32)
    if (
        support.ndim != 2
        or query.ndim != 2
        or support.shape[1] != query.shape[1]
        or query.shape[0] == 0
    ):
        raise ValueError("Supply nonempty two-dimensional arrays with matching feature widths.")
    if labels.shape != (len(support),) or np.isinf(support).any() or np.isinf(query).any():
        raise ValueError("Check support labels and replace infinite input values.")
    classes, encoded = np.unique(labels, return_inverse=True)
    if len(classes) not in (2, 3):
        raise ValueError("The exported classifier supports two or three observed classes.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    x = np.concatenate((support, query), axis=0)[None]
    y = encoded.astype(np.int64)[None]
    logits = session.run(["logits"], {"x": x, "y": y})[0][0, :, : len(classes)]
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    return classes, z / z.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", nargs="?", type=Path, help="NPZ arrays named support, labels and query")
    p.add_argument("--model", type=Path, default=Path(__file__).parent / "model/tiny_generic.onnx")
    args = p.parse_args()
    if args.data:
        with np.load(args.data, allow_pickle=False) as data:
            classes, probability = predict(
                args.model, data["support"], data["labels"], data["query"]
            )
    else:
        rng = np.random.default_rng(12)
        support = rng.standard_normal((16, 6)).astype(np.float32)
        classes, probability = predict(args.model, support, np.arange(16) % 2, support[:1])
    print("Classes", classes.tolist())
    print("Probabilities", probability.tolist())
