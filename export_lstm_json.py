"""
Export lstm_weights.npz to JSON for the mobile app (utils/lstmPredict.ts).

Each matrix is flattened in row-major (C) order and rounded to 5 decimals.
Gate order inside W and b is i, f, o, g, as in lstm_model.py.

Usage:
  python export_lstm_json.py
  python export_lstm_json.py --npz lstm_weights.npz --out lstm_weights.json
"""

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DECIMALS = 5


def _flat(a: np.ndarray) -> list[float]:
    return [round(float(x), DECIMALS) for x in np.asarray(a, dtype=np.float64).ravel(order="C")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(HERE, "lstm_weights.npz"))
    ap.add_argument("--out", default=os.path.join(HERE, "lstm_weights.json"))
    args = ap.parse_args()

    with np.load(args.npz, allow_pickle=False) as data:
        vocab = [str(t) for t in data["vocab"]]
        p = {k: data[k] for k in ("E", "W", "b", "Wy", "by")}

    if vocab[0] != "<bos>":
        raise SystemExit(f'vocab[0] must be "<bos>", got {vocab[0]!r}')
    V, D = p["E"].shape
    H = p["Wy"].shape[1]
    expected = {"E": (V, D), "W": (4 * H, D + H), "b": (4 * H,), "Wy": (V, H), "by": (V,)}
    if V != len(vocab):
        raise SystemExit(f"E has {V} rows but vocab has {len(vocab)} entries")
    for k, shape in expected.items():
        if p[k].shape != shape:
            raise SystemExit(f"{k} has shape {p[k].shape}, expected {shape}")

    out = {
        "format": "vocalink-lstm-v1",
        "gate_order": "i,f,o,g",
        "vocab_size": V,
        "embed_dim": D,
        "hidden_dim": H,
        "vocab": vocab,
        **{k: _flat(v) for k, v in p.items()},
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))

    size = os.path.getsize(args.out)
    print(f"wrote {args.out}: {size:,} bytes ({size / 1024:.1f} KB), "
          f"vocab {V}, embed {D}, hidden {H}")


if __name__ == "__main__":
    main()
