"""Export a trained Scalpel v2 PyTorch checkpoint to the compact NumPy .npz.

The demo backend runs on pure NumPy (+ optional C GRU) and does not need
PyTorch at serving time. Both files are byte-for-byte the same float32 weights.

Usage:
    python training/export_npz.py \
        --ckpt weights/scalpel_v2.pt \
        --out scalpel/scalpel_v2.npz
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

KEYS = [
    "emb.weight",
    "gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0",
    "gru.weight_ih_l0_reverse", "gru.weight_hh_l0_reverse",
    "gru.bias_ih_l0_reverse", "gru.bias_hh_l0_reverse",
    "proj.0.weight", "proj.0.bias", "proj.2.weight", "proj.2.bias",
    "q_start", "q_end", "q_keep", "q_attn",
    "router.0.weight", "router.0.bias", "router.2.weight", "router.2.bias",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="weights/scalpel_v2.pt")
    ap.add_argument("--out", default="scalpel/scalpel_v2.npz")
    ap.add_argument("--train-script", default=str(Path(__file__).with_name("scalpel_v2_train.py")))
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("scalpel_v2_train", args.train_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = mod.ScalpelPointerV2()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    sd = model.state_dict()

    arrays = {}
    for k in KEYS:
        assert k in sd, k
        arrays[k] = sd[k].detach().cpu().numpy().astype(np.float32)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    print(f"wrote {out} ({out.stat().st_size} bytes), arrays={len(arrays)}")


if __name__ == "__main__":
    main()
