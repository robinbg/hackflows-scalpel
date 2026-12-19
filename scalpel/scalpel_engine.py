"""Pure-NumPy inference for the trained 86,404-param Scalpel v2 pointer model.

The hfpool control-plane container intentionally does not depend on PyTorch.
This module loads scalpel_v2.npz (~318 KB) and reproduces the exact v2 forward:
char embedding -> 1-layer BiGRU -> 128->96->96 GELU projection -> start/end/keep/
attention heads -> 3-way router + confidence -> envelope/carve decoding.
"""
from __future__ import annotations

import ctypes
import math
import time
from pathlib import Path

import numpy as np

FIELDS = ["vendor", "invoice_no", "date", "total_amount", "email"]
ROUTE_NAMES = ["CLEAN", "DIRTY_PATCH", "NULL"]
VOCAB = 128
MAX_LEN = 768
ENVELOPE_WINDOW = 160
SQRT2 = math.sqrt(2.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _erf(x: np.ndarray) -> np.ndarray:
    """Abramowitz & Stegun 7.1.26 erf approximation (max error ~1.5e-7)."""
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
             - 0.284496736) * t + 0.254829592) * t
    return sign * (1.0 - poly * np.exp(-ax * ax))


def _gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + _erf(x / SQRT2))


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _gru_direction(x: np.ndarray, w_ih: np.ndarray, w_hh: np.ndarray,
                   b_ih: np.ndarray, b_hh: np.ndarray) -> np.ndarray:
    """Single-direction PyTorch GRU (r, z, n gate order), batch size 1."""
    t_len = x.shape[0]
    hidden = w_hh.shape[1]
    x_proj = x @ w_ih.T + b_ih
    h = np.zeros(hidden, dtype=np.float32)
    out = np.empty((t_len, hidden), dtype=np.float32)
    w_hh_t = w_hh.T
    for t in range(t_len):
        gi = x_proj[t]
        gh = h @ w_hh_t + b_hh
        r = _sigmoid(gi[:hidden] + gh[:hidden])
        z = _sigmoid(gi[hidden:2 * hidden] + gh[hidden:2 * hidden])
        n = np.tanh(gi[2 * hidden:] + r * gh[2 * hidden:])
        h = (1.0 - z) * n + z * h
        out[t] = h
    return out


def tokenize(text: str) -> list[int]:
    return [min(ord(c), VOCAB - 1) for c in text[:MAX_LEN]]


def _join_fragments(field: str, fragments: list[tuple[int, int]], text: str) -> str:
    if not fragments:
        return ""
    if field == "vendor":
        return " ".join(text[a:b + 1] for a, b in fragments)
    return "".join(text[a:b + 1] for a, b in fragments)


class ScalpelEngine:
    def __init__(self, weights_path: str | Path):
        self.weights_path = Path(weights_path)
        z = np.load(self.weights_path)
        self.emb = z["emb.weight"].astype(np.float32)
        self.gru_ih = z["gru.weight_ih_l0"].astype(np.float32)
        self.gru_hh = z["gru.weight_hh_l0"].astype(np.float32)
        self.gru_bih = z["gru.bias_ih_l0"].astype(np.float32)
        self.gru_bhh = z["gru.bias_hh_l0"].astype(np.float32)
        self.gru_ih_r = z["gru.weight_ih_l0_reverse"].astype(np.float32)
        self.gru_hh_r = z["gru.weight_hh_l0_reverse"].astype(np.float32)
        self.gru_bih_r = z["gru.bias_ih_l0_reverse"].astype(np.float32)
        self.gru_bhh_r = z["gru.bias_hh_l0_reverse"].astype(np.float32)
        self.p0_w = z["proj.0.weight"].astype(np.float32)
        self.p0_b = z["proj.0.bias"].astype(np.float32)
        self.p2_w = z["proj.2.weight"].astype(np.float32)
        self.p2_b = z["proj.2.bias"].astype(np.float32)
        self.q_start = z["q_start"].astype(np.float32)
        self.q_end = z["q_end"].astype(np.float32)
        self.q_keep = z["q_keep"].astype(np.float32)
        self.q_attn = z["q_attn"].astype(np.float32)
        self.r0_w = z["router.0.weight"].astype(np.float32)
        self.r0_b = z["router.0.bias"].astype(np.float32)
        self.r2_w = z["router.2.weight"].astype(np.float32)
        self.r2_b = z["router.2.bias"].astype(np.float32)
        self.param_count = 86404
        self.scale = math.sqrt(96.0)
        self.load_ms = 0.0
        self._fast = None
        so_path = self.weights_path.with_name("scalpel_fast.so")
        try:
            lib = ctypes.CDLL(str(so_path))
            lib.gru_forward.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_void_p,
            ]
            lib.gru_forward.restype = None
            self._fast = lib
        except OSError:
            self._fast = None
        # Ensure C-contiguous buffers for ctypes fast path.
        for name in ("emb", "gru_ih", "gru_hh", "gru_bih", "gru_bhh",
                     "gru_ih_r", "gru_hh_r", "gru_bih_r", "gru_bhh_r"):
            setattr(self, name, np.ascontiguousarray(getattr(self, name), dtype=np.float32))

    def _gru_bidir(self, x: np.ndarray) -> np.ndarray:
        t_len = x.shape[0]
        if self._fast is not None:
            xc = np.ascontiguousarray(x, dtype=np.float32)
            fwd = np.empty((t_len, 64), dtype=np.float32)
            rev = np.empty((t_len, 64), dtype=np.float32)
            self._fast.gru_forward(
                xc.ctypes.data, t_len, xc.shape[1], 64,
                self.gru_ih.ctypes.data, self.gru_hh.ctypes.data,
                self.gru_bih.ctypes.data, self.gru_bhh.ctypes.data,
                0, fwd.ctypes.data)
            self._fast.gru_forward(
                xc.ctypes.data, t_len, xc.shape[1], 64,
                self.gru_ih_r.ctypes.data, self.gru_hh_r.ctypes.data,
                self.gru_bih_r.ctypes.data, self.gru_bhh_r.ctypes.data,
                1, rev.ctypes.data)
            return np.concatenate([fwd, rev], axis=1)
        fwd = _gru_direction(x, self.gru_ih, self.gru_hh, self.gru_bih, self.gru_bhh)
        rev = _gru_direction(x[::-1], self.gru_ih_r, self.gru_hh_r,
                             self.gru_bih_r, self.gru_bhh_r)[::-1]
        return np.concatenate([fwd, rev], axis=1)

    def forward(self, text: str) -> dict:
        n_raw = len(text)
        text = text[:MAX_LEN]
        n = len(text)
        ids = np.zeros(MAX_LEN, dtype=np.int64)
        ids[:n] = tokenize(text)
        valid = np.zeros(MAX_LEN, dtype=bool)
        valid[:n] = True
        if n == 0:
            raise ValueError("text is empty")
        x = self.emb[ids]  # [T, 48]
        h = self._gru_bidir(x)  # [T, 128]
        x = _gelu(h @ self.p0_w.T + self.p0_b)
        x = x @ self.p2_w.T + self.p2_b  # [T, 96]
        pad_bias = np.where(valid, 0.0, -1e9).astype(np.float32)
        st = ((x @ self.q_start.T) / self.scale + pad_bias[:, None]).T  # [F, T]
        en = ((x @ self.q_end.T) / self.scale + pad_bias[:, None]).T
        keep = ((x @ self.q_keep.T) / self.scale).T
        attn_logits = (x @ self.q_attn.T) / self.scale + pad_bias[:, None]  # [T, F]
        attn_w = _softmax(attn_logits, axis=0)  # [T, F]
        h_field = attn_w.T @ x  # [F, 96]
        x_masked = np.where(valid[:, None], x, -1e9).astype(np.float32)
        h_doc = x_masked.max(axis=0)  # [96]
        s_p = _softmax(st, axis=1)
        e_p = _softmax(en, axis=1)
        s_max = s_p.max(axis=1, keepdims=True)
        e_max = e_p.max(axis=1, keepdims=True)
        s_ent = -(s_p * np.log(np.clip(s_p, 1e-9, 1.0))).sum(axis=1, keepdims=True)
        e_ent = -(e_p * np.log(np.clip(e_p, 1e-9, 1.0))).sum(axis=1, keepdims=True)
        h_doc_rep = np.broadcast_to(h_doc[None, :], (len(FIELDS), 96))
        router_in = np.concatenate([h_field, h_doc_rep, s_max, e_max, s_ent, e_ent], axis=1)
        router_hidden = _gelu(router_in @ self.r0_w.T + self.r0_b)
        router_out = router_hidden @ self.r2_w.T + self.r2_b
        route_logits = router_out[:, :3]
        route_probs = _softmax(route_logits, axis=1)
        conf = _sigmoid(router_out[:, 3])
        return {
            "start_logits": st, "end_logits": en, "keep_logits": keep,
            "route_logits": route_logits, "route_probs": route_probs,
            "conf": conf, "truncated": n_raw > MAX_LEN,
        }

    def predict(self, text: str, carve: bool = True) -> dict:
        t0 = time.perf_counter()
        out = self.forward(text)
        n = min(len(text), MAX_LEN)
        text_used = text[:MAX_LEN]
        fields_out = {}
        for fi, field in enumerate(FIELDS):
            r = int(np.argmax(out["route_logits"][fi]))
            conf = float(out["conf"][fi])
            row = {
                "field": field,
                "route": r,
                "route_name": ROUTE_NAMES[r],
                "route_probs": [round(float(v), 4) for v in out["route_probs"][fi]],
                "confidence": round(conf, 4),
                "value": None,
                "span": None,
                "fragments": [],
                "excised": [],
            }
            if r != 2:
                s = int(np.argmax(out["start_logits"][fi, :n]))
                hi = min(n, s + ENVELOPE_WINDOW)
                e = int(np.argmax(out["end_logits"][fi, s:hi])) + s if hi > s else s
                row["span"] = [s, e]
                if carve:
                    kp = _sigmoid(out["keep_logits"][fi, s:e + 1]) > 0.5
                    runs = []
                    run_start = None
                    for k, flag in enumerate(kp.tolist()):
                        if flag and run_start is None:
                            run_start = k
                        elif not flag and run_start is not None:
                            runs.append((s + run_start, s + k - 1))
                            run_start = None
                    if run_start is not None:
                        runs.append((s + run_start, e))
                    row["fragments"] = [[a, b] for a, b in runs]
                    excised = []
                    for (a1, b1), (a2, b2) in zip(runs[:-1], runs[1:]):
                        if b1 + 1 <= a2 - 1:
                            excised.append([b1 + 1, a2 - 1])
                    row["excised"] = excised
                    row["value"] = _join_fragments(field, runs, text_used)
                else:
                    row["fragments"] = [[s, e]]
                    row["value"] = text_used[s:e + 1]
                row["raw_slice"] = text_used[s:e + 1]
            fields_out[field] = row
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {"fields": fields_out, "latency_ms": round(elapsed_ms, 3),
                "truncated": bool(out["truncated"]), "input_chars": len(text),
                "model_params": self.param_count}


def sigmoid_scalar(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x)))))
