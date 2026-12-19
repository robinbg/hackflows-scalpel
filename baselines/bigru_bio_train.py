"""Classic BiGRU-BIO token-classification baseline (~86K params).

Fair-comparison design:
- Same synthetic data generator and exact same training mix as Scalpel v2:
  16,000 docs, seed 23, augment_noise=True, 1,800 steps, batch 48.
- Same character embedding (48) + 1-layer BiGRU + 96-dim projection backbone;
  GRU hidden=74 + 11-tag head gives 85,883 params (vs Scalpel v2's 86,404).
- Standard BIO tagging for 5 fields (O + B/I per field), no pointer envelope,
  no q_keep carving and no explicit field-level NULL/route head.
- Decoding: contiguous B/I runs per field; multiple spans of the same field are
  merged exactly like Scalpel's fragment joiner (vendor with space, others concat).
- Evaluated with the same canonical value scorer as every external baseline,
  both raw (extraction only) and after the same 0-token rule_demo normalizer.

Run (single GPU node):
    python bigru_bio_train.py --out out --train-size 16000 --steps 1800 --batch 48 --augment-noise
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "training"))
sys.path.insert(0, str(HERE.parent))
import scalpel_v2_train as tr  # noqa: E402
from eval_common import (FIELDS, canonical, field_success, sample_indices,  # noqa: E402
                         score_suite, truths_of)
try:
    from scalpel.rules import patch_field
except Exception:
    from rules import patch_field  # job upload puts rules.py next to this script

TAGS = 1 + 2 * len(FIELDS)
B_TAG = {f: 1 + 2 * i for i, f in enumerate(FIELDS)}
I_TAG = {f: 2 + 2 * i for i, f in enumerate(FIELDS)}


class CharBiGRUBIO(nn.Module):
    def __init__(self, vocab_size=128, emb_dim=48, gru_hidden=74, proj_dim=96,
                 num_tags=TAGS):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, gru_hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(
            nn.Linear(gru_hidden * 2, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.head = nn.Linear(proj_dim, num_tags)

    def forward(self, char_ids):
        h, _ = self.gru(self.emb(char_ids))
        return self.head(self.proj(h))


def labels_tensor(examples):
    y = torch.full((len(examples), tr.MAX_LEN), -100, dtype=torch.long)
    for i, ex in enumerate(examples):
        n = min(len(ex["text"]), tr.MAX_LEN)
        y[i, :n] = 0  # O tag for every real token; -100 only for padding
        for fi, f in enumerate(FIELDS):
            for s, e in ex["keep_intervals"][fi]:
                if s is None or e is None:
                    continue
                y[i, s] = 1 + 2 * fi
                if e > s:
                    y[i, s + 1:e + 1] = 2 + 2 * fi
    return y


_ALREADY_VALID = {
    "vendor": None,
    "invoice_no": None,
    "date": None,
    "total_amount": None,
    "email": None,
}
import re  # noqa: E402

_ALREADY_VALID = {
    "vendor": re.compile(r".+"),
    "invoice_no": re.compile(r"[A-Z]{2,10}-\d{4,12}"),
    "date": re.compile(r"\d{4}-\d{2}-\d{2}"),
    "total_amount": re.compile(r"\d{1,3}(?:,\d{3})*\.\d{2}|\d+\.\d{2}"),
    "email": re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+"),
}


def normalize_value(field: str, raw):
    """0-token Tier-1 normalization (same semantics as regex_rule / rule_demo)."""
    if raw is None:
        return None
    raw = raw.strip()
    if not raw:
        return None
    if _ALREADY_VALID[field].fullmatch(raw):
        return raw
    res = patch_field(field, raw)
    val = res.get("value")
    if res.get("needs_llm") and val is None:
        return None
    return val if val is not None else raw


def join_spans(field, spans, text):
    if not spans:
        return None
    if field == "vendor":
        return " ".join(text[s:e + 1].strip() for s, e in spans)
    return "".join(text[s:e + 1] for s, e in spans)


def decode_docs(logits, probs, texts):
    """Decode [B,T,C] logits/probs into per-doc raw/rule values, spans, confidence."""
    pred = logits.argmax(-1).cpu().numpy()
    prob = probs.cpu().numpy()
    out = []
    for i, text in enumerate(texts):
        n = min(len(text), tr.MAX_LEN)
        p = prob[i, :n]
        pr = pred[i, :n]
        raw_vals, rule_vals, spans_by_field, confs = {}, {}, {}, {}
        for fi, f in enumerate(FIELDS):
            btag, itag = 1 + 2 * fi, 2 + 2 * fi
            spans = []
            cur = None
            for t in range(n):
                tag = int(pr[t])
                if tag == btag:
                    if cur is not None:
                        spans.append(cur)
                    cur = [t, t]
                elif tag == itag:
                    if cur is None:
                        cur = [t, t]
                    else:
                        cur[1] = t
                else:
                    if cur is not None:
                        spans.append(cur)
                        cur = None
            if cur is not None:
                spans.append(cur)
            spans_by_field[f] = spans
            raw = join_spans(f, spans, text[:n])
            raw_vals[f] = raw
            rule_vals[f] = normalize_value(f, raw)
            if spans:
                idxs = [t for a, b in spans for t in range(a, b + 1)]
                confs[f] = float(np.mean(p[idxs, pr[idxs]]))
            else:
                p_field = p[:, btag] + p[:, itag]
                confs[f] = float(max(0.0, 1.0 - float(p_field.max(initial=0.0))))
        out.append({"raw": raw_vals, "rule": rule_vals,
                    "spans": spans_by_field, "conf": confs})
    return out


def span_iou(a, b):
    if a is None or b is None:
        return 0.0
    ia = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - ia
    return ia / max(1, union)


def ece_from_conf(confs, correct, bins=10):
    if not confs:
        return 0.0
    confs = np.asarray(confs, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - confs[m].mean())
    return float(ece)


def selective_risk(confs, correct, coverage):
    n = len(confs)
    order = sorted(range(n), key=lambda i: confs[i], reverse=True)
    k = max(1, int(n * coverage))
    return {"coverage": round(k / n, 4),
            "risk": round(1.0 - sum(correct[i] for i in order[:k]) / k, 4)}


@torch.no_grad()
def evaluate_model(model, data, device, batch_size=128, save_sample=False):
    model.eval()
    preds_raw, preds_rule, truths, confs, ok_rule_all = [], [], [], [], []
    kind_stats = {k: {"n": 0, "raw_val_ok": 0, "rule_val_ok": 0, "loc_ok": 0,
                      "iou_sum": 0.0, "null_ok": 0, "fragmented": 0}
                  for k in ("clean", "split", "dirty", "null")}
    sample_rows = []
    for start in range(0, len(data), batch_size):
        chunk = data[start:start + batch_size]
        x = torch.stack([e["x"] for e in chunk]).to(device)
        texts = [e["text"] for e in chunk]
        logits = model(x)
        probs = torch.softmax(logits.float(), dim=-1)
        decoded = decode_docs(logits, probs, texts)
        for j, (ex, d) in enumerate(zip(chunk, decoded)):
            preds_raw.append(d["raw"])
            preds_rule.append(d["rule"])
            truths.append(truths_of(ex))
            for fi, f in enumerate(FIELDS):
                kind = ex["kinds"][fi]
                raw_ok = field_success(f, d["raw"][f], ex["truths"][fi])
                rule_ok = field_success(f, d["rule"][f], ex["truths"][fi])
                st = kind_stats[kind]
                st["n"] += 1
                st["raw_val_ok"] += int(raw_ok)
                st["rule_val_ok"] += int(rule_ok)
                confs.append(d["conf"][f])
                ok_rule_all.append(int(rule_ok))
                spans = d["spans"][f]
                env = ex["envelopes"][fi]
                if kind == "split" and len(spans) >= 2:
                    st["fragmented"] += 1
                if kind == "dirty":
                    merged = (min(a for a, _ in spans), max(b for _, b in spans)) if spans else None
                    iou = span_iou(merged, env)
                    st["iou_sum"] += iou
                    st["loc_ok"] += int(iou >= 0.8)
                if kind == "null":
                    st["null_ok"] += int(len(spans) == 0)
            if save_sample:
                sample_rows.append({
                    "index": start + j, "suite": ex.get("mode"),
                    "raw": d["raw"], "rule": d["rule"], "conf": d["conf"],
                    "spans": d["spans"], "truths": truths_of(ex),
                    "kinds": {f: ex["kinds"][fi] for fi, f in enumerate(FIELDS)},
                })
    raw_score = score_suite(preds_raw, truths)
    rule_score = score_suite(preds_rule, truths)
    confs_arr = np.asarray(confs, dtype=np.float64)
    ok_arr = np.asarray(ok_rule_all, dtype=np.float64)
    ece = ece_from_conf(confs, ok_rule_all)
    brier = float(np.mean((confs_arr - ok_arr) ** 2))
    high = [(c, y) for c, y in zip(confs, ok_rule_all) if c >= 0.9]
    per_kind = {}
    for k, st in kind_stats.items():
        n = max(1, st["n"])
        per_kind[k] = {
            "n": st["n"],
            "raw_value_success": round(st["raw_val_ok"] / n, 4),
            "rule_value_success": round(st["rule_val_ok"] / n, 4),
            "loc_ok": round(st["loc_ok"] / n, 4) if k == "dirty" else None,
            "iou_mean": round(st["iou_sum"] / n, 4) if k == "dirty" else None,
            "null_ok": round(st["null_ok"] / n, 4) if k == "null" else None,
            "fragmented": round(st["fragmented"] / n, 4) if k == "split" else None,
        }
    return {
        "n": len(data),
        "raw": raw_score,
        "rule": rule_score,
        "per_kind": per_kind,
        "calibration_rule_success": {
            "ece": round(ece, 4), "brier": round(brier, 4),
            "mean_confidence": round(float(confs_arr.mean()), 4),
            "high_conf_90": {
                "coverage": round(len(high) / max(1, len(confs)), 4),
                "success": round(sum(y for _, y in high) / max(1, len(high)), 4),
            },
            "selective_80": selective_risk(confs, ok_rule_all, 0.8),
            "selective_90": selective_risk(confs, ok_rule_all, 0.9),
        },
    }, sample_rows


@torch.no_grad()
def quick_val(model, data, device):
    m, _ = evaluate_model(model, data, device)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("HFPOOL_OUTPUT_DIR", "out"))
    ap.add_argument("--train-size", type=int, default=16000)
    ap.add_argument("--eval-size", type=int, default=400)
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--augment-noise", action="store_true")
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--scalpel-ckpt", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    model = CharBiGRUBIO().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[bio] device={device} name={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'} "
          f"params={n_params:,}", flush=True)
    assert n_params == 85883, n_params

    print("[bio] generating datasets...", flush=True)
    train_data = tr.make_dataset(args.train_size, seed=23, mode=None,
                                 augment_noise=args.augment_noise)
    val_data = tr.make_dataset(args.eval_size, seed=123, mode=None)
    suites = {
        "clean": tr.make_dataset(args.eval_size, seed=101, mode="clean"),
        "split": tr.make_dataset(args.eval_size, seed=102, mode="split"),
        "dirty": tr.make_dataset(args.eval_size, seed=103, mode="dirty"),
        "null": tr.make_dataset(args.eval_size, seed=104, mode="null"),
        "mixed": tr.make_dataset(args.eval_size, seed=105, mode=None),
        "ood_split": tr.make_dataset(args.eval_size, seed=106, mode="split",
                                     split_noises=tr.SPLIT_NOISES_OOD),
    }
    print(f"[bio] data ready in {time.time() - t_start:.1f}s", flush=True)

    x_train = torch.stack([e["x"] for e in train_data]).to(device)
    y_train = labels_tensor(train_data).to(device)
    n = x_train.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    weight = torch.tensor([1.0] + [2.0] * (TAGS - 1), device=device)
    history = []
    best_score, best_step, best_state = -1.0, 0, None
    t_train = time.time()
    running_loss, running_n = 0.0, 0
    for step in range(1, args.steps + 1):
        model.train()
        idx = torch.randint(0, n, (args.batch,), device=device)
        xb, yb = x_train[idx], y_train[idx]
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, TAGS), yb.reshape(-1),
                               ignore_index=-100, weight=weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = args.lr * tr.lr_mult(step, args.steps, warmup=80)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        running_loss += float(loss.item())
        running_n += 1
        if step % 100 == 0:
            print(f"[bio] step {step}/{args.steps} loss={running_loss / running_n:.4f} "
                  f"lr={lr:.5f} elapsed={time.time() - t_train:.1f}s", flush=True)
            running_loss, running_n = 0.0, 0
        if step % args.eval_every == 0 or step == args.steps:
            vm, _ = evaluate_model(model, val_data, device, args.eval_batch)
            score = vm["rule"]["field_success"] + 0.25 * vm["rule"]["exact_all_fields"]
            history.append({
                "step": step, "val_field_success_raw": vm["raw"]["field_success"],
                "val_exact_raw": vm["raw"]["exact_all_fields"],
                "val_field_success_rule": vm["rule"]["field_success"],
                "val_exact_rule": vm["rule"]["exact_all_fields"],
                "val_ece_rule": vm["calibration_rule_success"]["ece"],
                "score": round(score, 4),
            })
            print(f"[bio] VAL step {step}: raw={vm['raw']['field_success']:.4f}/"
                  f"{vm['raw']['exact_all_fields']:.4f} rule={vm['rule']['field_success']:.4f}/"
                  f"{vm['rule']['exact_all_fields']:.4f} ece={vm['calibration_rule_success']['ece']:.4f}",
                  flush=True)
            if score > best_score:
                best_score, best_step = score, step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_seconds = round(time.time() - t_train, 2)
    print(f"[bio] training done in {train_seconds}s; best step={best_step} score={best_score:.4f}", flush=True)

    # Restore best validation checkpoint for all reported suite evaluations.
    if best_state is not None:
        model.load_state_dict(best_state)
    metrics = {
        "method": "bigru_bio_86k",
        "config": vars(args),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "param_count": n_params,
        "train_seconds": train_seconds,
        "total_seconds": round(time.time() - t_start, 2),
        "best_step": best_step,
        "history": history,
        "suites": {},
        "sample": {},
    }
    sample_idx = sample_indices(len(suites["mixed"]), k=min(100, len(suites["mixed"])))
    for name, data in suites.items():
        keep_sample = name in ("mixed", "ood_split")
        m, rows = evaluate_model(model, data, device, args.eval_batch, save_sample=keep_sample)
        metrics["suites"][name] = m
        print(f"[bio] {name:10s} raw={m['raw']['field_success']:.4f}/{m['raw']['exact_all_fields']:.4f} "
              f"rule={m['rule']['field_success']:.4f}/{m['rule']['exact_all_fields']:.4f} "
              f"ece={m['calibration_rule_success']['ece']:.4f}", flush=True)
        if keep_sample:
            row_by_idx = {r["index"]: r for r in rows}
            metrics["sample"][name] = [row_by_idx[i] for i in sample_idx]
            sample_sample_score = score_suite(
                [row_by_idx[i]["rule"] for i in sample_idx],
                [row_by_idx[i]["truths"] for i in sample_idx])
            metrics["sample"][name] = {
                "indices": sample_idx,
                "score_rule": sample_sample_score,
                "rows": [row_by_idx[i] for i in sample_idx],
            }

    torch.save({
        "stage": "bigru-bio-86k",
        "model_config": {"vocab_size": 128, "emb_dim": 48, "gru_hidden": 74,
                         "proj_dim": 96, "num_tags": TAGS},
        "fields": FIELDS, "tags": {"O": 0, **{f"B-{f}": B_TAG[f] for f in FIELDS},
                                   **{f"I-{f}": I_TAG[f] for f in FIELDS}},
        "param_count": n_params,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }, out / "bigru_bio.pt")

    # Latency on the same node for BiGRU-BIO and (if provided) Scalpel v2.
    if not args.skip_latency:
        latency = {"device": metrics["device"], "bigru_bio": {}}
        for dev_name, dev in (("cuda", device), ("cpu", torch.device("cpu"))):
            if dev_name == "cuda" and device.type != "cuda":
                continue
            m2 = CharBiGRUBIO()
            m2.load_state_dict({k: v.detach().cpu() for k, v in model.state_dict().items()})
            m2.to(dev)
            if dev_name == "cpu":
                old = torch.get_num_threads()
                torch.set_num_threads(1)
            latency["bigru_bio"][dev_name] = tr.measure_latency(m2, dev)
            latency["bigru_bio"][dev_name + "_throughput"] = (
                tr.measure_throughput(m2, dev, batch=64 if dev_name == "cuda" else 32))
            if dev_name == "cpu":
                torch.set_num_threads(old)
        if args.scalpel_ckpt and Path(args.scalpel_ckpt).exists():
            ck = torch.load(args.scalpel_ckpt, map_location="cpu", weights_only=False)
            sp = tr.ScalpelPointerV2()
            sp.load_state_dict(ck["state_dict"])
            latency["scalpel_v2"] = {}
            for dev_name, dev in (("cuda", device), ("cpu", torch.device("cpu"))):
                if dev_name == "cuda" and device.type != "cuda":
                    continue
                sp_copy = tr.ScalpelPointerV2()
                sp_copy.load_state_dict(ck["state_dict"])
                sp_copy.to(dev)
                if dev_name == "cpu":
                    old = torch.get_num_threads()
                    torch.set_num_threads(1)
                latency["scalpel_v2"][dev_name] = tr.measure_latency(sp_copy, dev)
                latency["scalpel_v2"][dev_name + "_throughput"] = (
                    tr.measure_throughput(sp_copy, dev, batch=64 if dev_name == "cuda" else 32))
                if dev_name == "cpu":
                    torch.set_num_threads(old)
        metrics["latency_comparison"] = latency
        print("[bio] latency:", json.dumps(latency)[:500], flush=True)

    metrics["total_seconds"] = round(time.time() - t_start, 2)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "predictions_sample.json").write_text(
        json.dumps(metrics["sample"], ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact human-readable report.
    lines = [
        "# BiGRU-BIO 86K baseline report", "",
        f"- Device: {metrics['device']}; params: {n_params:,}; train loop: {train_seconds}s; "
        f"total: {metrics['total_seconds']}s; best step: {best_step}",
        f"- Training: same 16,000-doc poisoned mix (seed 23, augment_noise={bool(args.augment_noise)}), "
        f"{args.steps} steps, batch={args.batch}, lr={args.lr}",
        "", "| Suite | raw field / exact | +rule_demo field / exact | ECE (+rule) |",
        "| --- | --- | --- | --- |",
    ]
    for s in ("clean", "split", "dirty", "null", "mixed", "ood_split"):
        m = metrics["suites"][s]
        lines.append(f"| {s} | {m['raw']['field_success']:.4f} / {m['raw']['exact_all_fields']:.4f} | "
                     f"{m['rule']['field_success']:.4f} / {m['rule']['exact_all_fields']:.4f} | "
                     f"{m['calibration_rule_success']['ece']:.4f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[bio] DONE", flush=True)


if __name__ == "__main__":
    main()
