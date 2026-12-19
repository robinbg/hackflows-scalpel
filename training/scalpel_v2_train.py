"""Scalpel v2 training: 86K Envelope + Carve + Router pointer network.

Exactly follows the agreed v2 design:
- Backbone/pointer heads are the 72,576-parameter v1 (char emb 48, BiGRU 64,
  Linear 128->96->96, learned q_start/q_end for 5 fields).
- New modules (+13,828 params, total 86,404):
  * q_keep[5,96]: per-character keep/carve logits inside a predicted envelope
  * q_attn[5,96] + router Linear(196->64->4): {CLEAN, DIRTY_PATCH, NULL} + confidence
- Warm start: train v1 on clean synthetic invoices, load its shared weights into v2.
- Poisoned training mix: 35% clean, 25% split by page/confidential noise,
  25% OCR/non-extractive dirty spans, 15% ghost-missing fields with decoys.
- Losses: multi-positive span LogSumExp + within-envelope keep BCE + route CE +
  Brier calibration against no-grad decoded field success.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

FIELDS = ["vendor", "invoice_no", "date", "total_amount", "email"]
FIELD_TO_ID = {f: i for i, f in enumerate(FIELDS)}
ROUTE_NAMES = ["CLEAN", "DIRTY_PATCH", "NULL"]
ROUTE_CLEAN, ROUTE_DIRTY, ROUTE_NULL = 0, 1, 2
VENDORS = ["Acme Cloud", "Nova Robotics", "Blue Harbor Ltd", "Sunrise Labs", "Orbit Systems"]
VENDORS_LONG = ["Acme Cloud Systems", "Nova Robotics International", "Blue Harbor Logistics Ltd"]
VOCAB, PAD = 128, 0
MAX_LEN = 768
MAX_SPAN = 48        # v1 decode window
ENVELOPE_WINDOW = 160
SPLIT_NOISES = [
    "\n--- PAGE 2 ---\n",
    "\n[CONFIDENTIAL]\n",
    "  |  ",
    "\n<!-- ad: buy now -->\n",
    "\n=== PAGE 3 ===\n",
]
SPLIT_NOISES_OOD = [
    "\n~~~~ TRANSMISSION RESUMED ~~~~\n",
    "\n[SCAN GAP: RETAIN ORIGINAL]\n",
    " // telemetry checksum noise // ",
    "\n<<< MARGIN TELEMETRY >>>\n",
]
NOISE_WORDS = [
    "page", "continued", "section", "scan", "invoice", "document", "attachment",
    "archive", "ledger", "record", "line", "break", "header", "footer", "copy",
    "note", "separator", "marker", "offset", "stamp", "transmission", "resumed",
    "telemetry", "checksum", "margin", "gap", "retain", "original", "do not pay",
    "internal use", "auto generated", "see attachment", "keep for record",
    "ocr artifact", "summary header", "page split", "routing slip", "printed copy",
    "forwarded message", "confidential", "buy now", "system", "batch", "file",
    "item", "field", "value", "transfer", "receipt", "statement", "balance",
    "account", "reference", "pending", "review", "draft", "final", "temporary",
    "generated", "printed", "digitized", "verified", "unrelated", "ignore",
    "parsing", "internal", "slip", "noise", "metadata", "banner", "notice",
]
NOISE_SYMBOLS = "-_=~|:/.<>*#!+"


def random_split_noise(rng: random.Random) -> str:
    """Diverse boilerplate generator used only for training augmentation."""
    kind = rng.choice(["banner", "bracket", "comment", "symbol", "label"])
    words = [rng.choice(NOISE_WORDS) for _ in range(rng.randint(2, 5))]
    phrase = " ".join(words)
    if kind == "banner":
        ch = rng.choice(["-", "=", "*", "~", "#"])
        bar = ch * rng.randint(2, 5)
        return "\n" + bar + " " + phrase.upper() + " " + bar + "\n"
    if kind == "bracket":
        return "\n[" + phrase.upper() + "]\n"
    if kind == "comment":
        return "\n<!-- " + phrase + " -->\n"
    if kind == "label":
        return "\n" + rng.choice(["NOTE:", "REF:", "MARK:", "SCAN:"]) + " " + phrase.upper() + "\n"
    n = rng.randint(6, 24)
    return " " + "".join(rng.choice(NOISE_SYMBOLS) for _ in range(n)) + " "


def tokenize(text: str) -> list[int]:
    # Same character mapping as the original RLCP v1 script.
    return [min(ord(c), VOCAB - 1) for c in text]


def pad_x(tokens: list[int]) -> torch.Tensor:
    return torch.tensor(tokens + [PAD] * (MAX_LEN - len(tokens)), dtype=torch.long)


def make_record(rng: random.Random) -> dict[str, str]:
    vendor = rng.choice(VENDORS + VENDORS_LONG)
    subtotal = rng.randint(50, 9999) + rng.randint(0, 99) / 100.0
    total = round(subtotal * 1.08, 2)
    return {
        "vendor": vendor,
        "invoice_no": "INV-" + str(rng.randint(100000, 999999)),
        "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "total_amount": f"{total:,.2f}",
        "email": rng.choice(["billing", "ap", "finance", "ops"])
                 + str(rng.randint(1, 99)) + "@" + rng.choice(["example.com", "acme-mail.com"]),
    }


def base_render(rec: dict[str, str], rng: random.Random):
    """Render an invoice-like dirty HTML/log doc; each field occurs exactly once."""
    order = FIELDS[:]
    rng.shuffle(order)
    parts: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    pos = 0

    def add(s: str) -> None:
        nonlocal pos
        parts.append(s)
        pos += len(s)

    add("<div class='invoice' data-verified='true'>\n")
    for f in order:
        noise = rng.choice(["", " [auto-parsed]", " (OCR)"])
        if rng.random() < 0.3:
            add("<!-- checksum:" + "".join(rng.choice("0123456789abcdef") for _ in range(6)) + " -->\n")
        if rng.random() < 0.55:
            add(f"<p>{f.upper()} :: ")
            s = pos
            add(rec[f])
            spans[f] = (s, pos - 1)
            add(noise + "</p>\n")
        else:
            add(f"LOG 2026 INFO field={f} value=")
            s = pos
            add(rec[f])
            spans[f] = (s, pos - 1)
            add(noise + "\n")
    add("</div>\nStatus: " + rng.choice(["PAID", "PENDING", "VERIFIED"]) + "\n")
    return "".join(parts), spans


def ocr_corrupt(s: str, rng: random.Random, table: dict[str, str], p: float = 0.65) -> str:
    out = []
    for ch in s:
        if ch in table and rng.random() < p:
            out.append(table[ch])
        else:
            out.append(ch)
    return "".join(out)


def make_dirty_value(field: str, clean: str, rng: random.Random) -> str:
    if field == "invoice_no":
        mapped = ocr_corrupt(clean, rng, {"0": "O", "1": "l", "2": "Z"}, 0.55)
        mapped = mapped.replace("-", " - ")
        return mapped if mapped != clean else clean.replace("-", " - ")
    if field == "date":
        if rng.random() < 0.55:
            mapped = ocr_corrupt(clean, rng, {"0": "O", "1": "l", "2": "Z"}, 0.6)
            return mapped if mapped != clean else clean.replace("2026", "2O26")
        return rng.choice(["Due next Friday", "Net 15 from receipt", "End of next month"])
    if field == "total_amount":
        if rng.random() < 0.6:
            mapped = ocr_corrupt(clean, rng, {"0": "O", "5": "S", "1": "l"}, 0.7)
            prefix = rng.choice(["$", "S", "$ "])
            return prefix + (mapped if mapped != clean else clean.replace("0", "O"))
        total = float(clean.replace(",", ""))
        a = round(total * rng.uniform(0.55, 0.85), 2)
        b = round(total - a, 2)
        return f"${a:,.2f} + ${b:,.2f} tax"
    if field == "email":
        mapped = clean.replace("@", " [at] ").replace(".", " (dot) ")
        if rng.random() < 0.5:
            # Keep only letters before digits so the value is not a verbatim substring.
            local, domain = clean.split("@", 1)
            local = "".join(c for c in local if not c.isdigit()) or "billing"
            mapped = local + " [at] " + domain.replace(".", " (dot) ")
        return mapped
    raise ValueError(field)


def make_null_decoy(field: str, rng: random.Random) -> str:
    decoys = {
        "email": ["https://www.acme.com/support", "contact portal only", "[no email on file]"],
        "total_amount": ["Tel: 400-800-1234", "see supplier portal", "[amount withheld]"],
        "vendor": ["N/A", "See supplier portal", "[redacted]"],
        "date": ["TBD", "[not provided]", "pending"],
        "invoice_no": ["pending", "N/A", "[missing]"],
    }
    return rng.choice(decoys[field])


def _finish_example(text: str, field_info: dict[str, dict], rng: random.Random):
    if len(text) > MAX_LEN:
        raise ValueError("document exceeds MAX_LEN")
    routes = [field_info[f]["route"] for f in FIELDS]
    kinds = [field_info[f]["kind"] for f in FIELDS]
    truths = [field_info[f]["truth"] for f in FIELDS]
    raw_truths = [field_info[f]["raw_truth"] for f in FIELDS]
    envelopes = [field_info[f]["envelope"] for f in FIELDS]
    keep_intervals = [field_info[f]["keep_intervals"] for f in FIELDS]
    return {
        "text": text, "x": pad_x(tokenize(text)), "routes": routes, "kinds": kinds,
        "truths": truths, "raw_truths": raw_truths, "envelopes": envelopes,
        "keep_intervals": keep_intervals, "mode": field_info.get("_mode", "clean"),
    }


def make_clean_example(rng: random.Random) -> dict:
    rec = make_record(rng)
    text, spans = base_render(rec, rng)
    info = {"_mode": "clean"}
    for f in FIELDS:
        s, e = spans[f]
        info[f] = {"route": ROUTE_CLEAN, "kind": "clean", "truth": rec[f],
                   "raw_truth": rec[f], "envelope": (s, e),
                   "keep_intervals": [(s, e)]}
    return _finish_example(text, info, rng)


def make_poisoned_example(rng: random.Random, mode: str | None = None,
                          split_noises: list[str] | None = None,
                          augment_noise: bool = False) -> dict:
    rec = make_record(rng)
    text0, spans0 = base_render(rec, rng)

    def pick_noise() -> str:
        if split_noises is not None:
            return rng.choice(split_noises)
        if augment_noise and rng.random() < 0.8:
            return random_split_noise(rng)
        return rng.choice(SPLIT_NOISES)
    if mode is None:
        mode = rng.choices(["clean", "split", "dirty", "null"], weights=[35, 25, 25, 15], k=1)[0]
    edits = []          # (start, end_exclusive, replacement, field, tmp_info)
    info = {"_mode": mode}

    def add_edit(field: str, s: int, e: int, replacement: str, tmp: dict) -> None:
        edits.append((s, e + 1, replacement, field, tmp))

    if mode == "clean":
        pass
    elif mode == "split":
        n = rng.choice([1, 2, 2])
        chosen = rng.sample(FIELDS, k=n)
        for f in chosen:
            s, e = spans0[f]
            val = rec[f]
            sep_mode = False
            if f == "vendor" and " " in val.strip():
                spaces = [i for i, ch in enumerate(val) if ch == " " and 0 < i < len(val) - 1]
                if spaces:
                    cut = rng.choice(spaces)
                    left, right = val[:cut], val[cut + 1:]
                    sep_mode = True
            if not sep_mode:
                cut = rng.randint(2, max(2, len(val) - 2)) if len(val) > 4 else max(1, len(val) // 2)
                left, right = val[:cut], val[cut:]
            noise = pick_noise()
            rep = left + noise + right
            rel_keep = [(0, len(left) - 1),
                        (len(left) + len(noise), len(left) + len(noise) + len(right) - 1)]
            tmp = {"route": ROUTE_CLEAN, "kind": "split", "truth": val, "raw_truth": val,
                   "env_rel": (0, len(rep) - 1), "keep_rel": rel_keep, "noise_rel": (len(left), len(left) + len(noise) - 1)}
            add_edit(f, s, e, rep, tmp)
    elif mode == "dirty":
        n = rng.choice([1, 2])
        chosen = rng.sample(["invoice_no", "date", "total_amount", "email"], k=n)
        for f in chosen:
            s, e = spans0[f]
            raw = make_dirty_value(f, rec[f], rng)
            tmp = {"route": ROUTE_DIRTY, "kind": "dirty", "truth": rec[f], "raw_truth": raw,
                   "env_rel": (0, len(raw) - 1), "keep_rel": [(0, len(raw) - 1)], "noise_rel": None}
            add_edit(f, s, e, raw, tmp)
    elif mode == "null":
        n = rng.choice([1, 2])
        chosen = rng.sample(FIELDS, k=n)
        for f in chosen:
            s, e = spans0[f]
            decoy = make_null_decoy(f, rng)
            tmp = {"route": ROUTE_NULL, "kind": "null", "truth": None, "raw_truth": None,
                   "env_rel": None, "keep_rel": [], "noise_rel": None}
            add_edit(f, s, e, decoy, tmp)
    else:
        raise ValueError(mode)

    edits.sort(key=lambda x: x[0])
    parts: list[str] = []
    old_to_new: dict[int, int] = {}
    cur_old = 0
    field_tmp: dict[str, dict] = {}
    for s, e, rep, f, tmp in edits:
        base_new = sum(len(p) for p in parts)
        for p in range(cur_old, s + 1):
            old_to_new[p] = base_new + (p - cur_old)
        parts.append(text0[cur_old:s])
        rep_start = sum(len(p) for p in parts)
        parts.append(rep)
        tmp = dict(tmp)
        if tmp["env_rel"] is not None:
            tmp["envelope"] = (rep_start + tmp["env_rel"][0], rep_start + tmp["env_rel"][1])
            tmp["keep_intervals"] = [(rep_start + a, rep_start + b) for a, b in tmp["keep_rel"]]
            if tmp.get("noise_rel") is not None:
                tmp["noise_span"] = (rep_start + tmp["noise_rel"][0], rep_start + tmp["noise_rel"][1])
            else:
                tmp["noise_span"] = None
        else:
            tmp["envelope"] = None
            tmp["keep_intervals"] = []
            tmp["noise_span"] = None
        tmp.pop("env_rel", None)
        tmp.pop("keep_rel", None)
        tmp.pop("noise_rel", None)
        field_tmp[f] = tmp
        cur_old = e
    base_new = sum(len(p) for p in parts)
    for p in range(cur_old, len(text0) + 1):
        old_to_new[p] = base_new + (p - cur_old)
    parts.append(text0[cur_old:])
    text = "".join(parts)

    for f in FIELDS:
        if f in field_tmp:
            info[f] = field_tmp[f]
            continue
        s0, e0 = spans0[f]
        s, e = old_to_new[s0], old_to_new[e0 + 1] - 1
        info[f] = {"route": ROUTE_CLEAN, "kind": "clean", "truth": rec[f],
                   "raw_truth": rec[f], "envelope": (s, e),
                   "keep_intervals": [(s, e)], "noise_span": None}
    return _finish_example(text, info, rng)


def make_dataset(n: int, seed: int, mode: str | None = None,
                 split_noises: list[str] | None = None,
                 augment_noise: bool = False) -> list[dict]:
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        try:
            out.append(make_clean_example(rng) if mode == "clean"
                       else make_poisoned_example(rng, mode, split_noises=split_noises,
                                                  augment_noise=augment_noise))
        except (ValueError, RecursionError):
            continue
    return out


class PointerV1(nn.Module):
    """Exact v1 72,576-param model for warm starting the shared backbone/heads."""

    def __init__(self, vocab_size=128, emb_dim=48, gru_hidden=64, proj_dim=96,
                 num_fields=len(FIELDS)):
        super().__init__()
        self.proj_dim = proj_dim
        self.scale = math.sqrt(proj_dim)
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.gru = nn.GRU(emb_dim, gru_hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(
            nn.Linear(gru_hidden * 2, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.q_start = nn.Parameter(torch.randn(num_fields, proj_dim) * 0.05)
        self.q_end = nn.Parameter(torch.randn(num_fields, proj_dim) * 0.05)

    def forward(self, char_ids):
        valid_mask = char_ids != PAD
        pad_bias = (~valid_mask).unsqueeze(1) * -1e9
        h, _ = self.gru(self.emb(char_ids))
        x = self.proj(h)
        start_logits = torch.einsum("btd,fd->bft", x, self.q_start) / self.scale + pad_bias
        end_logits = torch.einsum("btd,fd->bft", x, self.q_end) / self.scale + pad_bias
        return start_logits, end_logits


class ScalpelPointerV2(nn.Module):
    """86,404 params: v1 backbone + q_keep + q_attn + 3-way router/calibration."""

    def __init__(self, vocab_size=128, emb_dim=48, gru_hidden=64, proj_dim=96,
                 num_fields=len(FIELDS)):
        super().__init__()
        self.proj_dim = proj_dim
        self.scale = math.sqrt(proj_dim)
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.gru = nn.GRU(emb_dim, gru_hidden, batch_first=True, bidirectional=True)
        self.proj = nn.Sequential(
            nn.Linear(gru_hidden * 2, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim),
        )
        self.q_start = nn.Parameter(torch.randn(num_fields, proj_dim) * 0.05)
        self.q_end = nn.Parameter(torch.randn(num_fields, proj_dim) * 0.05)
        # v2 increments
        self.q_keep = nn.Parameter(torch.randn(num_fields, proj_dim) * 0.02)
        self.q_attn = nn.Parameter(torch.randn(num_fields, proj_dim) * 0.02)
        self.router = nn.Sequential(
            nn.Linear(proj_dim * 2 + 4, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

    def forward(self, char_ids):
        valid_mask = char_ids != PAD
        pad_bias = (~valid_mask).unsqueeze(1) * -1e9
        h, _ = self.gru(self.emb(char_ids))
        x = self.proj(h)
        start_logits = torch.einsum("btd,fd->bft", x, self.q_start) / self.scale + pad_bias
        end_logits = torch.einsum("btd,fd->bft", x, self.q_end) / self.scale + pad_bias
        keep_logits = torch.einsum("btd,fd->bft", x, self.q_keep) / self.scale
        attn_logits = torch.einsum("btd,fd->bft", x, self.q_attn) / self.scale + pad_bias
        attn_w = F.softmax(attn_logits, dim=-1)
        h_field = torch.einsum("bft,btd->bfd", attn_w, x)
        x_masked = x.masked_fill(~valid_mask.unsqueeze(-1), -1e9)
        h_doc = x_masked.max(dim=1).values.unsqueeze(1).expand_as(h_field)
        s_p = F.softmax(start_logits, dim=-1)
        e_p = F.softmax(end_logits, dim=-1)
        s_max = s_p.max(dim=-1, keepdim=True).values
        e_max = e_p.max(dim=-1, keepdim=True).values
        s_ent = -(s_p * s_p.clamp_min(1e-9).log()).sum(dim=-1, keepdim=True)
        e_ent = -(e_p * e_p.clamp_min(1e-9).log()).sum(dim=-1, keepdim=True)
        router_in = torch.cat([h_field, h_doc, s_max, e_max, s_ent, e_ent], dim=-1)
        router_out = self.router(router_in)
        return {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "keep_logits": keep_logits,
            "route_logits": router_out[..., :3],
            "conf_prob": torch.sigmoid(router_out[..., 3]),
        }


def load_warm_start(model: ScalpelPointerV2, ckpt_path: Path, device) -> list[str]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_sd = ckpt.get("state_dict", ckpt)
    own = model.state_dict()
    loaded = []
    for k in ("emb.weight", "gru.weight_ih_l0", "gru.weight_hh_l0", "gru.bias_ih_l0",
              "gru.bias_hh_l0", "gru.weight_ih_l0_reverse", "gru.weight_hh_l0_reverse",
              "gru.bias_ih_l0_reverse", "gru.bias_hh_l0_reverse",
              "proj.0.weight", "proj.0.bias", "proj.2.weight", "proj.2.bias",
              "q_start", "q_end"):
        if k in base_sd and k in own:
            own[k] = base_sd[k].to(device)
            loaded.append(k)
    model.load_state_dict(own)
    return loaded


def collate(data: list[dict], idx, device):
    items = [data[int(i)] for i in idx]
    bx = torch.stack([it["x"] for it in items]).to(device)
    routes = torch.tensor([it["routes"] for it in items], dtype=torch.long, device=device)
    texts = [it["text"] for it in items]
    kinds = [it["kinds"] for it in items]
    truths = [it["truths"] for it in items]
    raw_truths = [it["raw_truths"] for it in items]
    envelopes = [it["envelopes"] for it in items]
    keep_intervals = [it["keep_intervals"] for it in items]
    noise_spans = [[None] * len(FIELDS) for _ in items]
    return {"x": bx, "routes": routes, "texts": texts, "kinds": kinds, "truths": truths,
            "raw_truths": raw_truths, "envelopes": envelopes,
            "keep_intervals": keep_intervals, "noise_spans": noise_spans}


def multi_positive_lse(scores, pos_mask, present_mask, valid_mask):
    neg = -1e9
    valid = valid_mask[:, None, :]
    lse_all = torch.logsumexp(scores.masked_fill(~valid, neg), dim=-1)
    safe_pos = pos_mask & valid
    lse_pos = torch.logsumexp(scores.masked_fill(~safe_pos, neg), dim=-1)
    row = lse_all - lse_pos
    return (row * present_mask.float()).sum() / present_mask.float().sum().clamp(min=1.0)


def build_keep_targets(envelopes, keep_intervals, batch_size, device):
    k_mask = torch.zeros(batch_size, len(FIELDS), MAX_LEN, dtype=torch.bool)
    k_target = torch.zeros(batch_size, len(FIELDS), MAX_LEN, dtype=torch.float32)
    for b in range(batch_size):
        for f in range(len(FIELDS)):
            env = envelopes[b][f]
            if env is None:
                continue
            s, e = max(0, env[0]), min(MAX_LEN - 1, env[1])
            if e < s:
                continue
            k_mask[b, f, s:e + 1] = True
            for a, z in keep_intervals[b][f]:
                a, z = max(s, a), min(e, z)
                if z >= a:
                    k_target[b, f, a:z + 1] = 1.0
    return k_mask.to(device), k_target.to(device)


def join_fragments(field: str, fragments, text: str) -> str:
    if not fragments:
        return ""
    if field == "vendor":
        return " ".join(text[a:b + 1] for a, b in fragments)
    return "".join(text[a:b + 1] for a, b in fragments)


def span_iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ia = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - ia
    return ia / max(1, union)


@torch.no_grad()
def decode_batch(out: dict, texts: list[str], carve: bool = True,
                 envelope_window: int = ENVELOPE_WINDOW):
    st = out["start_logits"].cpu()
    en = out["end_logits"].cpu()
    keep = out["keep_logits"].cpu()
    route_pred = out["route_logits"].argmax(-1).cpu()
    conf = out["conf_prob"].cpu()
    b, nf, _ = st.shape
    all_rows = []
    for i in range(b):
        n = len(texts[i])
        rows = []
        for f in range(nf):
            r = int(route_pred[i, f])
            row = {"route": r, "route_name": ROUTE_NAMES[r], "conf": float(conf[i, f]),
                   "span": None, "value": None, "fragments": [], "excised": []}
            if r != ROUTE_NULL:
                s = int(st[i, f, :n].argmax())
                hi = min(n, s + envelope_window)
                e = int(en[i, f, s:hi].argmax()) + s if hi > s else s
                row["span"] = (s, e)
                if carve:
                    kp = (torch.sigmoid(keep[i, f, s:e + 1]) > 0.5).tolist()
                    runs, start_run = [], None
                    for k, flag in enumerate(kp):
                        if flag and start_run is None:
                            start_run = k
                        elif not flag and start_run is not None:
                            runs.append((s + start_run, s + k - 1))
                            start_run = None
                    if start_run is not None:
                        runs.append((s + start_run, e))
                    row["fragments"] = runs
                    for a, z in zip(runs[:-1], runs[1:]):
                        if z[0] + 1 <= a[0] - 1:
                            row["excised"].append((z[0] + 1, a[0] - 1))
                    row["value"] = join_fragments(FIELDS[f], runs, texts[i])
                else:
                    row["fragments"] = [(s, e)]
                    row["value"] = texts[i][s:e + 1]
            rows.append(row)
        all_rows.append(rows)
    return all_rows


def compute_field_success(decoded, batch, carve: bool = True):
    bsize = len(decoded)
    hit = torch.zeros(bsize, len(FIELDS), dtype=torch.float32)
    details = []
    for i in range(bsize):
        drow = []
        for f in range(len(FIELDS)):
            r = decoded[i][f]
            kind = batch["kinds"][i][f]
            truth = batch["truths"][i][f]
            raw_truth = batch["raw_truths"][i][f]
            gt_env = batch["envelopes"][i][f]
            route_ok = (r["route"] == int(batch["routes"][i, f].item()))
            value_ok = False
            loc_ok = False
            if kind in ("clean", "split"):
                value_ok = (r["value"] == truth)
                ok = route_ok and value_ok
            elif kind == "dirty":
                # For carving ablation, localization still uses the raw outer span text.
                loc_ok = (r["span"] is not None and
                          span_iou(r["span"], gt_env) >= 0.8)
                value_ok = loc_ok
                ok = route_ok and loc_ok
            else:  # null
                ok = route_ok and r["route"] == ROUTE_NULL
            hit[i, f] = 1.0 if ok else 0.0
            drow.append({"route_ok": bool(route_ok), "value_ok": bool(value_ok),
                         "loc_ok": bool(loc_ok), "success": bool(ok)})
        details.append(drow)
    return hit, details


def scalpel_losses(out, batch, args, device):
    bx = batch["x"]
    bsize = bx.shape[0]
    valid = bx != PAD
    routes = batch["routes"]
    present = routes != ROUTE_NULL
    starts_lists = [[[] for _ in FIELDS] for _ in range(bsize)]
    ends_lists = [[[] for _ in FIELDS] for _ in range(bsize)]
    ps = torch.zeros(bsize, len(FIELDS), MAX_LEN, dtype=torch.bool)
    pe = torch.zeros(bsize, len(FIELDS), MAX_LEN, dtype=torch.bool)
    for i in range(bsize):
        for f in range(len(FIELDS)):
            env = batch["envelopes"][i][f]
            if env is None:
                continue
            s, e = env
            ps[i, f, s] = True
            pe[i, f, e] = True
            starts_lists[i][f].append(s)
            ends_lists[i][f].append(e)
    ps, pe = ps.to(device), pe.to(device)
    l_start = multi_positive_lse(out["start_logits"], ps, present, valid)
    l_end = multi_positive_lse(out["end_logits"], pe, present, valid)
    k_mask, k_target = build_keep_targets(batch["envelopes"], batch["keep_intervals"], bsize, device)
    if k_mask.any():
        pos_weight = torch.tensor(args.keep_pos_weight, device=device)
        bce = F.binary_cross_entropy_with_logits(
            out["keep_logits"], k_target, reduction="none", pos_weight=pos_weight)
        l_keep = (bce * k_mask.float()).sum() / k_mask.float().sum().clamp(min=1.0)
    else:
        l_keep = out["keep_logits"].sum() * 0.0
    class_w = torch.tensor([1.0, args.route_dirty_weight, args.route_null_weight], device=device)
    l_route = F.cross_entropy(out["route_logits"].reshape(-1, 3), routes.reshape(-1), weight=class_w)
    with torch.no_grad():
        decoded = decode_batch(out, batch["texts"], carve=True)
        hit, _ = compute_field_success(decoded, batch)
        hit = hit.to(device)
    # IMPORTANT: Brier must stay outside no_grad so the calibration logit learns.
    l_brier = ((out["conf_prob"] - hit) ** 2).mean()
    total = (l_start + l_end + args.keep_weight * l_keep
             + args.route_weight * l_route + args.cal_weight * l_brier)
    parts = {"start": float(l_start.item()), "end": float(l_end.item()),
             "keep": float(l_keep.item()), "route": float(l_route.item()),
             "brier": float(l_brier.item())}
    return total, parts, hit


def lr_mult(step: int, total: int, warmup: int = 80) -> float:
    if step < warmup:
        return max(0.05, (step + 1) / warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _pos_masks_from_envelopes(batch, device):
    bsize = len(batch["texts"])
    ps = torch.zeros(bsize, len(FIELDS), MAX_LEN, dtype=torch.bool)
    pe = torch.zeros(bsize, len(FIELDS), MAX_LEN, dtype=torch.bool)
    for i in range(bsize):
        for f in range(len(FIELDS)):
            env = batch["envelopes"][i][f]
            if env is not None:
                ps[i, f, env[0]] = True
                pe[i, f, env[1]] = True
    return ps.to(device), pe.to(device)


def v1_losses(st, en, batch, device):
    valid = batch["x"] != PAD
    present = torch.ones(valid.shape[0], len(FIELDS), dtype=torch.bool, device=device)
    ps, pe = _pos_masks_from_envelopes(batch, device)
    return multi_positive_lse(st, ps, present, valid) + multi_positive_lse(en, pe, present, valid)


@torch.no_grad()
def eval_v1(model, data, device, batch_size=128):
    model.eval()
    total = len(data)
    field_ok, exact, kinds_stats = 0, 0, defaultdict(lambda: [0, 0])
    for start in range(0, total, batch_size):
        idx = list(range(start, min(total, start + batch_size)))
        batch = collate(data, idx, device)
        st, en = model(batch["x"])
        st_c, en_c = st.cpu(), en.cpu()
        for i in range(len(idx)):
            text = batch["texts"][i]
            n = len(text)
            all_ok = True
            for f in range(len(FIELDS)):
                s = int(st_c[i, f, :n].argmax())
                hi = min(n, s + MAX_SPAN)
                e = int(en_c[i, f, s:hi].argmax()) + s if hi > s else s
                pred = text[s:e + 1]
                truth = batch["truths"][i][f]
                ok = (truth is not None and pred == truth)
                field_ok += int(ok)
                all_ok = all_ok and ok
                k = batch["kinds"][i][f]
                kinds_stats[k][0] += 1
                kinds_stats[k][1] += int(ok)
            exact += int(all_ok)
    return {
        "n": total,
        "field_success": round(field_ok / max(1, total * len(FIELDS)), 4),
        "exact_all_fields": round(exact / max(1, total), 4),
        "per_kind_success": {k: round(v[1] / max(1, v[0]), 4) for k, v in kinds_stats.items()},
    }


def train_v1_warmup(model, train_data, val_data, args, device, tag="v1-warmup"):
    opt = torch.optim.Adam(model.parameters(), lr=args.warmup_lr)
    best_score, best_state, history = -1e9, None, []
    model.train()
    for step in range(1, args.warmup_steps + 1):
        for g in opt.param_groups:
            g["lr"] = args.warmup_lr * lr_mult(step - 1, args.warmup_steps,
                                               warmup=min(60, args.warmup_steps // 5))
        idx = torch.randint(0, len(train_data), (args.batch,)).tolist()
        batch = collate(train_data, idx, device)
        st, en = model(batch["x"])
        loss = v1_losses(st, en, batch, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step == args.warmup_steps or step % args.warmup_eval_every == 0:
            ev = eval_v1(model, val_data, device, batch_size=args.eval_batch)
            if ev["field_success"] > best_score:
                best_score, best_state = ev["field_success"], cpu_state(model)
            history.append({"step": step, "loss": round(float(loss.item()), 4), **ev})
            print(f"[{tag}] step {step:4d} loss={loss.item():.4f} "
                  f"val_clean_exact={ev['exact_all_fields']:.3f} val_field={ev['field_success']:.3f}",
                  flush=True)
            model.train()
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_field_success": round(best_score, 4), "history": history}


def ece_from_conf(confs, correct, bins=10):
    confs = torch.as_tensor(confs, dtype=torch.float32)
    correct = torch.as_tensor(correct, dtype=torch.float32)
    ece, n = 0.0, len(confs)
    if n == 0:
        return 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
        if m.any():
            ece += (m.float().sum() / n) * abs(correct[m].mean() - confs[m].mean())
    return float(ece)


def selective_risk(confs, correct, coverage: float):
    n = len(confs)
    if n == 0:
        return {"coverage": 0.0, "risk": 0.0}
    order = sorted(range(n), key=lambda i: confs[i], reverse=True)
    k = max(1, int(n * coverage))
    risk = 1.0 - sum(correct[i] for i in order[:k]) / k
    return {"coverage": round(k / n, 4), "risk": round(risk, 4)}


@torch.no_grad()
def evaluate_v2(model, data, device, args, carve=True, keep_predictions=0):
    model.eval()
    total = len(data)
    confs, successes = [], []
    route_conf = [[0, 0, 0] for _ in range(3)]
    kind_stats = defaultdict(lambda: {"n": 0, "success": 0, "route_ok": 0,
                                      "value_ok": 0, "loc_ok": 0, "iou_sum": 0.0,
                                      "fragmented": 0})
    all_exact, field_ok = 0, 0
    samples = []
    for start in range(0, total, args.eval_batch):
        idx = list(range(start, min(total, start + args.eval_batch)))
        batch = collate(data, idx, device)
        out = model(batch["x"])
        decoded = decode_batch(out, batch["texts"], carve=carve)
        hit, details = compute_field_success(decoded, batch, carve=carve)
        for i in range(len(idx)):
            all_ok = True
            rows = []
            for f in range(len(FIELDS)):
                r = decoded[i][f]
                d = details[i][f]
                kind = batch["kinds"][i][f]
                gt_route = int(batch["routes"][i, f].item())
                route_conf[gt_route][r["route"]] += 1
                st = kind_stats[kind]
                st["n"] += 1
                st["success"] += int(d["success"])
                st["route_ok"] += int(d["route_ok"])
                st["value_ok"] += int(d["value_ok"])
                st["loc_ok"] += int(d["loc_ok"])
                if kind == "dirty":
                    st["iou_sum"] += span_iou(r["span"], batch["envelopes"][i][f])
                if kind == "split" and len(r["fragments"]) >= 2:
                    st["fragmented"] += 1
                confs.append(float(r["conf"]))
                successes.append(int(d["success"]))
                field_ok += int(d["success"])
                all_ok = all_ok and d["success"]
                if len(samples) < keep_predictions:
                    rows.append({"field": FIELDS[f], "kind": kind,
                                 "gt_route": ROUTE_NAMES[gt_route],
                                 "pred_route": r["route_name"],
                                 "conf": round(float(r["conf"]), 4),
                                 "truth": batch["truths"][i][f],
                                 "raw_truth": batch["raw_truths"][i][f],
                                 "value": r["value"], "span": r["span"],
                                 "fragments": r["fragments"], "excised": r["excised"],
                                 "success": d["success"]})
            all_exact += int(all_ok)
            if len(samples) < keep_predictions:
                samples.append({"mode": data[idx[i]].get("mode"), "text": batch["texts"][i],
                                "fields": rows})
    ece = ece_from_conf(confs, successes)
    brier = float(torch.tensor([(c - y) ** 2 for c, y in zip(confs, successes)]).mean())
    high = [(c, y) for c, y in zip(confs, successes) if c >= 0.9]
    per_kind = {}
    for kind in ("clean", "split", "dirty", "null"):
        st = kind_stats[kind]
        n = max(1, st["n"])
        per_kind[kind] = {
            "n": st["n"],
            "success": round(st["success"] / n, 4),
            "route_ok": round(st["route_ok"] / n, 4),
            "value_ok": round(st["value_ok"] / n, 4),
            "loc_ok": round(st["loc_ok"] / n, 4),
            "iou_mean": round(st["iou_sum"] / n, 4) if kind == "dirty" else None,
            "fragmented": round(st["fragmented"] / n, 4) if kind == "split" else None,
        }
    n_fields = max(1, total * len(FIELDS))
    return {
        "n": total, "carve": carve,
        "field_success": round(field_ok / n_fields, 4),
        "exact_all_fields": round(all_exact / max(1, total), 4),
        "route_accuracy": round(sum(route_conf[i][i] for i in range(3)) / n_fields, 4),
        "route_confusion_rows_gt_cols_pred": route_conf,
        "per_kind": per_kind,
        "calibration_ece": round(ece, 4), "brier": round(brier, 4),
        "mean_confidence": round(sum(confs) / max(1, len(confs)), 4),
        "high_conf_90": {"coverage": round(len(high) / max(1, len(confs)), 4),
                         "success": round(sum(y for _, y in high) / max(1, len(high)), 4)},
        "selective_80": selective_risk(confs, successes, 0.8),
        "selective_90": selective_risk(confs, successes, 0.9),
    }, samples


def composite_score(m):
    return m["field_success"] + 0.25 * m["route_accuracy"] - 0.15 * m["calibration_ece"]


def train_v2(model, train_data, val_data, args, device, tag="scalpel-v2"):
    base_prefixes = ("emb.", "gru.", "proj.", "q_start", "q_end")
    base_params, new_params = [], []
    for name, p in model.named_parameters():
        (base_params if name.startswith(base_prefixes) else new_params).append(p)
    base_init = args.lr * args.base_lr_scale
    opt = torch.optim.AdamW([
        {"params": base_params, "lr": base_init},
        {"params": new_params, "lr": args.lr},
    ], weight_decay=1e-4)
    init_lrs = [g["lr"] for g in opt.param_groups]
    best_score, best_state, best_val = -1e9, None, None
    history = []
    model.train()
    for step in range(1, args.steps + 1):
        mult = lr_mult(step - 1, args.steps, warmup=min(80, args.steps // 5))
        for g, base_lr in zip(opt.param_groups, init_lrs):
            g["lr"] = base_lr * mult
        idx = torch.randint(0, len(train_data), (args.batch,)).tolist()
        batch = collate(train_data, idx, device)
        out = model(batch["x"])
        loss, parts, _ = scalpel_losses(out, batch, args, device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step == args.steps or step % args.eval_every == 0:
            val, _ = evaluate_v2(model, val_data, device, args, carve=True, keep_predictions=0)
            score = composite_score(val)
            if score > best_score:
                best_score, best_state, best_val = score, cpu_state(model), val
            history.append({"step": step, "loss": round(float(loss.item()), 4),
                            **{k: round(v, 4) for k, v in parts.items()},
                            "val_field_success": val["field_success"],
                            "val_route_acc": val["route_accuracy"],
                            "val_ece": val["calibration_ece"]})
            print(f"[{tag}] step {step:4d} loss={loss.item():.4f} "
                  f"(st={parts['start']:.3f} en={parts['end']:.3f} keep={parts['keep']:.3f} "
                  f"route={parts['route']:.3f} cal={parts['brier']:.3f}) "
                  f"val_success={val['field_success']:.3f} val_route={val['route_accuracy']:.3f} "
                  f"val_ece={val['calibration_ece']:.3f}", flush=True)
            model.train()
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"best_score": round(best_score, 4), "best_val": best_val, "history": history}


@torch.no_grad()
def measure_latency(model, device, lengths=(128, 256, 512, 1024), reps=40):
    model.eval()
    out = []
    for l in lengths:
        tokens = torch.randint(32, 126, (1, l), device=device)
        for _ in range(8):
            model(tokens)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            model(tokens)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / reps * 1000.0
        out.append({"input_chars": l, "forward_ms": round(ms, 4)})
    return out


@torch.no_grad()
def measure_throughput(model, device, batch=64, length=512, reps=8):
    model.eval()
    tokens = torch.randint(32, 126, (batch, length), device=device)
    for _ in range(3):
        model(tokens)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        model(tokens)
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec = (time.perf_counter() - t0) / reps
    return {"batch": batch, "length": length,
            "batch_ms": round(sec * 1000.0, 3),
            "docs_per_sec": round(batch / sec, 1)}


def make_chart(path: Path, metrics: dict):
    suites = ["clean", "split", "dirty", "null", "mixed", "ood_split"]
    models = [("v1 warmup", metrics["v1_warmup_eval"]),
              ("v2 no-carve", metrics["v2_no_carve_eval"]),
              ("v2 full", metrics["v2_full_eval"])]
    colors = ["#6b7280", "#38bdf8", "#b8ff3d"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="570" viewBox="0 0 980 570">',
           '<rect width="980" height="570" fill="#0b1220"/>',
           '<text x="24" y="34" fill="#f1f5fb" font-family="sans-serif" font-size="20" font-weight="700">Scalpel v2 (86,404 params): Envelope + Carve + Router</text>',
           '<text x="24" y="55" fill="#8fa3bd" font-family="sans-serif" font-size="12">Field success across held-out clean / split / dirty / ghost-null / mixed suites</text>']
    x0, y0, w, h = 44, 95, 440, 250
    svg.append(f'<text x="{x0}" y="{y0 - 12}" fill="#e9f0fa" font-family="sans-serif" font-size="14" font-weight="700">Field success rate</text>')
    gw = w / len(suites)
    for gi, suite in enumerate(suites):
        gx = x0 + gi * gw + 8
        bw = min(22, (gw - 24) / 3)
        for mi, (_mname, mres) in enumerate(models):
            v = mres[suite]["field_success"]
            bh = h * min(1.0, max(0.0, v))
            bx = gx + mi * (bw + 3)
            by = y0 + h - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{max(1.0, bh):.1f}" rx="2" fill="{colors[mi]}"/>')
            svg.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" fill="#dbe7f5" font-family="monospace" font-size="9">{v:.2f}</text>')
        svg.append(f'<text x="{gx + 3 * (bw + 3) / 2:.1f}" y="{y0 + h + 18}" text-anchor="middle" fill="#a9b8cb" font-family="sans-serif" font-size="11">{suite}</text>')
    lx, ly = x0 + 2, y0 + h + 42
    for mi, (mn, _) in enumerate(models):
        svg.append(f'<rect x="{lx}" y="{ly - 10}" width="10" height="10" fill="{colors[mi]}"/>')
        svg.append(f'<text x="{lx + 15}" y="{ly}" fill="#c8d5e5" font-family="sans-serif" font-size="11">{mn}</text>')
        lx += 128
    # Training curve on right
    hist = metrics.get("v2_history", [])
    if hist:
        cx, cy, cw, ch = 560, 110, 370, 190
        svg.append('<text x="540" y="83" fill="#e9f0fa" font-family="sans-serif" font-size="14" font-weight="700">Validation field success (mixed)</text>')
        svg.append(f'<line x1="{cx}" y1="{cy + ch}" x2="{cx + cw}" y2="{cy + ch}" stroke="#334155"/>')
        svg.append(f'<line x1="{cx}" y1="{cy}" x2="{cx}" y2="{cy + ch}" stroke="#334155"/>')
        max_step = max(1, hist[-1]["step"])
        pts = []
        for row in hist:
            px = cx + cw * row["step"] / max_step
            py = cy + ch * (1 - row["val_field_success"])
            pts.append((px, py))
        if len(pts) > 1:
            svg.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + '" fill="none" stroke="#b8ff3d" stroke-width="2.5"/>')
        for px, py in pts:
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="#b8ff3d"/>')
        svg.append(f'<text x="{cx}" y="{cy + ch + 18}" fill="#a9b8cb" font-family="sans-serif" font-size="11">training step</text>')
    full = metrics["v2_full_eval"]
    lines = [
        f"parameters: 72,576 (v1) + 13,828 (q_keep, q_attn, router) = 86,404",
        f"mixed: route_acc={full['mixed']['route_accuracy']:.3f}  ECE={full['mixed']['calibration_ece']:.3f}  Brier={full['mixed']['brier']:.3f}",
        f"split stitch exact: {full['split']['per_kind']['split']['success']:.3f}  |  dirty route recall: {full['dirty']['per_kind']['dirty']['route_ok']:.3f}",
        f"dirty localization: {full['dirty']['per_kind']['dirty']['loc_ok']:.3f} (IoU {full['dirty']['per_kind']['dirty']['iou_mean']:.3f})  |  null accuracy: {full['null']['per_kind']['null']['success']:.3f}",
    ]
    for i, line in enumerate(lines):
        svg.append(f'<text x="36" y="{430 + i * 27}" fill="#c8d5e5" font-family="monospace" font-size="12">{line}</text>')
    lat = metrics.get("latency", {})
    cpu = lat.get("cpu", [])
    if cpu:
        l512 = next((x for x in cpu if x["input_chars"] == 512), cpu[0])
        svg.append(f'<text x="36" y="{430 + 4 * 27}" fill="#c8d5e5" font-family="monospace" font-size="12">Measured CPU single-thread forward @512 chars: {l512["forward_ms"]:.2f} ms ({metrics.get("param_count_v2", 0):,} params)</text>')
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def write_report(path: Path, metrics: dict):
    suites = ["clean", "split", "dirty", "null", "mixed", "ood_split"]
    v1e, no_carve, full = metrics["v1_warmup_eval"], metrics["v2_no_carve_eval"], metrics["v2_full_eval"]
    lines = [
        "# Scalpel v2 training report (86,404 params)",
        "",
        f"- Device: {metrics['device']} | total wall time: {metrics['total_seconds']:.1f}s",
        f"- Parameters: v1={metrics['param_count_v1']:,}; v2={metrics['param_count_v2']:,}; "
        f"delta={metrics['param_count_v2'] - metrics['param_count_v1']:,} (q_keep+q_attn+router)",
        f"- Warm start: trained v1 on {metrics['config']['warmup_train_size']} clean docs for "
        f"{metrics['config']['warmup_steps']} steps (best clean field success "
        f"{metrics['warmup']['best_field_success']:.3f}), then loaded {len(metrics['warmon_keys_loaded'])} shared tensors into v2.",
        f"- Poisoned training: {metrics['config']['train_size']} docs x {metrics['config']['steps']} steps, "
        f"batch={metrics['config']['batch']}, lr={metrics['config']['lr']}; mix 35% clean / 25% split / 25% dirty / 15% ghost-null; "
        f"noise_aug={bool(metrics['config'].get('augment_noise'))}.",
        "",
        "## Field success across test suites",
        "",
        "| Model | " + " | ".join(suites) + " |",
        "| --- | " + " | ".join(["---"] * len(suites)) + " |",
    ]
    for name, res in [("v1 warmup (no keep/router)", v1e),
                      ("v2 no-carve ablation", no_carve),
                      ("v2 full (Envelope+Carve+Router)", full)]:
        lines.append("| " + name + " | " + " | ".join(
            f"{res[s]['field_success']:.3f} / {res[s]['exact_all_fields']:.3f}" for s in suites) + " |")
    lines += [
        "",
        "Cells are `field_success / exact_all_fields`. v1 has no NULL head and cannot carve, so split/dirty/null failures are expected structural limits.",
        "",
        "## Detailed v2 behavior",
        "",
        f"- Split suite: stitched exact success = {full['split']['per_kind']['split']['success']:.4f}; "
        f"fragmented (>=2 kept runs) rate = {full['split']['per_kind']['split']['fragmented']:.4f}; "
        f"no-carve split success = {no_carve['split']['per_kind']['split']['success']:.4f}.",
        f"- OOD split-noise suite (unseen boilerplate markers): success = "
        f"{full['ood_split']['field_success']:.4f}; split exact = "
        f"{full['ood_split']['per_kind']['split']['success']:.4f}; no-carve = "
        f"{no_carve['ood_split']['field_success']:.4f}.",
        f"- Dirty suite: route recall (DIRTY_PATCH) = {full['dirty']['per_kind']['dirty']['route_ok']:.4f}; "
        f"lesion localization success = {full['dirty']['per_kind']['dirty']['loc_ok']:.4f}; "
        f"mean IoU = {full['dirty']['per_kind']['dirty']['iou_mean']:.4f}.",
        f"- Ghost-null suite: NULL accuracy = {full['null']['per_kind']['null']['success']:.4f}; "
        f"route accuracy = {full['null']['route_accuracy']:.4f}. Decoys are left in the text.",
        f"- Clean suite: clean field success = {full['clean']['per_kind']['clean']['success']:.4f}; "
        f"exact all 5 fields = {full['clean']['exact_all_fields']:.4f}.",
        "",
        "## Calibration and selective prediction (mixed suite, v2 full)",
        "",
        f"- ECE = {full['mixed']['calibration_ece']:.4f}, Brier = {full['mixed']['brier']:.4f}, "
        f"mean confidence = {full['mixed']['mean_confidence']:.4f}",
        f"- Confidence >= 0.90: coverage = {full['mixed']['high_conf_90']['coverage']:.4f}, "
        f"success = {full['mixed']['high_conf_90']['success']:.4f}",
        f"- Selective risk at 80% coverage = {full['mixed']['selective_80']['risk']:.4f}; "
        f"at 90% coverage = {full['mixed']['selective_90']['risk']:.4f}",
        f"- OOD split-noise suite: ECE = {full['ood_split']['calibration_ece']:.4f}, "
        f"mean confidence = {full['ood_split']['mean_confidence']:.4f}, field success = "
        f"{full['ood_split']['field_success']:.4f} (confidence stays high on unseen split noise: "
        f"a real OOD calibration gap).",
        "",
        "## Latency (measured on the training node)",
        "",
    ]
    lat = metrics.get("latency", {})
    for dev_name in ("cpu", "cuda"):
        label = "CPU single-thread" if dev_name == "cpu" else "CUDA"
        for row in lat.get(dev_name, []):
            lines.append(f"- {label} batch=1, {row['input_chars']} chars: {row['forward_ms']:.3f} ms")
        tp = lat.get(f"{dev_name}_throughput")
        if tp:
            lines.append(f"- {label} throughput batch={tp['batch']}, len={tp['length']}: "
                         f"{tp['batch_ms']:.2f} ms/batch = {tp['docs_per_sec']:.1f} docs/sec")
    lines += [
        "",
        "## Important scope notes",
        "",
        "- Dirty fields are trained/evaluated on routing to DIRTY_PATCH and localizing the lesion span; "
        "no LLM micro-patch backend was called in this training run, so dirty normalized values are not claimed as extracted.",
        "- Clean/split values are reconstructed purely by envelope slicing + keep-mask carving from raw text.",
        "- The OOD split suite uses unseen exact boilerplate strings and wrappers, but its words can appear "
        "in the random augmented training noise; this is a generalization test, not a disjoint-vocabulary test.",
        "- All data is synthetic; this validates the 86K architecture and poisoning pipeline, not real invoice accuracy.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("HFPOOL_OUTPUT_DIR", "out"))
    ap.add_argument("--train-size", type=int, default=16000)
    ap.add_argument("--eval-size", type=int, default=400)
    ap.add_argument("--warmup-train-size", type=int, default=6000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--warmup-eval-every", type=int, default=100)
    ap.add_argument("--warmup-lr", type=float, default=2e-3)
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--base-lr-scale", type=float, default=0.7)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--keep-weight", type=float, default=1.0)
    ap.add_argument("--route-weight", type=float, default=1.0)
    ap.add_argument("--cal-weight", type=float, default=0.5)
    ap.add_argument("--keep-pos-weight", type=float, default=0.4)
    ap.add_argument("--route-dirty-weight", type=float, default=2.5)
    ap.add_argument("--route-null-weight", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--augment-noise", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print(f"[start] device={device} out={out}", flush=True)

    v1_params = sum(p.numel() for p in PointerV1().parameters())
    v2_params = sum(p.numel() for p in ScalpelPointerV2().parameters())
    print(f"[params] v1={v1_params:,} v2={v2_params:,} delta={v2_params - v1_params:,}", flush=True)
    assert v1_params == 72576, v1_params
    assert v2_params == 86404, v2_params

    print("[data] generating clean + poisoned datasets...", flush=True)
    warm_train = make_dataset(args.warmup_train_size, seed=7, mode="clean")
    warm_val = make_dataset(min(args.eval_size, 400), seed=17, mode="clean")
    train_data = make_dataset(args.train_size, seed=23, mode=None,
                              augment_noise=args.augment_noise)
    val_mixed = make_dataset(min(500, max(120, args.eval_size)), seed=123, mode=None)
    suites = {
        "clean": make_dataset(args.eval_size, seed=101, mode="clean"),
        "split": make_dataset(args.eval_size, seed=102, mode="split"),
        "dirty": make_dataset(args.eval_size, seed=103, mode="dirty"),
        "null": make_dataset(args.eval_size, seed=104, mode="null"),
        "mixed": make_dataset(args.eval_size, seed=105, mode=None),
        "ood_split": make_dataset(args.eval_size, seed=106, mode="split",
                                  split_noises=SPLIT_NOISES_OOD),
    }
    print(f"[data] ready in {time.time() - t_start:.1f}s: warm_train={len(warm_train)} "
          f"train={len(train_data)} suites={ {k: len(v) for k, v in suites.items()} }", flush=True)
    metrics = {"config": vars(args), "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "param_count_v1": v1_params, "param_count_v2": v2_params}

    # Stage 0: train v1 on clean docs and save warm-start checkpoint.
    print("[v1] training 72,576-param clean warm start...", flush=True)
    torch.manual_seed(args.seed)
    v1 = PointerV1().to(device)
    warm_res = train_v1_warmup(v1, warm_train, warm_val, args, device)
    metrics["warmup"] = warm_res
    torch.save({"stage": "v1-clean-warmup", "state_dict": cpu_state(v1),
                "param_count": v1_params, "fields": FIELDS}, out / "v1_warmup.pt")
    metrics["v1_warmup_eval"] = {s: eval_v1(v1, data, device, batch_size=args.eval_batch)
                                 for s, data in suites.items()}
    print("[v1] suite field_success:",
          {s: metrics["v1_warmup_eval"][s]["field_success"] for s in suites}, flush=True)
    del v1
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 1: warm-start v2 and train with poisoned mix.
    print("[v2] building 86,404-param ScalpelPointerV2 and loading warm start...", flush=True)
    torch.manual_seed(args.seed)
    model = ScalpelPointerV2().to(device)
    loaded = load_warm_start(model, out / "v1_warmup.pt", device)
    metrics["warmon_keys_loaded"] = loaded
    print(f"[v2] warm-start tensors loaded: {loaded}", flush=True)
    train_res = train_v2(model, train_data, val_mixed, args, device)
    metrics["v2_history"] = train_res["history"]

    # Evaluate full vs no-carve ablation.
    metrics["v2_full_eval"] = {}
    ood_like_samples = []
    metrics["v2_no_carve_eval"] = {}
    for s, data in suites.items():
        full_m, samples = evaluate_v2(model, data, device, args, carve=True,
                                      keep_predictions=24 if s == "mixed" else 0)
        metrics["v2_full_eval"][s] = full_m
        if s == "mixed":
            ood_like_samples = samples
        no_carve_m, _ = evaluate_v2(model, data, device, args, carve=False, keep_predictions=0)
        metrics["v2_no_carve_eval"][s] = no_carve_m
        print(f"[eval] {s}: v2_full={full_m['field_success']:.3f} "
              f"no_carve={no_carve_m['field_success']:.3f} "
              f"route={full_m['route_accuracy']:.3f} ece={full_m['calibration_ece']:.3f}", flush=True)

    # Save final model.
    torch.save({
        "stage": "scalpel-v2",
        "model_config": {"vocab_size": 128, "emb_dim": 48, "gru_hidden": 64,
                         "proj_dim": 96, "num_fields": len(FIELDS)},
        "fields": FIELDS, "route_names": ROUTE_NAMES, "max_len": MAX_LEN,
        "envelope_window": ENVELOPE_WINDOW, "param_count": v2_params,
        "state_dict": cpu_state(model),
    }, out / "scalpel_v2.pt")

    # Latency: GPU (if available) and CPU single-thread.
    latency = {}
    if not args.skip_latency:
        if device.type == "cuda":
            latency["cuda"] = measure_latency(model, device)
            latency["cuda_throughput"] = measure_throughput(model, device)
            print("[latency] cuda:", latency["cuda"], latency["cuda_throughput"], flush=True)
        # Single-thread CPU measurement on a CPU copy.
        cpu_model = ScalpelPointerV2()
        cpu_model.load_state_dict(cpu_state(model))
        cpu_model.eval()
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        latency["cpu"] = measure_latency(cpu_model, torch.device("cpu"), reps=30)
        latency["cpu_throughput"] = measure_throughput(cpu_model, torch.device("cpu"), batch=32, reps=5)
        torch.set_num_threads(old_threads)
        print("[latency] cpu:", latency["cpu"], latency["cpu_throughput"], flush=True)
    metrics["latency"] = latency
    metrics["total_seconds"] = round(time.time() - t_start, 2)

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "predictions_mixed.json").write_text(json.dumps(ood_like_samples, indent=2), encoding="utf-8")
    make_chart(out / "chart.svg", metrics)
    write_report(out / "report.md", metrics)
    print("[done] final mixed:", json.dumps(metrics["v2_full_eval"]["mixed"], indent=2), flush=True)


if __name__ == "__main__":
    main()



