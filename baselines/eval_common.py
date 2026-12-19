"""Shared helpers for the external-baseline comparison (regex / BiGRU-BIO / Live LLM).

All methods are scored with the same canonical value comparison:
- vendor: whitespace-collapsed, casefolded
- invoice_no: spaces removed, uppercased
- date: YYYY-MM-DD (accepts YYYY/M/D or YYYY.M.D)
- total_amount: numeric value rounded to 2 decimals (currency symbols/commas ignored)
- email: trimmed, lowercased
- None / empty / "null" / "none" => None
"""
from __future__ import annotations

import importlib.util
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["vendor", "invoice_no", "date", "total_amount", "email"]
SUITES = ["clean", "split", "dirty", "null", "mixed", "ood_split"]
SUITE_SEEDS = {"clean": 101, "split": 102, "dirty": 103, "null": 104, "mixed": 105, "ood_split": 106}
SAMPLE_SEED = 20261220
SAMPLE_SIZE = 100

_NULLISH = {"", "null", "none", "nil", "n/a", "na", "nan", "<null>", "not found"}


def canonical(field: str, value):
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    s = value.strip()
    if s.lower() in _NULLISH:
        return None
    if field == "vendor":
        return re.sub(r"\s+", " ", s).strip().casefold()
    if field == "invoice_no":
        return re.sub(r"\s+", "", s).upper()
    if field == "date":
        m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
        if m:
            return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        return s.casefold()
    if field == "total_amount":
        t = s.replace("$", " ").replace("¥", " ").replace("￥", " ").replace(",", "").strip()
        m = re.search(r"-?\d+(?:\.\d+)?", t)
        if m:
            try:
                return f"{float(m.group(0)):.2f}"
            except ValueError:
                pass
        return s.casefold()
    if field == "email":
        return s.strip("<>()[] \t").casefold()
    return s.casefold()


def field_success(field: str, pred, truth) -> bool:
    return canonical(field, pred) == canonical(field, truth)


def score_doc(pred: dict, truth: dict) -> dict:
    per_field = {f: field_success(f, pred.get(f), truth.get(f)) for f in FIELDS}
    return {"fields": per_field, "exact_all": all(per_field.values()),
            "field_success": sum(per_field.values()) / len(FIELDS)}


def score_suite(preds: list[dict], truths: list[dict]) -> dict:
    assert len(preds) == len(truths)
    n = len(truths)
    field_hits = {f: 0 for f in FIELDS}
    exact = 0
    field_total = 0
    for p, t in zip(preds, truths):
        s = score_doc(p, t)
        exact += int(s["exact_all"])
        field_total += sum(s["fields"].values())
        for f in FIELDS:
            field_hits[f] += int(s["fields"][f])
    return {
        "n": n,
        "field_success": round(field_total / max(1, n * len(FIELDS)), 4),
        "exact_all_fields": round(exact / max(1, n), 4),
        "per_field_success": {f: round(field_hits[f] / max(1, n), 4) for f in FIELDS},
    }


def sample_indices(n: int = 400, k: int = SAMPLE_SIZE, seed: int = SAMPLE_SEED) -> list[int]:
    return sorted(random.Random(seed).sample(range(n), k))


def load_suites(eval_size: int = 400):
    """Regenerate the exact held-out suites used by training/scalpel_v2_train.py."""
    spec = importlib.util.spec_from_file_location(
        "scalpel_v2_train", ROOT / "training" / "scalpel_v2_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    suites = {
        "clean": mod.make_dataset(eval_size, seed=101, mode="clean"),
        "split": mod.make_dataset(eval_size, seed=102, mode="split"),
        "dirty": mod.make_dataset(eval_size, seed=103, mode="dirty"),
        "null": mod.make_dataset(eval_size, seed=104, mode="null"),
        "mixed": mod.make_dataset(eval_size, seed=105, mode=None),
        "ood_split": mod.make_dataset(eval_size, seed=106, mode="split",
                                      split_noises=mod.SPLIT_NOISES_OOD),
    }
    return suites, mod


def truths_of(example: dict) -> dict:
    return {f: example["truths"][i] for i, f in enumerate(FIELDS)}


def sample_payload(suites: dict, k: int = SAMPLE_SIZE) -> dict:
    idx = sample_indices(len(suites["mixed"]), k)
    out = {"sample_seed": SAMPLE_SEED, "sample_size": k, "fields": FIELDS, "suites": {}}
    for suite in ("mixed", "ood_split"):
        rows = []
        for i in idx:
            ex = suites[suite][i]
            rows.append({
                "index": i, "suite": suite, "text": ex["text"],
                "truths": {f: ex["truths"][j] for j, f in enumerate(FIELDS)},
                "kinds": {f: ex["kinds"][j] for j, f in enumerate(FIELDS)},
                "raw_truths": {f: ex["raw_truths"][j] for j, f in enumerate(FIELDS)},
                "routes": {f: ex["routes"][j] for j, f in enumerate(FIELDS)},
                "envelopes": {f: ex["envelopes"][j] for j, f in enumerate(FIELDS)},
                "keep_intervals": {f: ex["keep_intervals"][j] for j, f in enumerate(FIELDS)},
            })
        out["suites"][suite] = rows
    return out


def full_payload(suites: dict, suite_names: list[str] | None = None) -> dict:
    names = suite_names or ["mixed", "ood_split"]
    out = {"sample_seed": None, "sample_size": len(suites[names[0]]), "fields": FIELDS, "suites": {}}
    for suite in names:
        rows = []
        for i, ex in enumerate(suites[suite]):
            rows.append({
                "index": i, "suite": suite, "text": ex["text"],
                "truths": {f: ex["truths"][j] for j, f in enumerate(FIELDS)},
                "kinds": {f: ex["kinds"][j] for j, f in enumerate(FIELDS)},
                "raw_truths": {f: ex["raw_truths"][j] for j, f in enumerate(FIELDS)},
                "routes": {f: ex["routes"][j] for j, f in enumerate(FIELDS)},
                "envelopes": {f: ex["envelopes"][j] for j, f in enumerate(FIELDS)},
                "keep_intervals": {f: ex["keep_intervals"][j] for j, f in enumerate(FIELDS)},
            })
        out["suites"][suite] = rows
    return out


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    suites, _ = load_suites()
    if "--all" in sys.argv:
        dest = ROOT / "baselines" / "suites_all.json"
        write_json(dest, full_payload(suites, SUITES))
        print(f"wrote {dest}: " + ", ".join(f"{s}={len(suites[s])}" for s in SUITES))
    elif "--full" in sys.argv:
        dest = ROOT / "baselines" / "suites_full.json"
        write_json(dest, full_payload(suites))
        print(f"wrote {dest}: mixed={len(suites['mixed'])} ood_split={len(suites['ood_split'])}")
    else:
        payload = sample_payload(suites)
        dest = ROOT / "baselines" / "suites_sample.json"
        write_json(dest, payload)
        print(f"wrote {dest}: mixed={len(payload['suites']['mixed'])} ood_split={len(payload['suites']['ood_split'])}")
