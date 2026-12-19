"""Strong hand-crafted regex baseline for Scalpel's two synthetic layouts.

Design goal: be a genuinely strong rule baseline, not a straw man.
- Covers both layouts: `<p>FIELD :: value</p>` (DOTALL) and `LOG ... field=F value=V`.
- Strips the generated ` [auto-parsed]` / ` (OCR)` suffixes.
- Filters common NULL decoys: pending / TBD / N/A / [redacted] / bracketed placeholders,
  phone numbers and URLs in the amount/email slots, portal-only/withheld placeholders.
- Does NOT use any learned component or LLM.

Two variants:
- `regex_strong`: raw extraction after suffix stripping + NULL filters.
- `regex_rule`: same extraction, then the same 0-token deterministic `rule_demo` normalizer
  used by the Scalpel demo (OCR digit repair, amount-expression sum, reversible email/date).

Usage:
    python baselines/regex_baseline.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_common import (FIELDS, ROOT, SUITES, load_suites, sample_indices,  # noqa: E402
                         sample_payload, score_suite, truths_of, write_json)

_P = {f: f.upper() for f in FIELDS}
_SUFFIX_RE = re.compile(r"\s*(?:\[auto-parsed\]|\(OCR\))\s*$", re.I)
_P_END_RE = re.compile(r"\s*(?:\[auto-parsed\]|\(OCR\))?\s*$", re.I)

_NULL_PATTERNS = [
    re.compile(r"^pending$", re.I),
    re.compile(r"^tbd$", re.I),
    re.compile(r"^n/?a$", re.I),
    re.compile(r"^\[.*\]$"),                       # [redacted], [missing], [no email on file], ...
    re.compile(r"^see supplier portal$", re.I),
    re.compile(r"^contact portal only$", re.I),
    re.compile(r"^tel\s*:", re.I),                  # phone number in amount slot
    re.compile(r"^https?://", re.I),                # URL in email slot
]


def _is_null_decoy(raw: str) -> bool:
    s = raw.strip()
    if not s:
        return True
    return any(p.search(s) for p in _NULL_PATTERNS)


def _clean_value(raw: str) -> str:
    s = raw.strip()
    s = _SUFFIX_RE.sub("", s).strip()
    return s


def extract_regex(text: str) -> dict:
    """Return {field: normalized-by-regex value or None}. Pure regex + NULL filters."""
    out = {}
    for f in FIELDS:
        candidates = []
        # Layout 1: <p>FIELD :: value</p> (value may span lines if split noise inserted)
        m = re.search(rf"<p>\s*{re.escape(f)}\s*::\s*(.*?)</p>", text, re.I | re.S)
        if m:
            candidates.append(m.group(1))
        # Layout 2: LOG ... field=F value=VALUE  (line-oriented, classic log regex)
        m = re.search(rf"^.*?\bfield={re.escape(f)}\s+value=([^\n]*)$", text, re.I | re.M)
        if m:
            candidates.append(m.group(1))
        if not candidates:
            out[f] = None
            continue
        raw = _clean_value(candidates[0])
        out[f] = None if _is_null_decoy(raw) else raw
    return out


_ALREADY_VALID = {
    "vendor": re.compile(r".+"),
    "invoice_no": re.compile(r"[A-Z]{2,10}-\d{4,12}"),
    "date": re.compile(r"\d{4}-\d{2}-\d{2}"),
    "total_amount": re.compile(r"\d{1,3}(?:,\d{3})*\.\d{2}|\d+\.\d{2}"),
    "email": re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+"),
}


def _apply_rule_demo(field: str, raw):
    """Apply Scalpel's deterministic Tier-1 rule_demo to a raw regex extraction.

    If the regex extraction is already in the canonical schema, keep it unchanged
    (the same way the Scalpel cascade only invokes rule_demo for DIRTY_PATCH routes).
    """
    if raw is None:
        return None
    if _ALREADY_VALID[field].fullmatch(raw.strip()):
        return raw.strip()
    try:
        from scalpel.rules import patch_field
    except Exception:  # pragma: no cover - direct script execution
        sys.path.insert(0, str(ROOT))
        from scalpel.rules import patch_field
    res = patch_field(field, raw)
    val = res.get("value")
    if res.get("needs_llm") and val is None:
        return None  # needs Tier-2 LLM; the 0-token regex+rule variant cannot fill it
    return val if val is not None else raw


def extract_regex_rule(text: str) -> dict:
    raw = extract_regex(text)
    return {f: _apply_rule_demo(f, raw[f]) for f in FIELDS}


def predict_suite(method: str, data: list[dict]) -> list[dict]:
    fn = extract_regex if method == "regex_strong" else extract_regex_rule
    # Measure pure extraction/normalization latency per doc (Python, single thread).
    for ex in data:
        pass
    return [fn(ex["text"]) for ex in data]


def evaluate(method: str, suites: dict) -> dict:
    out = {"method": method, "suites": {}, "latency_ms": {}}
    all_times = []
    for suite in SUITES:
        data = suites[suite]
        fn = extract_regex if method == "regex_strong" else extract_regex_rule
        fn(data[0]["text"])  # warm up lazy imports/regex caches before timing
        preds = []
        t0 = time.perf_counter()
        for ex in data:
            preds.append(fn(ex["text"]))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out["latency_ms"][suite] = round(dt_ms / len(data), 4)
        all_times.append(dt_ms / len(data))
        truths = [truths_of(ex) for ex in data]
        out["suites"][suite] = score_suite(preds, truths)
    out["mean_latency_ms_per_doc"] = round(sum(all_times) / len(all_times), 4)
    return out


def main():
    suites, _ = load_suites()
    results = {}
    for method in ("regex_strong", "regex_rule"):
        results[method] = evaluate(method, suites)
    out_path = ROOT / "results" / "external" / "regex_metrics.json"
    write_json(out_path, results)

    # Predictions on the 100+100 sampled docs used for the Live LLM comparison.
    sample_idx = sample_indices(len(suites["mixed"]))
    sample_preds = {}
    for method, fn in (("regex_strong", extract_regex), ("regex_rule", extract_regex_rule)):
        sample_preds[method] = {}
        for suite in ("mixed", "ood_split"):
            sample_preds[method][suite] = [
                {"index": i, "pred": fn(suites[suite][i]["text"])} for i in sample_idx]
    write_json(ROOT / "results" / "external" / "regex_sample_predictions.json", sample_preds)

    for method, res in results.items():
        print(f"== {method}: mean {res['mean_latency_ms_per_doc']:.4f} ms/doc")
        for suite in SUITES:
            s = res["suites"][suite]
            print(f"  {suite:10s} field={s['field_success']:.4f} exact={s['exact_all_fields']:.4f} "
                  f"per_field={s['per_field_success']}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
