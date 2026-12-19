"""Evaluate Scalpel's three-tier cascade vs a real whole-document Live LLM.

Runs inside the deployment container (needs the real Live API config + C GRU):
the 86K pointer engine is imported from the repository package, Tier-1 uses the
deterministic rule_demo normalizer, Tier-2 uses real short-lesion LLM calls, and
the comparator streams the whole document through the same chat model.

Scoring is the shared canonical value comparison (see baselines/eval_common.py).

Usage (inside container):
    SCALPEL_LIVE_CONFIG=/data/scalpel_live.json PYTHONPATH=/data/eval_work \
        python evaluate_cascade_live.py \
        --suites /data/eval_work/suites_sample.json \
        --out /data/eval_work/live_eval_out.json \
        --log /data/eval_work/live_eval.log
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE / "scalpel_pkg"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Import the local repository scorer if present; otherwise use a bundled copy.
try:
    from eval_common import FIELDS, canonical, field_success, score_doc, score_suite
except Exception:  # pragma: no cover
    from scalpel_eval_common import FIELDS, canonical, field_success, score_doc, score_suite  # type: ignore

from scalpel.scalpel_backend import (  # noqa: E402
    call_live_patch, find_reference_date, live_baseline_stream, load_live_config,
    patch_field,
)
from scalpel.scalpel_engine import ScalpelEngine  # noqa: E402

WEIGHTS = HERE / "scalpel" / "scalpel_v2.npz"
if not WEIGHTS.exists():
    WEIGHTS = HERE.parent / "scalpel" / "scalpel_v2.npz"


def pct(values, q):
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return round(s[0], 2)
    pos = (len(s) - 1) * q
    lo, hi = int(pos), min(len(s) - 1, int(pos) + 1)
    return round(s[lo] + (s[hi] - s[lo]) * (pos - lo), 2)


def latency_stats(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0}
    return {"n": len(vals), "mean_ms": round(statistics.mean(vals), 2),
            "p50_ms": pct(vals, 0.5), "p95_ms": pct(vals, 0.95),
            "min_ms": round(min(vals), 2), "max_ms": round(max(vals), 2)}


def tier0_rule_only(full: dict) -> dict:
    """Tier-0 + deterministic rule_demo only (no LLM). Unresolved -> None."""
    out = {}
    for f, row in full["fields"].items():
        rn = row["route_name"]
        if rn == "NULL":
            out[f] = None
        elif rn == "DIRTY_PATCH":
            raw = row.get("value")
            res = patch_field(f, raw or "")
            val = res.get("value")
            if res.get("needs_llm") and val is None:
                out[f] = None
            else:
                out[f] = val if val is not None else raw
        else:
            out[f] = row.get("value")
    return out


async def run_eval(args):
    cfg = load_live_config()
    if cfg is None:
        raise SystemExit("Live API is not configured (SCALPEL_LIVE_CONFIG)")
    suites = json.loads(Path(args.suites).read_text(encoding="utf-8"))
    engine = ScalpelEngine(WEIGHTS)
    engine_name = "numpy+c-gru" if engine._fast is not None else "numpy-fallback"
    log_path = Path(args.log)
    out_path = Path(args.out)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    suite_names = [x.strip() for x in args.suite_list.split(",") if x.strip()]
    jobs = []
    for suite in suite_names:
        rows = suites["suites"][suite]
        if args.limit:
            rows = rows[:args.limit]
        for row in rows:
            jobs.append((suite, row))
    log(f"start: docs={len(jobs)} engine={engine_name} provider={cfg.get('provider')} model={cfg.get('model')}")

    results = {
        "meta": {"provider": cfg.get("provider"), "model": cfg.get("model"),
                 "model_display": cfg.get("model_display"), "base_url": cfg.get("base_url"),
                 "engine": engine_name, "weights_bytes": WEIGHTS.stat().st_size,
                 "sample_seed": suites.get("sample_seed"), "sample_size": suites.get("sample_size"),
                 "started_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        "config": {"price_input_cny_per_m": cfg.get("input_per_m_cny"),
                   "price_output_cny_per_m": cfg.get("output_per_m_cny"),
                   "price_note": cfg.get("price_note")},
        "rows": [],
    }
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    t_all = time.time()

    for idx, (suite, row) in enumerate(jobs, 1):
        text = row["text"]
        truths = row["truths"]
        rec = {"suite": suite, "index": row["index"], "truths": truths,
               "kinds": row.get("kinds")}
        # --- Scalpel Tier-0 + Tier-1 + Tier-2 ---
        t0 = time.perf_counter()
        full = await asyncio.to_thread(engine.predict, text, True)
        t_engine = time.perf_counter()
        # Same logic as scalpel_backend.resolve_patches, but keep every Tier-2 API
        # attempt (including failed / unresolved ones) for exact token & cost accounting.
        ref_date = find_reference_date(text)
        patched, calls, errors, attempts = {}, [], [], []
        t_patch0 = time.perf_counter()
        for field, prow in full["fields"].items():
            if prow.get("route_name") != "DIRTY_PATCH":
                continue
            raw = prow.get("value") or ""
            rule = patch_field(field, raw)
            rule["tier"] = "rule_demo"
            if rule.get("needs_llm") and cfg is not None:
                live = await asyncio.to_thread(call_live_patch, cfg, field, raw, ref_date)
                attempts.append({
                    "field": field, "raw": raw, "value": live.get("value"),
                    "ok": bool(live.get("value")) and not live.get("needs_llm"),
                    "tokens": live.get("tokens"), "cost_cny": live.get("cost_cny"),
                    "latency_ms": live.get("latency_ms"),
                    "error": live.get("error") or live.get("note"),
                })
                if live.get("value") and not live.get("needs_llm"):
                    live["tier"] = "live_llm"
                    live["rule_attempt"] = rule
                    patched[field] = live
                    calls.append({"field": field, "raw": raw, "value": live["value"],
                                  "tokens": live.get("tokens"), "latency_ms": live.get("latency_ms"),
                                  "cost_cny": live.get("cost_cny")})
                else:
                    r2 = dict(rule)
                    r2["live_error"] = live.get("error") or live.get("note") or "live patch returned no valid value"
                    patched[field] = r2
                    errors.append({"field": field, "raw": raw, "stage": "micro_patch",
                                   "detail": r2["live_error"]})
            else:
                patched[field] = rule
        patch_ms = (time.perf_counter() - t_patch0) * 1000.0
        t_cascade = time.perf_counter()

        tier0_vals, rule_vals, cascade_vals = {}, {}, {}
        cascade_detail = {}
        for f, prow in full["fields"].items():
            rn = prow["route_name"]
            tier0_vals[f] = None if rn == "NULL" else prow.get("value")
            rule_vals[f] = tier0_rule_only({"fields": {f: prow}})[f]
            p = patched.get(f)
            if rn == "NULL":
                val, tier = None, "NULL"
            elif p is not None and p.get("value") is not None and not p.get("needs_llm"):
                val, tier = p["value"], p.get("tier") or "rule_demo"
            else:
                val = prow.get("value")
                tier = rn.lower()
            cascade_vals[f] = val
            cascade_detail[f] = {"route": rn, "tier": tier, "tier0_raw": prow.get("value"),
                                 "final": val, "confidence": prow.get("confidence"),
                                 "fragments": len(prow.get("fragments") or []),
                                 "excised": len(prow.get("excised") or []),
                                 "success": field_success(f, val, truths[f])}
        rec["scalpel"] = {
            "tier0": tier0_vals, "tier0_rule": rule_vals, "cascade": cascade_vals,
            "detail": cascade_detail,
            "engine_ms": round((t_engine - t0) * 1000.0, 3),
            "engine_latency_ms": full.get("latency_ms"),
            "patch_ms": round(patch_ms, 3),
            "e2e_ms": round((t_cascade - t0) * 1000.0, 3),
            "live_attempts": len(attempts),
            "live_success_calls": len(calls),
            "live_attempts_detail": attempts,
            "live_tokens": {"prompt": sum(int((c.get("tokens") or {}).get("prompt", 0)) for c in attempts),
                            "completion": sum(int((c.get("tokens") or {}).get("completion", 0)) for c in attempts),
                            "total": sum(int((c.get("tokens") or {}).get("total", 0)) for c in attempts)},
            "live_cost_cny": round(sum(float(c.get("cost_cny") or 0.0) for c in attempts), 8),
            "live_errors": errors,
            "score": {k: score_doc(v, truths) for k, v in
                      (("tier0", tier0_vals), ("tier0_rule", rule_vals), ("cascade", cascade_vals))},
        }

        # --- Whole-document Live LLM baseline ---
        ref_date = find_reference_date(text)
        llm_rec = None
        for attempt in (() if args.skip_llm_baseline else range(1, 3)):
            t_llm0 = time.perf_counter()
            done_payload = None
            err_payload = None
            try:
                async for kind, payload in live_baseline_stream(cfg, text, ref_date):
                    if kind == "done":
                        done_payload = payload
                    elif kind == "error":
                        err_payload = payload
            except Exception as exc:
                err_payload = {"detail": f"{type(exc).__name__}: {exc}"}
            wall_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
            if done_payload is not None:
                parsed = done_payload.get("parsed")
                if isinstance(parsed, dict):
                    vals = {f: parsed.get(f) for f in FIELDS}
                    # fetch only keys with string values; non-strings are tolerated by canonical()
                    llm_rec = {
                        "values": vals, "parsed": parsed, "attempt": attempt,
                        "ttft_ms": done_payload.get("ttft_ms"),
                        "total_ms": done_payload.get("total_ms"),
                        "wall_ms": wall_ms,
                        "tokens": done_payload.get("tokens"),
                        "usage": done_payload.get("usage"),
                        "cost_cny": done_payload.get("cost_cny"),
                        "raw_content": done_payload.get("content"),
                        "score": score_doc(vals, truths),
                    }
                    break
                err_payload = {"detail": "no valid parsed JSON object", "content": str(done_payload.get("content"))[:300]}
            llm_rec = {"values": None, "attempt": attempt, "wall_ms": wall_ms, "error": err_payload,
                       "score": {"fields": {f: False for f in FIELDS}, "exact_all": False, "field_success": 0.0}}
        rec["live_llm"] = llm_rec
        results["rows"].append(rec)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        if idx % 5 == 0 or idx == len(jobs) or idx <= 3:
            c_acc = rec["scalpel"]["score"]["cascade"]["field_success"]
            l_acc = (rec["live_llm"] or {}).get("score", {}).get("field_success", 0.0)
            log(f"{idx}/{len(jobs)} {suite}[{row['index']}] cascade={c_acc:.1f} llm={l_acc:.1f} "
                f"e2e={rec['scalpel']['e2e_ms']:.1f}ms live_attempts={rec['scalpel']['live_attempts']} "
                f"llm_ms={(rec['live_llm'] or {}).get('total_ms')}")

    # ---------- aggregate ----------
    rows = results["rows"]
    methods = ["tier0", "tier0_rule", "cascade"] + ([] if args.skip_llm_baseline else ["live_llm"])
    summary = {"by_suite": {}, "overall": {}, "latency_tokens": {}}
    for suite in suite_names:
        srows = [r for r in rows if r["suite"] == suite]
        summary["by_suite"][suite] = {}
        for m in methods:
            preds, truths = [], []
            for r in srows:
                if m == "live_llm":
                    preds.append((r["live_llm"] or {}).get("values") or {f: None for f in FIELDS})
                else:
                    preds.append(r["scalpel"][m])
                truths.append(r["truths"])
            summary["by_suite"][suite][m] = score_suite(preds, truths)
        summary["by_suite"][suite]["n"] = len(srows)
    for m in methods:
        preds, truths = [], []
        for r in rows:
            if m == "live_llm":
                preds.append((r["live_llm"] or {}).get("values") or {f: None for f in FIELDS})
            else:
                preds.append(r["scalpel"][m])
            truths.append(r["truths"])
        summary["overall"][m] = score_suite(preds, truths)
    summary["overall"]["n"] = len(rows)

    cas_rows = [r["scalpel"] for r in rows]
    llm_rows = [r["live_llm"] or {} for r in rows]
    zero_llm = sum(1 for r in cas_rows if r["live_attempts"] == 0)
    live_docs = [r for r in cas_rows if r["live_attempts"] > 0]
    summary["latency_tokens"] = {
        "cascade": {
            "e2e_latency": latency_stats([r["e2e_ms"] for r in cas_rows]),
            "engine_latency": latency_stats([r["engine_ms"] for r in cas_rows]),
            "engine_reported_latency": latency_stats([r["engine_latency_ms"] for r in cas_rows]),
            "e2e_latency_with_live_call": latency_stats([r["e2e_ms"] for r in live_docs]),
            "docs_zero_llm_calls": zero_llm,
            "docs_zero_llm_rate": round(zero_llm / max(1, len(rows)), 4),
            "docs_with_live_call": len(live_docs),
            "live_api_calls_total": sum(r["live_attempts"] for r in cas_rows),
            "live_success_calls_total": sum(r["live_success_calls"] for r in cas_rows),
            "live_errors_total": sum(len(r["live_errors"]) for r in cas_rows),
            "mean_tokens_total": round(sum(r["live_tokens"]["total"] for r in cas_rows) / max(1, len(rows)), 2),
            "mean_prompt_tokens": round(sum(r["live_tokens"]["prompt"] for r in cas_rows) / max(1, len(rows)), 2),
            "mean_completion_tokens": round(sum(r["live_tokens"]["completion"] for r in cas_rows) / max(1, len(rows)), 2),
            "total_cost_cny": round(sum(r["live_cost_cny"] for r in cas_rows), 6),
            "mean_cost_cny": round(sum(r["live_cost_cny"] for r in cas_rows) / max(1, len(rows)), 8),
            "est_cost_cny_per_10k": round(sum(r["live_cost_cny"] for r in cas_rows) / max(1, len(rows)) * 10000, 4),
        },
    }
    if not args.skip_llm_baseline:
        summary["latency_tokens"]["live_llm"] = {
            "latency": latency_stats([r.get("total_ms") for r in llm_rows]),
            "ttft": latency_stats([r.get("ttft_ms") for r in llm_rows]),
            "wall_latency": latency_stats([r.get("wall_ms") for r in llm_rows]),
            "mean_tokens_total": round(sum(int((r.get("tokens") or {}).get("total", 0)) for r in llm_rows) / max(1, len(rows)), 2),
            "mean_prompt_tokens": round(sum(int((r.get("tokens") or {}).get("prompt", 0)) for r in llm_rows) / max(1, len(rows)), 2),
            "mean_completion_tokens": round(sum(int((r.get("tokens") or {}).get("completion", 0)) for r in llm_rows) / max(1, len(rows)), 2),
            "total_cost_cny": round(sum(float(r.get("cost_cny") or 0.0) for r in llm_rows), 6),
            "mean_cost_cny": round(sum(float(r.get("cost_cny") or 0.0) for r in llm_rows) / max(1, len(rows)), 8),
            "est_cost_cny_per_10k": round(sum(float(r.get("cost_cny") or 0.0) for r in llm_rows) / max(1, len(rows)) * 10000, 4),
            "errors": sum(1 for r in llm_rows if r.get("values") is None),
        }
    c_tok = summary["latency_tokens"]["cascade"]["mean_tokens_total"]
    if not args.skip_llm_baseline:
        l_tok = summary["latency_tokens"]["live_llm"]["mean_tokens_total"]
        c_cost = summary["latency_tokens"]["cascade"]["mean_cost_cny"]
        l_cost = summary["latency_tokens"]["live_llm"]["mean_cost_cny"]
        summary["savings"] = {
            "tokens_reduction_pct": round((1 - c_tok / l_tok) * 100.0, 2) if l_tok else None,
            "cost_reduction_pct": round((1 - c_cost / l_cost) * 100.0, 2) if l_cost else None,
            "p50_speedup_x": round(summary["latency_tokens"]["live_llm"]["latency"]["p50_ms"] /
                                   max(1e-9, summary["latency_tokens"]["cascade"]["e2e_latency"]["p50_ms"]), 2)
            if summary["latency_tokens"]["live_llm"]["latency"].get("p50_ms") else None,
            "p95_speedup_x": round(summary["latency_tokens"]["live_llm"]["latency"]["p95_ms"] /
                                   max(1e-9, summary["latency_tokens"]["cascade"]["e2e_latency"]["p95_ms"]), 2)
            if summary["latency_tokens"]["live_llm"]["latency"].get("p95_ms") else None,
        }
    results["summary"] = summary
    results["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    results["meta"]["wall_seconds"] = round(time.time() - t_all, 1)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log("DONE " + json.dumps({"overall": summary["overall"], "savings": summary.get("savings"),
                              "latency": summary["latency_tokens"]}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip-llm-baseline", action="store_true")
    ap.add_argument("--suite-list", default="mixed,ood_split")
    args = ap.parse_args()
    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
