"""Consolidate all external-baseline results into summary JSON/CSV + SVG.

Inputs (produced by the scripts in this directory):
    results/external/regex_metrics.json
    results/external/regex_sample_predictions.json
    results/external/bigru_bio_metrics.json
    results/external/live_eval_out.json          # 100 mixed + 100 ood_split, cascade vs real Live LLM
    results/external/cascade_all_summary.json    # 400 x 6 suites, Scalpel tier0/tier0_rule/cascade
    baselines/suites_sample.json                 # truths for sample scoring (generated, gitignored)

Outputs:
    results/external/external_summary.json
    results/external/external_summary.csv
    results/external/external_comparison.svg

Usage:
    python baselines/build_external_report.py
"""
from __future__ import annotations

import csv
import html
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from eval_common import FIELDS, SUITES, score_suite  # noqa: E402

EXT = ROOT / "results" / "external"


def load(name):
    return json.loads((EXT / name).read_text(encoding="utf-8"))


def overall_from_suites(suite_scores: dict, suites=("mixed", "ood_split")) -> dict:
    """Aggregate field/exact counts from per-suite score dicts of equal n (100)."""
    n = sum(suite_scores[s]["n"] for s in suites)
    field_total = sum(suite_scores[s]["field_success"] * suite_scores[s]["n"] for s in suites)
    exact_total = sum(suite_scores[s]["exact_all_fields"] * suite_scores[s]["n"] for s in suites)
    return {"n": n, "field_success": round(field_total / n, 4),
            "exact_all_fields": round(exact_total / n, 4)}


def failure_breakdown(rows, variant: str):
    """Count field failures grouped by kind for a method variant in live_eval rows."""
    by_field = {f: 0 for f in FIELDS}
    by_kind = {"clean": 0, "split": 0, "dirty": 0, "null": 0}
    n_kind = {"clean": 0, "split": 0, "dirty": 0, "null": 0}
    for r in rows:
        for f in FIELDS:
            k = r["kinds"][f]
            n_kind[k] += 1
            if variant == "live_llm":
                ok = bool(((r.get("live_llm") or {}).get("score") or {}).get("fields", {}).get(f, False))
            else:
                ok = bool(r["scalpel"]["score"][variant]["fields"][f])
            if not ok:
                by_field[f] += 1
                by_kind[k] += 1
    return {"fail_by_field": by_field, "fail_by_kind": by_kind,
            "fields_by_kind": n_kind}


def main():
    regex = load("regex_metrics.json")
    regex_sample = load("regex_sample_predictions.json")
    bio = load("bigru_bio_metrics.json")
    live = load("live_eval_out.json")
    cascade_all = load("cascade_all_summary.json")
    sample_payload = json.loads((ROOT / "baselines" / "suites_sample.json").read_text(encoding="utf-8"))
    scalpel_metrics = json.loads(
        (ROOT / "results" / "runs" / "03_v2_aug2_final" / "metrics.json").read_text(encoding="utf-8"))
    weights_npz = (ROOT / "scalpel" / "scalpel_v2.npz").stat().st_size
    weights_pt = (ROOT / "weights" / "scalpel_v2.pt").stat().st_size
    bio_pt = (ROOT / "weights" / "bigru_bio_86k.pt").stat().st_size

    sample_truths = {s: [r["truths"] for r in sample_payload["suites"][s]] for s in ("mixed", "ood_split")}

    # ---- sample-level scores (same 100 + 100 docs for every method) ----
    sample = {}
    for method in ("regex_strong", "regex_rule"):
        suite_scores = {}
        for s in ("mixed", "ood_split"):
            preds = [r["pred"] for r in regex_sample[method][s]]
            suite_scores[s] = score_suite(preds, sample_truths[s])
        sample[method] = {"by_suite": suite_scores, "overall": overall_from_suites(suite_scores)}

    for variant in ("raw", "rule"):
        suite_scores = {}
        for s in ("mixed", "ood_split"):
            preds = [r[variant] for r in bio["sample"][s]["rows"]]
            suite_scores[s] = score_suite(preds, sample_truths[s])
        sample[f"bigru_bio_{variant}"] = {"by_suite": suite_scores,
                                          "overall": overall_from_suites(suite_scores)}

    ls = live["summary"]
    for m in ("tier0", "tier0_rule", "cascade", "live_llm"):
        suite_scores = {s: ls["by_suite"][s][m] for s in ("mixed", "ood_split")}
        sample[m] = {"by_suite": suite_scores, "overall": ls["overall"][m]}

    # ---- full 400-doc suite scores ----
    full = {}
    for method in ("regex_strong", "regex_rule"):
        full[method] = regex[method]["suites"]
    for variant in ("raw", "rule"):
        full[f"bigru_bio_{variant}"] = {s: bio["suites"][s][variant] for s in SUITES}
    for m in ("tier0", "tier0_rule", "cascade"):
        full[f"scalpel_{m}"] = {s: cascade_all["summary"]["by_suite"][s][m] for s in SUITES}

    # ---- calibration (full suites) ----
    cal = {
        "scalpel_v2_native": {
            "mixed": scalpel_metrics["v2_full_eval"]["mixed"],
            "ood_split": scalpel_metrics["v2_full_eval"]["ood_split"],
        },
        "bigru_bio_rule": {
            "mixed": bio["suites"]["mixed"]["calibration_rule_success"],
            "ood_split": bio["suites"]["ood_split"]["calibration_rule_success"],
        },
    }

    # ---- latency / tokens / cost ----
    lat = ls["latency_tokens"]
    cascade_lat = lat["cascade"]
    llm_lat = lat["live_llm"]
    bio_lat = bio["latency_comparison"]
    llm_sav = ls["savings"]
    cascade_full_lat = cascade_all["summary"]["latency_tokens"]["cascade"]

    # ---- method table ----
    methods = [
        {
            "id": "regex_strong", "family": "regex", "label": "强手工正则（纯正则 + NULL 过滤）",
            "params": 0, "weights_bytes": 0, "train_seconds": None, "train_device": None,
            "deps": "纯 Python 标准库", "latency_note": f"{regex['regex_strong']['mean_latency_ms_per_doc']:.3f} ms/doc（Python 单线程均值）",
            "mixed_ece": None, "ood_ece": None,
            "tokens_per_doc": 0.0, "cost_cny_per_10k": 0.0,
        },
        {
            "id": "regex_rule", "family": "regex", "label": "强手工正则 + rule_demo（0 token 规范化）",
            "params": 0, "weights_bytes": 0, "train_seconds": None, "train_device": None,
            "deps": "纯 Python 标准库", "latency_note": f"{regex['regex_rule']['mean_latency_ms_per_doc']:.3f} ms/doc（Python 单线程均值）",
            "mixed_ece": None, "ood_ece": None,
            "tokens_per_doc": 0.0, "cost_cny_per_10k": 0.0,
        },
        {
            "id": "bigru_bio_raw", "family": "biogru", "label": "BiGRU-BIO 85,883（纯抽取）",
            "params": bio["param_count"], "weights_bytes": bio_pt,
            "train_seconds": bio["train_seconds"], "train_device": bio["device"],
            "deps": "PyTorch", "latency_note": "PyTorch CPU 单线程 31.03 ms / 512 字符；CUDA 0.479 ms / 512 字符",
            "mixed_ece": None, "ood_ece": None,
            "tokens_per_doc": 0.0, "cost_cny_per_10k": 0.0,
        },
        {
            "id": "bigru_bio_rule", "family": "biogru", "label": "BiGRU-BIO 85,883 + rule_demo",
            "params": bio["param_count"], "weights_bytes": bio_pt,
            "train_seconds": bio["train_seconds"], "train_device": bio["device"],
            "deps": "PyTorch", "latency_note": "PyTorch CPU 单线程 31.03 ms / 512 字符；CUDA 0.479 ms / 512 字符",
            "mixed_ece": bio["suites"]["mixed"]["calibration_rule_success"]["ece"],
            "ood_ece": bio["suites"]["ood_split"]["calibration_rule_success"]["ece"],
            "tokens_per_doc": 0.0, "cost_cny_per_10k": 0.0,
            "ece_note": "token-probability proxy confidence",
        },
        {
            "id": "scalpel_tier0", "family": "scalpel", "label": "Scalpel v2 Tier-0（86K 指针，纯抽取）",
            "params": scalpel_metrics["param_count_v2"], "weights_bytes": weights_npz,
            "train_seconds": scalpel_metrics["total_seconds"], "train_device": scalpel_metrics["device"],
            "deps": "NumPy + C GRU（CPU）",
            "latency_note": f"C 引擎端到端 P50 {cascade_lat['engine_latency']['p50_ms']:.2f} ms / P95 {cascade_lat['engine_latency']['p95_ms']:.2f} ms",
            "mixed_ece": None, "ood_ece": None,
            "tokens_per_doc": 0.0, "cost_cny_per_10k": 0.0,
        },
        {
            "id": "scalpel_cascade", "family": "scalpel", "label": "Scalpel v2 三层级联（Tier-0 + Tier-1 + Tier-2 Live）",
            "params": scalpel_metrics["param_count_v2"], "weights_bytes": weights_npz,
            "train_seconds": scalpel_metrics["total_seconds"], "train_device": scalpel_metrics["device"],
            "deps": "NumPy + C GRU（CPU）+ Live API",
            "latency_note": f"端到端 P50 {cascade_lat['e2e_latency']['p50_ms']:.2f} ms / P95 {cascade_lat['e2e_latency']['p95_ms']:.2f} ms",
            "mixed_ece": scalpel_metrics["v2_full_eval"]["mixed"]["calibration_ece"],
            "ood_ece": scalpel_metrics["v2_full_eval"]["ood_split"]["calibration_ece"],
            "tokens_per_doc": cascade_lat["mean_tokens_total"],
            "cost_cny_per_10k": cascade_lat["est_cost_cny_per_10k"],
            "ece_note": "native full-400 suite calibrated confidence (Brier-trained)",
        },
        {
            "id": "live_llm_full", "family": "llm", "label": "整篇 Live LLM（deepseek-chat）",
            "params": None, "weights_bytes": None, "train_seconds": None, "train_device": None,
            "deps": "云端 API（DeepSeek-V4.1-Flash）",
            "latency_note": f"P50 {llm_lat['latency']['p50_ms']:.2f} ms / P95 {llm_lat['latency']['p95_ms']:.2f} ms；TTFT P50 {llm_lat['ttft']['p50_ms']:.2f} ms",
            "mixed_ece": None, "ood_ece": None,
            "tokens_per_doc": llm_lat["mean_tokens_total"],
            "cost_cny_per_10k": llm_lat["est_cost_cny_per_10k"],
        },
    ]
    sample_key = {"scalpel_tier0": "tier0", "scalpel_cascade": "cascade",
                  "live_llm_full": "live_llm"}
    for m in methods:
        mid = m["id"]
        m["sample"] = sample[sample_key.get(mid, mid)]
        m["full"] = full[mid] if mid in full else None
    method_by_id = {m["id"]: m for m in methods}

    summary = {
        "generated_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": {
            "fields": FIELDS,
            "sample": {"seed": sample_payload["sample_seed"], "size_per_suite": sample_payload["sample_size"],
                       "suites": ["mixed", "ood_split"],
                       "indices_head": [r["index"] for r in sample_payload["suites"]["mixed"][:10]]},
            "suites_full": {"n_per_suite": 400, "seeds": {"clean": 101, "split": 102, "dirty": 103,
                                                           "null": 104, "mixed": 105, "ood_split": 106}},
            "scoring": "canonical value equality (vendor casefold/whitespace, invoice_no upper/no-space, "
                       "date YYYY-MM-DD, total_amount numeric 2dp, email casefold, null==null)",
            "eco_note": "BIO raw/rule; Scalpel tier0/tier0_rule/cascade; regex strong/rule",
        },
        "methods": method_by_id,
        "calibration": {
            "scalpel_v2_native": {
                "mixed": {k: cal["scalpel_v2_native"]["mixed"][k] for k in
                          ("calibration_ece", "brier", "mean_confidence", "high_conf_90",
                           "selective_80", "selective_90")},
                "ood_split": {k: cal["scalpel_v2_native"]["ood_split"][k] for k in
                              ("calibration_ece", "brier", "mean_confidence", "high_conf_90",
                               "selective_80", "selective_90")},
            },
            "bigru_bio_rule": cal["bigru_bio_rule"],
        },
        "latency_tokens": {
            "cascade_sample_200": cascade_lat,
            "live_llm_sample_200": llm_lat,
            "savings": llm_sav,
            "bigru_bio_vs_scalpel_same_node": bio_lat,
            "regex_mean_ms_per_doc": {
                "regex_strong": regex["regex_strong"]["mean_latency_ms_per_doc"],
                "regex_rule": regex["regex_rule"]["mean_latency_ms_per_doc"],
            },
            "cascade_full_2400": cascade_full_lat,
        },
        "failure_breakdown_live_sample": {
            "tier0": failure_breakdown(live["rows"], "tier0"),
            "tier0_rule": failure_breakdown(live["rows"], "tier0_rule"),
            "cascade": failure_breakdown(live["rows"], "cascade"),
            "live_llm": failure_breakdown(live["rows"], "live_llm"),
        },
        "raw_sources": {
            "live_eval_meta": live["meta"], "live_eval_config": live["config"],
            "bigru_bio": {"device": bio["device"], "param_count": bio["param_count"],
                          "train_seconds": bio["train_seconds"], "total_seconds": bio["total_seconds"],
                          "best_step": bio["best_step"]},
            "cascade_all_meta": cascade_all["meta"],
        },
    }
    (EXT / "external_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                               encoding="utf-8")

    # ---- CSV ----
    cols = ["method", "label", "family", "deps", "params", "weights_bytes", "train_seconds", "train_device"]
    for scope in ("full", "sample"):
        for suite in SUITES if scope == "full" else ("mixed", "ood_split", "overall"):
            cols += [f"{scope}_{suite}_field", f"{scope}_{suite}_exact"]
    cols += ["mixed_ece", "ood_ece", "tokens_per_doc", "cost_cny_per_10k", "latency_note"]
    with (EXT / "external_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for m in methods:
            row = {k: m.get(k) for k in cols if k in m}
            row["method"] = m["id"]
            fm = m["full"] or {}
            for suite in SUITES:
                row[f"full_{suite}_field"] = fm.get(suite, {}).get("field_success") if fm else None
                row[f"full_{suite}_exact"] = fm.get(suite, {}).get("exact_all_fields") if fm else None
            sm = m["sample"]
            for suite in ("mixed", "ood_split", "overall"):
                row[f"sample_{suite}_field"] = sm["by_suite"][suite]["field_success"] if suite != "overall" else sm["overall"]["field_success"]
                row[f"sample_{suite}_exact"] = sm["by_suite"][suite]["exact_all_fields"] if suite != "overall" else sm["overall"]["exact_all_fields"]
            w.writerow(row)

    # ---- SVG ----
    svg_methods = ["regex_rule", "bigru_bio_raw", "bigru_bio_rule", "scalpel_tier0", "scalpel_cascade", "live_llm_full"]
    short = {"regex_strong": "regex", "regex_rule": "regex+rule", "bigru_bio_raw": "BiGRU-BIO raw",
             "bigru_bio_rule": "BiGRU-BIO+rule", "scalpel_tier0": "Scalpel Tier-0",
             "scalpel_cascade": "Scalpel cascade", "live_llm_full": "Live LLM full"}
    colors = {"regex_rule": "#94a3b8", "bigru_bio_raw": "#38bdf8", "bigru_bio_rule": "#22d3ee",
              "scalpel_tier0": "#a78bfa", "scalpel_cascade": "#b8ff3d", "live_llm_full": "#fbbf24"}
    W, H = 1120, 640
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="ui-sans-serif,Segoe UI,Arial,sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#0b1220"/>',
           '<text x="24" y="32" fill="#f1f5fb" font-size="20" font-weight="700">'
           'Scalpel v2 vs external baselines · same 200-doc sample (100 mixed + 100 ood_split)</text>',
           '<text x="24" y="53" fill="#8fa3bd" font-size="11.5">'
           'Canonical normalized-value scoring · regex/BIO scored on the exact same 100+100 docs · Live LLM = real DeepSeek chat calls</text>']
    # Panel A: sample overall field / exact
    x0, ybase, ytop = 58, 370, 100
    ph = ybase - ytop
    out.append(f'<text x="24" y="86" fill="#e9f0fa" font-size="14" font-weight="700">A · Sample overall accuracy (200 docs)</text>')
    out.append(f'<line x1="{x0}" y1="{ybase}" x2="540" y2="{ybase}" stroke="#334155"/>')
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = ybase - tick * ph
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="540" y2="{y:.1f}" stroke="#1e293b"/>')
        out.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#8fa3bd" font-size="10">{tick:.2f}</text>')
    gw, bw = 76, 20
    for i, mid in enumerate(svg_methods):
        gx = 68 + i * gw
        ov = sample[sample_key.get(mid, mid)]["overall"]
        for j, (key, color, label) in enumerate((("field_success", "#60a5fa", "field"), ("exact_all_fields", "#b8ff3d", "exact"))):
            v = ov[key]
            bx = gx + j * (bw + 4)
            bh = v * ph
            out.append(f'<rect x="{bx}" y="{ybase - bh:.1f}" width="{bw}" height="{bh:.1f}" rx="2" fill="{color}"/>')
            out.append(f'<text x="{bx + bw / 2:.1f}" y="{ybase - bh - 4:.1f}" text-anchor="middle" fill="#dbe7f5" '
                       f'font-family="monospace" font-size="8.5">{v:.3f}</text>')
        # wrapped x label
        words = short[mid].replace("+", "+ ").split(" ")
        for wi, word in enumerate(words[:2]):
            out.append(f'<text x="{gx + bw + 2}" y="{ybase + 15 + wi * 11}" text-anchor="middle" fill="#a9b8cb" font-size="8.5">{html.escape(word)}</text>')
        if len(words) > 2:
            out.append(f'<text x="{gx + bw + 2}" y="{ybase + 37}" text-anchor="middle" fill="#a9b8cb" font-size="8.5">{html.escape(" ".join(words[2:]))}</text>')
    out.append('<rect x="60" y="415" width="10" height="10" fill="#60a5fa"/><text x="75" y="424" fill="#c8d5e5" font-size="11">field_success（1000 字段）</text>')
    out.append('<rect x="230" y="415" width="10" height="10" fill="#b8ff3d"/><text x="245" y="424" fill="#c8d5e5" font-size="11">exact_all_fields（200 篇整单全对）</text>')

    # Panel B: cost bars log scale
    bx0, bybase, bytop = 650, 370, 100
    out.append('<text x="580" y="86" fill="#e9f0fa" font-size="14" font-weight="700">B · Cost per 10k docs (CNY, log scale)</text>')
    out.append(f'<line x1="{bx0}" y1="{bybase}" x2="1090" y2="{bybase}" stroke="#334155"/>')
    import math
    lo, hi = -3.0, 1.2
    for exp in (-3, -2, -1, 0, 1):
        x = bx0 + (exp - lo) / (hi - lo) * 440
        out.append(f'<line x1="{x:.1f}" y1="{bytop}" x2="{x:.1f}" y2="{bybase}" stroke="#1e293b"/>')
        out.append(f'<text x="{x:.1f}" y="{bybase + 15}" text-anchor="middle" fill="#8fa3bd" font-size="9.5">{10 ** exp:g}</text>')
    cost_rows = [("Live LLM full", 8.6759, "#fbbf24"), ("Scalpel cascade", 0.0142, "#b8ff3d")]
    for i, (label, val, color) in enumerate(cost_rows):
        y = 155 + i * 88
        xend = bx0 + (math.log10(val) - lo) / (hi - lo) * 440
        out.append(f'<rect x="{bx0}" y="{y}" width="{max(2, xend - bx0):.1f}" height="26" rx="2" fill="{color}"/>')
        out.append(f'<text x="{bx0 + 8}" y="{y - 8}" fill="#dbe7f5" font-size="12" font-weight="700">{label}</text>')
        out.append(f'<text x="{xend + 8:.1f}" y="{y + 18}" fill="{color}" font-family="monospace" font-size="12">¥{val:.4f}</text>')
    out.append('<text x="592" y="318" fill="#c8d5e5" font-size="11">regex / BiGRU-BIO / Tier-0 / cascade 规则-only 流量：0 token，¥0</text>')
    out.append('<text x="592" y="338" fill="#7f95b2" font-size="10.5">Live LLM: 305.21 tok/篇 · cascade: 0.64 tok/篇（200 篇里 1 次 Tier-2 尝试）</text>')
    out.append('<text x="24" y="470" fill="#e9f0fa" font-size="13" font-weight="700">Key deltas</text>')
    lines = [
        "· Sample overall field / exact: Live LLM 0.962 / 0.815 · Scalpel cascade 0.957 / 0.805 · BiGRU-BIO+rule 0.974 / 0.885 · regex+rule 0.768 / 0.335",
        "· Latency P50 / P95: cascade 6.87 / 10.60 ms vs Live LLM 458.31 / 1454.44 ms (66.7× / 137.2×) · 200-doc tokens: 0.64 vs 305.21 per doc",
        "· Full-400 mixed: cascade 0.9820 / 0.9150 vs BiGRU-BIO+rule 0.9815 / 0.9125 (tie) · Full-400 ood_split: cascade 0.9305 / 0.6800 vs BIO+rule 0.9505 / 0.7975",
        "· Mixed ECE: Scalpel 0.0010 vs BIO proxy 0.0181 · OOD ECE: Scalpel 0.0684 vs BIO proxy 0.0435 (BIO is a strong baseline; Scalpel is not a universal win)",
    ]
    for i, line in enumerate(lines):
        out.append(f'<text x="34" y="{497 + i * 23}" fill="#c8d5e5" font-size="11">{html.escape(line)}</text>')
    out.append('<text x="24" y="612" fill="#7f95b2" font-size="10">Synthetic ASCII invoices only. BIO confidence = token-probability proxy. Cascade Tier-2 had no reference date on synthetic dirty relative dates (0 successful patches).</text>')
    out.append('</svg>')
    (EXT / "external_comparison.svg").write_text("\n".join(out), encoding="utf-8")

    # ---- console summary ----
    for m in methods:
        sm, fm = m["sample"], m["full"]
        print(f"{m['id']:18s} sample overall={sm['overall']['field_success']:.4f}/{sm['overall']['exact_all_fields']:.4f} "
              f"mixed={sm['by_suite']['mixed']['field_success']:.4f}/{sm['by_suite']['mixed']['exact_all_fields']:.4f} "
              f"ood={sm['by_suite']['ood_split']['field_success']:.4f}/{sm['by_suite']['ood_split']['exact_all_fields']:.4f}")
        if fm:
            print("   full:", " ".join(f"{s}={fm[s]['field_success']:.4f}/{fm[s]['exact_all_fields']:.4f}" for s in SUITES))
    print("wrote external_summary.json/csv and external_comparison.svg")


if __name__ == "__main__":
    main()
