"""Rebuild summary.csv and comparison.svg from the raw metrics.json files.

Usage:
    python scripts/build_results.py

Inputs:
    results/runs/*/metrics.json   (verbatim outputs of training/scalpel_v2_train.py)

Outputs:
    results/summary.csv
    results/comparison.svg
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"
OUT_CSV = ROOT / "results" / "summary.csv"
OUT_SVG = ROOT / "results" / "comparison.svg"

RUN_LABELS = {
    "01_v2_no_aug": "v2 base · no noise aug (run 1)",
    "02_v2_aug": "v2 + noise aug (run 2)",
    "03_v2_aug2_final": "v2 + noise aug · final (run 3)",
}
SUITES = ["clean", "split", "dirty", "null", "mixed", "ood_split"]


def load_runs():
    runs = []
    for run_dir in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()):
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        runs.append((run_dir.name, metrics))
    return runs


def get(m: dict, *path, default=None):
    cur = m
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def build_csv(runs):
    columns = [
        "run", "label", "augment_noise", "train_seconds", "params_v1", "params_v2",
        "v1_clean_field_success", "v1_mixed_field_success", "v1_ood_split_field_success",
        "v2_no_carve_mixed_field_success", "v2_no_carve_mixed_exact_all",
        "v2_full_clean_field_success", "v2_full_split_field_success", "v2_full_split_exact_all",
        "v2_full_dirty_field_success", "v2_full_null_field_success",
        "v2_full_mixed_field_success", "v2_full_mixed_exact_all",
        "v2_full_ood_split_field_success", "v2_full_ood_split_exact_all",
        "v2_full_ood_split_split_only_success",
        "mixed_ece", "mixed_brier", "mixed_mean_confidence",
        "ood_split_ece", "ood_split_brier", "ood_split_mean_confidence",
        "cuda_forward_128_ms", "cuda_forward_256_ms", "cuda_forward_512_ms", "cuda_forward_1024_ms",
        "cpu_forward_128_ms", "cpu_forward_256_ms", "cpu_forward_512_ms", "cpu_forward_1024_ms",
        "cuda_batch64_512_docs_per_sec", "cpu_batch32_512_docs_per_sec",
    ]
    rows = []
    for name, m in runs:
        label = RUN_LABELS.get(name, name)
        cuda_by_len = {int(x["input_chars"]): x["forward_ms"] for x in m.get("latency", {}).get("cuda", [])}
        cpu_by_len = {int(x["input_chars"]): x["forward_ms"] for x in m.get("latency", {}).get("cpu", [])}
        row = {
            "run": name,
            "label": label,
            "augment_noise": bool(get(m, "config", "augment_noise", default=False)),
            "train_seconds": m.get("total_seconds"),
            "params_v1": m.get("param_count_v1"),
            "params_v2": m.get("param_count_v2"),
            "v1_clean_field_success": get(m, "v1_warmup_eval", "clean", "field_success"),
            "v1_mixed_field_success": get(m, "v1_warmup_eval", "mixed", "field_success"),
            "v1_ood_split_field_success": get(m, "v1_warmup_eval", "ood_split", "field_success"),
            "v2_no_carve_mixed_field_success": get(m, "v2_no_carve_eval", "mixed", "field_success"),
            "v2_no_carve_mixed_exact_all": get(m, "v2_no_carve_eval", "mixed", "exact_all_fields"),
            "v2_full_clean_field_success": get(m, "v2_full_eval", "clean", "field_success"),
            "v2_full_split_field_success": get(m, "v2_full_eval", "split", "field_success"),
            "v2_full_split_exact_all": get(m, "v2_full_eval", "split", "exact_all_fields"),
            "v2_full_dirty_field_success": get(m, "v2_full_eval", "dirty", "field_success"),
            "v2_full_null_field_success": get(m, "v2_full_eval", "null", "field_success"),
            "v2_full_mixed_field_success": get(m, "v2_full_eval", "mixed", "field_success"),
            "v2_full_mixed_exact_all": get(m, "v2_full_eval", "mixed", "exact_all_fields"),
            "v2_full_ood_split_field_success": get(m, "v2_full_eval", "ood_split", "field_success"),
            "v2_full_ood_split_exact_all": get(m, "v2_full_eval", "ood_split", "exact_all_fields"),
            "v2_full_ood_split_split_only_success": get(
                m, "v2_full_eval", "ood_split", "per_kind", "split", "success"),
            "mixed_ece": get(m, "v2_full_eval", "mixed", "calibration_ece"),
            "mixed_brier": get(m, "v2_full_eval", "mixed", "brier"),
            "mixed_mean_confidence": get(m, "v2_full_eval", "mixed", "mean_confidence"),
            "ood_split_ece": get(m, "v2_full_eval", "ood_split", "calibration_ece"),
            "ood_split_brier": get(m, "v2_full_eval", "ood_split", "brier"),
            "ood_split_mean_confidence": get(m, "v2_full_eval", "ood_split", "mean_confidence"),
            "cuda_forward_128_ms": cuda_by_len.get(128),
            "cuda_forward_256_ms": cuda_by_len.get(256),
            "cuda_forward_512_ms": cuda_by_len.get(512),
            "cuda_forward_1024_ms": cuda_by_len.get(1024),
            "cpu_forward_128_ms": cpu_by_len.get(128),
            "cpu_forward_256_ms": cpu_by_len.get(256),
            "cpu_forward_512_ms": cpu_by_len.get(512),
            "cpu_forward_1024_ms": cpu_by_len.get(1024),
            "cuda_batch64_512_docs_per_sec": get(m, "latency", "cuda_throughput", "docs_per_sec"),
            "cpu_batch32_512_docs_per_sec": get(m, "latency", "cpu_throughput", "docs_per_sec"),
        }
        rows.append(row)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def build_svg(runs):
    final = next(m for n, m in runs if n == "03_v2_aug2_final")
    series = [
        ("v1 warmup (72,576)", "#6b7280", [get(final, "v1_warmup_eval", s, "field_success") for s in SUITES]),
        ("v2 no-carve (86,404)", "#38bdf8", [get(final, "v2_no_carve_eval", s, "field_success") for s in SUITES]),
        ("v2 full (86,404)", "#b8ff3d", [get(final, "v2_full_eval", s, "field_success") for s in SUITES]),
    ]
    suite_labels = ["clean", "split", "dirty", "null", "mixed", "ood_split"]
    W, H = 1120, 660
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        f'font-family="ui-sans-serif,Segoe UI,Arial,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#0b1220"/>',
        '<text x="24" y="34" fill="#f1f5fb" font-size="20" font-weight="700">'
        'Scalpel v2 · numerical experiment comparison</text>',
        '<text x="24" y="56" fill="#8fa3bd" font-size="12">'
        'Held-out suites: 400 synthetic invoices each · device NVIDIA RTX PRO 6000 Blackwell Server Edition · all numbers from results/runs/*/metrics.json</text>',
        '<text x="24" y="90" fill="#e9f0fa" font-size="14" font-weight="700">'
        'A · Field success by model variant (final run)</text>',
    ]
    # Panel A: grouped bars.
    x0, y_base, y_top = 52, 370, 112
    plot_h = y_base - y_top
    out.append(f'<line x1="{x0}" y1="{y_base}" x2="510" y2="{y_base}" stroke="#334155"/>')
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = y_base - tick * plot_h
        out.append(f'<line x1="{x0}" y1="{y:.1f}" x2="510" y2="{y:.1f}" stroke="#1e293b"/>')
        out.append(f'<text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#8fa3bd" font-size="10">{tick:.1f}</text>')
    group_w = 72
    bar_w = 15
    for gi, suite in enumerate(SUITES):
        gx = 64 + gi * group_w
        for si, (_, color, vals) in enumerate(series):
            v = vals[gi]
            bx = gx + si * (bar_w + 3)
            bh = v * plot_h
            out.append(f'<rect x="{bx}" y="{y_base - bh:.1f}" width="{bar_w}" height="{bh:.1f}" rx="2" fill="{color}"/>')
            out.append(f'<text x="{bx + bar_w / 2:.1f}" y="{y_base - bh - 5:.1f}" text-anchor="middle" '
                       f'fill="#dbe7f5" font-family="monospace" font-size="8.5">{v:.2f}</text>')
        out.append(f'<text x="{gx + 27}" y="{y_base + 16}" text-anchor="middle" fill="#a9b8cb" font-size="10">{suite}</text>')
    for si, (label, color, _) in enumerate(series):
        ly = y_base + 40 + si * 18
        out.append(f'<rect x="52" y="{ly - 9}" width="10" height="10" fill="{color}"/>')
        out.append(f'<text x="68" y="{ly}" fill="#c8d5e5" font-size="11">{label}</text>')

    # Panel B: OOD split-noise across runs.
    bx0, by0, by1 = 650, 370, 112
    bplot_h = by0 - by1
    vmin, vmax = 0.4, 1.0
    out.append('<text x="560" y="90" fill="#e9f0fa" font-size="14" font-weight="700">'
               'B · OOD split-noise generalization across runs</text>')
    out.append(f'<line x1="{bx0}" y1="{by0}" x2="1070" y2="{by0}" stroke="#334155"/>')
    out.append(f'<line x1="{bx0}" y1="{by1}" x2="{bx0}" y2="{by0}" stroke="#334155"/>')
    for tick in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = by0 - (tick - vmin) / (vmax - vmin) * bplot_h
        out.append(f'<line x1="{bx0}" y1="{y:.1f}" x2="1070" y2="{y:.1f}" stroke="#1e293b"/>')
        out.append(f'<text x="{bx0 - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#8fa3bd" font-size="10">{tick:.1f}</text>')
    out.append(f'<text x="560" y="{by0 + 38}" fill="#7f95b2" font-size="10">Y-axis starts at 0.40 (not zero)</text>')

    xs = [700, 860, 1020]
    xlabels = ["run 1 · no aug", "run 2 · aug", "run 3 · final aug"]
    for xi, lab in zip(xs, xlabels):
        out.append(f'<text x="{xi}" y="{by0 + 16}" text-anchor="middle" fill="#a9b8cb" font-size="10">{lab}</text>')

    def yval(v):
        return by0 - (v - vmin) / (vmax - vmin) * bplot_h

    line_specs = [
        ("v2 full · OOD field_success", "#b8ff3d",
         [get(m, "v2_full_eval", "ood_split", "field_success") for _, m in runs]),
        ("v2 full · OOD split-field exact", "#38bdf8",
         [get(m, "v2_full_eval", "ood_split", "per_kind", "split", "success") for _, m in runs]),
        ("v2 full · OOD exact_all_fields", "#a78bfa",
         [get(m, "v2_full_eval", "ood_split", "exact_all_fields") for _, m in runs]),
        ("v2 no-carve · OOD field_success", "#94a3b8",
         [get(m, "v2_no_carve_eval", "ood_split", "field_success") for _, m in runs]),
    ]
    for label, color, vals in line_specs:
        pts = " ".join(f"{x},{yval(v):.1f}" for x, v in zip(xs, vals))
        dash = ' stroke-dasharray="6 4"' if "no-carve" in label else ""
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.4"{dash}/>')
        for x, v in zip(xs, vals):
            out.append(f'<circle cx="{x}" cy="{yval(v):.1f}" r="3.2" fill="{color}"/>')
        v = vals[-1]
        out.append(f'<text x="{xs[-1] + 8}" y="{yval(v) - 6:.1f}" fill="{color}" font-family="monospace" font-size="9.5">{v:.4f}</text>')
    for li, (label, color, _) in enumerate(line_specs):
        ly = by0 + 52 + li * 17
        dash = ' stroke-dasharray="6 4"' if "no-carve" in label else ""
        out.append(f'<line x1="600" y1="{ly - 3}" x2="622" y2="{ly - 3}" stroke="{color}" stroke-width="2.4"{dash}/>')
        out.append(f'<text x="630" y="{ly}" fill="#c8d5e5" font-size="11">{label}</text>')

    out.append('<text x="24" y="632" fill="#7f95b2" font-size="10">'
               'Synthetic ASCII invoices only. OOD split uses unseen boilerplate marker strings; its vocabulary can still appear in random '
               'augmentation noise. See RESULTS.md for definitions and caveats.</text>')
    out.append('</svg>')
    OUT_SVG.write_text("\n".join(out), encoding="utf-8")


def main():
    runs = load_runs()
    if not runs:
        raise SystemExit("no runs found under results/runs")
    rows = build_csv(runs)
    build_svg(runs)
    print(f"wrote {OUT_CSV} ({len(rows)} runs)")
    print(f"wrote {OUT_SVG}")
    for r in rows:
        print(f"  {r['run']}: OOD field={r['v2_full_ood_split_field_success']:.4f} "
              f"OOD split-field={r['v2_full_ood_split_split_only_success']:.4f} "
              f"mixed ECE={r['mixed_ece']:.4f}")


if __name__ == "__main__":
    main()
