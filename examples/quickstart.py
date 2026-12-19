"""Minimal usage example for the pure-NumPy Scalpel v2 engine.

Run from the repository root:
    python examples/quickstart.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scalpel.scalpel_backend import CASES  # noqa: E402
from scalpel.scalpel_engine import ScalpelEngine  # noqa: E402

SAMPLE = """<div class='invoice' data-verified='true'>
<p>VENDOR :: Nova  == PAGE 2 ==  Robotics</p>
<p>INVOICE_NO :: INV-150389</p>
<p>DATE :: 2026-04-08</p>
<p>TOTAL_AMOUNT :: $14,8S0.OO</p>
<p>EMAIL :: ap95@example.com</p>
</div>
Status: VERIFIED
"""


def main():
    engine = ScalpelEngine(ROOT / "scalpel" / "scalpel_v2.npz")
    result = engine.predict(SAMPLE)
    print(f"params={engine.param_count} latency={result['latency_ms']}ms")
    for field, row in result["fields"].items():
        print(f"{field:12s} {row['route_name']:11s} conf={row['confidence']:.4f} "
              f"fragments={len(row['fragments'])} excised={len(row['excised'])} value={row['value']!r}")
    print("\nAvailable demo cases:", [f"{c['id']} ({c['title']})" for c in CASES])
    print("\nFull JSON:\n" + json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
