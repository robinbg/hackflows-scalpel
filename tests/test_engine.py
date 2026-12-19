"""Smoke tests for the pure-NumPy Scalpel v2 engine (no GPU / PyTorch needed)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scalpel.scalpel_backend import CASES  # noqa: E402
from scalpel.scalpel_engine import ScalpelEngine  # noqa: E402

WEIGHTS = ROOT / "scalpel" / "scalpel_v2.npz"


class ScalpelEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ScalpelEngine(WEIGHTS)
        cls.by_id = {c["id"]: c for c in CASES}
        cls.results = {c["id"]: cls.engine.predict(c["text"]) for c in CASES}

    def field(self, case_id, field):
        return self.results[case_id]["fields"][field]

    def test_weights_and_parameter_count(self):
        self.assertEqual(WEIGHTS.stat().st_size, 325279)
        self.assertEqual(self.engine.param_count, 86404)
        self.assertEqual(len(CASES), 7)

    def test_clean(self):
        r = self.results["clean"]["fields"]
        self.assertEqual([v["route_name"] for v in r.values()], ["CLEAN"] * 5)
        self.assertEqual(r["vendor"]["value"], "Nova Robotics")
        self.assertEqual(r["invoice_no"]["value"], "INV-150389")
        self.assertEqual(r["date"]["value"], "2026-04-08")
        self.assertEqual(r["total_amount"]["value"], "14,850.00")
        self.assertEqual(r["email"]["value"], "ap95@example.com")

    def test_split_stitching(self):
        vendor = self.field("split", "vendor")
        invoice = self.field("split", "invoice_no")
        self.assertEqual(vendor["route_name"], "CLEAN")
        self.assertEqual(vendor["value"], "Sunrise Labs")
        self.assertEqual(len(vendor["fragments"]), 2)
        self.assertEqual(len(vendor["excised"]), 1)
        self.assertEqual(invoice["value"], "INV-204588")
        self.assertEqual(len(invoice["fragments"]), 2)

    def test_ocr_dirty_routing(self):
        for f, raw in (("date", "2O26-O4-O8"),
                       ("total_amount", "$14,8S0.OO"),
                       ("email", "ap95 [at] example (dot) com")):
            row = self.field("ocr", f)
            self.assertEqual(row["route_name"], "DIRTY_PATCH")
            self.assertEqual(row["value"], raw)
        self.assertEqual(self.field("ocr", "vendor")["route_name"], "CLEAN")

    def test_amount_expression_routing(self):
        row = self.field("expr", "total_amount")
        self.assertEqual(row["route_name"], "DIRTY_PATCH")
        self.assertEqual(row["value"], "$1,200.00 + $50.00 tax")

    def test_ghost_null(self):
        for f in ("total_amount", "email"):
            row = self.field("null", f)
            self.assertEqual(row["route_name"], "NULL")
            self.assertIsNone(row["value"])
        self.assertEqual(self.field("null", "vendor")["route_name"], "CLEAN")

    def test_relative_date_routing(self):
        row = self.field("relative", "date")
        self.assertEqual(row["route_name"], "DIRTY_PATCH")
        self.assertEqual(row["value"], "Net 15 from receipt")
        self.assertEqual(self.field("relative", "vendor")["route_name"], "CLEAN")

    def test_kitchen_sink(self):
        vendor = self.field("kitchen", "vendor")
        self.assertEqual(vendor["route_name"], "CLEAN")
        self.assertEqual(vendor["value"], "Nova Robotics")
        self.assertEqual(len(vendor["fragments"]), 2)
        self.assertEqual(self.field("kitchen", "date")["route_name"], "DIRTY_PATCH")
        self.assertEqual(self.field("kitchen", "total_amount")["route_name"], "DIRTY_PATCH")
        self.assertEqual(self.field("kitchen", "email")["route_name"], "NULL")


if __name__ == "__main__":
    unittest.main()
