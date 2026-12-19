"""Unit tests for the pure-stdlib Tier-1 normalizers (scalpel.rules)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scalpel.rules import patch_field  # noqa: E402


class RuleDemoTest(unittest.TestCase):
    def test_invoice_prefix_is_preserved(self):
        # Regression: translating the whole string used to turn INV into 1NV.
        clean = patch_field("invoice_no", "INV-150389")
        self.assertFalse(clean["needs_llm"])
        self.assertEqual(clean["value"], "INV-150389")
        dirty = patch_field("invoice_no", "INV - 2O4588")
        self.assertFalse(dirty["needs_llm"])
        self.assertEqual(dirty["value"], "INV-204588")

    def test_total_amount_ocr_and_expression(self):
        ocr = patch_field("total_amount", "$14,8S0.OO")
        self.assertFalse(ocr["needs_llm"])
        self.assertEqual(ocr["value"], "14,850.00")
        expr = patch_field("total_amount", "$1,200.00 + $50.00 tax")
        self.assertEqual(expr["value"], "1,250.00")

    def test_date_and_email(self):
        self.assertEqual(patch_field("date", "2O26-O4-O8")["value"], "2026-04-08")
        self.assertTrue(patch_field("date", "Net 15 from receipt")["needs_llm"])
        self.assertEqual(patch_field("email", "ap95 [at] example (dot) com")["value"],
                         "ap95@example.com")


if __name__ == "__main__":
    unittest.main()
