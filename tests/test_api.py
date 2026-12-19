"""Smoke tests for the standalone FastAPI demo server (Sim mode, no external API)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402


class ScalpelApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        boot = cls.client.get("/api/scalpel/bootstrap").json()
        cls.cases = {c["id"]: c for c in boot["cases"]}
        cls.boot = boot

    def test_health_and_bootstrap(self):
        self.assertEqual(self.client.get("/healthz").json(), {"ok": True})
        health = self.client.get("/api/scalpel/health").json()
        self.assertTrue(health["ok"])
        self.assertEqual(health["params"], 86404)
        self.assertEqual(health["fields"], ["vendor", "invoice_no", "date", "total_amount", "email"])
        self.assertEqual(len(self.boot["cases"]), 7)

    def test_demo_page(self):
        resp = self.client.get("/scalpel")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Scalpel 86K", resp.text)

    def test_extract_clean(self):
        resp = self.client.post("/api/scalpel/extract", json={
            "text": self.cases["clean"]["text"], "patch": True, "mode": "sim"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        fields = data["result"]["fields"]
        self.assertEqual(fields["vendor"]["value"], "Nova Robotics")
        self.assertEqual(fields["total_amount"]["value"], "14,850.00")
        self.assertEqual(data["patch_mode"], "rule_demo")
        self.assertEqual(data["live_used"], 0)

    def test_extract_kitchen_rule_patch(self):
        resp = self.client.post("/api/scalpel/extract", json={
            "text": self.cases["kitchen"]["text"], "patch": True, "mode": "sim"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        total = data["patched_fields"]["total_amount"]
        self.assertEqual(total["value"], "14,850.00")
        self.assertEqual(total["mode"], "rule_demo")

    def test_race_sim_sse(self):
        resp = self.client.post("/api/scalpel/race", json={
            "text": self.cases["kitchen"]["text"], "patch": True,
            "baseline": True, "mode": "sim", "sim_fallback": True})
        self.assertEqual(resp.status_code, 200)
        body = resp.text
        for event in ("event: meta", "event: scalpel_pass1", "event: scalpel_patch_done",
                      "event: baseline_start", "event: done"):
            self.assertIn(event, body)

    def test_batch(self):
        resp = self.client.post("/api/scalpel/batch", json={"count": 14, "preset": "mixed"})
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["count"], 14)
        self.assertEqual(data["llm_calls_in_this_benchmark"], 0)
        self.assertEqual(sum(data["route_counts"].values()), 14 * 5)


if __name__ == "__main__":
    unittest.main()
