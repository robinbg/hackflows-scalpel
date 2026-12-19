"""Pure-stdlib deterministic Tier-1 normalizers (rule_demo).

These rules handle reversible synthetic dirt without any LLM call:
- total_amount: OCR digit repair + currency normalization, or arithmetic sum of
  ``$a + $b tax`` expressions.
- date: OCR digit repair for ISO-like dates (relative/natural dates need Tier-2).
- email: ``[at]`` / ``(dot)`` obfuscation reversal.
- invoice_no: whitespace removal + OCR repair of the numeric suffix only
  (the alphabetic prefix such as ``INV`` is never translated).
"""
from __future__ import annotations

import re

_OCR_TABLE = str.maketrans({"O": "0", "o": "0", "S": "5", "s": "5", "l": "1", "I": "1", "Z": "2"})


def patch_field(field: str, raw: str) -> dict:
    """Local rule_demo patcher for reversible synthetic dirt; LLM-swappable."""
    raw = (raw or "").strip()
    if not raw:
        return {"raw": raw, "value": None, "mode": "rule_demo", "needs_llm": True,
                "note": "empty lesion"}
    if field == "total_amount":
        if "+" in raw and "tax" in raw.lower():
            nums = re.findall(r"\d[\d,]*(?:\.\d+)?", raw)
            if len(nums) >= 2:
                total = sum(float(x.replace(",", "")) for x in nums)
                return {"raw": raw, "value": f"{total:,.2f}", "mode": "rule_demo",
                        "needs_llm": False, "note": "arithmetic expression summed"}
        s = raw
        if s and s[0] in "$S":
            s = s[1:].strip()
        s = s.translate(_OCR_TABLE).replace(" ", "")
        if re.fullmatch(r"\d{1,3}(?:,\d{3})*(?:\.\d{2})?", s) or re.fullmatch(r"\d+(?:\.\d{2})?", s):
            if "." not in s:
                s += ".00"
            whole, frac = s.split(".", 1)
            whole = whole.replace(",", "")
            val = f"{int(whole):,}.{frac}"
            return {"raw": raw, "value": val, "mode": "rule_demo", "needs_llm": False,
                    "note": "OCR digits repaired + currency normalized"}
        return {"raw": raw, "value": None, "mode": "rule_demo", "needs_llm": True,
                "note": "non-numeric amount needs an LLM patch backend"}
    if field == "date":
        s = raw.translate(_OCR_TABLE)
        m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s)
        if m:
            val = f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
            return {"raw": raw, "value": val, "mode": "rule_demo", "needs_llm": False,
                    "note": "OCR date digits repaired"}
        return {"raw": raw, "value": None, "mode": "rule_demo", "needs_llm": True,
                "note": "relative/natural date needs an LLM patch backend"}
    if field == "email":
        s = raw
        s = re.sub(r"\s*\[at\]\s*", "@", s, flags=re.I)
        s = re.sub(r"\s*\(dot\)\s*", ".", s, flags=re.I)
        s = s.replace(" ", "")
        if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", s):
            return {"raw": raw, "value": s, "mode": "rule_demo", "needs_llm": False,
                    "note": "obfuscation reversed"}
        return {"raw": raw, "value": None, "mode": "rule_demo", "needs_llm": True,
                "note": "email needs an LLM patch backend"}
    if field == "invoice_no":
        s = raw.replace(" ", "").replace("_", "-")
        m = re.fullmatch(r"([A-Za-z]{2,10})-([0-9OoIlZz]{4,12})", s)
        if m:
            # Only OCR-repair the numeric suffix; the alphabetic prefix (e.g. INV)
            # must not be translated (I -> 1 would corrupt a clean invoice number).
            prefix, digits = m.group(1).upper(), m.group(2).translate(_OCR_TABLE)
            if re.fullmatch(r"\d{4,12}", digits):
                cleaned = prefix + "-" + digits
                if re.fullmatch(r"[A-Z]{2,10}-\d{4,12}", cleaned):
                    return {"raw": raw, "value": cleaned, "mode": "rule_demo",
                            "needs_llm": False, "note": "spaces + OCR digits repaired"}
        return {"raw": raw, "value": None, "mode": "rule_demo", "needs_llm": True,
                "note": "invoice number needs an LLM patch backend"}
    return {"raw": raw, "value": raw, "mode": "rule_demo", "needs_llm": True,
            "note": f"no local rule for {field}"}
