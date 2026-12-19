"""Scalpel v2 demo backend: real 86K model inference, SSE race and demo samples.

All extraction runs the actual trained 86,404-param checkpoint exported to
scalpel_v2.npz. The micro-patch step uses a local deterministic demo patcher
(clearly labelled rule_demo); it is not an LLM call. The visual baseline stream
is explicitly labelled simulated in every SSE event.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import re
import time
from pathlib import Path
from statistics import median

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .scalpel_engine import FIELDS, ROUTE_NAMES, ScalpelEngine

PKG_DIR = Path(__file__).resolve().parent
STATIC_DIR = PKG_DIR / "static"
WEIGHTS = PKG_DIR / "scalpel_v2.npz"
LIVE_CONFIG_PATH = Path(os.getenv(
    "SCALPEL_LIVE_CONFIG",
    str(Path.home() / ".scalpel" / "scalpel_live.json"),
))

BASE_TEXT = (
    "<div class='invoice' data-verified='true'>\n"
    "<!-- checksum:6706d7 -->\n"
    "<p>TOTAL_AMOUNT :: 14,850.00</p>\n"
    "<p>INVOICE_NO :: INV-150389</p>\n"
    "<p>DATE :: 2026-04-08</p>\n"
    "<p>VENDOR :: Nova Robotics</p>\n"
    "<p>EMAIL :: ap95@example.com</p>\n"
    "</div>\nStatus: VERIFIED\n"
)
BASE_TRUTH = {"vendor": "Nova Robotics", "invoice_no": "INV-150389",
              "date": "2026-04-08", "total_amount": "14,850.00",
              "email": "ap95@example.com"}
SPLIT_NOISE = "  == PAGE 2 ==  "

SPLIT_TEXT = (
    "<div class='invoice' data-verified='true'>\n"
    "<!-- checksum:a41f9c -->\n"
    "<p>VENDOR :: Sunrise" + SPLIT_NOISE + "Labs</p>\n"
    "<p>INVOICE_NO :: INV-20" + SPLIT_NOISE + "4588</p>\n"
    "<p>DATE :: 2026-05-12</p>\n"
    "<p>TOTAL_AMOUNT :: 12,480.00</p>\n"
    "<p>EMAIL :: billing7@example.com</p>\n"
    "</div>\nStatus: PAID\n"
)
OCR_TEXT = (BASE_TEXT.replace("14,850.00", "$14,8S0.OO")
            .replace("2026-04-08", "2O26-O4-O8")
            .replace("ap95@example.com", "ap95 [at] example (dot) com"))
EXPR_TEXT = (
    "LOG 2026-07-01 INFO invoice_parser start\n"
    "LOG 2026 INFO field=total_amount value=$1,200.00 + $50.00 tax\n"
    "LOG 2026 INFO field=invoice_no value=INV-204588\n"
    "LOG 2026 INFO field=date value=2026-05-12\n"
    "LOG 2026 INFO field=vendor value=Blue Harbor Ltd\n"
    "LOG 2026 INFO field=email value=billing7@example.com\n"
    "LOG 2026 INFO invoice_parser end\n"
)
NULL_TEXT = (
    "<div class='invoice' data-verified='true'>\n"
    "<!-- checksum:b7e21a -->\n"
    "<p>VENDOR :: Orbit Systems</p>\n"
    "<p>INVOICE_NO :: INV-330921</p>\n"
    "<p>DATE :: 2026-06-18</p>\n"
    "<p>TOTAL_AMOUNT :: Tel: 400-800-1234</p>\n"
    "<p>EMAIL :: https://orbit.example.com/support</p>\n"
    "</div>\nStatus: PENDING\n"
)
RELATIVE_TEXT = BASE_TEXT.replace(
    "<p>DATE :: 2026-04-08</p>",
    "<!-- Reference invoice date: Apr 8, 2026 -->\n<p>DATE :: Net 15 from receipt</p>")
KITCHEN_TEXT = (BASE_TEXT.replace("Nova Robotics", "Nova" + SPLIT_NOISE + "Robotics")
                .replace("<p>DATE :: 2026-04-08</p>",
                         "<!-- Reference invoice date: Apr 8, 2026 -->\n<p>DATE :: Net 15 from receipt</p>")
                .replace("14,850.00", "$14,8S0.OO")
                .replace("ap95@example.com", "https://acme.com/support"))


def _case(cid, title, tag, desc, expect, text, truth):
    return {"id": cid, "title": title, "tag": tag, "desc": desc,
            "expect": expect, "text": text, "truth": truth}


CASES = [
    _case("clean", "01 干净发票", "标准 HTML",
          "标准五字段干净发票；验证 86K 指针单次前向直接切片，不做任何生成。",
          "5 个字段全为 CLEAN；整单精确匹配；抽取链路 0 token（右侧整篇对照跟随 Live 开关）。",
          BASE_TEXT, BASE_TRUTH),
    _case("split", "02 跨页撕裂", "非连续 · q_keep",
          "供应商与发票号被 `== PAGE 2 ==` 噪声从中间劈开；q_keep 负责挖掉噪声并缝合。",
          "vendor / invoice_no 各 2 段 + 1 段挖除，精确还原为 Sunrise Labs、INV-204588；抽取链路 0 token。",
          SPLIT_TEXT, {"vendor": "Sunrise Labs", "invoice_no": "INV-204588",
                       "date": "2026-05-12", "total_amount": "12,480.00",
                       "email": "billing7@example.com"}),
    _case("ocr", "03 OCR 脏数据", "Tier-1 规则微创",
          "金额 OCR 错字（0→O/5→S）、日期 OCR 错字、邮箱混淆；全部可由本地规则可逆修复。",
          "3 个 DIRTY_PATCH；rule_demo 修成 14,850.00 / 2026-04-08 / ap95@example.com；微创链路 0 LLM token。",
          OCR_TEXT, BASE_TRUTH),
    _case("expr", "04 金额算式", "Tier-1 规则求和 · LOG 布局",
          "LOG 风格文档，总金额写成 `$1,200.00 + $50.00 tax`；由本地规则直接求和。",
          "total_amount DIRTY_PATCH → 1,250.00；其余 4 字段 CLEAN；微创链路 0 LLM token。",
          EXPR_TEXT, {"vendor": "Blue Harbor Ltd", "invoice_no": "INV-204588",
                      "date": "2026-05-12", "total_amount": "1,250.00",
                      "email": "billing7@example.com"}),
    _case("null", "05 幽灵缺失", "NULL 拒答 · 诱饵",
          "金额位置留电话号码、邮箱位置留网址；模型必须拒答，而不是瞎指诱饵。",
          "total_amount / email 路由 NULL，不输出指针；其余 3 字段 CLEAN。",
          NULL_TEXT, {"vendor": "Orbit Systems", "invoice_no": "INV-330921",
                      "date": "2026-06-18", "total_amount": None, "email": None}),
    _case("relative", "06 相对日期", "Tier-2 Live 微创",
          "`DATE :: Net 15 from receipt` 是付款条款；date 字段是开票日期，应取参考开票日期，不能加 15 天当到期日。",
          "date DIRTY_PATCH；Live 调用 DeepSeek 归一为 2026-04-08；关闭 Live 时明确显示 needs_llm。",
          RELATIVE_TEXT, BASE_TRUTH),
    _case("kitchen", "07 综合全链路", "默认 · 撕裂 + 规则 + Live + NULL",
          "一次同时包含跨页撕裂、OCR 金额、相对日期与幽灵邮箱；完整跑通 Tier-0/1/2 与整篇 Live 对照。",
          "vendor 2 段缝合；total_amount 规则 0 tok → 14,850.00；date Live 约 137 tok → 2026-04-08；email NULL；整篇对照 date 同为 2026-04-08。",
          KITCHEN_TEXT, {"vendor": "Nova Robotics", "invoice_no": "INV-150389",
                         "date": "2026-04-08", "total_amount": "14,850.00", "email": None}),
]
PRESETS = {c["id"]: c["text"] for c in CASES}
PRESETS["base"] = BASE_TEXT
PRESETS["dirty"] = OCR_TEXT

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
        s = raw.replace(" ", "").replace("_", "-").translate(_OCR_TABLE)
        if re.fullmatch(r"[A-Z]{2,10}-\d{4,12}", s):
            return {"raw": raw, "value": s, "mode": "rule_demo", "needs_llm": False,
                    "note": "spaces + OCR digits repaired"}
        return {"raw": raw, "value": None, "mode": "rule_demo", "needs_llm": True,
                "note": "invoice number needs an LLM patch backend"}
    return {"raw": raw, "value": raw, "mode": "rule_demo", "needs_llm": True,
            "note": f"no local rule for {field}"}


def load_live_config() -> dict | None:
    cfg = None
    try:
        if LIVE_CONFIG_PATH.exists():
            cfg = json.loads(LIVE_CONFIG_PATH.read_text(encoding="utf-8"))
    except Exception:
        cfg = None
    if not cfg:
        base = os.getenv("SCALPEL_LIVE_BASE_URL", "").strip()
        key = os.getenv("SCALPEL_LIVE_API_KEY", "").strip()
        model = os.getenv("SCALPEL_LIVE_MODEL", "").strip()
        if base and key and model:
            cfg = {"base_url": base, "api_key": key, "model": model}
    if not cfg or not cfg.get("api_key") or not cfg.get("base_url"):
        return None
    cfg.setdefault("provider", "deepseek")
    cfg.setdefault("model", "deepseek-chat")
    cfg.setdefault("model_display", cfg["model"])
    cfg.setdefault("input_per_m_cny", 2.0)
    cfg.setdefault("output_per_m_cny", 8.0)
    cfg.setdefault("timeout_s", 60)
    cfg.setdefault("max_tokens_patch", 80)
    cfg.setdefault("max_tokens_doc", 260)
    cfg.setdefault("price_note", "DeepSeek list price (peak): input cache-miss CNY 2/M, output CNY 8/M; off-peak CNY 1/4. Actual bill may differ.")
    return cfg


def live_meta() -> dict:
    cfg = load_live_config()
    if not cfg:
        return {"available": False, "provider": "deepseek", "model": None,
                "note": "Live API not configured on this server; Sim/rule_demo fallback only."}
    return {"available": True, "provider": cfg.get("provider"), "model": cfg["model"],
            "model_display": cfg.get("model_display"), "base_url": cfg.get("base_url"),
            "input_per_m_cny": cfg.get("input_per_m_cny"),
            "output_per_m_cny": cfg.get("output_per_m_cny"),
            "price_note": cfg.get("price_note")}


def _usage_tokens(usage: dict) -> dict:
    usage = usage or {}
    return {"prompt": int(usage.get("prompt_tokens", 0) or 0),
            "completion": int(usage.get("completion_tokens", 0) or 0),
            "total": int(usage.get("total_tokens", 0) or 0)}


def _cost_cny(usage: dict, cfg: dict) -> float:
    tok = _usage_tokens(usage)
    cost = (tok["prompt"] / 1e6 * float(cfg.get("input_per_m_cny", 2.0))
            + tok["completion"] / 1e6 * float(cfg.get("output_per_m_cny", 8.0)))
    return round(cost, 8)


def _live_totals(calls: list[dict], cfg: dict | None) -> dict:
    prompt = sum(int((c.get("tokens") or {}).get("prompt", 0) or 0) for c in calls)
    completion = sum(int((c.get("tokens") or {}).get("completion", 0) or 0) for c in calls)
    total = sum(int((c.get("tokens") or {}).get("total", 0) or 0) for c in calls)
    cost = round(sum(float(c.get("cost_cny") or 0.0) for c in calls), 8)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total,
            "cost_cny": cost, "calls": len(calls)}


def find_reference_date(text: str) -> str | None:
    m = re.search(
        r"(?:reference invoice date|invoice issued|receipt date|issued)\s*:?\s*"
        r"([A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|\d{4}-\d{2}-\d{2})",
        text, re.I)
    if not m:
        return None
    s = re.sub(r"\s+", " ", m.group(1).replace(".", "").strip())
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y",
                "%d %b %Y", "%d %B %Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_json_object(text: str) -> dict | None:
    if not text:
        return None
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            obj = json.loads(s[i:j + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _clean_live_patch_value(field: str, val):
    if val is None:
        return None
    if field == "date":
        m = re.search(r"\d{4}-\d{2}-\d{2}", str(val))
        if not m:
            return None
        try:
            dt.date.fromisoformat(m.group(0))
            return m.group(0)
        except ValueError:
            return None
    if field == "email":
        s = str(val).strip()
        return s if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", s) else None
    if field == "total_amount":
        if isinstance(val, (int, float)):
            return f"{float(val):,.2f}"
        s = str(val).strip().replace("$", "").replace("¥", "").strip()
        return s or None
    if field == "invoice_no":
        s = str(val).strip().replace(" ", "")
        return s if re.fullmatch(r"[A-Z]{2,10}-\d{4,12}", s) else None
    s = str(val).strip()
    return s or None


def call_live_patch(cfg: dict, field: str, raw: str, ref_date: str | None) -> dict:
    """Tier-2 real LLM micro-patch: sends only the short lesion + reference date."""
    t0 = time.perf_counter()
    provider = cfg.get("provider", "deepseek")
    base = {"raw": raw, "mode": "live_llm", "tier": "live_llm", "provider": provider,
            "model": cfg.get("model"), "model_display": cfg.get("model_display")}
    messages = [
        {"role": "system", "content": 'You normalize one invoice lesion. Schema semantics: date = invoice issue date, NOT payment due date; total_amount = numeric string without currency symbol; email = email address. Reply with strict JSON only: {"value":"..."}.'},
        {"role": "user", "content": f'field={field}; reference invoice date={ref_date or "unknown"}; '
                                    f'lesion={json.dumps(raw, ensure_ascii=False)}. '
                                    + ('Return the invoice issue date in YYYY-MM-DD. If the lesion is a payment term such as '
                                       '"Net 15 from receipt", use the reference invoice date as the invoice issue date; '
                                       'do NOT add the Net days (do not return the due date).'
                                       if field == "date" else "Return the normalized value for this field (total_amount numeric without currency symbol; email as address).")},
    ]
    payload = {"model": cfg.get("model"), "messages": messages, "temperature": 0,
               "max_tokens": int(cfg.get("max_tokens_patch", 80)), "stream": False}
    try:
        with httpx.Client(timeout=float(cfg.get("timeout_s", 45))) as client:
            r = client.post(cfg["base_url"].rstrip("/") + "/chat/completions",
                            headers={"Authorization": "Bearer " + cfg["api_key"],
                                     "Content-Type": "application/json"}, json=payload)
        latency = round((time.perf_counter() - t0) * 1000.0, 2)
        if r.status_code >= 400:
            return {**base, "value": None, "needs_llm": True, "latency_ms": latency,
                    "error": f"HTTP {r.status_code}: {r.text[:200]}"}
        data = r.json()
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        parsed = parse_json_object(content)
        val = _clean_live_patch_value(field, parsed.get("value") if isinstance(parsed, dict) else None)
        usage = data.get("usage") or {}
        if (field == "date" and val and ref_date and re.search(r"\bnet\s*\d+\b", raw or "", re.I)
                and val != ref_date):
            return {**base, "value": None, "needs_llm": True, "latency_ms": latency,
                    "usage": usage, "tokens": _usage_tokens(usage), "cost_cny": _cost_cny(usage, cfg),
                    "content": content[:400], "model_value": val,
                    "error": f"semantic check failed: 'Net' payment terms mean the invoice date is the reference "
                             f"invoice date {ref_date}, not {val} (due date must not be written into date)"}
        return {**base, "value": val, "needs_llm": val is None, "latency_ms": latency,
                "usage": usage, "tokens": _usage_tokens(usage), "cost_cny": _cost_cny(usage, cfg),
                "content": content[:400],
                "note": f"real {provider} local lesion patch (short lesion + reference date only)"}
    except Exception as exc:
        return {**base, "value": None, "needs_llm": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": f"{type(exc).__name__}: {exc}"}


async def resolve_patches(text: str, full: dict, patch_enabled: bool, live_cfg: dict | None):
    t0 = time.perf_counter()
    patched, calls, errors = {}, [], []
    if not patch_enabled:
        return patched, calls, errors, 0.0
    ref_date = find_reference_date(text)
    for field, row in full["fields"].items():
        if row.get("route_name") != "DIRTY_PATCH":
            continue
        raw = row.get("value") or ""
        rule = patch_field(field, raw)
        rule["tier"] = "rule_demo"
        if rule.get("needs_llm") and live_cfg is not None:
            live = await asyncio.to_thread(call_live_patch, live_cfg, field, raw, ref_date)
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
                errors.append({"field": field, "raw": raw, "stage": "micro_patch", "detail": r2["live_error"]})
        else:
            patched[field] = rule
    return patched, calls, errors, (time.perf_counter() - t0) * 1000.0


async def sim_baseline_stream(start_ts: float, full: dict, patched: dict, fallback: bool = False):
    payload = {}
    for f in FIELDS:
        row = full["fields"][f]
        if f in patched and patched[f].get("value") and not patched[f].get("needs_llm"):
            payload[f] = patched[f]["value"]
        elif row["route_name"] == "NULL":
            payload[f] = None
        else:
            payload[f] = row["value"]
    json_text = json.dumps(payload, indent=2, ensure_ascii=False)
    chunks = [json_text[i:i + 14] for i in range(0, len(json_text), 14)]
    total_tokens = max(1, round(len(json_text) / 4))
    tps, ttft_ms = 45.0, 350.0
    yield "baseline_start", {"simulated": True, "fallback": fallback, "assumed_tps": tps,
                             "assumed_ttft_ms": ttft_ms, "total_tokens_estimate": total_tokens,
                             "note": "Simulated serialized-LLM stream; no external LLM API was called."}
    await asyncio.sleep(ttft_ms / 1000.0)
    for i, chunk in enumerate(chunks):
        await asyncio.sleep(0.085)
        yield "baseline_chunk", {"simulated": True, "fallback": fallback, "chunk_index": i,
                                 "chunk_count": len(chunks), "delta": chunk,
                                 "elapsed_ms": round((time.perf_counter() - start_ts) * 1000.0, 3),
                                 "tokens_so_far": round(total_tokens * (i + 1) / len(chunks))}
    yield "baseline_done", {"simulated": True, "fallback": fallback,
                            "total_tokens_estimate": total_tokens,
                            "simulated_total_ms": round(ttft_ms + len(chunks) * 85.0, 1),
                            "chunk_count": len(chunks)}


async def live_baseline_stream(cfg: dict, text: str, ref_date: str | None):
    """Real streaming OpenAI-compatible full-document extraction with TTFT + usage."""
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    system = ("Extract invoice fields into strict JSON only with keys: vendor, invoice_no, date, "
              "total_amount, email. Semantics: date = invoice issue date, NOT payment due date; "
              "total_amount = numeric string like 14,850.00 without currency symbol; email = address or null. "
              "Use null if a field is absent. Normalize obvious OCR errors. If date text contains "
              "payment terms such as 'Net 15 from receipt', set date to the reference invoice date; "
              "do NOT add the Net days (do not return a due date in date). No markdown, no explanation.")
    user = f"Reference invoice date: {ref_date or 'not provided'}\n\nDocument:\n{text}"
    payload = {"model": cfg.get("model"), "messages": [{"role": "system", "content": system},
               {"role": "user", "content": user}], "stream": True,
               "stream_options": {"include_usage": True}, "temperature": 0,
               "max_tokens": int(cfg.get("max_tokens_doc", 260))}
    t0 = time.perf_counter()
    ttft_ms = None
    chunks, usage = [], None
    headers = {"Authorization": "Bearer " + cfg["api_key"], "Content-Type": "application/json"}
    timeout = httpx.Timeout(float(cfg.get("timeout_s", 60)), connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = await resp.aread()
                yield "error", {"simulated": False, "status": resp.status_code,
                                "detail": body.decode("utf-8", errors="ignore")[:240]}
                return
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content") or ""
                    if content:
                        now_ms = (time.perf_counter() - t0) * 1000.0
                        if ttft_ms is None:
                            ttft_ms = now_ms
                        chunks.append(content)
                        yield "chunk", {"simulated": False, "delta": content,
                                        "elapsed_ms": round(now_ms, 2),
                                        "ttft_ms": round(ttft_ms, 2)}
    total_ms = (time.perf_counter() - t0) * 1000.0
    content = "".join(chunks)
    usage = usage or {}
    yield "done", {"simulated": False, "provider": cfg.get("provider", "deepseek"),
                   "model": cfg.get("model"), "model_display": cfg.get("model_display"),
                   "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                   "total_ms": round(total_ms, 2), "usage": usage,
                   "tokens": _usage_tokens(usage), "content": content,
                   "parsed": parse_json_object(content), "cost_cny": _cost_cny(usage, cfg),
                   "price_note": cfg.get("price_note", "")}


class RaceRequest(BaseModel):
    text: str
    patch: bool = True
    baseline: bool = True
    mode: str = "sim"
    sim_fallback: bool = True


class ExtractRequest(BaseModel):
    text: str
    patch: bool = True
    mode: str = "sim"


class BatchRequest(BaseModel):
    count: int = 1000
    preset: str = "mixed"


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def attach_scalpel(app: FastAPI, data_path=None, start: bool = True) -> None:
    engine = ScalpelEngine(WEIGHTS)
    t0 = time.perf_counter()
    bench = []
    for _ in range(3):
        bench.append(engine.predict(BASE_TEXT)["latency_ms"])
    bench_median = round(float(median(bench)), 3)
    engine_name = "numpy+c-gru" if engine._fast is not None else "numpy-fallback"
    print(f"[hfpool] scalpel v2 demo attached: {engine.param_count:,} params, "
          f"engine={engine_name}, bench={bench_median} ms", flush=True)

    def meta() -> dict:
        livem = live_meta()
        return {"model": "Scalpel v2 (Envelope+Carve+Router)", "params": engine.param_count,
                "weights_bytes": WEIGHTS.stat().st_size, "engine": engine_name,
                "device": "cpu", "fields": FIELDS, "route_names": ROUTE_NAMES,
                "bench_ms": bench_median,
                "patch_backend": "rule_demo + live_llm" if livem.get("available") else "rule_demo",
                "llm_configured": bool(livem.get("available")), "live": livem, "max_chars": 768}

    def serve_demo():
        demo = STATIC_DIR / "scalpel-demo.html"
        if not demo.exists():
            raise HTTPException(404, "Scalpel demo is not deployed on this server")
        return FileResponse(demo, media_type="text/html; charset=utf-8",
                            headers={"Cache-Control": "no-store"})

    @app.get("/scalpel")
    @app.get("/scalpel-demo.html")
    def scalpel_demo():
        return serve_demo()

    @app.get("/api/scalpel/health")
    def scalpel_health():
        return {"ok": True, **meta()}

    @app.get("/api/scalpel/bootstrap")
    def scalpel_bootstrap():
        return {"meta": meta(), "base_text": BASE_TEXT, "base_truth": BASE_TRUTH,
                "cases": CASES, "presets": PRESETS}

    @app.post("/api/scalpel/extract")
    async def scalpel_extract(req: ExtractRequest):
        text = req.text
        if not text or not text.strip():
            raise HTTPException(400, "text is empty")
        if len(text) > 20000:
            raise HTTPException(400, "text exceeds 20000 characters")
        mode = req.mode if req.mode in ("sim", "live") else "sim"
        cfg = load_live_config() if mode == "live" else None
        result = await asyncio.to_thread(engine.predict, text, True)
        patched, calls, errors, patch_ms = await resolve_patches(text, result, req.patch, cfg)
        return {"meta": meta(), "mode": mode, "live_configured": cfg is not None,
                "result": result, "patched_fields": patched,
                "patch_mode": "rule_demo+live_llm" if calls else "rule_demo",
                "patch_ms": round(patch_ms, 3), "live_used": len(calls),
                "live_totals": _live_totals(calls, cfg), "live_errors": errors}

    @app.post("/api/scalpel/race")
    async def scalpel_race(req: RaceRequest, request: Request):
        text = req.text
        if not text or not text.strip():
            raise HTTPException(400, "text is empty")
        if len(text) > 20000:
            raise HTTPException(400, "text exceeds 20000 characters")
        mode = req.mode if req.mode in ("sim", "live") else "sim"
        cfg = load_live_config() if mode == "live" else None

        async def gen():
            start_ts = time.perf_counter()
            try:
                yield _sse("meta", {"meta": meta(), "mode": mode,
                                    "live_requested": mode == "live",
                                    "live_configured": cfg is not None,
                                    "simulated_baseline": mode != "live",
                                    "patch_requested": bool(req.patch)})
                if mode == "live" and cfg is None:
                    yield _sse("live_error", {
                        "stage": "config", "simulated": False, "fallback": bool(req.sim_fallback),
                        "detail": "Live API is not configured on this server; continuing with rule_demo"
                                  + (" + Sim fallback." if req.sim_fallback else ".")})
                full = await asyncio.to_thread(engine.predict, text, True)
                no_carve = await asyncio.to_thread(engine.predict, text, False)
                yield _sse("scalpel_pass1", {
                    "elapsed_ms": round((time.perf_counter() - start_ts) * 1000.0, 3),
                    "latency_ms": full["latency_ms"],
                    "result": full,
                    "no_carve": {"latency_ms": no_carve["latency_ms"], "result": no_carve},
                    "truncated": full["truncated"],
                })
                patched, calls, errors, patch_elapsed = {}, [], [], 0.0
                if req.patch:
                    patched, calls, errors, patch_elapsed = await resolve_patches(text, full, True, cfg)
                    for e in errors:
                        yield _sse("live_error", {"stage": "micro_patch", "simulated": False,
                                                  "fallback": False, **e})
                    if patched:
                        yield _sse("scalpel_patch_done", {
                            "elapsed_ms": round((time.perf_counter() - start_ts) * 1000.0, 3),
                            "patch_ms": round(patch_elapsed, 3),
                            "patch_mode": "rule_demo+live_llm" if calls else "rule_demo",
                            "patched_fields": patched,
                            "live_used": len(calls),
                            "live_totals": _live_totals(calls, cfg),
                            "live_model": cfg.get("model") if cfg else None,
                        })
                if req.baseline:
                    if mode == "live" and cfg is not None:
                        ref_date = find_reference_date(text)
                        yield _sse("live_baseline_start", {
                            "simulated": False, "provider": cfg.get("provider"),
                            "model": cfg.get("model"), "model_display": cfg.get("model_display"),
                            "price_note": cfg.get("price_note"), "ref_date": ref_date})
                        live_ok = False
                        try:
                            async for kind, payload in live_baseline_stream(cfg, text, ref_date):
                                if kind == "chunk":
                                    yield _sse("live_baseline_chunk", payload)
                                elif kind == "done":
                                    yield _sse("live_baseline_done", payload)
                                    live_ok = True
                                elif kind == "error":
                                    yield _sse("live_baseline_error", payload)
                        except Exception as exc:
                            yield _sse("live_baseline_error", {
                                "simulated": False, "detail": f"{type(exc).__name__}: {exc}"})
                        if not live_ok and req.sim_fallback:
                            async for ev, payload in sim_baseline_stream(start_ts, full, patched, fallback=True):
                                yield _sse(ev, payload)
                    elif req.sim_fallback or mode == "sim":
                        async for ev, payload in sim_baseline_stream(
                                start_ts, full, patched, fallback=(mode == "live")):
                            yield _sse(ev, payload)
                yield _sse("done", {"ok": True,
                                    "total_ms": round((time.perf_counter() - start_ts) * 1000.0, 3)})
            except Exception as exc:  # pragma: no cover - visible to the demo client
                yield _sse("error", {"detail": f"{type(exc).__name__}: {exc}"})

        return StreamingResponse(
            gen(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                     "Connection": "keep-alive"})

    @app.post("/api/scalpel/batch")
    async def scalpel_batch(req: BatchRequest):
        count = max(1, min(1500, int(req.count)))
        if req.preset not in PRESETS and req.preset != "mixed":
            raise HTTPException(400, "preset must be mixed or one of " + ", ".join(PRESETS))
        names = [c["id"] for c in CASES] if req.preset == "mixed" else [req.preset]
        texts = [PRESETS[names[i % len(names)]] for i in range(count)]

        def run():
            t0 = time.perf_counter()
            docs_no_patch = 0
            docs_with_dirty = 0
            docs_with_null = 0
            dirty_fields = 0
            null_fields = 0
            route_counts = {"CLEAN": 0, "DIRTY_PATCH": 0, "NULL": 0}
            for text in texts:
                r = engine.predict(text)
                has_dirty = any(v["route_name"] == "DIRTY_PATCH" for v in r["fields"].values())
                has_null = any(v["route_name"] == "NULL" for v in r["fields"].values())
                docs_no_patch += int(not has_dirty)
                docs_with_dirty += int(has_dirty)
                docs_with_null += int(has_null)
                for v in r["fields"].values():
                    route_counts[v["route_name"]] += 1
                dirty_fields += sum(v["route_name"] == "DIRTY_PATCH" for v in r["fields"].values())
                null_fields += sum(v["route_name"] == "NULL" for v in r["fields"].values())
            ms = (time.perf_counter() - t0) * 1000.0
            return {"count": count, "preset": req.preset, "total_ms": round(ms, 2),
                    "mean_ms_per_doc": round(ms / count, 3),
                    "docs_per_sec": round(count / max(ms / 1000.0, 1e-9), 1),
                    "docs_without_patch": docs_no_patch, "docs_with_dirty": docs_with_dirty,
                    "docs_with_null": docs_with_null, "dirty_fields": dirty_fields,
                    "null_fields": null_fields, "route_counts": route_counts,
                    "llm_calls_in_this_benchmark": 0,
                    "note": "Real engine inference only; rule_demo patching is local and no LLM was called."}
        return await asyncio.to_thread(run)
