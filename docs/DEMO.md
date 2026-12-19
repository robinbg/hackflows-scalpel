# Scalpel 86K · 零生成指针 X-Ray 中文 Demo

用最终 **86,404 参数** checkpoint 驱动的真实推理 Demo，不是静态假页面。

- 权重：`weights/scalpel_v2.pt`（352,885 字节）导出为 `scalpel/scalpel_v2.npz`（325,279 字节，21 个张量与 `.pt` 逐元素一致）。
- 推理：`scalpel/scalpel_engine.py` 用 **NumPy** 复现 v2 前向；存在 `scalpel/scalpel_fast.so` 时走 **C GRU**（`gcc -O3 -march=native -ffast-math -shared -fPIC -o scalpel_fast.so scalpel_fast.c -lm`，见 `scalpel/build_fast.sh`），否则自动回退纯 NumPy。服务端不需要 PyTorch/GPU。
- 后端：`scalpel/scalpel_backend.py`（SSE 演示 + 同步提取 + 1,000 篇批量基准 + 健康检查），由根目录 `app.py` 挂载。
- 前端：`scalpel/static/scalpel-demo.html`（单文件、CSS/JS 内联、无外网依赖；需要同源后端，不能直接双击 `file://` 打开）。

## 启动

```bash
pip install -r requirements.txt
python app.py
# 打开 http://127.0.0.1:8787/scalpel
```

在 Linux / macOS 上先 `bash scalpel/build_fast.sh` 可获得 C GRU 加速（容器实测默认用例 pass-1 约 6–8 ms）；Windows 未编译 `.so` 时走纯 NumPy 也能完整运行，只是慢一些。

## 7 个可切换测试用例

原文均为 ASCII 英文发票（模型词表 0–127、训练语料是合成英文发票），界面、用例说明和预期全部为中文。

| # | 用例 | 场景 | 预期 |
| --- | --- | --- | --- |
| 01 | 干净发票 | 标准 HTML 5 字段 | 5 字段 CLEAN，整单精确匹配；抽取链路 0 token |
| 02 | 跨页撕裂 | `vendor` / `invoice_no` 被 `== PAGE 2 ==` 劈开 | 2 段缝合 + 1 段挖除，还原 `Sunrise Labs` / `INV-204588` |
| 03 | OCR 脏数据 | `$14,8S0.OO`、`2O26-O4-O8`、`ap95 [at] example (dot) com` | 3 个 DIRTY → `rule_demo` 0 token 修复为 `14,850.00` / `2026-04-08` / `ap95@example.com` |
| 04 | 金额算式 | LOG 布局 `$1,200.00 + $50.00 tax` | `total_amount` DIRTY → `rule_demo` 本地求和 1,250.00；其余 4 字段 CLEAN |
| 05 | 幽灵缺失 | 金额留电话、邮箱留网址 | `total_amount` / `email` 路由 NULL；其余 3 字段 CLEAN |
| 06 | 相对日期 | `Net 15 from receipt` + `Reference invoice date: Apr 8, 2026` | `date` 是**开票日期** → Live 归一为 `2026-04-08`（不是 due date `2026-04-23`） |
| 07 | 综合全链路（默认） | 撕裂 + OCR 金额 + 相对日期 + NULL 邮箱 | vendor 2 段缝合；total 由 `rule_demo` 0 token 修复；date 由 Live 归一为 `2026-04-08`（约 137 tok）；email NULL |

## 页面能力

- 中文用例切换条：4+3 排布，每个用例有独立原文、中文说明和预期。
- X-Ray 原文区：真实模型 span 高亮；被 `q_keep` 挖掉的噪声显示为红色删除线，并用青色缝合弧线连接被撕开的两段。
- 外科抽取结果：5 个字段（供应商 / 发票号 / 开票日期 / 总金额 / 邮箱）的 CLEAN / DIRTY_PATCH / NULL 路由、置信度、字节偏移、碎片数、挖空数；脏字段展示 `raw → patched` Diff。
- 对照竞技场：真实 Scalpel 第一遍推理、真实微创总耗时、真实无镂空消融；整篇 LLM 对照跟随 Live 开关显示真实流式指标或明确标注的模拟流。
- `运行 1,000 篇基准`：CPU 上真实跑 1,000 篇混合用例，展示真实吞吐与零 LLM 调用；模拟 LLM 估算单独标注 `SIM`。
- `编辑原文`：可手动改原文再运行（Schema 仍为固定 5 字段）。

## 公开 API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/scalpel/health` | 模型参数、当前引擎（`numpy+c-gru` 或 `numpy-fallback`）、权重大小、启动 bench |
| GET | `/api/scalpel/bootstrap` | 元数据、基准文档、`cases`（7 个中文测试用例）与 `presets` |
| POST | `/api/scalpel/extract` | 同步提取 `{text, patch, mode:"sim"|"live"}` |
| POST | `/api/scalpel/race` | SSE 事件流 `{text, patch, baseline, mode, sim_fallback}` |
| POST | `/api/scalpel/batch` | 真实 CPU 基准 `{count, preset}`（`mixed` 轮换 7 个用例） |

## Live API 三层级联

Live 配置按以下顺序读取，**仓库内没有任何密钥**：

1. 文件 `~/.scalpel/scalpel_live.json`（可用环境变量 `SCALPEL_LIVE_CONFIG` 覆盖路径），内容形如：

   ```json
   {
     "base_url": "https://api.deepseek.com/v1",
     "api_key": "<YOUR_KEY>",
     "model": "deepseek-chat",
     "input_per_m_cny": 2.0,
     "output_per_m_cny": 8.0
   }
   ```

2. 或环境变量 `SCALPEL_LIVE_BASE_URL` / `SCALPEL_LIVE_API_KEY` / `SCALPEL_LIVE_MODEL`。

未配置时页面仍可完整运行：Tier-1 `rule_demo` 正常工作，右侧对照显示明确标注的 `SIMULATED` 计时流。

三层流程：

1. **Tier-0 86K 指针**：约 6–8 ms 定位出 `date = "Net 15 from receipt"`，路由 `DIRTY_PATCH`。
2. **Tier-1 `rule_demo`**：0 token；OCR 数字、金额算式、可逆邮箱/日期在本地修好，不触发 LLM。
3. **Tier-2 Live 局部补丁**：只有 `rule_demo` 返回 `needs_llm:true` 时才把短病灶 + reference invoice date 发给 LLM。字段语义必须是 **`date` = 开票日期（invoice issue date），不是付款到期日**：`Net 15 from receipt` 是付款条款，不能加 15 天写成 due date；应使用 reference invoice date。实测 `Net 15 from receipt`（reference `Apr 8, 2026`）→ `{"value":"2026-04-08"}`；一次实测 **127 input + 10 output = 137 tok，¥0.000334**。Prompt 已明确该语义，并在后端加了语义校验：若模型把 Net 条款算成其他日期，直接拒绝并返回 `live_error`，不会把错误日期写进 `date`。
4. **右侧真实对照**：同一个 `deepseek-chat`（实际落到 `deepseek-flash` / DeepSeek-V4.1-Flash 非思考模式）流式抽取整篇文档，记录真实 TTFT、总耗时、prompt/completion tokens 与费用估算。一次浏览器实测 **TTFT 384.5 ms、总耗时 518.8 ms、294 tok（256+38）、¥0.00082**（同日 API 直测 TTFT 214.5 ms / 总 378.7 ms）；返回 JSON 与三级级联结果一致：`date=2026-04-08`、`total_amount=14,850.00`、`email=null`。
5. **默认开关与兜底**：检测到 Live 配置时，页面加载即默认勾选 `Live API` + `LLM baseline`，开关切换会立即用当前文档重跑；`Live API` 打开时会自动勾上 `LLM baseline`。未配置 Live、手动关闭或 API 报错时走 Sim：后端发 `live_baseline_error` 后自动发带 `fallback:true` 的 `baseline_start/chunk/done`，UI 标成 `SIM · FALLBACK`；局部补丁失败则保留 `needs_llm:true` 与 `live_error`，不伪造成功。

## 实测记录（2026-12-19，部署环境复验）

- 默认（Live 自动开启）综合场景：325 字，pass-1 **约 6–8 ms**（模型前向+解码）；路由 CLEAN vendor / CLEAN invoice_no / DIRTY date / DIRTY total_amount / NULL email。Tier-1 `rule_demo` 0 tok 修正 total_amount 为 `14,850.00`；Tier-2 真实 Live 把 `Net 15 from receipt` 归一为开票日期 `2026-04-08`（137 tok，¥0.00033）。整篇 Live 对照 TTFT 384.5 ms、总 518.8 ms、294 tok、¥0.00082，speedup 68.7×。
- `运行 1,000 篇基准`：实测 **5,785.9 ms / 172.8 篇/秒**，429 篇无需 patch，999 个 DIRTY 字段 / 428 个 NULL 字段，0 次 LLM 调用（batch 不触发 LLM）。
- 逐个验证 02 跨页撕裂（2 条缝合弧线、5 字段 CLEAN）、03 OCR 脏数据（3 个 rule_demo 修复、0 tok）、04 金额算式（`$1,200.00 + $50.00 tax → 1,250.00`）、05 幽灵缺失（2 个 NULL）与 07 综合全链路（date 2026-04-08）。
- 视觉/布局复验：三栏等高；7 个中文用例 4+3 排布；Arena 徽标显示 `LIVE API · 真实 TTFT + usage`；390px 无横向溢出。截图见 [`docs/screenshot-live-desktop.png`](screenshot-live-desktop.png)。

## 诚实口径

- Tier-1 微创修复是本地确定性 **`rule_demo`**（OCR 数字修复、金额表达式求和、日期/邮箱可逆还原），0 token；只有它返回 `needs_llm: true` 时才会在 Live 模式下调用 LLM。
- 右侧 LLM 对照在 Live 开启时是真实流式调用并显示真实 TTFT / usage / 费用估算；关闭、未配置或失败时切换/回退到 **SIMULATED**（45 tok/s + 350 ms TTFT 视觉计时基准，不调用 API），并明确标记 `SIMULATED` / `SIM · FALLBACK`。
- 没有调用 GPT/Qwen/NuExtract/GLiNER；Live 通道可配置任意 OpenAI 兼容端点。
- 所有数据为合成 ASCII 发票；Demo 证明 86K 架构与训练链路，不代表真实发票生产准确率。
- 页面上的 `~318 KB` 按 `325,279 / 1024` 四舍五入；训练报告里的 `scalpel_v2.pt` 是 352,885 字节（含元数据），两者是同一组权重。
