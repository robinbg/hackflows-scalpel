# Scalpel v2 · 86K 零生成指针抽取（Envelope + Carve + Router）

一个 **86,404 参数**、约 **318 KiB** 的手写 PyTorch 字符级指针网络，用「包络定位 → `q_keep` 镂空缝合 → 三路路由 + 置信度校准」处理非连续、脏、缺失字段的抽取；配一个可交互的中文 X-Ray 在线 Demo（NumPy + C GRU 推理，不需要 GPU/PyTorch 也能跑）。

> 所有训练与评测数据均为**合成 ASCII 英文发票**；这是架构与训练链路验证，不代表真实发票/真实 OCR 的生产准确率。

![Scalpel v2 中文 X-Ray Demo 截图](docs/screenshot-live-desktop.png)

## 结果速览（合成数据，每套 400 篇）

最终模型 `weights/scalpel_v2.pt` / `scalpel/scalpel_v2.npz`，在留出测试集上的 `field_success`：

| 测试集 | v1 warmup（72,576 参数） | v2 无镂空消融（86,404） | v2 完整版（86,404） |
| --- | ---: | ---: | ---: |
| clean（干净） | 1.0000 | 1.0000 | **1.0000** |
| split（跨页撕裂） | 0.6725 | 0.6725 | **0.9995** |
| dirty（OCR/非原样脏字段） | 0.6995 | 1.0000 | **1.0000** |
| null（幽灵缺失） | 0.6975 | 1.0000 | **1.0000** |
| mixed（混合） | 0.8010 | 0.9165 | **1.0000** |
| ood_split（未见撕裂噪声） | 0.6575 | 0.6575 | **0.9305** |

- **消融结论**：`q_keep` 镂空头让撕裂集字段成功率从 0.6725 → 0.9995，混合集从 0.9165 → 1.0000；去掉它后撕裂字段整单精确匹配率直接掉到 0。
- **校准**：mixed 集 ECE = **0.0010**，Brier = 0.0000，平均置信度 0.9990；高置信（≥0.90）覆盖率 100%、成功率 100%。
- **随机撕裂噪声增强**：OOD 撕裂字段成功率 **0.4567 → 0.6394 → 0.7971**，OOD 字段成功率 **0.8180 → 0.8765 → 0.9305**，OOD ECE **0.1817 → 0.1230 → 0.0684**（三轮训练对比）。
- **延迟（RTX PRO 6000，PyTorch 前向）**：CUDA batch=1 512 字符 **0.601 ms**；CUDA batch=64 吞吐 **75,635 docs/s**；CPU 单线程 512 字符 13.435 ms。
- **线上 Demo（CPU，NumPy + C GRU）**：默认综合用例 pass-1 约 **6–8 ms**；1,000 篇混合基准 **5,785.9 ms / 172.8 篇/秒**，0 次 LLM 调用。

完整对比表、校准/选择性预测、延迟和口径说明见 [RESULTS.md](RESULTS.md)，原始数据见 [`results/runs/`](results/runs/) 与 [`results/summary.csv`](results/summary.csv)。

![数值实验对比图](results/comparison.svg)

## 模型结构（86,404 参数）

```text
文本（ASCII 字符，max_len=768）
  └─ Embedding(128 → 48)
       └─ 单层双向 GRU（hidden 64，输出 128）
            └─ Linear(128→96) + GELU + Linear(96→96)
                 ├─ q_start / q_end [5×96]   → 字段包络 [s, e]
                 ├─ q_keep        [5×96]   → 包络内逐字符 保留/镂空 掩码
                 ├─ q_attn        [5×96]   → 字段注意力池化
                 └─ Router Linear(196→64) + GELU + Linear(64→4)
                      → 3 路路由 {CLEAN, DIRTY_PATCH, NULL} + 1 维置信度
```

| 模块 | 参数量 |
| --- | ---: |
| v1 主干（Embedding 6,144 + BiGRU 43,776 + Proj 21,696 + q_start/q_end 960） | 72,576 |
| v2 增量（`q_keep` 480 + `q_attn` 480 + Router 12,868） | 13,828 |
| **合计** | **86,404** |

- **5 个字段**：`vendor`、`invoice_no`、`date`、`total_amount`、`email`。
- **v1 干净热启动**：6,000 篇干净文档 × 500 步，字段成功率 1.000；将 15 个共享张量加载到 v2。
- **v2 毒化训练**：16,000 篇合成文档 × 1,800 步，batch=48，lr=1.5e-3；配比 35% clean / 25% split / 25% dirty / 15% ghost-null；损失 = multi-positive span LSE + envelope 内 keep BCE + route CE + Brier 校准。
- **权重文件**：`weights/scalpel_v2.pt`（352,885 字节，含元数据 checkpoint）；`weights/v1_warmup.pt`（v1 热启动）；`scalpel/scalpel_v2.npz`（325,279 字节，21 个 float32 张量与 `.pt` 逐元素一致）。

## 仓库结构

```text
.
├─ app.py                          # 独立 FastAPI 服务：/scalpel + /api/scalpel/*
├─ requirements.txt
├─ training/
│  ├─ scalpel_v2_train.py          # 数据生成 + 模型 + 训练 + 评测 + 报告/图表（单文件可复现）
│  └─ export_npz.py                # PyTorch checkpoint → NumPy .npz
├─ scalpel/
│  ├─ scalpel_engine.py            # 纯 NumPy 推理（+ 可选 C GRU 加速）
│  ├─ scalpel_fast.c               # C 版 GRU 前向；build_fast.sh 编译为 scalpel_fast.so
│  ├─ scalpel_backend.py           # FastAPI 路由：SSE 演示 / 同步抽取 / 批量基准 / Live 级联
│  ├─ scalpel_v2.npz               # 86K 推理权重（325,279 字节）
│  └─ static/scalpel-demo.html     # 单文件中文 X-Ray 前端（7 个可切换测试用例）
├─ weights/                        # PyTorch 权重：scalpel_v2.pt / v1_warmup.pt
├─ results/
│  ├─ runs/01_v2_no_aug/           # 第 1 轮：无噪声增强
│  ├─ runs/02_v2_aug/              # 第 2 轮：首次噪声增强
│  ├─ runs/03_v2_aug2_final/       # 第 3 轮：最终版（= 线上模型），含 predictions_mixed.json
│  ├─ summary.csv                  # 脚本从 metrics.json 汇总的对比表
│  └─ comparison.svg               # 消融 + 多轮 OOD 对比图
├─ docs/
│  ├─ DEMO.md                      # Demo 使用、API、Live 级联与实测口径
│  └─ screenshot-live-desktop.png
├─ scripts/build_results.py        # 由 results/runs/*/metrics.json 重建 summary.csv + comparison.svg
├─ examples/quickstart.py          # 5 行代码调用 NumPy 引擎
└─ tests/                          # 14 个 unittest（引擎 7 用例 + API）
```

## 快速开始

### 1. 本地跑中文 X-Ray Demo

```bash
pip install -r requirements.txt
python app.py
# 打开 http://127.0.0.1:8787/scalpel
```

默认用纯 NumPy 推理（Windows 可直接跑）。在 Linux / macOS 上可以编译 C GRU 加速（容器实测约 6–8 ms/pass-1）：

```bash
bash scalpel/build_fast.sh
python app.py
```

页面能力：

- **7 个中文测试用例**：`01 干净发票`、`02 跨页撕裂`、`03 OCR 脏数据`、`04 金额算式`、`05 幽灵缺失`、`06 相对日期`、`07 综合全链路`。
- **X-Ray 原文区**：真实模型 span 高亮；`q_keep` 挖掉的噪声显示为红色删除线，并用青色缝合弧线连接被撕开的两段。
- **字段卡片**：中文名 + CLEAN / DIRTY_PATCH / NULL 路由、置信度、字节偏移、碎片数、挖空数。
- **对照竞技场**：真实 Scalpel 第一遍推理、真实微创总耗时、无镂空消融；整篇 LLM 对照支持真实 Live 流式调用或明确标注的 `SIMULATED` 模拟流。
- **1,000 篇批量基准**：真实 CPU 推理；不触发任何 LLM。
- **编辑原文**：手动改文本后重跑（Schema 固定 5 字段；当前词表为 ASCII 0–127，原文请用 ASCII 英文）。

### 2. 直接调用引擎

```bash
python examples/quickstart.py
```

```python
from scalpel import ScalpelEngine

engine = ScalpelEngine("scalpel/scalpel_v2.npz")
result = engine.predict(text)
for field, row in result["fields"].items():
    print(field, row["route_name"], row["confidence"], row["value"])
```

### 3. 跑测试

```bash
python -m unittest discover -s tests -v
```

覆盖：7 个 Demo 用例的字段路由/缝合/挖空值、权重参数量、`/api/scalpel/bootstrap`、`/extract`、`/race`（Sim SSE）、`/batch`。

### 4. 复现训练与导出

最终版（第 3 轮）训练命令：

```bash
python training/scalpel_v2_train.py \
  --out out \
  --train-size 16000 --eval-size 400 \
  --warmup-train-size 6000 --warmup-steps 500 --warmup-eval-every 100 \
  --steps 1800 --batch 48 --lr 0.0015 --eval-every 200 \
  --augment-noise
python training/export_npz.py --ckpt out/scalpel_v2.pt --out scalpel/scalpel_v2.npz
```

第 1 轮去掉 `--augment-noise`。训练脚本会在输出目录生成 `scalpel_v2.pt`、`v1_warmup.pt`、`metrics.json`、`report.md`、`chart.svg`、`predictions_mixed.json`。参考运行环境：单张 NVIDIA RTX PRO 6000 Blackwell Server Edition，最终轮 1,800 步耗时 61.12 s。

重建对比表与对比图：

```bash
python scripts/build_results.py
```

## Demo 的三层级联与 Live API

| 层级 | 做什么 | 成本 |
| --- | --- | --- |
| Tier-0 · 86K 指针模型 | 包络定位 + `q_keep` 镂空缝合 + 路由/置信度；干净和撕裂字段直接给值 | CPU，约 6–8 ms/pass-1 |
| Tier-1 · `rule_demo` | 本地确定性规则：OCR 数字还原、金额算式求和、可逆邮箱/日期修复 | 0 token |
| Tier-2 · Live 局部补丁 | 仅当 `rule_demo` 返回 `needs_llm:true`（如 `Net 15 from receipt` 相对日期）才把短病灶 + reference invoice date 发给 LLM | 实测 137 tok / ¥0.000334 |

- **Live API 默认关闭、密钥不入库**：`scalpel/scalpel_backend.py` 只从环境变量 `SCALPEL_LIVE_BASE_URL` / `SCALPEL_LIVE_API_KEY` / `SCALPEL_LIVE_MODEL`，或 `~/.scalpel/scalpel_live.json`（可用 `SCALPEL_LIVE_CONFIG` 覆盖路径）读取配置。仓库中没有任何密钥。
- 未配置 Live 时，右侧整篇对照显示明确标注的 `SIMULATED` 计时流；Live 调用失败会标 `SIM · FALLBACK`。
- Live 开启时右侧是真实流式整篇抽取：一次浏览器实测 TTFT 384.5 ms、总耗时 518.8 ms、294 tok（256+38）、¥0.00082；局部补丁 137 tok、¥0.000334。
- **日期语义**：`date` 是开票日期（invoice issue date），不是付款到期日；`Net 15 from receipt` 必须取 reference invoice date（`2026-04-08`），不能加 15 天写成 due date。后端带语义校验，模型若返回 due date 会直接拒绝并报 `live_error`。

更完整的 API 表、7 个用例预期与实测记录见 [docs/DEMO.md](docs/DEMO.md)。

## 已知短板与诚实口径

- **合成数据**：所有结果来自合成 ASCII 英文发票；词表为 0–127，暂不支持中文原文。Demo 的原文保持英文，界面/用例说明为中文。
- **dirty 的定义**：`dirty` 集的成功 = 路由到 `DIRTY_PATCH` 且病灶 span 定位正确（IoU ≥ 0.8）。训练/评测没有调用 LLM 微创修复，因此**不声称**脏字段的规范化值已由模型抽取；规范化由 Demo 的 `rule_demo` 或 Live 补丁完成。
- **OOD 仍过度自信**：最终版在未见撕裂噪声上字段成功率 0.9305、整单精确率 0.6800，但平均置信度 0.9989、ECE 0.0684。后续可继续加噪声多样性或做 OOD 温度缩放。
- **OOD 不是封闭词表测试**：OOD 使用训练中未出现的 boilerplate 串和包装形式，但其中的词仍可能出现在随机增强噪声里。
- **v1 的结构性上限**：v1 没有 NULL 头、不能镂空，split/dirty/null 失败是预期行为；它只作为热启动基线和消融对照。
- **延迟口径不同**：`RESULTS.md` 的毫秒/吞吐是训练节点上 PyTorch 前向的实测；Demo 的 6–8 ms 是部署容器里 NumPy + C GRU 的端到端 pass-1，两者不要混用。

## License

[MIT](LICENSE)
