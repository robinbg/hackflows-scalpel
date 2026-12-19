# 外部基线对比（2026-12-20 补测）

针对三个必做外部基线补齐了同口径对比：

1. **强手工正则**（纯正则 + NULL 过滤；另给「正则 + rule_demo」变体）
2. **同体量经典序列标注 BiGRU-BIO**（85,883 参数，同数据同训练步数；另给「BIO + rule_demo」变体）
3. **真实 Live LLM 整篇抽取**（DeepSeek `deepseek-chat`，`mixed` / `ood_split` 各 100 篇）对比 **Scalpel v2 三层级联**

选做的零样本 GLiNER / NuExtract 本轮**未纳入**，因此本文不给出与它们的 F1 对比。

![外部基线对比图](results/external/external_comparison.svg)

## 1. 评测协议（先看口径）

- **测试集**：直接复用训练脚本的确定性留出集（[`training/scalpel_v2_train.py`](training/scalpel_v2_train.py)）：`clean/split/dirty/null/mixed/ood_split` 各 400 篇。本地 Python 3.13 重新生成的前 24 篇 `mixed` 与训练落盘的 `predictions_mixed.json` 文本哈希完全一致（`b5986d0df79a2090`），确认同一批数据。
- **200 篇抽样**：`random.Random(20261220).sample(range(400), 100)`（排序后取索引）分别作用于 `mixed` 与 `ood_split`；所有方法在这**同一批 100+100 篇**上打分。
- **统一评分器（canonical normalized value）**：所有方法（正则、BIO、LLM、Scalpel 级联）都把输出规范化后与 truth 精确比较：
  - `vendor`：合并空白 + 大小写折叠；`invoice_no`：去空白 + 大写；`date`：规范为 `YYYY-MM-DD`；
  - `total_amount`：按数值比较、四舍五入到 2 位小数（忽略 `$`/千分位）；`email`：去首尾空白/括号 + 小写；
  - 空串 / `null` / `none` / `n/a` 视为 `None`；`None == None` 记对。
- **指标**：`field_success`（5 字段 × 文档的字段级成功率）、`exact_all_fields`（整单 5 字段全对比例）。
- **注意**：canonical 比训练脚本的严格字符串比较略宽松，因此 Scalpel 在 canonical 下的 `split` 为 1.0000/1.0000，而原生严格口径是 0.9995/0.9975；`mixed/ood_split` 的 native 表仍保留在 [RESULTS.md](RESULTS.md)。本文跨方法一律使用 canonical。

## 2. 三个基线怎么实现的（避免稻草人）

### 2.1 强手工正则（[`baselines/regex_baseline.py`](baselines/regex_baseline.py)）

- 同时覆盖本数据集的两种布局：
  - `<p>FIELD :: value</p>`（`re.S` 允许跨行）；
  - `LOG ... field=F value=V`（行内匹配，跨行噪声会截断——这正是 LOG 布局的真实弱点）。
- 剥离生成器加的 ` [auto-parsed]` / ` (OCR)` 后缀。
- 认真写了 NULL 诱饵过滤：`pending`、`TBD`、`N/A`、任意 `[...]` 占位符、`see supplier portal`、`contact portal only`、`Tel:` 电话、`http(s)://` URL。
- **regex_strong**：纯正则 + NULL 过滤，无任何模型/LLM。
- **regex_rule**：在正则抽取后，若结果不符合规范格式则调用与 Scalpel Demo 完全相同的 0-token 确定性 `rule_demo`（OCR 数字修复、金额算式求和、可逆邮箱/date 还原）；`needs_llm` 且无本地规则时返回 `None`。

### 2.2 同体量 BiGRU-BIO（[`baselines/bigru_bio_train.py`](baselines/bigru_bio_train.py)）

- 参数量 **85,883**（Scalpel v2 = 86,404，差 0.6%）：Embedding(128→48) → 1 层 BiGRU(hidden=74) → Linear(148→96)+GELU+Linear(96→96) → Linear(96→11 标签)。
- 11 标签：`O` + 5 字段 × `{B, I}`；没有指针包络、`q_keep` 镂空、字段级 NULL/路由/校准头。
- 训练：**同一份 16,000 篇毒化数据**（seed 23，`augment_noise=True`），同样的 1,800 步、batch=48、lr=1.5e-3、warmup+cosine；类权重 O=1.0、实体标签=2.0；AdamW + grad clip 1.0；按验证集（seed 123，400 篇）最佳 checkpoint 取 step 1200。
- 训练设备：**NVIDIA GB10**（当时 4 个节点中 2×RTX PRO 6000 节点离线，仅 GB10 在线；非 RTX PRO 6000）。训练循环 **19.73 s**，含数据生成/评测/测速的总墙钟 **37.07 s**；Scalpel v2 的 61.12 s 是 RTX PRO 6000 上含 v1 500 步热启动 + v2 1,800 步 + 全量评测 + 测速的总墙钟，**两者设备与统计范围不同，不能直接当作训练速度倍数**。
- 解码：按标准 BIO 取连续 B/I 片段；同一字段出现多段时，使用与 Scalpel 相同的拼接约定（vendor 以空格拼、其余直接拼），保证不靠“不会合并”制造弱点。
- 置信度（用于 ECE）：对非空字段取预测 span 内 token 的 top-1 概率均值；对空/NULL 字段取 `1 - max_t P(B_f 或 I_f)`。这是**token 概率代理**，不是单独训练的字段级校准头；ECE 在 `rule_demo` 规范化成功上计算。

### 2.3 真实 Live LLM 整篇基线（[`baselines/evaluate_cascade_live.py`](baselines/evaluate_cascade_live.py)）

- 与 Demo 的整篇对照完全相同的 prompt 与参数（`live_baseline_stream`）：DeepSeek 官方 OpenAI 兼容端点，`deepseek-chat`（实际模型显示 `DeepSeek-V4.1-Flash (deepseek-chat)`），`temperature=0`，`max_tokens=260`，要求严格 JSON、JSON 内 `date` 是开票日期而非到期日、`total_amount` 不带货币符号。
- 200 篇顺序调用，记录真实 `usage`、TTFT、总耗时；按配置的 list price 估算费用：输入 ¥2 / M tokens、输出 ¥8 / M tokens（高峰价；空闲时段约 ¥1/¥4，实际账单以平台为准）。
- **0 次请求错误 / 0 次 JSON 解析失败**。

### 2.4 Scalpel v2 三层级联

- Tier-0：86,404 参数模型导出为 `scalpel_v2.npz`（325,279 字节），容器内 **NumPy + C GRU** 推理；
- Tier-1：与 regex_rule / BIO_rule 相同的 `rule_demo`；
- Tier-2：仅当 `rule_demo` 返回 `needs_llm` 时向 Live API 发短病灶窗，记录真实 token/费用/错误。
- 评测跑在线上控制面容器（与 Demo 同一运行环境），使用仓库里的 `scalpel/` 代码快照与已配置的 Live API。

## 3. 主表：同一批 200 篇（100 mixed + 100 ood_split）

| 方法 | 体积 / 依赖 | 需训练 | mixed field / exact | ood_split field / exact | **overall field / exact** | 延迟（CPU / API） | Token / 篇 | 成本 / 万篇 |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 强手工正则（纯正则） | 0 KB / 纯 Python | 否 | 0.8580 / 0.5400 | 0.6400 / 0.0000 | 0.7490 / 0.2700 | 0.345 ms/doc（均值） | 0 | ¥0 |
| 强手工正则 + rule_demo | 0 KB / 纯 Python | 否 | 0.8960 / 0.6700 | 0.6400 / 0.0000 | 0.7680 / 0.3350 | 0.367 ms/doc（均值） | 0 | ¥0 |
| BiGRU-BIO 85,883（纯抽取） | 341 KiB / PyTorch | 19.73 s（GB10） | 0.9520 / 0.8200 | 0.9580 / 0.8200 | 0.9550 / 0.8200 | PyTorch CPU 单线程 31.0 ms（512 字符） | 0 | ¥0 |
| BiGRU-BIO 85,883 + rule_demo | 341 KiB / PyTorch | 同上 | **0.9900 / 0.9500** | 0.9580 / 0.8200 | **0.9740 / 0.8850** | 同上 | 0 | ¥0 |
| Scalpel v2 Tier-0（86K 指针） | 318 KiB / NumPy+C GRU | 61.12 s（RTX PRO 6000） | 0.9520 / 0.8200 | 0.9240 / 0.6600 | 0.9380 / 0.7400 | C 引擎 P50 6.83 ms / P95 9.71 ms | 0 | ¥0 |
| **Scalpel v2 三层级联** | 318 KiB / NumPy+C GRU + Live API | 同上 | **0.9900 / 0.9500** | 0.9240 / 0.6600 | 0.9570 / 0.8050 | **e2e P50 6.87 ms / P95 10.60 ms** | **0.64** | **¥0.0142** |
| 整篇 Live LLM（deepseek-chat） | 云端 API | 否 | 0.9740 / 0.8700 | 0.9500 / 0.7600 | 0.9620 / 0.8150 | **P50 458.31 ms / P95 1454.44 ms**；TTFT P50 298.23 ms | **305.21** | **¥8.6759** |

> 200 篇共 1000 个字段：clean 724、split 227、dirty 27、null 22。

**最直接的三个事实**

- **BiGRU-BIO + rule_demo 在这批样本上 overall 最好**（0.9740 / 0.8850），mixed 与 Scalpel 级联完全相同（0.9900 / 0.9500），ood_split 更高（0.9580 / 0.8200 vs 0.9240 / 0.6600）。经典 BIO 是强对手，`Envelope + q_keep + Router` 并没有在抽取准确率上全面赢它。
- **整篇 Live LLM 与 Scalpel 级联 overall 几乎打平**：LLM 0.9620 / 0.8150 vs 级联 0.9570 / 0.8050（+0.5pp 字段、+1.0pp 整单）。分测试集看是互相交换：mixed 上级联更高（0.9900/0.9500 vs 0.9740/0.8700），ood_split 上 LLM 更高（0.9500/0.7600 vs 0.9240/0.6600）。
- **成本/延迟是 Pareto 差异**：Token/篇 305.21 → 0.64（**−99.79%**），成本/万篇 ¥8.6759 → ¥0.0142（**−99.84%**），P50 **66.7×**、P95 **137.2×** 更快。

## 4. 完整 400 篇 × 6 测试集（统一 canonical 口径）

每格为 `field_success / exact_all_fields`：

| 方法 | clean | split | dirty | null | mixed | ood_split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 强手工正则 | 1.0000 / 1.0000 | 0.6745 / 0.0075 | 0.7255 / 0.0525 | 1.0000 / 1.0000 | 0.8460 / 0.5225 | 0.6580 / 0.0000 |
| 强手工正则 + rule_demo | 1.0000 / 1.0000 | 0.6730 / 0.0025 | 0.9245 / 0.6425 | 1.0000 / 1.0000 | 0.8985 / 0.6700 | 0.6575 / 0.0000 |
| BiGRU-BIO 85,883 | 1.0000 / 1.0000 | 0.9990 / 0.9950 | 0.7255 / 0.0525 | 1.0000 / 1.0000 | 0.9290 / 0.7650 | 0.9505 / 0.7975 |
| BiGRU-BIO 85,883 + rule_demo | 1.0000 / 1.0000 | 0.9985 / 0.9925 | 0.9245 / 0.6425 | 1.0000 / 1.0000 | 0.9815 / 0.9125 | 0.9505 / 0.7975 |
| Scalpel v2 Tier-0 | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.7255 / 0.0525 | 1.0000 / 1.0000 | 0.9295 / 0.7675 | 0.9305 / 0.6800 |
| Scalpel v2 级联（Tier-0+1+2） | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.9245 / 0.6425 | 1.0000 / 1.0000 | 0.9820 / 0.9150 | 0.9305 / 0.6800 |

**读法**

- **正则在干净模板上确实是 1.0000，且只要 0.345 ms/doc**；但 split 的 `exact_all_fields` 只有 0.0075，OOD split 整单精确率 **0.0000**，mixed 整单精确率 0.5225（加 rule_demo 0.6700）。任何新的跨页分隔符都会把它打断，说明“20 行正则”只适用于干净模板。
- **BiGRU-BIO 很强**：split 0.9990/0.9950，OOD split 0.9505/0.7975；加 rule_demo 后 mixed 0.9815/0.9125，与 Scalpel 级联 0.9820/0.9150 基本打平（差 0.0005 / 0.0025，1–2 个字段量级）。**在 OOD split 上 BIO 反而领先**（0.9505/0.7975 vs 0.9305/0.6800）。
- **BIO 的弱项是“非原样值”**：纯抽取下 dirty 只有 0.7255/0.0525；它没有 `DIRTY_PATCH` 路由，也不会把 OCR 数字/金额算式规范化——加 rule_demo 后由规则层补到 0.9245/0.6425，与 Scalpel 级联完全相同（同一条规则层的上限）。
- **Scalpel 的路由/镂空在准确率上的增益是“mixed 边际最好”，不是压倒性优势**：Tier-0 与 BIO raw 在 mixed 打平（0.9295 vs 0.9290），OOD 上 BIO raw 还更高（0.9505 vs 0.9305）。
- 所有方法在 dirty 都被同一批不可逆样本卡住（相对日期没有 reference date、邮箱数字被丢弃）。这部分差距主要来自信息丢失，不是模型能力。

## 5. 真实 Live LLM 对比细节（100 mixed + 100 ood_split）

### 5.1 准确率

| 方法 | mixed field / exact | ood_split field / exact | overall field / exact |
| --- | ---: | ---: | ---: |
| 整篇 Live LLM（deepseek-chat） | 0.9740 / 0.8700 | 0.9500 / 0.7600 | 0.9620 / 0.8150 |
| Scalpel v2 级联（Tier-0+1+2） | **0.9900 / 0.9500** | 0.9240 / 0.6600 | 0.9570 / 0.8050 |

**样本级逐字段成功率（overall）**

| 方法 | vendor | invoice_no | date | total_amount | email |
| --- | ---: | ---: | ---: | ---: | ---: |
| Live LLM | 0.980 | 0.890 | 0.975 | 0.985 | 0.980 |
| Scalpel 级联 | 0.940 | **0.980** | 0.945 | 0.970 | 0.950 |

**错误集中在哪里（200 篇，按字段 kind 统计）**

| 方法 | clean 错 | split 错 | dirty 错 | null 错 |
| --- | ---: | ---: | ---: | ---: |
| Live LLM | 0 / 724 | 30 / 227 | 8 / 27 | 0 / 22 |
| Scalpel 级联 | 0 / 724 | 38 / 227 | 5 / 27 | 0 / 22 |

- LLM 的 22 个 `invoice_no` 错误主要来自撕裂分隔符/OCR 脏写法（如 `INV-5125 | 23`、`INV-3373O7` 未规范化）；OOD 撕裂上它只用自然语言补全，错了 30 个 split 字段、但整体 split 错误比 Scalpel（38 个）少。
- Scalpel 的 12 个 `vendor` 错误主要来自 OOD 撕裂噪声：`q_keep` 把 OOD 噪声里的少量字母（如 `mrc`）留在了缝合结果里（`INVmrc-942229`、`ap12@acme-mailmrc.com`），这是 [RESULTS.md](RESULTS.md) 已披露的 OOD 过度自信问题。
- 两边在 dirty 上都几乎只错“不可恢复”的样本：相对日期（无 reference date）和数字被丢掉的混淆邮箱。

### 5.2 延迟、Token 与成本（200 篇实测）

| 指标 | Scalpel v2 级联 | 整篇 Live LLM | 对比 |
| --- | ---: | ---: | ---: |
| 端到端平均延迟 | 9.08 ms | 563.04 ms | — |
| P50 / P95 | **6.87 / 10.60 ms** | 458.31 / 1454.44 ms | **66.71× / 137.21×** |
| TTFT P50 / P95 | —（本地 CPU） | 298.23 / 1267.52 ms | — |
| 平均 token / 篇 | **0.64**（0.61 input + 0.03 output） | 305.21（262.36 input + 42.86 output） | **−99.79%** |
| 200 篇总成本 | ¥0.000284 | ¥0.173518 | — |
| 估算成本 / 万篇 | **¥0.0142** | ¥8.6759 | **−99.84%** |
| 零 LLM 调用的文档 | **199 / 200（99.5%）** | 0 / 200 | — |

- **Tier-2 的真实行为**：200 篇里只有 1 篇（`mixed[154]`，`date = "Net 15 from receipt"`）触发了 1 次真实 Tier-2 API 调用（122 input + 5 output = 127 token，¥0.000284，335.62 ms）。因为合成文档**没有提供 reference invoice date**，模型无法给出合法开票日期，后端按语义校验/格式校验判为失败，没有把猜测写进结果。因此在这批合成数据上 **Tier-2 成功补丁 = 0**，级联准确率 = Tier-0+rule_demo。
- 换个角度看：**在这批数据上，“三层级联”的省 token 主要来自 `rule_demo` 把 26/27 个脏字段本地修掉、以及 99.5% 的文档根本不需要 LLM**；Tier-2 的价值只在提供了 reference date 的场景（Demo 的「相对日期 / 综合全链路」用例：137 tok → `2026-04-08`）体现，不能把合成集上的节省归功于 Tier-2。
- 在完整 2,400 篇（6×400，仅统计级联、不调用整篇 LLM）上：**2,317 / 2,400（96.54%）文档零 LLM 调用**，83 次 Tier-2 尝试（全部因为相对日期无 reference date 而失败），平均 4.36 token/篇、¥0.0976/万篇；端到端 P50 5.67 ms / P95 12.39 ms（带 Tier-2 的 83 篇平均 414.50 ms / P50 378.81 ms / P95 725.67 ms）。

## 6. 校准与选择性预测（完整 400 篇）

| 方法 | suite | ECE ↓ | Brier ↓ | 平均置信度 | 置信度≥0.90 覆盖率 / 成功率 | 80% 覆盖风险 ↓ | 90% 覆盖风险 ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalpel v2（Brier 训练校准头） | mixed | **0.0010** | 0.0000 | 0.9990 | 1.0000 / 1.0000 | 0.0000 | 0.0000 |
| Scalpel v2 | ood_split | 0.0684 | 0.0693 | 0.9989 | 1.0000 / 0.9305 | 0.0700 | 0.0650 |
| BiGRU-BIO（token 概率代理） | mixed | 0.0181 | 0.0184 | 0.9995 | 0.9995 / 0.9815 | 0.0100 | 0.0111 |
| BiGRU-BIO（token 概率代理） | ood_split | **0.0435** | **0.0447** | 0.9940 | 0.9865 / 0.9539 | **0.0025** | **0.0033** |

**结论要按数据说，不能照搬预设**：

- 分布内 mixed 上，Scalpel 的 Brier 校准头确实把 ECE 压到 **0.0010**，低于 BIO 的 token 概率代理 **0.0181**（约 18×）。
- 但 OOD split 上 BIO 不仅准确率更高（0.9505/0.7975 vs 0.9305/0.6800），ECE（0.0435 vs 0.0684）和选择性风险（80% 覆盖 0.0025 vs 0.0700）也更好。
- 因此**不能声称“BIO 天然缺校准、Scalpel 校准全面更好”**。Scalpel 的相对优势是：有显式的、可单独解释的 `{CLEAN, DIRTY_PATCH, NULL}` 路由与病灶 span，有专门的 Brier 校准头（mixed ECE 更低），且置信度是字段级的；而 BIO 只是逐 token softmax 的代理，需要通过多段实体后处理定义字段置信度。两者 OOD 都存在置信度偏高问题（Scalpel 更明显）。

## 7. 同节点前向延迟与吞吐（GB10，PyTorch，公平对比）

> 原 RTX PRO 6000 的 Scalpel 延迟见 [RESULTS.md](RESULTS.md) §4；此处是在**同一块 NVIDIA GB10、同一段测速代码、同一批输入长度**下同时测 Scalpel v2 与 BiGRU-BIO，避免跨设备比较。测量对象是 PyTorch `model(ids)` 前向，不含解码/规则层。

| 前向 batch=1 | 128 字符 | 256 字符 | 512 字符 | 1024 字符 |
| --- | ---: | ---: | ---: | ---: |
| Scalpel v2 · CUDA（ms） | 0.3444 | 0.4075 | 0.5879 | 0.9557 |
| BiGRU-BIO · CUDA（ms） | 0.1789 | 0.2825 | 0.4793 | 0.8873 |
| Scalpel v2 · CPU 单线程（ms） | 9.6949 | 17.1329 | 30.3075 | 56.1725 |
| BiGRU-BIO · CPU 单线程（ms） | 9.4464 | 16.9716 | 31.0269 | 58.9553 |

| 吞吐配置 | Scalpel v2 | BiGRU-BIO |
| --- | ---: | ---: |
| CUDA batch=64，512 字符 | 2.249 ms/batch → **28,461.4 docs/s** | 2.51 ms/batch → 25,497.8 docs/s |
| CPU 单线程 batch=32，512 字符 | 104.854 ms/batch → 305.2 docs/s | 96.638 ms/batch → **331.1 docs/s** |

- 两者 PyTorch 前向延迟/吞吐基本同量级（CUDA 512 字符 BIO 略快，批量吞吐 Scalpel 略高；CPU 单线程几乎相同）。
- **Scalpel 的 6.87 ms 端到端 P50** 来自部署容器的 **NumPy + C GRU** 实现（无 PyTorch 运行时），比同节点 PyTorch CPU 前向（~30 ms/512 字符）低约 4–5×；这是**实现/运行时优势**，如果把 BIO 也用 C 重写，这一项差距可能缩小。

## 8. 对结论的修正（诚实口径）

1. **“为什么不写正则”**——这条成立：正则 clean 1.0000、null 1.0000、0.345 ms/doc，但一遇到撕裂/OOD 断裂就崩（OOD split 整单 0.0000，mixed 整单 0.5225–0.6700）。干净模板确实可以正则，脏/裂文档不行。
2. **“为什么不用传统 BiGRU-BIO”**——**不能靠这份数据宣称架构碾压**。在严格公平设定下（同 86K 参数、同数据、同 1,800 步、同 span 合并策略、同 rule_demo），BIO 在 mixed 上与 Scalpel 打平，在 OOD split 上更好；Scalpel 只在 mixed ECE（0.0010 vs 0.0181）与显式路由/病灶可解释性上占优。正确的表述是：**Scalpel 提供的是带字段级路由、校准与可解释挖空的纯 C/NumPy 抽取算子；BIO 是一个同量级、在纯抽取上同样强甚至 OOD 更稳的经典基线。**
3. **“整篇 LLM vs 三层级联”**——准确率打平（0.962/0.815 vs 0.957/0.805），但代价/延迟差距是数量级的：Token −99.79%、成本 −99.84%、P50 66.7× / P95 137.2× 更快；且 mixed 上级联更准，OOD 上 LLM 更准。这个 Pareto 故事可信，但不要写成“全面吊打 LLM”。
4. **Tier-2 不能被夸大**：在无 reference date 的合成 dirty 相对日期上，Tier-2 0/83 成功（全部无法恢复）；节省几乎全部来自 `rule_demo` 与绝大多数文档不需要 LLM。真实文档里若带 reference date，Tier-2 才能兑现（Demo 实测 137 tok → `2026-04-08`）。
5. **局限**：合成 ASCII 发票；每个测试集 n=400，200 篇 LLM 抽样 n=100+100；LLM `temperature=0` 两次运行仍有轻微波动（overall field 0.963→0.962，tokens 几乎不变）；BIO 只在 GB10 上训练/测速一次；无置信区间；GLiNER/NuExtract 等零样本基线未纳入。

## 9. 复现

```bash
# 1) 重新生成确定性留出集（不提交生成的大 JSON，见 .gitignore）
python baselines/eval_common.py          # suites_sample.json（100+100）
python baselines/eval_common.py --full   # suites_full.json（mixed + ood_split 各 400）
python baselines/eval_common.py --all    # suites_all.json（6 × 400）

# 2) 正则基线（本地，纯 Python）
python baselines/regex_baseline.py

# 3) BiGRU-BIO（单 GPU 节点；job 内同时测 Scalpel v2 同节点延迟）
python baselines/bigru_bio_train.py --train-size 16000 --eval-size 400 \
  --steps 1800 --batch 48 --lr 0.0015 --eval-every 200 --augment-noise \
  --scalpel-ckpt scalpel_v2.pt
# 产物：bigru_bio.pt（348,960 B）、metrics.json、predictions_sample.json、report.md
# 本次 job：job_87370e511d72b349（NVIDIA GB10，训练循环 19.73 s，best step 1200）

# 4) 真实 Live LLM + 级联（在部署容器内，使用真实 Live 配置与 C GRU）
SCALPEL_LIVE_CONFIG=/data/scalpel_live.json PYTHONPATH=/data/eval_work \
  python evaluate_cascade_live.py \
  --suites /data/eval_work/suites_sample.json \
  --out /data/eval_work/live_eval_out.json \
  --log /data/eval_work/live_eval.log

# 5) 6 × 400 全套件级联（不调用整篇 LLM）
#   --suites suites_all.json --suite-list clean,split,dirty,null,mixed,ood_split --skip-llm-baseline

# 6) 汇总
python baselines/build_external_report.py
# → results/external/external_summary.{json,csv} + external_comparison.svg
```

原始结果文件：[`results/external/`](results/external/)（`regex_metrics.json`、`bigru_bio_metrics.json`、`live_eval_out.json`、`cascade_all_summary.json`、`external_summary.{json,csv}`）；BIO 权重 [`weights/bigru_bio_86k.pt`](weights/bigru_bio_86k.pt)。

> 本轮评测中还修复了 `rule_demo` 的 `invoice_no` OCR 规则：此前对整串做 `I→1` 翻译会把前缀 `INV` 变成 `1NV`；现在只修复数字后缀并保留字母前缀（`scalpel/rules.py`，回归测试 `tests/test_rules.py`）。
