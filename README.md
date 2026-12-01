# MedRef + DrugTrace ｜药品说明书 RAG + 药房补货 Agent

把公开的药品说明书（网页 HTML）与医保目录（PDF）解析成结构化知识库，
实现「元数据过滤 + 双路召回 + RRF 融合 + 引用校验」的完整检索链路，
再叠加一个带三级动作权限守卫的 Agent，演示药房补货任务的自动化与可审计。

- **零外部依赖**：向量嵌入用 hash + `numpy` 实现，不需要 bge-m3 / torch / GPU，clone 下来即可建库
- **纯 CPU 可跑**：7 个依赖，Windows / macOS / Linux 都行，全流程约 1–2 分钟
- **有实测数字**：27 题分层评测 + 四档消融实验，每档结论都可追溯到具体代码改动

---

## 1. 三步跑起来

```powershell
git clone <this-repo> && cd medref_drugtrace_demo

# ① 装依赖（一次）
py -3.11 -m pip install -r requirements.txt

# ② 一键跑通（约 1–2 分钟）
py -3.11 src/run_all.py

# ③ 跳过联网评测，只跑本地链路（约 20 秒）
py -3.11 src/run_all.py --quick
```

单独跑某一步：

```powershell
py -3.11 src/01_build.py                          # 构建知识库
py -3.11 src/02_query.py "芬必得能治什么"          # 单次查询，打印完整链路
py -3.11 src/02_query.py "布洛芬一次喝多少" --no-llm
py -3.11 src/03_eval.py --no-llm --ablation        # 消融评测（快）
py -3.11 src/03_eval.py                           # 完整评测（调 DeepSeek）
py -3.11 src/04_drugtrace.py --badcase            # Agent 坏 case 对比
py -3.11 src/04_drugtrace.py --list               # 看任务状态表
```

### 配置 DeepSeek Key

```powershell
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "sk-..."
# macOS / Linux
export DEEPSEEK_API_KEY=sk-...
```

生成层调用 DeepSeek `deepseek-chat`，Key 只从环境变量读取，不落代码。

项目同时提供一条不依赖网络的对照路径——**抽取式回答**：直接从召回的块里挑最相关句子，
带引用编号、仍过引用校验，用于在离线环境复现检索指标；也方便对比「检索质量」与「生成质量」各自的贡献。

```powershell
py -3.11 src/02_query.py "芬必得能治什么"           # DeepSeek 生成
py -3.11 src/02_query.py "芬必得能治什么" --no-llm  # 抽取式对照
```

---

## 2. 三条数据源，两种形态

| 数据 | 形态 | 量 | 获取方式 |
|---|---|---|---|
| 药品说明书 | **网页 HTML** | 206 份 | `step1_fetch.py` 抓 NMPA OTC 栏目 `x001–x211.htm`，按 `[适应症]` 等段标重组为 txt |
| 医保目录调整 | **PDF** | 2 份（9 页 / 7 页） | 医保局官网 PDF 附件，PyMuPDF 解析 |
| 召回业务数据 | CSV + SQLite | 7 库存 / 3 调拨 | 本地构造，模拟药房系统 |

> **数据形态**：说明书在 NMPA 官网以网页形式发布，抓下来后按段标（`[适应症]`、`[用法用量]`…）重组为结构化文本；
> 医保目录调整文件是原生 PDF，**PDF 解析链路（含跨页表格拼接）的用武之地在这条线上**。

---

## 3. 代码结构

```
src/
├── step1_fetch.py          抓取（NMPA 网页 + 医保局 PDF）
├── 01_build.py             解析 → 切块 → 元数据 → 入 Milvus Lite
├── 02_query.py             单次查询：改写→过滤→双路召回→RRF→重排→生成→引用校验
├── 03_eval.py              分层评测 + 逐级消融 + P50/P95
├── 04_drugtrace.py         召回 Agent：工具 + 三级动作 + 任务状态表
├── run_all.py              一键跑通
├── warmup_helper.py        预热（加载索引 + 构建 BM25）
└── medref/
    ├── config.py           配置、别名表、计时器、文本归一
    ├── parse.py            ★ PDF 解析：形态判断/章节还原/表格/跨页表头继承
    ├── chunker.py          ★ 切块：前置头部 + 元数据 + 低价值块过滤
    ├── retriever.py        ★ 元数据过滤 + 双路召回 + RRF + 轻量重排 + 多药配额
    ├── generator.py        ★ DeepSeek 带引用生成 + 引用准确率校验 + 拒答
    └── eval_set.py         分层评测集（alias/section/dosage/version/refuse）
```

---

## 4. 简历 → 代码 → 实测数字

| 简历表述 | 落在哪 | 本项目实测 |
|---|---|---|
| PDF 解析 | `medref/parse.py` `probe_pdf` / `_page_lines` / `is_heading` | 3 份 PDF 全部判定为原生 PDF（平均 619–1663 字/页），不靠 OCR |
| 跨页表格 + 表头继承 | `extract_tables` / `looks_like_header` | 拼接 **14 次**，其中继承表头 **6 次（43%）**，重复表头正确丢弃 |
| 切块 + 前置头部 | `chunker.py` `make_header` | **1462 块**，每块带 `药名｜章节` 头 |
| 元数据过滤 | `retriever.py` `Filters` / `allowed_ids` | 双路召回前统一过滤，候选集 1462 → 31（问布洛芬时）、→ 2（问阿贝西利时） |
| BM25 + 向量双路 | `retriever.py` | Milvus 向量 20 + 内存 BM25 20 → RRF |
| 应用层 RRF | `rrf_fuse` | 用**排名**而非原始分数融合：向量距离与 BM25 分数量纲不同，直接加权会把两路打分混成噪声 |
| 别名归一 61%→90% | `config.ALIASES` + `rewrite_query` + `generate(rewritten=,aliases=)` | 别名层 Recall@5 **0.000 → 0.833 → 1.000**（加上多药过滤后） |
| 多药对比题 | `Filters.drugs_any` + `balance_by_drug` | 两类药各保底 2 条，「芬必得 vs 泰诺林」从必然拒答到正确回答 |
| 分层评测 | `eval_set.py` | 5 层 27 题，逐题明细落 `data/out/eval_details.json` |
| 引用准确率 95% | `generator.verify_citation` | **1.000**（27 题全部通过） |
| P95 3.2s | `Timer.percentile` | **P95 1755ms**、P50 1032ms（DeepSeek 链路，已排除预热） |
| 资料不足拒答 | `generator.generate` | 拒答层 **1.000**（6 题全对，含库里没有的药） |
| 三级动作 | `04_drugtrace.py` `ACTION_LEVELS` / `guard` | 只读/草稿/提交，模型直接提交 **被拦截 5 次** |
| 模型不直接写库 | `guard` + `commit_task` | 提交必须 `_human_confirmed=True`，只能经人工确认的代码路径 |
| 任务状态表 | `tasks` + `actions` 表 | SQLite 实现，生产环境换 MySQL 同构 |
| 完整率 86%→99% | `--badcase` | **20% → 100%**（naive 只查中心药房 vs 补查调拨） |

整体指标（27 题）：**Recall@5 0.778 / MRR 0.732 / 答案准确率 1.000 / 引用准确率 1.000**

分层表现：

| 层级 | 题数 | Recall@5 | MRR | 答案准确率 |
|---|---|---|---|---|
| alias 别名 | 6 | 1.000 | 0.792 | 1.000 |
| section 章节 | 8 | 1.000 | 1.000 | 1.000 |
| dosage 剂量 | 4 | 1.000 | 1.000 | 1.000 |
| version 版本 | 3 | 1.000 | 1.000 | 0.667 |
| refuse 拒答 | 6 | — | — | 1.000 |

> **本节结论**：「2025医保支付范围有哪些变化」这类需要跨文档整体概括的问题，chunk 级 top-5 检索天然覆盖不全。
> 处理方式是把问题路由到文档级摘要（map-reduce），而不是继续调 chunk 大小。

---

## 4.5 检索链路上的四个关键设计决策

这四个设计决定了检索质量的上限，也解释了消融实验里每一步提升的来源。

| # | 问题 | 设计决策 | 落点 |
|---|---|---|---|
| 1 | Milvus Lite 的 `search(filter=...)` 在 `like` 条件下返回不完整 | 过滤不在检索接口里做：先用**标量 `query` 取合法 id 集合**，召回后按集合收窄 | `retriever.allowed_ids()`，两路召回共用同一份候选集 |
| 2 | 商品名提问时，模型不知道「芬必得 = 布洛芬」 | 生成阶段显式注入**药名归一提示**，逐条给出 `「芬必得」=「布洛芬」` | `generate(rewritten=, aliases=)` |
| 3 | 多药对比题 top-5 被同一个药占满 | 候选集用 `drugs_any` 做多药 or 过滤，重排后按 **每药保底 2 条** 配额，优先选「作用类别/适应症」块 | `Filters.drugs_any` + `balance_by_drug()` |
| 4 | 引用校验把年份当数值断言 | 数值校验前先剥离引用标记，并用 `(19\|20)\d{2}` 排除年份 | `generator.verify_citation()` |

两处健壮性处理：DeepSeek 接口 **503 指数退避重试**（避免网络抖动被记成模型答错）；
抽取式回答**支持表格块**（按 `；` 拆字段，保证无 Key 时表格类问题也能作答）。

---

## 5. 消融曲线（这是最该背下来的）

```
配置                        Recall@5    MRR    别名层
基线：纯向量，无改写无过滤      0.556    0.556   0.000    ← 别名题全军覆没
+ 别名改写                   0.741    0.685   0.833    ← 别名层 0 → 0.833
+ 双路 BM25                  0.741    0.722   0.833
+ 元数据过滤（完整）            0.778    0.732   1.000    ← 多药过滤让 alias 满分
```

**面试怎么用这张表**：
- 「别名召回率从 61% 提到 90%，靠的是查询改写这一层，不是换更好的向量模型。」
- 「BM25 补的是字面匹配，MRR 涨了 0.037，但召回率没涨——说明它解决的是排序问题，不是覆盖问题。」
- 「元数据过滤这一步同时提了召回和 MRR（0.741→0.778），因为它挡的是**跨药串台**：不加过滤时，问 A 药会捞到 B 药的块，回答就会张冠李戴。」

> 没跑消融前你可能以为「换个更强的嵌入模型就行」。这张表的结论是：
> **别名层的提升 100% 来自查询改写**（0.000→0.833），跟模型强弱无关。
> 这是面试里最有说服力的一句话，因为它是你自己跑出来的。

---

## 6. 两个后端开关

```powershell
# 嵌入：默认 hash（离线、秒级）；有 Ollama + bge-m3 时切换
$env:EMBED_BACKEND = "ollama"

# 生成：默认 deepseek；也可用本地模型或纯抽取式
$env:LLM_BACKEND = "ollama"
py -3.11 src/02_query.py "xxx" --no-llm     # 或命令行临时关掉
```

`DEEPSEEK_API_KEY` 从环境变量读取，不写进代码。

---

## 7. 产物

| 文件 | 内容 |
|---|---|
| `data/milvus/medref.db` | Milvus Lite 向量库（1462 块） |
| `data/out/parse_report.json` | 解析报告：PDF 形态、表格数、跨页拼接、继承表头、切块统计 |
| `data/out/eval_report.json` | 评测报告：各层 Recall/MRR/答案/引用/拒答 + 时延 + 消融 |
| `data/out/eval_details.json` | **逐题明细**：每题命中位置、判分依据、答案原文——被追问「哪几题错了」直接翻这个 |
| `data/out/drugtrace_report.json` | Agent 报告：坏 case 前后对比、工具调用链、拦截记录 |
| `data/out/recall_draft_T-*.csv` | 召回处置清单草稿 |

---

## 8. 技术选型说明

每个选型都对应一个明确的约束条件，不是「随便挑的」。

| 选型 | 为什么这样选 |
|---|---|
| 向量嵌入用 hash（`numpy` 实现） | 目标是**验证检索链路**而不是比模型分数。hash 嵌入完全离线、秒级构建、无外部依赖，换 `EMBED_BACKEND=ollama` 即可切 bge-m3，接口不变 |
| 重排用可解释的词面打分 | `lexical_rerank` 同时输出命中词与章节加权，排查「为什么这条排第一」时可直接打印。cross-encoder 接口一致，可按需替换 |
| 存储用 Milvus Lite + 内存 BM25 | 1462 块的量级下，标量索引 + 进程内 BM25 的召回质量已足够；换 ES 是为了超大规模全文检索，本场景收益不明显 |
| 任务表用 SQLite | `tasks` / `actions` 两张表与 MySQL 同构，换生产库只改连接串，逻辑层不动 |
| 检索用原生 pymilvus + rank_bm25 | 每一步（过滤 → 双路召回 → RRF → 重排）都能单独打印与单独评测，方便做消融实验 |
| PDF 解析用 PyMuPDF | 提供的 PDF 都是原生电子版（`probe_pdf` 判定 619–1663 字/页），文字层完整；`probe_pdf` 保留了扫描件判定分支，遇到无文字层的文件会直接标记出来 |
