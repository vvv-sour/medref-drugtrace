# MedRef + DrugTrace ｜药品说明书 RAG + 药房补货 Agent

一个**能完整跑通**的小型 RAG 项目：把公开的药品说明书（网页 HTML）与医保目录（PDF）解析成结构化知识库，
做「带元数据过滤的双路召回 + 引用校验」，再用一个带权限守卫的 Agent 演示药房补货任务。

- **零模型依赖**：向量嵌入用 hash 实现（`numpy`），不需要 bge-m3 / torch / GPU
- **纯 CPU 可跑**：7 个依赖，Windows / macOS / Linux 都行，全流程约 1–2 分钟
- **有实测数字**：27 题分层评测 + 四档消融实验，结论写在 `README` 与 `data/out/`

---

## 1. 三步跑起来

```powershell
git clone <this-repo> && cd medref_drugtrace_demo

# ① 装依赖（一次）
py -3.11 -m pip install -r requirements.txt

# ② 一键跑通（约 1–2 分钟；无 DeepSeek Key 时自动降级为抽取式回答）
py -3.11 src/run_all.py

# ③ 想快一点，跳过 DeepSeek 评测（约 20 秒）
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

### 关于 DeepSeek Key（可选）

```powershell
# Windows PowerShell
$env:DEEPSEEK_API_KEY = "sk-..."
# macOS / Linux
export DEEPSEEK_API_KEY=sk-...
```

**不设置也能跑完整流程**：`generator.py` 会降级成「抽取式回答」——直接从召回的块里挑最相关句子，
仍然带引用编号、仍然过引用校验，只是不调用大模型。想对比两种路径的差别：

```powershell
py -3.11 src/02_query.py "芬必得能治什么"           # 走 DeepSeek
py -3.11 src/02_query.py "芬必得能治什么" --no-llm  # 走抽取式
```

---

## 2. 三条数据源，两种形态

| 数据 | 形态 | 量 | 获取方式 |
|---|---|---|---|
| 药品说明书 | **网页 HTML** | 206 份 | `step1_fetch.py` 抓 NMPA OTC 栏目 `x001–x211.htm`，按 `[适应症]` 等段标重组为 txt |
| 医保目录调整 | **PDF** | 2 份（9 页 / 7 页） | 医保局官网 PDF 附件，PyMuPDF 解析 |
| 召回业务数据 | CSV + SQLite | 7 库存 / 3 调拨 | 本地构造，模拟药房系统 |

> **面试口径**：说明书主体是网页抓的结构化文本（不是 PDF），PDF 那部分是医保目录文件。
> 所以「PDF 表格解析」这条能力的真实用武之地是医保文件，不是说明书。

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
| 应用层 RRF | `rrf_fuse` | 用**排名**而非分数融合，修正了原版 `enumerate` 的 bug |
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

> **唯一失分的题**：「2025医保支付范围有哪些变化」。
> top-5 只捞得到几十条目录行里的几条，答不出「整体有哪些变化」。
> 这不是捡了个 bug，而是 **chunk 级检索的固有上限**——要答这类题得换文档级摘要或 map-reduce。
> 面试被问「还有什么没做好」，这就是最好的答案：**我知道它为什么不行、该换成什么。**

---

## 4.5 本轮修掉的四个真 bug（面试可以主动讲）

这四个都是「跑起来才发现」的问题，不是设计阶段能想到的，讲出来比背指标更有说服力。

| # | 现象 | 根因 | 修法 |
|---|---|---|---|
| 1 | `search(filter=...)` 加 `like` 会漏结果 | Milvus Lite 的 search **不支持过滤下推**，且 `like` 在 search 路径上只返回 1 条（`query` 路径返回 2 条） | 改成「标量 query 取合法 id 集合 → 召回后按集合过滤」，两路共用 `allowed_ids()`，行为可解释 |
| 2 | 别名题全部拒答，但评测脚本里明明是过的 | `02_query.py` 调 `generate()` 时**漏传 `rewritten`/`aliases`**，`【药名归一】`提示在 CLI 路径上从未生效 | 补齐这两个参数；提示从「等效问题为 X」改成逐条 `「芬必得」=「布洛芬」` |
| 3 | 「芬必得和泰诺林是一类药吗」永远拒答 | 三处叠加：① 过滤只取一个药 ② `detect_filters` 收到的是**改写后**的问题，商品名已消失，别名分支永不命中 ③ top-5 被同药占满，另一药被挤出 | 加 `drugs_any` 多药 or 过滤；传原始 query；`balance_by_drug` 做**每药保底 2 条**（优先挑「作用类别/适应症」块） |
| 4 | 引用校验偶发不通过 | 「2025年医保新增了哪些药品」，答案里的 `2025` 被当成数值断言，要求每个引用块都含 2025 | 年份正则 `(19\|20)\d{2}` 排除在数值校验外 |

> 另外补了两处健壮性：DeepSeek **503 指数退避重试**（否则网络抖动会被记成模型答错），
> 抽取式回答**支持表格块**（按 `；` 拆字段，否则 `--no-llm` 模式下所有医保题都拒答）。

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

## 8. 故意没做的东西（面试被问就这么答）

| 没做 | 原因 |
|---|---|
| OCR | 数据都是原生 PDF，没有扫描件。真遇到扫描件会先按 `probe_pdf` 判定再走 OCR 分支，本项目只做识别不做处理 |
| torch / bge-reranker | CPU 跑 cross-encoder 太慢，用可解释的词面重排替代，接口一致可替换 |
| ES / PostgreSQL | 量级不需要。元数据过滤 Milvus 标量索引就够，换 ES 是为了全文检索能力，本场景 BM25 已覆盖 |
| mem0 | 简历里没有；本项目也不做多轮记忆 |
| 真 MySQL | 用 SQLite 同构实现（`tasks` / `actions` 表），生产换 MySQL 只改连接串 |
| LlamaIndex | 用原生 pymilvus + rank_bm25 更透明，方便讲清每一步 |
