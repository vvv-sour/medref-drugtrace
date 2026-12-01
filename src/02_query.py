"""步骤 2：单次查询，打印完整检索链路 + 带引用回答 + 引用校验。

用法：
  py -3.11 src/02_query.py "芬必得能治什么"
  py -3.11 src/02_query.py "布洛芬一次喝多少" --no-llm
  py -3.11 src/02_query.py "2025年新增了哪些药品" --drug 医保新增药品
  py -3.11 src/02_query.py "阿托伐他汀的禁忌" --json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from medref.chunker import embed_one
from medref.config import EMBED_BACKEND, LLM_BACKEND, norm, rewrite_query
from medref.generator import generate, verify_citation
from medref.retriever import (Filters, RetrievalTrace, balance_by_drug, dense_search,
                              get_bm25, lexical_rerank, load_index, rrf_fuse)


def arg_value(flag: str, default=None):
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--"):
            return sys.argv[i + 1]
    return default


def detect_filters(query: str, docs_all: list[dict], explicit: dict) -> Filters:
    """从问题里识别过滤条件：药名、地区、生效日期。

    做法：从库里已有的药名中，找「出现在 query 里且最长」的那个。
    注意用通用名而不是全名——「布洛芬」要能覆盖「布洛芬滴剂/混悬液/凝胶」。
    真实项目这里接实体识别模型，本项目用词表匹配已经够用。
    """
    f = Filters(drug=explicit.get("drug"), region=explicit.get("region"),
                version=explicit.get("version"), section=explicit.get("section"))
    if f.drug:
        return f

    # 别名命中 ≥2 个通用名 → 「A 和 B 是不是一类药」这类对比题，两药都得留下
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from medref.config import ALIASES

    _, aliases = rewrite_query(norm(query))
    generics = []
    for a in aliases:
        g = ALIASES.get(a)
        if g and g not in generics:
            generics.append(g)
    if len(generics) >= 2:
        return Filters(drugs_any=tuple(generics))

    # 从所有药名里提炼通用名（去掉剂型后缀）
    suffixes = ("滴剂", "混悬液", "凝胶", "糖浆", "颗粒", "胶囊", "片", "注射液", "散",
                "口服液", "喷雾剂", "乳膏", "栓", "含片", "泡腾片", "缓释胶囊", "软膏")
    generic = set()
    for d in docs_all:
        name = d.get("drug") or ""
        for s in sorted(suffixes, key=len, reverse=True):
            if name.endswith(s) and len(name) > len(s):
                generic.add(name[: -len(s)])
                break
        else:
            generic.add(name)

    # 最长优先，避免「布洛芬」抢先命中「布洛芬伪麻」
    for name in sorted(generic, key=len, reverse=True):
        if name and len(name) >= 2 and name in query:
            f.drug = name
            return f

    if "医保" in query:
        f.drug = "医保新增药品" if "新增" in query else "医保目录调整"
        # 「阿贝西利的医保支付范围」这类具体药名问题：加上通用名模糊匹配，
        # 把候选集从 100 块（整份文件）压到个位数，否则答案会淹在别的药里。
        # 注意是「and」而不是覆盖——文件级过滤（药物=医保目录调整）必须保留。
        target = _drug_in_question(query)
        if target:
            f.drug_contains = target
    return f


def _drug_in_question(query: str) -> str | None:
    """从问题里抽出具体药名（用于医保这类大文件里的二级过滤）。

    「阿贝西利的医保支付范围」→「阿贝西利」
    技巧：切掉问题里的通用提问词，剩下最长的中文片段当药名候选。
    必须是「中文 + 的 + 医保/支付…」这种结构才认，
    否则「2025年医保新增了哪些药品」会被误抽成「2025年」，候选集直接归零。
    """
    import re as _re
    # 只认「XX的 + 医保/支付/目录/报销」结构里的 XX
    m = _re.match(r"^([\u4e00-\u9fa5]{3,12})的(?:医保|支付|目录|报销)", norm(query))
    if not m:
        return None
    tail = m.group(1)
    for s in ("片", "胶囊", "注射液", "颗粒", "散", "口服液", "滴剂", "软膏"):
        if tail.endswith(s) and len(tail) > len(s) + 1:
            tail = tail[: -len(s)]
            break
    return tail if len(tail) >= 3 else None


def warmup():
    """预热：加载索引 + 构建 BM25。

    真实服务里这些是常驻内存的，冷启动不应计入检索延迟。
    把预热单独抽出来，测 P95 时才准确。
    """
    t0 = time.perf_counter()
    client, rows = load_index()
    if client is None or not rows:
        raise SystemExit("索引不存在，请先运行：py -3.11 src/01_build.py")
    get_bm25(rows)
    return client, rows, (time.perf_counter() - t0) * 1000


def run(query: str, use_llm: bool = True, top_k: int = 5, verbose: bool = True,
        filters: Filters | None = None, warmed=None) -> dict:
    t_start = time.perf_counter()
    if warmed:
        client, rows, _ = warmed
    else:
        client, rows = load_index()
        if client is None or not rows:
            raise SystemExit("索引不存在，请先运行：py -3.11 src/01_build.py")

    timings = {}

    # 1) 查询改写
    t = time.perf_counter()
    rewritten, aliases = rewrite_query(norm(query))
    timings["rewrite"] = (time.perf_counter() - t) * 1000

    # 2) 元数据过滤（双路召回之前，且两路共用）
    #    注意传原始 query 而不是改写后的：改写会把商品名换成通用名，
    #    而「别名命中几个药」这个信息只存在于原始问题里。
    t = time.perf_counter()
    flt = filters or detect_filters(norm(query), rows, {})
    candidates = [r for r in rows if flt.match(r)]
    timings["filter"] = (time.perf_counter() - t) * 1000

    # 3) 双路召回：向量（Milvus，带同样的 expr 过滤）+ BM25（内存，同样条件）
    t = time.perf_counter()
    qv = embed_one(rewritten)
    dense = dense_search(client, qv, flt, k=20) if candidates else []
    timings["dense"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    bm25 = get_bm25(rows)
    sparse = bm25.search(rewritten, flt, k=20)
    timings["sparse"] = (time.perf_counter() - t) * 1000

    # 4) 应用层 RRF 融合
    t = time.perf_counter()
    fused = rrf_fuse([dense, sparse], k=60)
    timings["fuse"] = (time.perf_counter() - t) * 1000

    # 5) 重排取 top-k
    t = time.perf_counter()
    by_id = {r["id"]: r for r in rows}
    fused_docs = [by_id[i] for i, _ in fused if i in by_id]
    if flt.drugs_any:
        # 多药对比题：先在各药内部做保底配额，再截断。
        # 若先截断 [:20] 再配额，另一个药可能已经被切没了（实测布洛芬只剩 2 条）。
        fused_docs = balance_by_drug(fused_docs, flt.drugs_any,
                                     top_k=len(fused_docs), per_drug=20)
    fused_docs = fused_docs[:20]
    ranked = lexical_rerank(rewritten, fused_docs, top_k=top_k)
    top_docs = [d for d, _ in ranked]
    if flt.drugs_any:
        # 重排后仍可能被同药挤占，最后再按配额收一次
        all_ranked = [d for d, _ in lexical_rerank(rewritten, fused_docs,
                                                   top_k=len(fused_docs))]
        balanced = balance_by_drug(all_ranked, flt.drugs_any, top_k=top_k, per_drug=2)
        # 同步更新 ranked，否则打印/返回的还是没配额的旧顺序
        score_of = {id(d): s for d, s in ranked}
        top_docs = balanced
        ranked = [(d, score_of.get(id(d), 0.0)) for d in balanced]
    timings["rerank"] = (time.perf_counter() - t) * 1000

    # 6) 生成
    t = time.perf_counter()
    if use_llm:
        # 必须把 rewritten/aliases 传进去：否则模型看到资料里没有商品名就误拒答，
        # 这是别名层命中率上不去的最直接原因（评测脚本里传了，CLI 之前漏了）。
        gen = generate(query, top_docs, rewritten=rewritten, aliases=aliases)
    else:
        from medref.generator import _extractive_answer, build_context
        _, mapping = build_context(top_docs)
        gen = _extractive_answer(query, top_docs, mapping)
    timings["generate"] = (time.perf_counter() - t) * 1000

    # 7) 引用校验
    t = time.perf_counter()
    cite = verify_citation(gen)
    timings["verify"] = (time.perf_counter() - t) * 1000

    timings["total"] = (time.perf_counter() - t_start) * 1000

    trace = RetrievalTrace(
        query=query, rewritten=rewritten, aliases=aliases,
        filters=flt.describe(), candidate_count=len(candidates),
        dense=[(i, round(s, 3)) for i, s in dense],
        sparse=[(i, round(s, 3)) for i, s in sparse],
        fused=[(i, round(s, 4)) for i, s in fused],
        reranked=[(d["id"], s) for d, s in ranked],
    )
    if not warmed:
        client.close()

    result = {
        "query": query, "rewritten": rewritten, "aliases": aliases,
        "filter": flt.describe(), "candidates": len(candidates),
        "retrieval": {"dense": len(dense), "sparse": len(sparse), "fused": len(fused)},
        "top_k": [
            {"rank": i + 1, "score": s, "drug": d.get("drug"), "section": d.get("section"),
             "page": d.get("page"), "source": d.get("source"), "text": d["text"][:160]}
            for i, (d, s) in enumerate(ranked)
        ],
        "answer": gen["answer"], "cited_ids": gen["cited_ids"],
        "refused": gen["refused"], "citation_check": cite,
        "timings_ms": {k: round(v, 2) for k, v in timings.items()},
        "backends": {"embed": EMBED_BACKEND, "llm": LLM_BACKEND if use_llm else "extractive"},
    }

    if verbose:
        print_verbose(result, trace)
    return result


def print_verbose(r: dict, trace: RetrievalTrace):
    line = "─" * 68
    print(line)
    print(f"问题：{r['query']}")
    print(f"改写：{r['rewritten']}"
          + (f"   （别名命中：{', '.join(r['aliases'])}）" if r["aliases"] else ""))
    print(f"过滤：{r['filter']}   → 候选集 {r['candidates']} 块")
    print(line)
    print(f"① 向量召回 {r['retrieval']['dense']} 条   ② BM25 召回 {r['retrieval']['sparse']} 条"
          f"   ③ RRF 融合后 {r['retrieval']['fused']} 条")
    print(f"   （两路都是过滤后的子集，保证候选集一致）")
    print(line)
    print("Top-k（重排后）：")
    for t in r["top_k"]:
        print(f"  [{t['rank']}] {t['score']:.3f}  {t['drug']}｜{t['section']}")
        print(f"       {t['text'][:110]}")
    print(line)
    print("回答：")
    print("  " + r["answer"].replace("\n", "\n  "))
    print(line)
    c = r["citation_check"]
    print(f"引用校验：{'✅ 通过' if c['valid'] else '❌ 不通过'}  （{c.get('reason','')}）")
    if "cited" in c:
        print(f"  引用 {c['cited']} 处，其中 {c['supported']} 处能在原文中找到答案里的数值")
    tm = r["timings_ms"]
    print(f"耗时：改写 {tm['rewrite']}ms | 过滤 {tm['filter']}ms | 向量 {tm['dense']}ms | "
          f"BM25 {tm['sparse']}ms | 融合 {tm['fuse']}ms | 重排 {tm['rerank']}ms | "
          f"生成 {tm['generate']}ms | 校验 {tm['verify']}ms")
    print(f"      合计 {tm['total']}ms   后端：{r['backends']}")
    print(line)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    query = " ".join(a for a in args if a not in ("--drug", "--region", "--version", "--section"))
    if not query:
        query = "芬必得能治什么"

    explicit = {k.lstrip("-"): arg_value(k) for k in ("--drug", "--region", "--version", "--section")}
    explicit = {k: v for k, v in explicit.items() if v}
    filters = Filters(**explicit) if explicit else None

    warmed = warmup()
    if "--json" not in sys.argv:
        print(f"（预热 {warmed[2]:.0f}ms：加载索引 {len(warmed[1])} 块 + 构建 BM25，不计入检索延迟）\n")

    r = run(query, use_llm="--no-llm" not in sys.argv, verbose="--json" not in sys.argv,
            filters=filters, warmed=warmed)
    if "--json" in sys.argv:
        print(json.dumps(r, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
