"""步骤 3：分层评测 + 消融实验 + P95 时延。

用法：
  py -3.11 src/03_eval.py                # 全量评测（含 LLM 生成）
  py -3.11 src/03_eval.py --no-llm       # 不调 LLM，只评检索
  py -3.11 src/03_eval.py --ablation     # 只跑消融对比

输出：
  data/out/eval_report.json   全部指标
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from medref.chunker import embed_one
from medref.config import DATA, Timer, dump_json, norm, rewrite_query
from medref.eval_set import flatten
from medref.generator import build_context, generate, verify_citation, _extractive_answer
from medref.retriever import (Filters, balance_by_drug, dense_search, get_bm25,
                              lexical_rerank, load_index, rrf_fuse)

REPORT_PATH = DATA / "out" / "eval_report.json"


def _drug_in_question(query: str) -> str | None:
    """从问题里抽出具体药名，用于医保大文件内的二级过滤。

    只认「XX的 + 医保/支付/目录/报销」结构，避免把「2025年」当成药名。
    """
    import re as _re
    m = _re.match(r"^([\u4e00-\u9fa5]{3,12})的(?:医保|支付|目录|报销)", norm(query))
    if not m:
        return None
    tail = m.group(1)
    for s in ("片", "胶囊", "注射液", "颗粒", "散", "口服液", "滴剂", "软膏"):
        if tail.endswith(s) and len(tail) > len(s) + 1:
            tail = tail[: -len(s)]
            break
    return tail if len(tail) >= 3 else None


def retrieve(q: str, rows, client, bm25, mode: str = "full", k: int = 5):
    """mode 控制消融，每个变量严格隔离：

      baseline     纯向量、无改写、无过滤        ← 真正的下界基线
      dense_only   向量 + 别名改写               ← 只加改写
      hybrid       双路 RRF + 改写、无过滤       ← 再加 BM25
      full         双路 + 改写 + 元数据过滤      ← 完整链路
    """
    query = norm(q)
    aliases = []

    # 别名改写：baseline 不做
    if mode != "baseline":
        query, aliases = rewrite_query(query)

    # 元数据过滤：只有 full 做
    if mode == "full":
        # 传原始 q：改写后商品名已被替换，别名命中数就丢了，
        # 「A 和 B 是不是一类药」会被误判成单药问题。
        flt = detect_filters(q, rows)
    else:
        flt = Filters()

    qv = embed_one(query)
    dense = dense_search(client, qv, flt, k=20)
    rankings = [dense]

    if mode in ("hybrid", "full"):
        rankings.append(bm25.search(query, flt, k=20))

    fused = rrf_fuse(rankings, k=60)
    by_id = {r["id"]: r for r in rows}
    docs = [by_id[i] for i, _ in fused if i in by_id]
    if flt.drugs_any:
        # 多药对比题要保证两个药都在 context 里，否则 top-20 会被同药占满，
        # 模型只能看到一半资料并拒答。这里与 02_query.run() 保持同一策略。
        docs = balance_by_drug(docs, flt.drugs_any, top_k=len(docs), per_drug=20)
    docs = docs[:20]
    ranked = lexical_rerank(query, docs, top_k=len(docs))
    chosen = [d for d, _ in ranked]
    if flt.drugs_any:
        chosen = balance_by_drug(chosen, flt.drugs_any, top_k=k, per_drug=2)
    return chosen[:k], aliases, flt


def detect_filters(query: str, rows) -> Filters:
    # 先看别名命中了几个通用名：命中 ≥2 个说明是「A 和 B 是不是一类药」这类对比题，
    # 必须两药都留在候选集里，不能只取一个。
    from medref.config import rewrite_query as _rw
    _, aliases = _rw(norm(query))
    from medref.config import ALIASES
    generics = []
    for a in aliases:
        g = ALIASES.get(a)
        if g and g not in generics:
            generics.append(g)
    if len(generics) >= 2:
        return Filters(drugs_any=tuple(generics))

    suffixes = ("滴剂", "混悬液", "凝胶", "糖浆", "颗粒", "胶囊", "片", "注射液", "散",
                "口服液", "喷雾剂", "乳膏", "栓", "含片", "泡腾片", "缓释胶囊", "软膏",
                "分散片", "咀嚼片", "合剂", "溶液")
    generic = set()
    for d in rows:
        name = d.get("drug") or ""
        for s in sorted(suffixes, key=len, reverse=True):
            if name.endswith(s) and len(name) > len(s):
                generic.add(name[: -len(s)])
                break
        else:
            generic.add(name)
    for name in sorted(generic, key=len, reverse=True):
        if name and len(name) >= 2 and name in query:
            return Filters(drug=name)
    if "医保" in query:
        f = Filters(drug="医保新增药品" if "新增" in query else "医保目录调整")
        target = _drug_in_question(query)
        if target:
            f.drug_contains = target
        return f
    return Filters()


def judge(item: dict, docs: list[dict], answer_result: dict | None) -> dict:
    """单题判定：召回 / MRR / 答案关键词 / 引用 / 拒答。"""
    names = [d.get("drug", "") for d in docs]

    hit = False
    rank = 0
    if item.get("expect_drug"):
        for i, n in enumerate(names, start=1):
            if item["expect_drug"] in n:
                hit, rank = True, i
                break
    # 对比题：要求每个药都在 top-k 里出现过（不是只命中一个就算）
    if item.get("expect_drugs_all"):
        hit = all(any(g in n for n in names) for g in item["expect_drugs_all"])
        rank = (next((i for i, n in enumerate(names, start=1)
                      if item["expect_drugs_all"][0] in n), 0)) or rank

    kw_ok = None
    kw_rule = None          # 记录用了哪条判据，便于人工复核
    cite_ok = None
    refused = None
    if answer_result is not None:
        ans = answer_result["answer"]
        refused = answer_result["refused"]
        if item.get("should_refuse"):
            kw_ok, kw_rule = refused, "应拒答且拒答了"      # 该拒答的必须拒答
        elif item.get("expect_type") == "list":
            # 列表题：答案里出现过具体药名（带剂型后缀）即算答对
            import re as _re
            kw_ok = bool(_re.search(
                r"[\u4e00-\u9fa5]{2,12}(片|胶囊|注射液|颗粒|散|口服液|滴剂|软膏|乳膏|凝胶|栓)", ans))
            kw_rule = "出现具体药名"
        elif item.get("expect_kw"):
            kw_ok, kw_rule = any(k in ans for k in item["expect_kw"]), "命中关键词"
        else:
            # 没配关键词的题，之前只判「没拒答」就算对——这会高估。
            # 现在要求答案里至少出现该药名，或明确引用了召回块，才算答得相关。
            kw_ok = (not refused) and (
                (item.get("expect_drug") and item["expect_drug"] in ans)
                or bool(answer_result.get("cited_ids"))
            )
            kw_rule = "未拒答且答及目标药/有引用"
        cite_ok = verify_citation(answer_result)["valid"] if not refused else None

    return {
        "layer": item["layer"], "q": item["q"],
        "hit": hit, "rank": rank, "rr": (1.0 / rank) if rank else 0.0,
        "kw_ok": kw_ok, "kw_rule": kw_rule, "cite_ok": cite_ok, "refused": refused,
        "top1_drug": names[0] if names else "",
        "answer": (answer_result or {}).get("answer", "")[:200] if answer_result else "",
    }


def run_eval(mode: str = "full", use_llm: bool = True, warmed=None) -> dict:
    client, rows, warm_ms = warmed if warmed else (*load_index(), 0)
    bm25 = get_bm25(rows)
    items = flatten()

    timer = Timer()
    per_layer = defaultdict(lambda: {"n": 0, "hit": 0, "rr": 0.0, "kw": 0, "kw_n": 0,
                                     "cite": 0, "cite_n": 0, "refuse": 0, "refuse_n": 0})
    details = []

    for it in items:
        t0 = time.perf_counter()
        docs, aliases, flt = retrieve(it["q"], rows, client, bm25, mode=mode)
        elapsed = (time.perf_counter() - t0) * 1000

        ansr = None
        if use_llm or mode == "full":
            rq, _ = rewrite_query(norm(it["q"]))
            if use_llm:
                t1 = time.perf_counter()
                ansr = generate(it["q"], docs, rewritten=rq, aliases=aliases)
                elapsed += (time.perf_counter() - t1) * 1000
            else:
                _, mapping = build_context(docs)
                ansr = _extractive_answer(it["q"], docs, mapping)

        timer.records.append(elapsed)
        j = judge(it, docs, ansr if (use_llm or mode == "full") else None)
        j["ms"] = round(elapsed, 1)
        details.append(j)

        L = per_layer[it["layer"]]
        L["n"] += 1
        L["hit"] += int(j["hit"])
        L["rr"] += j["rr"]
        if j["kw_ok"] is not None:
            L["kw_n"] += 1
            L["kw"] += int(j["kw_ok"])
        if j["cite_ok"] is not None:
            L["cite_n"] += 1
            L["cite"] += int(j["cite_ok"])
        if it.get("should_refuse"):
            L["refuse_n"] += 1
            L["refuse"] += int(bool(j["refused"]))

    n = len(details)
    overall = {
        "mode": mode,
        "n": n,
        "recall_at_5": round(sum(d["hit"] for d in details) / n, 4),
        "mrr": round(sum(d["rr"] for d in details) / n, 4),
        "latency": timer.summary(),
        "warmup_ms": round(warm_ms, 1),
    }
    kw_n = sum(v["kw_n"] for v in per_layer.values())
    kw = sum(v["kw"] for v in per_layer.values())
    if kw_n:
        overall["answer_acc"] = round(kw / kw_n, 4)
    cite_n = sum(v["cite_n"] for v in per_layer.values())
    cite = sum(v["cite"] for v in per_layer.values())
    if cite_n:
        overall["citation_acc"] = round(cite / cite_n, 4)

    layers = {}
    for k, v in per_layer.items():
        layers[k] = {
            "n": v["n"],
            "recall_at_5": round(v["hit"] / v["n"], 4),
            "mrr": round(v["rr"] / v["n"], 4),
            **({"answer_acc": round(v["kw"] / v["kw_n"], 4)} if v["kw_n"] else {}),
            **({"citation_acc": round(v["cite"] / v["cite_n"], 4)} if v["cite_n"] else {}),
            **({"refuse_acc": round(v["refuse"] / v["refuse_n"], 4)} if v["refuse_n"] else {}),
        }
    return {"overall": overall, "layers": layers, "details": details}


def print_report(r: dict, title: str = ""):
    o = r["overall"]
    print(f"\n{'─'*68}")
    print(f"{title or o['mode']}")
    print(f"{'─'*68}")
    print(f"  题数 {o['n']}   Recall@5 {o['recall_at_5']:.3f}   MRR {o['mrr']:.3f}"
          + (f"   答案准确率 {o.get('answer_acc', 0):.3f}" if "answer_acc" in o else "")
          + (f"   引用准确率 {o.get('citation_acc', 0):.3f}" if "citation_acc" in o else ""))
    lat = o["latency"]
    print(f"  时延 P50 {lat['p50_ms']}ms   P95 {lat['p95_ms']}ms   均值 {lat['mean_ms']}ms"
          f"   （预热 {o['warmup_ms']}ms 已排除）")
    print(f"  {'层级':<10}{'题数':>5}{'Recall@5':>11}{'MRR':>9}{'答案':>8}{'引用':>8}{'拒答':>8}")
    for k, v in r["layers"].items():
        print(f"  {k:<10}{v['n']:>5}{v['recall_at_5']:>11.3f}{v['mrr']:>9.3f}"
              f"{v.get('answer_acc', 0):>8.3f}{v.get('citation_acc', 0):>8.3f}"
              f"{v.get('refuse_acc', 0):>8.3f}")


def main():
    use_llm = "--no-llm" not in sys.argv
    only_ablation = "--ablation" in sys.argv

    from warmup_helper import warm
    warmed = warm()

    results = {}
    if not only_ablation:
        print("运行完整评测…")
        full = run_eval("full", use_llm=use_llm, warmed=warmed)
        print_report(full, "完整链路")
        results["full"] = {k: full[k] for k in ("overall", "layers")}
        # 逐题明细落盘：面试被追问「哪几题错了」时能直接翻
        results["full"]["details"] = full["details"]
        dump_json(full["details"], DATA / "out" / "eval_details.json")

    if only_ablation or "--with-ablation" in sys.argv:
        print("\n运行消融实验（不调 LLM）…")
        MODES = [("baseline", "基线：纯向量召回，无改写无过滤"),
                 ("dense_only", "+别名改写"),
                 ("hybrid", "+双路 BM25（仍无过滤）"),
                 ("full", "+元数据过滤（完整链路）")]
        for mode, name in MODES:
            r = run_eval(mode, use_llm=False, warmed=warmed)
            print_report(r, name)
            results[mode] = {k: r[k] for k in ("overall", "layers")}

        print(f"\n{'═'*70}")
        print("消融对比汇总（逐级叠加，看每一步带来多少提升）")
        print(f"{'═'*70}")
        print(f"  {'配置':<30}{'Recall@5':>10}{'MRR':>8}{'别名层':>9}{'P95(ms)':>10}")
        for mode, name in MODES:
            o = results[mode]["overall"]
            alias_rec = results[mode]["layers"].get("alias", {}).get("recall_at_5", 0)
            print(f"  {name:<30}{o['recall_at_5']:>10.3f}{o['mrr']:>8.3f}"
                  f"{alias_rec:>9.3f}{o['latency']['p95_ms']:>10.1f}")

    # 已有报告时做合并而不是覆盖：run_all 会先跑消融、再跑完整评测，
    # 直接覆盖会把消融那段的数字弄丢，只能看到 full 一项。
    existing = {}
    if REPORT_PATH.exists():
        try:
            existing = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing.update(results)
    dump_json(existing, REPORT_PATH)
    print(f"\n评测报告已写入 {REPORT_PATH}")


if __name__ == "__main__":
    main()
