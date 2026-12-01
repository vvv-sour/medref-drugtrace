"""步骤 1：构建知识库（解析 → 切块 → 元数据 → 入 Milvus Lite）。

用法：
  py -3.11 src/01_build.py              # 全量构建
  py -3.11 src/01_build.py --report     # 只输出解析报告，不建库

输出：
  data/milvus/medref.db        向量库
  data/out/parse_report.json   解析报告（PDF 形态 / 表格 / 跨页 / 切块统计）
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from medref.chunker import chunk_paragraphs
from medref.config import DATA, dump_json, norm
from medref.parse import parse_pdf, probe_pdf
from medref.retriever import build_index, load_index

# ---------------- 网页抓下来的说明书 txt ----------------
def load_web_instructions() -> tuple[list[dict], dict]:
    """说明书 txt 格式：首行「药品：xxx」，其后每行「[章节] 正文」。"""
    chunks: list[dict] = []
    stats = {"files": 0, "empty": 0, "sections": Counter()}

    for f in sorted((DATA / "instructions").glob("*.txt")):
        lines = f.read_text(encoding="utf-8").splitlines()
        if not lines:
            stats["empty"] += 1
            continue
        drug = lines[0].replace("药品：", "", 1).strip()
        if not drug:
            stats["empty"] += 1
            continue

        paragraphs = []
        for ln in lines[1:]:
            m = re.match(r"\[(.+?)\]\s*(.*)", ln)
            if not m:
                continue
            sec, txt = m.group(1).strip(), m.group(2).strip()
            if not txt:
                continue
            stats["sections"][sec] += 1
            paragraphs.append({"text": txt, "chapter": sec, "page_no": 1, "kind": "text"})

        meta = {
            "source": f.name,
            "origin": "web",          # 来源形态：网页
            "version": "说明书",
            "effective": "9999-12-31",
            "region": "全国",
        }
        chunks.extend(chunk_paragraphs(paragraphs, drug, meta))
        stats["files"] += 1

    return chunks, stats


# ---------------- 医保 PDF ----------------
PDF_SOURCES = [
    ("yibao_2025_changes.pdf", "医保目录调整"),
    ("yibao_2025_new.pdf", "医保新增药品"),
]
# full 目录 202 页、全是药品清单，切块后噪音大；默认只用两份小的做演示
PDF_OPTIONAL = [("yibao_2025_full.pdf", "医保目录全量")]


def load_pdf_chunks(include_full: bool = False) -> tuple[list[dict], list[dict], dict]:
    chunks: list[dict] = []
    reports: list[dict] = []
    agg = {"tables": 0, "cross_page_tables": 0, "cross_page_merges": 0,
           "header_inherited": 0, "header_repeated": 0, "chunks": 0}

    sources = PDF_SOURCES + (PDF_OPTIONAL if include_full else [])
    for fn, label in sources:
        p = DATA / fn
        if not p.exists():
            print(f"[skip] 缺少 {fn}")
            continue

        res = parse_pdf(p, label)
        stat = res["tables_stat"]
        for k in ("tables", "cross_page_tables", "cross_page_merges",
                  "header_inherited", "header_repeated"):
            agg[k] += stat.get(k, 0)

        meta = {
            "source": fn,
            "origin": "pdf",          # 来源形态：PDF
            "version": "2025",
            "effective": "2026-01-01",
            "region": "全国",
        }
        cs = chunk_paragraphs(res["paragraphs"], label, meta, max_len=400)
        agg["chunks"] += len(cs)
        chunks.extend(cs)
        reports.append({"file": fn, "label": label, "probe": res["meta"],
                        "tables_stat": stat, "chunks": len(cs),
                        "paragraphs": len(res["paragraphs"])})

    return chunks, reports, agg


def main():
    only_report = "--report" in sys.argv
    include_full = "--include-full" in sys.argv

    print("=" * 68)
    print("构建知识库")
    print("=" * 68)

    web_chunks, web_stats = load_web_instructions()
    pdf_chunks, pdf_reports, pdf_agg = load_pdf_chunks(include_full)
    chunks = web_chunks + pdf_chunks

    # 去重（同一 id 只留一份）
    seen, uniq = set(), []
    for c in chunks:
        if c["id"] in seen:
            continue
        seen.add(c["id"])
        uniq.append(c)
    chunks = uniq

    print(f"\n[说明书-网页] 文件 {web_stats['files']} 份（空/异常 {web_stats['empty']}）"
          f" → {len(web_chunks)} 块")
    print(f"           章节分布 Top8: "
          f"{[(k, v) for k, v in web_stats['sections'].most_common(8)]}")
    print(f"\n[医保-PDF] {len(pdf_reports)} 份 → {len(pdf_chunks)} 块")
    for r in pdf_reports:
        s = r["tables_stat"]
        print(f"  {r['file']}: {r['probe']['pages']}页 {r['probe']['kind']} "
              f"表格{s['tables']} 跨页表{s['cross_page_tables']} 拼接{s['cross_page_merges']}次 "
              f"继承表头{s['header_inherited']}次 重复表头{s['header_repeated']}个 → {r['chunks']}块")

    total_cp = pdf_agg["cross_page_merges"]
    total_inh = pdf_agg["header_inherited"]
    print(f"\n  ▸ 跨页表格处理汇总：拼接 {total_cp} 次，其中继承表头 {total_inh} 次"
          f"（占比 {total_inh / total_cp * 100:.0f}%）" if total_cp else "")

    by_drug = Counter(c["drug"] for c in chunks)
    by_kind = Counter(c["kind"] for c in chunks)
    by_origin = Counter(c["origin"] for c in chunks)
    print(f"\n[切块汇总] 总块数 {len(chunks)} | 来源 {dict(by_origin)} | 类型 {dict(by_kind)}")
    print(f"           覆盖药品/文档 {len(by_drug)} 个，平均 {len(chunks)/max(1,len(by_drug)):.1f} 块/个")

    report = {
        "web": {"files": web_stats["files"], "chunks": len(web_chunks),
                "sections": dict(web_stats["sections"].most_common())},
        "pdf": pdf_reports,
        "pdf_agg": pdf_agg,
        "total_chunks": len(chunks),
        "by_origin": dict(by_origin),
        "by_kind": dict(by_kind),
        "by_drug_top": by_drug.most_common(20),
    }
    dump_json(report, DATA / "out" / "parse_report.json")
    print(f"\n解析报告已写入 data/out/parse_report.json")

    if only_report:
        print("[--report] 跳过建库")
        return

    build_index(chunks)
    _, rows = load_index()
    print(f"[校验] 库中可读回 {len(rows)} 块")
    print("\n完成。下一步：py -3.11 src/02_query.py \"芬必得能治什么\"")


if __name__ == "__main__":
    main()
