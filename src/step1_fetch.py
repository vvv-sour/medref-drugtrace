"""第 1 步：抓取公开数据。只依赖 requests，不需要 bs4。

用法：
  py -3.11 src/step1_fetch.py            # 重新抓取说明书 + 医保 PDF
  py -3.11 src/step1_fetch.py --pdf-only # 只补医保 PDF

仓库里已带了抓好的产物（data/instructions/*.txt、data/*.pdf），
正常跑 run_all.py 不需要执行本脚本；只有在想验证「数据从哪来」时才需要。
"""
import re
import sys
from pathlib import Path

import requests

# 允许直接 `py src/step1_fetch.py` 运行（脚本模式下 src 不在 sys.path）
sys.path.insert(0, str(Path(__file__).resolve().parent))
from medref.config import DATA, clean_html as clean_text  # noqa: E402

BASE = "https://www.nmpa.gov.cn/wwwroot/otc2h/x{:03d}.htm"
SECTIONS = ["药品名称", "成份", "性状", "作用类别", "药理作用", "适应症",
            "用法用量", "禁忌症", "注意事项", "药物相互作用", "不良反应", "规格"]

PDFS = {
    "yibao_2025_full.pdf": "https://www.nhsa.gov.cn/module/download/downfile.jsp?classid=0&filename=a32f9f2f3fc046afaf08471f87456ce3.pdf",
    "yibao_2025_changes.pdf": "https://www.nhsa.gov.cn/module/download/downfile.jsp?classid=0&filename=5ac105c32b2145d9add107c52249da6b.pdf",
    "yibao_2025_new.pdf": "https://www.nhsa.gov.cn/module/download/downfile.jsp?classid=0&filename=d8119d9f86cf4bae92f8d1192581d089.pdf",
}


_SESSION = requests.Session()


def parse_page(url: str):
    r = _SESSION.get(url, timeout=20)
    r.encoding = r.apparent_encoding  # NMPA 是 GB2312
    t = clean_text(r.text)
    m = re.search(r"([\u4e00-\u9fa5][\u4e00-\u9fa5A-Za-z0-9（）()]{1,19})说明书\s+\[\s*药品名称", t)
    name = m.group(1) if m else url.rsplit("/", 1)[-1]
    hits = list(re.finditer(r"\[\s*(" + "|".join(SECTIONS) + r")\s*\]", t))
    parts = {}
    for i, h in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(t)
        parts[h.group(1)] = re.sub(r"^[、，,\s]+", "", t[h.end():end]).strip()
    m2 = re.search(r"通用名[:：]\s*(.+?)(?=\s+曾用名|\s+商品名|\s+英文名|\s+汉语拼音|$)",
                   parts.get("药品名称", ""))
    if m2:
        name = m2.group(1).strip()
    return name, parts


def main():
    pdf_only = "--pdf-only" in sys.argv
    if pdf_only:
        saved = []
    else:
        saved = []
        for i in range(1, 212):
            try:
                name, parts = parse_page(BASE.format(i))
                if len(parts.get("适应症", "")) < 8 and len(parts.get("用法用量", "")) < 8:
                    continue
                lines = [f"药品：{name}"]
                lines += [f"[{k}] {v}" for k, v in parts.items() if v]
                (DATA / "instructions" / f"{i:03d}_{name}.txt").write_text(
                    "\n".join(lines), encoding="utf-8")
                saved.append(name)
            except Exception as e:
                print(f"{i:03d} 跳过：{e}", flush=True)
            if i % 25 == 0:
                print(f"已处理 {i}/211 ...", flush=True)
        print(f"说明书已保存 {len(saved)} 份，示例：{saved[:5]}", flush=True)

    for fn, url in PDFS.items():
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        (DATA / fn).write_bytes(r.content)
        print(f"{fn}: {len(r.content) / 1024:.0f} KB")


if __name__ == "__main__":
    main()
