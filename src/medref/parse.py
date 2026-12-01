"""PDF 解析：文本层判断、章节还原、表格抽取、跨页表头继承与拼接。

对应简历里“PDF 解析 → 章节识别 → 表格处理 → 切块”这一整条上游链路。
这是 medical-rag 那类开源项目没有覆盖的部分，也是本项目的重心。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf

from .config import DATA


# ============================================================
# 1. 判断是原生 PDF 还是扫描件
# ============================================================
def probe_pdf(path) -> dict:
    """统计每页文本字符数，判断有没有文本层。

    扫描件没有文本层，必须走 OCR；本项目不做 OCR（简历里也没写），
    所以这里只负责“识别出来并明确跳过”，而不是假装能处理。
    """
    doc = pymupdf.open(path)
    per_page = []
    for page in doc:
        per_page.append(len(re.sub(r"\s+", "", page.get_text())))
    doc.close()
    avg = sum(per_page) / max(1, len(per_page))
    return {
        "file": str(path).split("/")[-1].split("\\")[-1],
        "pages": len(per_page),
        "avg_chars": round(avg, 1),
        "has_text_layer": avg >= 50,
        "kind": "原生PDF" if avg >= 50 else "疑似扫描件",
    }


# ============================================================
# 2. 章节标题识别（按字号 / 加粗恢复结构）
# ============================================================
_CHAPTER_RE = re.compile(
    r"^(第[一二三四五六七八九十百]+[章节条部分]"
    r"|[一二三四五六七八九十]+[、.]"
    r"|附[件录]"
    r"|\d{1,2}[、.]\s{0,2}[\u4e00-\u9fa5]{2,12}$)"   # 「1.概述」这类，且整行要短
)
_HEADING_KEYWORDS = (
    "药品名称", "成份", "成分", "性状", "作用类别", "药理作用", "适应症", "功能主治",
    "用法用量", "禁忌", "注意事项", "药物相互作用", "不良反应", "规格", "贮藏",
    "包装", "有效期", "执行标准", "批准文号", "生产企业",
)
# 列名词典：命中 2 个以上基本可判定为表头（比“长度<=10”可靠得多）
_HEADER_HINTS = {
    "序号", "药品类别", "药品名称", "剂型", "备注", "项目", "品种", "编号", "名称",
    "支付范围", "限定支付范围", "协议期", "类别", "单位", "数量", "规格", "生产企业",
    "批准文号", "适应症", "用法用量", "有效期",
}


def _is_header_hint(cell: str) -> bool:
    """单元格是否像列名：精确命中，或包含「支付范围/目录」这类列名特征词。"""
    if not cell:
        return False
    if cell in _HEADER_HINTS:
        return True
    return any(k in cell for k in ("支付范围", "目录", "协议期", "限定")) and len(cell) <= 20


@dataclass
class Line:
    text: str
    size: float
    bold: bool
    y: float


def _page_lines(page) -> list[Line]:
    """从 dict 模式拿每一行的字号和加粗信息，用于判断标题。"""
    d = page.get_text("dict")
    lines: list[Line] = []
    for block in d.get("blocks", []):
        if block.get("type") != 0:
            continue
        for ln in block.get("lines", []):
            spans = ln.get("spans", [])
            if not spans:
                continue
            txt = "".join(s.get("text", "") for s in spans).strip()
            if not txt:
                continue
            size = max(s.get("size", 0) for s in spans)
            bold = any(int(s.get("flags", 0)) & 16 for s in spans)
            lines.append(Line(txt, size, bold, ln.get("bbox", (0, 0, 0, 0))[1]))
    return lines


def _body_size(lines: list[Line]) -> float:
    """正文基准字号 = 字符数最多的那个字号。"""
    weight: dict[float, int] = {}
    for ln in lines:
        weight[round(ln.size, 1)] = weight.get(round(ln.size, 1), 0) + len(ln.text)
    return max(weight.items(), key=lambda x: x[1])[0] if weight else 10.0


def is_heading(ln: Line, body: float) -> bool:
    """标题判定：字号、加粗、章节正则、固定段名，四条信号组合。

    刻意收严：标题必须“短”，否则正文里的长句（带句号、带数字）会被误判。
    """
    text = ln.text.strip()
    if not text:
        return False
    # 正文长句一定不是标题（含句号/分号且较长）
    if len(text) > 30:
        return False
    if text.endswith(("。", "；", "，", "：")) and len(text) > 12:
        return False
    # 信号1：字号明显大于正文
    if ln.size >= body + 1.5 and len(text) <= 30:
        return True
    # 信号2：章节正则（第X章 / 一、 / 附件）
    if _CHAPTER_RE.match(text) and not re.search(r"[。；]", text):
        return True
    # 信号3：加粗且短
    if ln.bold and len(text) <= 20 and ln.size >= body:
        return True
    # 信号4：说明书固定段名（整行就是段名）
    if text in _HEADING_KEYWORDS or any(text == k or text == f"{k}：" or text == f"{k}:" for k in _HEADING_KEYWORDS):
        return True
    return False


# ============================================================
# 3. 表格抽取 + 跨页表头继承
# ============================================================
HEADER_HINTS = _HEADER_HINTS


def _clean_cell(c) -> str:
    if c is None:
        return ""
    return re.sub(r"\s+", "", str(c)).strip(" —-－")


def looks_like_header(row: list[str], prev_header: list[str] | None = None) -> bool:
    """判断一行是否为表头。四条规则组合，不追求 100% 准确。"""
    cells = [_clean_cell(c) for c in row]
    if not any(cells):
        return False
    # 规则1：与上一页表头逐列吻合 → 说明是重复打印的表头
    if prev_header and len(cells) == len(prev_header):
        hit = sum(1 for a, b in zip(cells, prev_header) if a and b and (a in b or b in a))
        if hit >= max(2, len(cells) * 0.6):
            return True
    # 规则2：含数字 → 数据行（表头几乎不含数字）
    if any(re.search(r"\d", c) for c in cells):
        return False
    # 规则3：命中列名词典（≥2 列）
    if sum(1 for c in cells if _is_header_hint(c)) >= 2:
        return True
    # 规则4：全是短文本且互不重复 → 像表头
    nonempty = [c for c in cells if c]
    if len(nonempty) >= 2 and all(len(c) <= 12 for c in nonempty) and len(set(nonempty)) == len(nonempty):
        return True
    return False


@dataclass
class TableBlock:
    page_no: int
    rows: list[list[str]]
    bbox: tuple


@dataclass
class TableResult:
    rows: list[list[str]] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    header: list[str] | None = None
    header_inherited: int = 0     # 继承表头的次数（跨页页数 - 1）
    header_detected: int = 0      # 检测到几个真正重复的表头行
    merged_blocks: int = 0        # 拼合了几次（跨页块数）


def extract_tables(doc) -> list[TableResult]:
    """抽取全文表格，并把跨页的同一个表拼起来。

    策略：
      1) 按页收集表格块
      2) 相邻页的表格列数相同 → 视为同一张表的延续（跨页）
      3) 延续块第 0 行如果不是表头，就把首块的表头继承下来
      4) 若延续块第 0 行也是表头（部分文档会重复打印表头），则丢掉重复的
    """
    blocks: list[TableBlock] = []
    for pno, page in enumerate(doc):
        try:
            tf = page.find_tables()
        except Exception:
            continue
        for t in tf.tables:
            try:
                rows = [[_clean_cell(c) for c in r] for r in t.extract()]
            except Exception:
                continue
            rows = [r for r in rows if any(r)]
            if len(rows) >= 2:
                blocks.append(TableBlock(pno + 1, rows, tuple(t.bbox)))

    results: list[TableResult] = []
    cur: TableResult | None = None
    cur_cols = 0
    last_page = -99

    for b in blocks:
        cols = max(len(r) for r in b.rows)
        contiguous = cur is not None and b.page_no - last_page <= 1 and abs(cols - cur_cols) <= 1

        if not contiguous:
            # 新表
            cur = TableResult(pages=[b.page_no], header=None, rows=[])
            results.append(cur)
            cur_cols = cols
            if looks_like_header(b.rows[0], None):
                cur.header = b.rows[0]
                cur.header_detected += 1
                cur.rows.extend(b.rows)
            else:
                cur.rows.extend(b.rows)
        else:
            # 跨页延续
            cur.merged_blocks += 1
            cur.pages.append(b.page_no)
            head = b.rows[0]
            if looks_like_header(head, cur.header):
                # 重复打印的表头，丢弃
                cur.header_detected += 1
                if cur.header is None:
                    cur.header = head
                    cur.rows.extend(b.rows)
                else:
                    cur.rows.extend(b.rows[1:])
            else:
                # 数据行 → 继承表头
                if cur.header:
                    cur.header_inherited += 1
                cur.rows.extend(b.rows)
        last_page = b.page_no

    return [r for r in results if len(r.rows) >= 2]


def table_header(t: TableResult) -> list[str] | None:
    """取这张表真正生效的表头（拼好的第一行就是表头）。"""
    if t.header:
        return t.header
    if t.rows and looks_like_header(t.rows[0], None):
        return t.rows[0]
    return None


def table_to_text(t: TableResult, header_ctx: str = "") -> str:
    """把表格转成便于检索的文本：每行按 列名=值 拼接，避免语义断裂。"""
    head = table_header(t)
    body = t.rows[1:] if head and t.rows and t.rows[0] == head else t.rows
    lines = []
    for r in body:
        if head and len(head) == len(r):
            pair = "；".join(f"{h}={v}" for h, v in zip(head, r) if v)
        else:
            pair = "；".join(c for c in r if c)
        if pair:
            lines.append(pair)
    span = f"p{t.pages[0]}" if len(t.pages) == 1 else f"p{t.pages[0]}-p{t.pages[-1]}"
    prefix = f"{header_ctx}（表格 {span}）" if header_ctx else ""
    return prefix + "\n" + "\n".join(lines)


# ============================================================
# 4. 整份 PDF → 结构化段落（带章节路径）
# ============================================================
@dataclass
class Paragraph:
    text: str
    chapter: str
    page_no: int
    kind: str = "text"     # text / table


def parse_pdf(path, doc_title: str = "") -> dict:
    """解析一份 PDF，输出 {meta, paragraphs, tables_stat}。"""
    probe = probe_pdf(path)
    doc = pymupdf.open(path)
    title = doc_title or path.stem

    paragraphs: list[Paragraph] = []
    chapter = "正文"

    for pno, page in enumerate(doc, start=1):
        lines = _page_lines(page)
        body = _body_size(lines)
        buf: list[str] = []
        for ln in lines:
            if is_heading(ln, body):
                if buf:
                    paragraphs.append(Paragraph("".join(buf), chapter, pno))
                    buf = []
                chapter = ln.text
            else:
                buf.append(ln.text)
        if buf:
            paragraphs.append(Paragraph("".join(buf), chapter, pno))

    tables = extract_tables(doc)
    for t in tables:
        paragraphs.append(Paragraph(table_to_text(t, title), "表格", t.pages[0], kind="table"))

    doc.close()

    stat = {
        "tables": len(tables),
        "cross_page_tables": sum(1 for t in tables if t.merged_blocks > 0),
        "cross_page_merges": sum(t.merged_blocks for t in tables),
        "header_inherited": sum(t.header_inherited for t in tables),
        "header_repeated": sum(t.header_detected for t in tables),
    }
    return {"meta": probe, "paragraphs": paragraphs, "tables_stat": stat}


def scan_pdf_dir(folder=None) -> list[dict]:
    """批量探测目录下的 PDF，返回形态报告。"""
    folder = folder or DATA
    out = []
    for p in sorted(folder.glob("*.pdf")):
        out.append(probe_pdf(p))
    return out
