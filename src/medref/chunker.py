"""切块 + 嵌入。

切块策略（对应简历：“按章节切 + 句边界 + 前置头部 + 元数据 + 过滤短块”）：
  1) 以「章节」为单位
  2) 章节太长则在句边界处断开（不硬切，避免把剂量和药名切散）
  3) 每块前置头部：药名｜章节  ← 这是“表格拼错也不串药”的第一层保护
  4) 每块带元数据：drug / section / version / effective / region / source / page
  5) 过滤过短的块

嵌入：
  - 默认 hash：确定性哈希嵌入，纯 numpy，离线可跑，无需模型
  - 可切 ollama：用本地 bge-m3（效果更好，但需要模型）
"""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np

from .config import DIM, EMBED_BACKEND, OLLAMA_EMBED_MODEL, OLLAMA_HOST, DATA


# 无检索价值的章节：只有书目信息，不含医学事实，进库只会污染召回
SKIP_SECTIONS = {"药品名称", "规格", "包装", "贮藏", "有效期", "执行标准", "批准文号"}

# 空字段模式：「曾用名： 商品名： 英文名：」这类连着出现、后面什么都没有
_EMPTY_FIELDS = re.compile(r"(?:曾用名|商品名|英文名|汉语拼音|分子式|分子量)\s*[:：]")


def is_low_value(text: str, section: str) -> bool:
    """判断是否是无检索价值的块。宁可少切，也不让噪音进库。"""
    if section in SKIP_SECTIONS:
        return True
    # 连续 3 个以上字段标签后面都空着 → 无信息
    empty_hits = len(_EMPTY_FIELDS.findall(text))
    if empty_hits >= 3:
        return True
    # 去掉标签后有效字符太少
    residue = _EMPTY_FIELDS.sub("", text)
    residue = re.sub(r"[\s:：,，。、]", "", residue)
    return len(residue) < 10


# ---------------- 前置头部 ----------------
def make_header(drug: str, section: str) -> str:
    """每块都带上的上下文头。它来自文档结构，不来自正文，几乎不会错。"""
    parts = [p for p in (drug, section) if p and p != "正文"]
    return "｜".join(parts)


# ---------------- 句子切分 ----------------
_SENT_END = re.compile(r"(?<=[。；！？;])\s*")


def split_sentences(text: str) -> list[str]:
    if not text:
        return []
    parts = [s.strip() for s in _SENT_END.split(text) if s.strip()]
    return parts or [text.strip()]


def pack_by_sentence(sentences: list[str], max_len: int = 320) -> list[str]:
    """在句边界处装块；单句超长时退化为按长度截断。"""
    chunks, buf = [], ""
    for s in sentences:
        if not s:
            continue
        if len(buf) + len(s) <= max_len:
            buf += s
        else:
            if buf:
                chunks.append(buf)
            if len(s) > max_len * 2:
                for i in range(0, len(s), max_len):
                    chunks.append(s[i:i + max_len])
                buf = ""
            else:
                buf = s
    if buf:
        chunks.append(buf)
    return chunks


# ---------------- 切块主逻辑 ----------------
def chunk_paragraphs(paragraphs, drug: str, meta: dict, max_len: int = 320,
                     min_len: int = 15) -> list[dict]:
    """把解析出来的段落切成带元数据的块。

    paragraphs 支持两种输入：
      - parse.Paragraph 对象（PDF 路径）
      - dict(text=..., chapter=..., page_no=...)
    """
    out: list[dict] = []
    for p in paragraphs:
        if hasattr(p, "text"):
            text, chapter, page, kind = p.text, p.chapter, p.page_no, getattr(p, "kind", "text")
        else:
            text, chapter = p.get("text", ""), p.get("chapter", "正文")
            page, kind = p.get("page_no", 0), p.get("kind", "text")

        text = (text or "").strip()
        if len(text) < min_len:
            continue
        # 表格块不套用“低价值”过滤：表格本来就是字段罗列，但信息密度高
        if kind != "table" and is_low_value(text, chapter):
            continue

        head = make_header(drug, chapter)
        if kind == "table":
            # 表格按行切：每行独立成块，携带同一个头部。
            # 这样「阿贝西利片 支付范围」能被精准命中，而不是整张表一起召回。
            raw_lines = [ln for ln in text.split("\n") if ln.strip()]
            title = raw_lines[0] if raw_lines else ""
            pieces = []
            for ln in raw_lines[1:]:
                pieces.append(f"{title}\n{ln}" if title else ln)
            if not pieces:
                pieces = [text]
        else:
            pieces = pack_by_sentence(split_sentences(text), max_len)

        for idx, piece in enumerate(pieces):
            body = f"{head}\n{piece}" if head else piece
            if len(body) < min_len:
                continue
            cid = hashlib.sha1(f"{meta.get('source','')}|{chapter}|{idx}|{piece[:40]}".encode()).hexdigest()[:16]
            out.append({
                "id": cid,
                "text": body,
                "drug": drug,
                "section": chapter,
                "kind": kind,
                "page": page,
                **meta,
            })
    return out


# ---------------- 嵌入 ----------------
def _hash_embed_one(text: str, dim: int = DIM) -> np.ndarray:
    """确定性哈希嵌入（feature hashing）。

    为什么用它：无需模型、离线、可复现。它保留词面重合度信息，
    对“药名 + 章节 + 术语”这种关键词密集的语料够用；
    真正上线会换成 bge-m3，接口完全一致。
    """
    vec = np.zeros(dim, dtype=np.float32)
    text = re.sub(r"\s+", "", text or "")
    if not text:
        return vec
    # 2-gram + 1-gram，中文用 2-gram 更接近词
    grams = [text[i:i + 2] for i in range(max(1, len(text) - 1))]
    if len(text) == 1:
        grams = [text]
    for g in grams:
        h = int(hashlib.md5(g.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % dim
        sign = 1.0 if (h >> 31) & 1 else -1.0
        vec[idx] += sign
    n = np.linalg.norm(vec)
    return vec / n if n > 0 else vec


def _ollama_embed(texts: list[str]) -> list[list[float]]:
    import json
    import urllib.request
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/embed",
        data=json.dumps({"model": OLLAMA_EMBED_MODEL, "input": texts}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["embeddings"]


def embed_texts(texts: list[str], backend: str | None = None) -> np.ndarray:
    backend = (backend or EMBED_BACKEND).lower()
    if backend == "ollama":
        try:
            return np.array(_ollama_embed(texts), dtype=np.float32)
        except Exception as e:
            print(f"[warn] ollama 嵌入失败，退回 hash：{e}")
    return np.array([_hash_embed_one(t) for t in texts], dtype=np.float32)


def embed_one(text: str, backend: str | None = None) -> np.ndarray:
    return embed_texts([text], backend)[0]
