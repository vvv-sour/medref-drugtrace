"""预热：加载索引 + 构建 BM25，并统计耗时。

单独抽成模块，保证「零模型依赖」也能跑：
  - 向量嵌入：默认 hash（numpy），可切 ollama bge-m3
  - BM25：rank_bm25 + jieba（纯 CPU）
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from medref.config import EMBED_BACKEND, LLM_BACKEND
from medref.retriever import get_bm25, load_index


def warm(verbose: bool = True):
    t0 = time.perf_counter()
    client, rows = load_index()
    if client is None or not rows:
        raise SystemExit("索引不存在，请先运行：py -3.11 src/01_build.py")
    get_bm25(rows)
    ms = (time.perf_counter() - t0) * 1000
    if verbose:
        print(f"[预热] 索引 {len(rows)} 块，BM25 构建完成，耗时 {ms:.0f}ms")
        print(f"[后端] 嵌入={EMBED_BACKEND}  生成={LLM_BACKEND}")
    return client, rows, ms
