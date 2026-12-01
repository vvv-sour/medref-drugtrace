"""全局配置与基础工具。

设计原则：默认路径零模型、零外部服务即可跑通；需要更好效果时用环境变量切换。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
SRC = ROOT / "src"
for _sub in ["instructions", "milvus", "drugtrace", "pdf_cache", "out"]:
    (DATA / _sub).mkdir(parents=True, exist_ok=True)

# ---------- 可切换的后端 ----------
# EMBED_BACKEND: hash（默认，纯 numpy，离线）/ ollama（需要本地 bge-m3）
# LLM_BACKEND:   deepseek（默认，需 DEEPSEEK_API_KEY）/ ollama / none
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "hash").lower()
LLM_BACKEND = os.getenv("LLM_BACKEND", "deepseek").lower()
DIM = 1024

DEEPSEEK_BASE = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY", "")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b-instruct")


# ---------- 文本清洗 ----------
def clean_html(s: str) -> str:
    """去掉标签与脚本，规整空白。用于 step1 抓下来的网页。"""
    s = s or ""
    s = re.sub(r"<script.*?</script>|<style.*?</style>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    import html as _html
    return re.sub(r"\s+", " ", _html.unescape(s)).strip()


def norm(s: str) -> str:
    """送给 BM25 的统一归一：全角转半角、去多余空白。"""
    if not s:
        return ""
    out = []
    for ch in s:
        code = ord(ch)
        if code == 0x3000:
            out.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            out.append(chr(code - 0xFEE0))
        else:
            out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


# ---------- 药名别名表（对应简历里“别名召回率 61%→90%”） ----------
ALIASES = {
    "芬必得": "布洛芬",
    "布洛芬缓释胶囊": "布洛芬",
    "美林": "布洛芬",
    "泰诺林": "对乙酰氨基酚",
    "扑热息痛": "对乙酰氨基酚",
    "百服宁": "对乙酰氨基酚",
    "阿莫仙": "阿莫西林",
    "思密达": "蒙脱石散",
    "吗丁啉": "多潘立酮",
    "开瑞坦": "氯雷他定",
    "息斯敏": "阿司咪唑",
    "易蒙停": "洛哌丁胺",
}


def rewrite_query(q: str) -> tuple[str, list[str]]:
    """药名归一。返回（改写后查询, 命中的别名列表），别名列表用于评测归因。"""
    hit = []
    out = q
    for alias, canonical in ALIASES.items():
        if alias in out:
            hit.append(alias)
            out = out.replace(alias, canonical)
    return out, hit


# ---------- 计时 ----------
class Timer:
    """轻量计时器，用于算 P50 / P95。"""

    def __init__(self):
        self.records: list[float] = []

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.records.append((time.perf_counter() - self._t0) * 1000)  # ms
        return False

    def percentile(self, p: float) -> float:
        if not self.records:
            return 0.0
        arr = sorted(self.records)
        # 最近秩法，和监控系统口径一致
        idx = min(len(arr) - 1, max(0, int(round(p / 100 * len(arr) + 0.5)) - 1))
        return arr[idx]

    def summary(self) -> dict:
        if not self.records:
            return {"n": 0}
        return {
            "n": len(self.records),
            "mean_ms": round(sum(self.records) / len(self.records), 1),
            "p50_ms": round(self.percentile(50), 1),
            "p95_ms": round(self.percentile(95), 1),
            "max_ms": round(max(self.records), 1),
        }


# ---------- 小工具 ----------
def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))
