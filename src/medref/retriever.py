"""检索引擎：元数据精确过滤 → 双路召回（向量 + BM25）→ RRF 融合 → 重排。

严格按简历描述实现：
  - 元数据过滤在双路召回之前完成，且两路用同一份候选集
  - 双路召回：Milvus 向量（dense）+ 应用层内存 BM25（sparse）
  - 应用层 RRF 融合（不是 Milvus 内部 hybrid_search）
  - 重排：可选的轻量词面重排（bge-reranker 的离线替身）
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import jieba
import numpy as np
from pymilvus import MilvusClient

from .chunker import embed_one, embed_texts
from .config import DIM, DATA, norm

COL = "medref_chunks"
DB_PATH = str(DATA / "milvus" / "medref.db")

# 关闭 jieba 的启动日志
jieba.setLogLevel(50)


@dataclass
class Filters:
    """元数据过滤条件。None 表示不过滤。

    drug 默认用「包含」匹配而不是「等于」：
      “布洛芬”要能命中“布洛芬滴剂/混悬液/凝胶”，
      因为一个通用名往往对应多个剂型，精确等于会把同族药品全挡在外面。
    """
    drug: str | None = None
    drugs_any: tuple[str, ...] = ()    # 多药联合：「芬必得和泰诺林是一类药吗」→ 两药都要进候选集
    drug_exact: bool = False
    drug_contains: str | None = None   # 二级过滤：在 drug 之外再按文本包含收窄
    version: str | None = None
    effective_before: str | None = None   # 只要生效日期 <= 该日期的版本
    region: str | None = None
    section: str | None = None

    def to_expr(self) -> str:
        conds = []
        if self.drugs_any:
            # 多个药名用 or 并联，否则对比类问题会被斩成只剩一个药
            ors = " or ".join(f'drug like "%{d}%"' for d in self.drugs_any)
            conds.append(f"({ors})")
        elif self.drug:
            if self.drug_exact:
                conds.append(f'drug == "{self.drug}"')
            else:
                conds.append(f'drug like "%{self.drug}%"')
        if self.drug_contains:
            # 医保目录这类大文件：一个文件里有上百种药，必须再按药名收窄
            conds.append(f'text like "%{self.drug_contains}%"')
        if self.version:
            conds.append(f'version == "{self.version}"')
        if self.region:
            conds.append(f'region == "{self.region}"')
        if self.section:
            conds.append(f'section like "%{self.section}%"')
        if self.effective_before:
            conds.append(f'effective <= "{self.effective_before}"')
        return " and ".join(conds)

    def match(self, c: dict) -> bool:
        """内存侧同一套过滤逻辑，保证两路候选集一致。"""
        if self.drugs_any:
            name = c.get("drug") or ""
            if not any(d in name for d in self.drugs_any):
                return False
        elif self.drug:
            name = c.get("drug") or ""
            if (name != self.drug) if self.drug_exact else (self.drug not in name):
                return False
        if self.drug_contains and self.drug_contains not in (c.get("text") or ""):
            return False
        if self.version and c.get("version") != self.version:
            return False
        if self.region and c.get("region") != self.region:
            return False
        if self.section and self.section not in (c.get("section") or ""):
            return False
        if self.effective_before:
            eff = c.get("effective") or "9999-12-31"
            if eff > self.effective_before:
                return False
        return True

    def describe(self) -> str:
        parts = []
        if self.drugs_any:
            parts.append(f"药名含任一（{' / '.join(self.drugs_any)}）")
        elif self.drug:
            parts.append(f"药名{'=' if self.drug_exact else '含'}{self.drug}")
        if self.drug_contains:
            parts.append(f"正文含「{self.drug_contains}」")
        if self.version:
            parts.append(f"版本={self.version}")
        if self.region:
            parts.append(f"地区={self.region}")
        if self.section:
            parts.append(f"章节含「{self.section}」")
        if self.effective_before:
            parts.append(f"生效<={self.effective_before}")
        return " & ".join(parts) or "无过滤"


# ---------------- 建库 ----------------
def build_index(chunks: list[dict], verbose: bool = True):
    """写入 Milvus Lite。返回 (client, 全部块)。"""
    client = MilvusClient(DB_PATH)
    if client.has_collection(COL):
        client.drop_collection(COL)
    client.create_collection(
        collection_name=COL,
        dimension=DIM,
        id_type="string",
        max_length=64,
        metric_type="IP",
        auto_id=False,
        enable_dynamic_field=True,
    )
    vecs = embed_texts([c["text"] for c in chunks])
    rows = []
    for i, c in enumerate(chunks):
        rows.append({
            "id": c["id"],
            "vector": vecs[i].tolist(),
            "text": c["text"][:4000],
            "drug": c.get("drug", ""),
            "section": c.get("section", ""),
            "kind": c.get("kind", "text"),
            "page": int(c.get("page") or 0),
            "source": c.get("source", ""),
            "version": c.get("version", ""),
            "effective": c.get("effective", "-"),
            "region": c.get("region", ""),
        })
    client.insert(collection_name=COL, data=rows)
    if verbose:
        print(f"[索引] Milvus Lite 写入 {len(rows)} 块 → {DB_PATH}")
    return client


def load_index():
    client = MilvusClient(DB_PATH)
    if not client.has_collection(COL):
        client.close()
        return None, []
    # Milvus Lite 重新打开连接时 collection 常处于 released 状态，必须显式 load
    try:
        client.load_collection(COL)
    except Exception as e:
        print(f"[warn] load_collection: {e}")
    rows = client.query(collection_name=COL, filter='id != ""',
                        output_fields=["id", "text", "drug", "section", "kind",
                                       "page", "source", "version", "effective", "region"],
                        limit=16384)
    return client, rows


# ---------------- 双路召回 ----------------
_ALLOWED_CACHE: dict[tuple, set[str]] = {}


def allowed_ids(client, filters: Filters) -> set[str] | None:
    """把过滤条件解析成一个 id 集合，两路召回共用。

    为什么不用 search(filter=...)：
      Milvus Lite 在「search + like 过滤」组合下会漏结果
      （实测 `text like "%阿贝西利%"` 走 query 返回 2 条，走 search 只返回 1 条）。
    改成「先用标量 query 查出合法 id 集合 → 召回时按集合过滤」，
    行为可解释、两路严格一致，也不依赖具体版本的过滤下推实现。
    """
    expr = filters.to_expr()
    if not expr:
        return None
    key = (id(client), expr)
    if key in _ALLOWED_CACHE:
        return _ALLOWED_CACHE[key]
    _ALLOWED_CACHE.clear()
    rows = client.query(collection_name=COL, filter=expr,
                        output_fields=["id"], limit=16384)
    ids = {r["id"] for r in rows}
    _ALLOWED_CACHE[key] = ids
    return ids


def dense_search(client, query_vec, filters: Filters, k: int = 20) -> list[tuple[str, float]]:
    """向量召回。filter 走 Milvus 标量查询得到候选 id 集合，再在召回结果里筛。"""
    allowed = allowed_ids(client, filters)
    if allowed is not None and not allowed:
        return []
    if allowed is not None:
        # Milvus Lite 的 search 不支持 filter 下推，直接全库取 top-N 再按集合筛。
        # N 必须够大：目标块可能在 top20 之外（实测阿贝西利在 top200 都不出现），
        # 取 min(全库, 1024) 足以覆盖 1462 块规模下的召回需求。
        k_search = max(k * 5, 1024)
    else:
        k_search = k
    kwargs = dict(
        collection_name=COL,
        data=[query_vec.tolist()],
        limit=k_search,
        output_fields=["id"],
    )
    res = client.search(**kwargs)
    out = []
    for hits in res:
        for h in hits:
            if allowed is not None and h["id"] not in allowed:
                continue
            out.append((h["id"], float(h["distance"])))
            if len(out) >= k:
                break
    return out


_BM25_CACHE: dict[int, "BM25Index"] = {}


def get_bm25(rows: list[dict]) -> "BM25Index":
    """进程内缓存 BM25 索引。

    BM25 是全量内存打分器，每次查询重建要几百毫秒；
    真实项目里它是常驻内存的服务实例，这里用缓存模拟同样效果。
    """
    key = id(rows)
    if key not in _BM25_CACHE:
        _BM25_CACHE.clear()          # 只保留最新一份，避免内存泄漏
        _BM25_CACHE[key] = BM25Index(rows)
    return _BM25_CACHE[key]


class BM25Index:
    """应用层内存 BM25（rank_bm25），不吃 Milvus 的稀疏向量。"""

    def __init__(self, rows: list[dict]):
        from rank_bm25 import BM25Okapi
        self.rows = rows
        self.tokens = [self._tok(r["text"]) for r in rows]
        self.bm25 = BM25Okapi(self.tokens) if self.tokens else None

    @staticmethod
    def _tok(text: str) -> list[str]:
        return [w for w in jieba.cut(norm(text or "")) if w.strip()]

    def search(self, query: str, filters: Filters, k: int = 20) -> list[tuple[str, float]]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(self._tok(query))
        cand = [(self.rows[i]["id"], float(scores[i]))
                for i in range(len(self.rows))
                if scores[i] > 0 and filters.match(self.rows[i])]
        cand.sort(key=lambda x: -x[1])
        return cand[:k]


def rrf_fuse(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    """应用层 RRF。注意：用「排名」而不是分数，避免两路分数量纲不同。

    原实现 bug：enumerate(lists) 拿到的是「第几路」而非「第几名」，
    这里修正为真正的 reciprocal rank fusion。
    """
    score: dict[str, float] = {}
    for lst in rankings:
        for rank, (doc_id, _) in enumerate(lst, start=1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda x: -x[1])


# ---------------- 轻量重排 ----------------
def lexical_rerank(query: str, docs: list[dict], top_k: int = 5) -> list[tuple[dict, float]]:
    """bge-reranker 的离线替代：query 词覆盖 + 位置加权 + 药名精确命中。

    真实项目这里是 cross-encoder（bge-reranker-base），
    这里用可解释的词面打分，CPU 上零延迟，且效果方向一致。
    """
    q_tokens = set(w for w in jieba.cut(norm(query)) if len(w) > 1)
    scored = []
    for d in docs:
        text = norm(d["text"])
        hit = sum(1 for t in q_tokens if t in text)
        cover = hit / max(1, len(q_tokens))
        pos = 1.0 if q_tokens and any(t in text[:40] for t in q_tokens) else 0.0
        drug_hit = 1.0 if d.get("drug") and d["drug"] in query else 0.0
        s = 0.6 * cover + 0.25 * pos + 0.15 * drug_hit
        scored.append((d, round(s, 4)))
    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]


def balance_by_drug(docs: list[dict], drugs: tuple[str, ...], top_k: int = 5,
                    per_drug: int = 2) -> list[dict]:
    """多药问题的「保底配额」：每个药至少留 per_drug 条，再按原顺序补满 top_k。

    对比类问题（「芬必得和泰诺林是一类药吗」）里，两类药的块会互相抢位，
    结果 top-5 全被同一个药占满，另一个药直接消失，模型只能拒答。
    这里先给每个药保底，剩余名额按原排序填，保证两类药都有 context。

    同一药内部优先选「作用类别 / 适应症」这类判断类别用的块，
    而不是「药物相互作用」这种排在前面的无关块——否则两个药都在，
    但一边只有无关信息，模型仍然答不出「是不是一类药」。
    """
    if not drugs:
        return docs[:top_k]
    judged = ("作用类别", "适应症", "功能主治", "药理作用")

    def rank_hint(d: dict) -> int:
        return 0 if any(s in (d.get("section") or "") for s in judged) else 1

    picked: list[int] = []
    seen: set[int] = set()
    for g in drugs:
        cand = [i for i, d in enumerate(docs)
                if i not in seen and g in (d.get("drug") or "")]
        cand.sort(key=lambda i: (rank_hint(docs[i]), i))
        for i in cand[:per_drug]:
            if len(picked) >= top_k:
                break
            picked.append(i)
            seen.add(i)
    for i in range(len(docs)):
        if len(picked) >= top_k:
            break
        if i not in seen:
            picked.append(i)
            seen.add(i)
    picked.sort()
    return [docs[i] for i in picked][:top_k]


@dataclass
class RetrievalTrace:
    """一次检索的完整链路记录，用于日志和面试讲解。"""
    query: str
    rewritten: str
    aliases: list[str] = field(default_factory=list)
    filters: str = ""
    candidate_count: int = 0
    dense: list = field(default_factory=list)
    sparse: list = field(default_factory=list)
    fused: list = field(default_factory=list)
    reranked: list = field(default_factory=list)

    def brief(self) -> str:
        return (f"「{self.query}」→「{self.rewritten}」 {self.filters} "
                f"候选{self.candidate_count} 向量{len(self.dense)} BM25{len(self.sparse)} "
                f"融合{len(self.fused)} 终选{len(self.reranked)}")
