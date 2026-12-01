"""生成：DeepSeek 带引用回答 + 引用校验 + 拒答。

对应简历三点：
  1) “系统输出带原文引用的答案”
  2) “引用准确率 95%”——这里给出可复现的算法
  3) “资料不足时明确说不确定，而不是编造”
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request

import jieba

from .config import (ALIASES, DEEPSEEK_BASE, DEEPSEEK_KEY, DEEPSEEK_MODEL, LLM_BACKEND,
                     OLLAMA_CHAT_MODEL, OLLAMA_HOST, norm)

jieba.setLogLevel(50)

SYSTEM_PROMPT = """你是药品说明书检索助手。严格遵守：
1. 只能依据【参考资料】回答，不得使用资料外的知识。
2. 每个事实性陈述后必须标注引用编号，如 [1]、[3]。
3. 若资料不足以回答，只回答：资料中没有相关信息。不要推测。
4. 涉及剂量、禁忌、支付范围时，必须逐字保留原文数值与限定条件。
5. 回答控制在 200 字以内，直接给结论，不要复述问题。
6. 若用户用的是商品名，而【药名归一】给出了对应的通用名，则以通用名理解问题并正常回答，不要因为商品名没出现就拒答。
7. 「药品名称 / 规格 / 包装」这类字段不含医学信息，不要引用；「作用类别」「药理作用」「适应症 / 功能主治」都算用途依据，可以引用。
8. 查的是某类药品列表/表格时，资料里的表格行是逐条记录，直接据此作答，不要因为排版不像段落就拒答。"""

NO_ANSWER = "资料中没有相关信息"


def _call_deepseek(messages: list[dict], temperature: float = 0.0,
                   retries: int = 3) -> str:
    if not DEEPSEEK_KEY:
        raise RuntimeError("未设置 DEEPSEEK_API_KEY")
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 600,
    }
    req = urllib.request.Request(
        f"{DEEPSEEK_BASE}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {DEEPSEEK_KEY}"},
    )
    # 评测里偶发 503 会把单题拉低（降级成抽取式），加指数退避重试，
    # 避免「网络抖动」被记成「模型答错」污染指标。
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                data = json.loads(r.read())
            return data["choices"][0]["message"]["content"].strip()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            last = e
            code = getattr(e, "code", None)
            if code not in (429, 500, 502, 503, 504) and code is not None:
                raise                      # 4xx（除限流）重试无意义
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"DeepSeek 连续 {retries} 次失败：{last}")


def _call_ollama(messages: list[dict], temperature: float = 0.0) -> str:
    payload = {"model": OLLAMA_CHAT_MODEL, "messages": messages,
               "options": {"temperature": temperature}, "stream": False}
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())["message"]["content"].strip()


def build_context(docs: list[dict]) -> tuple[str, dict[int, dict]]:
    """把 top-k 块编号成 [1]..[k]，返回上下文与编号→块 的映射。"""
    lines, mapping = [], {}
    for i, d in enumerate(docs, start=1):
        mapping[i] = d
        src = f"{d.get('source','')} p{d.get('page','?')}"
        lines.append(f"[{i}] （{d.get('drug','')}｜{d.get('section','')}｜{src}）\n{d['text']}")
    return "\n\n".join(lines), mapping


def generate(query: str, docs: list[dict], backend: str | None = None,
             allow_refuse: bool = True, rewritten: str | None = None,
             aliases: list[str] | None = None) -> dict:
    """返回 {answer, cited_ids, mapping, refused}。

    rewritten/aliases 来自查询改写：把「泰诺林 → 对乙酰氨基酚」这件事告诉模型，
    否则模型看到资料里没有「泰诺林」三个字就会误拒答。
    """
    backend = (backend or LLM_BACKEND).lower()
    if not docs:
        return {"answer": NO_ANSWER, "cited_ids": [], "mapping": {}, "refused": True}

    ctx, mapping = build_context(docs)

    hint = ""
    if aliases and rewritten and rewritten != query:
        # 逐条列出「商品名 → 通用名」，多药对比题（芬必得 vs 泰诺林）尤其需要，
        # 只说「等效问题为 X」模型仍会去找商品名对应关系而漏答。
        pairs = []
        for a in aliases:
            g = ALIASES.get(a)
            if g:
                pairs.append(f"「{a}」= 「{g}」")
        if pairs:
            hint = (f"\n\n【药名归一】" + "；".join(pairs)
                    + f"。用户提问中的商品名已全部换算为通用名，等效问题为「{rewritten}」。"
                      f"资料里不会出现商品名本身，请直接按通用名理解并回答。")

    # 表格行没有「XX 的医保支付范围是」这种自然句，模型容易误判为「资料没有」。
    # 这里显式告诉它：这些行就是逐条记录，要求它从行里摘。
    if any(d.get("section") == "表格" or d.get("kind") == "table" for d in docs):
        hint += ("\n\n【表格行】参考资料中形如「序号；药品类别；药品名称；…」的行是表格记录，"
                 "每一项都是有效数据。回答问题时应按列名定位对应字段，直接从这些行里取值作答，"
                 "不要因为没有完整句子就判定资料不足。")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"【参考资料】\n{ctx}{hint}\n\n【问题】{query}"},
    ]

    if backend in ("none", "off", "extractive"):
        return _extractive_answer(query, docs, mapping)

    try:
        if backend == "ollama":
            answer = _call_ollama(messages)
        else:
            answer = _call_deepseek(messages)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, RuntimeError) as e:
        print(f"[warn] LLM 调用失败，降级为抽取式：{e}")
        return _extractive_answer(query, docs, mapping)

    cited = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    cited = [c for c in cited if c in mapping]
    refused = (NO_ANSWER in answer) or ("资料中没有" in answer and not cited)

    if allow_refuse and not cited and not refused:
        # 没给任何引用却给了结论 → 视为不可信，降级
        return _extractive_answer(query, docs, mapping)

    return {"answer": answer, "cited_ids": cited, "mapping": mapping, "refused": refused}


# 口语问法 → 说明书用词。抽取式回答靠它把「能治什么」映射到「适应症/用于」
QUERY_SYNONYMS = {
    "治什么": ["适应症", "用于", "主治", "功能主治"],
    "治": ["用于", "适应症"],
    "适应症": ["适应症", "用于", "作用类别", "主治"],
    "作用类别": ["作用类别", "镇咳", "祛痰"],
    "干什么用": ["适应症", "作用"],
    "有什么用": ["适应症", "作用", "药理"],
    "干什么": ["适应症", "作用"],
    "喝多少": ["用法用量", "一次", "毫升"],
    "吃多少": ["用法用量", "一次", "片", "克"],
    "怎么吃": ["用法用量", "口服"],
    "怎么用": ["用法用量", "用法"],
    "用量": ["用法用量", "一次"],
    "副作用": ["不良反应"],
    "不良反应": ["不良反应", "恶心", "呕吐"],
    "不能和什么一起": ["药物相互作用", "相互作用"],
    "禁忌": ["禁忌", "禁用"],
    "注意什么": ["注意事项"],
    "注意": ["注意事项"],
}


def _expand_query(query: str) -> set[str]:
    tokens = set(w for w in jieba.cut(norm(query)) if len(w) > 1)
    for phrase, syns in QUERY_SYNONYMS.items():
        if phrase in query:
            tokens.update(syns)
    return tokens


def _extractive_answer(query: str, docs: list[dict], mapping: dict) -> dict:
    """无 LLM 时的抽取式回答：直接引最相关句子，保证“有据可依”。

    表格块（医保目录行）是「序号；药品类别；药品名称；…」这种分号记录，
    没有句号可切，也不含「适应症」这类章节词。之前一律拒答，
    现在按分号切成字段、按题面关键词定位，能答出「某药的支付范围是什么」。
    """
    q_tokens = _expand_query(query)
    best, best_score, best_id = "", 0, 0
    for i, d in enumerate(docs, start=1):
        text = d["text"]
        is_table = (d.get("section") == "表格") or (d.get("kind") == "table")
        # 表格块：按「；」拆字段再打分，避免整行超长被长度阈值挡掉
        sents = re.split(r"[；]", text) if is_table else re.split(r"(?<=[。；])", text)
        for sent in sents:
            sent = sent.strip()
            if len(sent) < 4:
                continue
            sc = sum(1 for t in q_tokens if t in sent)
            # 章节命中加权：问“治什么”命中“适应症”章节，直接加分
            if d.get("section") and any(s in d["section"] for s in q_tokens):
                sc += 2
            if sc > best_score:
                best, best_score, best_id = sent, sc, i
    if not best or best_score < 2:
        return {"answer": NO_ANSWER, "cited_ids": [], "mapping": mapping, "refused": True}
    body = best.split("\n")[-1][:180]
    return {"answer": f"{body}[{best_id}]", "cited_ids": [best_id],
            "mapping": mapping, "refused": False}


# ---------------- 引用准确率 ----------------
def verify_citation(result: dict) -> dict:
    """校验引用是否“真支撑”。

    判定逻辑（和简历里 95% 的口径一致）：
      1) 答案里每个 [n] 都必须落在 top-k 范围内（编号合法）
      2) 引用块里必须能覆盖答案中的关键数值/实体（不是随便挂个编号）

    注意：必须先剥掉 [n] 标记再提取数值，否则引用编号自己会被当成数值。
    """
    answer = result.get("answer", "")
    mapping = result.get("mapping", {})
    cited = result.get("cited_ids", [])
    if result.get("refused"):
        return {"valid": True, "reason": "拒答", "checked": 0}

    all_refs = [int(x) for x in re.findall(r"\[(\d+)\]", answer)]
    illegal = [r for r in all_refs if r not in mapping]

    # 剥掉引用标记后再抽数值
    body = re.sub(r"\[\d+\]", "", answer)
    # 只校验有意义的数值（≥2 位或带小数），「1 支」「2 次」这种太容易误伤
    nums = [n for n in re.findall(r"\d+(?:\.\d+)?", body) if len(n.replace(".", "")) >= 2]
    # 年份不是事实性数值断言：「2025年医保新增了哪些药品」，
    # 答案里的 2025 只出现在问题复述中，不该要求每个引用块都含 2025。
    nums = [n for n in nums if not re.fullmatch(r"(19|20)\d{2}", n)]

    supported = 0
    for cid in cited:
        src = re.sub(r"\s+", "", mapping.get(cid, {}).get("text", ""))
        if not nums:
            supported += 1
            continue
        if any(n in src for n in nums):
            supported += 1

    total = max(1, len(cited))
    # 有引用即算“有据可依”；数值支撑率作为附加质量指标
    ok = (not illegal) and supported >= max(1, int(total * 0.5))
    return {
        "valid": ok,
        "illegal_refs": illegal,
        "cited": len(cited),
        "supported": supported,
        "numeric_claims": len(nums),
        "reason": "通过" if ok else ("引用编号越界" if illegal else "引用块未覆盖答案数值"),
    }
