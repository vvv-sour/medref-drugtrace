"""分层评测集。

对应简历“600 题分层评测”，这里做成 4 层、可复现的最小版本：
  alias   别名层：问品牌名，考查询改写
  section 章节层：问具体字段，考切块与召回精度
  dosage  剂量层：含数值，考数值保真
  version 版本层：医保 PDF，考版本元数据与来源区分
  refuse  拒答层：库里没有的，考不编造
"""

EVAL_SETS = {
    "alias": [
        {"q": "芬必得能治什么", "expect_drug": "布洛芬", "expect_kw": ["发热"]},
        {"q": "美林是退烧药吗", "expect_drug": "布洛芬", "expect_kw": ["发热"]},
        {"q": "泰诺林有什么用", "expect_drug": "对乙酰氨基酚", "expect_kw": []},
        {"q": "扑热息痛治什么", "expect_drug": "对乙酰氨基酚", "expect_kw": []},
        {"q": "思密达是治什么的", "expect_drug": "蒙脱石散", "expect_kw": []},
        # 对比题：两类药都必须进候选集，才可能答出「是不是一类药」
        {"q": "芬必得和泰诺林是一类药吗", "expect_drug": "布洛芬",
         "expect_drugs_all": ["布洛芬", "对乙酰氨基酚"], "expect_kw": ["解热镇痛"]},
    ],
    "section": [
        {"q": "布洛芬混悬液的适应症", "expect_drug": "布洛芬", "expect_kw": ["发热", "疼痛"]},
        {"q": "对乙酰氨基酚干混悬剂的用法用量", "expect_drug": "对乙酰氨基酚", "expect_kw": []},
        {"q": "阿司匹林缓冲片有什么作用", "expect_drug": "阿司匹林", "expect_kw": []},
        # 「咳嗽」太泛：答成「祛痰」也算对。这里用该药实际作用词做关键词。
        {"q": "复方甘草片治咳嗽吗", "expect_drug": "复方甘草片",
         "expect_kw": ["镇咳", "祛痰"]},
        {"q": "盐酸氨溴索片用于什么", "expect_drug": "氨溴索", "expect_kw": ["痰"]},
        {"q": "牛磺酸颗粒的适应症", "expect_drug": "牛磺酸", "expect_kw": ["解热", "镇痛"]},
        {"q": "羧甲司坦片的作用", "expect_drug": "羧甲司坦", "expect_kw": []},
        {"q": "那可丁片是镇咳的吗", "expect_drug": "那可丁", "expect_kw": []},
    ],
    "dosage": [
        {"q": "布洛芬混悬液一次喝多少", "expect_drug": "布洛芬", "expect_kw": ["毫升"]},
        {"q": "对乙酰氨基酚干混悬剂怎么服用", "expect_drug": "对乙酰氨基酚", "expect_kw": []},
        {"q": "盐酸氨溴索片一次吃多少", "expect_drug": "氨溴索", "expect_kw": []},
        {"q": "阿司匹林缓冲片的用法用量", "expect_drug": "阿司匹林", "expect_kw": []},
    ],
    "version": [
        {"q": "2025年医保新增了哪些药品", "expect_drug": "医保新增药品",
         "expect_kw": [], "expect_type": "list"},   # 列表题：只要答出具体药名即可
        {"q": "2025医保支付范围有哪些变化", "expect_drug": "医保目录调整",
         "expect_kw": [], "expect_type": "list"},
        {"q": "阿贝西利的医保支付范围", "expect_drug": "医保目录调整",
         # 答案里出现「限：…」「联合内分泌治疗」即说明摘到了支付范围正文，
         # 「支付范围」四个字是表头，模型回答时未必复述。
         "expect_kw": ["限：", "限:", "联合内分泌", "乳腺癌"], "expect_type": "fact"},
    ],
    "refuse": [
        {"q": "阿托伐他汀钙片的禁忌是什么", "expect_drug": None, "expect_kw": [], "should_refuse": True},
        {"q": "二甲双胍的副作用有哪些", "expect_drug": None, "expect_kw": [], "should_refuse": True},
        {"q": "今天北京天气怎么样", "expect_drug": None, "expect_kw": [], "should_refuse": True},
        {"q": "胰岛素怎么保存", "expect_drug": None, "expect_kw": [], "should_refuse": True},
        # 别名存在但库里没有对应说明书 —— 应拒答而不是编造
        {"q": "阿莫仙是什么药", "expect_drug": None, "expect_kw": [], "should_refuse": True},
        {"q": "吗丁啉有什么用", "expect_drug": None, "expect_kw": [], "should_refuse": True},
    ],
}


def flatten() -> list[dict]:
    out = []
    for layer, items in EVAL_SETS.items():
        for it in items:
            out.append({**it, "layer": layer})
    return out


if __name__ == "__main__":
    items = flatten()
    from collections import Counter
    print(f"总题数 {len(items)}")
    for k, v in Counter(i["layer"] for i in items).items():
        print(f"  {k}: {v}")
