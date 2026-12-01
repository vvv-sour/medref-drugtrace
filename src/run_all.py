"""一键跑通全流程：构建 → 查询 → 评测 → Agent。

用法：
  py -3.11 src/run_all.py           # 全部跑一遍
  py -3.11 src/run_all.py --quick   # 跳过 LLM 评测（快，约 20 秒）

每一步都可以单独跑，见各脚本头部注释。
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable or "py -3.11"


def step(title: str, cmd: list[str], timeout: int = 900) -> bool:
    print(f"\n{'█' * 70}")
    print(f"█ {title}")
    print(f"{'█' * 70}\n")
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(ROOT.parent))
    dt = time.perf_counter() - t0
    ok = r.returncode == 0
    print(f"\n{'✓' if ok else '✗'} {title}  {'完成' if ok else '失败'}（{dt:.1f}s）")
    return ok


def main():
    quick = "--quick" in sys.argv
    py = PY if isinstance(PY, str) else "python"
    if " " in py:
        py = "py"

    def run(script, *args):
        return [py, "-3.11", f"src/{script}", *args] if py == "py" else [sys.executable, f"src/{script}", *args]

    steps = [
        ("第 1 步：构建知识库（解析 PDF/网页 → 切块 → 入 Milvus Lite）",
         run("01_build.py"), 600),
        ("第 2 步：单次查询（展示完整检索链路）",
         run("02_query.py", "芬必得能治什么"), 300),
        ("第 3 步：消融评测（仅向量 → +改写 → +BM25 → +过滤）",
         run("03_eval.py", "--no-llm", "--ablation"), 600),
        ("第 4 步：DrugTrace 召回 Agent（坏 case 对比）",
         run("04_drugtrace.py", "--badcase"), 300),
    ]
    if not quick:
        steps.insert(3, ("第 3.5 步：完整评测（DeepSeek 生成 + 引用校验）",
                         run("03_eval.py"), 900))

    results = []
    for title, cmd, to in steps:
        results.append((title, step(title, cmd, to)))

    print(f"\n{'═' * 70}")
    print("总结")
    print(f"{'═' * 70}")
    for title, ok in results:
        print(f"  {'✓' if ok else '✗'} {title}")
    print("\n产物：")
    for p in ["data/milvus/medref.db", "data/out/parse_report.json",
              "data/out/eval_report.json", "data/out/drugtrace_report.json"]:
        f = ROOT.parent / p
        print(f"  {'✓' if f.exists() else '✗'} {p}")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    sys.exit(main())
