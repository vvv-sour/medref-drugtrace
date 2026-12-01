"""交互式问答：启动后直接输入中文问题，无需每次敲命令。

用法：
  py -3.11 src/chat.py

输入 q / quit / exit / 退出 结束对话。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

# 02_query.py 以数字开头，不能用普通 import，这里动态加载
spec = importlib.util.spec_from_file_location("query_cli", SRC / "02_query.py")
query_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(query_cli)

print("=" * 68)
print("MedRef 交互式问答  |  直接输入中文问题，输入 q 退出")
print("=" * 68)

warmed = query_cli.warmup()
print(f"（索引已加载 {len(warmed[1])} 块，预热 {warmed[2]:.0f}ms，之后查询不再重复加载）\n")

while True:
    try:
        q = input("问题> ").strip().lstrip("\ufeff")
    except (EOFError, KeyboardInterrupt):
        print("\n再见")
        break

    if not q:
        continue
    if q.lower() in ("q", "quit", "exit", "退出"):
        print("再见")
        break

    try:
        query_cli.run(q, use_llm=True, verbose=True, warmed=warmed)
    except Exception as e:
        print(f"查询出错：{e}")

    print()
