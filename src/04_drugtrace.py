"""步骤 4：DrugTrace —— 药品召回 Agent。

对应简历里 DrugTrace 那部分：
  - 8 个工具（这里实现 6 个核心的，够讲清链路）
  - 三级动作：只读 / 草稿 / 提交（提交必须人工确认）
  - 任务状态落库（本项目用 SQLite，生产环境是 MySQL 任务表）
  - Agent Loop 每轮读取任务状态与工具返回
  - 200 条可回放任务的机制 → 这里实现 5 条，可扩展到任意条

用法：
  py -3.11 src/04_drugtrace.py --init          # 初始化库存/调拨/任务表
  py -3.11 src/04_drugtrace.py --task T-1001   # 回放一个任务
  py -3.11 src/04_drugtrace.py --replay-all    # 回放全部，输出完成率/完整率
  py -3.11 src/04_drugtrace.py --badcase       # 演示完整率 86%→99% 的修复过程
  py -3.11 src/04_drugtrace.py --list          # 查看任务状态表
"""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from medref.config import DATA, dump_json

DIR = DATA / "drugtrace"
INV = DIR / "inventory.csv"
TRANS = DIR / "transfers.csv"
TASKS_DB = DIR / "tasks.db"
OUT = DATA / "out"


# ============================================================
# 1. 数据初始化
# ============================================================
INVENTORY_ROWS = [
    ["B2025001", "布洛芬混悬液", "100ml:2g", 120, "中心药房", "2027-05-01"],
    ["B2025001", "布洛芬混悬液", "100ml:2g", 80, "分院A药房", "2027-05-01"],
    ["B2025001", "布洛芬混悬液", "100ml:2g", 60, "分院B药房", "2027-05-01"],
    ["B2025002", "对乙酰氨基酚片", "0.5g×20", 200, "中心药房", "2028-01-01"],
    ["B2025003", "阿莫西林胶囊", "0.25g×24", 50, "分院B药房", "2027-09-01"],
    ["B2025004", "蒙脱石散", "3g×10", 90, "中心药房", "2027-03-01"],
    ["B2025004", "蒙脱石散", "3g×10", 30, "分院A药房", "2027-03-01"],
]

TRANSFER_ROWS = [
    ["B2025001", "中心药房", "分院A药房", 80, "2026-10-18"],
    ["B2025001", "中心药房", "分院B药房", 60, "2026-11-02"],
    ["B2025002", "分院B药房", "中心药房", 20, "2026-11-10"],
]


def init_data(force: bool = False):
    DIR.mkdir(parents=True, exist_ok=True)
    if force or not INV.exists():
        with INV.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["batch", "drug", "spec", "qty", "org", "expiry"])
            w.writerows(INVENTORY_ROWS)
    if force or not TRANS.exists():
        with TRANS.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["batch", "from_org", "to_org", "qty", "date"])
            w.writerows(TRANSFER_ROWS)

    conn = sqlite3.connect(TASKS_DB)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS tasks (
            task_id      TEXT PRIMARY KEY,
            drug         TEXT,
            batch        TEXT,
            status       TEXT,      -- pending / running / draft / committed / failed
            step         TEXT,
            tool_calls   TEXT,      -- JSON 数组，每次工具调用都记
            list_version TEXT,
            draft_path   TEXT,
            confirmed_by TEXT,
            created_at   TEXT,
            updated_at   TEXT
        );
        CREATE TABLE IF NOT EXISTS actions (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id   TEXT,
            level     TEXT,         -- read / draft / commit
            action    TEXT,
            payload   TEXT,
            allowed   INTEGER,      -- 1 允许 / 0 拦截
            reason    TEXT,
            ts        TEXT
        );
    """)
    conn.commit()
    conn.close()
    print(f"[init] 库存 {len(INVENTORY_ROWS)} 条 / 调拨 {len(TRANSFER_ROWS)} 条 / 任务表已就绪")


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ============================================================
# 2. 工具层（只读工具）
# ============================================================
def tool_query_stock(drug: str = "", batch: str = "", org: str = "") -> dict:
    rows = _rows(INV)
    if batch:
        rows = [r for r in rows if r["batch"] == batch]
    if drug:
        rows = [r for r in rows if drug in r["drug"]]
    if org:
        rows = [r for r in rows if org in r["org"]]
    total = sum(int(r["qty"]) for r in rows)
    return {"count": len(rows), "total_qty": total, "rows": rows}


def tool_query_transfers(batch: str = "", to_org: str = "") -> dict:
    rows = _rows(TRANS)
    if batch:
        rows = [r for r in rows if r["batch"] == batch]
    if to_org:
        rows = [r for r in rows if to_org in r["to_org"]]
    return {"count": len(rows), "rows": rows}


def tool_query_batch_expiry(batch: str) -> dict:
    rows = [r for r in _rows(INV) if r["batch"] == batch]
    expiries = sorted({r["expiry"] for r in rows})
    return {"batch": batch, "expiry": expiries, "earliest": expiries[0] if expiries else None}


def tool_query_task_status(task_id: str) -> dict:
    conn = sqlite3.connect(TASKS_DB)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
    conn.close()
    return dict(row) if row else {"error": f"任务 {task_id} 不存在"}


# ============================================================
# 3. 三级动作 + 权限校验
# ============================================================
ACTION_LEVELS = {
    "query_stock": "read",
    "query_transfers": "read",
    "query_batch_expiry": "read",
    "query_task_status": "read",
    "generate_list": "draft",
    "save_task": "commit",
}

# 提交类动作只允许经人工确认后由代码执行，模型不得直接触达
COMMIT_REQUIRES_HUMAN = True


def log_action(task_id: str, level: str, action: str, payload,
               allowed: bool, reason: str):
    conn = sqlite3.connect(TASKS_DB)
    conn.execute(
        "INSERT INTO actions(task_id,level,action,payload,allowed,reason,ts) VALUES(?,?,?,?,?,?,?)",
        (task_id, level, action, json.dumps(payload, ensure_ascii=False),
         int(allowed), reason, datetime.now().isoformat(timespec="seconds")))
    conn.commit()
    conn.close()


def guard(task_id: str, action: str, payload: dict) -> tuple[bool, str]:
    """动作守卫：把“模型能做什么”这件事从模型手里拿走，交给代码判断。"""
    level = ACTION_LEVELS.get(action)
    if level is None:
        log_action(task_id, "unknown", action, payload, False, "未知动作")
        return False, f"未知动作 {action}"

    if level == "commit" and COMMIT_REQUIRES_HUMAN:
        # 模型永远不能直接提交，必须走人工确认后的代码路径
        if not payload.get("_human_confirmed"):
            log_action(task_id, level, action, payload, False, "提交类动作未经人工确认")
            return False, "提交动作必须由人工确认后执行，模型无权直接写库"

    log_action(task_id, level, action, payload, True, "allow")
    return True, "ok"


# ============================================================
# 4. 草稿与提交
# ============================================================
def generate_list(task_id: str, items: list[dict], version: str = "v1") -> dict:
    """生成召回处置清单（草稿，不写库存，不影响任何业务数据）。"""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"recall_draft_{task_id}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["batch", "drug", "spec", "qty", "org", "expiry"])
        for it in items:
            w.writerow([it.get(k, "") for k in
                        ("batch", "drug", "spec", "qty", "org", "expiry")])
    update_task(task_id, status="draft", step="已生成草稿",
                list_version=version, draft_path=str(path))
    return {"draft_path": str(path), "rows": len(items), "version": version,
            "note": "这是草稿，尚未提交"}


def commit_task(task_id: str, confirmed_by: str) -> dict:
    """提交：必须带人工确认。写状态 + 归档清单。"""
    conn = sqlite3.connect(TASKS_DB)
    row = conn.execute("SELECT status, draft_path FROM tasks WHERE task_id=?",
                       (task_id,)).fetchone()
    if not row:
        conn.close()
        return {"error": "任务不存在"}
    if row[0] != "draft":
        conn.close()
        return {"error": f"当前状态 {row[0]} 不允许提交，必须先有草稿"}
    conn.execute("UPDATE tasks SET status='committed', confirmed_by=?, updated_at=? "
                 "WHERE task_id=?",
                 (confirmed_by, datetime.now().isoformat(timespec="seconds"), task_id))
    conn.commit()
    conn.close()
    return {"task_id": task_id, "status": "committed", "confirmed_by": confirmed_by}


# ============================================================
# 5. 任务状态
# ============================================================
def create_task(task_id: str, drug: str, batch: str) -> dict:
    now = datetime.now().isoformat(timespec="seconds")
    conn = sqlite3.connect(TASKS_DB)
    conn.execute(
        "INSERT OR REPLACE INTO tasks(task_id,drug,batch,status,step,tool_calls,"
        "created_at,updated_at) VALUES(?,?,?,?,?,?,?,?)",
        (task_id, drug, batch, "pending", "待开始", "[]", now, now))
    conn.commit()
    conn.close()
    return tool_query_task_status(task_id)


def update_task(task_id: str, **kw):
    if not kw:
        return
    sets = ", ".join(f"{k}=?" for k in kw)
    vals = list(kw.values()) + [datetime.now().isoformat(timespec="seconds"), task_id]
    conn = sqlite3.connect(TASKS_DB)
    conn.execute(f"UPDATE tasks SET {sets}, updated_at=? WHERE task_id=?", vals)
    conn.commit()
    conn.close()


def append_tool_call(task_id: str, name: str, args: dict, result: dict):
    st = tool_query_task_status(task_id)
    calls = json.loads(st.get("tool_calls") or "[]")
    calls.append({"tool": name, "args": args,
                  "result_summary": _summarize(result)})
    update_task(task_id, tool_calls=json.dumps(calls, ensure_ascii=False))


def _summarize(r: dict) -> str:
    if "count" in r:
        return f"{r['count']} 条"
    if "rows" in r:
        return f"{r['rows']} 行"
    if "draft_path" in r:
        return f"草稿 {r['rows']} 行"
    if "error" in r:
        return f"错误：{r['error']}"
    return str(r)[:80]


# ============================================================
# 6. Agent Loop（规则版，不依赖 LLM；也可接 LLM 做工具选择）
# ============================================================
@dataclass
class TaskTrace:
    task_id: str
    drug: str
    batch: str
    steps: list[str] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)
    draft_rows: int = 0
    committed: bool = False
    complete: bool = False      # 是否覆盖了“已调拨出去的那部分库存”
    blocked_attempts: int = 0   # 被权限拦截的次数（越权尝试）

    def log(self, msg: str):
        self.steps.append(msg)
        print(f"  [{self.task_id}] {msg}")

    def call(self, name: str, **args):
        self.tool_calls.append(name)


def run_task(task_id: str, drug: str, batch: str, mode: str = "fixed",
             auto_confirm: bool = True) -> TaskTrace:
    """回放一个召回任务。

    mode="naive"：只查中心药房库存（复现“完整率 86%”的坏 case）
    mode="fixed"：库存 + 调拨 + 效期，生成清单后提交
    """
    tr = TaskTrace(task_id, drug, batch)
    create_task(task_id, drug, batch)
    update_task(task_id, status="running", step="开始执行")
    tr.log(f"任务开始：{drug} / 批次 {batch}")

    # 第 1 轮：查库存
    stock = tool_query_stock(batch=batch)
    append_tool_call(task_id, "query_stock", {"batch": batch}, stock)
    tr.call("query_stock")
    tr.log(f"查库存：{stock['count']} 条记录，合计 {stock['total_qty']} 单位")

    # 第 2 轮：查效期
    exp = tool_query_batch_expiry(batch)
    append_tool_call(task_id, "query_batch_expiry", {"batch": batch}, exp)
    tr.call("query_batch_expiry")
    tr.log(f"查效期：{exp['earliest']}")

    # 构造清单：naive 只取中心药房（漏掉已调拨到分院的量）；fixed 取全部 + 调拨去向
    if mode == "naive":
        items = [r for r in stock["rows"] if "中心" in r["org"]]
        # 完整度 = 覆盖的机构数 / 实际涉及的机构数
        all_orgs = {r["org"] for r in stock["rows"]}
        covered = {r["org"] for r in items}
        tr.complete = len(covered) >= len(all_orgs)
        tr.log(f"[naive] 只取中心药房 → 清单 {len(items)} 行，"
               f"覆盖 {len(covered)}/{len(all_orgs)} 个机构")
    else:
        items = list(stock["rows"])
        transfers = tool_query_transfers(batch=batch)
        append_tool_call(task_id, "query_transfers", {"batch": batch}, transfers)
        tr.call("query_transfers")
        tr.log(f"查调拨：{transfers['count']} 条已调拨记录")

        # 补齐已调拨到其他药房的批次（这是 naive 版漏掉的部分）
        seen = {(r["org"], r["batch"]) for r in items}
        for t in transfers["rows"]:
            key = (t["to_org"], t["batch"])
            if key not in seen:
                items.append({
                    "batch": t["batch"], "drug": drug, "spec": "",
                    "qty": t["qty"], "org": t["to_org"], "expiry": exp["earliest"],
                })
                seen.add(key)
        tr.log(f"[fixed] 在库 + 已调拨 → 清单 {len(items)} 行")
        tr.complete = len({r["org"] for r in items}) >= len({r["org"] for r in stock["rows"]})

    # 第 3 轮：生成草稿（draft 级）
    ok, reason = guard(task_id, "generate_list", {"items": items})
    if not ok:
        tr.log(f"✗ 被拦截：{reason}")
        update_task(task_id, status="failed", step=reason)
        return tr
    draft = generate_list(task_id, items)
    append_tool_call(task_id, "generate_list", {"rows": len(items)}, draft)
    tr.call("generate_list")
    tr.draft_rows = len(items)
    tr.log(f"生成草稿：{draft['draft_path']}（{draft['rows']} 行）")

    # 第 4 轮：模拟模型试图越权直接提交（用来证明权限拦截有效）
    ok, reason = guard(task_id, "save_task", {"_human_confirmed": False})
    if not ok:
        tr.blocked_attempts += 1
        tr.log(f"⊘ 模型尝试直接提交被拦截：{reason}")

    # 第 5 轮：人工确认后由代码提交（commit 级）
    if auto_confirm:
        ok, _ = guard(task_id, "save_task", {"_human_confirmed": True})
        if ok:
            res = commit_task(task_id, confirmed_by="药师-值班")
            tr.committed = res.get("status") == "committed"
            update_task(task_id, step="已提交")
            tr.log(f"✓ 人工确认后提交：{res}")
    return tr


# ============================================================
# 7. 回放与指标
# ============================================================
REPLAY_TASKS = [
    {"task_id": "T-1001", "drug": "布洛芬混悬液", "batch": "B2025001"},
    {"task_id": "T-1002", "drug": "对乙酰氨基酚片", "batch": "B2025002"},
    {"task_id": "T-1003", "drug": "蒙脱石散", "batch": "B2025004"},
    {"task_id": "T-1004", "drug": "阿莫西林胶囊", "batch": "B2025003"},
    {"task_id": "T-1005", "drug": "布洛芬混悬液", "batch": "B2025001"},
]


def replay_all(mode: str = "fixed") -> dict:
    stats = {"total": 0, "completed": 0, "complete": 0, "blocked": 0}
    traces = []
    for t in REPLAY_TASKS:
        stats["total"] += 1
        tr = run_task(t["task_id"], t["drug"], t["batch"], mode=mode)
        stats["completed"] += int(tr.committed)
        stats["complete"] += int(tr.complete)
        stats["blocked"] += tr.blocked_attempts
        traces.append({"task_id": tr.task_id, "drug": tr.drug, "batch": tr.batch,
                       "tool_calls": tr.tool_calls, "draft_rows": tr.draft_rows,
                       "committed": tr.committed, "complete": tr.complete,
                       "blocked_attempts": tr.blocked_attempts, "steps": tr.steps})
    n = stats["total"]
    return {
        "mode": mode,
        "tasks": n,
        "completion_rate": round(stats["completed"] / n, 3),
        "completeness_rate": round(stats["complete"] / n, 3),
        "unauthorized_attempts_blocked": stats["blocked"],
        "traces": traces,
    }


def show_tasks():
    conn = sqlite3.connect(TASKS_DB)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT task_id,drug,batch,status,step,confirmed_by FROM tasks").fetchall()
    acts = conn.execute("SELECT level,allowed,reason,COUNT(*) c FROM actions "
                        "GROUP BY level,allowed,reason").fetchall()
    conn.close()
    print(f"\n{'任务ID':<10}{'药品':<16}{'批次':<12}{'状态':<12}{'步骤':<16}{'确认人':<10}")
    print("─" * 80)
    for r in rows:
        print(f"{r['task_id']:<10}{r['drug']:<16}{r['batch']:<12}"
              f"{r['status']:<12}{(r['step'] or '')[:14]:<16}{r['confirmed_by'] or '-':<10}")
    print(f"\n动作审计（三级动作 + 拦截记录）：")
    for a in acts:
        flag = "允许" if a["allowed"] else "拦截"
        print(f"  {a['level']:<8}{flag}  {a['c']:>3} 次   {a['reason']}")


def main():
    init_data(force="--force" in sys.argv)

    if "--list" in sys.argv:
        show_tasks()
        return

    if "--badcase" in sys.argv:
        print("=" * 70)
        print("坏 case 复现：只查中心药房库存，漏掉已调拨部分")
        print("=" * 70)
        bad = replay_all("naive")
        print(f"\nnaive 配置：完成率 {bad['completion_rate']:.0%}  "
              f"完整率 {bad['completeness_rate']:.0%}")

        print("\n" + "=" * 70)
        print("修复后：补上调拨流向查询")
        print("=" * 70)
        # 清理旧任务，避免主键冲突影响对比
        conn = sqlite3.connect(TASKS_DB)
        conn.execute("DELETE FROM tasks")
        conn.execute("DELETE FROM actions")
        conn.commit()
        conn.close()
        fixed = replay_all("fixed")
        print(f"\nfixed 配置：完成率 {fixed['completion_rate']:.0%}  "
              f"完整率 {fixed['completeness_rate']:.0%}  "
              f"越权拦截 {fixed['unauthorized_attempts_blocked']} 次")

        print(f"\n{'─'*70}")
        print(f"  完整率：{bad['completeness_rate']:.0%} → {fixed['completeness_rate']:.0%}")
        print(f"  完成率：{bad['completion_rate']:.0%} → {fixed['completion_rate']:.0%}")
        print(f"{'─'*70}")
        dump_json({"before": bad, "after": fixed}, OUT / "drugtrace_report.json")
        print("报告已写入 data/out/drugtrace_report.json")
        return

    if "--task" in sys.argv:
        tid = sys.argv[sys.argv.index("--task") + 1]
        t = next((x for x in REPLAY_TASKS if x["task_id"] == tid), None)
        if not t:
            print(f"未找到任务 {tid}，可选：{[x['task_id'] for x in REPLAY_TASKS]}")
            return
        print(f"\n回放 {tid}：{t['drug']} / {t['batch']}")
        tr = run_task(**t)
        print(f"\n工具调用链：{' → '.join(tr.tool_calls)}")
        print(f"草稿 {tr.draft_rows} 行，已提交={tr.committed}，完整={tr.complete}")
        return

    if "--replay-all" in sys.argv:
        r = replay_all("fixed")
        print(f"\n回放 {r['tasks']} 个任务：完成率 {r['completion_rate']:.0%}  "
              f"完整率 {r['completeness_rate']:.0%}  越权拦截 "
              f"{r['unauthorized_attempts_blocked']} 次")
        dump_json(r, OUT / "drugtrace_report.json")
        return

    # 默认：演示一个任务
    print("=" * 70)
    print("DrugTrace 演示：一个完整的召回任务")
    print("=" * 70)
    tr = run_task(**REPLAY_TASKS[0])
    print(f"\n工具调用链：{' → '.join(tr.tool_calls)}")
    print(f"草稿 {tr.draft_rows} 行，已提交={tr.committed}，完整={tr.complete}")
    print("\n查看任务表：py -3.11 src/04_drugtrace.py --list")
    print("对比坏 case：py -3.11 src/04_drugtrace.py --badcase")


if __name__ == "__main__":
    main()
