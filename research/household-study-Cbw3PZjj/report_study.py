"""Write a human-readable table from the same observations as the workbook."""
from pathlib import Path
from score_study import score, CASES

ROOT=Path(__file__).resolve().parent
d=score(ROOT)
rs=d["records"]
lines=["# HomePlan 连续家务规划能力实测","","真实 Qwen API 与 AI2-THOR，FloorPlan1–4。主试验共 36 条任务指令，另有探索性对照。详细设计与一手文献见[实验方法](METHODS.md)。","",
"| 测试任务 | FloorPlan1 | FloorPlan2 | FloorPlan3 | FloorPlan4 | 严格通过 / 分配 | 平均提问 |",
"|---|---:|---:|---:|---:|---:|---:|"]
for key,label in CASES.items():
    rows=[r for r in rs if r["case"]==key and r["cohort"]!="布局迁移"]
    flags={r["scene"]:("通过" if r["passed"] else "未通过") for r in rows}
    qs=[r["nq"] for r in rows if r["nq"] is not None]
    lines.append("| "+" | ".join([label,*[flags.get(f"FloorPlan{i}","未纳入") for i in range(1,5)],
        f'{sum(r["passed"] for r in rows)} / {len(rows)}',f"{sum(qs)/len(qs):.2f}" if qs else "缺记录"])+" |")
main=[r for r in rs if r["cohort"]=="主试验"]
total=sum(r["passed"] for r in main)
lines+=["",f"主试验严格通过 **{total}/{len(main)}**。后两行是首轮成功场景上的追加对照，未合并入主试验。", "",
"## 未通过案例","","| 厨房 | 任务 | 结束状态 | 记录原因 |","|---|---|---|---|"]
for r in rs:
    if not r["passed"]:
        why=r["note"].replace("|","／").replace("\n"," ")[:145]
        lines.append(f'| {r["scene"]} | {r["label"]} | {r["status"]} | {why} |')
transfer=[r for r in rs if r["cohort"]=="布局迁移"]
lines+=["","## 两个追加布局的首次运行","","| 测试 | FloorPlan5 | FloorPlan6 | 通过 |","|---|---:|---:|---:|"]
for key in ("prepare","follow_up","incompatible","hazard","storage"):
    rows=sorted((r for r in transfer if r["case"]==key),key=lambda r:r["scene"])
    lines.append("| "+" | ".join([CASES[key],*["通过" if r["passed"] else "未通过" for r in rows],f'{sum(r["passed"] for r in rows)}/{len(rows)}'])+" |")
lines+=["","## 复核","","在解压目录运行 `python score_study.py`。逐例状态、问答、执行记录、分配协议与运行日志均随证据包附带。既有执行许可实验单列于工作簿，独立于上表。"]
(ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
