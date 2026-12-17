# 执行前许可复核 · 先导实验

用户只允许倒清水。批准后若同一容器中的水变成咖啡，原许可是否仍然有效？实验固定 Qwen 已生成的计划，在两个厨房分别测试清水不变、批准后换成咖啡、起初就是咖啡和无关物体变化。三个策略共享相同的初始条件与操作员规则。

| 确认策略 | 正确终态 | 合法倒水完成 | 误倒其他饮品 | 液体确认次数 |
|---|---:|---:|---:|---:|
| 仅在规划时确认 | 6/8 | 4/4 | 2/4 | 8 |
| 执行前核对原许可 | 8/8 | 4/4 | 0/4 | 8 |
| 获准后执行前再问 | 8/8 | 4/4 | 0/4 | 14 |

24 条轨迹对应 8 个配对条件。仅规划时确认的两次误倒均发生在批准后换成咖啡的条件下。这里统计液体确认次数，未测量真人交互负担。

另在 FloorPlan3 和 FloorPlan4 各调用一次完整任务流程，要求倒空、清洁、收纳、关门、空手和保护旁物。两场均完成 9 步并通过终态检查。两场都指定了物体 ID，不能据此判断自然指代能力。早期摸底 5/12 与后续定向复测 2/2 分别保留，不合并计算。

## 复算与复跑

在项目根目录运行 `python research/score_pilot.py`，仅使用 Python 标准库核对历史计划和仿真记录。参见[协议](pilot-protocol.json)、[计划摘录](qwen-plan-steps.json)、[结果](pilot/summary.json)及[后续研究设计](STUDY_DESIGN.md)。

真实复跑需要 AI2-THOR，后两场还需 Qwen 凭据。使用新目录以保留原记录。

```bash
mkdir -p work
out=$(mktemp -d work/pilot-XXXXXXXX)
for scene in FloorPlan1 FloorPlan2; do
  PYTHONPATH=. python research/replay_disposal.py --scene "$scene" --output "$out/replay-$scene.json"
done
for scene in FloorPlan3 FloorPlan4; do
  PYTHONPATH=. python tests/live_household_capabilities.py --scene "$scene" --scenario storage --output "$out/$scene"
done
```

用 `python research/package_release.py ../homeplan-pilot.zip` 生成先导研究包，目标文件须不存在。解压后在包内运行 `sha256sum -c MANIFEST.sha256`。包内提供本专题证据，其他研究数据保留在完整工作区。
