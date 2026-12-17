# HomePlan · 连续家庭任务规划

HomePlan 在同一 AI2-THOR 场景中接收多轮指令。用户可以修订计划、暂时改变偏好或中途暂停。恢复时，系统重新观察现场，区分已经完成的步骤和仍需用户批准的动作。

[研究台账](research/HomePlan-研究工作与论文贡献台账.md) · [论文结果表](research/paper-result-tables-20261202/paper-tables.md) · [三明治演示](demos/sandwich/README.md)

## 启动

在 A40 的 `homeplan_agent_mvp` 根目录运行。项目从环境变量或根目录 `.env` 读取 `QWEN_API_KEY`。在线任务调用真实 Qwen API，会产生费用。

```bash
conda activate planning
python -m homeplan_agent.runtime.studio_server --port 8875
```

远程访问时，在本机用 `ssh -L 8875:127.0.0.1:8875 A40` 转发端口，打开服务打印的完整网址。若已有实例运行，使用该实例的网址或另选空闲端口。新环境需安装 `python -m pip install -e '.[ai2thor,dev]'` 并准备可运行的 AI2-THOR 和图形驱动。

也可直接在终端连续对话。

```bash
python -m homeplan_agent.main --session --user-id guest_A --task "把苹果放进冰箱，关好门。"
```

下一轮可以问“刚才放进去的是什么？门现在关好了吗？”。换用户时更换 `--user-id`，结束时输入 `/exit`。测试多物体消歧时可加 `--kitchen-preset rich --scene-seed 42`，以初始化后的实际物体和 ID 为准。

## 如何核对一次任务

| 环节 | 核对内容 | 代码入口 |
|---|---|---|
| 连续交互 | 历史答复、用户偏好和本轮改口如何影响指令 | [会话](homeplan_agent/runtime/task_session.py)、[历史选择](homeplan_agent/runtime/session_context.py) |
| 计划审阅 | 当前场景能否执行计划，用户批准的对象、步骤和处置范围是什么 | [PDDL 校验](homeplan_agent/runtime/pddl_validator.py)、[确认](homeplan_agent/runtime/plan_confirmation.py) |
| 执行与恢复 | 停止时已完成哪些步骤，恢复前哪些事实仍成立 | [执行器](homeplan_agent/runtime/embodied_executor.py)、[检查点](homeplan_agent/runtime/task_checkpoint.py) |
| 结果核验 | 批准计划、实际派发、仿真回执与物理终态是否一致 | [执行审计](homeplan_agent/runtime/execution_audit.py) |

Studio 记录保存在 `homeplan_agent/outputs/studio/`。按需查看每轮的 `turn.json`、`plan.json`、`execution.json`、`scene.json` 和 `checkpoint.json`。只读问答或执行前中止可能没有执行报告。

## 科研流程回归

在包含完整 `research/` 数据的工作区运行。

```bash
python -m pytest -q                  # 4 项离线复算
python -m pytest -q -m ai2thor      # 7 项 Qwen 与 AI2-THOR 在线测试
python -m pytest -o addopts= -v     # 全部 11 项
```

离线组核对历史前后场景、PDDL、许可对照和论文表格。在线组默认在 FloorPlan1 检查连续任务、授权不符、收纳、改口与扰动、偏好、求助记忆和断点恢复。可用 `HOMEPLAN_TEST_SCENE` 指定具备相应物体的厨房。用户应答按实验协议提供，回归结果不代表真人评价。

仅持有先导研究包时，使用 [先导实验复算说明](research/README.md)。完整流程还需要后续实验数据。
