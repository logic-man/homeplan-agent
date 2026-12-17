# HomePlan Agent MVP

[研究工作与论文贡献台账](research/HomePlan-研究工作与论文贡献台账.md)

[连续家务优化与新版复测](research/continuity-upgrade-20261128/RESULTS.md)

[连续家务交互规划实验总表](research/household-study-Cbw3PZjj/RESULTS.md) · [下载实验工作簿](research/household-study-Cbw3PZjj/household-planning-results.xlsx) · [评测协议与文献依据](research/household-study-Cbw3PZjj/METHODS.md) · [执行前许可复核专题](research/README.md)

## 在同一个家庭场景中连续交互

在项目根目录、planning 环境下运行：

```bash
python -m homeplan_agent.main --session --user-id guest_A --task "把苹果收进冰箱并关好门"
```

每轮结束后输入新指令，输入 `/exit` 或选择“结束会话”退出。会话使用真实 Qwen API、AI2-THOR 和当前用户的偏好库。最近四轮的摘要可用于理解“刚才那个物体”；当前物体位置和设备状态由仿真器刷新。换人使用不同的 `--user-id`。网页 Studio（`python -m homeplan_agent.runtime.studio_server`）默认使用连续会话，每轮独立保存计划与执行报告。单次任务入口继续支持原有参数。

以下是初版符号规划 MVP 的说明。

## 项目目标

- 读取用户中文居家任务指令
- 解析家庭场景 JSON
- 匹配机器人技能库
- 应用安全规则检查
- 生成结构化高层技能序列
- 输出 `final_plan.json` 和 `validation_report.json`

## MVP 范围

- 高层符号规划：任务分类、物体解析、可供性检查、步骤生成、安全验证、计划修复
- 手写状态机（无 LangGraph 依赖）
- 支持任务类型：`pick_and_place`、`search`、`tidy_up`、`unsafe_task`
- 预置示例技能库和安全规则
- **不接入仿真器、不做视觉、不做导航、不做真实控制**

## 安装

```bash
cd homeplan_agent_mvp
pip install -e .
```

依赖：Python >= 3.10, Pydantic >= 2.0

## 运行样例

```bash
python -m homeplan_agent.main \
  --task "请把客厅桌上的杯子放到厨房水槽里" \
  --scene homeplan_agent/data/home_scene.sample.json \
  --skills homeplan_agent/data/skill_library.sample.json \
  --safety homeplan_agent/data/safety_rules.sample.json \
  --output homeplan_agent/outputs/final_plan.json
```

## 输入 JSON 格式

### 家庭场景 (home_scene.json)

```json
{
  "home_id": "home_01",
  "robot": { "robot_id": "...", "location": "...", "holding": null, "available_skills": [...], "payload_limit_kg": 5.0 },
  "rooms": [
    {
      "room_id": "living_room",
      "name": "客厅",
      "privacy_level": "public",
      "objects": [
        {
          "object_id": "cup_01",
          "name": "杯子",
          "aliases": ["茶杯"],
          "category": "cup",
          "location": "living_room",
          "visible": true,
          "reachable": true,
          "graspable": true,
          "fragile": true,
          "contains_liquid": "unknown",
          "estimated_weight_kg": 0.3,
          "receptacle": false,
          "occupied": false
        }
      ]
    }
  ],
  "dynamic_entities": [
    { "type": "human", "name": "用户", "location": "living_room", "distance_to_robot_m": 2.5 }
  ]
}
```

### 技能库 (skill_library.json)

```json
[
  {
    "skill": "grasp",
    "description": "抓取指定物体",
    "required_args": ["object_id"],
    "preconditions": ["robot_close_to_object"],
    "effects": ["robot_holding_object"],
    "risk_level": "medium"
  }
]
```

### 安全规则 (safety_rules.json)

```json
[
  {
    "rule_id": "SR001",
    "name": "危险品操作限制",
    "condition_type": "dangerous_category",
    "severity": "high",
    "description": "涉及刀具等危险类别物体时需要人类确认",
    "dangerous_categories": ["knife", "chemical"]
  }
]
```

## 输出 JSON 格式

### final_plan.json (正常完成)

```json
{
  "task_id": "a1b2c3d4",
  "user_command": "请把客厅桌上的杯子放到厨房水槽里",
  "task_type": "pick_and_place",
  "risk_level": "medium",
  "status": "SUCCESS",
  "task_graph": {
    "goal": "...",
    "task_type": "pick_and_place",
    "steps": [
      {
        "step_id": "step_01",
        "skill": "navigate",
        "args": { "target": "cup_01", "location": "living_room" },
        "preconditions": ["scene_loaded"],
        "expected_result": "到达 cup_01 所在位置 living_room",
        "risk_level": "low"
      }
    ]
  },
  "affordance_report": { ... },
  "validation_report": {
    "success": true,
    "status": "SUCCESS",
    "errors": [],
    "warnings": []
  },
  "final_skill_sequence": ["navigate", "inspect_object", "approach", "grasp", "navigate", "place"]
}
```

### 需要人类介入时

```json
{
  "task_id": "...",
  "status": "HALT_FOR_HUMAN",
  "human_request": {
    "question": "...",
    "options": ["允许", "不允许"],
    "reason": "..."
  },
  "halt_reason": "verification_halt",
  "final_skill_sequence": []
}
```

## 该历史版本的限制

- 仅支持 pick_and_place、search、tidy_up 三种任务类型的模板化规划
- `tidy_up` 和 `search` 支持较为基础
- 不执行真实运动规划路径
- 物体解析基于简单字符串匹配
- 无 LLM 集成（预留接口但使用规则式 fallback）

## Version 2: Symbolic Executor

第二版在规划基础上新增符号执行层，在 JSON 世界状态中模拟执行高层技能序列。

### 功能

- 读取 `final_plan.json` 和 `home_scene.json`
- 对每一步检查前置条件（precondition）
- 模拟 `robot.holding`、`robot.near`、`object.location` 等状态变化
- 检查 `expected_result` 是否满足
- 检查最终 goal 是否完成
- 失败时返回 `failed_step_id`、`failure_reason`、`recommended_recovery`

### 这不做什么

Symbolic Executor 不是物理仿真。它不验证真实路径、真实碰撞、真实抓取姿态。它只验证高层任务逻辑是否成立。

### 运行方式

方式 1：规划后立刻符号执行

```bash
python -m homeplan_agent.main \
  --task "请把客厅桌上的杯子放到厨房水槽里" \
  --scene homeplan_agent/data/home_scene.sample.json \
  --skills homeplan_agent/data/skill_library.sample.json \
  --safety homeplan_agent/data/safety_rules.sample.json \
  --output homeplan_agent/outputs/final_plan.json \
  --execute-symbolic \
  --execution-output homeplan_agent/outputs/execution_report.json
```

方式 2：单独对已有 final_plan.json 执行

```bash
python -m homeplan_agent.executors.symbolic_cli \
  --plan homeplan_agent/outputs/final_plan.json \
  --scene homeplan_agent/data/home_scene.sample.json \
  --output homeplan_agent/outputs/execution_report.json
```

### 支持的技能

| 技能 | 前置条件 | 状态变化 |
|------|---------|---------|
| `navigate(target)` | target_exists | robot.near, robot.location |
| `scan_area(area)` | 无 | area 加入 scanned_areas, 标记 detected |
| `detect_object(id)` | 物体存在 | object.detected = true |
| `inspect_object(id, attr)` | object_exists, visible | inspected_attributes 记录 |
| `approach(id)` | object_exists, reachable | robot.near |
| `grasp(id)` | exists, visible, reachable, graspable, hand_empty, inspection_done | robot.holding, object.held/location |
| `place(id, target)` | holding_object, target_exists, reachable, receptacle | robot.holding=null, object location/parent |
| `ask_human` | 无 | HALT_FOR_HUMAN |
| `wait(seconds)` | seconds >= 0 | 无 |

### execution_report.json 格式

成功执行后：

```json
{
  "task_id": "abc123",
  "executor": "symbolic",
  "status": "SUCCESS",
  "success": true,
  "goal_success": true,
  "total_steps": 6,
  "executed_steps": 6,
  "failed_step_id": null,
  "step_results": [ ... ],
  "initial_state_summary": { ... },
  "final_state_summary": {
    "objects": {
      "cup_01": { "location": "sink_01", "parent_receptacle": "sink_01", "held": false }
    }
  }
}
```

## 该历史版本的限制

- 仅支持 pick_and_place、search、tidy_up 三种任务类型的模板化规划
- `tidy_up` 和 `search` 支持较为基础
- 不执行真实运动规划路径
- 物体解析基于简单字符串匹配
- 无 LLM 集成（预留接口但使用规则式 fallback）
- Symbolic Executor 不验证物理可行性（碰撞、运动学等）
- AI2-THOR 模式需要安装 `ai2thor` 包

## Version 3: AI2-THOR Headless Integration

第三版支持从 AI2-THOR metadata 自动生成 Home Scene Graph，并将高层 skill_sequence 映射为 AI2-THOR action 真实执行。

### 核心理念

- Agent 面向 **Home Scene Graph** 工作（不直接读 AI2-THOR metadata）
- AI2-THOR 提供真实仿真状态
- 每个 action 执行后从 metadata 刷新 Scene Graph
- GoalChecker 基于 Scene Graph 检查目标

### AI2-THOR Mode vs Symbolic Mode

| 维度 | Symbolic Mode | AI2-THOR Mode |
|------|-------------|---------------|
| 状态来源 | 手动修改 Scene Graph | 从 AI2-THOR metadata 刷新 |
| 物体 ID | cup_01, sink_01 | Mug|-00.25|+00.90|+01.30 |
| 执行 | 符号状态变化 | PickupObject, PutObject 等真实 action |
| 前置检查 | PreconditionChecker | GraphResolver + 真实可见性 |

### 运行方式

**构建场景图：**

```bash
python -m homeplan_agent.simulators.ai2thor_cli \
  --scene-id FloorPlan1 \
  --build-scene-graph-only \
  --scene-graph-output homeplan_agent/outputs/ai2thor_scene_graph.json
```

**规划并执行：**

```bash
python -m homeplan_agent.main \
  --task "把杯子放到水槽里" \
  --scene homeplan_agent/data/home_scene.sample.json \
  --skills homeplan_agent/data/skill_library.sample.json \
  --safety homeplan_agent/data/safety_rules.sample.json \
  --output homeplan_agent/outputs/final_plan.json \
  --use-ai2thor \
  --ai2thor-scene-id FloorPlan1 \
  --ai2thor-headless \
  --ai2thor-report-output homeplan_agent/outputs/ai2thor_execution_report.json \
  --scene-graph-output homeplan_agent/outputs/ai2thor_scene_graph.json
```

### 技能 → AI2-THOR Action 映射

| 高层技能 | AI2-THOR Action(s) |
|---------|-------------------|
| navigate(target) | GetReachablePositions + BFS + MoveAhead / RotateLeft / RotateRight |
| scan_area(area) | RotateRight × 4 |
| detect_object(name) | Graph lookup (visible check) |
| inspect_object(id, attr) | Graph property read |
| approach(id) | navigate(id) |
| grasp(id) | PickupObject |
| place(id, target) | PutObject |
| open(id) | OpenObject |
| close(id) | CloseObject |

### 中文 → AI2-THOR 物体映射

GraphResolver 内置中英文映射表，支持："杯子"→Mug、"水槽"→Sink、"苹果"→Apple、"碗"→Bowl 等。

## LLM 集成

正式入口使用 Qwen API 进行任务理解、对象选择、计划生成和修复。配置文件的 `llm.model` 指定模型，项目根目录的 `.env` 或进程环境提供 `QWEN_API_KEY`。模型调用失败或输出无效时，命令返回失败及对应阶段。机器人状态、硬规则和执行结果由程序及仿真器核验。

```bash
python -m homeplan_agent.main --task "把苹果放进冰箱" --use-ai2thor
```

## Bug Fix: Grounded Planning with Task-Relevant Scene Graph Retrieval (v4.1)

### 问题

Planner 之前直接接收用户指令，没有先检查/生成 Home Scene Graph，没有检索任务相关子图，也没有构建场景接地上下文。这导致 LLM Planner 在没有任何环境接地的情况下进行规划。

### 修复架构

```
用户命令 → Router (初步 task_type)
  → SceneGraphAvailabilityManager.ensure_scene_graph_ready()
  → TaskRelevantSubgraphRetriever.retrieve()
  → SceneGroundingContextBuilder.build()
  → PlanningPreconditionGuard.validate_before_planning()
  → LLM Planner (接收接地上下文，绝不直接接收用户指令)
```

### 核心原则

- **Planner 永远不能直接只接收用户需求。** 必须接收经过 Scene Graph Grounding 的上下文。
- **Planner 输出的 object_id / target_id 必须来自 relevant subgraph 或完整 scene graph。**
- 如果没有场景图 → 先构建/加载
- AI2-THOR 模式 → 从 metadata 构建
- 如果接地失败 → HALT_FOR_HUMAN
- 如有歧义 → 请求人工澄清

### 新增模块

| 模块 | 职责 |
|------|------|
| `scene_graph/scene_graph_cache.py` | 场景图缓存（TTL 自动失效） |
| `scene_graph/scene_graph_availability.py` | 确保场景图就绪（cache/AI2THOR/build） |
| `scene_graph/task_relevant_subgraph.py` | 任务相关子图检索（混合规则评分） |
| `scene_graph/scene_grounding_context.py` | 场景接地上下文构建 |
| `runtime/planning_precondition.py` | 规划前置条件守卫 |
| `runtime/grounded_planning_orchestrator.py` | 接地规划编排器 |
| `schemas/scene_grounding.py` | RelevantNode / RelevantEdge / TaskRelevantSubgraph / SceneGroundingContext |

### 检索相关性评分

| 评分项 | 权重 |
|--------|------|
| 名称匹配 | +5 |
| 类别匹配（中文→AI2THOR） | +4 |
| 角色匹配（pickupable/receptacle） | +3 |
| 可见/可达 | +2 |
| 边连接（空间关系） | +2 |
| 危险物体 | -3 |

### 参考

- **ALFRED / AI2-THOR**: 交互式环境执行与目标条件检查
- **TEACh**: 任务定义语言用于家庭任务中的对象属性
- **EmbodiedRAG**: 3D 场景图检索用于具身任务
- 场景图规划: 构建场景图 → 任务/物体/几何接地 → 将语言映射到环境物体

## 后续扩展方向

### 接入 Habitat

将 `TaskGraph.steps` 翻译为 Habitat 导航和交互命令。

### 接入真实机器人

将 `TaskGraph` 和 `ExecutionReport` 作为 ROS action 规划的输入。


## 代码质量与回归检查

在项目根目录（包含 `pyproject.toml` 的 `homeplan_agent_mvp/`）执行：

```bash
pip install -e '.[dev]'
ruff check homeplan_agent
python -m pytest -q
```

普通测试默认排除需要启动 AI2-THOR 的集成测试；准备好仿真环境后可显式执行：

```bash
python -m pytest tests/test_ai2thor.py -m ai2thor -q
```

`tests/test_packaging.py` 在临时目录构建 wheel，验证提示词与样例数据随安装包发布、
测试目录不进入安装包，以及 YAML 依赖已声明。构建过程不下载依赖，也不调用 LLM。

本轮维护仅清理未使用导入、多余 f-string 标记和未使用变量命名，
补齐依赖与资源打包配置，不调整 Agent 决策、提示词、规划、安全验证或回退规则。


## AI2-THOR 场景 PDDL 序列验证

AI2-THOR 路径使用 `runtime/pddl_validator.py` 替代静态逐步属性校验。
动作语义定义在 `homeplan_agent/pddl/ai2thor-domain.pddl`，由 Unified Planning
的 PDDLReader 读取，再由 SequentialPlanValidator 按初始状态逐动作验证。
Python 适配器负责场景/策略事实、对象符号映射和技能参数转换，不重新实现动作前置条件。

验证在初始规划、计划修复后、重规划后和执行器读取最新场景后进行。
它检查空手/持物状态、抓放顺序、容器开闭及嵌套包含关系、目标容器类型、
同对象同属性的检查先后关系；危险类别、液体检查和私密区域策略编译为 PDDL 事实。
缺失场景、未知或歧义对象、未建模动作、错误 PDDL 和不可用后端均拒绝放行。
未通过验证的重规划不会返回 SUCCESS，刷新场景失败也不会使用旧状态授权执行。

安装与测试（项目根目录）：

```bash
python -m venv .venv-pddl
.venv-pddl/bin/python -m pip install -e '.[dev,ai2thor]'
.venv-pddl/bin/python -m pytest -q
.venv-pddl/bin/python -m homeplan_agent.main --task "把杯子放到水槽里" --use-ai2thor
```

仅离线验证 PDDL 可安装 `.[dev,pddl]`。未安装 pddl extra 的环境会跳过 PDDL
专用测试；实际 AI2-THOR 验证遇到缺失后端会报错，不能降级放行。
服务器已准备独立 `.venv-pddl`；原 base 环境中的 NumPy 版本保持为 2.4.4。

验证报告的 `backend` 为 `pddl`，`errors` 包含失败步骤和不成立的条件，
`validated_steps` 为成功模拟的步数，`pddl` 包含 domain/problem/plan 及对象 ID 映射。
执行报告的 `validation_report` 保存执行前验证结果。独立导出可调用：

```python
from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
report = PDDLPlanValidator().validate_task_graph(
    task_graph, scene_graph, skill_library=skills, safety_rules=rules,
    artifact_dir="homeplan_agent/outputs/pddl-check",
)
```

未提供独立的结构化 `goal_conditions` 时，报告 `goal_checked=False`，只验证序列逻辑；
不能据此声称用户目标已达成，最终目标仍由仿真中的 GraphGoalChecker 检查。
显式提供受支持的目标谓词时，PDDL 也验证终态目标。

模型边界：导航为高层宏动作，near 表示宏导航完成后的逻辑位置，不证明物理路径、
碰撞、遮挡或实际可达性；AI2-THOR 仍负责物理执行。当前保守地拒绝搬运装有其他物体的
容器，ask_human/tidy 等未建模技能不会被当作无条件成功动作。人体距离和易碎物策略
在报告中标为 unmodelled_policy，本模型不声称验证这些物理安全条件。
非 AI2-THOR 路径保留原来的静态验证器。

实现依据：
- [Unified Planning PDDLReader](https://unified-planning.readthedocs.io/en/stable/api/io/PDDLReader.html)
- [Unified Planning plan validation](https://unified-planning.readthedocs.io/en/v1.2.0/operation_modes.html)

执行前还会绑定唯一的精确对象 ID；执行过程中禁止再按名称模糊匹配替换对象。
验证器返回的 bound_task_graph 是执行器实际使用的计划，避免验证与执行对象不一致。


## 基于实际移动的导航

`simulators/grid_navigator.py` 在每次导航时读取最新 GetReachablePositions，
在四邻接网格上搜索到最近站立交互位姿的路径，再使用每次最多 0.05 米的 MoveAhead
与每次最多 5 度的 RotateLeft/RotateRight 执行。开门后的放置定位也使用同一路径。
每个运动动作都检查仿真返回值；碰撞、不可达或无进展会返回 navigate_failed，
交给现有恢复流程，不再使用 Teleport/TeleportFull 回退。

控制器默认 snapToGrid=False，让小于 0.25 米网格间距的真实移动可以生效。
GetInteractablePoses 默认限制为 standing=True、horizon=0/30，以避免默认的蹲姿或仰视位姿。
路径验证依赖当前可达点和执行中的碰撞反馈，不承诺最短时间轨迹或真实轮式机器人动力学。

第三人称轨迹演示（在项目根目录、Conda planning 环境中）：

```bash
PYTHONPATH=. python work/run_grid_navigation_demo.py
```

演示在任务开始前显式设置远端出生点，使路径绕过中岛；该初始化单独写入 summary.json。
任务执行阶段的 telemetry 记录每个动作后的真实位置，俯视小窗的青色线从这些位置绘制。
summary.json 包含移动总距离、最大单步位移和任务阶段瞬移动作数，可核对是否发生跳跃。


## 丰富厨房预设（真实可交互物体）

在 Conda `planning` 环境的项目根目录中运行：

```bash
python -m homeplan_agent.simulators.kitchen_scene_builder --preset rich --seed 42 --verify-reproducible --verify-interaction
```

该命令使用 AI2-THOR 的 InitialRandomSpawn 复制现有厨房资产，在固定种子下增加杯碗、
盘子、食材、餐具、调味瓶和锅具，并导出第三人称/俯视图、完整 metadata、场景图、
物体目录和实际数量报告到 `homeplan_agent/outputs/rich_kitchen/`。
`--verify-reproducible` 会在重置后用 1 毫米位置、0.1 度角度容差比较几何布局，并另存快照签名；`--verify-interaction` 会通过真实移动
与 PickupObject 验证一个杯子可以被抓取，然后重置恢复原始丰富布局。

用现有 Agent 加载此厨房：

```bash
python -m homeplan_agent.main --config config.rich-kitchen.yaml --task "整理台面上的餐具"
# 或在原配置上显式启用
python -m homeplan_agent.main --use-ai2thor --kitchen-preset rich --scene-seed 42 --task "找出台面上的苹果"
```

预设定义为 `homeplan_agent/data/kitchen_rich.sample.json`。`counts` 是请求的类别数量，
Unity 不保证全部生成成功；scene_setup_report.json 保存实际数量及 shortfalls。
初始化会检查新增可抓取数量和可达网格保留比例，生成失败时不会把半成品场景交给 Agent。
默认控制器不启用预设；启用后每次 reset 都会使用相同种子重新生成。

InitialRandomSpawn 会重算 objectId，因此 Agent 必须使用本次构建的实时场景图，
不能复用旧演示中的物体 ID。多件同类物体可用于测试对象消歧、偏好和整理任务。
这里增加的是已有真实资产的实例数量；厨房平面布局和资产种类保持原场景基础。

API 依据：[AI2-THOR domain randomization](https://ai2thor.allenai.org/ithor/documentation/objects/domain-randomization/)。

### 浏览器人机对话

在现有命令上加 `--human-ui browser`，打开终端打印的完整网址。对象需要确认或执行恢复需要人工输入时，页面会显示问题，可点击选项、自己填写一句话，或停止本次任务。提交后智能体继续原有的规划及校验流程。界面关闭后可重新打开同一个网址，待答问题仍会保留，直到回复或退出进程。

```bash
python -m homeplan_agent.main --task "把杯子放到水槽里" --human-ui browser
```

如果 Agent 在远程服务器运行，先在本机 SSH 连接时添加端口转发
`-L 8765:127.0.0.1:8765`，再在本机浏览器打开 Agent 打印的完整网址。
需要换端口时，同时调整 `--human-port` 和 SSH 转发端口。

### HomePlan Agent 工作台

在项目根目录启动工作台。网页提交的任务会调用正式的 Qwen、规划器、
PDDL 校验和 AI2-THOR 执行入口。会话一次运行一个任务，运行报告保存在
`homeplan_agent/outputs/studio/`。现场画面直接来自当前模拟器帧。

```bash
python -m homeplan_agent.runtime.studio_server --port 8875
```

远程使用时，通过 SSH 添加 `-L 8875:127.0.0.1:8875`，
然后在本机浏览器打开服务器打印的完整工作台网址。

## 物体清洁与液体状态的真实能力测试

在 Studio 中，可以让智能体倒空容器、清洁、装入清水，再组合导航、抓取、放置和关门。例如先说“把桌上那只脏碗里的饮料倒掉，清洁后装清水，碗留在原处”，在同一会话继续说“把刚才那只碗倒空，收进冰箱，最后把门关上”。可用性取决于当前场景中的对象和交互条件。

`clean_object`、`fill_with_water` 和 `empty_liquid` 调用 AI2-THOR 原生状态操作。执行后读取物体的清洁状态、液体类型及是否盛液，搬运后再检查终态。倒出非空容器前需要在会话中确认对象和液体种类；执行瞬间再次核对内容物。当前三个技能的粒度是模拟器对象状态；定量分装和真实水流轨迹超出其能力范围。

运行以下命令可在独立的测试会话中比较两个场景。需要已配置的 Qwen API 与可运行的 AI2-THOR。每次使用新的输出目录。测试程序只为已指定的常规测试任务回复确认，规划、验证和执行仍走项目的正常链路。

```bash
conda activate planning
run_dir=$(mktemp -d work/skill-check-XXXXXXXX)
for scene in FloorPlan1 FloorPlan2; do
  for scenario in continuous storage mismatch; do
    DISPLAY=:99 PYTHONPATH=. python tests/live_household_capabilities.py \
      --scene "$scene" --scenario "$scenario" --output "$run_dir/$scene-$scenario"
  done
done
```

每组的 `results.json` 包含输入指令、实际动作、用户确认及前后快照。逐轮目录保存规划报告和已执行任务的终态验证。任一案例未通过时，该组命令以非零状态退出。
