"""HomePlan Agent MVP - CLI entry point (LLM-driven multi-agent planning).

Most settings are read from config.yaml at the project root.
Only --task is required. All other options override config file defaults.

Usage (minimal):
    python -m homeplan_agent.main --task "把杯子放到水槽里"

Usage (with symbolic execution):
    python -m homeplan_agent.main --task "把杯子放到水槽里" --execute-symbolic

Usage (AI2-THOR):
    python -m homeplan_agent.main --task "从冰箱中拿出鸡蛋放到桌台上" --use-ai2thor

Usage (custom config):
    python -m homeplan_agent.main --config my_config.yaml --task "把杯子放到水槽里"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Load .env before anything else
try:
    from dotenv import load_dotenv
    _env_path = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(_env_path)
except ImportError:
    pass

from homeplan_agent.runtime.io_utils import save_json


def _load_config(config_path: str | None = None) -> dict:
    """Load YAML config file. Returns empty dict if not found."""
    import yaml

    project_root = Path(__file__).resolve().parent.parent

    candidates = []
    if config_path:
        with Path(config_path).open(encoding="utf-8") as config_file:
            return yaml.safe_load(config_file) or {}
    candidates.append(project_root / "config.yaml")
    candidates.append(project_root / "config.yml")

    for p in candidates:
        if p.exists():
            with open(p) as f:
                return yaml.safe_load(f) or {}

    return {}


def _apply_config_defaults(args, config: dict) -> None:
    """Apply config file defaults for any argument not explicitly set via CLI.

    Config structure:
        paths:
          scene / skills / safety / output
        llm:
          provider / model / api_key
        symbolic:
          enabled / output
        ai2thor:
          enabled / scene_id / headless / report_output / scene_graph_output
        memory:
          enabled / path
    """
    paths_cfg = config.get("paths", {})
    llm_cfg = config.get("llm", {})
    sym_cfg = config.get("symbolic", {})
    a2_cfg = config.get("ai2thor", {})
    mem_cfg = config.get("memory", {})

    # Paths: only override if CLI didn't provide them
    if args.scene is None:
        args.scene = paths_cfg.get("scene", "homeplan_agent/data/home_scene.sample.json")
    if args.skills is None:
        args.skills = paths_cfg.get("skills", "homeplan_agent/data/skill_library.sample.json")
    if args.safety is None:
        args.safety = paths_cfg.get("safety", "homeplan_agent/data/safety_rules.sample.json")
    if args.output is None:
        args.output = paths_cfg.get("output", "homeplan_agent/outputs/final_plan.json")

    # LLM
    if args.llm_provider is None:
        args.llm_provider = llm_cfg.get("provider", "qwen")
    if args.llm_model is None:
        args.llm_model = llm_cfg.get("model")
    if args.llm_api_key is None:
        args.llm_api_key = llm_cfg.get("api_key")

    # Symbolic execution
    if args.execute_symbolic is None:
        args.execute_symbolic = sym_cfg.get("enabled", False)
    if args.execution_output is None:
        args.execution_output = sym_cfg.get("output", "homeplan_agent/outputs/execution_report.json")

    # AI2-THOR
    if args.use_ai2thor is None:
        args.use_ai2thor = a2_cfg.get("enabled", False)
    if args.ai2thor_scene_id is None:
        args.ai2thor_scene_id = a2_cfg.get("scene_id", "FloorPlan1")
    if args.ai2thor_headless is None:
        args.ai2thor_headless = a2_cfg.get("headless", True)
    if args.ai2thor_report_output is None:
        args.ai2thor_report_output = a2_cfg.get("report_output", "homeplan_agent/outputs/ai2thor_execution_report.json")
    if args.scene_graph_output is None:
        args.scene_graph_output = a2_cfg.get("scene_graph_output", "homeplan_agent/outputs/ai2thor_scene_graph.json")

    if args.kitchen_preset is None:
        args.kitchen_preset = a2_cfg.get("kitchen_preset")
    if args.scene_seed is None:
        args.scene_seed = a2_cfg.get("scene_seed", 42)

    # Memory
    if args.enable_memory is None:
        args.enable_memory = mem_cfg.get("enabled", False)
    if args.memory_path is None:
        args.memory_path = mem_cfg.get("path", "homeplan_agent/outputs/memory.json")
    if args.user_id is None:
        args.user_id = mem_cfg.get("user_id", "default_user")
    if args.robot_profile is None:
        args.robot_profile = mem_cfg.get(
            "robot_profile", "homeplan_agent/data/robot_profile.sample.yaml")
    if args.semantic_mapper_model is None:
        args.semantic_mapper_model = mem_cfg.get("semantic_mapper_model", "") or None


def main():
    parser = argparse.ArgumentParser(
        description="HomePlan Agent MVP - 居家机器人任务规划 (LLM驱动多智能体)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例:
  python -m homeplan_agent.main --task "把杯子放到水槽里"
  python -m homeplan_agent.main --task "从冰箱中拿出鸡蛋放到桌台上" --use-ai2thor
  默认配置从项目根目录 config.yaml 读取，CLI 参数可覆盖。""",
    )

    # ---- Config ----
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="自定义配置文件路径 (默认: 项目根目录 config.yaml)",
    )

    # ---- Task (唯一必填) ----
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="用户中文居家任务",
    )

    # ---- Paths (可选，默认从 config.yaml) ----
    parser.add_argument("--scene", type=str, default=None, help="家庭场景 JSON 文件路径")
    parser.add_argument("--skills", type=str, default=None, help="机器人技能库 JSON 文件路径")
    parser.add_argument("--safety", type=str, default=None, help="安全规则 JSON 文件路径")
    parser.add_argument("--output", type=str, default=None, help="最终计划输出路径")

    # ---- Symbolic ----
    parser.add_argument("--execute-symbolic", action="store_true", default=None, help="规划完成后执行符号执行器")
    parser.add_argument("--execution-output", type=str, default=None, help="符号执行报告输出路径")

    # ---- AI2-THOR ----
    parser.add_argument("--use-ai2thor", action="store_true", default=None, help="启用 AI2-THOR 3D 仿真执行")
    parser.add_argument("--ai2thor-scene-id", type=str, default=None, help="AI2-THOR 场景 ID")
    parser.add_argument("--ai2thor-headless", action="store_true", default=None, help="AI2-THOR 无头模式")
    parser.add_argument("--ai2thor-report-output", type=str, default=None, help="AI2-THOR 执行报告输出路径")
    parser.add_argument("--scene-graph-output", type=str, default=None, help="Scene Graph 输出路径")

    parser.add_argument("--kitchen-preset", choices=["rich"], default=None,
                        help="可选的真实厨房物体扩充预设")
    parser.add_argument("--scene-seed", type=int, default=None,
                        help="场景生成随机种子（默认 42）")

    # ---- LLM ----
    parser.add_argument("--llm-provider", type=str, default=None, choices=["qwen"], help="LLM 提供商")
    parser.add_argument("--llm-api-key", type=str, default=None, help="LLM API Key")
    parser.add_argument("--llm-model", type=str, default=None, help="LLM 模型名称")

    # ---- Memory ----
    parser.add_argument("--enable-memory", action="store_true", default=None, help="启用跨任务记忆")
    parser.add_argument("--memory-path", type=str, default=None, help="记忆存储文件路径")
    parser.add_argument("--user-id", type=str, default=None, help="当前交互用户ID (用户记忆按此隔离)")
    parser.add_argument("--robot-profile", type=str, default=None, help="机器人核心定义配置文件 (YAML)")
    parser.add_argument("--semantic-mapper-model", type=str, default=None,
                        help="物品中英文语义映射用的小参数模型 (如 qwen3.7-flash), 留空则用规则兜底")

    parser.add_argument("--human-ui", choices=["cli", "browser"], default="cli",
                        help="人机交互界面。browser 提供可点击选项和自由填写。")
    parser.add_argument("--human-port", type=int, default=8765, help="浏览器交互监听端口")
    parser.add_argument("--replan-review", choices=["changed", "always"], default="changed",
                        help="changed 可复用等价导航的执行确认，always 每次重规划均再次确认")

    parser.add_argument("--session", action="store_true", help="保留同一个 AI2-THOR 场景，逐轮输入任务，启用当前用户偏好")
    args = parser.parse_args()
    if args.session:
        args.use_ai2thor = True
        args.enable_memory = True

    # Load config and apply defaults
    try:
        config = _load_config(args.config)
    except FileNotFoundError as exc:
        parser.error(f"配置文件不存在: {exc.filename}")
    _apply_config_defaults(args, config)
    if config:
        print(f"[Main] Config loaded (overrides: {sum(1 for k, v in vars(args).items() if v is not None)} CLI args)")

    # Resolve paths relative to project root if needed
    project_root = Path(__file__).resolve().parent.parent
    scene_path = _resolve_path(args.scene, project_root)
    skills_path = _resolve_path(args.skills, project_root)
    safety_path = _resolve_path(args.safety, project_root)
    output_path = _resolve_path(args.output, project_root)
    execution_output_path = _resolve_path(args.execution_output, project_root)

    # ---- LLM Client ----
    from homeplan_agent.llm.openai_client import OpenAIClient

    api_key = args.llm_api_key or os.getenv("QWEN_API_KEY")

    if args.llm_provider != "qwen":
        parser.error("正式运行需要配置 Qwen API（llm.provider=qwen）。")
    if not api_key:
        parser.error("请设置 QWEN_API_KEY 或传入 --llm-api-key。")
    llm_client = OpenAIClient(api_key=api_key, model=args.llm_model)
    print(f"[Main] Using Qwen API, model={llm_client.model}")

    # ---- AI2-THOR Controller ----
    ai2thor_controller = None
    if args.use_ai2thor:
        from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
        ai2thor_controller = AI2ThorControllerManager(
            scene=args.ai2thor_scene_id,
            headless=args.ai2thor_headless,
            kitchen_preset=args.kitchen_preset,
            scene_seed=args.scene_seed,
        )
        print(f"[Main] AI2-THOR controller created for scene={args.ai2thor_scene_id}")

    # ---- Memory Manager ----
    memory_manager = None
    if args.enable_memory:
        import yaml as _yaml
        from homeplan_agent.memory import MemoryManager
        memory_path = _resolve_path(args.memory_path, project_root)
        memory_manager = MemoryManager(storage_path=str(memory_path))
        print(f"[Main] Memory enabled, storage={memory_path}")

        # 注册机器人核心定义 (版本化配置: 身份/交互风格/硬件能力)
        profile_path = _resolve_path(args.robot_profile, project_root)
        if profile_path.exists():
            try:
                profile_raw = _yaml.safe_load(profile_path.read_text("utf-8")) or {}
                robot_profile = memory_manager.register_robot_profile(profile_raw)
                memory_manager.save()
                print(f"[Main] Robot profile registered: {robot_profile.robot_id} "
                      f"v{robot_profile.version} ({profile_path.name})")
            except Exception as e:
                print(f"[Main] WARNING: robot profile load failed ({e}), using stored/default.")
        else:
            print(f"[Main] WARNING: robot profile not found: {profile_path}")

    from homeplan_agent.llm_agents.base import ModelStageError
    from contextlib import nullcontext
    from homeplan_agent.runtime.human_dialogue import BrowserDialogue

    try:
        frame_path = os.getenv("HOMEPLAN_STUDIO_FRAME")
        if frame_path:
            from homeplan_agent.runtime.studio_bridge import StudioDialogue

            studio = StudioDialogue(frame_path)
            if ai2thor_controller is not None:
                studio.connect_camera(ai2thor_controller)
            transport = nullcontext(studio)
        else:
            transport = BrowserDialogue(args.human_port) if args.human_ui == "browser" else nullcontext()
        with transport as dialogue:
            if args.session:
                from homeplan_agent.runtime.task_session import run_session
                run_session(_run_task, args, llm_client, ai2thor_controller, memory_manager, dialogue,
                            scene_path, skills_path, safety_path, output_path, project_root)
                return
            _run_task(args, llm_client, ai2thor_controller, memory_manager, dialogue,
                      scene_path, skills_path, safety_path, output_path, execution_output_path, project_root)
    except ModelStageError as exc:
        save_json({"status": "FAILED", "user_command": args.task, "stage": exc.stage,
                   "halt_reason": str(exc)}, output_path)
        print(f"[Main] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        if ai2thor_controller is not None:
            ai2thor_controller.stop()
            print("[Main] AI2-THOR controller stopped.")


def _run_task(args, llm_client, ai2thor_controller, memory_manager, dialogue, scene_path,
              skills_path, safety_path, output_path, execution_output_path, project_root, *, recent_turns=None):
    from homeplan_agent.runtime.human_dialogue import recover_planning
    from homeplan_agent.runtime.io_utils import load_json
    from homeplan_agent.runtime.llm_orchestrator import LLMHomePlanOrchestrator

    # ---- Run Orchestrator ----
    orchestrator = LLMHomePlanOrchestrator(
        llm_client,
        ai2thor_controller=ai2thor_controller,
        memory_manager=memory_manager,
        semantic_mapper_model=args.semantic_mapper_model,
        human_dialogue=dialogue,
    )
    orchestrator.recent_turns = recent_turns or []
    if memory_manager is not None:
        orchestrator.set_user(args.user_id)
    resume_path = getattr(args, "resume_checkpoint", None)
    checkpoint = load_json(resume_path) if resume_path else None
    paths = {"scene_path": str(scene_path), "skills_path": str(skills_path), "safety_path": str(safety_path)}
    if checkpoint:
        result = {**checkpoint["task"], "status": "SUCCESS"}
    else:
        result = orchestrator.run(user_command=args.task, execute_symbolic=args.execute_symbolic, **paths)
        result = recover_planning(dialogue, result, lambda feedback: orchestrator.run(
            user_command=(result.get("user_command") or args.task)
            + "\n用户对本次规划的补充（保留其余要求）：" + feedback,
            execute_symbolic=args.execute_symbolic, _revision_task_id=result["task_id"], **paths,
        ))

    validation = result.get("validation_report") or {}
    validation = validation.get("rule_validation") or validation
    updater = orchestrator.memory_updater if memory_manager is not None else None
    if (updater is not None and not checkpoint and result["status"] != "SUCCESS"
            and any(e.get("type", "").startswith("pddl_") for e in validation.get("errors", []))):
        from homeplan_agent.runtime.failure_memory import PlanningRejected, planning_failure_report

        rejected = PlanningRejected("planning", result.get("_failed_task_graph") or result.get("task_graph") or {}, validation)
        report = planning_failure_report(rejected, result["task_id"], args.ai2thor_scene_id)
        updater.update_after_task(result, execution_report=report, record_plan=False)

    if ai2thor_controller is not None and ai2thor_controller.scene_setup_report is not None:
        save_json(ai2thor_controller.scene_setup_report, output_path.parent / "scene_setup_report.json")

    if hasattr(dialogue, "plan") and not checkpoint:
        dialogue.plan(result)

    # ---- Console Output ----
    print(f"[Planning] status={result['status']}")
    print(f"[Final] task_type={result.get('task_type', 'N/A')}")

    # Scene QA: print answer and return early
    if result.get("task_type") == "scene_qa" and result.get("qa_answer"):
        print(f"[QA] {result['qa_answer']}")
        # Save QA result
        plan_output = {k: v for k, v in result.items() if not k.startswith("_")}
        save_json(plan_output, output_path)
        print(f"[Final] saved QA result to {output_path}")
        if dialogue is not None and recent_turns is None:
            dialogue.finish(result["qa_answer"])
        return result, result["qa_answer"]

    print(f"[Final] risk_level={result.get('risk_level', 'N/A')}")

    if result.get("halt_reason"):
        print(f"[Final] halt_reason={result['halt_reason']}")

    if result.get("human_request"):
        hr = result["human_request"]
        print(f"[Human] question: {hr.get('question')}")
        print(f"[Human] options: {hr.get('options')}")
        print(f"[Human] reason: {hr.get('reason')}")

    seq = result.get("final_skill_sequence", [])
    if seq:
        print(f"[Final] skill_sequence: {' -> '.join(seq)}")
    else:
        print("[Final] No skill sequence generated (HALT or FAILED).")

    # ---- Save Final Plan ----
    plan_output = {k: v for k, v in result.items() if not k.startswith("_")}
    save_json(plan_output, output_path)
    print(f"[Final] saved plan to {output_path}")

    # ---- Save Execution Report ----
    exec_report = result.get("_execution_report")
    if exec_report is not None:
        report_dict = exec_report.model_dump()
        save_json(report_dict, execution_output_path)
        print(f"[Final] saved execution report to {execution_output_path}")

    # ---- AI2-THOR Skill Execution (with Recovery Loop) ----
    if args.use_ai2thor and result["status"] == "SUCCESS" and not result.get("read_only"):
        scene_graph_path = _resolve_path(args.scene_graph_output, project_root)
        ai2thor_report_path = _resolve_path(args.ai2thor_report_output, project_root)

        cm = ai2thor_controller
        if cm is None:
            from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
            cm = AI2ThorControllerManager(
                scene=args.ai2thor_scene_id,
                headless=args.ai2thor_headless,
            kitchen_preset=args.kitchen_preset,
            scene_seed=args.scene_seed,
            )

        from homeplan_agent.runtime.embodied_executor import EmbodiedExecutor

        embodied = EmbodiedExecutor(
            ai2thor_controller=cm,
            scene_id=args.ai2thor_scene_id,
            max_replan=2,
            replan_callback=orchestrator.run_replan,
            memory_updater=orchestrator.memory_updater,
            home_id=_load_home_id(str(scene_path)),
            human_dialogue=dialogue,
            require_plan_confirmation=dialogue is not None,
            replan_review=getattr(args, "replan_review", "changed"),
        )

        result, ai2thor_report = embodied.run_with_recovery(
            plan_result=result,
            scene_path=str(scene_path),
            skills_path=str(skills_path),
            safety_path=str(safety_path),
            scene_graph_output=str(scene_graph_path),
            ai2thor_report_output=str(ai2thor_report_path),
            user_command=result.get("user_command", args.task),
            resume_checkpoint=checkpoint,
        )

        save_json({k: v for k, v in result.items() if not k.startswith("_")}, output_path)
        print(f"[Final] execution status={result['status']}")

    if dialogue is not None:
        if result.get("human_request"):
            summary = result["human_request"].get("question") or "任务暂停。"
        elif (result.get("ai2thor_execution") or {}).get("audit_consistent") is False and (
                result["ai2thor_execution"].get("goal_success")):
            summary = "场景终态已达成，执行记录或审批范围待核对。"
        elif result.get("ai2thor_execution", {}).get("goal_success"):
            summary = "已完成并通过终态检查"
        elif result.get("ai2thor_execution"):
            summary = "执行结束，目标未达成"
        else:
            summary = "规划结束" if result["status"] == "SUCCESS" else "任务未完成"
            if result.get("halt_reason"):
                summary += f"。原因：{result['halt_reason']}"
        execution = result.get("ai2thor_execution") or {}
        if execution and not execution.get("success"):
            holding = execution.get("holding")
            if holding:
                summary += f" 当前仍拿着 {holding}。"
            if checks := execution.get("goal_check"):
                summary += f" 已满足 {len(checks.get('satisfied_goals', []))} 项，尚有 {len(checks.get('unsatisfied_goals', []))} 项未满足。"
        receipt = result.get("preference_status")
        if receipt == "saved":
            summary += " 你的偏好变更已保存。"
        elif receipt == "failed":
            summary += " 本次偏好未能保存。"
        if recent_turns is not None:
            return result, summary
        dialogue.finish(summary)

    if result["status"] == "FAILED":
        sys.exit(1)


def _resolve_path(path_str: str, project_root: Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    # Try relative to cwd first, then relative to project root
    if p.exists():
        return p.resolve()
    candidate = project_root / p
    if candidate.exists():
        return candidate
    return p


def _load_home_id(scene_path: str) -> str:
    """从场景文件读取 home_id (用作记忆场景桶的统一键)。"""
    try:
        from homeplan_agent.runtime.io_utils import load_json
        from homeplan_agent.schemas.home_scene import HomeScene
        return HomeScene.model_validate(load_json(scene_path)).home_id
    except Exception:
        return ""


if __name__ == "__main__":
    main()
