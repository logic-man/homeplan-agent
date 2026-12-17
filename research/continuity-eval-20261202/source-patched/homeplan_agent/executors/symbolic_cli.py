"""Standalone CLI for symbolic execution of an existing final_plan.json.

Usage:
    python -m homeplan_agent.executors.symbolic_cli \\
        --plan homeplan_agent/outputs/final_plan.json \\
        --scene homeplan_agent/data/home_scene.sample.json \\
        --output homeplan_agent/outputs/execution_report.json
"""

from __future__ import annotations

import argparse

from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.executors.symbolic_executor import SymbolicExecutor
from homeplan_agent.agents.execution_monitor_agent import ExecutionMonitorAgent
from homeplan_agent.runtime.io_utils import load_json, save_json


def main():
    parser = argparse.ArgumentParser(
        description="Symbolic Executor - 对已有 final_plan.json 进行符号执行"
    )
    parser.add_argument(
        "--plan",
        type=str,
        required=True,
        help="final_plan.json 文件路径",
    )
    parser.add_argument(
        "--scene",
        type=str,
        required=True,
        help="家庭场景 JSON 文件路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="homeplan_agent/outputs/execution_report.json",
        help="执行报告输出路径",
    )

    args = parser.parse_args()

    # Load inputs
    plan = load_json(args.plan)
    scene_raw = load_json(args.scene)
    scene = HomeScene.model_validate(scene_raw)

    # Execute
    executor = SymbolicExecutor(scene)
    report = executor.execute_plan(plan)

    # Console output
    print(f"[SymbolicExecutor] executed {report.executed_steps}/{report.total_steps} steps")
    print(f"[SymbolicExecutor] success={report.success}")
    print(f"[GoalChecker] goal_success={report.goal_success}")
    print(f"[SymbolicExecutor] status={report.status}")

    if report.failed_step_id:
        print(f"[SymbolicExecutor] failed_step_id={report.failed_step_id}")
        print(f"[SymbolicExecutor] failure_reason={report.failure_reason}")

    if report.recommended_recovery:
        print(f"[SymbolicExecutor] recommended_recovery={report.recommended_recovery}")

    # Run execution monitor
    monitor = ExecutionMonitorAgent()
    monitor_msg = monitor.run(report)
    print(f"[ExecutionMonitor] status={monitor_msg.status}")
    print(f"[ExecutionMonitor] context={monitor_msg.current_context}")

    # Save report
    report_dict = report.model_dump()
    save_json(report_dict, args.output)
    print(f"[Final] saved execution report to {args.output}")


if __name__ == "__main__":
    main()
