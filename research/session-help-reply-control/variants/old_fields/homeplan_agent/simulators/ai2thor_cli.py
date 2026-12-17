"""Standalone CLI for AI2-THOR operations.

Usage:
    # Build scene graph only
    python -m homeplan_agent.simulators.ai2thor_cli \\
        --scene-id FloorPlan1 \\
        --build-scene-graph-only \\
        --scene-graph-output homeplan_agent/outputs/ai2thor_scene_graph.json

    # Execute a plan against AI2-THOR
    python -m homeplan_agent.simulators.ai2thor_cli \\
        --scene-id FloorPlan1 \\
        --task "把杯子放到水槽里" \\
        --plan homeplan_agent/outputs/final_plan.json \\
        --output homeplan_agent/outputs/ai2thor_execution_report.json \\
        --scene-graph-output homeplan_agent/outputs/ai2thor_scene_graph.json
"""

from __future__ import annotations

import argparse
import sys

from homeplan_agent.runtime.io_utils import load_json, save_json
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
from homeplan_agent.simulators.ai2thor_scene_graph_builder import AI2ThorSceneGraphBuilder
from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor


def main():
    parser = argparse.ArgumentParser(description="AI2-THOR Headless Integration CLI")
    parser.add_argument("--scene-id", type=str, default="FloorPlan1", help="AI2-THOR scene ID")
    parser.add_argument("--task", type=str, default="", help="User task description")
    parser.add_argument("--plan", type=str, default="", help="Path to final_plan.json")
    parser.add_argument("--output", type=str, default="homeplan_agent/outputs/ai2thor_execution_report.json")
    parser.add_argument("--scene-graph-output", type=str, default="homeplan_agent/outputs/ai2thor_scene_graph.json")
    parser.add_argument("--build-scene-graph-only", action="store_true", default=False)
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--visibility-distance", type=float, default=1.5)

    args = parser.parse_args()

    cm = AI2ThorControllerManager(
        scene=args.scene_id,
        headless=args.headless,
        visibility_distance=args.visibility_distance,
    )

    try:
        builder = AI2ThorSceneGraphBuilder(cm)

        if args.build_scene_graph_only:
            print(f"[AI2Thor] Building scene graph for {args.scene_id}...")
            graph = builder.build(args.scene_id)
            graph.to_json_file(args.scene_graph_output)
            print(f"[AI2Thor] Scene graph saved to {args.scene_graph_output}")
            print(f"[AI2Thor] nodes={len(graph.nodes)}, edges={len(graph.edges)}")
            for node in graph.nodes:
                print(f"  [{node.node_type}] {node.node_id} name={node.name}")
            return

        if not args.plan:
            print("[AI2Thor] No plan provided. Use --plan to specify final_plan.json, or --build-scene-graph-only.")
            sys.exit(1)

        plan = load_json(args.plan)

        executor = AI2ThorSkillExecutor(cm, builder, args.scene_id)
        report = executor.execute_plan(plan)

        print(f"[AI2Thor] scene={args.scene_id}")
        print(f"[AI2Thor] status={report.status}")
        print(f"[AI2Thor] success={report.success}")
        print(f"[AI2Thor] goal_success={report.goal_success}")
        print(f"[AI2Thor] steps={report.executed_steps}/{report.total_steps}")

        if report.failed_step_id:
            print(f"[AI2Thor] failed_step={report.failed_step_id} reason={report.failure_reason}")

        if report.goal_check_report:
            gr = report.goal_check_report
            print(f"[GoalChecker] task_success={gr.get('task_success')}")
            print(f"[GoalChecker] satisfied={len(gr.get('satisfied_goals', []))} unsatisfied={len(gr.get('unsatisfied_goals', []))}")

        # Save final scene graph
        if executor.current_graph:
            executor.current_graph.to_json_file(args.scene_graph_output)
            report.final_scene_graph_path = args.scene_graph_output
            print(f"[AI2Thor] Scene graph saved to {args.scene_graph_output}")

        # Save report
        save_json(report.model_dump(), args.output)
        print(f"[AI2Thor] Execution report saved to {args.output}")

    finally:
        cm.stop()


if __name__ == "__main__":
    main()
