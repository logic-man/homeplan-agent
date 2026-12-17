"""Same live-API plan on both scene snapshots and with its grasp removed."""
import json
from copy import deepcopy
from pathlib import Path
import sys

from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph
from homeplan_agent.schemas.task_graph import TaskGraph

root=Path(sys.argv[1])
case=root/"runs/patched-FloorPlan9-containment-replay"
load=lambda file: json.loads(file.read_text(encoding="utf-8"))
row,=load(case/"results.json")
plan=load(case/"first/plan.json")["task_graph"]
assert any(step["skill"]=="grasp" for step in plan["steps"])
without=deepcopy(plan)
without["steps"]=[step for step in without["steps"] if step["skill"]!="grasp"]
goals=[{"predicate":"object_at_target","object_id":row["source"],"target":row["destination"]},
       {"predicate":"not_holding"}]
results=[]
for name in ("before","after"):
    graph=HomeSceneGraph.model_validate(load(root/f"FloorPlan9-frozen-{name}.json")["graph"])
    for variant, sequence in (("same_live_plan",plan),("removed_grasp",without)):
        report=PDDLPlanValidator().validate_task_graph(TaskGraph.model_validate(sequence),graph,goal_conditions=goals)
        results.append({"graph":name,"plan":variant,"success":report["success"],
            "validated_steps":report.get("validated_steps"),"errors":report["errors"],"warnings":report["warnings"]})
(root/"pddl-fixed-plan.json").write_text(json.dumps({"goals":goals,"results":results,"live_plan":plan},ensure_ascii=False,indent=2),encoding="utf-8")
for result in results:
    print(result["graph"], result["plan"], result["success"], result["errors"])

