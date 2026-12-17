"""Append-only observation of production executor calls. No changes to plan, replies or simulator."""
from functools import wraps
from pathlib import Path
import json,time
from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor

def install(out):
    original=AI2ThorSkillExecutor.execute_plan
    serial=0
    def append(record):
        with (out/"executor-events.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(record,ensure_ascii=False)+"\n")
    @wraps(original)
    def measured(self, final_plan, *args, **kwargs):
        nonlocal serial
        serial+=1
        i=serial
        steps=final_plan.get("task_graph",{}).get("steps",[])
        append(dict(event="submitted",attempt=i,phase=getattr(self.cm,"phase",None),
                    plan=[{"id":x.get("step_id"),"skill":x.get("skill")} for x in steps],time=time.monotonic()))
        try:
            report=original(self,final_plan,*args,**kwargs)
        except Exception as exc:
            append(dict(event="exception",attempt=i,error=type(exc).__name__))
            raise
        audit=report.execution_audit or {}
        dispatched=[{"id":s.get("approved_step_id"),"skill":s.get("approved_skill"),"ok":s.get("step_success") is True}
                    for s in audit.get("steps",[]) if s.get("dispatched")]
        append(dict(event="returned",attempt=i,phase=getattr(self.cm,"phase",None),
                    status=report.status,steps=dispatched,
                    reported_steps=[{"id":s.step_id,"skill":s.skill,"ok":s.success} for s in report.step_results],
                    audited=bool(audit),success=report.goal_success,time=time.monotonic()))
        return report
    AI2ThorSkillExecutor.execute_plan=measured
