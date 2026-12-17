from pathlib import Path
import shutil
s=Path(__file__).resolve().parent
v=s/"variants"
def read(mode,f):return (v/mode/"homeplan_agent"/f).read_text()
def write(mode,f,t):(v/mode/"homeplan_agent"/f).write_text(t)
def copy(src,dst,f):shutil.copy2(v/src/"homeplan_agent"/f,v/dst/"homeplan_agent"/f)
for f in ("runtime/task_session.py","runtime/session_context.py","llm_agents/scene_qa.py","prompts/router.md"):
    copy("full","no_help",f)
copy("full","no_history","runtime/human_dialogue.py")
f="runtime/llm_orchestrator.py"
before=read("before",f)
full=read("full",f)
def transplant(dst,src,start,end):
    a,b=dst.index(start),dst.index(end,dst.index(start))
    return dst[:a]+src[src.index(start):src.index(end,src.index(start))]+dst[b:]
# Keep two disjoint blocks: history selection/profile routing and capability gating.
nohelp=transplant(before,full,"        contextual_command = user_command","        if _revision_task_id:")
write("no_help",f,nohelp)
nohist=transplant(full,before,"        contextual_command = user_command","        if _revision_task_id:")
write("no_history",f,nohist)
f="llm_agents/router.py"
a,b=read("before",f),read("full",f)
write("no_history",f,transplant(a,b,"    def stopped_capability","    def preference_turn"))
write("no_help",f,transplant(b,a,"    def stopped_capability","    def preference_turn"))
