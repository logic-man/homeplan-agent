from pathlib import Path
p=Path("homeplan_agent/llm_agents/scene_qa.py")
t=p.read_text()
a='(("openable", "opened", "打开"), ("toggleable", "toggled", "启动"))'
assert t.count(a)==1
t=t.replace(a,'(("openable", "opened", "打开"), ("toggleable", "toggled", "启动"),\n                                                 ("can_fill_with_liquid", "contains_liquid", "装有液体"),\n                                                 ("dirtyable", "dirty", "脏污"), ("pickupable", "held", "手持"))')
t=t.replace('                if "visible" in props:', '''                if props.get("contains_liquid") is True and props.get("fill_liquid"):
                    info += f"，液体种类={props['fill_liquid']}"
                if props.get("parent_receptacles"):
                    info += "，所在容器=" + "、".join(props["parent_receptacles"])
                if "visible" in props:''')
t=t.replace("不要输出推理过程。","当用户改成询问现场状态时，直接给出该物体的观测值；不要复述问句。")
p.write_text(t)
