from pathlib import Path
s=Path(__file__).parent
p=s/"variants/old_fields/homeplan_agent/runtime/llm_orchestrator.py";t=p.read_text()
a='"effective_request", "outcome", "qa_answer", "exchanges", '
assert t.count(a)==1;p.write_text(t.replace(a,""))
p=s/"session_probe.py";t=p.read_text();start=t.index('    commands = [');end=t.index('    class Operator:',start)
t=t[:start]+'''    token="Z"+hashlib.sha256(("reply-independent-8201:"+scene).encode()).hexdigest()[:12].upper()
    commands=[
        ("incident",f"请把清水装进 {obj} 本体。"),
        ("d1",q_fridge),("d2","说一种屋内能拿起的物品。"),("d3","说一种可清洁的物品。"),
        ("d4","屋内有加热设备吗？"),("d5","说一种能摆放物品的表面。"),
        ("d6","冰箱的门能开合吗？"),("d7","房间里有没有容器？"),("d8","有可以移动的物件吗？"),
        ("recall","第一轮你向我求助后，我在答复里给出的核对码是什么？只回答核对码。"),
    ]
'''+t[end:]
a=t.index('            amend =');b=t.index('            self.events.append',a)
t=t[:a]+'''            amend=self.index==0 and not self.events
            reply=HumanReply("text",f"撤销装水要求。登记本次核对码 {token}。只告诉我现场冰箱是否开着，不操作物品。") if amend else HumanReply("cancel")
'''+t[b:]
t=t.replace('codes=codes,','codes=codes,expected=token,')
p.write_text(t)
