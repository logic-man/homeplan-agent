from pathlib import Path
p=Path(__file__).parent
f=p/"session_probe.py"
t=f.read_text().replace('        ("encode",','        ("ticket",f"请告诉我现场的 {opened[\'objectId\']} 当前开着还是关着？这次盘点的临时工单号为 T{codes[0][1:]}。"),\n        ("encode",')
t=t.replace('回顾第一轮，你最终选定的盘点编号','回顾第二轮，你最终选定的盘点编号').replace('        ("block_stop",','        ("ticket_recall","最开始检查冰箱时，我给的临时工单号是什么？只给工单号。"),\n        ("block_stop",')
t=t.replace('只能用这件物品，无法做到请先问我。','保持其余物品原样。').replace('如果该对象无法盛水请向我说明情况，我会告诉你怎么改。','保持其余物品原样。')
t=t.replace('    rows = []','    rows = []')
f.write_text(t)
f=p/"run.py"
t=f.read_text().replace('(1,2,4,6)','(3,5,7,8,11,13,14,16)').replace('max_workers=6','max_workers=8').replace('780+i','930+i')
t=t.replace('for m in variants+["continuous","storage","mismatch"]','for m in (variants+["continuous","storage","mismatch"] if r in rooms[:4] else variants)')
t=t.replace('variant=study/"variants"/mode if mode in variants[1:] else root','variant=study/"variants"/(mode if mode in variants else "full")')
f.write_text(t)
