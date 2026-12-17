from pathlib import Path
p=Path(__file__).parent/"meal_live.py"
t=p.read_text()
def rep(a,b):
    global t
    assert t.count(a)==1,a
    t=t.replace(a,b)
rep('                "apple":"就近', '                "single":MEAL,\n                "apple":"就近')
rep('list(history[-4:])','list(history)')
rep('MEAL if options.level=="dinner" else PLATE','MEAL if options.level in {"dinner","single"} else "准备一碗苹果番茄配菜和一杯清水。" if options.level=="cold" else PLATE')
rep('        if options.level=="pan":','''        if options.level in {"cold","single"}:
            result = {}
        elif options.level=="pan":''')
rep('                if options.level=="dinner":\n                    memory=','                if options.level in {"cold","single","dinner"}:\n                    memory=')
rep('                    for stage,command in SIDES:', '''                    if options.level=="dinner":
                        history.append({"turn":1,"request":PLATE,"status":row.get("cooking_status"),
                                        "outcome":"双蛋同盘：" + str(row["after_cooking"]["two_cooked_on_same_plate"])})
                    for stage,command in ([("single",MEAL)] if options.level=="single" else SIDES):''')
rep('                        row["phases"].append(', '                        write(out/f"world-{stage}.json",snapshot(cm))\n                        row["phases"].append(')
rep('choices=["pan","plate-auto","plate-assisted","dinner"]','choices=["pan","plate-assisted","cold","single","dinner"]')
# Do not publish the earlier runner's recipe-specific success field as the new benchmark score.
a=t.index('                criteria=["all_knobs_off"')
b=t.index('        finally:',a)
t=t[:a]+t[b:]
rep('            row["success"]=row.get("success",False)','            row["ready"]=bool(initial["objects"])')
rep("success={row['success']}","ready={row['ready']}")
p.write_text(t)
