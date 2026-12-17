"""Live smoke for reload, Studio process restart, deliberate reset and stop."""
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from dotenv import load_dotenv

study=Path(sys.argv[1]).resolve()
load_dotenv(sys.argv[2])
workspace=study/"smoke-world"
workspace.mkdir(exist_ok=False)
memory=workspace/"memory.json"
worlds=workspace/"worlds"
token=secrets.token_urlsafe(36)
with socket.socket() as sk:
    sk.bind(("127.0.0.1",0))
    port=sk.getsockname()[1]
base=f"http://127.0.0.1:{port}/{token}/"
handle=None
observed=[]

def start_server():
    global handle
    handle=subprocess.Popen([sys.executable,"-u","-m","homeplan_agent.runtime.studio_server",
      "--port",str(port),"--runs-dir",str(worlds),"--memory-path",str(memory)],
      env={**os.environ,"HOMEPLAN_STUDIO_TOKEN":token},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return await_state(lambda state:True)

def request(path, body=None):
    content=json.dumps(body,ensure_ascii=False).encode() if body is not None else None
    with urlopen(Request(base+path,data=content,headers={"Content-Type":"application/json"}),timeout=4) as response:
        return json.load(response)

def await_state(predicate,timeout=160):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        try:
            state=request("state")
            if predicate(state):
                return state
        except OSError:
            pass
        time.sleep(.35)
    raise RuntimeError("Studio did not reach the specified state")

def interact_until(number, *, stop_it=False):
    deadline=time.monotonic()+170
    while time.monotonic()<deadline:
        state=request("state")
        pending=state.get("request") or {}
        kind=pending.get("interaction_type")
        if state["status"]=="scene_lost":
            raise RuntimeError(state["message"])
        if kind=="continuation" and state["turn"]>=number:
            return state
        options=pending.get("choices",{})
        if kind=="execution_confirmation" and stop_it:
            request("stop",{"id":state["id"]})
            observed.append({"task_cancel_requested":True})
            stop_it=False
        elif "execute" in options:
            request("reply",{"id":pending["id"],"kind":"choice","value":"execute"})
        elif kind=="clarification":
            match=[key for key,label in options.items() if any(word in label.casefold() for word in ("马克杯","mug"))]
            body={"id":pending["id"],"kind":"choice","value":match[0]} if len(match)==1 else {
                 "id":pending["id"],"kind":"text","value":"台面上的马克杯，目的地是厨房水槽。"}
            request("reply",body)
        elif pending and kind!="continuation":
            raise RuntimeError(f"Unexpected interactive stop: {pending['question']}")
        time.sleep(.35)
    raise RuntimeError("Turn did not finish in time")

def world():
    return json.loads((worlds/"active-world.json").read_text(encoding="utf-8"))

def send_text(state,text):
    return request("reply",{"id":state["request"]["id"],"kind":"text","value":text})

try:
    start_server()
    request("start",{"task":"把台面上的马克杯放到水槽里。"})
    state=interact_until(1)
    first=world()
    record=state["outcome"]["record"]
    assert record["physical_goal_verified"] and record["objects"]["source_object"],record
    observed.append({"run":first["id"],"worker_pid":first["pid"],"turn_1":record})
    assert request("state")["id"]==first["id"]
    handle.send_signal(signal.SIGINT)
    handle.wait(timeout=10)
    reattached=start_server()
    assert reattached["id"]==first["id"] and world()["pid"]==first["pid"]
    assert reattached["request"]["id"]==state["request"]["id"]
    send_text(reattached,"只观察并报告马克杯目前在什么地方，不执行任何移动。")
    query=interact_until(2)
    assert "水槽" in query["outcome"]["record"]["outcome"],query["outcome"]
    observed.append({"reattached_same_worker":True,"after_reopen":query["outcome"]["record"]})
    send_text(query,"只记住，不执行任何操作：以后我的马克杯都放水槽。")
    preference=interact_until(3)
    assert "saved"==preference["outcome"]["receipt"],preference["outcome"]
    before=memory.read_bytes()
    request("reset",{"id":first["id"]})
    await_state(lambda state:state["status"]=="idle")
    assert before==memory.read_bytes()
    request("start",{"task":"把台面上的马克杯放到水槽里。"})
    stopped=interact_until(1,stop_it=True)
    second=world()
    assert second["id"]!=first["id"] and second["pid"]!=first["pid"]
    assert request("state")["busy"]
    # Reuse of memory after reset is stronger than mere presence of its old file.
    rules=json.loads(memory.read_text(encoding="utf-8"))["users"]
    assert any(user.get("preference_rules") for user in rules.values())
    observed.append({"reset_new_world":True,"saved_preference_survived":True,
                     "stopped_without_destroying_worker":any(row.get("task_cancel_requested") for row in observed),
                     "stopped_turn":stopped["outcome"]["record"]})
    request("reset",{"id":second["id"]})
    await_state(lambda state:state["status"]=="idle")
finally:
    (workspace/"results.json").write_text(json.dumps(observed,ensure_ascii=False,indent=2),encoding="utf-8")
    if handle is not None and handle.poll() is None:
        handle.send_signal(signal.SIGINT)
        handle.wait(timeout=10)
print("Studio persistence smoke passed",flush=True)
