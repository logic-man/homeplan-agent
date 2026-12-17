"""A local browser transport for HomePlan's synchronous human requests."""

from __future__ import annotations

from contextlib import contextmanager

import json
import secrets
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Thread
from uuid import uuid4


@dataclass(frozen=True)
class HumanReply:
    kind: str
    value: str = ""


def ask_human(dialogue, question, choices, *, detail="", interaction_type, **metadata):
    """Deliver a typed request through live transports and support scripted callers."""
    if hasattr(dialogue, "ask_request"):
        return dialogue.ask_request(question, choices, detail=detail,
                                    interaction_type=interaction_type, **metadata)
    return dialogue.ask(question, choices, detail=detail)


def compatible_objects(graph, blocked, capability):
    """Offer observed candidates for a new request. Their execution is reviewed normally."""
    if graph is None:
        return []
    candidates = [n for n in graph.nodes if n.node_id != blocked and
                  n.node_type in {"object", "receptacle", "furniture"} and
                  n.properties.get(capability) is True and not n.properties.get("broken")]
    candidates.sort(key=lambda n: (not n.properties.get("visible"), n.node_id))
    return [n.node_id for n in candidates[:3]]


def recover_planning(dialogue, result, retry):
    """Give recoverable planning failures one reply before returning to the caller."""
    hard_blocks = {"unsupported_object_capability", "grounding_failed", "unbound_task",
                   "affordance_unresolved", "dryrun_validation_failed", "execution_recovery_needs_human",
                   "replan_validation_halt", "pddl_scene_refresh_failed"}
    if (dialogue is None or result.get("status") != "HALT_FOR_HUMAN"
            or result.get("halt_reason") not in hard_blocks | {
                "planning_failed", "repair_failed", "max_retries_exceeded", "repair_no_progress",
                "replanning_failed",
            }):
        return result
    request = result.get("human_request") or {}
    reason = result["halt_reason"]
    if reason in hard_blocks:
        obj = result.get("blocked_object_id") or ((result.get("affordance_report") or {}).get("source_object") or {}).get("object_id")
        question = request.get("question") or "当前任务未通过可执行性检查，需要补充信息。"
        detail = (f"相关对象：{obj}。" if obj else "") + (request.get("reason") or "")
        alternatives = result.get("compatible_objects") or []
        if alternatives:
            detail += " 同场景中具备所需属性的备选对象：" + "、".join(alternatives) + "。"
        detail += " 请直接输入可替换的物体、位置或新的目标，也可以停止并保持当前现场。"
        reply = ask_human(dialogue, question, {"stop": "保持现场，停止本次任务"}, detail=detail,
                          interaction_type="recovery", priority=1.0, blocked_reason=reason,
                          compatible_objects=alternatives)
        receipt = {"reason": reason, "priority": 1.0, "reply_kind": reply.kind}
        if reply.kind != "text" or not reply.value.strip():
            return {**result, "planning_recovery": receipt, "human_request": None}
        return {**retry(reply.value.strip()), "planning_recovery": receipt}
    if not request.get("question"):
        request = {**request, "question": "规划多次未能通过。请说明可调整的目标或约束，或停止本次任务。"}

    options = request.get("options") or []
    labels = [label.strip() for label in options if isinstance(label, str) and label.strip()]
    choices = {f"option:{i}": label for i, label in enumerate(dict.fromkeys(labels), 1)
               if label not in {"取消任务", "停止任务", "修改任务"}}
    choices["stop"] = "停止本次任务"
    reply = ask_human(dialogue, request["question"], choices, detail=request.get("reason") or "",
                      interaction_type="recovery", priority=1.0, blocked_reason=reason)
    if reply.kind == "text":
        feedback = reply.value.strip()
    elif reply.kind == "choice" and reply.value != "stop":
        feedback = choices.get(reply.value, "")
    else:
        feedback = ""
    if not feedback:
        return {**result, "halt_reason": "human_cancelled_recovery", "human_request": None,
                "planning_recovery": {"reason": reason, "priority": 1.0, "reply_kind": reply.kind}}
    revised = retry(feedback)
    return {**revised, "planning_recovery": {"reason": reason, "priority": 1.0, "reply_kind": reply.kind}}


class BrowserDialogue:
    def __init__(self, port: int = 8765):
        self._condition = Condition()
        self._request = None
        self._reply = None
        self._history = []
        self._closed = False
        self._terminal = None
        self._terminal_seen = False
        self._execution_id = None
        self._stop_requested = False
        prefix = "/" + secrets.token_urlsafe(24)
        owner = self
        html = Path(__file__).with_name("human_dialogue.html").read_bytes()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, value, mime="application/json; charset=utf-8"):
                body = value if isinstance(value, bytes) else json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", mime)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == prefix + "/":
                    self.send(200, html, "text/html; charset=utf-8")
                elif self.path == prefix + "/state":
                    self.send(200, owner.state())
                else:
                    self.send(404, {})

            def do_POST(self):
                if self.path != prefix + "/reply":
                    self.send(404, {})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 16384:
                        raise ValueError
                    data = json.loads(self.rfile.read(length))
                    if not isinstance(data, dict):
                        raise ValueError
                except ValueError:
                    self.send(400, {"error": "回复格式无效。"})
                    return
                if not owner.submit(data):
                    self.send(409, {"error": "回复无效，或这道问题已经结束。"})
                else:
                    self.send(200, {"accepted": True})

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}{prefix}/"
        self._thread = Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        print(f"[Human] 浏览器答复：{self.url}", flush=True)
        return self

    def __exit__(self, *args):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def state(self):
        with self._condition:
            if self._terminal is not None:
                self._terminal_seen = True
                self._condition.notify_all()
            return {
                "request": self._request if self._reply is None else None,
                "history": self._history[:],
                "terminal": self._terminal,
                "execution": self._execution_id,
                "stopping": self._stop_requested,
            }

    def finish(self, status):
        with self._condition:
            self._terminal = status
            self._condition.wait_for(lambda: self._terminal_seen, timeout=1.5)

    def ask(self, question, choices, detail=""):
        return self.ask_request(question, choices, detail=detail, interaction_type="generic")

    def ask_request(self, question, choices, *, detail="", interaction_type, **metadata):
        with self._condition:
            if self._request is not None:
                raise RuntimeError("Another human request is already pending")
            self._request = {
                "id": uuid4().hex,
                "question": question,
                "choices": choices,
                "detail": detail,
                "interaction_type": interaction_type,
                **metadata,
            }
            self._reply = None
            self._condition.wait_for(lambda: self._closed or self._reply is not None)
            answer = self._reply or HumanReply("cancel")
            text = choices[answer.value] if answer.kind == "choice" else answer.value
            self._history.append(
                {"question": question, "answer": text or "停止本次任务",
                 "request_id": self._request["id"], "interaction_type": interaction_type}
            )
            self._request = self._reply = None
            return answer

    @contextmanager
    def execution_scope(self):
        with self._condition:
            self._execution_id = uuid4().hex
            self._stop_requested = False
        try:
            yield lambda: self._stop_requested or self._closed
        finally:
            with self._condition:
                self._execution_id = None
                self._stop_requested = False

    def submit(self, payload):
        with self._condition:
            if payload.get("kind") == "stop_execution":
                if self._execution_id is None or payload.get("id") != self._execution_id:
                    return False
                self._stop_requested = True
                return True
            if self._closed or self._request is None or self._reply is not None:
                return False
            if payload.get("id") != self._request["id"]:
                return False
            kind, value = payload.get("kind"), payload.get("value", "")
            if kind == "cancel":
                value = ""
            elif not isinstance(value, str):
                return False
            elif kind == "choice":
                if value not in self._request["choices"]:
                    return False
            elif kind == "text":
                if self._request.get("allow_text") is False:
                    return False
                value = value.strip()
                if not 0 < len(value) <= 2000:
                    return False
            else:
                return False
            self._reply = HumanReply(kind, value)
            self._condition.notify_all()
            return True
