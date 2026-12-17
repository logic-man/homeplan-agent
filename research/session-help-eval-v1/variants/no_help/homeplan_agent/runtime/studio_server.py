"""Loopback-only browser console for running HomePlan and answering live prompts."""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import signal
import subprocess
import sys
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from homeplan_agent.runtime.studio_bridge import PREFIX

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "homeplan_agent/outputs/studio"


class Studio:
    def __init__(self, replan_review="changed"):
        self.replan_review = replan_review
        self.lock = Lock()
        self.process = None
        self.directory = None
        self.logs = deque(maxlen=100)
        self.data = {"status": "idle"}

    def start(self, task):
        with self.lock:
            if self.process is not None:
                return False
            run_id = uuid4().hex
            directory = RUNS / run_id
            directory.mkdir(parents=True)
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "homeplan_agent.main",
                "--task",
                task,
                "--llm-provider",
                "qwen",
                "--use-ai2thor",
                "--session",
                "--replan-review",
                self.replan_review,
                "--ai2thor-headless",
                "--ai2thor-scene-id",
                "FloorPlan1",
                "--kitchen-preset",
                "rich",
                "--output",
                str(directory / "plan.json"),
                "--execution-output",
                str(directory / "symbolic.json"),
                "--ai2thor-report-output",
                str(directory / "execution.json"),
                "--scene-graph-output",
                str(directory / "scene.json"),
            ]
            env = {**os.environ, "HOMEPLAN_STUDIO_FRAME": str(directory / "live.jpg")}
            process = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                start_new_session=True,
            )
            self.process = process
            self.directory = directory
            self.logs.clear()
            self.data = {
                "id": run_id,
                "status": "running",
                "task": task,
                "model": "Qwen API",
                "scene": "FloorPlan1 · 丰富厨房",
                "history": [],
                "turns": [],
                "request": None,
                "frame_index": 0,
                "plan": [],
                "action": None,
                "message": "",
            }
            Thread(target=self.collect, args=(process, directory), daemon=True).start()
            return True

    def collect(self, process, directory):
        with (directory / "run.log").open("w", encoding="utf-8") as log:
            for line in process.stdout:
                log.write(line)
                with self.lock:
                    if line.startswith(PREFIX):
                        try:
                            self.event(json.loads(line[len(PREFIX) :]))
                        except ValueError:
                            self.logs.append("无法读取一条运行事件。")
                    else:
                        self.logs.append(line.rstrip())
        code = process.wait()
        with self.lock:
            self.process = None
            self.data["request"] = None
            if self.data["status"] == "stopping":
                self.data.update(status="stopped", message=self.data.get("stop_summary") or "任务已停止。")
            elif code or self.data["status"] != "finished":
                self.data.update(
                    status="failed" if code else "finished",
                    message=f"进程结束，退出码 {code}。" if code else "任务已结束。",
                )
            self.data["exit_code"] = code
            (directory / "studio.json").write_text(
                json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def event(self, event):
        kind = event.get("kind")
        if kind == "turn":
            self.data.update(turn=int(event["number"]), task=event["task"], plan=[], step=None,
                             plan_status=None, request=None, status="running", outcome=None,
                             targets=[], constraints=[], preferences=[], approval_reused=None)
        elif kind == "outcome":
            outcome = {k: v for k, v in event.items() if k != "kind"}
            self.data["outcome"] = outcome
            self.data["turns"].append(outcome)
        elif kind == "preferences":
            self.data["preferences"] = event["items"]
        elif kind == "approval_reused":
            self.data["approval_reused"] = event["approval"]
        elif kind == "request":
            if event["request"].get("interaction_type") == "execution_confirmation":
                self.data["approval_reused"] = None
            self.data.update(status="waiting", request=event["request"])
        elif kind == "reply":
            self.data.update(status="running", request=None)
            self.data["history"].append(
                {"turn": self.data.get("turn"), "question": event["question"], "answer": event["answer"],
                 "request_id": event.get("request_id"), "interaction_type": event.get("interaction_type"),
                 "plan_sha256": event.get("plan_sha256"),
                 "continuation": event.get("continuation", False)}
            )
        elif kind == "frame":
            self.data["frame_index"] += 1
            self.data["camera"] = event["camera"]
        elif kind == "observation":
            self.data.update(
                action=event["action"],
                position=event["position"],
                inventory=event["inventory"],
                objects=event["objects"],
                action_success=event["success"],
            )
        elif kind == "plan":
            self.data.update(plan=event["steps"], plan_status=event["status"], step=None,
                             targets=event["targets"], constraints=event["constraints"])
        elif kind == "step":
            self.data["step"] = event
        elif kind == "finish" and self.data["status"] == "stopping":
            self.data["stop_summary"] = event["message"]
        elif kind == "finish":
            self.data.update(status="finished", request=None, message=event["message"])
        elif kind == "warning":
            self.logs.append(event["message"])

    def answer(self, body):
        with self.lock:
            request = self.data.get("request")
            if (
                request is None
                or self.process is None
                or body.get("id") != request["id"]
            ):
                return False
            kind, value = body.get("kind"), body.get("value", "")
            if kind == "choice" and (
                not isinstance(value, str) or value not in request["choices"]
            ):
                return False
            if kind == "text" and (
                request.get("allow_text") is False
                or not isinstance(value, str) or not 0 < len(value.strip()) <= 2000
            ):
                return False
            if kind not in ("choice", "text", "cancel"):
                return False
            try:
                self.process.stdin.write(json.dumps(body, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
            except (OSError, ValueError):
                return False
            self.data.update(status="running", request=None)
            return True

    def stop(self, run_id):
        with self.lock:
            if (
                self.process is None
                or run_id != self.data["id"]
                or self.data["status"] == "finished"
            ):
                return False
            self.data.update(status="stopping", request=None)
            try:
                self.process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
            return True

    def report_dir(self):
        if self.directory is None or not self.data.get("turn"):
            return self.directory
        return self.directory / f"turn-{self.data['turn']:03d}"

    def state(self):
        with self.lock:
            return {
                **self.data,
                "history": list(self.data.get("history", [])),
                "turns": list(self.data.get("turns", [])),
                "logs": list(self.logs),
                "busy": self.process is not None,
                "reports": [
                    f
                    for f in ("plan.json", "execution.json", "scene.json", "checkpoint.json")
                    if self.report_dir() is not None and (self.report_dir() / f).is_file()
                ],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8875)
    parser.add_argument("--replan-review", choices=["changed", "always"], default="changed")
    args = parser.parse_args()
    studio = Studio(args.replan_review)
    token = os.environ.get("HOMEPLAN_STUDIO_TOKEN") or secrets.token_urlsafe(24)
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
        parser.error("Invalid Studio token")
    prefix = "/" + token + "/"
    assets = Path(__file__).with_name("studio_assets")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body, mime="application/json; charset=utf-8"):
            payload = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def route(self):
            path = self.path.split("?", 1)[0]
            return path.removeprefix(prefix) if path.startswith(prefix) else None

        def do_GET(self):
            route = self.route()
            static = {
                "": ("index.html", "text/html; charset=utf-8"),
                "studio.css": ("studio.css", "text/css; charset=utf-8"),
                "studio.js": ("studio.js", "text/javascript; charset=utf-8"),
            }
            if route in static:
                name, mime = static[route]
                self.send(200, (assets / name).read_bytes(), mime)
            elif match := re.fullmatch(r"reports/([0-9a-f]{32})/([0-9]{1,9})/(plan|execution|scene|checkpoint)\.json", route or ""):
                run, number, name = match.groups()
                path = RUNS / run / f"turn-{int(number):03d}" / f"{name}.json"
                if path.is_file():
                    self.send(200, path.read_bytes(), "application/json; charset=utf-8")
                else:
                    self.send(404, {})
            elif route == "state":
                self.send(200, studio.state())
            else:
                directory = studio.directory if route == "live.jpg" else studio.report_dir()
                allowed = {"live.jpg", "plan.json", "execution.json", "scene.json", "checkpoint.json"}
                if (
                    directory is None
                    or route not in allowed
                    or not (directory / route).is_file()
                ):
                    self.send(404, {})
                    return
                self.send(
                    200,
                    (directory / route).read_bytes(),
                    "image/jpeg"
                    if route == "live.jpg"
                    else "application/json; charset=utf-8",
                )

        def do_POST(self):
            route = self.route()
            if route not in ("start", "reply", "stop"):
                self.send(404, {})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(size)) if 0 < size <= 12000 else None
                if not isinstance(body, dict):
                    raise ValueError
                if route == "start":
                    task = body.get("task")
                    if not isinstance(task, str) or not 0 < len(task.strip()) <= 1200:
                        raise ValueError
                    accepted = studio.start(task.strip())
                else:
                    accepted = (
                        studio.answer(body)
                        if route == "reply"
                        else studio.stop(body.get("id"))
                    )
            except ValueError:
                self.send(400, {"error": "输入为空或格式不正确。"})
                return
            self.send(
                200 if accepted else 409,
                {
                    "accepted": accepted,
                    "error": None
                    if accepted
                    else "当前状态不接受这次操作，请刷新后重试。",
                },
            )

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(
            f"HomePlan Studio: http://127.0.0.1:{server.server_port}{prefix}",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if studio.process is not None:
                studio.stop(studio.data["id"])


if __name__ == "__main__":
    main()
