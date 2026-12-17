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
from threading import Lock
from uuid import uuid4

from homeplan_agent.runtime.studio_bridge import worker_identity

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "homeplan_agent/outputs/studio"


class Studio:
    def __init__(self, replan_review="changed", *, runs=RUNS, memory_path=None):
        self.replan_review = replan_review
        self.runs = Path(runs)
        self.memory_path = memory_path
        self.world_file = self.runs / "active-world.json"
        self.lock = Lock()
        self.process = None
        self.worker = None
        self.directory = None
        self.event_offset = 0
        self.logs = deque(maxlen=100)
        self.data = {"status": "idle"}
        if self.world_file.is_file():
            self.worker = json.loads(self.world_file.read_text(encoding="utf-8"))
            self.directory = self.runs / self.worker["id"]
            self.data = json.loads((self.directory / "run-meta.json").read_text(encoding="utf-8"))
            self._sync()

    def _save_worker(self):
        pending = self.world_file.with_suffix(".tmp")
        pending.write_text(json.dumps(self.worker), encoding="utf-8")
        pending.replace(self.world_file)

    def _alive(self):
        return bool(self.worker and self.worker["identity"] and
                    worker_identity(self.worker["pid"]) == self.worker["identity"])

    def _sync(self):
        if self.directory is None:
            return
        with (self.directory / "events.jsonl").open("rb") as stream:
            stream.seek(self.event_offset)
            for line in iter(stream.readline, b""):
                if not line.endswith(b"\n"):
                    break
                self.event_offset = stream.tell()
                self.event(json.loads(line))
        if self.process is not None and self.process.poll() is not None:
            self.process = None
        if not self._alive():
            if self.worker.get("reset_requested"):
                self.world_file.unlink(missing_ok=True)
                self.worker = self.directory = None
                self.data = {"status": "idle", "message": "原场景已关闭。下一条指令将初始化厨房，用户记忆仍可继续使用。"}
            else:
                self.data.update(status="scene_lost", request=None, message="原 Unity 工作进程已退出，场景无法连接。请确认重置厨房。")

    def start(self, task):
        with self.lock:
            self._sync()
            if self.worker is not None:
                return False
            run_id = uuid4().hex
            directory = self.runs / run_id
            directory.mkdir(parents=True)
            data = {
                "id": run_id, "status": "running", "task": task, "model": "Qwen API",
                "scene": "FloorPlan1", "history": [], "turns": [], "request": None,
                "frame_index": 0, "plan": [], "action": None, "message": "",
            }
            (directory / "run-meta.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            for name in ("events.jsonl", "commands.jsonl"):
                (directory / name).touch()
            cmd = [
                sys.executable, "-u", "-m", "homeplan_agent.main", "--task", task,
                "--llm-provider", "qwen", "--use-ai2thor", "--session",
                "--replan-review", self.replan_review, "--ai2thor-headless",
                "--ai2thor-scene-id", "FloorPlan1", "--output", str(directory / "plan.json"),
                "--execution-output", str(directory / "symbolic.json"),
                "--ai2thor-report-output", str(directory / "execution.json"),
                "--scene-graph-output", str(directory / "scene.json"),
            ]
            if self.memory_path:
                cmd.extend(("--memory-path", str(self.memory_path)))
            env = {**os.environ, "HOMEPLAN_STUDIO_FRAME": str(directory / "live.jpg"),
                   "HOMEPLAN_STUDIO_MAILBOX": str(directory)}
            with (directory / "run.log").open("ab") as log:
                process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.process = process
            self.directory, self.data, self.event_offset = directory, data, 0
            self.logs.clear()
            self.worker = {"id": run_id, "pid": process.pid, "identity": worker_identity(process.pid)}
            self._save_worker()
            return True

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
            if self.data["status"] != "resetting":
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

    def _submit(self, body):
        with (self.directory / "commands.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(body, ensure_ascii=False) + "\n")

    def answer(self, body):
        with self.lock:
            self._sync()
            request = self.data.get("request")
            if request is None or not self._alive() or body.get("id") != request["id"]:
                return False
            kind, value = body.get("kind"), body.get("value", "")
            if kind == "choice" and (not isinstance(value, str) or value not in request["choices"] or value == "reset_scene"):
                return False
            if kind == "text" and (request.get("allow_text") is False or not isinstance(value, str)
                                   or not 0 < len(value.strip()) <= 2000):
                return False
            if kind not in ("choice", "text", "cancel") or (kind == "cancel" and request.get("interaction_type") == "continuation"):
                return False
            self._submit(body)
            self.data.update(status="running", request=None)
            return True

    def stop(self, run_id):
        with self.lock:
            self._sync()
            request = self.data.get("request") or {}
            if (not self._alive() or run_id != self.data.get("id") or not self.data.get("turn")
                    or request.get("interaction_type") == "continuation"
                    or self.data["status"] in {"resetting", "stopping", "finished"}):
                return False
            try:
                os.kill(self.worker["pid"], signal.SIGUSR1)
            except ProcessLookupError:
                return False
            if request:
                self._submit({"id": request["id"], "kind": "cancel"})
            self.data.update(status="stopping", request=None)
            return True

    def _can_reset(self):
        return self.data["status"] == "scene_lost" or "reset_scene" in (self.data.get("request") or {}).get("choices", {})

    def reset(self, run_id):
        with self.lock:
            self._sync()
            if not self._can_reset() or run_id != self.data.get("id"):
                return False
            self.worker["reset_requested"] = True
            self._save_worker()
            if self._alive():
                self._submit({"id": self.data["request"]["id"], "kind": "choice", "value": "reset_scene"})
                self.data.update(status="resetting", request=None)
            else:
                self._sync()
            return True

    def report_dir(self):
        if self.directory is None or not self.data.get("turn"):
            return self.directory
        return self.directory / f"turn-{self.data['turn']:03d}"

    def state(self):
        with self.lock:
            self._sync()
            run_log = self.directory / "run.log" if self.directory else None
            messages = []
            if run_log and run_log.is_file():
                with run_log.open("rb") as stream:
                    stream.seek(max(0, run_log.stat().st_size - 24000))
                    messages = stream.read().decode("utf-8", errors="replace").splitlines()[-80:]
            return {
                **self.data,
                "history": list(self.data.get("history", [])),
                "turns": list(self.data.get("turns", [])),
                "logs": messages + list(self.logs),
                "busy": self._alive(),
                "can_reset": self._can_reset(),
                "reports": [
                    f
                    for f in ("plan.json", "execution.json", "scene.json", "checkpoint.json")
                    if self.report_dir() is not None and (self.report_dir() / f).is_file()
                ],
            }


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8875)
    parser.add_argument("--replan-review", choices=["changed", "always"], default="changed")
    parser.add_argument("--runs-dir", type=Path, default=RUNS)
    parser.add_argument("--memory-path", type=Path)
    args = parser.parse_args()
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    owner = (args.runs_dir / ".studio-owner").open("a")
    try:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("A Studio server already owns this world directory.")
    studio = Studio(args.replan_review, runs=args.runs_dir.resolve(),
                    memory_path=args.memory_path.resolve() if args.memory_path else None)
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
                path = studio.runs / run / f"turn-{int(number):03d}" / f"{name}.json"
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
            if route not in ("start", "reply", "stop", "reset"):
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
                elif route == "reset":
                    accepted = studio.reset(body.get("id"))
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
            owner.close()


if __name__ == "__main__":
    main()
